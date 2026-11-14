"""Drop-in vLLM Automatic Prefix Caching (APC), LMCache, and HTTP Gateway Coherence Hooks.

Provides zero-CUDA-dependency production adapter classes for disaggregated LLM serving stacks:
  1. `MESIKVPrefixHashSalt`    : Injects fine-grained granule digests into vLLM APC block hashes,
                                 preventing stale hits on mutated AST symbols while preserving
                                 100% cache hits on unchanged sibling symbols in the same file.
  2. `LMCacheCoherentConnector`: Wraps an LMCache-compatible remote KV store with 32-byte
                                 `MESIKVBlockHeader` wire headers, taint-state checks, and
                                 surgical reconciliation callbacks.
  3. `MESIKVHTTPMiddleware`    : ASGI / HTTP gateway interceptor emitting `X-MESIKV-Epoch`,
                                 `X-MESIKV-Granules`, and `X-MESIKV-Commit-Status` headers
                                 and gating side-effecting tool commits via Theorem 2.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable

from mesikv.directory import (
    CoherenceState,
    CommitValidationResult,
    MESIKVBlockHeader,
    MESIKVDirectory,
)


class MESIKVPrefixHashSalt:
    """Computes fine-grained granule-versioned salts for vLLM Automatic Prefix Caching (`extra_hash`).

    Standard vLLM APC hashes only `(parent_block_hash, token_ids)`, causing silent stale hits when
    an external tool/file observation is refreshed or cached across agents. Conversely, salting with
    whole-file mtime flushes every block touching `config.py` when an unrelated helper changes.
    `MESIKVPrefixHashSalt` hashes ONLY the canonical sorted `(granule_id, version_hash)` pairs in
    a block's `read_set`.
    """

    def __init__(self, directory: MESIKVDirectory) -> None:
        self.directory = directory

    def compute_extra_salt(self, read_set: set[str] | list[str]) -> str:
        """Return deterministic hex salt reflecting current versions of `read_set` granules."""
        if not read_set:
            return "mesikv:clean"
        parts: list[str] = []
        for gid in sorted(set(read_set)):
            res = self.directory.resources.get(gid)
            v_hash = res.version_hash if res is not None else "missing"
            parts.append(f"{gid}@{v_hash}")
        joined = "|".join(parts)
        return "mesikv:" + hashlib.blake2b(joined.encode("utf-8"), digest_size=8).hexdigest()

    def compute_vllm_block_hash(
        self,
        parent_block_hash: int,
        token_ids: tuple[int, ...] | list[int],
        read_set: set[str] | list[str] = (),
    ) -> int:
        """Drop-in replacement for vLLM's `hash_block_tokens` incorporating `extra_salt`."""
        salt = self.compute_extra_salt(read_set)
        h = hashlib.blake2b(digest_size=8)
        h.update(int(parent_block_hash).to_bytes(8, "big", signed=False))
        for tid in token_ids:
            h.update(int(tid).to_bytes(4, "big", signed=True))
        h.update(salt.encode("utf-8"))
        return int.from_bytes(h.digest(), "big")


@dataclass(frozen=True)
class LMCacheLookupResult:
    status: str  # 'HIT_SHARED', 'NEEDS_SURGICAL_RECONCILE', 'MISS_INVALID', 'MISS_NOT_FOUND'
    header: MESIKVBlockHeader | None
    kv_payload: bytes | None
    reconciled_payload: Any = None


class LMCacheCoherentConnector:
    """Coherence-aware wrapper around an LMCache-style disaggregated KV byte store.

    Prepends the 32-byte `MESIKVBlockHeader` to remote KV chunks and synchronizes state
    against `MESIKVDirectory` on `get` / `put`.
    """

    def __init__(
        self,
        directory: MESIKVDirectory,
        backing_store: dict[str, bytes] | None = None,
        reconcile_callback: Callable[[str, MESIKVBlockHeader, bytes], Any] | None = None,
    ) -> None:
        self.directory = directory
        self.backing_store: dict[str, bytes] = backing_store if backing_store is not None else {}
        self.reconcile_callback = reconcile_callback

    def put(
        self,
        chunk_key: str,
        kv_bytes: bytes,
        container_id: str,
        read_set: set[str],
        token_count: int = 128,
        taint_by_granule: dict[str, float] | None = None,
    ) -> MESIKVBlockHeader:
        epoch, snap = self.directory.acquire_read_lease("lmcache_writer", read_set) if read_set else (self.directory.lease_epoch, {})
        bmap = self.directory.compute_bitmap(read_set) if read_set else 0
        pool_entry = self.directory.kv_pool.put_block(
            pool_key=chunk_key,
            container_id=container_id,
            read_set=read_set,
            granule_bitmap=bmap,
            version_snapshot=snap,
            lease_epoch=epoch,
            token_count=token_count,
            taint_by_granule=taint_by_granule,
        )
        hdr = MESIKVBlockHeader.unpack(pool_entry.header_bytes)
        self.backing_store[chunk_key] = pool_entry.header_bytes + kv_bytes
        return hdr

    def get(self, chunk_key: str) -> LMCacheLookupResult:
        raw = self.backing_store.get(chunk_key)
        if raw is None or len(raw) < MESIKVBlockHeader.WIRE_BYTES:
            return LMCacheLookupResult(status="MISS_NOT_FOUND", header=None, kv_payload=None)

        _, dir_hdr = self.directory.kv_pool.get_block(chunk_key, ignore_coherence=True)
        wire_hdr = dir_hdr if dir_hdr is not None else MESIKVBlockHeader.unpack(raw[: MESIKVBlockHeader.WIRE_BYTES])
        kv_payload = raw[MESIKVBlockHeader.WIRE_BYTES :]

        if wire_hdr.state == CoherenceState.SHARED:
            return LMCacheLookupResult(status="HIT_SHARED", header=wire_hdr, kv_payload=kv_payload)
        if wire_hdr.state == CoherenceState.TAINTED_STALE:
            reconciled = self.reconcile_callback(chunk_key, wire_hdr, kv_payload) if self.reconcile_callback else None
            return LMCacheLookupResult(
                status="NEEDS_SURGICAL_RECONCILE",
                header=wire_hdr,
                kv_payload=kv_payload,
                reconciled_payload=reconciled,
            )
        return LMCacheLookupResult(status="MISS_INVALID", header=wire_hdr, kv_payload=None)


class MESIKVHTTPMiddleware:
    """HTTP / OpenAI-compatible serving gateway middleware enforcing MESI-KV lease coherence.

    Emits standard coherence headers on every response:
      - `X-MESIKV-Epoch`: Monotonic 64-bit directory epoch
      - `X-MESIKV-Granules`: Compact comma-separated `granule_id@hash` lease snapshot
      - `X-MESIKV-Commit-Status`: `ALLOWED` or `RECONCILE_REQUIRED` (HTTP 409 on tainted commit)
      - `X-MESIKV-Max-Taint`: Maximum causal taint across action-generating blocks
    """

    HEADER_EPOCH = "X-MESIKV-Epoch"
    HEADER_GRANULES = "X-MESIKV-Granules"
    HEADER_COMMIT_STATUS = "X-MESIKV-Commit-Status"
    HEADER_MAX_TAINT = "X-MESIKV-Max-Taint"

    def __init__(self, directory: MESIKVDirectory, default_tau_act: float = 0.12) -> None:
        self.directory = directory
        self.default_tau_act = default_tau_act

    @staticmethod
    def encode_granule_header(snapshot: dict[str, str]) -> str:
        return ",".join(f"{gid}@{h}" for gid, h in sorted(snapshot.items()))

    @staticmethod
    def decode_granule_header(header_val: str) -> dict[str, str]:
        out: dict[str, str] = {}
        if not header_val.strip():
            return out
        for item in header_val.split(","):
            if "@" in item:
                gid, h = item.split("@", 1)
                out[gid.strip()] = h.strip()
        return out

    def issue_read_headers(self, agent_id: str, granule_ids: set[str]) -> dict[str, str]:
        epoch, snap = self.directory.acquire_read_lease(agent_id, granule_ids)
        return {
            self.HEADER_EPOCH: str(epoch),
            self.HEADER_GRANULES: self.encode_granule_header(snap),
            self.HEADER_COMMIT_STATUS: "LEASED_SHARED",
            self.HEADER_MAX_TAINT: "0.0000",
        }

    def validate_action_request(
        self,
        agent_id: str,
        request_headers: dict[str, str],
        action_block_ids: list[int],
        taint_by_granule: dict[str, dict[int, float]] | None = None,
        tau_act: float | None = None,
    ) -> tuple[int, dict[str, str], CommitValidationResult]:
        """Validate an incoming side-effecting tool/commit request; return `(http_status, headers, result)`."""
        snap = self.decode_granule_header(request_headers.get(self.HEADER_GRANULES, ""))
        eff_tau = self.default_tau_act if tau_act is None else tau_act
        verdict = self.directory.compare_and_validate_commit(
            agent_id=agent_id,
            version_snapshot=snap,
            block_ids=action_block_ids,
            taint_by_granule=taint_by_granule,
            tau_act=eff_tau,
        )
        status_code = 200 if verdict.allowed else 409
        resp_headers = {
            self.HEADER_EPOCH: str(verdict.validated_epoch),
            self.HEADER_GRANULES: self.encode_granule_header(
                {gid: self.directory.resources[gid].version_hash for gid in snap if gid in self.directory.resources}
            ),
            self.HEADER_COMMIT_STATUS: "ALLOWED" if verdict.allowed else "RECONCILE_REQUIRED",
            self.HEADER_MAX_TAINT: f"{verdict.max_observed_taint:.4f}",
        }
        return status_code, resp_headers, verdict
