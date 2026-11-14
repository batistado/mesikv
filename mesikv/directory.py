"""Thread-Safe 3-Tier Distributed MESI-KV Coherence Directory.

Coordinates state transitions (`Shared`, `Modified-Pending`, `Tainted-Stale`, `Invalid`)
with monotonically increasing 64-bit lease epochs across:
  - Tier 1: Workspace Resource Granules (`PythonAST`, `StructuredConfig`, `SQLiteRow`)
  - Tier 2: `SemanticToolCache` (exact + normalized-query semantic cosine lookup & O(1) bitmap invalidation)
  - Tier 3: `DisaggregatedKVPool` (`MESIKVBlockHeader` 32-byte compact wire metadata, `< 0.05%` of FP16 KV RAM)

Enforces single-writer / multi-reader lease serialization and `compare_and_validate_commit`
(Theorem 2: zero stale semantic-cache hits and zero silent tainted action commits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import re
import struct
import threading
import time
from typing import Any

import torch

from mesikv.granules import sha256_hex16
from mesikv.taint import compute_transitive_taint


class CoherenceState(str, Enum):
    """MESI-KV 4-state cross-layer coherence automaton."""

    SHARED = "S"
    MODIFIED_PENDING = "M"
    TAINTED_STALE = "T"
    INVALID = "I"

    def wire_code(self) -> int:
        return {"S": 0, "M": 1, "T": 2, "I": 3}[self.value]

    @classmethod
    def from_wire_code(cls, code: int) -> CoherenceState:
        return [cls.SHARED, cls.MODIFIED_PENDING, cls.TAINTED_STALE, cls.INVALID][code & 0x3]


@dataclass(frozen=True)
class MESIKVBlockHeader:
    """Compact 32-byte binary wire descriptor for a 128-token disaggregated KV block.

    Binary Layout (`!Q I H h B B H f Q` = 8 + 4 + 2 + 2 + 1 + 1 + 2 + 4 + 8 = 32 bytes):
      - `lease_epoch`   (uint64, 8B): Directory epoch at block write / validation
      - `block_id`      (uint32, 4B): Logical pool block identifier
      - `token_count`   (uint16, 2B): Number of tokens in block (typically 128)
      - `rope_delta`    (int16,  2B): Pending lazy RoPE position shift
      - `state_code`    (uint8,  1B): CoherenceState wire code (0=S, 1=M, 2=T, 3=I)
      - `hop_depth`     (uint8,  1B): Transitive dependency depth (0=clean/source, 1..255)
      - `reserved_flags`(uint16, 2B): Alignment / future flags
      - `max_taint`     (float32,4B): Maximum granule taint score recorded on block
      - `granule_bloom` (uint64, 8B): 64-bit Bloom/bitmap summary of `read_set` granules
    """

    STRUCT_FMT = "!QIHhBBHfQ"
    WIRE_BYTES = struct.calcsize(STRUCT_FMT)  # Exact 32 bytes

    lease_epoch: int
    block_id: int
    token_count: int = 128
    rope_delta: int = 0
    state: CoherenceState = CoherenceState.SHARED
    hop_depth: int = 0
    reserved_flags: int = 0
    max_taint: float = 0.0
    granule_bloom: int = 0

    @staticmethod
    def compute_bloom64(granule_ids: set[str] | frozenset[str]) -> int:
        mask = 0
        for gid in granule_ids:
            digest = hashlib.blake2b(gid.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "big")
            b1 = val & 63
            b2 = (val >> 6) & 63
            mask |= (1 << b1) | (1 << b2)
        return mask & 0xFFFFFFFFFFFFFFFF

    def pack(self) -> bytes:
        return struct.pack(
            self.STRUCT_FMT,
            self.lease_epoch & 0xFFFFFFFFFFFFFFFF,
            self.block_id & 0xFFFFFFFF,
            min(65535, max(0, self.token_count)),
            max(-32768, min(32767, self.rope_delta)),
            self.state.wire_code(),
            min(255, max(0, self.hop_depth)),
            self.reserved_flags & 0xFFFF,
            float(self.max_taint),
            self.granule_bloom & 0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> MESIKVBlockHeader:
        if len(raw) != cls.WIRE_BYTES:
            raise ValueError(f"Expected {cls.WIRE_BYTES} bytes, got {len(raw)}")
        epoch, bid, tcnt, rdelta, scode, hdepth, flags, mtaint, bloom = struct.unpack(cls.STRUCT_FMT, raw)
        return cls(
            lease_epoch=epoch,
            block_id=bid,
            token_count=tcnt,
            rope_delta=rdelta,
            state=CoherenceState.from_wire_code(scode),
            hop_depth=hdepth,
            reserved_flags=flags,
            max_taint=mtaint,
            granule_bloom=bloom,
        )

    @classmethod
    def memory_overhead_report(
        cls,
        block_tokens: int = 128,
        num_layers: int = 28,
        num_kv_heads: int = 4,
        head_dim: int = 128,
        dtype_bytes: int = 2,
    ) -> dict[str, float | int]:
        """Measure exact byte overhead of `MESIKVBlockHeader` relative to FP16 KV block storage."""
        per_layer_kv_bytes = 2 * num_kv_heads * block_tokens * head_dim * dtype_bytes
        full_model_kv_bytes = num_layers * per_layer_kv_bytes
        return {
            "header_wire_bytes": cls.WIRE_BYTES,
            "block_tokens": block_tokens,
            "per_layer_fp16_kv_bytes": per_layer_kv_bytes,
            "full_block_fp16_kv_bytes": full_model_kv_bytes,
            "overhead_vs_per_layer_pct": 100.0 * cls.WIRE_BYTES / max(1, per_layer_kv_bytes),
            "overhead_vs_full_block_pct": 100.0 * cls.WIRE_BYTES / max(1, full_model_kv_bytes),
        }


@dataclass
class ResourceGranuleEntry:
    granule_id: str
    container_id: str
    symbol_name: str
    version_hash: str
    payload_text: str
    lease_epoch: int
    version_num: int = 1
    state: CoherenceState = CoherenceState.SHARED
    exclusive_writer: str | None = None
    shared_readers: set[str] = field(default_factory=set)


@dataclass
class ToolCacheEntry:
    tool_key: str
    normalized_query: str
    embedding: tuple[float, ...]
    response_text: str
    read_set: set[str]
    granule_bitmap: int
    version_snapshot: dict[str, str]
    lease_epoch: int
    state: CoherenceState = CoherenceState.SHARED


@dataclass
class KVBlockDescriptor:
    """Trajectory or disaggregated pool KV block metadata with provenance & taint."""

    block_idx: int
    name: str
    role_type: str  # 'system', 'distractor', 'source', 'bridge', 'cot_note', 'shared_pool'
    token_ids: list[int]
    start: int
    end: int
    src_span: tuple[int, int]
    qry_span: tuple[int, int]
    read_set: set[str] = field(default_factory=set)
    container_id: str = ""
    user_prompt_ids: list[int] | None = None
    generated_text: str | None = None
    state: CoherenceState = CoherenceState.SHARED
    taint_score: float = 0.0
    lease_epoch: int = 1
    rope_delta_pending: int = 0

    def to_wire_header(self, hop_depth: int = 0) -> MESIKVBlockHeader:
        return MESIKVBlockHeader(
            lease_epoch=self.lease_epoch,
            block_id=self.block_idx,
            token_count=len(self.token_ids),
            rope_delta=self.rope_delta_pending,
            state=self.state,
            hop_depth=hop_depth,
            max_taint=self.taint_score,
            granule_bloom=MESIKVBlockHeader.compute_bloom64(self.read_set),
        )


@dataclass(frozen=True)
class CommitValidationResult:
    allowed: bool
    agent_id: str
    validated_epoch: int
    max_observed_taint: float
    tau_act: float
    stale_granules: tuple[str, ...]
    tainted_blocks: tuple[int, ...]
    reason: str


class SemanticToolCache:
    """Tier-2 Semantic Tool-Call Cache with exact + normalized cosine lookup and bitmap invalidation."""

    _TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")
    _STOPWORDS = frozenset(
        {"the", "a", "an", "of", "from", "in", "please", "read", "fetch", "get", "show", "inspect", "query", "value", "for"}
    )
    _DIM = 64

    def __init__(self, similarity_threshold: float = 0.86) -> None:
        self.similarity_threshold = similarity_threshold
        self._lock = threading.RLock()
        self._entries: dict[str, ToolCacheEntry] = {}
        self._granule_to_keys: dict[str, set[str]] = {}
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    @classmethod
    def normalize_query(cls, query: str) -> str:
        toks = [t for t in cls._TOKEN_RE.findall(query.lower()) if t not in cls._STOPWORDS]
        toks.sort()
        return " ".join(toks)

    @classmethod
    def embed_query(cls, query: str) -> tuple[float, ...]:
        vec = [0.0] * cls._DIM
        tokens = [t for t in cls._TOKEN_RE.findall(query.lower()) if t not in cls._STOPWORDS]
        if not tokens:
            tokens = [query.lower().strip() or "_empty_"]
        # Unigram + character-trigram feature hashing for deterministic semantic similarity
        features: list[tuple[str, float]] = [(f"tok:{t}", 2.0) for t in tokens]
        for t in tokens:
            if len(t) >= 3:
                for i in range(len(t) - 2):
                    features.append((f"tri:{t[i:i+3]}", 0.5))
        for feat, weight in features:
            h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "big")
            idx = h % cls._DIM
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return tuple(v / norm for v in vec)

    @staticmethod
    def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def put(
        self,
        tool_key: str,
        query_text: str,
        response_text: str,
        read_set: set[str],
        granule_bitmap: int,
        version_snapshot: dict[str, str],
        lease_epoch: int,
    ) -> ToolCacheEntry:
        norm_q = self.normalize_query(query_text)
        emb = self.embed_query(query_text)
        entry = ToolCacheEntry(
            tool_key=tool_key,
            normalized_query=norm_q,
            embedding=emb,
            response_text=response_text,
            read_set=set(read_set),
            granule_bitmap=granule_bitmap,
            version_snapshot=dict(version_snapshot),
            lease_epoch=lease_epoch,
            state=CoherenceState.SHARED,
        )
        with self._lock:
            self._entries[tool_key] = entry
            for gid in read_set:
                self._granule_to_keys.setdefault(gid, set()).add(tool_key)
        return entry

    def lookup(
        self,
        tool_key: str,
        query_text: str | None = None,
        ignore_coherence: bool = False,
    ) -> ToolCacheEntry | None:
        """Lookup by exact `tool_key`, normalized canonical query, or semantic cosine similarity."""
        with self._lock:
            exact = self._entries.get(tool_key)
            if exact is not None:
                if ignore_coherence or exact.state == CoherenceState.SHARED:
                    self.hits += 1
                    return exact
                self.misses += 1
                return None

            if query_text is not None:
                norm_q = self.normalize_query(query_text)
                q_emb = self.embed_query(query_text)
                best_entry: ToolCacheEntry | None = None
                best_sim = -1.0
                for cand in self._entries.values():
                    if not ignore_coherence and cand.state != CoherenceState.SHARED:
                        continue
                    if cand.normalized_query == norm_q and norm_q:
                        self.hits += 1
                        return cand
                    sim = self._cosine(q_emb, cand.embedding)
                    if sim >= self.similarity_threshold and sim > best_sim:
                        best_sim = sim
                        best_entry = cand
                if best_entry is not None:
                    self.hits += 1
                    return best_entry

            self.misses += 1
            return None

    def invalidate_by_granules(self, mutated_granules: set[str], mutated_bitmap: int = 0) -> int:
        count = 0
        with self._lock:
            candidate_keys: set[str] = set()
            for gid in mutated_granules:
                candidate_keys.update(self._granule_to_keys.get(gid, ()))
            for k in candidate_keys:
                entry = self._entries.get(k)
                if entry is not None and entry.state != CoherenceState.INVALID:
                    if mutated_bitmap == 0 or (entry.granule_bitmap & mutated_bitmap) != 0 or (entry.read_set & mutated_granules):
                        entry.state = CoherenceState.INVALID
                        count += 1
            self.invalidations += count
        return count

    def invalidate_by_container_prefix(self, container_id: str) -> int:
        """Coarse whole-file / whole-table flush baseline (e.g., Concord)."""
        count = 0
        with self._lock:
            for entry in self._entries.values():
                if entry.state != CoherenceState.INVALID:
                    if any(f"::{container_id}::" in gid or gid.startswith(f"{container_id}::") for gid in entry.read_set):
                        entry.state = CoherenceState.INVALID
                        count += 1
            self.invalidations += count
        return count


@dataclass
class DisaggregatedKVPoolEntry:
    pool_key: str
    block_id: int
    container_id: str
    read_set: set[str]
    granule_bitmap: int
    header_bytes: bytes
    version_snapshot: dict[str, str]
    taint_by_granule: dict[str, float] = field(default_factory=dict)
    payload_obj: Any = None


class DisaggregatedKVPool:
    """Tier-3 Shared Disaggregated KV Block Pool storing compact 32-byte `MESIKVBlockHeader` descriptors."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._blocks: dict[str, DisaggregatedKVPoolEntry] = {}
        self._next_id = 1
        self._granule_to_pool_keys: dict[str, set[str]] = {}
        self.evictions = 0
        self.taint_marks = 0

    def put_block(
        self,
        pool_key: str,
        container_id: str,
        read_set: set[str],
        granule_bitmap: int,
        version_snapshot: dict[str, str],
        lease_epoch: int,
        token_count: int = 128,
        taint_by_granule: dict[str, float] | None = None,
        payload_obj: Any = None,
    ) -> DisaggregatedKVPoolEntry:
        with self._lock:
            bid = self._blocks[pool_key].block_id if pool_key in self._blocks else self._next_id
            if pool_key not in self._blocks:
                self._next_id += 1
            hdr = MESIKVBlockHeader(
                lease_epoch=lease_epoch,
                block_id=bid,
                token_count=token_count,
                state=CoherenceState.SHARED,
                max_taint=max(taint_by_granule.values(), default=0.0) if taint_by_granule else 0.0,
                granule_bloom=MESIKVBlockHeader.compute_bloom64(read_set),
            )
            entry = DisaggregatedKVPoolEntry(
                pool_key=pool_key,
                block_id=bid,
                container_id=container_id,
                read_set=set(read_set),
                granule_bitmap=granule_bitmap,
                header_bytes=hdr.pack(),
                version_snapshot=dict(version_snapshot),
                taint_by_granule=dict(taint_by_granule or {}),
                payload_obj=payload_obj,
            )
            self._blocks[pool_key] = entry
            for gid in read_set:
                self._granule_to_pool_keys.setdefault(gid, set()).add(pool_key)
            for gid in entry.taint_by_granule:
                self._granule_to_pool_keys.setdefault(gid, set()).add(pool_key)
            return entry

    def get_block(self, pool_key: str, ignore_coherence: bool = False) -> tuple[DisaggregatedKVPoolEntry | None, MESIKVBlockHeader | None]:
        with self._lock:
            entry = self._blocks.get(pool_key)
            if entry is None:
                return None, None
            hdr = MESIKVBlockHeader.unpack(entry.header_bytes)
            if not ignore_coherence and hdr.state != CoherenceState.SHARED:
                return None, hdr
            return entry, hdr

    def propagate_granule_mutation(
        self,
        granule_id: str,
        new_epoch: int,
        tau_kv: float = 0.12,
    ) -> tuple[int, int]:
        """Transition direct readers to INVALID and high-taint downstream blocks to TAINTED_STALE."""
        invalidated = 0
        tainted = 0
        with self._lock:
            keys = list(self._granule_to_pool_keys.get(granule_id, ()))
            for pk in keys:
                entry = self._blocks.get(pk)
                if entry is None:
                    continue
                hdr = MESIKVBlockHeader.unpack(entry.header_bytes)
                if granule_id in entry.read_set:
                    if hdr.state != CoherenceState.INVALID:
                        new_hdr = MESIKVBlockHeader(
                            lease_epoch=new_epoch,
                            block_id=hdr.block_id,
                            token_count=hdr.token_count,
                            rope_delta=hdr.rope_delta,
                            state=CoherenceState.INVALID,
                            hop_depth=hdr.hop_depth,
                            max_taint=1.0,
                            granule_bloom=hdr.granule_bloom,
                        )
                        entry.header_bytes = new_hdr.pack()
                        invalidated += 1
                        self.evictions += 1
                else:
                    t_val = entry.taint_by_granule.get(granule_id, 0.0)
                    if t_val > tau_kv and hdr.state == CoherenceState.SHARED:
                        new_hdr = MESIKVBlockHeader(
                            lease_epoch=new_epoch,
                            block_id=hdr.block_id,
                            token_count=hdr.token_count,
                            rope_delta=hdr.rope_delta,
                            state=CoherenceState.TAINTED_STALE,
                            hop_depth=max(1, hdr.hop_depth),
                            max_taint=t_val,
                            granule_bloom=hdr.granule_bloom,
                        )
                        entry.header_bytes = new_hdr.pack()
                        tainted += 1
                        self.taint_marks += 1
        return invalidated, tainted

    def flush_container(self, container_id: str, new_epoch: int) -> int:
        """Coarse container-level eviction (whole file / whole SQLite table flush baseline)."""
        flushed = 0
        with self._lock:
            for entry in self._blocks.values():
                hdr = MESIKVBlockHeader.unpack(entry.header_bytes)
                if hdr.state == CoherenceState.INVALID:
                    continue
                reads_container = entry.container_id == container_id or any(
                    f"::{container_id}::" in gid or gid.startswith(f"{container_id}::")
                    for gid in (entry.read_set | set(entry.taint_by_granule.keys()))
                )
                if reads_container:
                    new_hdr = MESIKVBlockHeader(
                        lease_epoch=new_epoch,
                        block_id=hdr.block_id,
                        token_count=hdr.token_count,
                        rope_delta=hdr.rope_delta,
                        state=CoherenceState.INVALID,
                        hop_depth=hdr.hop_depth,
                        max_taint=hdr.max_taint,
                        granule_bloom=hdr.granule_bloom,
                    )
                    entry.header_bytes = new_hdr.pack()
                    flushed += 1
                    self.evictions += 1
        return flushed

    def count_active_shared(self) -> int:
        with self._lock:
            return sum(
                1 for e in self._blocks.values() if MESIKVBlockHeader.unpack(e.header_bytes).state == CoherenceState.SHARED
            )


class MESIKVDirectory:
    """Thread-safe 3-Tier Distributed MESI-KV Coherence Directory."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.lease_epoch: int = 1
        self.resources: dict[str, ResourceGranuleEntry] = {}
        self._granule_bit_index: dict[str, int] = {}
        self.semantic_tool_cache = SemanticToolCache()
        self.kv_pool = DisaggregatedKVPool()
        self.kv_blocks: list[KVBlockDescriptor] = []
        self.telemetry_latencies_us: dict[str, list[float]] = {
            "read_lease": [],
            "write_invalidate": [],
            "commit_validate": [],
        }

    def _bit_for_granule(self, granule_id: str) -> int:
        idx = self._granule_bit_index.get(granule_id)
        if idx is None:
            idx = len(self._granule_bit_index)
            self._granule_bit_index[granule_id] = idx
        return 1 << idx

    def compute_bitmap(self, granule_ids: set[str]) -> int:
        with self._lock:
            mask = 0
            for gid in granule_ids:
                mask |= self._bit_for_granule(gid)
            return mask

    def register_resource(
        self,
        granule_id: str,
        file_path: str,
        symbol_name: str,
        payload_text: str,
        version_hash: str | None = None,
    ) -> ResourceGranuleEntry:
        with self._lock:
            self._bit_for_granule(granule_id)
            digest = version_hash if version_hash is not None else sha256_hex16(payload_text)
            entry = ResourceGranuleEntry(
                granule_id=granule_id,
                container_id=file_path,
                symbol_name=symbol_name,
                version_hash=digest,
                payload_text=payload_text,
                lease_epoch=self.lease_epoch,
                version_num=1,
                state=CoherenceState.SHARED,
            )
            self.resources[granule_id] = entry
            return entry

    def acquire_read_lease(self, agent_id: str, granule_ids: set[str]) -> tuple[int, dict[str, str]]:
        """Acquire Shared (S) read leases on `granule_ids` and return `(epoch, version_snapshot)`."""
        t0 = time.perf_counter_ns()
        with self._lock:
            snap: dict[str, str] = {}
            for gid in granule_ids:
                res = self.resources.get(gid)
                if res is None:
                    raise KeyError(f"Unknown granule {gid!r}")
                if res.state == CoherenceState.MODIFIED_PENDING and res.exclusive_writer not in (None, agent_id):
                    raise RuntimeError(f"Granule {gid!r} is locked in MODIFIED_PENDING by {res.exclusive_writer}")
                res.shared_readers.add(agent_id)
                snap[gid] = res.version_hash
            epoch = self.lease_epoch
        self.telemetry_latencies_us["read_lease"].append((time.perf_counter_ns() - t0) / 1000.0)
        return epoch, snap

    def acquire_write_lease(self, agent_id: str, granule_id: str) -> int:
        """Transition granule to `MODIFIED_PENDING (M)` under single-writer lease serialization."""
        with self._lock:
            res = self.resources[granule_id]
            if res.state == CoherenceState.MODIFIED_PENDING and res.exclusive_writer not in (None, agent_id):
                raise RuntimeError(f"Write lease conflict on {granule_id!r} (held by {res.exclusive_writer})")
            self.lease_epoch += 1
            res.state = CoherenceState.MODIFIED_PENDING
            res.exclusive_writer = agent_id
            res.shared_readers.clear()
            return self.lease_epoch

    def cache_tool_read(
        self,
        tool_key: str,
        response_text: str,
        read_set: set[str],
        query_text: str | None = None,
    ) -> ToolCacheEntry:
        with self._lock:
            snap = {gid: self.resources[gid].version_hash for gid in read_set if gid in self.resources}
            bmap = self.compute_bitmap(read_set)
            return self.semantic_tool_cache.put(
                tool_key=tool_key,
                query_text=query_text or tool_key,
                response_text=response_text,
                read_set=read_set,
                granule_bitmap=bmap,
                version_snapshot=snap,
                lease_epoch=self.lease_epoch,
            )

    def register_kv_block(self, desc: KVBlockDescriptor) -> None:
        with self._lock:
            desc.lease_epoch = self.lease_epoch
            self.kv_blocks.append(desc)

    def commit_granule_mutation(
        self,
        agent_id: str,
        granule_id: str,
        new_payload_text: str,
        new_version_hash: str | None = None,
        tau_kv: float = 0.12,
    ) -> dict[str, int]:
        """Atomically commit a Tier-1 granule write and synchronously invalidate Tier-2 & Tier-3 leases."""
        t0 = time.perf_counter_ns()
        with self._lock:
            res = self.resources[granule_id]
            if res.state == CoherenceState.MODIFIED_PENDING and res.exclusive_writer not in (None, agent_id):
                raise RuntimeError(f"Agent {agent_id!r} does not hold write lease on {granule_id!r}")
            digest = new_version_hash if new_version_hash is not None else sha256_hex16(new_payload_text)
            changed = digest != res.version_hash
            self.lease_epoch += 1
            epoch = self.lease_epoch

            res.payload_text = new_payload_text
            res.version_hash = digest
            if changed:
                res.version_num += 1
            res.lease_epoch = epoch
            res.state = CoherenceState.SHARED
            res.exclusive_writer = None
            res.shared_readers = {agent_id}

            tool_inv = 0
            kv_inv = 0
            kv_tainted = 0
            if changed:
                bmap = self.compute_bitmap({granule_id})
                tool_inv = self.semantic_tool_cache.invalidate_by_granules({granule_id}, bmap)
                kv_inv, kv_tainted = self.kv_pool.propagate_granule_mutation(granule_id, epoch, tau_kv=tau_kv)

        self.telemetry_latencies_us["write_invalidate"].append((time.perf_counter_ns() - t0) / 1000.0)
        return {
            "lease_epoch": epoch,
            "changed": int(changed),
            "tool_entries_invalidated": tool_inv,
            "kv_blocks_invalidated": kv_inv,
            "kv_blocks_tainted": kv_tainted,
        }

    def mutate_resource_and_propagate(
        self,
        granule_id: str,
        new_payload_text: str,
        influence_matrix: torch.Tensor,
        tau_kv: float,
        max_hops: int | None = None,
        agent_id: str = "collaborator",
    ) -> list[float]:
        """Mutate resource, invalidate Tier-2 ToolCache, and propagate trajectory KV taint DAG."""
        with self._lock:
            self.commit_granule_mutation(
                agent_id=agent_id,
                granule_id=granule_id,
                new_payload_text=new_payload_text,
                tau_kv=tau_kv,
            )
            source_indices = [b.block_idx for b in self.kv_blocks if granule_id in b.read_set]
            taint_scores = compute_transitive_taint(
                influence_matrix=influence_matrix,
                source_blocks=source_indices,
                max_hops=max_hops,
            )
            for b in self.kv_blocks:
                b.taint_score = taint_scores[b.block_idx]
                b.lease_epoch = self.lease_epoch
                if b.block_idx in source_indices:
                    b.state = CoherenceState.INVALID
                elif b.taint_score > tau_kv:
                    b.state = CoherenceState.TAINTED_STALE
                else:
                    b.state = CoherenceState.SHARED
            return taint_scores

    def compare_and_validate_commit(
        self,
        agent_id: str,
        version_snapshot: dict[str, str],
        block_ids: list[int],
        taint_by_granule: dict[str, dict[int, float]] | None = None,
        tau_act: float = 0.12,
    ) -> CommitValidationResult:
        """Theorem 2 Taint-Gated Compare-and-Validate Commit Guard.

        Verifies whether any granule read during the agent's trajectory mutated since
        `version_snapshot` was acquired, or is currently locked in `MODIFIED_PENDING`,
        and rejects silent action commits whenever `max_{b in block_ids} Taint(b, g) > tau_act`.
        """
        t0 = time.perf_counter_ns()
        with self._lock:
            stale_grans: list[str] = []
            for gid, snap_hash in version_snapshot.items():
                cur = self.resources.get(gid)
                if cur is None or cur.version_hash != snap_hash or cur.state == CoherenceState.MODIFIED_PENDING:
                    stale_grans.append(gid)

            if not stale_grans:
                res = CommitValidationResult(
                    allowed=True,
                    agent_id=agent_id,
                    validated_epoch=self.lease_epoch,
                    max_observed_taint=0.0,
                    tau_act=tau_act,
                    stale_granules=(),
                    tainted_blocks=(),
                    reason="all_granules_fresh",
                )
            else:
                max_taint = 0.0
                tainted_blks: set[int] = set()
                for gid in stale_grans:
                    # Check explicit taint map if supplied, else trajectory block descriptors
                    if taint_by_granule is not None and gid in taint_by_granule:
                        g_map = taint_by_granule[gid]
                        for bid in block_ids:
                            tv = float(g_map.get(bid, 0.0))
                            if tv > max_taint:
                                max_taint = tv
                            if tv > tau_act:
                                tainted_blks.add(bid)
                    else:
                        for b in self.kv_blocks:
                            if b.block_idx in block_ids:
                                tv = float(b.taint_score) if b.state != CoherenceState.INVALID else 1.0
                                if gid in b.read_set:
                                    tv = 1.0
                                if tv > max_taint:
                                    max_taint = tv
                                if tv > tau_act:
                                    tainted_blks.add(b.block_idx)

                allowed = len(tainted_blks) == 0 and max_taint <= tau_act
                res = CommitValidationResult(
                    allowed=allowed,
                    agent_id=agent_id,
                    validated_epoch=self.lease_epoch,
                    max_observed_taint=max_taint,
                    tau_act=tau_act,
                    stale_granules=tuple(stale_grans),
                    tainted_blocks=tuple(sorted(tainted_blks)),
                    reason="clean_below_tau_act" if allowed else "blocked_tainted_stale_dependency",
                )

        self.telemetry_latencies_us["commit_validate"].append((time.perf_counter_ns() - t0) / 1000.0)
        return res
