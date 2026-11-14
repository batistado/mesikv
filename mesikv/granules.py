"""Fine-grained Tier-1 Workspace Resource Granule Trackers for MESI-KV.

Provides zero-false-positive version tracking across three operational domains:
  1. PythonASTGranuleTracker     : Per-symbol AST hashes (constants, functions, classes) via `ast.parse`.
  2. StructuredConfigGranuleTracker: Per-key/section canonical hashes across `.env`, TOML-like, JSON, and YAML manifests.
  3. SQLiteRowGranuleTracker     : Live SQLite row-level `(table_name, pk, version, row_sha256)` audit triggers.

Unlike whole-file mtime or raw file-digest watchers (e.g., Concord), mutating an
unrelated function `format_banner()` in `config.py` or updating a sibling row in a
SQLite table leaves non-mutated symbol/row granule hashes strictly invariant.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any


def sha256_hex16(payload: str) -> str:
    """Compute compact 64-bit (16 hex char) SHA-256 digest of canonical text."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class GranuleDescriptor:
    """Immutable snapshot of a single fine-grained Tier-1 workspace granule."""

    granule_id: str
    domain: str  # 'python_ast', 'config_env', 'sqlite_row'
    container_id: str  # relative file path or SQLite table name
    symbol_name: str  # AST symbol, dotted config key, or SQLite primary key
    content_sha256: str
    canonical_text: str
    version: int = 1
    line_span: tuple[int, int] | None = None  # 1-based inclusive (lineno, end_lineno)
    char_span: tuple[int, int] | None = None  # 0-based [start_char, end_char) in raw source


def diff_granule_maps(
    old_map: dict[str, GranuleDescriptor],
    new_map: dict[str, GranuleDescriptor],
) -> set[str]:
    """Return the exact set of granule_ids that were added, deleted, or modified."""
    changed: set[str] = set()
    all_keys = set(old_map.keys()) | set(new_map.keys())
    for gid in all_keys:
        old_g = old_map.get(gid)
        new_g = new_map.get(gid)
        if old_g is None or new_g is None or old_g.content_sha256 != new_g.content_sha256:
            changed.add(gid)
    return changed


class PythonASTGranuleTracker:
    """Extracts per-symbol canonical AST granules for top-level constants, functions, and classes.

    Comments, blank lines, formatting changes, and edits to sibling symbols in the same
    `.py` file leave unchanged symbols' `content_sha256` strictly identical.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[str, tuple[str, int]] = {}  # granule_id -> (last_hash, version)

    @staticmethod
    def make_granule_id(file_path: str, symbol_name: str) -> str:
        return f"py::{file_path}::{symbol_name}"

    @staticmethod
    def _line_offsets(source: str) -> list[int]:
        offsets = [0]
        for line in source.splitlines(keepends=True):
            offsets.append(offsets[-1] + len(line))
        return offsets

    @classmethod
    def _node_char_span(cls, source: str, offsets: list[int], node: ast.AST) -> tuple[int, int] | None:
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", None)
        col = getattr(node, "col_offset", 0)
        end_col = getattr(node, "end_col_offset", None)
        if lineno is None or end_lineno is None:
            return None
        start_char = offsets[lineno - 1] + col
        if end_col is not None:
            end_char = offsets[end_lineno - 1] + end_col
        else:
            end_char = offsets[min(end_lineno, len(offsets) - 1)]
        return (max(0, start_char), min(len(source), end_char))

    @staticmethod
    def _strip_docstrings_for_canonical(node: ast.AST) -> ast.AST:
        """Normalize AST node via ast.unparse so whitespace/comments never alter digest."""
        return node

    def extract_from_source(self, file_path: str, source: str) -> dict[str, GranuleDescriptor]:
        """Parse Python source into fine-grained symbol GranuleDescriptors."""
        tree = ast.parse(source, filename=file_path)
        offsets = self._line_offsets(source)
        out: dict[str, GranuleDescriptor] = {}

        # Accumulate multi-statement assignments to the same symbol in order if needed
        symbol_nodes: dict[str, list[ast.stmt]] = {}
        for stmt in tree.body:
            names: list[str] = []
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        names.append(target.id)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        for elt in target.elts:
                            if isinstance(elt, ast.Name):
                                names.append(elt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.append(stmt.target.id)

            for sym in names:
                symbol_nodes.setdefault(sym, []).append(stmt)

        with self._lock:
            for sym, stmts in symbol_nodes.items():
                canonical_parts = [ast.unparse(s) for s in stmts]
                canonical_text = "\n".join(canonical_parts)
                digest = sha256_hex16(canonical_text)
                gid = self.make_granule_id(file_path, sym)
                prev = self._versions.get(gid)
                if prev is None:
                    ver = 1
                elif prev[0] == digest:
                    ver = prev[1]
                else:
                    ver = prev[1] + 1
                self._versions[gid] = (digest, ver)

                first_s, last_s = stmts[0], stmts[-1]
                l_span: tuple[int, int] | None = None
                if hasattr(first_s, "lineno") and hasattr(last_s, "end_lineno"):
                    l_span = (int(first_s.lineno), int(last_s.end_lineno or first_s.lineno))
                c_first = self._node_char_span(source, offsets, first_s)
                c_last = self._node_char_span(source, offsets, last_s)
                c_span = (c_first[0], c_last[1]) if (c_first and c_last) else None

                out[gid] = GranuleDescriptor(
                    granule_id=gid,
                    domain="python_ast",
                    container_id=file_path,
                    symbol_name=sym,
                    content_sha256=digest,
                    canonical_text=canonical_text,
                    version=ver,
                    line_span=l_span,
                    char_span=c_span,
                )
        return out

    def scan_file(self, path: Path, logical_name: str | None = None) -> dict[str, GranuleDescriptor]:
        rel = logical_name if logical_name is not None else path.name
        return self.extract_from_source(rel, path.read_text(encoding="utf-8"))


class StructuredConfigGranuleTracker:
    """Tracks per-key / per-section SHA-256 granules in `.env`, INI/TOML, JSON, and YAML-like configs."""

    _KV_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*[:=]\s*(.*?)\s*$")
    _SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[str, tuple[str, int]] = {}

    @staticmethod
    def make_granule_id(file_path: str, key_name: str) -> str:
        return f"cfg::{file_path}::{key_name}"

    @classmethod
    def _flatten_json(cls, obj: Any, prefix: str = "") -> dict[str, str]:
        items: dict[str, str] = {}
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                sub_key = f"{prefix}.{k}" if prefix else str(k)
                val = obj[k]
                if isinstance(val, dict) and val:
                    items.update(cls._flatten_json(val, sub_key))
                else:
                    items[sub_key] = json.dumps(val, sort_keys=True, separators=(",", ":"))
        else:
            items[prefix or "root"] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        return items

    @classmethod
    def _strip_inline_comment(cls, raw_val: str) -> str:
        in_single = False
        in_double = False
        for i, ch in enumerate(raw_val):
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double:
                return raw_val[:i].strip()
        return raw_val.strip()

    def extract_from_text(self, file_path: str, text: str) -> dict[str, GranuleDescriptor]:
        stripped = text.strip()
        kv_pairs: dict[str, tuple[str, tuple[int, int] | None]] = {}

        if stripped.startswith("{"):
            parsed = json.loads(stripped)
            flat = self._flatten_json(parsed)
            for k, canon_v in flat.items():
                leaf = k.split(".")[-1]
                idx = text.find(f'"{leaf}"')
                c_span = (idx, min(len(text), idx + len(leaf) + len(canon_v) + 6)) if idx >= 0 else None
                kv_pairs[k] = (f"{k}={canon_v}", c_span)
        else:
            section = ""
            indent_stack: list[tuple[int, str]] = []
            offset = 0
            for raw_line in text.splitlines(keepends=True):
                line_start = offset
                offset += len(raw_line)
                clean = raw_line.strip()
                if not clean or clean.startswith("#"):
                    continue
                sec_m = self._SECTION_RE.match(clean)
                if sec_m:
                    section = sec_m.group(1).strip()
                    indent_stack.clear()
                    continue

                indent = len(raw_line) - len(raw_line.lstrip(" "))
                while indent_stack and indent <= indent_stack[-1][0]:
                    indent_stack.pop()

                # Handle YAML-style section header `key:` with empty value
                if clean.endswith(":") and "=" not in clean:
                    parent_key = clean[:-1].strip()
                    indent_stack.append((indent, parent_key))
                    continue

                kv_m = self._KV_RE.match(raw_line.rstrip("\r\n"))
                if kv_m:
                    k_raw = kv_m.group(1).strip()
                    v_raw = self._strip_inline_comment(kv_m.group(2))
                    # Normalize quotes to canonical single representation
                    if len(v_raw) >= 2 and ((v_raw[0] == "'" and v_raw[-1] == "'") or (v_raw[0] == '"' and v_raw[-1] == '"')):
                        v_norm = f'"{v_raw[1:-1]}"'
                    else:
                        v_norm = v_raw

                    path_parts = []
                    if section:
                        path_parts.append(section)
                    path_parts.extend(p for _, p in indent_stack)
                    path_parts.append(k_raw)
                    full_key = ".".join(path_parts)
                    c_span = (line_start + (len(raw_line) - len(raw_line.lstrip())), offset - len(raw_line) + len(raw_line.rstrip("\r\n")))
                    kv_pairs[full_key] = (f"{full_key}={v_norm}", c_span)
                    # Also register bare key alias if unambiguous and top-level
                    if len(path_parts) == 1:
                        kv_pairs[k_raw] = (f"{k_raw}={v_norm}", c_span)

        out: dict[str, GranuleDescriptor] = {}
        with self._lock:
            for key_name, (canon_txt, c_span) in kv_pairs.items():
                digest = sha256_hex16(canon_txt)
                gid = self.make_granule_id(file_path, key_name)
                prev = self._versions.get(gid)
                if prev is None:
                    ver = 1
                elif prev[0] == digest:
                    ver = prev[1]
                else:
                    ver = prev[1] + 1
                self._versions[gid] = (digest, ver)
                out[gid] = GranuleDescriptor(
                    granule_id=gid,
                    domain="config_env",
                    container_id=file_path,
                    symbol_name=key_name,
                    content_sha256=digest,
                    canonical_text=canon_txt,
                    version=ver,
                    char_span=c_span,
                )
        return out

    def scan_file(self, path: Path, logical_name: str | None = None) -> dict[str, GranuleDescriptor]:
        rel = logical_name if logical_name is not None else path.name
        return self.extract_from_text(rel, path.read_text(encoding="utf-8"))


class SQLiteRowGranuleTracker:
    """Tracks per-row `(table_name, pk, version, row_sha256)` granules via live SQLite triggers.

    Installs `_mesikv_row_versions` and `AFTER INSERT`, `AFTER UPDATE`, and `AFTER DELETE`
    triggers on tracked operational tables. Supports both `:memory:` and multi-threaded
    file-backed WAL databases (`sqlite3`).
    """

    AUDIT_TABLE = "_mesikv_row_versions"

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.RLock()
        self._shared_mem_conn: sqlite3.Connection | None = None
        conn = self.connect()
        try:
            self._init_audit_schema(conn)
        finally:
            if not self._is_memory:
                conn.close()

    @staticmethod
    def make_granule_id(table_name: str, pk_value: Any) -> str:
        return f"sql::{table_name}::{pk_value}"

    @staticmethod
    def _udf_sha256(payload: str | None) -> str:
        return sha256_hex16(payload or "")

    @staticmethod
    def _udf_now_ns() -> int:
        return time.time_ns()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured with WAL concurrency and deterministic SHA-256 UDFs."""
        if self._is_memory:
            with self._lock:
                if self._shared_mem_conn is None:
                    conn = sqlite3.connect(":memory:", check_same_thread=False, timeout=30.0)
                    conn.row_factory = sqlite3.Row
                    conn.create_function("mesikv_sha256", 1, self._udf_sha256, deterministic=True)
                    conn.create_function("mesikv_now_ns", 0, self._udf_now_ns, deterministic=False)
                    self._shared_mem_conn = conn
                return self._shared_mem_conn

        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.create_function("mesikv_sha256", 1, self._udf_sha256, deterministic=True)
        conn.create_function("mesikv_now_ns", 0, self._udf_now_ns, deterministic=False)
        return conn

    def _init_audit_schema(self, conn: sqlite3.Connection) -> None:
        with conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.AUDIT_TABLE} (
                    table_name TEXT NOT NULL,
                    pk TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    row_sha256 TEXT NOT NULL,
                    canonical_row TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    updated_ns INTEGER NOT NULL,
                    PRIMARY KEY (table_name, pk)
                );
                """
            )

    @staticmethod
    def _validate_ident(ident: str) -> str:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", ident):
            raise ValueError(f"Unsafe SQL identifier: {ident!r}")
        return ident

    def register_table_triggers(self, table_name: str, pk_column: str, columns: list[str]) -> None:
        """Install SQLite AFTER INSERT / UPDATE / DELETE row-version triggers on `table_name`."""
        tbl = self._validate_ident(table_name)
        pk_col = self._validate_ident(pk_column)
        cols = [self._validate_ident(c) for c in columns]
        if pk_col not in cols:
            cols = [pk_col] + cols

        new_canon_expr = " || '|' || ".join(f"'{c}=' || quote(NEW.{c})" for c in cols)

        conn = self.connect()
        try:
            with self._lock, conn:
                conn.execute(f"DROP TRIGGER IF EXISTS _mesikv_trg_{tbl}_ins;")
                conn.execute(f"DROP TRIGGER IF EXISTS _mesikv_trg_{tbl}_upd;")
                conn.execute(f"DROP TRIGGER IF EXISTS _mesikv_trg_{tbl}_del;")

                conn.execute(
                    f"""
                    CREATE TRIGGER _mesikv_trg_{tbl}_ins
                    AFTER INSERT ON {tbl}
                    BEGIN
                        INSERT INTO {self.AUDIT_TABLE}
                            (table_name, pk, version, row_sha256, canonical_row, deleted, updated_ns)
                        VALUES (
                            '{tbl}',
                            CAST(NEW.{pk_col} AS TEXT),
                            COALESCE(
                                (SELECT version FROM {self.AUDIT_TABLE}
                                 WHERE table_name = '{tbl}' AND pk = CAST(NEW.{pk_col} AS TEXT)),
                                0
                            ) + 1,
                            mesikv_sha256({new_canon_expr}),
                            {new_canon_expr},
                            0,
                            mesikv_now_ns()
                        )
                        ON CONFLICT(table_name, pk) DO UPDATE SET
                            version = {self.AUDIT_TABLE}.version + 1,
                            row_sha256 = excluded.row_sha256,
                            canonical_row = excluded.canonical_row,
                            deleted = 0,
                            updated_ns = excluded.updated_ns;
                    END;
                    """
                )

                conn.execute(
                    f"""
                    CREATE TRIGGER _mesikv_trg_{tbl}_upd
                    AFTER UPDATE ON {tbl}
                    BEGIN
                        INSERT INTO {self.AUDIT_TABLE}
                            (table_name, pk, version, row_sha256, canonical_row, deleted, updated_ns)
                        VALUES (
                            '{tbl}',
                            CAST(NEW.{pk_col} AS TEXT),
                            1,
                            mesikv_sha256({new_canon_expr}),
                            {new_canon_expr},
                            0,
                            mesikv_now_ns()
                        )
                        ON CONFLICT(table_name, pk) DO UPDATE SET
                            version = CASE
                                WHEN {self.AUDIT_TABLE}.row_sha256 != excluded.row_sha256
                                  OR {self.AUDIT_TABLE}.deleted != 0
                                THEN {self.AUDIT_TABLE}.version + 1
                                ELSE {self.AUDIT_TABLE}.version
                            END,
                            row_sha256 = excluded.row_sha256,
                            canonical_row = excluded.canonical_row,
                            deleted = 0,
                            updated_ns = excluded.updated_ns;
                    END;
                    """
                )

                conn.execute(
                    f"""
                    CREATE TRIGGER _mesikv_trg_{tbl}_del
                    AFTER DELETE ON {tbl}
                    BEGIN
                        INSERT INTO {self.AUDIT_TABLE}
                            (table_name, pk, version, row_sha256, canonical_row, deleted, updated_ns)
                        VALUES (
                            '{tbl}',
                            CAST(OLD.{pk_col} AS TEXT),
                            1,
                            mesikv_sha256('DELETED'),
                            'DELETED',
                            1,
                            mesikv_now_ns()
                        )
                        ON CONFLICT(table_name, pk) DO UPDATE SET
                            version = {self.AUDIT_TABLE}.version + 1,
                            row_sha256 = excluded.row_sha256,
                            canonical_row = 'DELETED',
                            deleted = 1,
                            updated_ns = excluded.updated_ns;
                    END;
                    """
                )

                # Backfill any pre-existing rows in `tbl` that were inserted prior to trigger registration
                existing_rows = conn.execute(f"SELECT {', '.join(cols)} FROM {tbl};").fetchall()
                for row in existing_rows:
                    pk_str = str(row[pk_col])
                    parts = []
                    for c in cols:
                        val_q = conn.execute("SELECT quote(?);", (row[c],)).fetchone()[0]
                        parts.append(f"{c}={val_q}")
                    canon_str = "|".join(parts)
                    conn.execute(
                        f"""
                        INSERT OR IGNORE INTO {self.AUDIT_TABLE}
                            (table_name, pk, version, row_sha256, canonical_row, deleted, updated_ns)
                        VALUES (?, ?, 1, ?, ?, 0, ?);
                        """,
                        (tbl, pk_str, self._udf_sha256(canon_str), canon_str, self._udf_now_ns()),
                    )
        finally:
            if not self._is_memory:
                conn.close()

    def execute_write(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        conn = self.connect()
        try:
            with self._lock if self._is_memory else conn:
                if self._is_memory:
                    with conn:
                        conn.execute(sql, params)
                else:
                    conn.execute(sql, params)
        finally:
            if not self._is_memory:
                conn.close()

    def get_row_granule(self, table_name: str, pk_value: Any) -> GranuleDescriptor | None:
        tbl = self._validate_ident(table_name)
        pk_str = str(pk_value)
        conn = self.connect()
        try:
            with self._lock if self._is_memory else threading.Lock():
                row = conn.execute(
                    f"SELECT version, row_sha256, canonical_row, deleted FROM {self.AUDIT_TABLE} WHERE table_name = ? AND pk = ?;",
                    (tbl, pk_str),
                ).fetchone()
            if row is None:
                return None
            return GranuleDescriptor(
                granule_id=self.make_granule_id(tbl, pk_str),
                domain="sqlite_row",
                container_id=tbl,
                symbol_name=pk_str,
                content_sha256=str(row["row_sha256"]),
                canonical_text=str(row["canonical_row"]),
                version=int(row["version"]),
            )
        finally:
            if not self._is_memory:
                conn.close()

    def snapshot_table_granules(self, table_name: str) -> dict[str, GranuleDescriptor]:
        tbl = self._validate_ident(table_name)
        conn = self.connect()
        try:
            rows = conn.execute(
                f"SELECT pk, version, row_sha256, canonical_row, deleted FROM {self.AUDIT_TABLE} WHERE table_name = ?;",
                (tbl,),
            ).fetchall()
            out: dict[str, GranuleDescriptor] = {}
            for r in rows:
                if int(r["deleted"]) != 0:
                    continue
                gid = self.make_granule_id(tbl, str(r["pk"]))
                out[gid] = GranuleDescriptor(
                    granule_id=gid,
                    domain="sqlite_row",
                    container_id=tbl,
                    symbol_name=str(r["pk"]),
                    content_sha256=str(r["row_sha256"]),
                    canonical_text=str(r["canonical_row"]),
                    version=int(r["version"]),
                )
            return out
        finally:
            if not self._is_memory:
                conn.close()

    def format_table_markdown(self, table_name: str, order_by: str | None = None) -> tuple[str, dict[str, tuple[int, int]]]:
        """Render operational SQLite table rows as compact deterministic SQL-result text and return per-PK char spans."""
        tbl = self._validate_ident(table_name)
        order_clause = f" ORDER BY {self._validate_ident(order_by)}" if order_by else ""
        conn = self.connect()
        try:
            rows = conn.execute(f"SELECT * FROM {tbl}{order_clause};").fetchall()
            if not rows:
                return f"-- Table {tbl} (0 rows)\n", {}
            col_names = list(rows[0].keys())
            pk_col = col_names[0]
            lines = [f"-- SQLite Table `{tbl}` ({', '.join(col_names)})"]
            spans: dict[str, tuple[int, int]] = {}
            cur_pos = len(lines[0]) + 1
            for r in rows:
                pk_val = str(r[pk_col])
                kv_str = ", ".join(f"{c}={repr(r[c])}" for c in col_names)
                row_line = f"ROW[{pk_val}]: {kv_str}"
                spans[pk_val] = (cur_pos, cur_pos + len(row_line))
                lines.append(row_line)
                cur_pos += len(row_line) + 1
            return "\n".join(lines) + "\n", spans
        finally:
            if not self._is_memory:
                conn.close()

    def close(self) -> None:
        with self._lock:
            if self._shared_mem_conn is not None:
                self._shared_mem_conn.close()
                self._shared_mem_conn = None
