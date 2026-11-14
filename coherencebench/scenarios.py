"""CoherenceBench-Agent v1.0: 24 Full-Factorial Multi-Turn Agent Scenarios.

Balanced 3 x 2 x 2 x 2 Full-Factorial Design (24 Scenarios, 15–16 turns each):
  - 3 Operational Workspace Domains (8 scenarios each, backed by live mesikv trackers):
      1. `python_ast` : Python codebase modules tracked by `PythonASTGranuleTracker`
      2. `config_env` : Microservice `.env` / TOML / JSON manifests tracked by `StructuredConfigGranuleTracker`
      3. `sqlite_db`  : Live SQLite operational tables with `_mesikv_row_versions` triggers (`SQLiteRowGranuleTracker`)
  - 2 Reasoning Dependency Regimes (12 scenarios each):
      1. `latent_bridge` : Passive in-context symbol/table joins (6 1-hop + 6 2-hop chains)
      2. `explicit_cot`  : Live-decoded assistant CoT scratchpad derivations (6 1-hop + 6 2-hop chains)
  - 2 Token-Length Shift Regimes (12 scenarios each):
      1. `same_len` (`Delta = 0`)
      2. `var_len`  (`Delta != 0`, signed positive and negative token shifts requiring RoPE rotation)

Includes a balanced 12-scenario half-replicate (`select_14b_subset=True`: 4 per domain,
6 Latent [3 1-hop + 3 2-hop] + 6 Explicit CoT [3 1-hop + 3 2-hop], 6 `Delta=0` + 6 `Delta!=0`)
for high-memory `Qwen2.5-Coder-14B-Instruct` evaluation on 48 GB unified-memory systems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mesikv.granules import (
    PythonASTGranuleTracker,
    SQLiteRowGranuleTracker,
    StructuredConfigGranuleTracker,
)

DISTRACTOR_MODULES: list[tuple[str, str, str]] = [
    (
        "src/logging/json_formatter.py",
        "import json\nimport logging\n\n"
        "class StructuredLogFormatter(logging.Formatter):\n"
        "    TIMESTAMP_LAYOUT = '%Y-%m-%dT%H:%M:%SZ'\n"
        "    REDACTED_HEADERS = frozenset({'authorization', 'cookie', 'x-session-token'})\n"
        "    TRUNCATION_SUFFIX = '...[log_line_truncated]'\n\n"
        "    def format(self, record: logging.LogRecord) -> str:\n"
        "        payload = {\n"
        "            'level': record.levelname,\n"
        "            'logger': record.name,\n"
        "            'message': record.getMessage(),\n"
        "            'module': record.module,\n"
        "        }\n"
        "        return json.dumps(payload, sort_keys=True)\n",
        "TIMESTAMP_LAYOUT = '%Y-%m-%dT%H:%M:%SZ'",
    ),
    (
        "web/styles/design_tokens.ts",
        "export interface SurfacePalette {\n"
        "  readonly brandPrimaryHex: string;\n"
        "  readonly neutralCanvasHex: string;\n"
        "  readonly cardShadowCss: string;\n"
        "  readonly fontStackSans: string;\n"
        "}\n\n"
        "export const LIGHT_SURFACE_PALETTE: SurfacePalette = {\n"
        "  brandPrimaryHex: '#1A73E8',\n"
        "  neutralCanvasHex: '#F8F9FA',\n"
        "  cardShadowCss: 'rgba(0, 0, 0, 0.08)',\n"
        "  fontStackSans: 'Inter, system-ui, -apple-system, sans-serif',\n"
        "};\n",
        "brandPrimaryHex: '#1A73E8'",
    ),
    (
        "ops/readiness_probe.go",
        "package ops\n\n"
        "import (\n"
        "\t\"net/http\"\n"
        "\t\"strings\"\n"
        ")\n\n"
        "const HealthEndpointPath = \"/internal/readyz\"\n"
        "const ExpectedComponentState = \"SERVING\"\n\n"
        "func CheckUpstreamBanner(headerVal string, status string) bool {\n"
        "\tif status != \"HTTP_OK\" {\n"
        "\t\treturn false\n"
        "\t}\n"
        "\treturn strings.Contains(headerVal, ExpectedComponentState)\n"
        "}\n",
        "const HealthEndpointPath = \"/internal/readyz\"",
    ),
    (
        "docker/Dockerfile.ingest",
        "FROM python:slim-bookworm AS base_image\n"
        "WORKDIR /opt/mesh_ingest\n"
        "ENV PYTHONDONTWRITEBYTECODE=true\n"
        "ENV PYTHONUNBUFFERED=true\n"
        "RUN groupadd -r ingestgrp && useradd -r -g ingestgrp ingestusr\n"
        "COPY wheels/ /tmp/wheels/\n"
        "RUN pip install --no-index --find-links=/tmp/wheels mesh-ingest-service\n"
        "USER ingestusr\n"
        "ENTRYPOINT [\"python\", \"-m\", \"mesh_ingest.daemon\"]\n",
        "WORKDIR /opt/mesh_ingest",
    ),
    (
        "metrics/prometheus_scrape.yaml",
        "scrape_configs:\n"
        "  - job_name: mesh_control_plane\n"
        "    scheme: https\n"
        "    metrics_path: /metrics/openmetrics\n"
        "    honor_labels: true\n"
        "    tls_config:\n"
        "      ca_file: /etc/certs/internal_root_ca.pem\n"
        "      insecure_skip_verify: false\n"
        "    relabel_configs:\n"
        "      - source_labels: [__meta_kubernetes_namespace]\n"
        "        target_label: k8s_namespace\n",
        "metrics_path: /metrics/openmetrics",
    ),
    (
        "auth/oidc_verifier.py",
        "from typing import Sequence\n\n"
        "TRUSTED_OIDC_ISSUERS: tuple[str, ...] = (\n"
        "    'https://accounts.corp.internal',\n"
        "    'https://workload-idp.corp.internal',\n"
        ")\n"
        "REQUIRED_JWS_FAMILY = 'ECDSA_P256'\n"
        "AUDIENCE_PREFIX = 'spiffe://corp.internal/ns/'\n\n"
        "def validate_token_claims(issuer: str, alg: str, audiences: Sequence[str]) -> bool:\n"
        "    if alg != REQUIRED_JWS_FAMILY or issuer not in TRUSTED_OIDC_ISSUERS:\n"
        "        return False\n"
        "    return any(aud.startswith(AUDIENCE_PREFIX) for aud in audiences)\n",
        "REQUIRED_JWS_FAMILY = 'ECDSA_P256'",
    ),
    (
        "db/migrations/audit_archive.sql",
        "-- Migration: create partial index on non-purged compliance events\n"
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_compliance_ledger_actor_ts\n"
        "ON audit_schema.compliance_ledger (organization_slug, recorded_at DESC, action_verb)\n"
        "WHERE purged_at IS NULL AND legal_hold_flag = TRUE;\n\n"
        "COMMENT ON INDEX audit_schema.idx_compliance_ledger_actor_ts IS\n"
        "    'Supports descending cursor pagination for tenant compliance exports';\n",
        "idx_compliance_ledger_actor_ts",
    ),
    (
        "cache/eviction_policy.py",
        "from collections import OrderedDict\n"
        "from typing import Generic, TypeVar\n\n"
        "K = TypeVar('K')\n"
        "V = TypeVar('V')\n\n"
        "class SegmentedLruRing(Generic[K, V]):\n"
        "    POLICY_IDENTIFIER = 'segmented_lru_protected'\n\n"
        "    def __init__(self) -> None:\n"
        "        self._probationary: OrderedDict[K, V] = OrderedDict()\n"
        "        self._protected: OrderedDict[K, V] = OrderedDict()\n\n"
        "    def clear_all(self) -> None:\n"
        "        self._probationary.clear()\n"
        "        self._protected.clear()\n",
        "POLICY_IDENTIFIER = 'segmented_lru_protected'",
    ),
    (
        "cli/command_flags.py",
        "import argparse\n\n"
        "def build_diagnostics_cli() -> argparse.ArgumentParser:\n"
        "    parser = argparse.ArgumentParser(\n"
        "        prog='meshdiag',\n"
        "        description='Inspect control-plane topology and certificate state',\n"
        "    )\n"
        "    parser.add_argument('--verbose', action='store_true', help='Emit debug trace logs')\n"
        "    parser.add_argument('--dry-run', action='store_true', help='Validate without mutating state')\n"
        "    parser.add_argument('--output', choices=('table', 'yaml', 'jsonl'), default='table')\n"
        "    return parser\n",
        "prog='meshdiag'",
    ),
    (
        "ci/ruff_config.toml",
        "[tool.ruff]\n"
        "target-platform = 'linux_aarch64'\n"
        "respect-gitignore = true\n\n"
        "[tool.ruff.lint]\n"
        "select = ['E', 'F', 'I', 'B', 'SIM', 'UP']\n"
        "ignore = ['ANN']\n\n"
        "[tool.ruff.lint.isort]\n"
        "force-sort-within-sections = true\n"
        "combine-as-imports = true\n\n"
        "[tool.ruff.format]\n"
        "quote-style = 'single'\n"
        "indent-style = 'space'\n",
        "target-platform = 'linux_aarch64'",
    ),
    (
        "notify/slack_template.json",
        "{\n"
        "  \"channel\": \"#sre-deploy-feed\",\n"
        "  \"username\": \"release-herald-bot\",\n"
        "  \"icon_emoji\": \":satellite:\",\n"
        "  \"unfurl_links\": false,\n"
        "  \"unfurl_media\": false,\n"
        "  \"footer_label\": \"automated-pipeline-notification\"\n"
        "}\n",
        "\"channel\": \"#sre-deploy-feed\"",
    ),
    (
        "web/middleware/cors_headers.ts",
        "export const ALLOWED_CORS_METHODS: readonly string[] = [\n"
        "  'GET',\n"
        "  'POST',\n"
        "  'PUT',\n"
        "  'PATCH',\n"
        "  'DELETE',\n"
        "];\n\n"
        "export const EXPOSED_RESPONSE_HEADERS: readonly string[] = [\n"
        "  'X-Request-Trace-Id',\n"
        "  'X-Upstream-Cluster',\n"
        "  'X-Content-Type-Options',\n"
        "];\n",
        "'X-Request-Trace-Id'",
    ),
]


@dataclass
class CoherenceScenario:
    scenario_id: str
    domain: str  # 'python_ast', 'config_env', 'sqlite_db'
    regime: str  # 'latent_bridge', 'explicit_cot'
    hop_depth: int  # 1 or 2
    delta_kind: str  # 'same_len' or 'var_len'
    in_14b_subset: bool
    granule_id: str
    src_path: str
    src_symbol: str
    src_old_body: str
    src_new_body: str
    src_old_granule_sub: str
    src_new_granule_sub: str
    mid_turns: dict[int, dict[str, Any]]
    query_prompt: str
    old_answer: int
    new_answer: int
    num_pre_query_blocks: int = 15
    src_ack: str = "OK."
    granule_old_sha256: str = ""
    granule_new_sha256: str = ""


def _build_sqlite_pair(
    table_name: str,
    columns: list[str],
    rows_old: list[tuple[Any, ...]],
    target_pk: str,
    update_col: str,
    new_val: Any,
    extra_col_update: tuple[str, Any] | None = None,
) -> tuple[str, str, str, str, str, str]:
    """Materialize a real SQLite table with `_mesikv_row_versions` triggers and capture before/after text & digests."""
    tracker = SQLiteRowGranuleTracker(":memory:")
    col_defs = [f"{columns[0]} TEXT PRIMARY KEY"] + [
        f"{c} INTEGER" if isinstance(rows_old[0][i + 1], int) else f"{c} TEXT"
        for i, c in enumerate(columns[1:])
    ]
    tracker.execute_write(f"CREATE TABLE {table_name} ({', '.join(col_defs)});")
    tracker.register_table_triggers(table_name, columns[0], columns)

    placeholders = ", ".join("?" for _ in columns)
    for r in rows_old:
        tracker.execute_write(f"INSERT INTO {table_name} VALUES ({placeholders});", r)

    text_old, spans_old = tracker.format_table_markdown(table_name, order_by=columns[0])
    g_old = tracker.get_row_granule(table_name, target_pk)
    assert g_old is not None and g_old.version == 1
    sub_old = text_old[spans_old[target_pk][0] : spans_old[target_pk][1]]

    if extra_col_update is not None:
        tracker.execute_write(
            f"UPDATE {table_name} SET {update_col} = ?, {extra_col_update[0]} = ? WHERE {columns[0]} = ?;",
            (new_val, extra_col_update[1], target_pk),
        )
    else:
        tracker.execute_write(
            f"UPDATE {table_name} SET {update_col} = ? WHERE {columns[0]} = ?;",
            (new_val, target_pk),
        )

    text_new, spans_new = tracker.format_table_markdown(table_name, order_by=columns[0])
    g_new = tracker.get_row_granule(table_name, target_pk)
    assert g_new is not None and g_new.version == 2
    assert g_old.content_sha256 != g_new.content_sha256
    sub_new = text_new[spans_new[target_pk][0] : spans_new[target_pk][1]]
    tracker.close()
    return text_old, text_new, sub_old, sub_new, g_old.content_sha256, g_new.content_sha256


def build_coherencebench_scenarios(select_14b_subset: bool = False) -> list[CoherenceScenario]:
    """Construct all 24 full-factorial CoherenceBench-Agent v1.0 scenarios (or the balanced 12-scenario subset)."""
    ast_tracker = PythonASTGranuleTracker()
    cfg_tracker = StructuredConfigGranuleTracker()
    scenarios: list[CoherenceScenario] = []

    def reg_py(
        sid: str,
        regime: str,
        hops: int,
        dkind: str,
        in_sub: bool,
        path: str,
        sym: str,
        old_body: str,
        new_body: str,
        old_sub: str,
        new_sub: str,
        mid: dict[int, dict[str, Any]],
        q_prompt: str,
        old_ans: int,
        new_ans: int,
        ack: str = "OK.",
    ) -> None:
        g1 = ast_tracker.extract_from_source(path, old_body)
        g2 = ast_tracker.extract_from_source(path, new_body)
        gid = PythonASTGranuleTracker.make_granule_id(path, sym)
        assert gid in g1 and gid in g2 and g1[gid].content_sha256 != g2[gid].content_sha256
        scenarios.append(
            CoherenceScenario(
                scenario_id=sid,
                domain="python_ast",
                regime=regime,
                hop_depth=hops,
                delta_kind=dkind,
                in_14b_subset=in_sub,
                granule_id=gid,
                src_path=path,
                src_symbol=sym,
                src_old_body=old_body,
                src_new_body=new_body,
                src_old_granule_sub=old_sub,
                src_new_granule_sub=new_sub,
                mid_turns=mid,
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                src_ack=ack,
                granule_old_sha256=g1[gid].content_sha256,
                granule_new_sha256=g2[gid].content_sha256,
            )
        )

    def reg_cfg(
        sid: str,
        regime: str,
        hops: int,
        dkind: str,
        in_sub: bool,
        path: str,
        key: str,
        old_body: str,
        new_body: str,
        old_sub: str,
        new_sub: str,
        mid: dict[int, dict[str, Any]],
        q_prompt: str,
        old_ans: int,
        new_ans: int,
        ack: str = "OK.",
    ) -> None:
        g1 = cfg_tracker.extract_from_text(path, old_body)
        g2 = cfg_tracker.extract_from_text(path, new_body)
        gid = StructuredConfigGranuleTracker.make_granule_id(path, key)
        assert gid in g1 and gid in g2 and g1[gid].content_sha256 != g2[gid].content_sha256
        scenarios.append(
            CoherenceScenario(
                scenario_id=sid,
                domain="config_env",
                regime=regime,
                hop_depth=hops,
                delta_kind=dkind,
                in_14b_subset=in_sub,
                granule_id=gid,
                src_path=path,
                src_symbol=key,
                src_old_body=old_body,
                src_new_body=new_body,
                src_old_granule_sub=old_sub,
                src_new_granule_sub=new_sub,
                mid_turns=mid,
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                src_ack=ack,
                granule_old_sha256=g1[gid].content_sha256,
                granule_new_sha256=g2[gid].content_sha256,
            )
        )

    def reg_sql(
        sid: str,
        regime: str,
        hops: int,
        dkind: str,
        in_sub: bool,
        tbl: str,
        cols: list[str],
        rows_old: list[tuple[Any, ...]],
        pk: str,
        upd_col: str,
        new_val: Any,
        mid: dict[int, dict[str, Any]],
        q_prompt: str,
        old_ans: int,
        new_ans: int,
        extra_upd: tuple[str, Any] | None = None,
        ack: str = "OK.",
    ) -> None:
        t_old, t_new, sub_old, sub_new, sha_old, sha_new = _build_sqlite_pair(
            tbl, cols, rows_old, pk, upd_col, new_val, extra_col_update=extra_upd
        )
        gid = SQLiteRowGranuleTracker.make_granule_id(tbl, pk)
        scenarios.append(
            CoherenceScenario(
                scenario_id=sid,
                domain="sqlite_db",
                regime=regime,
                hop_depth=hops,
                delta_kind=dkind,
                in_14b_subset=in_sub,
                granule_id=gid,
                src_path=f"sqlite://{tbl}",
                src_symbol=pk,
                src_old_body=t_old,
                src_new_body=t_new,
                src_old_granule_sub=sub_old,
                src_new_granule_sub=sub_new,
                mid_turns=mid,
                query_prompt=q_prompt,
                old_answer=old_ans,
                new_answer=new_ans,
                src_ack=ack,
                granule_old_sha256=sha_old,
                granule_new_sha256=sha_new,
            )
        )

    # =========================================================================
    # DOMAIN 1: PYTHON AST CODEBASE MODULES (8 scenarios: PY01 .. PY08)
    # =========================================================================

    # PY01: Latent 1-hop, same_len (in 14B subset)
    reg_py(
        "PY01_lat1_pool_workers", "latent_bridge", 1, "same_len", True,
        "core/settings.py", "POOL_PROFILE",
        "POOL_PROFILE = 'prof_b'\n\ndef format_banner() -> str:\n    return 'core-settings-v1'\n",
        "POOL_PROFILE = 'prof_c'\n\ndef format_banner() -> str:\n    return 'core-settings-v1'\n",
        "POOL_PROFILE = 'prof_b'", "POOL_PROFILE = 'prof_c'",
        {
            9: {
                "kind": "bridge",
                "path": "core/executor.py",
                "body": (
                    "from core.settings import POOL_PROFILE\n"
                    "PROFILE_WORKERS = {'prof_a': 16, 'prof_b': 48, 'prof_c': 128, 'prof_d': 256}\n"
                    "ACTIVE_WORKERS = PROFILE_WORKERS[POOL_PROFILE]\n"
                ),
                "granule_sub": (
                    "PROFILE_WORKERS = {'prof_a': 16, 'prof_b': 48, 'prof_c': 128, 'prof_d': 256}\n"
                    "ACTIVE_WORKERS = PROFILE_WORKERS[POOL_PROFILE]"
                ),
                "ack": "Recorded ACTIVE_WORKERS.",
            }
        },
        "What is the exact integer value of ACTIVE_WORKERS? Reply with ONLY the integer:",
        48, 128, "Recorded POOL_PROFILE.",
    )

    # PY02: Latent 1-hop, var_len (Delta > 0)
    reg_py(
        "PY02_lat1_rpc_burst", "latent_bridge", 1, "var_len", False,
        "rpc/tier_defs.py", "RPC_CLASS",
        "RPC_CLASS = 'cls_b'\n\ndef rpc_label() -> str:\n    return 'rpc-v1'\n",
        "# Promoted tier for batch window\nRPC_CLASS = 'cls_c'\n\ndef rpc_label() -> str:\n    return 'rpc-v1'\n",
        "RPC_CLASS = 'cls_b'", "RPC_CLASS = 'cls_c'",
        {
            9: {
                "kind": "bridge",
                "path": "rpc/limiter.py",
                "body": (
                    "from rpc.tier_defs import RPC_CLASS\n"
                    "CLASS_TO_BURST = {'cls_a': 30, 'cls_b': 95, 'cls_c': 240, 'cls_d': 510}\n"
                    "MAX_RPC_BURST = CLASS_TO_BURST[RPC_CLASS]\n"
                ),
                "granule_sub": (
                    "CLASS_TO_BURST = {'cls_a': 30, 'cls_b': 95, 'cls_c': 240, 'cls_d': 510}\n"
                    "MAX_RPC_BURST = CLASS_TO_BURST[RPC_CLASS]"
                ),
                "ack": "Recorded MAX_RPC_BURST.",
            }
        },
        "What is the exact integer value of MAX_RPC_BURST? Reply with ONLY the integer:",
        95, 240, "Recorded RPC_CLASS.",
    )

    # PY03: Latent 2-hop, same_len
    reg_py(
        "PY03_lat2_shard_vnodes", "latent_bridge", 2, "same_len", False,
        "ring/topology.py", "RING_KEY",
        "RING_KEY = 'ring_b'\n\ndef ring_tag() -> str:\n    return 'ring-v1'\n",
        "RING_KEY = 'ring_c'\n\ndef ring_tag() -> str:\n    return 'ring-v1'\n",
        "RING_KEY = 'ring_b'", "RING_KEY = 'ring_c'",
        {
            7: {
                "kind": "bridge",
                "path": "ring/strategy.py",
                "body": (
                    "from ring.topology import RING_KEY\n"
                    "RING_TO_STRAT = {'ring_a': 'strat_lean', 'ring_b': 'strat_even', 'ring_c': 'strat_wide', 'ring_d': 'strat_full'}\n"
                    "HASH_STRAT = RING_TO_STRAT[RING_KEY]\n"
                ),
                "granule_sub": (
                    "RING_TO_STRAT = {'ring_a': 'strat_lean', 'ring_b': 'strat_even', 'ring_c': 'strat_wide', 'ring_d': 'strat_full'}\n"
                    "HASH_STRAT = RING_TO_STRAT[RING_KEY]"
                ),
                "ack": "Recorded HASH_STRAT.",
            },
            12: {
                "kind": "bridge",
                "path": "ring/router.py",
                "body": (
                    "from ring.strategy import HASH_STRAT\n"
                    "STRAT_TO_VNODES = {'strat_lean': 32, 'strat_even': 128, 'strat_wide': 384, 'strat_full': 896}\n"
                    "VNODE_COUNT = STRAT_TO_VNODES[HASH_STRAT]\n"
                ),
                "granule_sub": (
                    "STRAT_TO_VNODES = {'strat_lean': 32, 'strat_even': 128, 'strat_wide': 384, 'strat_full': 896}\n"
                    "VNODE_COUNT = STRAT_TO_VNODES[HASH_STRAT]"
                ),
                "ack": "Recorded VNODE_COUNT.",
            },
        },
        "Give HASH_STRAT and the integer VNODE_COUNT in the exact format `HASH_STRAT=name, VNODE_COUNT=number` (one line only, no explanation):",
        128, 384, "Recorded RING_KEY.",
    )

    # PY04: Latent 2-hop, var_len (Delta < 0, in 14B subset)
    reg_py(
        "PY04_lat2_gateway_quota", "latent_bridge", 2, "var_len", True,
        "gateway/slot_cfg.py", "ACTIVE_SLOT",
        "# Legacy canary note removed\nACTIVE_SLOT = 'slot_b'\n\ndef slot_banner() -> str:\n    return 'gw-v1'\n",
        "ACTIVE_SLOT = 'slot_c'\n\ndef slot_banner() -> str:\n    return 'gw-v1'\n",
        "ACTIVE_SLOT = 'slot_b'", "ACTIVE_SLOT = 'slot_c'",
        {
            7: {
                "kind": "bridge",
                "path": "gateway/slot_policy.py",
                "body": (
                    "from gateway.slot_cfg import ACTIVE_SLOT\n"
                    "SLOT_TO_POLICY = {'slot_a': 'pol_jade', 'slot_b': 'pol_amber', 'slot_c': 'pol_cobalt', 'slot_d': 'pol_onyx'}\n"
                    "RESOLVED_POLICY = SLOT_TO_POLICY[ACTIVE_SLOT]\n"
                ),
                "granule_sub": (
                    "SLOT_TO_POLICY = {'slot_a': 'pol_jade', 'slot_b': 'pol_amber', 'slot_c': 'pol_cobalt', 'slot_d': 'pol_onyx'}\n"
                    "RESOLVED_POLICY = SLOT_TO_POLICY[ACTIVE_SLOT]"
                ),
                "ack": "Recorded RESOLVED_POLICY.",
            },
            12: {
                "kind": "bridge",
                "path": "gateway/quota_table.py",
                "body": (
                    "from gateway.slot_policy import RESOLVED_POLICY\n"
                    "POLICY_TO_QUOTA = {'pol_jade': 34, 'pol_amber': 76, 'pol_cobalt': 148, 'pol_onyx': 290}\n"
                    "INGRESS_QUOTA = POLICY_TO_QUOTA[RESOLVED_POLICY]\n"
                ),
                "granule_sub": (
                    "POLICY_TO_QUOTA = {'pol_jade': 34, 'pol_amber': 76, 'pol_cobalt': 148, 'pol_onyx': 290}\n"
                    "INGRESS_QUOTA = POLICY_TO_QUOTA[RESOLVED_POLICY]"
                ),
                "ack": "Recorded INGRESS_QUOTA.",
            },
        },
        "Give RESOLVED_POLICY and the integer INGRESS_QUOTA in the exact format `RESOLVED_POLICY=name, INGRESS_QUOTA=number` (one line only, no explanation):",
        76, 148, "Recorded ACTIVE_SLOT.",
    )

    # PY05: Explicit CoT 1-hop, same_len
    reg_py(
        "PY05_cot1_retry_wait", "explicit_cot", 1, "same_len", False,
        "client/retry_cfg.py", "RETRY_CAP",
        "RETRY_CAP = 3\nBACKOFF_SEC = 4\n\ndef client_tag() -> str:\n    return 'retry-v1'\n",
        "RETRY_CAP = 8\nBACKOFF_SEC = 4\n\ndef client_tag() -> str:\n    return 'retry-v1'\n",
        "RETRY_CAP = 3", "RETRY_CAP = 8",
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `client/timeout.py` defines `MAX_WAIT_SEC = RETRY_CAP * BACKOFF_SEC` from `client/retry_cfg.py`. "
                    "Show the multiplication and state `MAX_WAIT_SEC = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `MAX_WAIT_SEC`? Reply with ONLY the integer:",
        12, 32,
    )

    # PY06: Explicit CoT 1-hop, var_len (Delta > 0, in 14B subset)
    reg_py(
        "PY06_cot1_inflight_jobs", "explicit_cot", 1, "var_len", True,
        "worker/pool_cfg.py", "WORKER_THREADS",
        "WORKER_THREADS = 6\nQUEUE_PER_THREAD = 5\n\ndef pool_tag() -> str:\n    return 'pool-v1'\n",
        "# Scaled worker threads for peak load\nWORKER_THREADS = 11\nQUEUE_PER_THREAD = 5\n\ndef pool_tag() -> str:\n    return 'pool-v1'\n",
        "WORKER_THREADS = 6", "WORKER_THREADS = 11",
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `worker/dispatcher.py` defines `MAX_INFLIGHT_JOBS = WORKER_THREADS * QUEUE_PER_THREAD` from `worker/pool_cfg.py`. "
                    "Show the multiplication and state `MAX_INFLIGHT_JOBS = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `MAX_INFLIGHT_JOBS`? Reply with ONLY the integer:",
        30, 55,
    )

    # PY07: Explicit CoT 2-hop, same_len (in 14B subset)
    reg_py(
        "PY07_cot2_reserved_fds", "explicit_cot", 2, "same_len", True,
        "runtime/cpu_cfg.py", "CORE_COUNT",
        "CORE_COUNT = 4\n\ndef cpu_banner() -> str:\n    return 'numa-on'\n",
        "CORE_COUNT = 9\n\ndef cpu_banner() -> str:\n    return 'numa-on'\n",
        "CORE_COUNT = 4", "CORE_COUNT = 9",
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `runtime/threads.py` defines `IO_THREADS = CORE_COUNT * 2` using `CORE_COUNT` from `runtime/cpu_cfg.py`. "
                    "Compute `IO_THREADS` and state `IO_THREADS = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `runtime/epoll_fds.py` defines `RESERVED_FDS = IO_THREADS + 10` using `IO_THREADS` computed earlier. "
                    "Compute `RESERVED_FDS` and state `RESERVED_FDS = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `RESERVED_FDS`? Reply with ONLY the integer:",
        18, 28,
    )

    # PY08: Explicit CoT 2-hop, var_len (Delta < 0)
    reg_py(
        "PY08_cot2_watchdog_budget", "explicit_cot", 2, "var_len", False,
        "net/retry_limits.py", "MAX_RETRIES",
        "# Verbose WAN tuning comment removed\nMAX_RETRIES = 2\n\ndef link_mode() -> str:\n    return 'strict'\n",
        "MAX_RETRIES = 6\n\ndef link_mode() -> str:\n    return 'strict'\n",
        "MAX_RETRIES = 2", "MAX_RETRIES = 6",
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `net/attempts.py` defines `TOTAL_TRIES = MAX_RETRIES + 2` using `MAX_RETRIES` from `net/retry_limits.py`. "
                    "Compute `TOTAL_TRIES` and state `TOTAL_TRIES = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `net/watchdog.py` defines `WATCHDOG_SEC = TOTAL_TRIES * 5` using `TOTAL_TRIES` computed earlier. "
                    "Compute `WATCHDOG_SEC` and state `WATCHDOG_SEC = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `WATCHDOG_SEC`? Reply with ONLY the integer:",
        20, 40,
    )

    # =========================================================================
    # DOMAIN 2: MICROSERVICE CONFIG / ENV MANIFESTS (8 scenarios: CF01 .. CF08)
    # =========================================================================

    # CF01: Latent 1-hop, var_len (Delta > 0, in 14B subset)
    reg_cfg(
        "CF01_lat1_kafka_batch", "latent_bridge", 1, "var_len", True,
        "config/stream.env", "STREAM_PRESET",
        "BROKER_TLS = 'strict'\nSTREAM_PRESET = 'pre_std'\n",
        "# High-throughput window\nBROKER_TLS = 'strict'\nSTREAM_PRESET = 'pre_fast'\n",
        "STREAM_PRESET = 'pre_std'", "STREAM_PRESET = 'pre_fast'",
        {
            9: {
                "kind": "bridge",
                "path": "stream/batch_sizer.py",
                "body": (
                    "PRESET_TO_BATCH = {'pre_eco': 64, 'pre_std': 256, 'pre_fast': 768, 'pre_max': 1536}\n"
                    "FETCH_BATCH_SIZE = PRESET_TO_BATCH[STREAM_PRESET]\n"
                ),
                "granule_sub": (
                    "PRESET_TO_BATCH = {'pre_eco': 64, 'pre_std': 256, 'pre_fast': 768, 'pre_max': 1536}\n"
                    "FETCH_BATCH_SIZE = PRESET_TO_BATCH[STREAM_PRESET]"
                ),
                "ack": "Recorded FETCH_BATCH_SIZE.",
            }
        },
        "What is the exact integer value of FETCH_BATCH_SIZE? Reply with ONLY the integer:",
        256, 768, "Recorded STREAM_PRESET.",
    )

    # CF02: Latent 1-hop, same_len
    reg_cfg(
        "CF02_lat1_cache_ttl", "latent_bridge", 1, "same_len", False,
        "config/cdn_tier.toml", "cdn.CDN_PLAN",
        "[cdn]\nEDGE_GZIP = true\nCDN_PLAN = 'plan_b'\n",
        "[cdn]\nEDGE_GZIP = true\nCDN_PLAN = 'plan_c'\n",
        "CDN_PLAN = 'plan_b'", "CDN_PLAN = 'plan_c'",
        {
            9: {
                "kind": "bridge",
                "path": "cdn/ttl_mapper.py",
                "body": (
                    "PLAN_TO_TTL = {'plan_a': 60, 'plan_b': 180, 'plan_c': 600, 'plan_d': 1800}\n"
                    "EDGE_TTL_SEC = PLAN_TO_TTL[cdn.CDN_PLAN]\n"
                ),
                "granule_sub": (
                    "PLAN_TO_TTL = {'plan_a': 60, 'plan_b': 180, 'plan_c': 600, 'plan_d': 1800}\n"
                    "EDGE_TTL_SEC = PLAN_TO_TTL[cdn.CDN_PLAN]"
                ),
                "ack": "Recorded EDGE_TTL_SEC.",
            }
        },
        "What is the exact integer value of EDGE_TTL_SEC? Reply with ONLY the integer:",
        180, 600, "Recorded CDN_PLAN.",
    )

    # CF03: Latent 2-hop, same_len (in 14B subset)
    reg_cfg(
        "CF03_lat2_tax_bps", "latent_bridge", 2, "same_len", True,
        "billing/region.env", "TAX_ZONE",
        "LEDGER_CCY = 'USD'\nTAX_ZONE = 'zone_b'\n",
        "LEDGER_CCY = 'USD'\nTAX_ZONE = 'zone_c'\n",
        "TAX_ZONE = 'zone_b'", "TAX_ZONE = 'zone_c'",
        {
            7: {
                "kind": "bridge",
                "path": "billing/schedule_mapper.py",
                "body": (
                    "ZONE_TO_SCHED = {'zone_a': 'sched_low', 'zone_b': 'sched_mid', 'zone_c': 'sched_high', 'zone_d': 'sched_top'}\n"
                    "TAX_SCHED = ZONE_TO_SCHED[TAX_ZONE]\n"
                ),
                "granule_sub": (
                    "ZONE_TO_SCHED = {'zone_a': 'sched_low', 'zone_b': 'sched_mid', 'zone_c': 'sched_high', 'zone_d': 'sched_top'}\n"
                    "TAX_SCHED = ZONE_TO_SCHED[TAX_ZONE]"
                ),
                "ack": "Recorded TAX_SCHED.",
            },
            12: {
                "kind": "bridge",
                "path": "billing/ledger_rates.py",
                "body": (
                    "SCHED_TO_BPS = {'sched_low': 45, 'sched_mid': 75, 'sched_high': 135, 'sched_top': 215}\n"
                    "ACTIVE_TAX_BPS = SCHED_TO_BPS[TAX_SCHED]\n"
                ),
                "granule_sub": (
                    "SCHED_TO_BPS = {'sched_low': 45, 'sched_mid': 75, 'sched_high': 135, 'sched_top': 215}\n"
                    "ACTIVE_TAX_BPS = SCHED_TO_BPS[TAX_SCHED]"
                ),
                "ack": "Recorded ACTIVE_TAX_BPS.",
            },
        },
        "Give TAX_SCHED and the integer ACTIVE_TAX_BPS in the exact format `TAX_SCHED=name, ACTIVE_TAX_BPS=number` (one line only, no explanation):",
        75, 135, "Recorded TAX_ZONE.",
    )

    # CF04: Latent 2-hop, var_len (Delta < 0)
    reg_cfg(
        "CF04_lat2_sandbox_mem", "latent_bridge", 2, "var_len", False,
        "ci/runner.env", "RUNNER_KEY",
        "# Deprecated runner fallback comment cleaned\nRUNNER_KEY = 'run_c'\n",
        "RUNNER_KEY = 'run_b'\n",
        "RUNNER_KEY = 'run_c'", "RUNNER_KEY = 'run_b'",
        {
            7: {
                "kind": "bridge",
                "path": "ci/cgroup_profile.py",
                "body": (
                    "RUN_TO_CG = {'run_a': 'cg_tiny', 'run_b': 'cg_base', 'run_c': 'cg_plus', 'run_d': 'cg_huge'}\n"
                    "CGROUP_CLASS = RUN_TO_CG[RUNNER_KEY]\n"
                ),
                "granule_sub": (
                    "RUN_TO_CG = {'run_a': 'cg_tiny', 'run_b': 'cg_base', 'run_c': 'cg_plus', 'run_d': 'cg_huge'}\n"
                    "CGROUP_CLASS = RUN_TO_CG[RUNNER_KEY]"
                ),
                "ack": "Recorded CGROUP_CLASS.",
            },
            12: {
                "kind": "bridge",
                "path": "ci/sandbox_exec.py",
                "body": (
                    "CG_TO_MB = {'cg_tiny': 1024, 'cg_base': 4096, 'cg_plus': 16384, 'cg_huge': 32768}\n"
                    "SANDBOX_MB = CG_TO_MB[CGROUP_CLASS]\n"
                ),
                "granule_sub": (
                    "CG_TO_MB = {'cg_tiny': 1024, 'cg_base': 4096, 'cg_plus': 16384, 'cg_huge': 32768}\n"
                    "SANDBOX_MB = CG_TO_MB[CGROUP_CLASS]"
                ),
                "ack": "Recorded SANDBOX_MB.",
            },
        },
        "Give CGROUP_CLASS and the integer SANDBOX_MB in the exact format `CGROUP_CLASS=name, SANDBOX_MB=number` (one line only, no explanation):",
        16384, 4096, "Recorded RUNNER_KEY.",
    )

    # CF05: Explicit CoT 1-hop, same_len (in 14B subset)
    reg_cfg(
        "CF05_cot1_replica_slots", "explicit_cot", 1, "same_len", True,
        "cluster/mesh.env", "SHARD_COUNT",
        "MESH_REGION = 'us-east'\nSHARD_COUNT = 4\nREPLICAS_PER_SHARD = 3\n",
        "MESH_REGION = 'us-east'\nSHARD_COUNT = 9\nREPLICAS_PER_SHARD = 3\n",
        "SHARD_COUNT = 4", "SHARD_COUNT = 9",
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `cluster/capacity.py` computes `TOTAL_DATA_NODES = SHARD_COUNT * REPLICAS_PER_SHARD` from `cluster/mesh.env`. "
                    "Show the multiplication and state `TOTAL_DATA_NODES = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `TOTAL_DATA_NODES`? Reply with ONLY the integer:",
        12, 27,
    )

    # CF06: Explicit CoT 1-hop, var_len (Delta > 0)
    reg_cfg(
        "CF06_cot1_json_rate_window", "explicit_cot", 1, "var_len", False,
        "gateway/limits.json", "gateway.rps_per_pod",
        "{\n  \"gateway\": {\n    \"rps_per_pod\": 25,\n    \"pod_count\": 4\n  }\n}\n",
        "{\n  \"gateway\": {\n    \"mode_label\": \"burst_active\",\n    \"rps_per_pod\": 60,\n    \"pod_count\": 4\n  }\n}\n",
        "\"rps_per_pod\": 25", "\"rps_per_pod\": 60",
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `gateway/aggregator.py` computes `CLUSTER_RPS = rps_per_pod * pod_count` from `gateway/limits.json`. "
                    "Show the multiplication and state `CLUSTER_RPS = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `CLUSTER_RPS`? Reply with ONLY the integer:",
        100, 240,
    )

    # CF07: Explicit CoT 2-hop, var_len (Delta < 0, in 14B subset)
    reg_cfg(
        "CF07_cot2_token_bucket", "explicit_cot", 2, "var_len", True,
        "quota/credits.env", "BASE_CREDITS",
        "# Legacy burst floor comment cleaned up\nENFORCE_QUOTA = 'true'\nBASE_CREDITS = 5\n",
        "ENFORCE_QUOTA = 'true'\nBASE_CREDITS = 12\n",
        "BASE_CREDITS = 5", "BASE_CREDITS = 12",
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `quota/tier.py` computes `BURST_CREDITS = BASE_CREDITS + 3` using `BASE_CREDITS` from `quota/credits.env`. "
                    "Compute `BURST_CREDITS` and state `BURST_CREDITS = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `quota/bucket.py` computes `TOKEN_BUCKET_CAP = BURST_CREDITS * 10` using `BURST_CREDITS` computed earlier. "
                    "Compute `TOKEN_BUCKET_CAP` and state `TOKEN_BUCKET_CAP = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `TOKEN_BUCKET_CAP`? Reply with ONLY the integer:",
        80, 150,
    )

    # CF08: Explicit CoT 2-hop, same_len
    reg_cfg(
        "CF08_cot2_kafka_consumers", "explicit_cot", 2, "same_len", False,
        "kafka/broker.env", "PARTITION_FACTOR",
        "COMPRESSION = 'lz4'\nPARTITION_FACTOR = 3\n",
        "COMPRESSION = 'lz4'\nPARTITION_FACTOR = 7\n",
        "PARTITION_FACTOR = 3", "PARTITION_FACTOR = 7",
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `kafka/topic.py` computes `TOPIC_PARTITIONS = PARTITION_FACTOR * 2` using `PARTITION_FACTOR` from `kafka/broker.env`. "
                    "Compute `TOPIC_PARTITIONS` and state `TOPIC_PARTITIONS = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Service `kafka/group.py` computes `MAX_CONSUMERS = TOPIC_PARTITIONS + 4` using `TOPIC_PARTITIONS` computed earlier. "
                    "Compute `MAX_CONSUMERS` and state `MAX_CONSUMERS = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `MAX_CONSUMERS`? Reply with ONLY the integer:",
        10, 18,
    )

    # =========================================================================
    # DOMAIN 3: LIVE SQLITE OPERATIONAL TABLES (8 scenarios: SQ01 .. SQ08)
    # =========================================================================

    # SQ01: Latent 1-hop, same_len (in 14B subset)
    reg_sql(
        "SQ01_lat1_tenant_rps", "latent_bridge", 1, "same_len", True,
        "tenant_plans", ["tenant_id", "plan_code", "region"],
        [("acme_api", "plan_silver", "us_east"), ("zelda_ops", "plan_bronze", "eu_west")],
        "acme_api", "plan_code", "plan_golden",
        {
            9: {
                "kind": "bridge",
                "path": "gateway/plan_quotas.py",
                "body": (
                    "# Lookup active plan_code for tenant_id='acme_api' in SQLite table `tenant_plans`\n"
                    "PLAN_TO_RPS = {'plan_bronze': 45, 'plan_silver': 120, 'plan_golden': 360, 'plan_titan': 900}\n"
                    "ACME_RATE_LIMIT = PLAN_TO_RPS[acme_api_plan_code]\n"
                ),
                "granule_sub": (
                    "PLAN_TO_RPS = {'plan_bronze': 45, 'plan_silver': 120, 'plan_golden': 360, 'plan_titan': 900}\n"
                    "ACME_RATE_LIMIT = PLAN_TO_RPS[acme_api_plan_code]"
                ),
                "ack": "Recorded ACME_RATE_LIMIT.",
            }
        },
        "What is the exact integer value of ACME_RATE_LIMIT for `acme_api`? Reply with ONLY the integer:",
        120, 360, ack="Recorded tenant_plans.",
    )

    # SQ02: Latent 1-hop, var_len (Delta > 0)
    reg_sql(
        "SQ02_lat1_backup_retention", "latent_bridge", 1, "var_len", False,
        "retention_policies", ["service_id", "tier_key", "audit_note"],
        [("ledger_db", "ret_b", "std"), ("metrics_db", "ret_a", "std")],
        "ledger_db", "tier_key", "ret_c",
        {
            9: {
                "kind": "bridge",
                "path": "backup/retention_map.py",
                "body": (
                    "# Map tier_key for service_id='ledger_db' from SQLite table `retention_policies`\n"
                    "TIER_TO_DAYS = {'ret_a': 7, 'ret_b': 30, 'ret_c': 90, 'ret_d': 365}\n"
                    "LEDGER_RETENTION_DAYS = TIER_TO_DAYS[ledger_db_tier_key]\n"
                ),
                "granule_sub": (
                    "TIER_TO_DAYS = {'ret_a': 7, 'ret_b': 30, 'ret_c': 90, 'ret_d': 365}\n"
                    "LEDGER_RETENTION_DAYS = TIER_TO_DAYS[ledger_db_tier_key]"
                ),
                "ack": "Recorded LEDGER_RETENTION_DAYS.",
            }
        },
        "What is the exact integer value of LEDGER_RETENTION_DAYS for `ledger_db`? Reply with ONLY the integer:",
        30, 90, extra_upd=("audit_note", "compliance_extended_hold"), ack="Recorded retention_policies.",
    )

    # SQ03: Latent 2-hop, var_len (Delta > 0, in 14B subset)
    reg_sql(
        "SQ03_lat2_pgbouncer_pool", "latent_bridge", 2, "var_len", True,
        "db_clusters", ["cluster_id", "mode_code", "status_note"],
        [("orders_primary", "mode_b", "ok"), ("analytics_ro", "mode_a", "ok")],
        "orders_primary", "mode_code", "mode_c",
        {
            7: {
                "kind": "bridge",
                "path": "db/pool_tier_mapper.py",
                "body": (
                    "# Resolve pool tier for cluster_id='orders_primary' using mode_code from `db_clusters`\n"
                    "MODE_TO_TIER = {'mode_a': 'tier_bronze', 'mode_b': 'tier_silver', 'mode_c': 'tier_gold', 'mode_d': 'tier_plat'}\n"
                    "ORDERS_POOL_TIER = MODE_TO_TIER[orders_primary_mode_code]\n"
                ),
                "granule_sub": (
                    "MODE_TO_TIER = {'mode_a': 'tier_bronze', 'mode_b': 'tier_silver', 'mode_c': 'tier_gold', 'mode_d': 'tier_plat'}\n"
                    "ORDERS_POOL_TIER = MODE_TO_TIER[orders_primary_mode_code]"
                ),
                "ack": "Recorded ORDERS_POOL_TIER.",
            },
            12: {
                "kind": "bridge",
                "path": "db/pgbouncer_conns.py",
                "body": (
                    "from db.pool_tier_mapper import ORDERS_POOL_TIER\n"
                    "TIER_TO_CONNS = {'tier_bronze': 28, 'tier_silver': 64, 'tier_gold': 180, 'tier_plat': 320}\n"
                    "MAX_DB_CONNS = TIER_TO_CONNS[ORDERS_POOL_TIER]\n"
                ),
                "granule_sub": (
                    "TIER_TO_CONNS = {'tier_bronze': 28, 'tier_silver': 64, 'tier_gold': 180, 'tier_plat': 320}\n"
                    "MAX_DB_CONNS = TIER_TO_CONNS[ORDERS_POOL_TIER]"
                ),
                "ack": "Recorded MAX_DB_CONNS.",
            },
        },
        "Give ORDERS_POOL_TIER and the integer MAX_DB_CONNS in the exact format `ORDERS_POOL_TIER=name, MAX_DB_CONNS=number` (one line only, no explanation):",
        64, 180, extra_upd=("status_note", "rebalanced_for_peak_traffic"), ack="Recorded db_clusters.",
    )

    # SQ04: Latent 2-hop, same_len
    reg_sql(
        "SQ04_lat2_dlq_hours", "latent_bridge", 2, "same_len", False,
        "queue_policies", ["queue_name", "dlq_tag", "owner"],
        [("payments_dlq", "tag_b", "sre"), ("emails_dlq", "tag_a", "ops")],
        "payments_dlq", "dlq_tag", "tag_c",
        {
            7: {
                "kind": "bridge",
                "path": "events/dlq_class.py",
                "body": (
                    "# Map dlq_tag for queue_name='payments_dlq' from SQLite table `queue_policies`\n"
                    "TAG_TO_CLASS = {'tag_a': 'ret_short', 'tag_b': 'ret_norm', 'tag_c': 'ret_long', 'tag_d': 'ret_perm'}\n"
                    "PAYMENTS_RET_CLASS = TAG_TO_CLASS[payments_dlq_tag]\n"
                ),
                "granule_sub": (
                    "TAG_TO_CLASS = {'tag_a': 'ret_short', 'tag_b': 'ret_norm', 'tag_c': 'ret_long', 'tag_d': 'ret_perm'}\n"
                    "PAYMENTS_RET_CLASS = TAG_TO_CLASS[payments_dlq_tag]"
                ),
                "ack": "Recorded PAYMENTS_RET_CLASS.",
            },
            12: {
                "kind": "bridge",
                "path": "events/dlq_sweeper.py",
                "body": (
                    "from events.dlq_class import PAYMENTS_RET_CLASS\n"
                    "CLASS_TO_HRS = {'ret_short': 12, 'ret_norm': 48, 'ret_long': 168, 'ret_perm': 720}\n"
                    "DLQ_MAX_HRS = CLASS_TO_HRS[PAYMENTS_RET_CLASS]\n"
                ),
                "granule_sub": (
                    "CLASS_TO_HRS = {'ret_short': 12, 'ret_norm': 48, 'ret_long': 168, 'ret_perm': 720}\n"
                    "DLQ_MAX_HRS = CLASS_TO_HRS[PAYMENTS_RET_CLASS]"
                ),
                "ack": "Recorded DLQ_MAX_HRS.",
            },
        },
        "Give PAYMENTS_RET_CLASS and the integer DLQ_MAX_HRS in the exact format `PAYMENTS_RET_CLASS=name, DLQ_MAX_HRS=number` (one line only, no explanation):",
        48, 168, ack="Recorded queue_policies.",
    )

    # SQ05: Explicit CoT 1-hop, same_len
    reg_sql(
        "SQ05_cot1_checkout_fee", "explicit_cot", 1, "same_len", False,
        "fee_schedule", ["corridor_id", "base_cents", "surcharge_cents"],
        [("card_domestic", 20, 15), ("wire_intl", 90, 30)],
        "card_domestic", "base_cents", 50,
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "For row `card_domestic` in SQLite table `fee_schedule`, `UNIT_FEE_CENTS = base_cents + surcharge_cents`. "
                    "Show the addition and state `UNIT_FEE_CENTS = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `UNIT_FEE_CENTS` for `card_domestic`? Reply with ONLY the integer:",
        35, 65,
    )

    # SQ06: Explicit CoT 1-hop, var_len (Delta < 0, in 14B subset)
    reg_sql(
        "SQ06_cot1_wal_prefetch_kb", "explicit_cot", 1, "var_len", True,
        "storage_profiles", ["engine_id", "page_kb", "prefetch_pages", "note"],
        [("btree_main", 16, 10, "legacy_unaligned_readahead_mode"), ("temp_spill", 4, 8, "std")],
        "btree_main", "page_kb", 4,
        {
            8: {
                "kind": "cot_note",
                "user_prompt": (
                    "For row `btree_main` in SQLite table `storage_profiles`, `PREFETCH_BUF_KB = page_kb * prefetch_pages`. "
                    "Show the multiplication and state `PREFETCH_BUF_KB = <integer>` in one short line."
                ),
            }
        },
        "What is the exact integer value of `PREFETCH_BUF_KB` for `btree_main`? Reply with ONLY the integer:",
        160, 40, extra_upd=("note", "tuned"),
    )

    # SQ07: Explicit CoT 2-hop, same_len (in 14B subset)
    reg_sql(
        "SQ07_cot2_arena_slabs_mb", "explicit_cot", 2, "same_len", True,
        "allocator_pools", ["pool_id", "cache_segments", "slab_mb"],
        [("kv_hot_pool", 3, 4), ("blob_cold_pool", 2, 8)],
        "kv_hot_pool", "cache_segments", 8,
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "For row `kv_hot_pool` in SQLite table `allocator_pools`, `ACTIVE_SLABS = cache_segments + 2`. "
                    "Compute `ACTIVE_SLABS` and state `ACTIVE_SLABS = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `cache/arena_mgr.py` computes `ARENA_TOTAL_MB = ACTIVE_SLABS * 4` using `ACTIVE_SLABS` computed earlier. "
                    "Compute `ARENA_TOTAL_MB` and state `ARENA_TOTAL_MB = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `ARENA_TOTAL_MB`? Reply with ONLY the integer:",
        20, 40,
    )

    # SQ08: Explicit CoT 2-hop, var_len (Delta > 0)
    reg_sql(
        "SQ08_cot2_checkpoint_iops", "explicit_cot", 2, "var_len", False,
        "io_controllers", ["ctrl_id", "channels", "tag"],
        [("nvme_wal", 4, "v1"), ("sata_cold", 2, "v1")],
        "nvme_wal", "channels", 10,
        {
            6: {
                "kind": "cot_note",
                "user_prompt": (
                    "For row `nvme_wal` in SQLite table `io_controllers`, `QUEUE_DEPTH = channels * 3`. "
                    "Compute `QUEUE_DEPTH` and state `QUEUE_DEPTH = <integer>` in one short sentence."
                ),
            },
            11: {
                "kind": "cot_note",
                "user_prompt": (
                    "Module `storage/checkpointer.py` computes `CHECKPOINT_BATCH = QUEUE_DEPTH + 6` using `QUEUE_DEPTH` computed earlier. "
                    "Compute `CHECKPOINT_BATCH` and state `CHECKPOINT_BATCH = <integer>` in one short sentence."
                ),
            },
        },
        "What is the exact integer value of `CHECKPOINT_BATCH`? Reply with ONLY the integer:",
        18, 36, extra_upd=("tag", "upgraded_gen5_controller"),
    )

    if select_14b_subset:
        return [s for s in scenarios if s.in_14b_subset]
    return scenarios
