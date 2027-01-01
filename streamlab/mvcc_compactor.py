"""AcyCluDB Phase 3: MVCC-Aware Partition-Swap Compaction & Live PostgreSQL Forensics.

Implements:
1. Additive Cluster Feature (CF) math & deterministic single-pass sequential compaction
   preserving exact SUM(N), SUM(LS), SUM(SS) and idlist union under a Delta_SSE budget ledger.
2. MVCCMonitor: Real PostgreSQL 17 MVCC forensics:
   - Exact WAL bytes via pg_wal_lsn_diff(pg_current_wal_lsn(), start_lsn)
   - Dead/live tuples & HOT update ratio via pg_stat_user_tables
   - Physical table + index size via pg_total_relation_size(...)
   - Shared buffer hits/reads via EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)
3. MVCCCompactor: Head-to-head execution of three compaction modes:
   - inplace        (fillfactor=100, row-by-row UPDATE + DELETE, secondary indexes)
   - inplace_hot    (fillfactor=65, avoids indexed column updates for HOT updates)
   - partition_swap (single sequential pass + COPY into fresh unbloat table + local index
                     + atomic DETACH/ATTACH/DROP inside a single transaction)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from psycopg import sql as pg_sql
except ImportError:  # pragma: no cover
    pg_sql = None  # type: ignore


@dataclass
class MicroClusterSummary:
    """Additive CluStream micro-cluster summary (N, LS, SS, idlist)."""

    mc_id: int
    n: int
    ls: List[float]
    ss: List[float]
    idlist: List[int] = field(default_factory=list)
    bucket: int = 0
    run_id: str = "default"

    def clone(self) -> "MicroClusterSummary":
        return MicroClusterSummary(
            mc_id=int(self.mc_id),
            n=int(self.n),
            ls=[float(v) for v in self.ls],
            ss=[float(v) for v in self.ss],
            idlist=sorted(set(int(i) for i in self.idlist)),
            bucket=int(self.bucket),
            run_id=str(self.run_id),
        )

    @property
    def dim(self) -> int:
        return len(self.ls)

    def centroid(self) -> List[float]:
        return cf_centroid(self.n, self.ls)

    def sse(self) -> float:
        return cf_sse(self.n, self.ls, self.ss)

    def rms_radius(self) -> float:
        return cf_rms_radius(self.n, self.ls, self.ss)


def cf_centroid(n: int, ls: Sequence[float]) -> List[float]:
    if n <= 0:
        return [0.0] * len(ls)
    inv_n = 1.0 / float(n)
    return [float(v) * inv_n for v in ls]


def cf_sse(n: int, ls: Sequence[float], ss: Sequence[float]) -> float:
    """Exact intra-cluster sum of squared errors: sum_j (SS_j - LS_j^2 / N)."""
    if n <= 0:
        return 0.0
    inv_n = 1.0 / float(n)
    total = 0.0
    for l_j, s_j in zip(ls, ss):
        val = float(s_j) - (float(l_j) * float(l_j)) * inv_n
        if val > 0.0:
            total += val
    return total


def cf_rms_radius(n: int, ls: Sequence[float], ss: Sequence[float]) -> float:
    """Root-mean-square radius sqrt(SSE / N)."""
    if n <= 0:
        return 0.0
    return math.sqrt(max(cf_sse(n, ls, ss) / float(n), 0.0))


def euclidean_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def merge_delta_sse(a: MicroClusterSummary, b: MicroClusterSummary) -> float:
    """Exact closed-form Delta_SSE = (N_a * N_b / (N_a + N_b)) * ||mu_a - mu_b||^2."""
    if a.n <= 0 or b.n <= 0:
        return 0.0
    ca = a.centroid()
    cb = b.centroid()
    sq_dist = sum((x - y) ** 2 for x, y in zip(ca, cb))
    return (float(a.n) * float(b.n) / float(a.n + b.n)) * sq_dist


def merge_clusters(
    keeper: MicroClusterSummary, absorbed: MicroClusterSummary
) -> MicroClusterSummary:
    """Return a new merged MicroClusterSummary preserving exact additive moments & idlist union."""
    merged_ls = [float(x) + float(y) for x, y in zip(keeper.ls, absorbed.ls)]
    merged_ss = [float(x) + float(y) for x, y in zip(keeper.ss, absorbed.ss)]
    merged_ids = sorted(set(int(i) for i in keeper.idlist) | set(int(i) for i in absorbed.idlist))
    return MicroClusterSummary(
        mc_id=keeper.mc_id,
        n=int(keeper.n) + int(absorbed.n),
        ls=merged_ls,
        ss=merged_ss,
        idlist=merged_ids,
        bucket=keeper.bucket,
        run_id=keeper.run_id,
    )


def aggregate_cf_totals(
    clusters: Sequence[MicroClusterSummary],
) -> Tuple[int, List[float], List[float], set]:
    """Compute exact global (SUM(N), SUM(LS), SUM(SS), UNION(idlist))."""
    if not clusters:
        return 0, [], [], set()
    dim = clusters[0].dim
    total_n = 0
    total_ls = [0.0] * dim
    total_ss = [0.0] * dim
    total_ids: set = set()
    for c in clusters:
        total_n += int(c.n)
        for j in range(dim):
            total_ls[j] += float(c.ls[j])
            total_ss[j] += float(c.ss[j])
        total_ids.update(int(i) for i in c.idlist)
    return total_n, total_ls, total_ss, total_ids


def verify_cf_conservation(
    before: Sequence[MicroClusterSummary],
    after: Sequence[MicroClusterSummary],
    tol: float = 1e-6,
) -> bool:
    """Verify exact conservation of SUM(N), SUM(LS), SUM(SS), and idlist union."""
    n1, ls1, ss1, ids1 = aggregate_cf_totals(before)
    n2, ls2, ss2, ids2 = aggregate_cf_totals(after)
    if n1 != n2 or ids1 != ids2:
        return False
    if len(ls1) != len(ls2) or len(ss1) != len(ss2):
        return False
    for a, b in zip(ls1, ls2):
        if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            return False
    for a, b in zip(ss1, ss2):
        if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            return False
    return True


@dataclass
class CompactionPlan:
    """Result of deterministic single-pass compaction planning."""

    compacted_clusters: List[MicroClusterSummary]
    merge_ops: List[Tuple[int, int, float]]
    total_added_sse: float
    rows_before: int
    rows_after: int


def sequential_compact_clusters(
    clusters: Sequence[MicroClusterSummary],
    max_delta: float,
    max_dist: float,
    budget_delta_sse: float,
    min_clusters: int = 1,
) -> CompactionPlan:
    """Deterministic greedy micro-cluster compaction under exact Delta_SSE budget ledger."""
    active: Dict[int, MicroClusterSummary] = {
        c.mc_id: c.clone() for c in sorted(clusters, key=lambda x: x.mc_id)
    }
    rows_before = len(active)
    merge_ops: List[Tuple[int, int, float]] = []
    used_budget = 0.0

    if max_delta <= 0.0 or max_dist <= 0.0 or budget_delta_sse <= 0.0 or rows_before <= min_clusters:
        return CompactionPlan(
            compacted_clusters=sorted(active.values(), key=lambda c: c.mc_id),
            merge_ops=[],
            total_added_sse=0.0,
            rows_before=rows_before,
            rows_after=rows_before,
        )

    while len(active) > min_clusters:
        ids = sorted(active.keys())
        best_pair: Optional[Tuple[int, int]] = None
        best_delta = float("inf")
        best_dist = float("inf")

        centroids = {cid: active[cid].centroid() for cid in ids}

        for idx_a in range(len(ids)):
            id_a = ids[idx_a]
            ca = active[id_a]
            mu_a = centroids[id_a]
            for idx_b in range(idx_a + 1, len(ids)):
                id_b = ids[idx_b]
                cb = active[id_b]
                mu_b = centroids[id_b]
                dist = euclidean_dist(mu_a, mu_b)
                if dist > max_dist:
                    continue
                delta = (float(ca.n) * float(cb.n) / float(ca.n + cb.n)) * (dist * dist)
                if delta > max_delta:
                    continue
                if used_budget + delta > budget_delta_sse + 1e-12:
                    continue
                if delta < best_delta or (delta == best_delta and dist < best_dist):
                    best_delta = delta
                    best_dist = dist
                    best_pair = (id_a, id_b)

        if best_pair is None:
            break

        keeper_id, absorbed_id = best_pair
        merged = merge_clusters(active[keeper_id], active[absorbed_id])
        active[keeper_id] = merged
        del active[absorbed_id]
        used_budget += best_delta
        merge_ops.append((keeper_id, absorbed_id, best_delta))

    compacted = sorted(active.values(), key=lambda c: c.mc_id)
    return CompactionPlan(
        compacted_clusters=compacted,
        merge_ops=merge_ops,
        total_added_sse=used_budget,
        rows_before=rows_before,
        rows_after=len(compacted),
    )


@dataclass
class TableMVCCStats:
    table_name: str
    n_live_tup: int = 0
    n_dead_tup: int = 0
    n_tup_ins: int = 0
    n_tup_upd: int = 0
    n_tup_hot_upd: int = 0
    n_tup_del: int = 0
    total_relation_bytes: int = 0
    table_relation_bytes: int = 0

    @property
    def hot_update_ratio(self) -> float:
        if self.n_tup_upd <= 0:
            return 0.0
        return float(self.n_tup_hot_upd) / float(self.n_tup_upd)


@dataclass
class BufferExplainStats:
    shared_hit_blocks: int = 0
    shared_read_blocks: int = 0
    shared_dirtied_blocks: int = 0
    shared_written_blocks: int = 0
    execution_time_ms: float = 0.0
    plan_node_type: str = ""


@dataclass
class CompactionRunReport:
    run_id: str
    bucket: int
    mode: str
    target_relation: str
    rows_before: int
    rows_after: int
    merges_performed: int
    added_sse: float
    wal_bytes: int
    mvcc_stats: TableMVCCStats
    delta_tup_upd: int
    delta_tup_hot_upd: int
    delta_hot_ratio: float
    explain_stats: BufferExplainStats
    elapsed_ms: float
    cf_conserved: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "bucket": self.bucket,
            "mode": self.mode,
            "target_relation": self.target_relation,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "merges_performed": self.merges_performed,
            "added_sse": self.added_sse,
            "wal_bytes": self.wal_bytes,
            "n_live_tup": self.mvcc_stats.n_live_tup,
            "n_dead_tup": self.mvcc_stats.n_dead_tup,
            "n_tup_upd": self.delta_tup_upd,
            "n_tup_hot_upd": self.delta_tup_hot_upd,
            "hot_update_ratio": self.delta_hot_ratio,
            "total_relation_bytes": self.mvcc_stats.total_relation_bytes,
            "shared_hit_blocks": self.explain_stats.shared_hit_blocks,
            "shared_read_blocks": self.explain_stats.shared_read_blocks,
            "elapsed_ms": self.elapsed_ms,
            "cf_conserved": self.cf_conserved,
        }


class MVCCMonitor:
    """Instruments live PostgreSQL 17 MVCC, WAL, relation size, and buffer metrics."""

    @staticmethod
    def snapshot_wal_lsn(conn: Any) -> str:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_current_wal_lsn()::text")
            row = cur.fetchone()
            return str(row[0])

    @staticmethod
    def wal_bytes_since(conn: Any, start_lsn: str) -> int:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), %s::pg_lsn)::bigint",
                (start_lsn,),
            )
            row = cur.fetchone()
            return max(0, int(row[0]))

    @staticmethod
    def flush_pg_stats(conn: Any) -> None:
        """Force PostgreSQL 17 backend stats flush so pg_stat_user_tables is immediately fresh."""
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_stat_force_next_flush()")
            if not conn.autocommit:
                conn.commit()
        except Exception:
            if not conn.autocommit:
                conn.rollback()

    @classmethod
    def table_stats(
        cls,
        conn: Any,
        table_name: str,
        flush_first: bool = True,
        sleep_s: float = 0.05,
    ) -> TableMVCCStats:
        """Read live/dead tuples, HOT updates, and physical relation size for table_name."""
        if flush_first:
            cls.flush_pg_stats(conn)
            if sleep_s > 0:
                time.sleep(sleep_s)

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COALESCE(s.n_live_tup, 0)::bigint,
                    COALESCE(s.n_dead_tup, 0)::bigint,
                    COALESCE(s.n_tup_ins, 0)::bigint,
                    COALESCE(s.n_tup_upd, 0)::bigint,
                    COALESCE(s.n_tup_hot_upd, 0)::bigint,
                    COALESCE(s.n_tup_del, 0)::bigint,
                    COALESCE(pg_total_relation_size(c.oid), 0)::bigint,
                    COALESCE(pg_relation_size(c.oid), 0)::bigint
                FROM pg_class c
                LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
                WHERE c.oid = to_regclass(%s)
                """,
                (table_name,),
            )
            row = cur.fetchone()
            if row is None:
                return TableMVCCStats(table_name=table_name)
            return TableMVCCStats(
                table_name=table_name,
                n_live_tup=int(row[0]),
                n_dead_tup=int(row[1]),
                n_tup_ins=int(row[2]),
                n_tup_upd=int(row[3]),
                n_tup_hot_upd=int(row[4]),
                n_tup_del=int(row[5]),
                total_relation_bytes=int(row[6]),
                table_relation_bytes=int(row[7]),
            )

    @staticmethod
    def explain_buffers(
        conn: Any, query: Any, params: Optional[Sequence[Any]] = None
    ) -> BufferExplainStats:
        """Execute EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) and aggregate shared buffer stats."""
        with conn.cursor() as cur:
            if pg_sql is not None and isinstance(query, pg_sql.Composable):
                explain_q = pg_sql.SQL("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ") + query
            else:
                explain_q = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {query}"
            cur.execute(explain_q, params or ())
            raw = cur.fetchone()[0]
            plan_list = json.loads(raw) if isinstance(raw, str) else raw
            root = plan_list[0]
            plan = root.get("Plan", {})

            totals = {"hit": 0, "read": 0, "dirtied": 0, "written": 0}

            def _walk(node: Dict[str, Any]) -> None:
                totals["hit"] += int(node.get("Shared Hit Blocks", 0))
                totals["read"] += int(node.get("Shared Read Blocks", 0))
                totals["dirtied"] += int(node.get("Shared Dirtied Blocks", 0))
                totals["written"] += int(node.get("Shared Written Blocks", 0))
                for child in node.get("Plans", []) or []:
                    _walk(child)

            _walk(plan)
            return BufferExplainStats(
                shared_hit_blocks=totals["hit"],
                shared_read_blocks=totals["read"],
                shared_dirtied_blocks=totals["dirtied"],
                shared_written_blocks=totals["written"],
                execution_time_ms=float(root.get("Execution Time", 0.0)),
                plan_node_type=str(plan.get("Node Type", "")),
            )


MODE_TO_TABLE = {
    "inplace": "micro_clusters_inplace",
    "inplace_hot": "micro_clusters_hot",
    "partition_swap": "micro_clusters_part",
}


class MVCCCompactor:
    """Executes and benchmarks inplace, inplace_hot, and partition_swap compaction in PostgreSQL."""

    def __init__(self, monitor: Optional[MVCCMonitor] = None) -> None:
        self.monitor = monitor or MVCCMonitor()

    @staticmethod
    def apply_migration(conn: Any, sql_path: Optional[Path] = None) -> None:
        """Apply sql/mvcc_compaction.sql idempotently."""
        if sql_path is None:
            sql_path = Path(__file__).resolve().parent.parent / "sql" / "mvcc_compaction.sql"
        ddl = sql_path.read_text(encoding="utf-8")
        with conn.cursor() as cur:
            cur.execute(ddl)
        if not conn.autocommit:
            conn.commit()

    @staticmethod
    def partition_name(bucket: int) -> str:
        return f"micro_clusters_part_b{int(bucket)}"

    @classmethod
    def target_relation_for_mode(cls, mode: str, bucket: int) -> str:
        if mode == "partition_swap":
            return cls.partition_name(bucket)
        if mode not in MODE_TO_TABLE:
            raise ValueError(f"Unsupported compaction mode: {mode!r}")
        return MODE_TO_TABLE[mode]

    def seed_bucket(
        self,
        conn: Any,
        mode: str,
        run_id: str,
        bucket: int,
        clusters: Sequence[MicroClusterSummary],
        clear_existing: bool = True,
    ) -> str:
        """Seed micro-clusters into the table/partition for the requested compaction mode."""
        if mode not in MODE_TO_TABLE:
            raise ValueError(f"Unsupported compaction mode: {mode!r}")

        table_name = MODE_TO_TABLE[mode]
        with conn.cursor() as cur:
            if mode == "partition_swap":
                cur.execute("SELECT ensure_mc_bucket_partition(%s)", (int(bucket),))
            if clear_existing:
                cur.execute(
                    pg_sql.SQL("DELETE FROM {} WHERE run_id = %s AND bucket = %s").format(
                        pg_sql.Identifier(table_name)
                    ),
                    (run_id, int(bucket)),
                )

            if clusters:
                rows = [
                    (
                        run_id,
                        int(bucket),
                        int(c.mc_id),
                        int(c.n),
                        [float(v) for v in c.ls],
                        [float(v) for v in c.ss],
                        sorted(set(int(i) for i in c.idlist)),
                    )
                    for c in clusters
                ]
                cur.executemany(
                    pg_sql.SQL(
                        "INSERT INTO {} (run_id, bucket, mc_id, n, ls, ss, idlist) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)"
                    ).format(pg_sql.Identifier(table_name)),
                    rows,
                )
        if not conn.autocommit:
            conn.commit()
        return self.target_relation_for_mode(mode, bucket)

    def fetch_bucket_clusters(
        self, conn: Any, table_name: str, run_id: str, bucket: int
    ) -> List[MicroClusterSummary]:
        with conn.cursor() as cur:
            cur.execute(
                pg_sql.SQL(
                    "SELECT mc_id, n, ls, ss, idlist FROM {} "
                    "WHERE run_id = %s AND bucket = %s ORDER BY mc_id"
                ).format(pg_sql.Identifier(table_name)),
                (run_id, int(bucket)),
            )
            return [
                MicroClusterSummary(
                    mc_id=int(r[0]),
                    n=int(r[1]),
                    ls=[float(x) for x in r[2]],
                    ss=[float(x) for x in r[3]],
                    idlist=[int(i) for i in (r[4] or [])],
                    bucket=int(bucket),
                    run_id=run_id,
                )
                for r in cur.fetchall()
            ]

    def _run_inplace(
        self,
        conn: Any,
        table_name: str,
        run_id: str,
        bucket: int,
        plan: CompactionPlan,
        initial_clusters: Sequence[MicroClusterSummary],
    ) -> None:
        """Execute row-by-row UPDATE + DELETE in PostgreSQL for inplace / inplace_hot."""
        state: Dict[int, MicroClusterSummary] = {c.mc_id: c.clone() for c in initial_clusters}
        with conn.cursor() as cur:
            for keeper_id, absorbed_id, _delta in plan.merge_ops:
                merged = merge_clusters(state[keeper_id], state[absorbed_id])
                state[keeper_id] = merged
                del state[absorbed_id]

                cur.execute(
                    pg_sql.SQL(
                        "UPDATE {} SET n = %s, ls = %s, ss = %s, idlist = %s, updated_at = now() "
                        "WHERE run_id = %s AND bucket = %s AND mc_id = %s"
                    ).format(pg_sql.Identifier(table_name)),
                    (
                        int(merged.n),
                        merged.ls,
                        merged.ss,
                        merged.idlist,
                        run_id,
                        int(bucket),
                        int(keeper_id),
                    ),
                )
                cur.execute(
                    pg_sql.SQL(
                        "DELETE FROM {} WHERE run_id = %s AND bucket = %s AND mc_id = %s"
                    ).format(pg_sql.Identifier(table_name)),
                    (run_id, int(bucket), int(absorbed_id)),
                )
        if not conn.autocommit:
            conn.commit()

    def _run_partition_swap(
        self,
        conn: Any,
        run_id: str,
        bucket: int,
        plan: CompactionPlan,
    ) -> str:
        """Single sequential pass + COPY into fresh unbloat table + local GIN + atomic swap."""
        part_name = self.partition_name(bucket)
        suffix = int(time.time() * 1_000_000) % 10_000_000
        staging_name = f"micro_clusters_stage_b{int(bucket)}_{suffix}"
        pk_name = f"{staging_name}_pkey"
        gin_name = f"idx_{staging_name}_idlist_gin"
        chk_name = f"chk_{staging_name}_bucket"

        with conn.cursor() as cur:
            cur.execute(
                pg_sql.SQL(
                    "SELECT run_id, bucket, mc_id, n, ls, ss, idlist FROM {} "
                    "WHERE bucket = %s AND run_id <> %s ORDER BY run_id, mc_id"
                ).format(pg_sql.Identifier(part_name)),
                (int(bucket), run_id),
            )
            other_rows = cur.fetchall()

            cur.execute(
                pg_sql.SQL(
                    "CREATE TABLE {} ("
                    "  LIKE micro_clusters_part INCLUDING DEFAULTS INCLUDING CONSTRAINTS,"
                    "  CONSTRAINT {} CHECK (bucket >= {} AND bucket < {})"
                    ")"
                ).format(
                    pg_sql.Identifier(staging_name),
                    pg_sql.Identifier(chk_name),
                    pg_sql.Literal(int(bucket)),
                    pg_sql.Literal(int(bucket) + 1),
                ),
            )

            copy_sql = pg_sql.SQL(
                "COPY {} (run_id, bucket, mc_id, n, ls, ss, idlist) FROM STDIN"
            ).format(pg_sql.Identifier(staging_name))

            def _pg_array(vals: Sequence[Any]) -> str:
                return "{" + ",".join(str(v) for v in vals) + "}"

            with cur.copy(copy_sql) as copy:
                for r in other_rows:
                    copy.write_row(
                        (
                            str(r[0]),
                            int(r[1]),
                            int(r[2]),
                            int(r[3]),
                            _pg_array(r[4]),
                            _pg_array(r[5]),
                            _pg_array(r[6] or []),
                        )
                    )
                for c in plan.compacted_clusters:
                    copy.write_row(
                        (
                            run_id,
                            int(bucket),
                            int(c.mc_id),
                            int(c.n),
                            _pg_array(c.ls),
                            _pg_array(c.ss),
                            _pg_array(c.idlist),
                        )
                    )

            cur.execute(
                pg_sql.SQL("ALTER TABLE {} ADD CONSTRAINT {} PRIMARY KEY (run_id, bucket, mc_id)").format(
                    pg_sql.Identifier(staging_name), pg_sql.Identifier(pk_name)
                )
            )
            cur.execute(
                pg_sql.SQL("CREATE INDEX {} ON {} USING GIN (idlist)").format(
                    pg_sql.Identifier(gin_name), pg_sql.Identifier(staging_name)
                )
            )

            cur.execute(
                pg_sql.SQL("ALTER TABLE micro_clusters_part DETACH PARTITION {}").format(
                    pg_sql.Identifier(part_name)
                )
            )
            cur.execute(
                pg_sql.SQL(
                    "ALTER TABLE micro_clusters_part ATTACH PARTITION {} "
                    "FOR VALUES FROM ({}) TO ({})"
                ).format(
                    pg_sql.Identifier(staging_name),
                    pg_sql.Literal(int(bucket)),
                    pg_sql.Literal(int(bucket) + 1),
                ),
            )
            cur.execute(
                pg_sql.SQL("DROP TABLE {}").format(pg_sql.Identifier(part_name))
            )
            cur.execute(
                pg_sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                    pg_sql.Identifier(staging_name), pg_sql.Identifier(part_name)
                )
            )
            cur.execute(
                pg_sql.SQL("ALTER TABLE {} DROP CONSTRAINT IF EXISTS {}").format(
                    pg_sql.Identifier(part_name), pg_sql.Identifier(chk_name)
                )
            )

        if not conn.autocommit:
            conn.commit()

        with conn.cursor() as cur:
            cur.execute(pg_sql.SQL("ANALYZE {}").format(pg_sql.Identifier(part_name)))
        if not conn.autocommit:
            conn.commit()

        return part_name

    def compact_bucket(
        self,
        conn: Any,
        mode: str,
        run_id: str,
        bucket: int,
        max_delta: float,
        max_dist: float,
        budget_delta_sse: float,
        min_clusters: int = 1,
        persist_metrics: bool = True,
    ) -> CompactionRunReport:
        """Run one compaction pass in the requested mode and collect live PostgreSQL MVCC forensics."""
        if mode == "off":
            table_name = MODE_TO_TABLE["partition_swap"]
            rel_name = self.partition_name(bucket)
            clusters = self.fetch_bucket_clusters(conn, table_name, run_id, bucket)
            stats = self.monitor.table_stats(conn, rel_name)
            explain = self.monitor.explain_buffers(
                conn,
                pg_sql.SQL(
                    "SELECT mc_id, n, ls, ss FROM {} WHERE run_id = %s AND bucket = %s"
                ).format(pg_sql.Identifier(table_name)),
                (run_id, int(bucket)),
            )
            report = CompactionRunReport(
                run_id=run_id,
                bucket=int(bucket),
                mode="off",
                target_relation=rel_name,
                rows_before=len(clusters),
                rows_after=len(clusters),
                merges_performed=0,
                added_sse=0.0,
                wal_bytes=0,
                mvcc_stats=stats,
                delta_tup_upd=0,
                delta_tup_hot_upd=0,
                delta_hot_ratio=0.0,
                explain_stats=explain,
                elapsed_ms=0.0,
                cf_conserved=True,
            )
            if persist_metrics:
                self._persist_report(conn, report)
            return report

        if mode not in MODE_TO_TABLE:
            raise ValueError(f"Unsupported compaction mode: {mode!r}")

        table_name = MODE_TO_TABLE[mode]
        rel_name = self.target_relation_for_mode(mode, bucket)

        explain_stats = self.monitor.explain_buffers(
            conn,
            pg_sql.SQL(
                "SELECT mc_id, n, ls, ss, idlist FROM {} WHERE run_id = %s AND bucket = %s ORDER BY mc_id"
            ).format(pg_sql.Identifier(table_name)),
            (run_id, int(bucket)),
        )

        initial_clusters = self.fetch_bucket_clusters(conn, table_name, run_id, bucket)
        plan = sequential_compact_clusters(
            initial_clusters,
            max_delta=max_delta,
            max_dist=max_dist,
            budget_delta_sse=budget_delta_sse,
            min_clusters=min_clusters,
        )

        stats_before = self.monitor.table_stats(conn, rel_name, flush_first=True, sleep_s=0.02)
        start_lsn = self.monitor.snapshot_wal_lsn(conn)
        t0 = time.perf_counter()

        if mode in ("inplace", "inplace_hot"):
            self._run_inplace(conn, table_name, run_id, bucket, plan, initial_clusters)
        elif mode == "partition_swap":
            rel_name = self._run_partition_swap(conn, run_id, bucket, plan)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        wal_bytes = self.monitor.wal_bytes_since(conn, start_lsn)
        stats_after = self.monitor.table_stats(conn, rel_name, flush_first=True, sleep_s=0.05)

        after_clusters = self.fetch_bucket_clusters(conn, table_name, run_id, bucket)
        conserved = verify_cf_conservation(initial_clusters, after_clusters)

        if mode == "partition_swap":
            delta_upd = stats_after.n_tup_upd
            delta_hot = stats_after.n_tup_hot_upd
        else:
            delta_upd = max(0, stats_after.n_tup_upd - stats_before.n_tup_upd)
            delta_hot = max(0, stats_after.n_tup_hot_upd - stats_before.n_tup_hot_upd)
        delta_hot_ratio = (float(delta_hot) / float(delta_upd)) if delta_upd > 0 else 0.0

        report = CompactionRunReport(
            run_id=run_id,
            bucket=int(bucket),
            mode=mode,
            target_relation=rel_name,
            rows_before=plan.rows_before,
            rows_after=len(after_clusters),
            merges_performed=len(plan.merge_ops),
            added_sse=plan.total_added_sse,
            wal_bytes=wal_bytes,
            mvcc_stats=stats_after,
            delta_tup_upd=delta_upd,
            delta_tup_hot_upd=delta_hot,
            delta_hot_ratio=delta_hot_ratio,
            explain_stats=explain_stats,
            elapsed_ms=elapsed_ms,
            cf_conserved=conserved,
        )

        if persist_metrics:
            self._persist_report(conn, report)
        return report

    def _persist_report(self, conn: Any, report: CompactionRunReport) -> None:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO mvcc_compaction_metrics (
                    run_id, bucket, mode, target_relation,
                    rows_before, rows_after, merges_performed, added_sse,
                    wal_bytes, n_live_tup, n_dead_tup, n_tup_upd, n_tup_hot_upd,
                    hot_update_ratio, total_relation_bytes,
                    shared_hit_blocks, shared_read_blocks, elapsed_ms
                ) VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s
                )
                """,
                (
                    report.run_id,
                    report.bucket,
                    report.mode,
                    report.target_relation,
                    report.rows_before,
                    report.rows_after,
                    report.merges_performed,
                    report.added_sse,
                    report.wal_bytes,
                    report.mvcc_stats.n_live_tup,
                    report.mvcc_stats.n_dead_tup,
                    report.delta_tup_upd,
                    report.delta_tup_hot_upd,
                    report.delta_hot_ratio,
                    report.mvcc_stats.total_relation_bytes,
                    report.explain_stats.shared_hit_blocks,
                    report.explain_stats.shared_read_blocks,
                    report.elapsed_ms,
                ),
            )
        if not conn.autocommit:
            conn.commit()

    def benchmark_modes(
        self,
        conn: Any,
        run_id_prefix: str,
        bucket: int,
        clusters: Sequence[MicroClusterSummary],
        max_delta: float,
        max_dist: float,
        budget_delta_sse: float,
        modes: Sequence[str] = ("inplace", "inplace_hot", "partition_swap"),
    ) -> Dict[str, CompactionRunReport]:
        """Run all compaction modes head-to-head on identical micro-clusters."""
        results: Dict[str, CompactionRunReport] = {}
        for mode in modes:
            run_id = f"{run_id_prefix}_{mode}"
            self.seed_bucket(conn, mode, run_id, bucket, clusters, clear_existing=True)
            results[mode] = self.compact_bucket(
                conn,
                mode=mode,
                run_id=run_id,
                bucket=bucket,
                max_delta=max_delta,
                max_dist=max_dist,
                budget_delta_sse=budget_delta_sse,
            )
        return results
