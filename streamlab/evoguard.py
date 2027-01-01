"""AcyCluDB Phase 3: d-Dimensional EvoGuard Cyber-Attack Radar.

Implements:
1. SQL-Native CluStream §5 Evolution Analysis via PostgreSQL GIN-indexed `idlist BIGINT[]`
   overlap operator (`&&`):
   - M_added    (new clusters with disjoint lineage -> emerging attacks / new modes)
   - M_deleted  (disappeared clusters -> ended attacks / faded patterns)
   - M_retained (overlapping lineage -> stable baseline traffic)
2. Closed-form 2-Wasserstein / Bures-Gaussian Moment Drift computed strictly from
   additive (N, LS, SS) moments in O(q^2 * d).
3. Adaptive z-thresholding + Top-3 Feature Attribution alerts:
   e.g., "ATTACK ALERT (M_added=2): +5.1σ serror_rate, +3.8σ count, -2.4σ same_srv_rate"
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from streamlab.kdd_stream import KDD_FEATURE_NAMES, KDDRecord
from streamlab.mvcc_compactor import MicroClusterSummary, euclidean_dist

try:
    from psycopg import sql as pg_sql
except ImportError:  # pragma: no cover
    pg_sql = None  # type: ignore


@dataclass
class LineageEvolution:
    bucket_prev: int
    bucket_curr: int
    m_added: List[MicroClusterSummary]
    m_deleted: List[MicroClusterSummary]
    m_retained: List[MicroClusterSummary]

    @property
    def added_mass_ratio(self) -> float:
        total_n = sum(c.n for c in self.m_added) + sum(c.n for c in self.m_retained)
        if total_n <= 0:
            return 0.0
        return float(sum(c.n for c in self.m_added)) / float(total_n)


def classify_lineage_memory(
    prev_clusters: Sequence[MicroClusterSummary],
    curr_clusters: Sequence[MicroClusterSummary],
    bucket_prev: int = 0,
    bucket_curr: int = 1,
) -> LineageEvolution:
    """Exact pure-Python mirror of PostgreSQL `idlist && idlist` lineage classification."""
    prev_sets = [set(c.idlist) for c in prev_clusters]
    curr_sets = [set(c.idlist) for c in curr_clusters]

    m_added: List[MicroClusterSummary] = []
    m_retained: List[MicroClusterSummary] = []
    for c, cset in zip(curr_clusters, curr_sets):
        if any(bool(cset & pset) for pset in prev_sets):
            m_retained.append(c)
        else:
            m_added.append(c)

    m_deleted: List[MicroClusterSummary] = []
    for p, pset in zip(prev_clusters, prev_sets):
        if not any(bool(pset & cset) for cset in curr_sets):
            m_deleted.append(p)

    return LineageEvolution(
        bucket_prev=int(bucket_prev),
        bucket_curr=int(bucket_curr),
        m_added=m_added,
        m_deleted=m_deleted,
        m_retained=m_retained,
    )


def classify_lineage_sql(
    conn: Any,
    table_name: str,
    run_id: str,
    bucket_prev: int,
    bucket_curr: int,
) -> LineageEvolution:
    """SQL-Native CluStream §5 evolution query using GIN-indexed `idlist &&` in PostgreSQL."""
    tbl = pg_sql.Identifier(table_name)

    def _rows_to_mcs(rows: Sequence[Tuple[Any, ...]], bucket: int) -> List[MicroClusterSummary]:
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
            for r in rows
        ]

    with conn.cursor() as cur:
        cur.execute(
            pg_sql.SQL(
                "SELECT c.mc_id, c.n, c.ls, c.ss, c.idlist "
                "FROM {tbl} c "
                "WHERE c.run_id = %s AND c.bucket = %s "
                "  AND NOT EXISTS ("
                "    SELECT 1 FROM {tbl} p "
                "    WHERE p.run_id = %s AND p.bucket = %s AND c.idlist && p.idlist"
                "  ) "
                "ORDER BY c.mc_id"
            ).format(tbl=tbl),
            (run_id, int(bucket_curr), run_id, int(bucket_prev)),
        )
        m_added = _rows_to_mcs(cur.fetchall(), bucket_curr)

        cur.execute(
            pg_sql.SQL(
                "SELECT c.mc_id, c.n, c.ls, c.ss, c.idlist "
                "FROM {tbl} c "
                "WHERE c.run_id = %s AND c.bucket = %s "
                "  AND EXISTS ("
                "    SELECT 1 FROM {tbl} p "
                "    WHERE p.run_id = %s AND p.bucket = %s AND c.idlist && p.idlist"
                "  ) "
                "ORDER BY c.mc_id"
            ).format(tbl=tbl),
            (run_id, int(bucket_curr), run_id, int(bucket_prev)),
        )
        m_retained = _rows_to_mcs(cur.fetchall(), bucket_curr)

        cur.execute(
            pg_sql.SQL(
                "SELECT p.mc_id, p.n, p.ls, p.ss, p.idlist "
                "FROM {tbl} p "
                "WHERE p.run_id = %s AND p.bucket = %s "
                "  AND NOT EXISTS ("
                "    SELECT 1 FROM {tbl} c "
                "    WHERE c.run_id = %s AND c.bucket = %s AND p.idlist && c.idlist"
                "  ) "
                "ORDER BY p.mc_id"
            ).format(tbl=tbl),
            (run_id, int(bucket_prev), run_id, int(bucket_curr)),
        )
        m_deleted = _rows_to_mcs(cur.fetchall(), bucket_prev)

    return LineageEvolution(
        bucket_prev=int(bucket_prev),
        bucket_curr=int(bucket_curr),
        m_added=m_added,
        m_deleted=m_deleted,
        m_retained=m_retained,
    )


def _aggregate_moments(
    clusters: Sequence[MicroClusterSummary],
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Return exact (N, mu, sigma) from additive (N, LS, SS) moments."""
    if not clusters:
        return 0, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    dim = clusters[0].dim
    total_n = sum(int(c.n) for c in clusters)
    if total_n <= 0:
        return 0, np.zeros(dim, dtype=np.float64), np.zeros(dim, dtype=np.float64)
    total_ls = np.zeros(dim, dtype=np.float64)
    total_ss = np.zeros(dim, dtype=np.float64)
    for c in clusters:
        total_ls += np.asarray(c.ls, dtype=np.float64)
        total_ss += np.asarray(c.ss, dtype=np.float64)
    mu = total_ls / float(total_n)
    var = np.maximum((total_ss / float(total_n)) - (mu * mu), 1e-6)
    return total_n, mu, np.sqrt(var)


def _cluster_mu_sigma(c: MicroClusterSummary) -> Tuple[np.ndarray, np.ndarray]:
    n = max(1, int(c.n))
    ls = np.asarray(c.ls, dtype=np.float64)
    ss = np.asarray(c.ss, dtype=np.float64)
    mu = ls / float(n)
    var = np.maximum((ss / float(n)) - (mu * mu), 1e-6)
    return mu, np.sqrt(var)


def gaussian_w2_distance(
    mu_p: np.ndarray,
    sigma_p: np.ndarray,
    mu_q: np.ndarray,
    sigma_q: np.ndarray,
) -> float:
    """Closed-form diagonal Bures-Gaussian 2-Wasserstein distance."""
    w2_sq = float(np.sum((mu_p - mu_q) ** 2) + np.sum((sigma_p - sigma_q) ** 2))
    return math.sqrt(max(w2_sq, 0.0))


def bucket_moment_wasserstein(
    prev_clusters: Sequence[MicroClusterSummary],
    curr_clusters: Sequence[MicroClusterSummary],
) -> float:
    """Compute Moment-Wasserstein drift strictly from (N, LS, SS) in O(q^2 * d)."""
    if not prev_clusters or not curr_clusters:
        return 0.0

    _, mu_p, sig_p = _aggregate_moments(prev_clusters)
    _, mu_q, sig_q = _aggregate_moments(curr_clusters)
    global_w2 = gaussian_w2_distance(mu_p, sig_p, mu_q, sig_q)

    prev_ms = [_cluster_mu_sigma(c) for c in prev_clusters]
    curr_ms = [_cluster_mu_sigma(c) for c in curr_clusters]

    q_p = len(prev_clusters)
    q_c = len(curr_clusters)
    dist_mat = np.zeros((q_p, q_c), dtype=np.float64)
    for i in range(q_p):
        mu_i, sig_i = prev_ms[i]
        for j in range(q_c):
            mu_j, sig_j = curr_ms[j]
            dist_mat[i, j] = gaussian_w2_distance(mu_i, sig_i, mu_j, sig_j)

    w_p = np.array([max(1, c.n) for c in prev_clusters], dtype=np.float64)
    w_p /= np.sum(w_p)
    w_c = np.array([max(1, c.n) for c in curr_clusters], dtype=np.float64)
    w_c /= np.sum(w_c)

    fwd = float(np.sum(w_p * np.min(dist_mat, axis=1)))
    bwd = float(np.sum(w_c * np.min(dist_mat, axis=0)))
    mixture_w2 = 0.5 * (fwd + bwd)

    return float(0.5 * global_w2 + 0.5 * mixture_w2)


@dataclass
class FeatureAttribution:
    feature_name: str
    feature_index: int
    z_shift: float

    def format_tag(self) -> str:
        sign = "+" if self.z_shift >= 0 else ""
        return f"{sign}{self.z_shift:.1f}σ {self.feature_name}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature": self.feature_name,
            "index": self.feature_index,
            "z_shift": round(float(self.z_shift), 4),
        }


@dataclass
class EvoGuardAlert:
    bucket_prev: int
    bucket_curr: int
    m_added_count: int
    m_deleted_count: int
    m_retained_count: int
    wasserstein_dist: float
    z_score: float
    is_alert: bool
    top_features: List[FeatureAttribution]
    summary: str
    lineage: LineageEvolution


def compute_top_feature_attributions(
    baseline_clusters: Sequence[MicroClusterSummary],
    target_clusters: Sequence[MicroClusterSummary],
    feature_names: Sequence[str] = KDD_FEATURE_NAMES,
    top_k: int = 3,
) -> List[FeatureAttribution]:
    """Compute per-feature standardized shift (delta_mu_j / sigma_j) from (N, LS, SS)."""
    if not baseline_clusters or not target_clusters:
        return []
    _, mu_base, sig_base = _aggregate_moments(baseline_clusters)
    _, mu_curr, _ = _aggregate_moments(target_clusters)

    dim = len(mu_base)
    names = list(feature_names) if len(feature_names) >= dim else [f"f{j}" for j in range(dim)]
    safe_sig = np.maximum(sig_base, 0.25)
    z_shifts = (mu_curr - mu_base) / safe_sig

    ranked_indices = sorted(range(dim), key=lambda j: abs(float(z_shifts[j])), reverse=True)
    return [
        FeatureAttribution(
            feature_name=names[j],
            feature_index=j,
            z_shift=float(z_shifts[j]),
        )
        for j in ranked_indices[:top_k]
    ]


class EvoGuardRadar:
    """d-Dimensional Cyber-Attack Radar combining SQL lineage & Moment-Wasserstein drift."""

    def __init__(
        self,
        feature_names: Sequence[str] = KDD_FEATURE_NAMES,
        z_threshold: float = 2.5,
        min_wasserstein_floor: float = 1.25,
        min_std_floor: float = 0.25,
        top_k: int = 3,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.z_threshold = float(z_threshold)
        self.min_wasserstein_floor = float(min_wasserstein_floor)
        self.min_std_floor = float(min_std_floor)
        self.top_k = int(top_k)
        self._baseline_w2_history: List[float] = []

    def _compute_adaptive_z(self, w2_dist: float) -> float:
        if not self._baseline_w2_history:
            return (w2_dist - 0.5) / max(self.min_std_floor, 1e-4)
        mean_w = float(np.mean(self._baseline_w2_history))
        std_w = max(float(np.std(self._baseline_w2_history)), self.min_std_floor)
        return (w2_dist - mean_w) / std_w

    def analyze_transition(
        self,
        prev_clusters: Sequence[MicroClusterSummary],
        curr_clusters: Sequence[MicroClusterSummary],
        bucket_prev: int,
        bucket_curr: int,
        lineage: Optional[LineageEvolution] = None,
        conn: Optional[Any] = None,
        run_id: Optional[str] = None,
    ) -> EvoGuardAlert:
        """Analyze a consecutive bucket transition and emit an EvoGuardAlert."""
        if lineage is None:
            lineage = classify_lineage_memory(
                prev_clusters, curr_clusters, bucket_prev=bucket_prev, bucket_curr=bucket_curr
            )

        w2_dist = bucket_moment_wasserstein(prev_clusters, curr_clusters)
        z_score = self._compute_adaptive_z(w2_dist)

        has_emerging = len(lineage.m_added) > 0 and lineage.added_mass_ratio >= 0.08
        is_alert = bool(
            (z_score >= self.z_threshold and w2_dist >= self.min_wasserstein_floor)
            or (has_emerging and w2_dist >= self.min_wasserstein_floor)
        )

        if not is_alert:
            self._baseline_w2_history.append(w2_dist)
            if len(self._baseline_w2_history) > 32:
                self._baseline_w2_history.pop(0)

        target_for_attr = lineage.m_added if lineage.m_added else list(curr_clusters)
        top_feats = compute_top_feature_attributions(
            prev_clusters,
            target_for_attr,
            feature_names=self.feature_names,
            top_k=self.top_k,
        )

        feat_str = ", ".join(f.format_tag() for f in top_feats)
        if is_alert:
            tag = f"M_added={len(lineage.m_added)}" if lineage.m_added else "DRIFT"
            summary = f"ATTACK ALERT ({tag}): {feat_str}"
        else:
            summary = (
                f"NORMAL (W2={w2_dist:.2f}, z={z_score:.2f}, "
                f"retained={len(lineage.m_retained)}, added={len(lineage.m_added)})"
            )

        alert = EvoGuardAlert(
            bucket_prev=int(bucket_prev),
            bucket_curr=int(bucket_curr),
            m_added_count=len(lineage.m_added),
            m_deleted_count=len(lineage.m_deleted),
            m_retained_count=len(lineage.m_retained),
            wasserstein_dist=float(w2_dist),
            z_score=float(z_score),
            is_alert=is_alert,
            top_features=top_feats,
            summary=summary,
            lineage=lineage,
        )

        if conn is not None and run_id is not None:
            self.log_alert_to_sql(conn, run_id, alert)
        return alert

    def analyze_sql_transition(
        self,
        conn: Any,
        table_name: str,
        run_id: str,
        bucket_prev: int,
        bucket_curr: int,
    ) -> EvoGuardAlert:
        """Run full SQL-native GIN `idlist &&` lineage + Moment-Wasserstein drift in PostgreSQL."""
        lineage = classify_lineage_sql(conn, table_name, run_id, bucket_prev, bucket_curr)
        tbl = pg_sql.Identifier(table_name)
        with conn.cursor() as cur:
            cur.execute(
                pg_sql.SQL(
                    "SELECT mc_id, n, ls, ss, idlist FROM {} "
                    "WHERE run_id = %s AND bucket = %s ORDER BY mc_id"
                ).format(tbl),
                (run_id, int(bucket_prev)),
            )
            prev_clusters = [
                MicroClusterSummary(
                    mc_id=int(r[0]),
                    n=int(r[1]),
                    ls=[float(x) for x in r[2]],
                    ss=[float(x) for x in r[3]],
                    idlist=[int(i) for i in (r[4] or [])],
                    bucket=int(bucket_prev),
                    run_id=run_id,
                )
                for r in cur.fetchall()
            ]
        curr_clusters = list(lineage.m_retained) + list(lineage.m_added)
        return self.analyze_transition(
            prev_clusters=prev_clusters,
            curr_clusters=curr_clusters,
            bucket_prev=bucket_prev,
            bucket_curr=bucket_curr,
            lineage=lineage,
            conn=conn,
            run_id=run_id,
        )

    @staticmethod
    def log_alert_to_sql(conn: Any, run_id: str, alert: EvoGuardAlert) -> int:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO evoguard_alerts (
                    run_id, bucket_prev, bucket_curr,
                    m_added_count, m_deleted_count, m_retained_count,
                    wasserstein_dist, z_score, is_alert,
                    top_features, summary
                ) VALUES (
                    %s, %s, %s,
                    %s, %s, %s,
                    %s, %s, %s,
                    %s::jsonb, %s
                )
                RETURNING alert_id
                """,
                (
                    run_id,
                    alert.bucket_prev,
                    alert.bucket_curr,
                    alert.m_added_count,
                    alert.m_deleted_count,
                    alert.m_retained_count,
                    alert.wasserstein_dist,
                    alert.z_score,
                    alert.is_alert,
                    json.dumps([f.to_dict() for f in alert.top_features]),
                    alert.summary,
                ),
            )
            alert_id = int(cur.fetchone()[0])
        if not conn.autocommit:
            conn.commit()
        return alert_id


def build_bucket_micro_clusters(
    records: Sequence[KDDRecord],
    bucket: int,
    prev_clusters: Optional[Sequence[MicroClusterSummary]] = None,
    absorb_radius: float = 3.2,
    run_id: str = "evoguard",
    start_mc_id: int = 1,
) -> Tuple[List[MicroClusterSummary], int]:
    """Ingest a bucket of d-D KDDRecords into additive MicroClusterSummaries with lineage."""
    active: List[MicroClusterSummary] = []
    prev_templates: List[Tuple[List[float], List[int]]] = []
    if prev_clusters:
        for p in prev_clusters:
            prev_templates.append((p.centroid(), list(p.idlist)))

    next_id = int(start_mc_id)

    for rec in records:
        vec = rec.vector
        dim = len(vec)

        best_idx = -1
        best_dist = float("inf")
        for idx, c in enumerate(active):
            d = euclidean_dist(vec, c.centroid())
            if d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx >= 0 and best_dist <= absorb_radius:
            c = active[best_idx]
            c.n += 1
            for j in range(dim):
                c.ls[j] += vec[j]
                c.ss[j] += vec[j] * vec[j]
            continue

        inherited_ids: List[int] = [next_id]
        for p_mu, p_ids in prev_templates:
            if euclidean_dist(vec, p_mu) <= absorb_radius:
                inherited_ids = sorted(set(p_ids) | {next_id})
                break

        active.append(
            MicroClusterSummary(
                mc_id=next_id,
                n=1,
                ls=[float(v) for v in vec],
                ss=[float(v) * float(v) for v in vec],
                idlist=inherited_ids,
                bucket=int(bucket),
                run_id=run_id,
            )
        )
        next_id += 1

    return active, next_id
