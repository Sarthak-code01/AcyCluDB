"""AcyCluDB Phase 3: Label-Free Contextual Bandit Compaction Tuner (AutoCompactBandit).

Implements disjoint Linear Upper Confidence Bound (LinUCB) in pure NumPy:
- 6D Context Vector x_t (100% SQL-derived from (N, LS, SS) & WAL telemetry, zero labels):
  [log_row_count, mean_rms_radius, std_rms_radius,
   mean_nn_centroid_dist, arrival_burstiness, wal_pressure_ratio]
- 6 Discrete Action Arms spanning (strategy, relative_delta_scale, relative_dist_scale)
  with automatic local variance/radius threshold scaling (prevents Seeds over-merging).
- Unsupervised real-time reward r_t computed strictly from (N, LS, SS) and WAL stats.
- Full SQL decision logging to `bandit_decisions`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from streamlab.mvcc_compactor import (
    MicroClusterSummary,
    cf_sse,
    euclidean_dist,
)

try:
    from psycopg import sql as pg_sql
except ImportError:  # pragma: no cover
    pg_sql = None  # type: ignore


CONTEXT_DIM = 6
CONTEXT_NAMES = (
    "log_row_count",
    "mean_rms_radius",
    "std_rms_radius",
    "mean_nn_centroid_dist",
    "arrival_burstiness",
    "wal_pressure_ratio",
)


@dataclass(frozen=True)
class BanditArm:
    """Discrete compaction arm with scale-invariant relative thresholds."""

    arm_idx: int
    name: str
    strategy: str  # 'off' | 'inplace_hot' | 'partition_swap'
    relative_delta_scale: float
    relative_dist_scale: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_idx": self.arm_idx,
            "name": self.name,
            "strategy": self.strategy,
            "relative_delta_scale": self.relative_delta_scale,
            "relative_dist_scale": self.relative_dist_scale,
        }


DEFAULT_ARMS: Tuple[BanditArm, ...] = (
    BanditArm(0, "off_preserve", "off", 0.0, 0.0),
    BanditArm(1, "hot_conservative", "inplace_hot", 0.25, 0.5),
    BanditArm(2, "hot_balanced", "inplace_hot", 0.75, 1.0),
    BanditArm(3, "swap_conservative", "partition_swap", 0.25, 0.5),
    BanditArm(4, "swap_balanced", "partition_swap", 0.75, 1.0),
    BanditArm(5, "swap_aggressive", "partition_swap", 1.5, 1.5),
)


@dataclass
class BucketStats:
    """Unsupervised SQL-derived bucket statistics used for context & threshold scaling."""

    row_count: int
    mean_n: float
    mean_rms_radius: float
    std_rms_radius: float
    mean_nn_centroid_dist: float
    arrival_burstiness: float
    wal_pressure_ratio: float
    total_sse: float

    def to_context_vector(self) -> np.ndarray:
        """Return 6D context vector x_t (stabilized for LinUCB)."""
        log_rows = math.log1p(max(0, self.row_count))
        return np.array(
            [
                log_rows,
                float(self.mean_rms_radius),
                float(self.std_rms_radius),
                float(self.mean_nn_centroid_dist),
                float(self.arrival_burstiness),
                float(self.wal_pressure_ratio),
            ],
            dtype=np.float64,
        )


def resolve_arm_thresholds(
    arm: BanditArm, stats: BucketStats
) -> Tuple[float, float, float]:
    """Scale (max_delta, max_dist, budget_delta_sse) by bucket's local spacing & variance.

    Anchors spatial scale to nearest-neighbor centroid spacing and 2x RMS radius so
    relative_dist_scale in {0.5, 1.0, 1.5} merges redundant sub-clusters within each mode
    without bridging across inter-mode gaps (solving the Seeds over-merging bug).
    """
    if arm.strategy == "off" or arm.relative_delta_scale <= 0.0 or arm.relative_dist_scale <= 0.0:
        return 0.0, 0.0, 0.0

    local_len = max(
        stats.mean_nn_centroid_dist,
        2.0 * stats.mean_rms_radius,
        1e-4,
    )
    local_var = max(
        0.5 * max(stats.mean_n, 1.0) * (local_len ** 2),
        1e-4,
    )

    max_dist = arm.relative_dist_scale * local_len
    max_delta = arm.relative_delta_scale * local_var
    budget_delta_sse = max_delta * max(2.0, 0.45 * max(stats.row_count, 1))
    return float(max_delta), float(max_dist), float(budget_delta_sse)


def _mean_nn_distance(centroids: Sequence[List[float]]) -> float:
    m = len(centroids)
    if m < 2:
        return 0.0
    total = 0.0
    for i in range(m):
        best = float("inf")
        ci = centroids[i]
        for j in range(m):
            if i == j:
                continue
            d = euclidean_dist(ci, centroids[j])
            if d < best:
                best = d
        if math.isfinite(best):
            total += best
    return total / float(m)


def extract_bucket_stats(
    clusters: Sequence[MicroClusterSummary],
    arrival_burstiness: float = 1.0,
    wal_pressure_ratio: float = 0.0,
) -> BucketStats:
    """Compute 100% label-free BucketStats strictly from (N, LS, SS)."""
    row_count = len(clusters)
    if row_count == 0:
        return BucketStats(
            row_count=0,
            mean_n=0.0,
            mean_rms_radius=0.0,
            std_rms_radius=0.0,
            mean_nn_centroid_dist=0.0,
            arrival_burstiness=float(arrival_burstiness),
            wal_pressure_ratio=float(wal_pressure_ratio),
            total_sse=0.0,
        )

    radii = [c.rms_radius() for c in clusters]
    centroids = [c.centroid() for c in clusters]
    mean_n = sum(float(c.n) for c in clusters) / float(row_count)
    mean_r = float(np.mean(radii))
    std_r = float(np.std(radii))
    mean_nn = _mean_nn_distance(centroids)
    total_sse = sum(c.sse() for c in clusters)

    return BucketStats(
        row_count=row_count,
        mean_n=mean_n,
        mean_rms_radius=mean_r,
        std_rms_radius=std_r,
        mean_nn_centroid_dist=mean_nn,
        arrival_burstiness=float(arrival_burstiness),
        wal_pressure_ratio=float(wal_pressure_ratio),
        total_sse=total_sse,
    )


def extract_context_from_sql(
    conn: Any,
    table_name: str,
    run_id: str,
    bucket: int,
    arrival_burstiness: float = 1.0,
    wal_pressure_ratio: float = 0.0,
) -> Tuple[np.ndarray, BucketStats]:
    """Derive the 6D LinUCB context vector strictly from PostgreSQL micro-cluster rows."""
    with conn.cursor() as cur:
        cur.execute(
            pg_sql.SQL(
                "SELECT mc_id, n, ls, ss, idlist FROM {} "
                "WHERE run_id = %s AND bucket = %s ORDER BY mc_id"
            ).format(pg_sql.Identifier(table_name)),
            (run_id, int(bucket)),
        )
        clusters = [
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
    stats = extract_bucket_stats(
        clusters,
        arrival_burstiness=arrival_burstiness,
        wal_pressure_ratio=wal_pressure_ratio,
    )
    return stats.to_context_vector(), stats


def unsupervised_separation_score(
    clusters: Sequence[MicroClusterSummary],
    radius_floor: Optional[float] = None,
) -> float:
    """Label-free cluster separation index (inverse Davies-Bouldin style) from (N, LS, SS).

    Uses a singleton-safe radius floor so merging 1-point micro-clusters (r=0) into compact
    within-mode clusters does not artificially inflate sep_before, while cross-mode
    over-merging (where rms_i balloons relative to d_nn) causes a sharp drop.
    """
    m = len(clusters)
    if m < 2:
        return 0.0
    centroids = [c.centroid() for c in clusters]
    radii = [c.rms_radius() for c in clusters]
    nonzero = [r for r in radii if r > 1e-6]
    if radius_floor is None:
        radius_floor = max(float(np.median(nonzero)) if nonzero else 0.25, 0.25)

    scores: List[float] = []
    for i in range(m):
        best_dist = float("inf")
        best_j = -1
        ci = centroids[i]
        for j in range(m):
            if i == j:
                continue
            d = euclidean_dist(ci, centroids[j])
            if d < best_dist:
                best_dist = d
                best_j = j
        if best_j >= 0:
            ri = max(radii[i], radius_floor)
            rj = max(radii[best_j], radius_floor)
            scores.append(min(best_dist / (ri + rj), 10.0))
    return float(np.mean(scores)) if scores else 0.0


def _total_scatter(clusters: Sequence[MicroClusterSummary]) -> float:
    """Exact total scatter (within + between SSE) computed strictly from (N, LS, SS)."""
    if not clusters:
        return 0.0
    total_n = sum(c.n for c in clusters)
    if total_n <= 0:
        return 0.0
    dim = clusters[0].dim
    total_ls = [0.0] * dim
    total_ss = [0.0] * dim
    for c in clusters:
        for j in range(dim):
            total_ls[j] += c.ls[j]
            total_ss[j] += c.ss[j]
    return cf_sse(total_n, total_ls, total_ss)


@dataclass
class RewardBreakdown:
    reward: float
    row_reduction_ratio: float
    normalized_added_sse_penalty: float
    separation_degradation: float
    wal_mb_per_1k_rows: float
    sep_before: float
    sep_after: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "reward": self.reward,
            "row_reduction_ratio": self.row_reduction_ratio,
            "normalized_added_sse_penalty": self.normalized_added_sse_penalty,
            "separation_degradation": self.separation_degradation,
            "wal_mb_per_1k_rows": self.wal_mb_per_1k_rows,
            "sep_before": self.sep_before,
            "sep_after": self.sep_after,
        }


def compute_unsupervised_reward(
    clusters_before: Sequence[MicroClusterSummary],
    clusters_after: Sequence[MicroClusterSummary],
    added_sse: float,
    wal_bytes: int = 0,
    w1: float = 1.0,
    w2: float = 1.6,
    w3: float = 1.2,
    w4: float = 0.08,
) -> RewardBreakdown:
    """Compute label-free real-time compaction reward strictly from (N, LS, SS) & WAL bytes.

    r_t = w1 * row_reduction_ratio
        - w2 * normalized_added_sse_penalty
        - w3 * unsupervised_cluster_separation_degradation
        - w4 * wal_mb_per_1k_rows
    """
    rows_before = len(clusters_before)
    rows_after = len(clusters_after)

    row_reduction_ratio = (
        float(max(0, rows_before - rows_after)) / float(max(rows_before, 1))
    )

    total_scatter = max(_total_scatter(clusters_before), 1e-6)
    norm_added_sse = min(float(max(0.0, added_sse)) / total_scatter, 5.0)

    nonzero_r = [c.rms_radius() for c in clusters_before if c.rms_radius() > 1e-6]
    shared_floor = max(float(np.median(nonzero_r)) if nonzero_r else 0.25, 0.25)
    sep_before = unsupervised_separation_score(clusters_before, radius_floor=shared_floor)
    sep_after = unsupervised_separation_score(clusters_after, radius_floor=shared_floor)

    if sep_before > 1e-6:
        sep_degradation = max(0.0, (sep_before - sep_after) / sep_before)
    else:
        sep_degradation = 0.0
    if rows_before >= 2 and rows_after <= 1:
        sep_degradation = max(sep_degradation, 1.0)

    wal_mb = float(max(0, wal_bytes)) / (1024.0 * 1024.0)
    wal_mb_per_1k = wal_mb / max(float(rows_before) / 1000.0, 0.01)

    reward = (
        w1 * row_reduction_ratio
        - w2 * norm_added_sse
        - w3 * sep_degradation
        - w4 * wal_mb_per_1k
    )

    return RewardBreakdown(
        reward=float(reward),
        row_reduction_ratio=float(row_reduction_ratio),
        normalized_added_sse_penalty=float(norm_added_sse),
        separation_degradation=float(sep_degradation),
        wal_mb_per_1k_rows=float(wal_mb_per_1k),
        sep_before=float(sep_before),
        sep_after=float(sep_after),
    )


@dataclass
class BanditDecision:
    arm_idx: int
    arm: BanditArm
    context: List[float]
    ucb_scores: Dict[str, float]
    mean_scores: Dict[str, float]
    uncertainty_bonuses: Dict[str, float]
    resolved_max_delta: float
    resolved_max_dist: float
    resolved_budget_delta_sse: float


class AutoCompactBandit:
    """Disjoint LinUCB contextual bandit for label-free compaction tuning."""

    def __init__(
        self,
        arms: Sequence[BanditArm] = DEFAULT_ARMS,
        context_dim: int = CONTEXT_DIM,
        alpha: float = 0.65,
        ridge_lambda: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.arms: Tuple[BanditArm, ...] = tuple(arms)
        self.context_dim: int = int(context_dim)
        self.alpha: float = float(alpha)
        self.ridge_lambda: float = float(ridge_lambda)
        self.seed: int = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self._A: List[np.ndarray] = [
            self.ridge_lambda * np.eye(self.context_dim, dtype=np.float64)
            for _ in self.arms
        ]
        self._b: List[np.ndarray] = [
            np.zeros(self.context_dim, dtype=np.float64) for _ in self.arms
        ]
        self._pull_counts: List[int] = [0 for _ in self.arms]
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def _normalize_context(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 10.0:
            arr = arr * (10.0 / norm)
        return arr

    def _theta(self, arm_idx: int) -> np.ndarray:
        return np.linalg.solve(self._A[arm_idx], self._b[arm_idx])

    def inspect_weights(self) -> Dict[str, List[float]]:
        """Return learned linear weights theta_a for every arm."""
        return {
            arm.name: [float(v) for v in self._theta(i)]
            for i, arm in enumerate(self.arms)
        }

    def pull_counts(self) -> Dict[str, int]:
        return {arm.name: int(self._pull_counts[i]) for i, arm in enumerate(self.arms)}

    def select_arm(
        self,
        context: Sequence[float] | np.ndarray,
        bucket_stats: Optional[BucketStats] = None,
    ) -> BanditDecision:
        """Select the highest-UCB compaction arm for the 6D context vector."""
        x = self._normalize_context(np.asarray(context, dtype=np.float64))
        if x.shape[0] != self.context_dim:
            raise ValueError(
                f"Expected context of dim {self.context_dim}, got {x.shape[0]}"
            )

        ucb_scores: Dict[str, float] = {}
        mean_scores: Dict[str, float] = {}
        uncertainty_bonuses: Dict[str, float] = {}

        best_idx = 0
        best_score = -float("inf")
        tie_eps = self._rng.uniform(0.0, 1e-9, size=len(self.arms))

        for i, arm in enumerate(self.arms):
            A_inv_x = np.linalg.solve(self._A[i], x)
            theta = np.linalg.solve(self._A[i], self._b[i])
            mean_val = float(np.dot(theta, x))
            bonus = self.alpha * math.sqrt(max(float(np.dot(x, A_inv_x)), 0.0))
            score = mean_val + bonus

            ucb_scores[arm.name] = score
            mean_scores[arm.name] = mean_val
            uncertainty_bonuses[arm.name] = bonus

            if score + float(tie_eps[i]) > best_score:
                best_score = score + float(tie_eps[i])
                best_idx = i

        chosen_arm = self.arms[best_idx]
        if bucket_stats is not None:
            max_delta, max_dist, budget_sse = resolve_arm_thresholds(
                chosen_arm, bucket_stats
            )
        else:
            max_delta, max_dist, budget_sse = (
                chosen_arm.relative_delta_scale,
                chosen_arm.relative_dist_scale,
                chosen_arm.relative_delta_scale * 10.0,
            )

        return BanditDecision(
            arm_idx=best_idx,
            arm=chosen_arm,
            context=[float(v) for v in x],
            ucb_scores=ucb_scores,
            mean_scores=mean_scores,
            uncertainty_bonuses=uncertainty_bonuses,
            resolved_max_delta=max_delta,
            resolved_max_dist=max_dist,
            resolved_budget_delta_sse=budget_sse,
        )

    def update(
        self,
        arm_idx: int,
        context: Sequence[float] | np.ndarray,
        reward: float,
    ) -> None:
        """Online LinUCB parameter update for the chosen arm."""
        x = self._normalize_context(np.asarray(context, dtype=np.float64))
        self._A[arm_idx] += np.outer(x, x)
        self._b[arm_idx] += float(reward) * x
        self._pull_counts[arm_idx] += 1
        self.history.append(
            {
                "arm_idx": int(arm_idx),
                "arm_name": self.arms[arm_idx].name,
                "reward": float(reward),
                "context": [float(v) for v in x],
            }
        )

    @staticmethod
    def log_decision_to_sql(
        conn: Any,
        run_id: str,
        bucket: int,
        decision: BanditDecision,
        reward: Optional[float] = None,
        reward_components: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Persist bandit decision (context, UCB scores, chosen arm, reward) to `bandit_decisions`."""
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO bandit_decisions (
                    run_id, bucket, context_vec, ucb_scores,
                    chosen_arm_idx, chosen_arm_name, arm_config,
                    reward, reward_components
                ) VALUES (
                    %s, %s, %s, %s::jsonb,
                    %s, %s, %s::jsonb,
                    %s, %s::jsonb
                )
                RETURNING decision_id
                """,
                (
                    run_id,
                    int(bucket),
                    [float(v) for v in decision.context],
                    json.dumps(decision.ucb_scores),
                    int(decision.arm_idx),
                    decision.arm.name,
                    json.dumps(
                        {
                            **decision.arm.to_dict(),
                            "resolved_max_delta": decision.resolved_max_delta,
                            "resolved_max_dist": decision.resolved_max_dist,
                            "resolved_budget_delta_sse": decision.resolved_budget_delta_sse,
                        }
                    ),
                    float(reward) if reward is not None else None,
                    json.dumps(reward_components) if reward_components is not None else None,
                ),
            )
            decision_id = int(cur.fetchone()[0])
        if not conn.autocommit:
            conn.commit()
        return decision_id
