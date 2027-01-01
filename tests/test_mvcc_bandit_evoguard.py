"""AcyCluDB Phase 3 Test Suite: MVCC Partition-Swap, LinUCB Bandit, and EvoGuard Radar."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from streamlab.bandit import (
    CONTEXT_DIM,
    DEFAULT_ARMS,
    AutoCompactBandit,
    compute_unsupervised_reward,
    extract_bucket_stats,
    extract_context_from_sql,
)
from streamlab.evoguard import (
    EvoGuardRadar,
    build_bucket_micro_clusters,
)
from streamlab.kdd_stream import KDD_FEATURE_NAMES, generate_kdd_stream
from streamlab.mvcc_compactor import (
    MVCCCompactor,
    MicroClusterSummary,
    sequential_compact_clusters,
    verify_cf_conservation,
)

DEFAULT_DSN = (
    "host=127.0.0.1 port=55439 dbname=streamdb "
    "user=stream password=local_demo_only"
)


def _load_or_build_seeds_dataset(seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Load local data/seeds_dataset.txt if present, else generate faithful 7D Seeds-scale data."""
    seeds_path = Path(__file__).resolve().parent.parent / "data" / "seeds_dataset.txt"
    if seeds_path.exists():
        rows = []
        labels = []
        for line in seeds_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 8:
                rows.append([float(v) for v in parts[:7]])
                labels.append(int(float(parts[7])) - 1)
        if len(rows) >= 100:
            X = np.asarray(rows, dtype=np.float64)
            y = np.asarray(labels, dtype=np.int64)
            X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-6)
            return X, y

    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [0.0, 0.0, 0.5, 0.0, 0.0, -0.4, -0.3],
            [1.6, 1.5, 0.2, 1.4, 1.5, 0.1, 1.5],
            [-1.5, -1.5, -0.7, -1.4, -1.5, 0.6, -1.1],
        ],
        dtype=np.float64,
    )
    xs, ys = [], []
    for k in range(3):
        pts = rng.normal(loc=centers[k], scale=0.38, size=(70, 7))
        xs.append(pts)
        ys.append(np.full(70, k, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


def _build_fine_micro_clusters(
    X: np.ndarray, radius: float = 0.85, bucket: int = 0
) -> List[MicroClusterSummary]:
    mcs: List[MicroClusterSummary] = []
    next_id = 1
    for idx, pt in enumerate(X):
        best_i = -1
        best_d = float("inf")
        for i, c in enumerate(mcs):
            mu = np.asarray(c.centroid(), dtype=np.float64)
            d = float(np.linalg.norm(pt - mu))
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0 and best_d <= radius:
            c = mcs[best_i]
            c.n += 1
            for j in range(len(pt)):
                c.ls[j] += float(pt[j])
                c.ss[j] += float(pt[j] * pt[j])
            c.idlist.append(idx)
        else:
            mcs.append(
                MicroClusterSummary(
                    mc_id=next_id,
                    n=1,
                    ls=[float(v) for v in pt],
                    ss=[float(v * v) for v in pt],
                    idlist=[idx],
                    bucket=bucket,
                    run_id="seeds",
                )
            )
            next_id += 1
    return mcs


def _weighted_kmeans_macro_labels(
    clusters: Sequence[MicroClusterSummary],
    X: np.ndarray,
    k: int = 3,
    seed: int = 42,
) -> np.ndarray:
    if not clusters:
        return np.zeros(len(X), dtype=np.int64)
    centroids = np.asarray([c.centroid() for c in clusters], dtype=np.float64)
    weights = np.asarray([float(c.n) for c in clusters], dtype=np.float64)
    k_eff = min(k, len(clusters))

    chosen = [int(np.argmax(weights))]
    while len(chosen) < k_eff:
        dists = np.min(
            [np.sum((centroids - centroids[idx]) ** 2, axis=1) for idx in chosen],
            axis=0,
        )
        probs = dists * weights
        if float(np.sum(probs)) <= 1e-12:
            remaining = [i for i in range(len(clusters)) if i not in chosen]
            chosen.append(remaining[0])
        else:
            chosen.append(int(np.argmax(probs)))
    centers = centroids[chosen].copy()

    for _ in range(25):
        d2 = np.sum((centroids[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(d2, axis=1)
        new_centers = centers.copy()
        for j in range(k_eff):
            mask = assign == j
            if np.any(mask):
                w_sub = weights[mask]
                new_centers[j] = np.sum(centroids[mask] * w_sub[:, None], axis=0) / np.sum(w_sub)
        if np.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers

    pt_d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(pt_d2, axis=1)


def _adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(y_true)
    if n < 2:
        return 1.0
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    for i, c in enumerate(classes):
        for j, k in enumerate(clusters):
            contingency[i, j] = int(np.sum((y_true == c) & (y_pred == k)))

    def comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1) // 2))

    sum_comb_c = comb2(np.sum(contingency, axis=1))
    sum_comb_k = comb2(np.sum(contingency, axis=0))
    sum_comb = comb2(contingency)
    total_comb = float(n * (n - 1) // 2)

    expected = (sum_comb_c * sum_comb_k) / max(total_comb, 1.0)
    max_idx = 0.5 * (sum_comb_c + sum_comb_k)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((sum_comb - expected) / denom)


def _make_synthetic_clusters(
    n_clusters: int = 48, dim: int = 4, bucket: int = 0, seed: int = 7
) -> List[MicroClusterSummary]:
    rng = np.random.default_rng(seed)
    modes = np.array([[0.0] * dim, [12.0] * dim, [-12.0] * dim], dtype=np.float64)
    clusters: List[MicroClusterSummary] = []
    for idx in range(n_clusters):
        mode = modes[idx % 3]
        pts = rng.normal(loc=mode + rng.normal(0.0, 0.35, size=dim), scale=0.2, size=(12, dim))
        clusters.append(
            MicroClusterSummary(
                mc_id=idx + 1,
                n=len(pts),
                ls=np.sum(pts, axis=0).tolist(),
                ss=np.sum(pts * pts, axis=0).tolist(),
                idlist=[1000 * bucket + idx + 1],
                bucket=bucket,
                run_id="mvcc_test",
            )
        )
    return clusters


class TestCFMathAndSequentialCompaction(unittest.TestCase):
    def test_exact_cf_conservation_and_budget(self) -> None:
        clusters = _make_synthetic_clusters(n_clusters=36, dim=4, bucket=1, seed=11)
        budget = 15.0
        plan = sequential_compact_clusters(
            clusters, max_delta=4.0, max_dist=2.5, budget_delta_sse=budget
        )
        self.assertLess(plan.rows_after, plan.rows_before)
        self.assertGreater(len(plan.merge_ops), 0)
        self.assertLessEqual(plan.total_added_sse, budget + 1e-9)
        self.assertTrue(verify_cf_conservation(clusters, plan.compacted_clusters))


class TestAutoCompactBandit(unittest.TestCase):
    def test_linucb_determinism_and_weight_inspection(self) -> None:
        b1 = AutoCompactBandit(seed=123)
        b2 = AutoCompactBandit(seed=123)
        clusters = _make_synthetic_clusters(n_clusters=24, dim=4, bucket=0, seed=5)
        stats = extract_bucket_stats(clusters, arrival_burstiness=1.2, wal_pressure_ratio=0.1)
        ctx = stats.to_context_vector()
        self.assertEqual(ctx.shape, (CONTEXT_DIM,))

        d1 = b1.select_arm(ctx, bucket_stats=stats)
        d2 = b2.select_arm(ctx, bucket_stats=stats)
        self.assertEqual(d1.arm_idx, d2.arm_idx)
        self.assertEqual(set(d1.ucb_scores.keys()), {a.name for a in DEFAULT_ARMS})

        b1.update(d1.arm_idx, ctx, reward=0.75)
        weights = b1.inspect_weights()
        self.assertEqual(len(weights), len(DEFAULT_ARMS))
        self.assertTrue(any(abs(v) > 0.0 for v in weights[d1.arm.name]))

    def test_bandit_protects_seeds_macro_ari_vs_static_default(self) -> None:
        """Verify AutoCompactBandit protects/improves Macro-ARI on Seeds vs static over-merging."""
        X, y_true = _load_or_build_seeds_dataset(seed=42)
        base_clusters = _build_fine_micro_clusters(X, radius=0.85, bucket=0)
        self.assertGreaterEqual(len(base_clusters), 15)

        static_plan = sequential_compact_clusters(
            base_clusters,
            max_delta=800.0,
            max_dist=10.0,
            budget_delta_sse=5000.0,
        )
        static_labels = _weighted_kmeans_macro_labels(
            static_plan.compacted_clusters, X, k=3, seed=42
        )
        static_ari = _adjusted_rand_index(y_true, static_labels)

        bandit = AutoCompactBandit(alpha=0.5, seed=42)
        for step in range(18):
            stats = extract_bucket_stats(
                base_clusters,
                arrival_burstiness=1.0 + 0.05 * (step % 3),
                wal_pressure_ratio=0.25,
            )
            ctx = stats.to_context_vector()
            decision = bandit.select_arm(ctx, bucket_stats=stats)
            plan = sequential_compact_clusters(
                base_clusters,
                max_delta=decision.resolved_max_delta,
                max_dist=decision.resolved_max_dist,
                budget_delta_sse=decision.resolved_budget_delta_sse,
            )
            sim_wal = (
                0
                if decision.arm.strategy == "off"
                else (40_000 if decision.arm.strategy == "partition_swap" else 140_000)
            )
            rb = compute_unsupervised_reward(
                base_clusters,
                plan.compacted_clusters,
                added_sse=plan.total_added_sse,
                wal_bytes=sim_wal,
            )
            bandit.update(decision.arm_idx, ctx, rb.reward)

        final_stats = extract_bucket_stats(
            base_clusters, arrival_burstiness=1.0, wal_pressure_ratio=0.25
        )
        final_ctx = final_stats.to_context_vector()
        bandit_eval = AutoCompactBandit(alpha=0.0, seed=42)
        bandit_eval._A = bandit._A
        bandit_eval._b = bandit._b
        best_dec = bandit_eval.select_arm(final_ctx, bucket_stats=final_stats)
        bandit_plan = sequential_compact_clusters(
            base_clusters,
            max_delta=best_dec.resolved_max_delta,
            max_dist=best_dec.resolved_max_dist,
            budget_delta_sse=best_dec.resolved_budget_delta_sse,
        )
        bandit_labels = _weighted_kmeans_macro_labels(
            bandit_plan.compacted_clusters, X, k=3, seed=42
        )
        bandit_ari = _adjusted_rand_index(y_true, bandit_labels)
        row_reduction = (len(base_clusters) - len(bandit_plan.compacted_clusters)) / float(
            len(base_clusters)
        )

        self.assertGreater(bandit_ari, static_ari)
        self.assertGreaterEqual(bandit_ari, 0.55)
        self.assertGreaterEqual(row_reduction, 0.25)
        self.assertTrue(verify_cf_conservation(base_clusters, bandit_plan.compacted_clusters))


class TestEvoGuardRadar(unittest.TestCase):
    def test_evoguard_detects_neptune_smurf_portsweep_with_feature_attribution(self) -> None:
        records = generate_kdd_stream(n_buckets=8, points_per_bucket=100, seed=42)
        by_bucket: Dict[int, list] = {}
        for r in records:
            by_bucket.setdefault(r.bucket, []).append(r)

        radar = EvoGuardRadar(feature_names=KDD_FEATURE_NAMES, z_threshold=2.2)
        bucket_mcs: Dict[int, List[MicroClusterSummary]] = {}
        next_mc_id = 1
        alerts = {}

        for b in range(8):
            prev = bucket_mcs.get(b - 1)
            mcs, next_mc_id = build_bucket_micro_clusters(
                by_bucket[b],
                bucket=b,
                prev_clusters=prev,
                absorb_radius=3.2,
                start_mc_id=next_mc_id,
            )
            bucket_mcs[b] = mcs
            if prev is not None:
                alerts[b] = radar.analyze_transition(
                    prev_clusters=prev,
                    curr_clusters=mcs,
                    bucket_prev=b - 1,
                    bucket_curr=b,
                )

        self.assertFalse(alerts[1].is_alert, alerts[1].summary)
        self.assertFalse(alerts[2].is_alert, alerts[2].summary)

        neptune_alert = alerts[3]
        self.assertTrue(neptune_alert.is_alert, neptune_alert.summary)
        self.assertGreater(neptune_alert.m_added_count, 0)
        self.assertIn("ATTACK ALERT (M_added=", neptune_alert.summary)
        neptune_top = {f.feature_name for f in neptune_alert.top_features}
        self.assertTrue(bool(neptune_top & {"serror_rate", "count", "same_srv_rate"}))

        smurf_alert = alerts[5]
        self.assertTrue(smurf_alert.is_alert, smurf_alert.summary)
        self.assertGreater(smurf_alert.m_added_count, 0)
        smurf_top = {f.feature_name for f in smurf_alert.top_features}
        self.assertTrue(bool(smurf_top & {"srv_count", "count", "src_bytes"}))

        sweep_alert = alerts[6]
        self.assertTrue(sweep_alert.is_alert, sweep_alert.summary)
        self.assertGreater(sweep_alert.m_added_count, 0)
        sweep_top = {f.feature_name for f in sweep_alert.top_features}
        self.assertTrue(bool(sweep_top & {"rerror_rate", "duration", "same_srv_rate"}))


def _try_connect_postgres():
    try:
        import psycopg
    except ImportError:
        return None
    dsn = os.environ.get("STREAM_DSN", DEFAULT_DSN)
    try:
        return psycopg.connect(dsn, connect_timeout=2)
    except Exception:
        return None


class TestLivePostgresMVCCAndEvoGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conn = _try_connect_postgres()
        if cls.conn is None:
            raise unittest.SkipTest(
                "PostgreSQL not reachable (set STREAM_DSN or start compose.yaml on port 55439)."
            )
        cls.compactor = MVCCCompactor()
        cls.compactor.apply_migration(cls.conn)

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "conn", None) is not None:
            cls.conn.close()

    def test_partition_swap_cf_conservation_and_zero_dead_tuples(self) -> None:
        clusters = _make_synthetic_clusters(n_clusters=60, dim=4, bucket=901, seed=99)
        reports = self.compactor.benchmark_modes(
            self.conn,
            run_id_prefix="test_p3_mvcc",
            bucket=901,
            clusters=clusters,
            max_delta=6.0,
            max_dist=3.0,
            budget_delta_sse=50.0,
        )

        rep_inplace = reports["inplace"]
        rep_hot = reports["inplace_hot"]
        rep_swap = reports["partition_swap"]

        self.assertTrue(rep_inplace.cf_conserved)
        self.assertTrue(rep_hot.cf_conserved)
        self.assertTrue(rep_swap.cf_conserved)

        self.assertEqual(rep_inplace.rows_after, rep_swap.rows_after)
        self.assertEqual(rep_inplace.rows_after, rep_hot.rows_after)
        self.assertLess(rep_swap.rows_after, rep_swap.rows_before)
        self.assertAlmostEqual(rep_inplace.added_sse, rep_swap.added_sse, places=6)

        self.assertEqual(rep_swap.mvcc_stats.n_dead_tup, 0)
        self.assertGreater(rep_inplace.mvcc_stats.n_dead_tup, 0)
        self.assertLess(rep_swap.mvcc_stats.n_dead_tup, rep_inplace.mvcc_stats.n_dead_tup)

        self.assertGreater(rep_inplace.wal_bytes, 0)
        self.assertGreater(rep_swap.wal_bytes, 0)
        self.assertGreater(rep_swap.mvcc_stats.total_relation_bytes, 0)
        self.assertGreater(
            rep_swap.explain_stats.shared_hit_blocks + rep_swap.explain_stats.shared_read_blocks,
            0,
        )

    def test_bandit_sql_context_and_decision_logging(self) -> None:
        clusters = _make_synthetic_clusters(n_clusters=24, dim=4, bucket=902, seed=17)
        self.compactor.seed_bucket(
            self.conn, "partition_swap", "test_p3_bandit", 902, clusters
        )
        ctx, stats = extract_context_from_sql(
            self.conn,
            table_name="micro_clusters_part",
            run_id="test_p3_bandit",
            bucket=902,
            arrival_burstiness=1.3,
            wal_pressure_ratio=0.2,
        )
        self.assertEqual(ctx.shape, (CONTEXT_DIM,))
        self.assertEqual(stats.row_count, 24)

        bandit = AutoCompactBandit(seed=42)
        decision = bandit.select_arm(ctx, bucket_stats=stats)
        dec_id = bandit.log_decision_to_sql(
            self.conn,
            run_id="test_p3_bandit",
            bucket=902,
            decision=decision,
            reward=0.42,
            reward_components={"row_reduction_ratio": 0.5},
        )
        self.assertGreater(dec_id, 0)

    def test_evoguard_sql_lineage_and_alert_persistence(self) -> None:
        records = generate_kdd_stream(n_buckets=4, points_per_bucket=90, seed=42)
        b2 = [r for r in records if r.bucket == 2]
        b3 = [r for r in records if r.bucket == 3]

        mcs_prev, next_id = build_bucket_micro_clusters(
            b2, bucket=910, prev_clusters=None, absorb_radius=3.2, run_id="test_p3_evo"
        )
        mcs_curr, _ = build_bucket_micro_clusters(
            b3, bucket=911, prev_clusters=mcs_prev, absorb_radius=3.2, run_id="test_p3_evo", start_mc_id=next_id
        )

        self.compactor.seed_bucket(self.conn, "partition_swap", "test_p3_evo", 910, mcs_prev)
        self.compactor.seed_bucket(self.conn, "partition_swap", "test_p3_evo", 911, mcs_curr)

        radar = EvoGuardRadar(feature_names=KDD_FEATURE_NAMES, z_threshold=2.0)
        alert = radar.analyze_sql_transition(
            self.conn,
            table_name="micro_clusters_part",
            run_id="test_p3_evo",
            bucket_prev=910,
            bucket_curr=911,
        )
        self.assertTrue(alert.is_alert, alert.summary)
        self.assertGreater(alert.m_added_count, 0)
        self.assertIn("ATTACK ALERT", alert.summary)


if __name__ == "__main__":
    unittest.main()
