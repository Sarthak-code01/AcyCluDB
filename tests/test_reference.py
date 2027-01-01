"""Reference CluStream, PyramidalSnapshots, quality metrics, workloads, and settings tests."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from streamlab import clustream, data, demo, quality, workloads
from streamlab.model import MicroCluster


class TestReference(unittest.TestCase):
    def test_clustream_warmup_initialization(self) -> None:
        wl = workloads.load("separated", count=200, seed=1)
        cs = clustream.CluStream(q=16, warmup=64)
        for _, t, pt in wl["records"][:63]:
            cs.process(pt, t)
        self.assertFalse(cs.initialized)
        _, t64, p64 = wl["records"][63]
        cs.process(p64, t64)
        self.assertTrue(cs.initialized)
        self.assertLessEqual(len(cs.active), 16)
        self.assertEqual(sum(c.n for c in cs.active), 64)

    def test_clustream_active_capacity_bound(self) -> None:
        wl = workloads.load("outliers", count=500, seed=2)
        cs = clustream.CluStream(q=16, warmup=64)
        for _, t, pt in wl["records"]:
            cs.process(pt, t)
            if cs.initialized:
                self.assertLessEqual(len(cs.active), 16)

    def test_clustream_relevance_small_n_uses_mean(self) -> None:
        cs = clustream.CluStream(m=10)
        mc = MicroCluster.from_point(1, 0, (0.0, 0.0), 10.0)
        mc.update((0.1, 0.1), 20.0)
        self.assertAlmostEqual(cs.relevance(mc), 15.0, places=9)

    def test_clustream_relevance_large_n_normal_quantile(self) -> None:
        cs = clustream.CluStream(m=10)
        mc = MicroCluster.from_point(1, 0, (0.0, 0.0), 0.0)
        for t in range(1, 50):
            mc.update((0.0, 0.0), float(t))
        rel = cs.relevance(mc)
        # Lower quantile m/(2N) = 10/100 = 0.10 must be strictly below the mean (24.5).
        self.assertLess(rel, mc.mean_time)
        self.assertGreater(rel, 0.0)

    def test_clustream_stale_replacement_tracks_discarded_n(self) -> None:
        cs = clustream.CluStream(q=4, warmup=8, m=2, age_threshold=20.0)
        for i in range(8):
            cs.process((float(i * 10), 0.0), float(i))
        # Advance timestamp past age_threshold with a far-away point to force replacement.
        cs.process((1000.0, 1000.0), 100.0)
        self.assertGreaterEqual(cs.replacements, 1)
        self.assertGreater(cs.discarded_n, 0)
        self.assertEqual(sum(c.n for c in cs.active) + cs.discarded_n, cs.processed)

    def test_clustream_closest_pair_merge_unions_idlist(self) -> None:
        cs = clustream.CluStream(q=4, warmup=8, m=2, age_threshold=10000.0)
        for i in range(8):
            cs.process((float(i * 10), 0.0), float(i))
        cs.process((500.0, 500.0), 9.0)
        self.assertGreaterEqual(cs.merges, 1)
        self.assertTrue(any(len(c.idlist) >= 2 for c in cs.active))

    def test_clustream_rejects_non_monotone_time(self) -> None:
        cs = clustream.CluStream(q=4, warmup=8)
        cs.process((0.0, 0.0), 5.0)
        with self.assertRaises(ValueError):
            cs.process((1.0, 1.0), 4.0)

    def test_pyramidal_snapshots_retention_limit_per_order(self) -> None:
        snaps = clustream.PyramidalSnapshots(alpha=2, l=2, tick=4)
        mc = MicroCluster.from_point(1, 0, (0.0, 0.0), 0.0)
        for i in range(1, 401):
            mc.update((0.0, 0.0), float(i))
            snaps.maybe_capture(float(i), [mc])
        self.assertEqual(snaps.max_per_order, 5)
        for order, lst in snaps.orders.items():
            self.assertLessEqual(len(lst), 5, f"Order {order} exceeded 5 snapshots")

    def test_pyramidal_snapshots_horizon_subtraction_accuracy(self) -> None:
        snaps = clustream.PyramidalSnapshots(alpha=2, l=2, tick=10)
        mc = MicroCluster.from_point(1, 0, (1.0, 1.0), 0.0)
        snaps.maybe_capture(0.0, [mc])
        for t in range(1, 40):
            mc.update((1.0, 1.0), float(t))
            snaps.maybe_capture(float(t), [mc])
        h = snaps.horizon([mc], current_time=39.0, length=15.0)
        self.assertLessEqual(h["actual_start"], h["requested_start"])
        self.assertGreater(h["represented_n"], 0)
        self.assertLess(h["represented_n"], mc.n)

    def test_pyramidal_snapshots_horizon_before_first_snapshot(self) -> None:
        snaps = clustream.PyramidalSnapshots(alpha=2, l=2, tick=50)
        mc = MicroCluster.from_point(1, 0, (1.0, 2.0), 1.0)
        h = snaps.horizon([mc], current_time=10.0, length=100.0)
        self.assertIsNone(h["snapshot_clock"])
        self.assertEqual(h["represented_n"], 1)

    def test_clustream_run_records_end_to_end(self) -> None:
        wl = workloads.load("drift", count=600, seed=7)
        cs = clustream.CluStream(q=32, warmup=128)
        res = cs.run_records(wl["records"], labels=wl["labels"], k=wl["k"], horizon_length=200.0)
        self.assertEqual(res["processed"], 600)
        self.assertGreater(res["snapshots_retained"], 0)
        self.assertGreater(res["horizon"]["represented_n"], 0)
        self.assertIsNotNone(res["global_quality"]["ari"])

    def test_quality_centers_for_deterministic_weighted(self) -> None:
        pts = [(0.0, 0.0), (0.2, 0.0), (10.0, 10.0), (10.2, 10.0)]
        w = [10.0, 10.0, 5.0, 5.0]
        c1 = quality.centers_for(pts, k=2, weights=w)
        c2 = quality.centers_for(pts, k=2, weights=w)
        self.assertEqual(c1, c2)
        sorted_c = sorted(c1)
        self.assertAlmostEqual(sorted_c[0][0], 0.1, places=6)
        self.assertAlmostEqual(sorted_c[1][0], 10.1, places=6)

    def test_quality_ari_perfect_and_permutation_invariant(self) -> None:
        y_true = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        y_perm = [2, 2, 2, 0, 0, 0, 1, 1, 1]
        self.assertAlmostEqual(quality.adjusted_rand_index(y_true, y_perm), 1.0, places=9)

    def test_quality_summary_sse_matches_objects_and_dicts(self) -> None:
        mc = MicroCluster.from_point(1, 0, (1.0, 2.0), 1.0)
        mc.update((3.0, 6.0), 2.0)
        self.assertAlmostEqual(quality.summary_sse([mc]), quality.summary_sse([mc.record()]), places=9)

    def test_workloads_all_five_shapes_and_k(self) -> None:
        for name, expected_k in (
            ("separated", 4),
            ("overlap", 4),
            ("drift", 4),
            ("outliers", 4),
            ("seeds", 3),
        ):
            wl = workloads.load(name, count=200, seed=11)
            self.assertEqual(wl["k"], expected_k)
            self.assertEqual(len(wl["records"]), len(wl["labels"]))
            if name == "seeds":
                self.assertEqual(len(wl["records"]), 210)
            else:
                self.assertEqual(len(wl["records"]), 200)

    def test_workloads_seeds_standardized_210_rows(self) -> None:
        wl = workloads.load("seeds", count=9999, seed=3)
        self.assertEqual(len(wl["records"]), 210)
        xs = [r[2][0] for r in wl["records"]]
        ys = [r[2][1] for r in wl["records"]]
        self.assertAlmostEqual(sum(xs) / len(xs), 0.0, places=6)
        self.assertAlmostEqual(sum(ys) / len(ys), 0.0, places=6)
        std_x = math.sqrt(sum(x * x for x in xs) / len(xs))
        std_y = math.sqrt(sum(y * y for y in ys) / len(ys))
        self.assertAlmostEqual(std_x, 1.0, places=5)
        self.assertAlmostEqual(std_y, 1.0, places=5)

    def test_data_synthetic_and_read_csv_streaming(self) -> None:
        syn = list(data.synthetic(count=25, seed=9))
        self.assertEqual(len(syn), 25)
        self.assertEqual(syn[0][0], 0)
        self.assertEqual(syn[-1][0], 24)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.csv"
            p.write_text("x,y\n1.0,2.0\n3.5,-4.5\n", encoding="utf-8")
            rows = list(data.read_csv(p))
            self.assertEqual(rows, [(0, 0.0, (1.0, 2.0)), (1, 1.0, (3.5, -4.5))])

    def test_demo_validate_settings_accepts_and_rejects(self) -> None:
        cfg = demo.validate_settings({"bucket_width": 500.0, "use_grid": False})
        self.assertEqual(cfg["bucket_width"], 500.0)
        self.assertFalse(cfg["use_grid"])
        for bad in (
            {"queue_capacity": 15},
            {"cluster_capacity": 1},
            {"bucket_width": 0.0},
            {"producer_burst": 0},
            {"consumer_batch": -1},
            {"unknown_key": 123},
        ):
            with self.assertRaises(ValueError):
                demo.validate_settings(bad)


if __name__ == "__main__":
    unittest.main()
