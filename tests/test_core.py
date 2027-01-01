"""Core offline unit tests: MicroCluster math, Algorithm HALF, and Engine."""
from __future__ import annotations

import math
import random
import unittest
from collections import deque
from typing import Any

from streamlab.engine import Engine
from streamlab.half import HalfQueue, MemoryBlocks
from streamlab.model import MicroCluster, merge_cost, validate_point


class _FakeArchive:
    def __init__(self) -> None:
        self.batches: list[tuple[str, list[dict[str, Any]], dict[str, Any] | None]] = []
        self.receipts: set[str] = set()
        self.fail_next: int = 0
        self.ambiguous_next: bool = False

    def write_batch(
        self,
        run_id: str,
        receipt_id: str,
        rows: list[dict[str, Any]],
        checkpoint: dict[str, Any] | None = None,
    ) -> bool:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("Simulated archive outage before commit")
        if receipt_id in self.receipts:
            return False
        self.receipts.add(receipt_id)
        self.batches.append((receipt_id, list(rows), checkpoint))
        if self.ambiguous_next:
            self.ambiguous_next = False
            raise RuntimeError("Simulated ambiguous archive error after commit")
        return True

    def all_rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _, rows, _ in self.batches:
            out.extend(rows)
        return out


class TestCore(unittest.TestCase):
    def test_validate_point_rejects_invalid(self) -> None:
        self.assertEqual(validate_point([1, 2.5]), (1.0, 2.5))
        for bad in (
            [float("nan"), 1.0],
            [1.0, float("inf")],
            [1e7, 0.0],
            [1.0],
            [True, 1.0],
            "12",
        ):
            with self.assertRaises(ValueError):
                validate_point(bad)  # type: ignore[arg-type]

    def test_microcluster_from_point_and_update_2d(self) -> None:
        mc = MicroCluster.from_point(1, 0, (1.0, 2.0), 10.0)
        mc.update((3.0, 6.0), 20.0)
        self.assertEqual(mc.n, 2)
        self.assertEqual(mc.centroid, (2.0, 4.0))
        self.assertAlmostEqual(mc.sse, 10.0, places=9)
        self.assertAlmostEqual(mc.radius, math.sqrt(5.0), places=9)
        self.assertEqual(mc.first_time, 10.0)
        self.assertEqual(mc.last_time, 20.0)
        self.assertAlmostEqual(mc.mean_time, 15.0, places=9)

    def test_microcluster_welford_stability_large_offset(self) -> None:
        base = 1e5
        mc = MicroCluster.from_point(1, 0, (base, base), 1.0)
        mc.update((base + 1.0, base + 2.0), 2.0)
        mc.update((base + 2.0, base + 4.0), 3.0)
        self.assertAlmostEqual(mc.sse, 10.0, places=9)
        self.assertAlmostEqual(mc.radius, math.sqrt(10.0 / 3.0), places=9)

    def test_microcluster_dd_vectors_and_record(self) -> None:
        mc = MicroCluster.from_point(7, 2, (1.0, 2.0, 3.0, 4.0, 5.0), 5.0, dim=5)
        mc.update((3.0, 4.0, 5.0, 6.0, 7.0), 9.0)
        self.assertEqual(mc.dim, 5)
        self.assertEqual(mc.centroid, (2.0, 3.0, 4.0, 5.0, 6.0))
        self.assertAlmostEqual(mc.sse, 10.0, places=9)
        rec = mc.record()
        self.assertEqual(rec["ls_vec"], [4.0, 6.0, 8.0, 10.0, 12.0])
        self.assertEqual(rec["ss_vec"], [10.0, 20.0, 34.0, 52.0, 74.0])
        self.assertEqual(rec["idlist"], [7])

    def test_merge_cost_matches_exact_sse_increase(self) -> None:
        a = MicroCluster.from_point(1, 0, (0.0, 0.0, 1.0), 1.0, dim=3)
        a.update((2.0, 0.0, 1.0), 2.0)
        b = MicroCluster.from_point(2, 0, (4.0, 3.0, 5.0), 3.0, dim=3)
        b.update((6.0, 3.0, 5.0), 4.0)
        b.update((5.0, 3.0, 5.0), 5.0)
        merged = a.merge(b)
        expected_delta = merged.sse - (a.sse + b.sse)
        self.assertAlmostEqual(merge_cost(a, b), expected_delta, places=9)
        self.assertEqual(merged.idlist, [1, 2])

    def test_microcluster_roundtrip_serialization(self) -> None:
        mc = MicroCluster.from_point(5, 3, (1.5, -2.5, 4.0), 12.0, dim=3)
        mc.update((2.5, -0.5, 6.0), 15.0)
        restored = MicroCluster.from_dict(mc.to_dict())
        self.assertEqual(restored.n, mc.n)
        self.assertEqual(restored.centroid, mc.centroid)
        self.assertAlmostEqual(restored.sse, mc.sse, places=12)
        self.assertEqual(restored.idlist, mc.idlist)

    def test_half_queue_invalid_capacity(self) -> None:
        for bad in (0, 1, 3, -4):
            with self.assertRaises(ValueError):
                HalfQueue(capacity=bad)

    def test_half_queue_exact_fifo_randomized(self) -> None:
        rng = random.Random(123)
        store = MemoryBlocks()
        q = HalfQueue(capacity=16, store=store)
        ref: deque[int] = deque()
        nxt = 0

        for _ in range(400):
            if rng.random() < 0.62:
                burst = rng.randint(1, 12)
                for _ in range(burst):
                    q.push(nxt)
                    ref.append(nxt)
                    nxt += 1
            else:
                pops = rng.randint(1, 10)
                for _ in range(min(pops, len(ref))):
                    self.assertEqual(q.pop(), ref.popleft())

        while ref:
            self.assertEqual(q.pop(), ref.popleft())

        self.assertEqual(len(q), 0)
        self.assertEqual(len(store), 0)
        self.assertGreater(q.writes, 0)
        self.assertEqual(q.writes, q.reads)
        self.assertLessEqual(q.peak_resident, 16)

    def test_half_queue_acyclic_write_once(self) -> None:
        write_counts: dict[int, int] = {}

        class TrackingStore(MemoryBlocks):
            def put(self, token: str, items: list[Any]) -> None:
                super().put(token, items)
                for x in items:
                    write_counts[x] = write_counts.get(x, 0) + 1

        store = TrackingStore()
        q = HalfQueue(capacity=8, store=store)
        for i in range(100):
            q.push(i)
            if i % 3 == 0:
                q.pop()
        while len(q) > 0:
            q.pop()
        self.assertGreater(len(write_counts), 0)
        self.assertTrue(all(cnt == 1 for cnt in write_counts.values()))

    def test_half_queue_retry_before_commit_failure(self) -> None:
        store = MemoryBlocks()
        q = HalfQueue(capacity=4, store=store)
        for i in range(4):
            q.push(i)
        store.fail_next_put = 1
        with self.assertRaises(RuntimeError):
            q.push(4)
        q.push(4)
        out = [q.pop() for _ in range(5)]
        self.assertEqual(out, [0, 1, 2, 3, 4])

    def test_half_queue_retry_ambiguous_after_commit_failure(self) -> None:
        store = MemoryBlocks()
        q = HalfQueue(capacity=4, store=store)
        for i in range(4):
            q.push(i)
        store.ambiguous_next_put = True
        with self.assertRaises(RuntimeError):
            q.push(4)
        q.push(4)
        out = [q.pop() for _ in range(5)]
        self.assertEqual(out, [0, 1, 2, 3, 4])
        self.assertEqual(q.writes, 1)
        self.assertEqual(q.reads, 1)

    def test_half_queue_occupancy_and_peak_bounds(self) -> None:
        store = MemoryBlocks()
        q = HalfQueue(capacity=128, store=store)
        for i in range(600):
            q.push(i)
            self.assertLessEqual(q.resident, 128)
        for i in range(600):
            self.assertEqual(q.pop(), i)
            self.assertLessEqual(q.resident, 128)
        self.assertEqual(q.peak_resident, 128)
        self.assertEqual(q.writes, q.reads)

    def test_engine_admission_and_lru_half_archiving(self) -> None:
        archive = _FakeArchive()
        eng = Engine(run_id="run-1", archive=archive, capacity=4, bucket_width=100.0)
        pts = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0)]
        for i, pt in enumerate(pts):
            eng.process(pt, float(i), seq=i)
        self.assertEqual(len(archive.all_rows()), 2)
        self.assertEqual(len(eng.active), 3)
        self.assertLessEqual(eng.peak_active, 4)
        eng.flush()
        self.assertEqual(sum(r["n"] for r in archive.all_rows()), 5)

    def test_engine_bucket_transition_flushes_all(self) -> None:
        archive = _FakeArchive()
        eng = Engine(run_id="run-2", archive=archive, capacity=32, bucket_width=10.0)
        eng.process((0.0, 0.0), 1.0, seq=0)
        eng.process((0.1, 0.1), 2.0, seq=1)
        eng.process((5.0, 5.0), 11.0, seq=2)
        eng.flush()
        rows = archive.all_rows()
        buckets = sorted({r["bucket"] for r in rows})
        self.assertEqual(buckets, [0, 1])
        self.assertEqual(sum(r["n"] for r in rows), 3)

    def test_engine_non_monotone_timestamp_rejected(self) -> None:
        archive = _FakeArchive()
        eng = Engine(run_id="run-3", archive=archive)
        eng.process((0.0, 0.0), 10.0, seq=0)
        with self.assertRaises(ValueError):
            eng.process((1.0, 1.0), 9.5, seq=1)

    def test_engine_archive_retry_and_moment_conservation(self) -> None:
        archive = _FakeArchive()
        eng = Engine(run_id="run-4", archive=archive, capacity=4, bucket_width=100.0)
        pts = [(float(i * 5), float(-i * 3)) for i in range(10)]
        # With capacity=4, well-separated points overflow on i=4, i=6, i=8.
        for i, pt in enumerate(pts):
            if i == 4:
                archive.fail_next = 1
                with self.assertRaises(RuntimeError):
                    eng.process(pt, float(i), seq=i)
                eng.process(pt, float(i), seq=i)
            elif i == 6:
                archive.ambiguous_next = True
                with self.assertRaises(RuntimeError):
                    eng.process(pt, float(i), seq=i)
                eng.process(pt, float(i), seq=i)
            else:
                eng.process(pt, float(i), seq=i)
        eng.flush()
        rows = archive.all_rows()
        self.assertEqual(sum(r["n"] for r in rows), len(pts))
        self.assertAlmostEqual(sum(r["ls_x"] for r in rows), sum(p[0] for p in pts), places=9)
        self.assertAlmostEqual(sum(r["ls_y"] for r in rows), sum(p[1] for p in pts), places=9)
        self.assertAlmostEqual(sum(r["ss_x"] for r in rows), sum(p[0] ** 2 for p in pts), places=9)
        self.assertAlmostEqual(sum(r["ss_y"] for r in rows), sum(p[1] ** 2 for p in pts), places=9)


if __name__ == "__main__":
    unittest.main()
