"""Comprehensive Phase 2 unit & integration tests for streamlab.buffers."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import tempfile
import time
import unittest

from streamlab.buffers import (
    AdversarialScheduler,
    BUFFER_POLICIES,
    BlockStoreAdapter,
    BufferedHead,
    HalfBuffer,
    HalfQueueAdapter,
    InMemoryBlockStore,
    LRUBuffer,
    LearnedBufferedHead,
    LearnedHalfQueue,
    OnlineBurstForecaster,
    RoundRobinScheduler,
    StaticPartitionedHalf,
    compute_competitive_ratio,
    create_buffer,
    offline_optimal_cost,
)
from streamlab.experiments import (
    generate_adversarial_shift_trace,
    generate_gigascope_thrash_trace,
    generate_micro_bursts_trace,
    generate_skewed_multi_stream_trace,
    generate_sustained_deluge_trace,
    replay_trace,
    run_buffer_experiments,
)


class FakePostgresBlocks:
    """Duck-typed mock mirroring Phase 1 PostgresBlocks(conn, run_id) JSONB list store."""

    def __init__(self) -> None:
        self.rows = {}
        self.seq = 0

    def put(self, items):
        assert isinstance(items, list)
        payload = json.dumps(items)
        self.seq += 1
        token = f"pgblk-{self.seq}"
        self.rows[token] = payload
        return token

    def get(self, token):
        payload = self.rows.pop(token)
        return json.loads(payload)


class TestFIFOCorrectnessAndInvariants(unittest.TestCase):
    """Verify strict per-stream FIFO correctness and RAM cap <= M across all policies."""

    def test_single_stream_fifo_all_policies(self):
        trace = generate_micro_bursts_trace(capacity=32, episodes=8, excess_range=(4, 12), seed=7)
        for policy in BUFFER_POLICIES:
            with self.subTest(policy=policy):
                buf = create_buffer(policy=policy, capacity=32, num_streams=1)
                replay_trace(buf, trace, verify_fifo=True)
                self.assertEqual(len(buf), 0)
                self.assertLessEqual(buf.peak_resident_tuples, 32)
                self.assertEqual(buf.telemetry.enqueued_total, buf.telemetry.dequeued_total)

    def test_multi_stream_fifo_round_robin_and_adversarial(self):
        capacity = 64
        num_streams = 4
        multi_policies = [
            "lru",
            "static_half",
            "buffered_head",
            "buffered_head_relaxed",
            "learned_buffered_head",
        ]

        for sched_name in ("round_robin", "adversarial_smallest", "adversarial_spilled", "adversarial_victim"):
            for policy in multi_policies:
                with self.subTest(scheduler=sched_name, policy=policy):
                    buf = create_buffer(policy=policy, capacity=capacity, num_streams=num_streams)
                    if sched_name == "round_robin":
                        sched = RoundRobinScheduler(num_streams)
                    elif sched_name == "adversarial_smallest":
                        sched = AdversarialScheduler(num_streams, strategy="drain_smallest_ram")
                    elif sched_name == "adversarial_spilled":
                        sched = AdversarialScheduler(num_streams, strategy="drain_most_spilled")
                    else:
                        sched = AdversarialScheduler(num_streams, strategy="drain_victim", victim_stream=0)

                    rng = random.Random(101)
                    expected = {s: [] for s in range(num_streams)}
                    observed = {s: [] for s in range(num_streams)}

                    seq = 0
                    for step in range(450):
                        sid = 0 if rng.random() < 0.6 else rng.randint(1, num_streams - 1)
                        seq += 1
                        item = (sid, seq)
                        expected[sid].append(item)
                        buf.enqueue(sid, item)
                        buf.check_invariants()

                        if step % 3 == 0 and len(buf) > 0:
                            res = buf.dequeue_next(sched)
                            self.assertIsNotNone(res)
                            d_sid, d_item = res
                            observed[d_sid].append(d_item)
                            buf.check_invariants()

                    while len(buf) > 0:
                        res = buf.dequeue_next(sched)
                        self.assertIsNotNone(res)
                        d_sid, d_item = res
                        observed[d_sid].append(d_item)
                        buf.check_invariants()

                    self.assertEqual(observed, expected)
                    self.assertLessEqual(buf.peak_resident_tuples, capacity)
                    if policy != "lru":
                        self.assertEqual(buf.thrash_count, 0)

    def test_postgres_blocks_json_adapter_stream_tagging(self):
        pg_store = FakePostgresBlocks()
        buf = BufferedHead(capacity=32, num_streams=4, store=pg_store)
        expected = {s: [] for s in range(4)}
        for i in range(80):
            sid = i % 4
            item = {"id": i, "stream": sid, "val": i * 1.5}
            expected[sid].append(item)
            buf.enqueue(sid, item)

        self.assertGreater(buf.spill_writes, 0)
        for raw_json in pg_store.rows.values():
            records = json.loads(raw_json)
            self.assertIsInstance(records, list)
            self.assertGreater(len(records), 0)
            sids = {r["_acy_sid"] for r in records}
            self.assertEqual(len(sids), 1)

        observed = {s: [] for s in range(4)}
        for sid in range(4):
            while buf.stream_length(sid) > 0:
                observed[sid].append(buf.dequeue(sid))
        self.assertEqual(observed, expected)
        self.assertEqual(buf.thrash_count, 0)

    def test_token_two_arg_block_store_adapter(self):
        class TokenTwoArgStore:
            def __init__(self):
                self.data = {}
            def put(self, token, items):
                self.data[token] = json.dumps(items)
                return token
            def get(self, token):
                return json.loads(self.data.pop(token))

        store = TokenTwoArgStore()
        buf = BufferedHead(capacity=32, num_streams=4, store=store)
        expected = {s: [] for s in range(4)}
        for i in range(96):
            sid = i % 4
            expected[sid].append(i)
            buf.enqueue(sid, i)
        self.assertGreater(buf.spill_writes, 0)
        observed = {s: [] for s in range(4)}
        for sid in range(4):
            while buf.stream_length(sid) > 0:
                observed[sid].append(buf.dequeue(sid))
        self.assertEqual(observed, expected)
        self.assertEqual(buf.thrash_count, 0)



    def test_postgres_blocks_direct_sql_connection_adapter(self):
        """Verify direct queue_blocks SQL path when passed a PostgresBlocks(conn, run_id) object."""
        class FakeCursor:
            def __init__(self, table):
                self._table = table
                self._last_row = None
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False
            def execute(self, sql, params):
                if "INSERT INTO queue_blocks" in sql:
                    run_id, token, digest, payload_json = params
                    assert len(digest) == 64
                    self._table[(run_id, token)] = json.loads(payload_json)
                    self._last_row = None
                elif "DELETE FROM queue_blocks" in sql:
                    run_id, token = params
                    items = self._table.pop((run_id, token), None)
                    self._last_row = (items,) if items is not None else None
                else:
                    raise AssertionError(f"Unexpected SQL: {sql}")
            def fetchone(self):
                return self._last_row

        class FakeConnInfo:
            transaction_status = 0

        class FakeConn:
            def __init__(self):
                self.table = {}
                self.commits = 0
                self.autocommit = False
                self.info = FakeConnInfo()
            def cursor(self):
                return FakeCursor(self.table)
            def commit(self):
                self.commits += 1

        class Phase1StylePostgresBlocks:
            """Mimics Phase 1 PostgresBlocks(conn, run_id) with arbitrary custom method names."""
            def __init__(self, conn, run_id):
                self.conn = conn
                self.run_id = run_id
            def write_unseen_method_name(self, items, token):
                raise AssertionError("Direct SQL path should handle PostgresBlocks cleanly.")

        conn = FakeConn()
        store = Phase1StylePostgresBlocks(conn, "00000000-0000-0000-0000-000000000001")
        buf = LearnedBufferedHead(capacity=32, num_streams=4, store=store)

        expected = {s: [] for s in range(4)}
        for i in range(120):
            sid = i % 4
            item = {"seq": i, "pt": [float(i), float(i * 2)]}
            expected[sid].append(item)
            buf.enqueue(sid, item)

        self.assertGreater(buf.spill_writes, 0)
        self.assertGreater(len(conn.table), 0)
        self.assertGreater(conn.commits, 0)

        # Drain streams out of insertion order (3, 1, 2, 0) to verify keyed token deletion
        observed = {s: [] for s in range(4)}
        for sid in (3, 1, 2, 0):
            while buf.stream_length(sid) > 0:
                observed[sid].append(buf.dequeue(sid))

        self.assertEqual(observed, expected)
        self.assertEqual(len(conn.table), 0)
        self.assertEqual(buf.thrash_count, 0)


    def test_postgres_blocks_direct_sql_dict_row_factory(self):
        """Verify direct queue_blocks SQL path when psycopg connection uses dict_row factory."""
        class DictRowCursor:
            def __init__(self, table):
                self._table = table
                self._last_row = None
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False
            def execute(self, sql, params):
                if "INSERT INTO queue_blocks" in sql:
                    run_id, token, digest, payload_json = params
                    self._table[(run_id, token)] = json.loads(payload_json)
                    self._last_row = None
                elif "DELETE FROM queue_blocks" in sql:
                    run_id, token = params
                    items = self._table.pop((run_id, token), None)
                    self._last_row = {"items": items} if items is not None else None
            def fetchone(self):
                return self._last_row

        class DictRowConn:
            def __init__(self):
                self.table = {}
                self.autocommit = False
                self.info = type("Info", (), {"transaction_status": 0})()
            def cursor(self):
                return DictRowCursor(self.table)
            def commit(self):
                pass

        class FakePG:
            def __init__(self, conn, run_id):
                self.conn = conn
                self.run_id = run_id

        conn = DictRowConn()
        store = FakePG(conn, "00000000-0000-0000-0000-000000000002")
        for pol in ("learned_half", "lru"):
            with self.subTest(policy=pol):
                q = HalfQueueAdapter(policy=pol, capacity=16, store=store)
                for i in range(60):
                    q.push({"seq": i, "x": float(i)})
                out = [q.pop()["seq"] for _ in range(60)]
                self.assertEqual(out, list(range(60)))
                self.assertEqual(len(conn.table), 0)

    def test_zero_arg_fifo_store_with_out_of_order_multi_stream_reads(self):
        class ZeroArgFifoStore:
            def __init__(self):
                self.q = []
            def push_block(self, items):
                self.q.append(list(items))
            def pop_oldest(self):
                return self.q.pop(0)

        store = ZeroArgFifoStore()
        buf = BufferedHead(capacity=24, num_streams=3, store=store)
        expected = {s: [] for s in range(3)}
        for i in range(90):
            sid = i % 3
            expected[sid].append(i)
            buf.enqueue(sid, i)
        observed = {s: [] for s in range(3)}
        for sid in (2, 0, 1):
            while buf.stream_length(sid) > 0:
                observed[sid].append(buf.dequeue(sid))
        self.assertEqual(observed, expected)
        self.assertEqual(buf.thrash_count, 0)


class TestAcyclicityAndThrashingProof(unittest.TestCase):
    """Prove thrash_count > 0 for LRU and thrash_count == 0 strictly for all acyclic policies."""

    def test_lru_thrashes_while_acyclic_policies_have_zero_thrash(self):
        trace = generate_gigascope_thrash_trace(capacity=64, cycles=10, seed=42)

        lru = LRUBuffer(capacity=64)
        replay_trace(lru, trace, verify_fifo=True)
        self.assertGreater(
            lru.thrash_count,
            0,
            "Expected LRUBuffer to exhibit Gigascope FIFO thrashing (thrash_count > 0).",
        )
        self.assertFalse(lru.telemetry.is_acyclic)

        for pol in ("half", "buffered_head", "buffered_head_relaxed", "learned_half"):
            with self.subTest(policy=pol):
                buf = create_buffer(policy=pol, capacity=64, num_streams=1)
                replay_trace(buf, trace, verify_fifo=True)
                self.assertEqual(buf.thrash_count, 0)
                self.assertTrue(buf.telemetry.is_acyclic)
                self.assertGreater(buf.spill_writes, 0)
                self.assertLess(buf.extended_io_cost(), lru.extended_io_cost())

    def test_corrupted_adversarial_ml_predictions_never_break_acyclicity(self):
        """Even under NaN, Inf, negative, and wildly oscillating ML predictions, thrash_count == 0."""
        trace = generate_gigascope_thrash_trace(capacity=64, cycles=8, seed=99)

        corrupt_modes = [
            lambda feat, pred: float("nan"),
            lambda feat, pred: float("inf"),
            lambda feat, pred: -999999.0,
            lambda feat, pred: 1e9,
            lambda feat, pred: 0.0 if int(feat["inflow_t"]) % 2 == 0 else 5000.0,
        ]

        for idx, corrupt_fn in enumerate(corrupt_modes):
            with self.subTest(corrupt_mode=idx):
                buf = LearnedHalfQueue(capacity=64, prediction_override=corrupt_fn)
                replay_trace(buf, trace, verify_fifo=True)
                self.assertEqual(buf.thrash_count, 0)
                self.assertTrue(buf.telemetry.is_acyclic)
                self.assertLessEqual(buf.peak_resident_tuples, 64)
                self.assertGreater(buf.fallback_activations, 0)

        multi_trace = generate_skewed_multi_stream_trace(capacity=64, num_streams=4, total_arrivals=600, seed=5)
        mbuf = LearnedBufferedHead(
            capacity=64,
            num_streams=4,
            prediction_override=lambda feat, pred: float("nan") if feat["inflow_t"] > 2 else -1000.0,
        )
        replay_trace(mbuf, multi_trace, verify_fifo=True)
        self.assertEqual(mbuf.thrash_count, 0)
        self.assertLessEqual(mbuf.peak_resident_tuples, 64)
        self.assertGreater(mbuf.fallback_activations, 0)


class TestLearningAugmentedConsistencyAndRobustness(unittest.TestCase):
    """Verify competitive ratio improvements, fallback under shift, and Motwani §4 skewed-stream proof."""

    def test_learned_half_beats_static_half_on_micro_bursts(self):
        capacity = 128
        c0, c1 = 1.0, 0.05
        trace = generate_micro_bursts_trace(capacity=capacity, episodes=16, excess_range=(6, 14), seed=42)
        opt = offline_optimal_cost(trace, capacity=capacity, c0=c0, c1=c1)

        half_buf = HalfBuffer(capacity=capacity)
        learned_buf = LearnedHalfQueue(capacity=capacity, c0=c0, c1=c1)
        replay_trace(half_buf, trace, verify_fifo=True)
        replay_trace(learned_buf, trace, verify_fifo=True)

        cr_half = compute_competitive_ratio(half_buf.extended_io_cost(c0, c1), opt.optimal_cost)
        cr_learned = compute_competitive_ratio(learned_buf.extended_io_cost(c0, c1), opt.optimal_cost)

        self.assertGreaterEqual(cr_half, 1.0)
        self.assertGreaterEqual(cr_learned, 1.0)
        self.assertLess(
            cr_learned,
            cr_half * 0.70,
            f"Expected LearnedHalf CR ({cr_learned:.3f}) to substantially beat HALF CR ({cr_half:.3f})",
        )
        self.assertLess(learned_buf.tuples_written, half_buf.tuples_written * 0.5)
        self.assertEqual(learned_buf.thrash_count, 0)

    def test_online_competitive_fallback_triggers_on_adversarial_shift(self):
        capacity = 128
        c0, c1 = 1.0, 0.05
        trace = generate_adversarial_shift_trace(capacity=capacity, seed=42)
        opt = offline_optimal_cost(trace, capacity=capacity, c0=c0, c1=c1)

        half_buf = HalfBuffer(capacity=capacity)
        learned_buf = LearnedHalfQueue(capacity=capacity, c0=c0, c1=c1)
        replay_trace(half_buf, trace, verify_fifo=True)
        replay_trace(learned_buf, trace, verify_fifo=True)

        self.assertEqual(learned_buf.thrash_count, 0)
        self.assertGreater(
            learned_buf.fallback_activations,
            0,
            "Expected adversarial regime shift to trigger Online Competitive Fallback.",
        )
        self.assertGreater(learned_buf.fallback_spills, 0)

        cr_half = compute_competitive_ratio(half_buf.extended_io_cost(c0, c1), opt.optimal_cost)
        cr_learned = compute_competitive_ratio(learned_buf.extended_io_cost(c0, c1), opt.optimal_cost)
        self.assertGreaterEqual(cr_learned, 1.0)
        self.assertLessEqual(cr_learned, cr_half * 1.15)

    def test_buffered_head_beats_static_partitioned_half_on_skewed_streams(self):
        capacity = 128
        num_streams = 8
        c0, c1 = 1.0, 0.05
        trace = generate_skewed_multi_stream_trace(
            capacity=capacity,
            num_streams=num_streams,
            total_arrivals=1200,
            heavy_share=0.90,
            seed=12,
        )
        opt = offline_optimal_cost(trace, capacity=capacity, c0=c0, c1=c1)

        static_buf = StaticPartitionedHalf(capacity=capacity, num_streams=num_streams)
        bh_buf = BufferedHead(capacity=capacity, num_streams=num_streams, relaxed=False)
        lbh_buf = LearnedBufferedHead(capacity=capacity, num_streams=num_streams, c0=c0, c1=c1)

        replay_trace(static_buf, trace, verify_fifo=True)
        replay_trace(bh_buf, trace, verify_fifo=True)
        replay_trace(lbh_buf, trace, verify_fifo=True)

        self.assertEqual(static_buf.thrash_count, 0)
        self.assertEqual(bh_buf.thrash_count, 0)
        self.assertEqual(lbh_buf.thrash_count, 0)

        cost_static = static_buf.extended_io_cost(c0, c1)
        cost_bh = bh_buf.extended_io_cost(c0, c1)
        cost_lbh = lbh_buf.extended_io_cost(c0, c1)

        self.assertLess(cost_bh, cost_static)
        self.assertLess(cost_lbh, cost_static)
        self.assertGreaterEqual(compute_competitive_ratio(cost_bh, opt.optimal_cost), 1.0)
        self.assertGreaterEqual(compute_competitive_ratio(cost_lbh, opt.optimal_cost), 1.0)

    def test_forecaster_inference_latency_under_0_1ms(self):
        fc = OnlineBurstForecaster(horizon=64, window=16)
        for i in range(100):
            fc.observe_event(1 if i % 3 != 0 else -1)

        iters = 2000
        t0 = time.perf_counter()
        for _ in range(iters):
            val = fc.predict(register_probe=False)
            self.assertTrue(math.isfinite(val))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / iters
        self.assertLess(
            avg_ms,
            0.1,
            f"OnlineBurstForecaster inference exceeded 0.1ms target: {avg_ms:.4f}ms",
        )


class TestTelemetryAdapterAndExperiments(unittest.TestCase):
    """Verify telemetry accounting, Phase 1 HalfQueueAdapter, demo patcher, and experiments CLI."""

    def test_extended_io_cost_and_trace_telemetry(self):
        buf = HalfBuffer(capacity=16, enable_trace=True, trace_maxlen=500)
        for i in range(40):
            buf.push(i)
        out = [buf.pop() for _ in range(40)]
        self.assertEqual(out, list(range(40)))

        c0, c1 = 2.5, 0.1
        expected_cost = sum(c0 + c1 * b for b in buf.telemetry.write_block_sizes) + sum(
            c0 + c1 * b for b in buf.telemetry.read_block_sizes
        )
        self.assertAlmostEqual(buf.extended_io_cost(c0, c1), expected_cost, places=9)
        self.assertGreater(len(buf.telemetry.trace), 0)
        self.assertEqual(buf.peak_resident_tuples, 16)

    def test_phase1_half_queue_adapter_compatibility(self):
        for pol in ("half", "lru", "learned_half"):
            with self.subTest(policy=pol):
                q = HalfQueueAdapter(policy=pol, capacity=32, store=FakePostgresBlocks())
                for i in range(100):
                    q.push({"seq": i})
                self.assertEqual(len(q), 100)
                self.assertEqual(q.ram_count + q.disk_count, 100)
                self.assertGreater(q.disk_count, 0)
                self.assertGreater(q.disk_blocks, 0)
                self.assertGreater(q.peak_ram, 0)
                self.assertGreater(q.peak_disk, 0)
                self.assertEqual(q.peak_total, 100)
                self.assertEqual(q.pushed, 100)
                self.assertEqual(q.popped, 0)
                self.assertTrue(q.check())
                meta = q.state_meta()
                self.assertEqual(meta["policy"], pol)
                q.restore_meta(meta)
                self.assertEqual(q.flush_pending(), 0)
                popped = [q.pop()["seq"] for _ in range(100)]
                self.assertEqual(popped, list(range(100)))
                self.assertEqual(len(q), 0)
                self.assertEqual(q.ram_count, 0)
                self.assertEqual(q.disk_count, 0)
                self.assertEqual(q.disk_blocks, 0)
                self.assertTrue(q.empty())
                self.assertEqual(q.popped, 100)

    def test_experiments_suite_outputs_json_and_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = run_buffer_experiments(
                buffer_policy="all",
                workload="micro_bursts",
                capacity=64,
                output_dir=tmpdir,
            )
            self.assertGreaterEqual(len(rows), 4)
            json_path = Path(tmpdir) / "buffer_comparison.json"
            csv_path = Path(tmpdir) / "buffer_comparison.csv"
            self.assertTrue(json_path.exists())
            self.assertTrue(csv_path.exists())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded), len(rows))

    def test_patch_demo_phase2_script_idempotent_on_mock_demo(self):
        import importlib.util
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "patch_demo_phase2.py"
        spec = importlib.util.spec_from_file_location("patch_demo_phase2", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        patch_demo_source = mod.patch_demo_source

        mock_phase1_demo = (
            '"""Mock Phase 1 demo.py."""\n'
            "from __future__ import annotations\n"
            "import argparse\n"
            "from streamlab.half import HalfQueue, MemoryBlocks\n\n"
            "def run(mode='off', count=100, seed=42, resume_run_id=None, enable_checkpoints=True):\n"
            "    q = HalfQueue(capacity=32, store=MemoryBlocks())\n"
            "    for i in range(count):\n"
            "        q.push(i)\n"
            "    return [q.pop() for _ in range(count)]\n\n"
            "def main():\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('--mode', default='off')\n"
            "    parser.add_argument('--resume-run-id', default=None)\n"
            "    args = parser.parse_args()\n"
            "    return run(mode=args.mode, resume_run_id=args.resume_run_id, enable_checkpoints=True)\n"
        )
        patched1 = patch_demo_source(mock_phase1_demo)
        self.assertIn("add_buffer_policy_arguments", patched1)
        self.assertIn("buffer_policy: str = 'half'", patched1)
        self.assertIn("_make_demo_queue", patched1)
        patched2 = patch_demo_source(patched1)
        self.assertEqual(patched1, patched2)


if __name__ == "__main__":
    unittest.main()
