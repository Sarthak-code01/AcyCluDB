"""Live PostgreSQL 17 integration tests including atomic SIGKILL crash recovery."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

import psycopg

from streamlab import db, demo, quality, query
from streamlab.model import MicroCluster

STREAM_DSN = os.environ.get("STREAM_DSN")


@unittest.skipUnless(STREAM_DSN, "STREAM_DSN is not set; skipping live PostgreSQL tests")
class TestPostgres(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conn = db.connect(STREAM_DSN)
        db.initialize(cls.conn)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.conn.close()

    def _new_run(self, tag: str) -> str:
        return db.new_run(self.conn, config={"test": tag})

    def test_schema_initialize_idempotent(self) -> None:
        db.initialize(self.conn)
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                """
            )
            names = {r["tablename"] for r in cur.fetchall()}
        expected = {
            "runs",
            "queue_blocks",
            "batch_receipts",
            "micro_clusters",
            "compaction_budgets",
            "compaction_log",
            "stream_checkpoints",
        }
        self.assertTrue(expected.issubset(names))

    def test_postgres_blocks_fifo_order(self) -> None:
        rid = self._new_run("blocks_fifo")
        blocks = db.PostgresBlocks(self.conn, rid)
        blocks.put("tok-1", [1, 2, 3])
        blocks.put("tok-2", [4, 5, 6])
        self.assertEqual(blocks.count(), 2)
        self.assertEqual(blocks.take(), [1, 2, 3])
        self.assertEqual(blocks.take(), [4, 5, 6])
        self.assertEqual(blocks.count(), 0)

    def test_postgres_blocks_token_retry_idempotent(self) -> None:
        rid = self._new_run("blocks_retry")
        blocks = db.PostgresBlocks(self.conn, rid)
        blocks.put("tok-same", [[0, 0.0, [1.0, 2.0]]])
        blocks.put("tok-same", [[0, 0.0, [1.0, 2.0]]])
        self.assertEqual(blocks.count(), 1)
        self.assertEqual(blocks.take(), [[0, 0.0, [1.0, 2.0]]])

    def test_postgres_blocks_token_mismatch_rejected(self) -> None:
        rid = self._new_run("blocks_mismatch")
        blocks = db.PostgresBlocks(self.conn, rid)
        blocks.put("tok-x", [1, 2])
        with self.assertRaises(ValueError):
            blocks.put("tok-x", [1, 3])

    def test_archive_write_batch_atomic_insert_and_totals(self) -> None:
        rid = self._new_run("archive_insert")
        arch = db.PostgresArchive(self.conn)
        c1 = MicroCluster.from_point(1, 0, (1.0, 2.0), 5.0)
        c2 = MicroCluster.from_point(2, 0, (3.0, 4.0), 6.0)
        inserted = arch.write_batch(rid, str(uuid.uuid4()), [c1.record(), c2.record()])
        self.assertTrue(inserted)
        tot = db.totals(self.conn, rid)
        self.assertEqual(tot["row_count"], 2)
        self.assertEqual(tot["total_n"], 2)
        self.assertAlmostEqual(tot["total_ls_x"], 4.0)
        self.assertAlmostEqual(tot["total_ls_y"], 6.0)

    def test_archive_receipt_deduplication_after_compaction(self) -> None:
        rid = self._new_run("receipt_dedup_post_compact")
        arch = db.PostgresArchive(self.conn)
        rcpt = str(uuid.uuid4())
        c1 = MicroCluster.from_point(1, 0, (0.0, 0.0), 1.0)
        c2 = MicroCluster.from_point(2, 0, (0.2, 0.1), 2.0)
        rows = [c1.record(), c2.record()]
        self.assertTrue(arch.write_batch(rid, rcpt, rows))
        step = db.compact(self.conn, rid)
        self.assertEqual(step["merges"], 1)
        self.assertEqual(db.totals(self.conn, rid)["row_count"], 1)
        self.assertFalse(arch.write_batch(rid, rcpt, rows))
        self.assertEqual(db.totals(self.conn, rid)["row_count"], 1)

    def test_archive_receipt_mismatch_rejected(self) -> None:
        rid = self._new_run("receipt_mismatch")
        arch = db.PostgresArchive(self.conn)
        rcpt = str(uuid.uuid4())
        c1 = MicroCluster.from_point(1, 0, (1.0, 1.0), 1.0)
        c2 = MicroCluster.from_point(2, 0, (2.0, 2.0), 2.0)
        arch.write_batch(rid, rcpt, [c1.record()])
        with self.assertRaises(ValueError):
            arch.write_batch(rid, rcpt, [c2.record()])

    def test_archive_transaction_rollback_on_constraint_violation(self) -> None:
        rid = self._new_run("rollback_violation")
        arch = db.PostgresArchive(self.conn)
        good = MicroCluster.from_point(1, 0, (1.0, 1.0), 1.0).record()
        bad = MicroCluster.from_point(2, 0, (1.0, 1.0), 1.0).record()
        bad["n"] = -1  # Violates CHECK (n > 0) without dividing by zero in generated columns.
        rcpt = str(uuid.uuid4())
        with self.assertRaises(psycopg.errors.CheckViolation):
            arch.write_batch(rid, rcpt, [good, bad])
        self.assertEqual(db.totals(self.conn, rid)["row_count"], 0)
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM batch_receipts WHERE run_id = %s", (rid,))
            self.assertEqual(cur.fetchone()["c"], 0)

    def test_micro_clusters_check_constraints(self) -> None:
        rid = self._new_run("check_constraints")
        arch = db.PostgresArchive(self.conn)
        bad_time = MicroCluster.from_point(1, 0, (0.0, 0.0), 5.0).record()
        bad_time["first_time"] = 10.0
        bad_time["last_time"] = 5.0
        with self.assertRaises(psycopg.errors.CheckViolation):
            arch.write_batch(rid, str(uuid.uuid4()), [bad_time])

        bad_ss = MicroCluster.from_point(2, 0, (5.0, 5.0), 5.0).record()
        bad_ss["ss_x"] = 1.0
        with self.assertRaises(psycopg.errors.CheckViolation):
            arch.write_batch(rid, str(uuid.uuid4()), [bad_ss])

    def test_compact_step_v2_exact_sse_and_moment_conservation(self) -> None:
        rid = self._new_run("compact_exact_sse")
        arch = db.PostgresArchive(self.conn)
        c1 = MicroCluster.from_point(1, 0, (0.0, 0.0), 1.0)
        c1.update((0.2, 0.0), 2.0)
        c2 = MicroCluster.from_point(2, 0, (0.6, 0.4), 3.0)
        c2.update((0.8, 0.4), 4.0)
        before_sse = c1.sse + c2.sse
        arch.write_batch(rid, str(uuid.uuid4()), [c1.record(), c2.record()])

        step = db.compact(self.conn, rid, max_delta=5.0, max_dist=2.0, budget=50.0)
        self.assertEqual(step["merges"], 1)

        after_rows = db.rows(self.conn, rid)
        self.assertEqual(len(after_rows), 1)
        after_sse = quality.summary_sse(after_rows)
        self.assertAlmostEqual(after_sse - before_sse, step["added_sse"], places=8)
        tot = db.totals(self.conn, rid)
        self.assertEqual(tot["total_n"], 4)
        self.assertAlmostEqual(tot["total_spent"], step["added_sse"], places=8)

    def test_compact_step_v2_dd_vectors_and_idlist_gin_union(self) -> None:
        rid = self._new_run("compact_dd_gin")
        arch = db.PostgresArchive(self.conn)
        c1 = MicroCluster.from_point(10, 0, (0.0, 0.0, 1.0, 2.0), 1.0, dim=4)
        c2 = MicroCluster.from_point(20, 0, (0.2, 0.1, 1.2, 2.1), 2.0, dim=4)
        arch.write_batch(rid, str(uuid.uuid4()), [c1.record(), c2.record()])

        step = db.compact(self.conn, rid, max_delta=2.0, max_dist=1.0, budget=50.0)
        self.assertEqual(step["merges"], 1)
        r = db.rows(self.conn, rid)[0]
        self.assertEqual(r["idlist"], [10, 20])
        self.assertEqual(len(r["ls_vec"]), 4)
        self.assertAlmostEqual(r["ls_vec"][2], 2.2, places=8)
        self.assertAlmostEqual(r["ls_vec"][3], 4.1, places=8)

        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT cluster_id FROM micro_clusters WHERE run_id = %s AND idlist @> ARRAY[20]::bigint[]",
                (rid,),
            )
            found = cur.fetchone()
            self.assertIsNotNone(found)
            self.assertEqual(found["cluster_id"], 10)

    def test_compact_step_v2_cumulative_budget_enforced(self) -> None:
        rid = self._new_run("budget_cap")
        arch = db.PostgresArchive(self.conn)
        clusters = [
            MicroCluster.from_point(i + 1, 0, (0.0 + 0.5 * (i % 2), 0.0), float(i))
            for i in range(6)
        ]
        arch.write_batch(rid, str(uuid.uuid4()), [c.record() for c in clusters])
        budget = 0.05
        for _ in range(5):
            db.compact(self.conn, rid, max_delta=2.0, max_dist=1.0, budget=budget)
        b_rows = db.budget_summary(self.conn, rid)
        self.assertEqual(len(b_rows), 1)
        self.assertLessEqual(b_rows[0]["spent"], budget + 1e-9)

    def test_compact_step_v2_budget_immutable_after_first_use(self) -> None:
        rid = self._new_run("budget_immutable")
        arch = db.PostgresArchive(self.conn)
        c1 = MicroCluster.from_point(1, 0, (0.0, 0.0), 1.0)
        c2 = MicroCluster.from_point(2, 0, (0.1, 0.1), 2.0)
        arch.write_batch(rid, str(uuid.uuid4()), [c1.record(), c2.record()])
        db.compact(self.conn, rid, budget=50.0)
        with self.assertRaises(psycopg.errors.RaiseException):
            db.compact(self.conn, rid, budget=100.0)

    def test_compact_step_v2_grid_vs_all_pairs_identical_merges(self) -> None:
        rid_grid = self._new_run("ablation_grid")
        rid_all = self._new_run("ablation_all")
        arch = db.PostgresArchive(self.conn)
        clusters = [
            MicroCluster.from_point(i + 1, 0, ((i % 4) * 0.35, (i // 4) * 0.35), float(i))
            for i in range(16)
        ]
        recs = [c.record() for c in clusters]
        arch.write_batch(rid_grid, str(uuid.uuid4()), recs)
        arch.write_batch(rid_all, str(uuid.uuid4()), recs)

        for _ in range(10):
            s1 = db.compact(self.conn, rid_grid, max_delta=2.0, max_dist=1.0, budget=10.0, use_grid=True)
            s2 = db.compact(self.conn, rid_all, max_delta=2.0, max_dist=1.0, budget=10.0, use_grid=False)
            self.assertEqual(s1["merges"], s2["merges"])
            if s1["merges"] == 0:
                break

        rows_g = db.rows(self.conn, rid_grid)
        rows_a = db.rows(self.conn, rid_all)
        self.assertEqual([r["cluster_id"] for r in rows_g], [r["cluster_id"] for r in rows_a])
        self.assertEqual([r["n"] for r in rows_g], [r["n"] for r in rows_a])

    def test_compact_step_v2_concurrent_advisory_lock_safety(self) -> None:
        rid = self._new_run("concurrent_lock")
        arch = db.PostgresArchive(self.conn)
        clusters = [
            MicroCluster.from_point(i + 1, 0, ((i % 5) * 0.2, (i // 5) * 0.2), float(i))
            for i in range(40)
        ]
        arch.write_batch(rid, str(uuid.uuid4()), [c.record() for c in clusters])

        errors: list[Exception] = []

        def _worker() -> None:
            try:
                with db.connect(STREAM_DSN) as c:
                    for _ in range(8):
                        db.compact(c, rid, max_delta=2.0, max_dist=1.0, budget=200.0)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        self.assertEqual(errors, [])
        tot = db.totals(self.conn, rid)
        log = db.compaction_log_summary(self.conn, rid)
        self.assertEqual(tot["total_n"], 40)
        self.assertAlmostEqual(tot["total_spent"], log["added_sse"], places=6)

    def test_compact_step_v2_rejects_invalid_params(self) -> None:
        rid = self._new_run("invalid_params")
        with self.assertRaises(psycopg.errors.RaiseException):
            db.compact(self.conn, rid, max_delta=-1.0)
        with self.assertRaises(psycopg.errors.RaiseException):
            db.compact(self.conn, rid, cand_limit=0)

    def test_bucket_query_complete_inclusive_buckets(self) -> None:
        rid = self._new_run("bucket_query")
        arch = db.PostgresArchive(self.conn)
        rows = [
            MicroCluster.from_point(1, 0, (0.0, 0.0), 1.0).record(),
            MicroCluster.from_point(2, 1, (5.0, 5.0), 1001.0).record(),
            MicroCluster.from_point(3, 2, (10.0, 10.0), 2001.0).record(),
        ]
        arch.write_batch(rid, str(uuid.uuid4()), rows)
        res = query.bucket_query(self.conn, rid, first_bucket=0, last_bucket=1, k=2)
        self.assertEqual(res["row_count"], 2)
        self.assertEqual(res["represented_n"], 2)
        self.assertEqual(len(res["centers"]), 2)

    def test_bucket_query_empty_interval(self) -> None:
        rid = self._new_run("bucket_query_empty")
        res = query.bucket_query(self.conn, rid, first_bucket=10, last_bucket=20, k=4)
        self.assertEqual(res["row_count"], 0)
        self.assertEqual(res["represented_n"], 0)
        self.assertEqual(res["centers"], [])

    def test_checkpoint_atomic_persistence_and_load(self) -> None:
        rid = self._new_run("checkpoint_atomic")
        arch = db.PostgresArchive(self.conn)
        c_arch = MicroCluster.from_point(1, 0, (1.0, 2.0), 10.0)
        c_act = MicroCluster.from_point(2, 0, (3.0, 4.0), 11.0)
        ckpt = {
            "last_seq": 42,
            "event_time": 42.0,
            "active_clusters": [c_act.to_dict()],
            "queue_meta": {"queue": {"writes": 2}, "engine": {"processed": 43}},
        }
        arch.write_batch(rid, str(uuid.uuid4()), [c_arch.record()], checkpoint=ckpt)
        loaded = db.load_checkpoint(self.conn, rid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["last_seq"], 42)
        self.assertEqual(len(loaded["active_clusters"]), 1)
        self.assertEqual(loaded["queue_meta"]["engine"]["processed"], 43)

    def test_checkpoint_sigkill_recovery(self) -> None:
        """Kill a live streaming subprocess mid-ingestion (SIGKILL) and prove exact recovery."""
        settings = {
            "queue_capacity": 64,
            "cluster_capacity": 16,
            "bucket_width": 400.0,
            "producer_burst": 100,
            "consumer_batch": 20,
            "max_delta": 2.0,
            "max_distance": 1.0,
            "budget": 200.0,
            "use_grid": True,
        }
        count = 2000
        seed = 77
        rid = db.new_run(self.conn, config={"test": "sigkill_recovery", "settings": settings})

        child_code = "\n".join(
            [
                "import json, sys, time",
                "from streamlab import data, demo",
                "dsn, rid, out_dir, cfg_json = sys.argv[1:5]",
                "cfg = json.loads(cfg_json)",
                "def slow_stream():",
                "    for rec in data.synthetic(count=2000, seed=77):",
                "        if rec[0] % 25 == 0:",
                "            time.sleep(0.03)",
                "        yield rec",
                "demo.run(mode='sync', count=2000, seed=77, output_dir=out_dir,",
                "         records=slow_stream(), settings=cfg, dsn=dsn, resume_run_id=rid)",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            child_out = Path(tmp) / "child"
            resume_out = Path(tmp) / "resume"
            clean_out = Path(tmp) / "clean"

            proc = subprocess.Popen(
                [sys.executable, "-c", child_code, STREAM_DSN, rid, str(child_out), json.dumps(settings)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            child_stderr = ""
            try:
                deadline = time.monotonic() + 20.0
                ckpt = None
                while time.monotonic() < deadline:
                    ckpt = db.load_checkpoint(self.conn, rid)
                    if ckpt is not None and ckpt["last_seq"] >= 150:
                        break
                    if proc.poll() is not None:
                        _, child_stderr = proc.communicate(timeout=5.0)
                        break
                    time.sleep(0.01)

                self.assertIsNotNone(
                    ckpt,
                    f"Subprocess failed to persist checkpoint before exiting (rc={proc.returncode}, stderr={child_stderr!r})",
                )
                # Hard OS kill (SIGKILL on Linux/WSL, TerminateProcess on Windows).
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10.0)

            ckpt_after_kill = db.load_checkpoint(self.conn, rid)
            self.assertIsNotNone(ckpt_after_kill)
            self.assertGreaterEqual(ckpt_after_kill["last_seq"], 150)
            self.assertLess(ckpt_after_kill["last_seq"], count - 1)

            resumed = demo.run(
                mode="sync",
                count=count,
                seed=seed,
                output_dir=resume_out,
                settings=settings,
                dsn=STREAM_DSN,
                resume_run_id=rid,
            )
            clean = demo.run(
                mode="sync",
                count=count,
                seed=seed,
                output_dir=clean_out,
                settings=settings,
                dsn=STREAM_DSN,
            )

            self.assertTrue(resumed["resumed"])
            self.assertEqual(resumed["resumed_from_seq"], ckpt_after_kill["last_seq"])
            self.assertEqual(resumed["processed"], count)
            self.assertTrue(resumed["fifo_passed"])
            self.assertTrue(resumed["conservation_passed"])
            self.assertTrue(resumed["distortion_accounting_passed"])
            self.assertEqual(resumed["queue"]["remaining_blocks"], 0)

            for field in ("total_n", "total_ls_x", "total_ls_y", "total_ss_x", "total_ss_y", "total_lt", "total_st"):
                self.assertAlmostEqual(
                    float(resumed["sql_totals"][field]),
                    float(clean["sql_totals"][field]),
                    places=5,
                )


if __name__ == "__main__":
    unittest.main()
