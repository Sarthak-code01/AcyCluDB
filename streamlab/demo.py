"""End-to-end streaming driver supporting off/sync/async compaction and atomic crash resume."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import psutil

from streamlab import data as data_mod
from streamlab import db, quality, worker
from streamlab.engine import Engine
from streamlab.half import HalfQueue

# [PHASE2-BUFFER-POLICY]
from streamlab.buffers.factory import (
    BUFFER_POLICIES,
    HalfQueueAdapter,
    add_buffer_policy_arguments,
)

def _make_demo_queue(capacity: int = 128, store=None, buffer_policy: str = 'half'):
    if buffer_policy == 'half':
        from streamlab.half import HalfQueue
        return HalfQueue(capacity=capacity, store=store)
    return HalfQueueAdapter(policy=buffer_policy, capacity=capacity, store=store)


DEFAULT_SETTINGS: dict[str, Any] = {
    "queue_capacity": 128,
    "cluster_capacity": 32,
    "bucket_width": 1000.0,
    "producer_burst": 200,
    "consumer_batch": 40,
    "max_delta": 2.0,
    "max_distance": 1.0,
    "cand_limit": 128,
    "budget": 200.0,
    "use_grid": True,
    "worker_interval": 0.05,
    "dim": 2,
    "drain_max_passes": 50,
}


def validate_settings(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge and validate runtime settings, rejecting invalid or non-progressing schedules."""
    cfg = dict(DEFAULT_SETTINGS)
    if overrides:
        unknown = set(overrides) - set(DEFAULT_SETTINGS)
        if unknown:
            raise ValueError(f"Unknown setting keys: {sorted(unknown)}")
        cfg.update(overrides)

    if not isinstance(cfg["queue_capacity"], int) or cfg["queue_capacity"] < 2 or cfg["queue_capacity"] % 2 != 0:
        raise ValueError("queue_capacity must be an even integer >= 2")
    if not isinstance(cfg["cluster_capacity"], int) or cfg["cluster_capacity"] < 2:
        raise ValueError("cluster_capacity must be an integer >= 2")
    if cfg["bucket_width"] <= 0:
        raise ValueError("bucket_width must be > 0")
    if not isinstance(cfg["producer_burst"], int) or cfg["producer_burst"] <= 0:
        raise ValueError("producer_burst must be an integer > 0")
    if not isinstance(cfg["consumer_batch"], int) or cfg["consumer_batch"] <= 0:
        raise ValueError("consumer_batch must be an integer > 0")
    if cfg["max_delta"] < 0 or cfg["max_distance"] < 0 or cfg["budget"] < 0:
        raise ValueError("max_delta, max_distance, and budget must be >= 0")
    if not isinstance(cfg["cand_limit"], int) or cfg["cand_limit"] <= 0:
        raise ValueError("cand_limit must be an integer > 0")
    if cfg["worker_interval"] <= 0:
        raise ValueError("worker_interval must be > 0")
    if not isinstance(cfg["dim"], int) or cfg["dim"] < 2:
        raise ValueError("dim must be an integer >= 2")
    if not isinstance(cfg["drain_max_passes"], int) or cfg["drain_max_passes"] < 1:
        raise ValueError("drain_max_passes must be >= 1")
    return cfg


class MeasuredArchive:
    """Wraps PostgresArchive to time writes and execute inline compaction in `sync` mode."""

    def __init__(
        self,
        archive: db.PostgresArchive,
        conn: Any,
        mode: str,
        settings: dict[str, Any],
    ) -> None:
        self.archive = archive
        self.conn = conn
        self.mode = mode
        self.settings = settings
        self.write_latencies_ms: list[float] = []
        self.sync_calls: int = 0
        self.sync_merges: int = 0
        self.sync_added_sse: float = 0.0

    def write_batch(
        self,
        run_id: str,
        receipt_id: str,
        rows: list[dict[str, Any]],
        checkpoint: dict[str, Any] | None = None,
    ) -> bool:
        t0 = time.perf_counter()
        inserted = self.archive.write_batch(run_id, receipt_id, rows, checkpoint=checkpoint)
        if self.mode == "sync":
            step = db.compact(
                self.conn,
                run_id=run_id,
                max_delta=self.settings["max_delta"],
                max_dist=self.settings["max_distance"],
                cand_limit=self.settings["cand_limit"],
                budget=self.settings["budget"],
                use_grid=self.settings["use_grid"],
            )
            self.sync_calls += 1
            self.sync_merges += step["merges"]
            self.sync_added_sse += step["added_sse"]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.write_latencies_ms.append(elapsed_ms)
        return inserted


def _sample_rss_mb(proc: psutil.Process, worker_proc: mp.Process | None) -> float:
    total = proc.memory_info().rss
    if worker_proc is not None and worker_proc.pid is not None and worker_proc.is_alive():
        try:
            total += psutil.Process(worker_proc.pid).memory_info().rss
        except psutil.Error:
            pass
    return total / (1024.0 * 1024.0)


def _latency_summary(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples)
    p95_idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return {
        "count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_idx],
        "max_ms": ordered[-1],
    }


def _close_enough(a: float, b: float, rel: float = 1e-6, abs_tol: float = 1e-4) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def run(
    mode: str = "off",
    count: int = 5000,
    seed: int = 42,
    output_dir: str | Path = "results/local",
    csv_path: str | Path | None = None,
    records: Iterable[tuple[int, float, Sequence[float]]] | None = None,
    labels: Sequence[int] | None = None,
    k: int = 4,
    settings: dict[str, Any] | None = None,
    dsn: str | None = None,
    resume_run_id: str | None = None,
    enable_checkpoints: bool = True,
 buffer_policy: str = 'half') -> dict[str, Any]:
    """Execute one streaming run (`off`, `sync`, or `async`) with full verification."""
    if mode not in ("off", "sync", "async"):
        raise ValueError(f"Unsupported mode {mode!r}; choose 'off', 'sync', or 'async'")

    cfg = validate_settings(settings)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{mode}_trace.csv"
    metrics_path = out_dir / f"{mode}.json"

    resolved_dsn = db.get_dsn(dsn)
    conn = db.connect(resolved_dsn)
    db.initialize(conn)

    resumed_from_seq = -1
    checkpoint_row: dict[str, Any] | None = None

    if resume_run_id is not None:
        run_id = str(resume_run_id)
        checkpoint_row = db.load_checkpoint(conn, run_id)
    else:
        run_config = {
            "mode": mode,
            "count": count if (csv_path is None and records is None) else None,
            "seed": seed,
            "csv_path": str(csv_path) if csv_path is not None else None,
            "settings": cfg,
        }
        run_id = db.new_run(conn, config=run_config)

    blocks = db.PostgresBlocks(conn, run_id)
    if resume_run_id is not None:
        # Clear uncommitted spilled tuples; stream resumes cleanly from last_seq + 1.
        blocks.clear()

    queue = _make_demo_queue(capacity=cfg["queue_capacity"], store=blocks, buffer_policy=buffer_policy)
    raw_archive = db.PostgresArchive(conn)
    measured_archive = MeasuredArchive(raw_archive, conn, mode=mode, settings=cfg)
    engine = Engine(
        run_id=run_id,
        archive=measured_archive,
        capacity=cfg["cluster_capacity"],
        bucket_width=cfg["bucket_width"],
        dim=cfg["dim"],
        checkpoint_meta_fn=queue.state_meta,
        enable_checkpoints=enable_checkpoints,
    )

    if checkpoint_row is not None:
        engine.restore_state(checkpoint_row)
        queue.restore_meta(checkpoint_row.get("queue_meta", {}).get("queue", {}))
        resumed_from_seq = int(checkpoint_row["last_seq"])

    # Prepare stream iterator.
    if records is not None:
        stream_iter: Iterator[tuple[int, float, Sequence[float]]] = iter(records)
    elif csv_path is not None:
        stream_iter = data_mod.read_csv(csv_path)
    else:
        stream_iter = data_mod.synthetic(count=count, seed=seed)

    # Start async compaction worker outside ingestion timer.
    worker_proc: mp.Process | None = None
    stop_event: Any = None
    error_queue: Any = None
    if mode == "async":
        ctx = mp.get_context("spawn")
        stop_event = ctx.Event()
        ready_event = ctx.Event()
        error_queue = ctx.Queue()
        worker_proc = ctx.Process(
            target=worker.run_worker,
            kwargs={
                "dsn": resolved_dsn,
                "run_id": run_id,
                "stop_event": stop_event,
                "ready_event": ready_event,
                "error_queue": error_queue,
                "interval": cfg["worker_interval"],
                "max_delta": cfg["max_delta"],
                "max_dist": cfg["max_distance"],
                "cand_limit": cfg["cand_limit"],
                "budget": cfg["budget"],
                "use_grid": cfg["use_grid"],
            },
            daemon=True,
        )
        worker_proc.start()
        ready_event.wait(timeout=15.0)
        if not error_queue.empty():
            err_msg = error_queue.get()
            worker_proc.join(timeout=5.0)
            conn.close()
            raise RuntimeError(f"Async worker failed on startup:\n{err_msg}")

    # Source moment accumulators across the full stream (for conservation check).
    src_n = 0
    src_ls_x = 0.0
    src_ls_y = 0.0
    src_ss_x = 0.0
    src_ss_y = 0.0
    src_lt = 0.0
    src_st = 0.0
    eval_points: list[tuple[float, ...]] = []
    bucket_points: dict[int, list[tuple[float, ...]]] = defaultdict(list)

    expected_pop_seq = resumed_from_seq + 1
    fifo_ok = True
    eof = False
    proc = psutil.Process(os.getpid())
    peak_rss_mb = _sample_rss_mb(proc, worker_proc)

    t_ingest_start = time.perf_counter()
    with trace_path.open("w", encoding="utf-8", newline="") as tfh:
        writer = csv.writer(tfh)
        writer.writerow(
            ["processed", "resident_queue", "disk_queue", "active_clusters", "rss_mb", "elapsed_s"]
        )
        cycle = 0
        while not eof or len(queue) > 0:
            # Producer burst: enqueue up to producer_burst tuples.
            pushed = 0
            while not eof and pushed < cfg["producer_burst"]:
                try:
                    seq, ev_time, pt = next(stream_iter)
                except StopIteration:
                    eof = True
                    break

                x0, y0 = float(pt[0]), float(pt[1])
                t0 = float(ev_time)
                src_n += 1
                src_ls_x += x0
                src_ls_y += y0
                src_ss_x += x0 * x0
                src_ss_y += y0 * y0
                src_lt += t0
                src_st += t0 * t0
                eval_points.append(tuple(float(v) for v in pt))
                b_idx = int(math.floor(t0 / cfg["bucket_width"]))
                bucket_points[b_idx].append(tuple(float(v) for v in pt))

                if seq <= resumed_from_seq:
                    continue

                queue.push([int(seq), t0, [float(v) for v in pt]])
                pushed += 1

            # Consumer batch: pop up to consumer_batch tuples and feed Engine.
            popped = 0
            while len(queue) > 0 and popped < cfg["consumer_batch"]:
                item = queue.pop()
                p_seq, p_time, p_pt = int(item[0]), float(item[1]), item[2]
                if p_seq != expected_pop_seq:
                    fifo_ok = False
                expected_pop_seq = p_seq + 1
                engine.process(p_pt, p_time, seq=p_seq)
                popped += 1

            cycle += 1
            rss = _sample_rss_mb(proc, worker_proc)
            if rss > peak_rss_mb:
                peak_rss_mb = rss
            if cycle % 5 == 0 or (eof and len(queue) == 0):
                writer.writerow(
                    [
                        engine.processed,
                        queue.resident,
                        queue.disk_count,
                        len(engine.active),
                        f"{rss:.3f}",
                        f"{time.perf_counter() - t_ingest_start:.6f}",
                    ]
                )

        engine.flush()
    ingestion_seconds = time.perf_counter() - t_ingest_start

    # Snapshot background compaction progress BEFORE stopping worker and BEFORE drain.
    before_end_log = db.compaction_log_summary(conn, run_id)

    worker_error: str | None = None
    if worker_proc is not None:
        stop_event.set()
        worker_proc.join(timeout=15.0)
        if worker_proc.is_alive():
            worker_proc.kill()
            worker_proc.join(timeout=5.0)
        if error_queue is not None and not error_queue.empty():
            worker_error = error_queue.get()
        if worker_error is not None or (worker_proc.exitcode not in (0, None)):
            conn.close()
            raise RuntimeError(f"Async worker exited with error (code={worker_proc.exitcode}): {worker_error}")

    # Offline full-pass compaction drain (timed separately).
    drain_passes = 0
    drain_merges = 0
    drain_added_sse = 0.0
    drain_converged = True
    t_drain_start = time.perf_counter()
    if mode in ("sync", "async"):
        drain_converged = False
        for _ in range(cfg["drain_max_passes"]):
            drain_passes += 1
            remaining_rows = int(db.totals(conn, run_id)["row_count"])
            full_pass_limit = max(cfg["cand_limit"], remaining_rows, 1)
            step = db.compact(
                conn,
                run_id=run_id,
                max_delta=cfg["max_delta"],
                max_dist=cfg["max_distance"],
                cand_limit=full_pass_limit,
                budget=cfg["budget"],
                use_grid=cfg["use_grid"],
            )
            drain_merges += step["merges"]
            drain_added_sse += step["added_sse"]
            if step["merges"] == 0:
                drain_converged = True
                break
    drain_seconds = time.perf_counter() - t_drain_start

    # Collect final SQL verification totals and rows.
    sql_totals = db.totals(conn, run_id)
    budgets = db.budget_summary(conn, run_id)
    log_after = db.compaction_log_summary(conn, run_id)
    archived_rows = db.rows(conn, run_id)
    final_summary_sse = quality.summary_sse(archived_rows)

    # Conservation verification against source stream moments.
    conservation_passed = (
        int(sql_totals["total_n"]) == src_n
        and _close_enough(float(sql_totals["total_ls_x"]), src_ls_x)
        and _close_enough(float(sql_totals["total_ls_y"]), src_ls_y)
        and _close_enough(float(sql_totals["total_ss_x"]), src_ss_x)
        and _close_enough(float(sql_totals["total_ss_y"]), src_ss_y)
        and _close_enough(float(sql_totals["total_lt"]), src_lt)
        and _close_enough(float(sql_totals["total_st"]), src_st)
        and int(sql_totals["queue_blocks"]) == 0
    )

    # Distortion accounting identity: final_summary_sse - submitted_sse == sum(added_sse).
    total_spent = float(sql_totals["total_spent"])
    total_log_added = float(log_after["added_sse"])
    within_budget = all(float(b["spent"]) <= float(b["budget"]) + 1e-6 for b in budgets)
    sse_diff = final_summary_sse - engine.submitted_sse
    distortion_accounting_passed = (
        within_budget
        and _close_enough(total_spent, total_log_added, rel=1e-5, abs_tol=1e-4)
        and _close_enough(sse_diff, total_spent, rel=1e-4, abs_tol=1e-3)
    )

    # Offline macro-clustering evaluation (global k and legacy per-bucket k=4).
    if archived_rows:
        centroids = [
            tuple(float(v) / int(r["n"]) for v in r["ls_vec"]) for r in archived_rows
        ]
        weights = [float(r["n"]) for r in archived_rows]
        macro_centers = quality.centers_for(centroids, k=k, weights=weights)
        qual = quality.score(eval_points, labels, macro_centers)
    else:
        qual = {"sse": 0.0, "ari": None, "centers": []}

    legacy_bucket_sse = 0.0
    rows_by_bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in archived_rows:
        rows_by_bucket[int(r["bucket"])].append(r)
    for b_idx, b_rows in rows_by_bucket.items():
        b_centroids = [tuple(float(v) / int(r["n"]) for v in r["ls_vec"]) for r in b_rows]
        b_weights = [float(r["n"]) for r in b_rows]
        b_centers = quality.centers_for(b_centroids, k=4, weights=b_weights)
        b_pts = bucket_points.get(b_idx, [])
        if b_pts and b_centers:
            legacy_bucket_sse += quality.score(b_pts, None, b_centers)["sse"]

    final_rows = int(sql_totals["row_count"])
    row_reduction = (
        (engine.submitted_rows - final_rows) / engine.submitted_rows
        if engine.submitted_rows > 0
        else 0.0
    )

    result: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "resumed": resume_run_id is not None,
        "resumed_from_seq": resumed_from_seq,
        "settings": cfg,
        "processed": engine.processed,
        "source_count": src_n,
        "fifo_passed": fifo_ok,
        "conservation_passed": conservation_passed,
        "distortion_accounting_passed": distortion_accounting_passed,
        "drain_converged": drain_converged,
        "queue": {
            "writes": queue.writes,
            "reads": queue.reads,
            "peak_resident": queue.peak_resident,
            "remaining_blocks": int(sql_totals["queue_blocks"]),
        },
        "engine": {
            "peak_active": engine.peak_active,
            "submitted_rows": engine.submitted_rows,
            "submitted_sse": engine.submitted_sse,
            "batches_written": engine.batches_written,
        },
        "compaction": {
            "final_rows": final_rows,
            "row_reduction": row_reduction,
            "final_summary_sse": final_summary_sse,
            "total_spent_sse": total_spent,
            "total_log_added_sse": total_log_added,
            "async_calls_before_end": int(before_end_log["calls"]),
            "async_merges_before_end": int(before_end_log["merges"]),
            "total_calls": int(log_after["calls"]),
            "total_merges": int(log_after["merges"]),
            "drain_passes": drain_passes,
            "drain_merges": drain_merges,
            "drain_added_sse": drain_added_sse,
            "budgets": budgets,
        },
        "timing": {
            "ingestion_seconds": ingestion_seconds,
            "throughput_pts_per_s": (src_n / ingestion_seconds) if ingestion_seconds > 0 else 0.0,
            "drain_seconds": drain_seconds,
            "write_latency": _latency_summary(measured_archive.write_latencies_ms),
            "peak_rss_mb": peak_rss_mb,
        },
        "sql_totals": sql_totals,
        "quality": qual,
        "legacy_macro_sse": legacy_bucket_sse,
    }

    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    conn.close()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AcyCluDB streaming pipeline driver")
    parser.add_argument("--mode", choices=["off", "sync", "async"], default="off")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/local")
    parser.add_argument("--csv", dest="csv_path", default=None)
    parser.add_argument("--resume-run-id", default=None, help="Resume an interrupted run UUID from its checkpoint")
    parser.add_argument("--dsn", default=None, help="Override STREAM_DSN")
    add_buffer_policy_arguments(parser, default='half')
    args = parser.parse_args(argv)

    res = run(
        mode=args.mode,
        count=args.count,
        seed=args.seed,
        output_dir=args.output,
        csv_path=args.csv_path,
        dsn=args.dsn,
        resume_run_id=args.resume_run_id, buffer_policy=args.buffer_policy)
    print(
        json.dumps(
            {
                "run_id": res["run_id"],
                "mode": res["mode"],
                "processed": res["processed"],
                "conservation_passed": res["conservation_passed"],
                "distortion_accounting_passed": res["distortion_accounting_passed"],
                "submitted_rows": res["engine"]["submitted_rows"],
                "final_rows": res["compaction"]["final_rows"],
                "row_reduction": round(res["compaction"]["row_reduction"], 4),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
