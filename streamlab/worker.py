"""Independent background compaction worker process."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import signal
import sys
import time
import traceback
from typing import Any

from streamlab import db


def run_worker(
    dsn: str,
    run_id: str,
    stop_event: Any,
    ready_event: Any | None = None,
    error_queue: Any | None = None,
    interval: float = 0.05,
    max_delta: float = 2.0,
    max_dist: float = 1.0,
    cand_limit: int = 128,
    budget: float = 200.0,
    use_grid: bool = True,
) -> int:
    """Connect independently and invoke `compact_step_v2` every `interval` seconds."""
    conn = None
    try:
        conn = db.connect(dsn)
        if ready_event is not None:
            ready_event.set()
        while not stop_event.is_set():
            db.compact(
                conn,
                run_id=run_id,
                max_delta=max_delta,
                max_dist=max_dist,
                cand_limit=cand_limit,
                budget=budget,
                use_grid=use_grid,
            )
            stop_event.wait(interval)
        return 0
    except Exception:
        tb = traceback.format_exc()
        if error_queue is not None:
            try:
                error_queue.put(tb)
            except Exception:
                pass
        if ready_event is not None and not ready_event.is_set():
            ready_event.set()
        return 1
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone AcyCluDB compaction worker")
    parser.add_argument("--run-id", required=True, help="Target run UUID")
    parser.add_argument("--interval", type=float, default=0.05, help="Polling interval in seconds")
    parser.add_argument("--dsn", default=None, help="Override STREAM_DSN")
    args = parser.parse_args(argv)

    stop_event = mp.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    dsn = db.get_dsn(args.dsn)
    err_q: mp.Queue[str] = mp.Queue()
    rc = run_worker(
        dsn=dsn,
        run_id=args.run_id,
        stop_event=stop_event,
        ready_event=None,
        error_queue=err_q,
        interval=args.interval,
    )
    if rc != 0 and not err_q.empty():
        sys.stderr.write(err_q.get())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
