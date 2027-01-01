"""End-to-end automated confirmation script for AcyCluDB Phase 1.

Runs all unit + live PostgreSQL tests with zero skips, executes 5,000-point
off/sync/async pipeline runs, validates moment conservation, distortion
accounting, occupancy bounds, async overlap, and CluStream historical queries.
"""
from __future__ import annotations

import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlab import clustream, demo, workloads


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "results" / f"confirmation-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    checks: dict[str, Any] = {}
    failures: list[str] = []

    # 1. Discover and run full test suite (require >= 50 tests, 0 skips, 0 failures/errors).
    buf = io.StringIO()
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"))
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    test_result = runner.run(suite)
    (out_dir / "tests.txt").write_text(buf.getvalue(), encoding="utf-8")

    tests_ok = (
        test_result.wasSuccessful()
        and len(test_result.skipped) == 0
        and test_result.testsRun >= 50
    )
    checks["tests"] = {
        "passed": tests_ok,
        "tests_run": test_result.testsRun,
        "skipped": len(test_result.skipped),
        "failures": len(test_result.failures),
        "errors": len(test_result.errors),
    }
    if not tests_ok:
        failures.append(
            f"Tests check failed: run={test_result.testsRun}, skipped={len(test_result.skipped)}, "
            f"failures={len(test_result.failures)}, errors={len(test_result.errors)}"
        )

    # 2. Run 5,000-point off / sync / async database pipelines.
    mode_results: dict[str, Any] = {}
    for mode in ("off", "sync", "async"):
        res = demo.run(mode=mode, count=5000, seed=42, output_dir=out_dir)
        mode_results[mode] = res

        m_checks = {
            "processed_5000": res["processed"] == 5000,
            "fifo_passed": res["fifo_passed"],
            "conservation_passed": res["conservation_passed"],
            "distortion_accounting_passed": res["distortion_accounting_passed"],
            "drain_converged": res["drain_converged"],
            "queue_reads_eq_writes_positive": (
                res["queue"]["writes"] == res["queue"]["reads"] and res["queue"]["writes"] > 0
            ),
            "queue_resident_le_128": res["queue"]["peak_resident"] <= 128,
            "active_clusters_le_32": res["engine"]["peak_active"] <= 32,
            "empty_staging": res["queue"]["remaining_blocks"] == 0,
            "sql_total_n_5000": int(res["sql_totals"]["total_n"]) == 5000,
        }
        if mode == "async":
            m_checks["async_calls_before_end_positive"] = res["compaction"]["async_calls_before_end"] > 0
            m_checks["async_merges_before_end_positive"] = res["compaction"]["async_merges_before_end"] > 0

        checks[mode] = {
            "run_id": res["run_id"],
            "submitted_rows": res["engine"]["submitted_rows"],
            "final_rows": res["compaction"]["final_rows"],
            "row_reduction": res["compaction"]["row_reduction"],
            "checks": m_checks,
        }
        for k, ok in m_checks.items():
            if not ok:
                failures.append(f"Mode {mode} failed check: {k}")

    # 3. Run CluStream reference historical query.
    wl = workloads.load("drift", count=2000, seed=42)
    cs = clustream.CluStream(q=32, warmup=128)
    cs_res = cs.run_records(wl["records"], labels=wl["labels"], k=wl["k"], horizon_length=500.0)
    (out_dir / "clustream.json").write_text(json.dumps(cs_res, indent=2), encoding="utf-8")

    cs_ok = (
        cs_res["processed"] == 2000
        and cs_res["snapshots_retained"] > 0
        and cs_res["horizon"]["represented_n"] > 0
        and cs_res["horizon"]["actual_start"] <= cs_res["horizon"]["requested_start"]
    )
    checks["clustream"] = {"passed": cs_ok, "horizon": cs_res["horizon"]}
    if not cs_ok:
        failures.append("CluStream historical query verification failed")

    manifest = {
        "timestamp_utc": ts,
        "output_dir": str(out_dir),
        "passed": len(failures) == 0,
        "failures": failures,
        "checks": checks,
    }
    (out_dir / "confirmation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if failures:
        print("CONFIRMATION FAILED")
        for msg in failures:
            print(f"  - {msg}")
        print(f"Artifacts written to: {out_dir}")
        return 1

    print("CONFIRMATION PASSED")
    print(f"Tests: {test_result.testsRun} passed, 0 skipped")
    print(
        f"Async: submitted={mode_results['async']['engine']['submitted_rows']} -> "
        f"final={mode_results['async']['compaction']['final_rows']} "
        f"({mode_results['async']['compaction']['row_reduction']*100:.1f}% reduction, "
        f"{mode_results['async']['compaction']['async_merges_before_end']} merges before ingestion end)"
    )
    print(f"Artifacts written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
