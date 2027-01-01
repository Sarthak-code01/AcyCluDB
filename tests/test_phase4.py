"""Phase 4 Verification Suite: SIGKILL ACID Recovery, Cockpit API, SIGMOD Eval & Vector Figures."""

from __future__ import annotations

import json
import shutil
import os

_UTF8_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _close_pipes(proc: subprocess.Popen) -> None:
    for s in (proc.stdin, proc.stdout, proc.stderr):
        if s is not None:
            try:
                s.close()
            except Exception:
                pass


def _terminate_and_close(proc: subprocess.Popen, timeout: float = 4.0) -> None:
    """Terminate/kill child process, wait for exit, and close all open pipes."""
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=timeout)
        except Exception:
            pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _cleanup_dir_windows_safe(dir_path: Path, retries: int = 8, delay: float = 0.15) -> None:
    """Remove temporary directory on Windows, retrying brief [WinError 32] file locks."""
    if not dir_path.exists():
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(dir_path, ignore_errors=False)
            return
        except PermissionError:
            if attempt == retries - 1:
                shutil.rmtree(dir_path, ignore_errors=True)
                return
            time.sleep(delay)


class TestPhase4WorkerAcidRecovery(unittest.TestCase):
    def test_real_sigkill_and_zero_loss_acid_recovery(self) -> None:
        worker_script = REPO_ROOT / "ui" / "worker_proc.py"
        self.assertTrue(worker_script.exists())

        tmp = tempfile.mkdtemp(prefix="test_p4_sigkill_")
        try:
            cmd = [
                sys.executable,
                str(worker_script),
                "--run-id",
                "unittest_acid",
                "--dsn",
                "",
                "--state-dir",
                tmp,
                "--tick-ms",
                "40",
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(REPO_ROOT),
            )
            steps_seen = 0
            try:
                assert proc.stdout is not None
                for _ in range(15):
                    line = proc.stdout.readline()
                    if not line:
                        break
                    msg = json.loads(line)
                    steps_seen = int(msg.get("stream", {}).get("step", 0))
                    if steps_seen >= 24:
                        break
                self.assertGreaterEqual(steps_seen, 12)
                if hasattr(signal, "SIGKILL") and os.name != "nt":
                    os.kill(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                rc = proc.wait(timeout=5)
                self.assertNotEqual(rc, 0)
            finally:
                _terminate_and_close(proc)

            proc2 = subprocess.Popen(
                cmd + ["--resume"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(REPO_ROOT),
            )
            try:
                assert proc2.stdout is not None
                first = proc2.stdout.readline()
                self.assertTrue(first)
                recovered = json.loads(first)
                badge = recovered.get("recovery_badge")
                self.assertIsNotNone(badge)
                self.assertTrue(badge["verified"])
                self.assertEqual(badge["delta_n"], 0)
                self.assertAlmostEqual(badge["delta_ls"], 0.0, places=6)
                self.assertAlmostEqual(badge["delta_ss"], 0.0, places=6)
                self.assertIn("ACID RECOVERY VERIFIED: 0 TUPLES LOST", badge["message"])

                proc2.communicate(input=json.dumps({"action": "shutdown"}) + "\n", timeout=10)
            finally:
                _terminate_and_close(proc2)
        finally:
            _cleanup_dir_windows_safe(Path(tmp))


class TestPhase4EvalAndFigures(unittest.TestCase):
    def test_sigmod_eval_and_vector_figures(self) -> None:
        eval_script = REPO_ROOT / "scripts" / "sigmod_eval.py"
        fig_script = REPO_ROOT / "scripts" / "make_figures.py"

        with tempfile.TemporaryDirectory(prefix="test_p4_eval_") as tmp:
            tmp_path = Path(tmp)
            summary_path = tmp_path / "summary.json"
            fig_dir = tmp_path / "figures"

            subprocess.run(
                [sys.executable, str(eval_script), "--scale", "fast", "--seeds", "2", "--output", str(summary_path), "--dsn", ""],
                cwd=str(REPO_ROOT),
                env=_UTF8_ENV,
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            for key in ("exp1_buffer_showdown", "exp2_mvcc_forensics", "exp3_quality_bandit", "exp4_evoguard_recovery"):
                self.assertIn(key, summary)

            norm = summary["exp1_buffer_showdown"]["regimes"]["normal_bursty"]["policies"]
            self.assertLess(
                norm["Learned-HALF"]["empirical_competitive_ratio"]["mean"],
                norm["LRU"]["empirical_competitive_ratio"]["mean"],
            )

            mvcc = summary["exp2_mvcc_forensics"]["strategies"]
            self.assertEqual(mvcc["Partition-Swap"]["n_dead_tup"]["mean"], 0.0)
            self.assertLess(mvcc["Partition-Swap"]["wal_mb"]["mean"], mvcc["In-Place (FF=100)"]["wal_mb"]["mean"])

            seeds = summary["exp3_quality_bandit"]["workloads"]["Seeds"]
            self.assertGreater(
                seeds["autocompact_bandit"]["macro_ari"]["mean"],
                seeds["static_compaction"]["macro_ari"]["mean"],
            )

            evo = summary["exp4_evoguard_recovery"]["evoguard_kdd"]
            kill = summary["exp4_evoguard_recovery"]["sigkill_acid_recovery"]
            self.assertGreater(evo["f1"]["mean"], 0.85)
            self.assertTrue(kill["all_verified"])
            self.assertEqual(kill["delta_n_max"], 0)
            self.assertAlmostEqual(kill["delta_ls_l2_max"], 0.0, places=6)

            subprocess.run(
                [sys.executable, str(fig_script), "--input", str(summary_path), "--outdir", str(fig_dir)],
                cwd=str(REPO_ROOT),
                env=_UTF8_ENV,
                capture_output=True,
                text=True,
                check=True,
            )

            for fname in ("fig_buffer_race.pdf", "fig_mvcc_bandit.pdf", "fig_evoguard_drift.pdf"):
                pdf_path = fig_dir / fname
                self.assertTrue(pdf_path.exists(), f"Missing {fname}")
                raw = pdf_path.read_bytes()
                self.assertTrue(raw.startswith(b"%PDF-"))
                self.assertGreater(len(raw), 5000)


class TestPhase4FastApiOptional(unittest.TestCase):
    def test_cockpit_routes_if_fastapi_installed(self) -> None:
        try:
            from fastapi.testclient import TestClient  # type: ignore
            from ui.app import app
        except Exception:
            self.skipTest("fastapi/httpx not installed in this Python environment")

        with TestClient(app) as client:
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("AcyCluDB", r_idx.text)
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")
            r_tt = client.get("/api/time_travel?b_start=0&b_end=2")
            self.assertEqual(r_tt.status_code, 200)
            self.assertIn("exact_macros", r_tt.json())


if __name__ == "__main__":
    unittest.main()
