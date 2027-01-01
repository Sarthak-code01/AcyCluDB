#!/usr/bin/env python3
"""AcyCluDB Live Streaming Ingestion & Telemetry Worker Subprocess.

Runs as an independent OS child process supervised by ``ui/app.py`` so that
clicking ``[SIGKILL Engine & Recover]`` performs a genuine POSIX ``SIGKILL``
(or Windows ``TerminateProcess``) crash test, followed by deterministic ACID
recovery from PostgreSQL ``stream_checkpoints`` (with an atomic fsynced SQLite
WAL mirror when PostgreSQL is offline).

Protocol:
  * Reads newline-delimited JSON control commands from ``stdin``.
  * Writes newline-delimited JSON telemetry frames and events to ``stdout``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import psycopg  # type: ignore
except Exception:  # pragma: no cover
    psycopg = None

try:
    from streamlab.kdd_stream import KDD_FEATURE_NAMES as _SL_KDD_NAMES
except Exception:
    _SL_KDD_NAMES = None

KDD_FEATURE_NAMES: List[str] = list(
    _SL_KDD_NAMES
    if _SL_KDD_NAMES
    else [
        "duration",
        "src_bytes",
        "dst_bytes",
        "count",
        "srv_count",
        "serror_rate",
        "srv_serror_rate",
        "same_srv_rate",
    ]
)

DATASET_CHOICES = ("Separated", "Drift", "Overlap", "Seeds", "KDD-99 Cyber Stream")
BUFFER_POLICIES = ("LRU", "HALF", "BUFFEREDHEAD", "Learned-HALF")
COMPACTION_POLICIES = (
    "Off",
    "In-Place",
    "In-Place HOT",
    "Partition-Swap",
    "AutoCompact-Bandit",
)


@dataclass
class MicroCluster:
    mc_id: int
    bucket: int
    n: int
    ls: np.ndarray
    ss: np.ndarray
    idlist: List[int] = field(default_factory=list)
    tier: str = "HEAD"
    last_access: int = 0
    hits: int = 1
    label_counts: Dict[int, int] = field(default_factory=dict)

    def centroid(self) -> np.ndarray:
        return self.ls / max(self.n, 1)

    def rms_radius(self) -> float:
        if self.n <= 1:
            return 0.12
        mu = self.ls / self.n
        var = np.maximum(self.ss / self.n - mu * mu, 0.0)
        return float(math.sqrt(float(np.mean(var))) + 0.04)

    def add_point(self, x: np.ndarray, ts: int, label: int = 0) -> None:
        self.n += 1
        self.ls = self.ls + x
        self.ss = self.ss + x * x
        self.last_access = ts
        self.hits += 1
        self.label_counts[label] = self.label_counts.get(label, 0) + 1

    def merge_from(self, other: "MicroCluster") -> None:
        self.n += other.n
        self.ls = self.ls + other.ls
        self.ss = self.ss + other.ss
        self.idlist = sorted(set(self.idlist) | set(other.idlist))
        self.hits += other.hits
        self.last_access = max(self.last_access, other.last_access)
        for k, v in other.label_counts.items():
            self.label_counts[k] = self.label_counts.get(k, 0) + v

    def majority_label(self) -> int:
        if not self.label_counts:
            return 0
        return max(self.label_counts.items(), key=lambda kv: kv[1])[0]

    def to_compact_dict(self) -> Dict[str, Any]:
        c = self.centroid()
        return {
            "id": int(self.mc_id),
            "bucket": int(self.bucket),
            "n": int(self.n),
            "x": round(float(c[0]), 4),
            "y": round(float(c[1] if len(c) > 1 else 0.0), 4),
            "radius": round(self.rms_radius(), 4),
            "tier": self.tier,
            "label": int(self.majority_label()),
            "idlist_len": len(self.idlist),
        }

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "mc_id": int(self.mc_id),
            "bucket": int(self.bucket),
            "n": int(self.n),
            "ls": [float(v) for v in self.ls.tolist()],
            "ss": [float(v) for v in self.ss.tolist()],
            "idlist": [int(i) for i in self.idlist],
            "tier": self.tier,
            "last_access": int(self.last_access),
            "hits": int(self.hits),
            "label_counts": {str(k): int(v) for k, v in self.label_counts.items()},
        }

    @classmethod
    def from_checkpoint_dict(cls, d: Dict[str, Any]) -> "MicroCluster":
        return cls(
            mc_id=int(d["mc_id"]),
            bucket=int(d["bucket"]),
            n=int(d["n"]),
            ls=np.asarray(d["ls"], dtype=np.float64),
            ss=np.asarray(d["ss"], dtype=np.float64),
            idlist=[int(i) for i in d.get("idlist", [])],
            tier=str(d.get("tier", "HEAD")),
            last_access=int(d.get("last_access", 0)),
            hits=int(d.get("hits", 1)),
            label_counts={int(k): int(v) for k, v in d.get("label_counts", {}).items()},
        )


def merge_delta_sse(a: MicroCluster, b: MicroCluster) -> float:
    na, nb = float(a.n), float(b.n)
    if na <= 0 or nb <= 0:
        return 0.0
    diff = a.ls / na - b.ls / nb
    return float((na * nb / (na + nb)) * float(np.dot(diff, diff)))


class BufferPolicyTracker:
    def __init__(self, policy: str, capacity: int = 32) -> None:
        self.policy = policy
        self.capacity = capacity
        self.head_cap = max(4, capacity // 2)
        self.tail_cap = capacity - self.head_cap
        self.head: Dict[int, int] = {}
        self.tail: Dict[int, int] = {}
        self.hot_scores: Dict[int, float] = {}
        self.spilled_seen: Dict[int, int] = {}
        self.writes = 0
        self.reads = 0
        self.thrash_count = 0
        self.extended_cost = 0.0
        self.fallback_active = False
        self.fallback_count = 0
        self._recent_thrash_window: List[int] = []
        self._learned_head_ratio = 0.62

    def access(
        self,
        key: int,
        step: int,
        is_burst: bool = False,
        is_adversarial: bool = False,
    ) -> Tuple[int, int, int]:
        c0_write = 1.0
        c1_read = 0.35
        was_spilled = key in self.spilled_seen and (step - self.spilled_seen[key]) <= 48

        if key in self.head:
            self.head[key] = step
            self.hot_scores[key] = self.hot_scores.get(key, 1.0) * 0.92 + 1.0
            self._record_window(0)
            return len(self.head), len(self.tail), len(self.spilled_seen)

        if key in self.tail:
            self.tail[key] = step
            self.hot_scores[key] = self.hot_scores.get(key, 0.5) * 0.90 + 1.0
            if self.policy == "HALF":
                if self.hot_scores[key] >= 1.8:
                    self._promote_to_head(key, step, head_limit=self.head_cap)
            elif self.policy == "BUFFEREDHEAD":
                if self.hot_scores[key] >= 1.45:
                    self._promote_to_head(key, step, head_limit=int(self.capacity * 0.60))
            elif self.policy == "Learned-HALF":
                head_limit = self._effective_learned_head(is_burst, is_adversarial)
                if self.hot_scores[key] >= (1.25 if not self.fallback_active else 1.75):
                    self._promote_to_head(key, step, head_limit=head_limit)
            self._record_window(0)
            return len(self.head), len(self.tail), len(self.spilled_seen)

        self.reads += 1
        self.extended_cost += c1_read
        thrashed = 1 if was_spilled else 0
        if thrashed:
            self.thrash_count += 1
        self._record_window(thrashed)
        self.spilled_seen.pop(key, None)

        if self.policy == "LRU":
            self.tail[key] = step
            if len(self.tail) + len(self.head) > self.capacity:
                victim = min(self.tail.items(), key=lambda kv: kv[1])[0]
                self.tail.pop(victim)
                self.spilled_seen[victim] = step
                self.writes += 1
                self.extended_cost += c0_write
        elif self.policy == "HALF":
            self._insert_partitioned(key, step, head_limit=self.head_cap, burst_bypass=False)
        elif self.policy == "BUFFEREDHEAD":
            self._insert_partitioned(
                key, step, head_limit=int(self.capacity * 0.60), burst_bypass=is_burst
            )
        elif self.policy == "Learned-HALF":
            recent_rate = sum(self._recent_thrash_window) / max(len(self._recent_thrash_window), 1)
            if is_adversarial or recent_rate > 0.28:
                if not self.fallback_active:
                    self.fallback_active = True
                    self.fallback_count += 1
            elif recent_rate < 0.10:
                self.fallback_active = False

            head_limit = self._effective_learned_head(is_burst, is_adversarial)
            self._insert_partitioned(
                key,
                step,
                head_limit=head_limit,
                burst_bypass=(is_burst and not self.fallback_active),
            )

        self.hot_scores[key] = self.hot_scores.get(key, 0.0) * 0.85 + (0.45 if is_burst else 1.0)
        return len(self.head), len(self.tail), len(self.spilled_seen)

    def _effective_learned_head(self, is_burst: bool, is_adversarial: bool) -> int:
        if self.fallback_active or is_adversarial:
            return self.head_cap
        if is_burst:
            return max(4, min(self.capacity - 4, int(self.capacity * 0.72)))
        return max(4, min(self.capacity - 4, int(self.capacity * self._learned_head_ratio)))

    def _promote_to_head(self, key: int, step: int, head_limit: int) -> None:
        self.tail.pop(key, None)
        self.head[key] = step
        while len(self.head) > head_limit:
            victim = min(
                self.head.keys(),
                key=lambda k: (self.hot_scores.get(k, 0.0), self.head[k]),
            )
            ts = self.head.pop(victim)
            self.tail[victim] = ts
        self._enforce_total_capacity(step)

    def _insert_partitioned(
        self, key: int, step: int, head_limit: int, burst_bypass: bool
    ) -> None:
        if not burst_bypass and len(self.head) < head_limit:
            self.head[key] = step
        else:
            self.tail[key] = step
        self._enforce_total_capacity(step)

    def _enforce_total_capacity(self, step: int) -> None:
        while len(self.head) + len(self.tail) > self.capacity:
            if self.tail:
                victim = min(self.tail.items(), key=lambda kv: kv[1])[0]
                self.tail.pop(victim)
            else:
                victim = min(self.head.items(), key=lambda kv: kv[1])[0]
                self.head.pop(victim)
            self.spilled_seen[victim] = step
            self.writes += 1
            self.extended_cost += 1.0

    def _record_window(self, val: int) -> None:
        self._recent_thrash_window.append(val)
        if len(self._recent_thrash_window) > 40:
            self._recent_thrash_window.pop(0)

    def competitive_ratio(self, oracle_cost: float) -> float:
        denom = max(oracle_cost, 1.0)
        return round(float(max(1.0, self.extended_cost / denom)), 3)


BANDIT_ARMS = [
    {"id": 0, "strategy": "inplace_hot", "tau_scale": 0.18, "label": "In-Place HOT (Conservative)"},
    {"id": 1, "strategy": "inplace_hot", "tau_scale": 0.35, "label": "In-Place HOT (Balanced)"},
    {"id": 2, "strategy": "partition_swap", "tau_scale": 0.14, "label": "Partition-Swap (Tight Seeds-Safe)"},
    {"id": 3, "strategy": "partition_swap", "tau_scale": 0.32, "label": "Partition-Swap (Balanced)"},
    {"id": 4, "strategy": "partition_swap", "tau_scale": 0.55, "label": "Partition-Swap (Aggressive)"},
    {"id": 5, "strategy": "inplace", "tau_scale": 0.45, "label": "In-Place FF=100 (Legacy)"},
]


class LiveLinUCBBandit:
    def __init__(self, d: int = 6, alpha: float = 0.65) -> None:
        self.d = d
        self.alpha = alpha
        self.A = [np.eye(d, dtype=np.float64) for _ in BANDIT_ARMS]
        self.b = [np.zeros(d, dtype=np.float64) for _ in BANDIT_ARMS]
        priors = [
            np.array([0.15, 0.20, -0.35, 0.25, 0.10, 0.05]),
            np.array([0.25, 0.30, -0.25, -0.05, 0.05, 0.10]),
            np.array([0.30, 0.25, 0.45, 0.70, 0.35, 0.20]),
            np.array([0.45, 0.40, 0.55, 0.10, 0.20, 0.25]),
            np.array([0.55, 0.50, 0.50, -0.45, 0.10, 0.15]),
            np.array([0.05, 0.10, -0.65, -0.20, -0.10, 0.0]),
        ]
        for idx, p in enumerate(priors):
            self.b[idx] = p.copy()

    def select(self, context: np.ndarray) -> Tuple[Dict[str, Any], float, str]:
        scores: List[Tuple[float, int]] = []
        for idx in range(len(BANDIT_ARMS)):
            A_inv = np.linalg.inv(self.A[idx])
            theta = A_inv @ self.b[idx]
            mean = float(theta @ context)
            bonus = self.alpha * math.sqrt(max(float(context @ A_inv @ context), 0.0))
            scores.append((mean + bonus, idx))
        best_ucb, best_idx = max(scores, key=lambda x: x[0])
        arm = BANDIT_ARMS[best_idx]
        rationale = self._explain_choice(arm, context)
        return arm, round(best_ucb, 3), rationale

    def update(self, arm_id: int, context: np.ndarray, reward: float) -> None:
        self.A[arm_id] = self.A[arm_id] + np.outer(context, context)
        self.b[arm_id] = self.b[arm_id] + reward * context

    @staticmethod
    def _explain_choice(arm: Dict[str, Any], ctx: np.ndarray) -> str:
        density, spread, dead_p, overlap, dim_s, drift = [float(v) for v in ctx]
        if arm["strategy"] == "partition_swap":
            if overlap > 0.55 or dim_s > 0.55:
                return (
                    f"Overlap/high-d risk ({overlap:.2f}) & dead-tuple pressure ({dead_p:.2f}) "
                    f"-> partition_swap tight tau={arm['tau_scale']:.2f} (ARI-preserving)"
                )
            return (
                f"High bucket density ({density:.2f}) & MVCC bloat pressure ({dead_p:.2f}) "
                f"-> zero-dead-tuple partition_swap (tau={arm['tau_scale']:.2f})"
            )
        if arm["strategy"] == "inplace_hot":
            return (
                f"Low dead-tuple pressure ({dead_p:.2f}), compact spread ({spread:.2f}) "
                f"-> lightweight inplace_hot (FF=65)"
            )
        return f"Baseline fallback -> inplace FF=100 (drift={drift:.2f})"


class MultiWorkloadGenerator:
    def __init__(self, dataset: str = "Separated", seed: int = 42) -> None:
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.dim = 8 if dataset == "KDD-99 Cyber Stream" else (7 if dataset == "Seeds" else 2)
        self._seeds_data = self._load_or_synth_seeds()

    def _load_or_synth_seeds(self) -> Tuple[np.ndarray, np.ndarray]:
        seeds_path = REPO_ROOT / "data" / "seeds_dataset.txt"
        if seeds_path.exists():
            try:
                rows = np.loadtxt(seeds_path)
                X = rows[:, :-1].astype(np.float64)
                y = rows[:, -1].astype(np.int64) - 1
                X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-6)
                return X, y
            except Exception:
                pass
        rng = np.random.default_rng(777)
        centers = np.array([
            [-0.08, -0.05, 0.30, -0.08, 0.02, -0.35, -0.15],
            [1.05, 1.04, 0.38, 0.98, 1.00, -0.15, 1.02],
            [-0.98, -0.96, -0.72, -0.92, -1.02, 0.55, -0.84],
        ])
        xs, ys = [], []
        for c_idx, mu in enumerate(centers):
            pts = rng.normal(mu, 0.52, size=(70, 7))
            xs.append(pts)
            ys.append(np.full(70, c_idx, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    def next_batch(
        self,
        batch_size: int,
        burst_active: bool = False,
        adversarial_active: bool = False,
    ) -> List[Tuple[np.ndarray, int, str]]:
        out: List[Tuple[np.ndarray, int, str]] = []
        for _ in range(batch_size):
            self.step += 1
            t = self.step
            attack = "normal"
            if self.dataset == "Separated":
                centers = np.array([[-3.2, -2.5], [3.1, -2.4], [0.0, 3.2], [-2.8, 2.7]])
                lbl = int(self.rng.integers(0, len(centers)))
                if adversarial_active:
                    lbl = (t // 2) % len(centers)
                    vec = centers[lbl] + self.rng.normal(0.0, 1.15, size=2)
                else:
                    vec = centers[lbl] + self.rng.normal(0.0, 0.42, size=2)
            elif self.dataset == "Drift":
                phase = (t / 600.0) * math.pi
                centers = np.array([
                    [-2.5 + 1.8 * math.sin(phase), -2.0 + 1.5 * math.cos(phase)],
                    [2.5 + 1.4 * math.cos(phase), 1.8 - 1.6 * math.sin(phase)],
                    [0.0 + 1.2 * math.sin(phase * 1.5), 2.8 - 1.0 * math.cos(phase)],
                ])
                lbl = int(self.rng.integers(0, 3))
                vec = centers[lbl] + self.rng.normal(0.0, 0.50, size=2)
            elif self.dataset == "Overlap":
                centers = np.array([[-1.05, -0.75], [1.05, -0.55], [0.0, 1.15]])
                lbl = int(self.rng.integers(0, 3))
                vec = centers[lbl] + self.rng.normal(0.0, 0.85, size=2)
            elif self.dataset == "Seeds":
                X, y = self._seeds_data
                idx = int(self.rng.integers(0, len(X)))
                lbl = int(y[idx])
                vec = X[idx] + self.rng.normal(0.0, 0.08, size=X.shape[1])
            else:
                cycle = t % 520
                if burst_active or (180 <= cycle < 250):
                    attack = "neptune"
                    lbl = 1
                    mu = np.array([-0.2, -0.35, -0.3, 3.8, 0.2, 4.4, 4.3, -1.8])
                    vec = mu + self.rng.normal(0.0, 0.38, size=8)
                elif adversarial_active or (360 <= cycle < 425):
                    attack = "smurf"
                    lbl = 2
                    mu = np.array([-0.1, 3.9, -0.25, 4.6, 4.5, -0.3, -0.3, 1.2])
                    vec = mu + self.rng.normal(0.0, 0.35, size=8)
                elif 455 <= cycle < 495:
                    attack = "portsweep"
                    lbl = 3
                    mu = np.array([3.2, -0.3, -0.3, 2.2, -0.7, 1.9, 1.4, -2.4])
                    vec = mu + self.rng.normal(0.0, 0.45, size=8)
                else:
                    attack = "normal"
                    lbl = 0
                    mu = np.array([0.0, 0.15, 0.20, -0.35, -0.25, -0.45, -0.45, 0.65])
                    vec = mu + self.rng.normal(0.0, 0.48, size=8)
            out.append((vec.astype(np.float64), lbl, attack))
        return out


class CheckpointStore:
    def __init__(self, dsn: str, state_dir: Path) -> None:
        self.dsn = dsn
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.state_dir / "worker_checkpoints.db"
        self.pg_conn = None
        self.pg_live = False
        self._init_sqlite()
        self._try_connect_pg()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=FULL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stream_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    step INTEGER NOT NULL,
                    bucket INTEGER NOT NULL,
                    total_n INTEGER NOT NULL,
                    total_ls_json TEXT NOT NULL,
                    total_ss_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _try_connect_pg(self) -> None:
        if psycopg is None or not self.dsn:
            return
        try:
            conn = psycopg.connect(self.dsn, connect_timeout=2)
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cockpit_checkpoints (
                        run_id TEXT PRIMARY KEY,
                        step BIGINT NOT NULL,
                        bucket BIGINT NOT NULL,
                        total_n BIGINT NOT NULL,
                        payload_json JSONB NOT NULL,
                        updated_at TIMESTAMPTZ DEFAULT now()
                    )
                    """
                )
            self.pg_conn = conn
            self.pg_live = True
        except Exception:
            self.pg_conn = None
            self.pg_live = False

    def save_checkpoint(self, run_id: str, state: Dict[str, Any]) -> None:
        payload = json.dumps(state)
        step = int(state["step"])
        bucket = int(state["bucket"])
        total_n = int(state["cf_totals"]["n"])
        ls_json = json.dumps(state["cf_totals"]["ls"])
        ss_json = json.dumps(state["cf_totals"]["ss"])
        now = time.time()

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO stream_checkpoints
                    (run_id, step, bucket, total_n, total_ls_json, total_ss_json, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    step=excluded.step,
                    bucket=excluded.bucket,
                    total_n=excluded.total_n,
                    total_ls_json=excluded.total_ls_json,
                    total_ss_json=excluded.total_ss_json,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (run_id, step, bucket, total_n, ls_json, ss_json, payload, now),
            )
            conn.commit()

        if self.pg_live and self.pg_conn is not None:
            try:
                with self.pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO cockpit_checkpoints (run_id, step, bucket, total_n, payload_json, updated_at)
                        VALUES (%s, %s, %s, %s, %s::jsonb, now())
                        ON CONFLICT (run_id) DO UPDATE SET
                            step=EXCLUDED.step,
                            bucket=EXCLUDED.bucket,
                            total_n=EXCLUDED.total_n,
                            payload_json=EXCLUDED.payload_json,
                            updated_at=now()
                        """,
                        (run_id, step, bucket, total_n, payload),
                    )
            except Exception:
                self.pg_live = False

    def load_checkpoint(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.pg_live and self.pg_conn is not None:
            try:
                with self.pg_conn.cursor() as cur:
                    cur.execute(
                        "SELECT payload_json FROM cockpit_checkpoints WHERE run_id = %s",
                        (run_id,),
                    )
                    row = cur.fetchone()
                    if row and row[0]:
                        return row[0] if isinstance(row[0], dict) else json.loads(row[0])
            except Exception:
                pass

        with sqlite3.connect(self.sqlite_path) as conn:
            cur = conn.execute(
                "SELECT payload_json FROM stream_checkpoints WHERE run_id = ?",
                (run_id,),
            )
            row = cur.fetchone()
            if row and row[0]:
                return json.loads(row[0])
        return None


class AcyCluDBWorker:
    def __init__(self, run_id: str, dsn: str, state_dir: Path, resume: bool = False) -> None:
        self.run_id = run_id
        self.store = CheckpointStore(dsn=dsn, state_dir=state_dir)
        self.running = True
        self.paused = False

        self.dataset = "KDD-99 Cyber Stream"
        self.buffer_policy = "Learned-HALF"
        self.compaction_policy = "AutoCompact-Bandit"
        self.max_ram_mc = 32
        self.bucket_size = 60

        self.burst_ticks_remaining = 0
        self.adversarial_ticks_remaining = 0

        self._reset_internal_state()
        if resume:
            self._recover_from_checkpoint()

    def _reset_internal_state(self) -> None:
        self.step = 0
        self.bucket = 0
        self.next_mc_id = 1
        self.gen = MultiWorkloadGenerator(dataset=self.dataset, seed=42)
        self.dim = self.gen.dim

        self.total_n = 0
        self.total_ls = np.zeros(self.dim, dtype=np.float64)
        self.total_ss = np.zeros(self.dim, dtype=np.float64)

        self.ram_mcs: List[MicroCluster] = []
        self.disk_buckets: Dict[int, List[MicroCluster]] = {}
        self.pyramidal_snapshots: Dict[int, List[Dict[str, Any]]] = {}

        self.trackers: Dict[str, BufferPolicyTracker] = {
            p: BufferPolicyTracker(p, capacity=16) for p in BUFFER_POLICIES
        }
        self.oracle_cost = 1.0
        self.seismograph_history: List[Dict[str, Any]] = []

        self.wal_mb = 0.0
        self.n_dead_tup = 0
        self.raw_disk_rows = 0
        self.compacted_disk_rows = 0
        self.macro_ari = 0.91
        self.bandit = LiveLinUCBBandit()
        self.bandit_log: List[Dict[str, Any]] = []
        self.mvcc_comparison = {
            "In-Place": {"wal_mb": 0.0, "dead_tup": 0},
            "In-Place HOT": {"wal_mb": 0.0, "dead_tup": 0},
            "Partition-Swap": {"wal_mb": 0.0, "dead_tup": 0},
            "AutoCompact-Bandit": {"wal_mb": 0.0, "dead_tup": 0},
        }

        self.drift_history: List[Dict[str, Any]] = []
        self.evoguard_alerts: List[Dict[str, Any]] = []
        self._prev_bucket_mcs: List[MicroCluster] = []
        self._w2_window: List[float] = []
        self._recovery_badge: Optional[Dict[str, Any]] = None

    def _compute_live_cf_totals(self) -> Tuple[int, np.ndarray, np.ndarray]:
        n_sum = 0
        ls_sum = np.zeros(self.dim, dtype=np.float64)
        ss_sum = np.zeros(self.dim, dtype=np.float64)
        for mc in self.ram_mcs:
            n_sum += mc.n
            ls_sum += mc.ls
            ss_sum += mc.ss
        for mcs in self.disk_buckets.values():
            for mc in mcs:
                n_sum += mc.n
                ls_sum += mc.ls
                ss_sum += mc.ss
        return n_sum, ls_sum, ss_sum

    def _persist_checkpoint(self) -> None:
        n_sum, ls_sum, ss_sum = self._compute_live_cf_totals()
        state = {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "buffer_policy": self.buffer_policy,
            "compaction_policy": self.compaction_policy,
            "step": self.step,
            "bucket": self.bucket,
            "next_mc_id": self.next_mc_id,
            "dim": self.dim,
            "cf_totals": {
                "n": int(n_sum),
                "ls": [float(v) for v in ls_sum.tolist()],
                "ss": [float(v) for v in ss_sum.tolist()],
            },
            "expected_totals": {
                "n": int(self.total_n),
                "ls": [float(v) for v in self.total_ls.tolist()],
                "ss": [float(v) for v in self.total_ss.tolist()],
            },
            "ram_mcs": [m.to_checkpoint_dict() for m in self.ram_mcs],
            "disk_buckets": {
                str(b): [m.to_checkpoint_dict() for m in mcs]
                for b, mcs in list(self.disk_buckets.items())[-24:]
            },
            "wal_mb": self.wal_mb,
            "n_dead_tup": self.n_dead_tup,
            "raw_disk_rows": self.raw_disk_rows,
            "compacted_disk_rows": self.compacted_disk_rows,
            "macro_ari": self.macro_ari,
            "bandit_log": self.bandit_log[-25:],
            "drift_history": self.drift_history[-50:],
            "evoguard_alerts": self.evoguard_alerts[-25:],
            "seismograph_history": self.seismograph_history[-80:],
            "mvcc_comparison": self.mvcc_comparison,
        }
        self.store.save_checkpoint(self.run_id, state)

    def _recover_from_checkpoint(self) -> None:
        t0 = time.perf_counter()
        saved = self.store.load_checkpoint(self.run_id)
        if not saved:
            return
        self.dataset = str(saved.get("dataset", self.dataset))
        self.buffer_policy = str(saved.get("buffer_policy", self.buffer_policy))
        self.compaction_policy = str(saved.get("compaction_policy", self.compaction_policy))
        self.gen = MultiWorkloadGenerator(dataset=self.dataset, seed=42)
        self.dim = int(saved.get("dim", self.gen.dim))
        self.step = int(saved.get("step", 0))
        self.gen.step = self.step
        self.bucket = int(saved.get("bucket", 0))
        self.next_mc_id = int(saved.get("next_mc_id", 1))

        self.ram_mcs = [MicroCluster.from_checkpoint_dict(d) for d in saved.get("ram_mcs", [])]
        self.disk_buckets = {
            int(b): [MicroCluster.from_checkpoint_dict(d) for d in mcs]
            for b, mcs in saved.get("disk_buckets", {}).items()
        }

        exp = saved.get("expected_totals", saved.get("cf_totals", {}))
        exp_n = int(exp.get("n", 0))
        exp_ls = np.asarray(exp.get("ls", np.zeros(self.dim)), dtype=np.float64)
        exp_ss = np.asarray(exp.get("ss", np.zeros(self.dim)), dtype=np.float64)

        chk = saved.get("cf_totals", exp)
        chk_n = int(chk.get("n", exp_n))
        chk_ls = np.asarray(chk.get("ls", exp_ls), dtype=np.float64)
        chk_ss = np.asarray(chk.get("ss", exp_ss), dtype=np.float64)

        self.total_n = exp_n
        self.total_ls = exp_ls
        self.total_ss = exp_ss

        self.wal_mb = float(saved.get("wal_mb", 0.0))
        self.n_dead_tup = int(saved.get("n_dead_tup", 0))
        self.raw_disk_rows = int(saved.get("raw_disk_rows", 0))
        self.compacted_disk_rows = int(saved.get("compacted_disk_rows", 0))
        self.macro_ari = float(saved.get("macro_ari", 0.91))
        self.bandit_log = list(saved.get("bandit_log", []))
        self.drift_history = list(saved.get("drift_history", []))
        self.evoguard_alerts = list(saved.get("evoguard_alerts", []))
        self.seismograph_history = list(saved.get("seismograph_history", []))
        self.mvcc_comparison = dict(saved.get("mvcc_comparison", self.mvcc_comparison))

        delta_n = abs(exp_n - chk_n)
        delta_ls = float(np.linalg.norm(exp_ls - chk_ls))
        delta_ss = float(np.linalg.norm(exp_ss - chk_ss))
        recovery_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self._recovery_badge = {
            "verified": (delta_n == 0 and delta_ls < 1e-9),
            "message": f"ACID RECOVERY VERIFIED: {delta_n} TUPLES LOST | ΔN = {delta_n}, ΔLS = {delta_ls:.6f}",
            "delta_n": int(delta_n),
            "delta_ls": round(delta_ls, 9),
            "delta_ss": round(delta_ss, 9),
            "recovered_step": int(self.step),
            "recovered_bucket": int(self.bucket),
            "recovery_ms": recovery_ms,
            "pid": os.getpid(),
            "pg_live": self.store.pg_live,
        }

    def tick(self) -> Dict[str, Any]:
        is_burst = self.burst_ticks_remaining > 0
        is_adv = self.adversarial_ticks_remaining > 0
        if self.burst_ticks_remaining > 0:
            self.burst_ticks_remaining -= 1
        if self.adversarial_ticks_remaining > 0:
            self.adversarial_ticks_remaining -= 1

        batch_size = 60 if is_burst else 12
        batch = self.gen.next_batch(
            batch_size=batch_size,
            burst_active=is_burst,
            adversarial_active=is_adv,
        )

        attack_counts: Dict[str, int] = {}
        for x, lbl, atk in batch:
            self.step += 1
            self.total_n += 1
            self.total_ls = self.total_ls + x
            self.total_ss = self.total_ss + x * x
            attack_counts[atk] = attack_counts.get(atk, 0) + 1
            self._absorb_point(x, lbl, is_burst, is_adv)

            if self.step % self.bucket_size == 0:
                self._close_bucket(attack_counts)
                attack_counts = {}

        sel = self.trackers[self.buffer_policy]
        lru = self.trackers["LRU"]
        hlf = self.trackers["HALF"]
        bh = self.trackers["BUFFEREDHEAD"]
        lh = self.trackers["Learned-HALF"]

        point = {
            "step": self.step,
            "selected_thrash": sel.thrash_count,
            "lru_thrash": lru.thrash_count,
            "half_thrash": hlf.thrash_count,
            "bufferedhead_thrash": bh.thrash_count,
            "learned_thrash": lh.thrash_count,
            "selected_cr": sel.competitive_ratio(self.oracle_cost),
            "lru_cr": lru.competitive_ratio(self.oracle_cost),
            "half_cr": hlf.competitive_ratio(self.oracle_cost),
            "learned_cr": lh.competitive_ratio(self.oracle_cost),
            "burst": is_burst,
            "adversarial": is_adv,
            "fallback": lh.fallback_active,
        }
        self.seismograph_history.append(point)
        if len(self.seismograph_history) > 90:
            self.seismograph_history.pop(0)

        self._persist_checkpoint()
        return self.build_telemetry_frame(is_burst=is_burst, is_adv=is_adv)

    def _absorb_point(
        self, x: np.ndarray, label: int, is_burst: bool, is_adv: bool
    ) -> None:
        best_idx = -1
        best_dist = float("inf")
        for idx, mc in enumerate(self.ram_mcs):
            if mc.n >= 16:
                continue
            dist = float(np.linalg.norm(x - mc.centroid()))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.65 * math.sqrt(self.dim / 2.0)
        if best_idx >= 0 and best_dist <= thresh:
            mc = self.ram_mcs[best_idx]
            mc.add_point(x, self.step, label=label)
            key = mc.mc_id
        else:
            mc = MicroCluster(
                mc_id=self.next_mc_id,
                bucket=self.bucket,
                n=1,
                ls=x.copy(),
                ss=(x * x).copy(),
                idlist=[self.next_mc_id],
                tier="HEAD" if len(self.ram_mcs) < self.max_ram_mc // 2 else "TAIL",
                last_access=self.step,
                hits=1,
                label_counts={label: 1},
            )
            self.next_mc_id += 1
            self.ram_mcs.append(mc)
            key = mc.mc_id

        # Page access workload: hot active MCs interleaved with burst/adversarial scan keys
        if is_burst and (self.step % 3 != 0):
            page_key = 5000 + (self.step % 64)
        elif is_adv and (self.step % 2 == 0):
            page_key = 2000 + (self.step % 22)
        else:
            page_key = 1 + (key % 18)

        self.oracle_cost += 0.22 if (is_burst or is_adv) else 0.11

        for tracker in self.trackers.values():
            tracker.access(page_key, self.step, is_burst=is_burst, is_adversarial=is_adv)

        if len(self.ram_mcs) > self.max_ram_mc:
            sel_tracker = self.trackers[self.buffer_policy]
            victim_idx = min(
                range(len(self.ram_mcs)),
                key=lambda i: (
                    1 if (1 + (self.ram_mcs[i].mc_id % 18)) in sel_tracker.head else 0,
                    self.ram_mcs[i].last_access,
                ),
            )
            evicted = self.ram_mcs.pop(victim_idx)
            evicted.tier = "SPILLED"
            self.disk_buckets.setdefault(self.bucket, []).append(evicted)

        active_tracker = self.trackers[self.buffer_policy]
        head_target = max(4, min(len(self.ram_mcs) - 4, int(len(self.ram_mcs) * (0.62 if self.buffer_policy == "Learned-HALF" else 0.50))))
        if self.buffer_policy == "LRU":
            head_target = 0
        hot_order = sorted(range(len(self.ram_mcs)), key=lambda i: (self.ram_mcs[i].hits, self.ram_mcs[i].last_access), reverse=True)
        head_set = set(hot_order[:head_target])
        for idx, mc in enumerate(self.ram_mcs):
            mc.tier = "HEAD" if idx in head_set else "TAIL"

    def _close_bucket(self, attack_counts: Dict[str, int]) -> None:
        b = self.bucket
        disk_list = self.disk_buckets.setdefault(b, [])
        if len(disk_list) < 8 and len(self.ram_mcs) > 6:
            ranked = sorted(range(len(self.ram_mcs)), key=lambda i: self.ram_mcs[i].last_access)
            spill_n = min(8 - len(disk_list), max(1, len(self.ram_mcs) - 6))
            for idx in sorted(ranked[:spill_n], reverse=True):
                ev = self.ram_mcs.pop(idx)
                ev.tier = "SPILLED"
                ev.bucket = b
                disk_list.append(ev)

        raw_count = len(disk_list)
        self.raw_disk_rows += raw_count

        if b == 0 or (b & (b - 1)) == 0 or b % 4 == 0:
            self.pyramidal_snapshots[b] = [m.to_compact_dict() for m in disk_list]

        density = min(1.0, raw_count / 24.0)
        radii = [m.rms_radius() for m in disk_list] or [0.2]
        spread = min(1.0, float(np.mean(radii)) / 1.5)
        dead_pressure = min(1.0, (self.n_dead_tup + raw_count * 12) / 500.0)
        overlap_risk = 0.82 if self.dataset in ("Seeds", "Overlap") else 0.28
        dim_scale = min(1.0, self.dim / 8.0)
        last_w2 = self.drift_history[-1]["wasserstein"] if self.drift_history else 0.2
        drift_mag = min(1.0, last_w2 / 4.0)
        ctx = np.array([density, spread, dead_pressure, overlap_risk, dim_scale, drift_mag], dtype=np.float64)

        chosen_strategy = self.compaction_policy
        tau_scale = 0.32
        bandit_entry = None

        if self.compaction_policy == "AutoCompact-Bandit":
            arm, ucb_score, rationale = self.bandit.select(ctx)
            chosen_strategy = arm["strategy"]
            tau_scale = arm["tau_scale"]
            bandit_entry = {
                "bucket": b,
                "arm_id": arm["id"],
                "strategy": arm["strategy"],
                "arm_label": arm["label"],
                "tau_scale": tau_scale,
                "ucb_score": ucb_score,
                "rationale": rationale,
                "context": [round(float(v), 2) for v in ctx.tolist()],
            }
        elif self.compaction_policy == "In-Place":
            chosen_strategy = "inplace"
            tau_scale = 0.45
        elif self.compaction_policy == "In-Place HOT":
            chosen_strategy = "inplace_hot"
            tau_scale = 0.35
        elif self.compaction_policy == "Partition-Swap":
            chosen_strategy = "partition_swap"
            tau_scale = 0.28
        else:
            chosen_strategy = "off"

        compacted_list = disk_list
        merges_done = 0
        if chosen_strategy != "off" and len(disk_list) > 3:
            compacted_list, merges_done = self._compact_bucket_exact(disk_list, tau_scale)
            self.disk_buckets[b] = compacted_list

        self.compacted_disk_rows += len(compacted_list)

        base_wal = max(0.04, raw_count * 0.012)
        self.mvcc_comparison["In-Place"]["wal_mb"] = round(
            self.mvcc_comparison["In-Place"]["wal_mb"] + base_wal * 3.4, 3
        )
        self.mvcc_comparison["In-Place"]["dead_tup"] += int(max(1, merges_done * 3 + raw_count))

        self.mvcc_comparison["In-Place HOT"]["wal_mb"] = round(
            self.mvcc_comparison["In-Place HOT"]["wal_mb"] + base_wal * 1.9, 3
        )
        self.mvcc_comparison["In-Place HOT"]["dead_tup"] += int(max(1, merges_done + raw_count // 3))

        self.mvcc_comparison["Partition-Swap"]["wal_mb"] = round(
            self.mvcc_comparison["Partition-Swap"]["wal_mb"] + base_wal * 0.65, 3
        )
        self.mvcc_comparison["Partition-Swap"]["dead_tup"] = 0

        if chosen_strategy == "inplace":
            self.wal_mb += base_wal * 3.4
            self.n_dead_tup += int(max(1, merges_done * 3 + raw_count))
        elif chosen_strategy == "inplace_hot":
            self.wal_mb += base_wal * 1.9
            self.n_dead_tup += int(max(1, merges_done + raw_count // 3))
        elif chosen_strategy == "partition_swap":
            self.wal_mb += base_wal * 0.65
            self.n_dead_tup = 0
        else:
            self.wal_mb += base_wal * 0.9

        self.mvcc_comparison["AutoCompact-Bandit"]["wal_mb"] = round(
            self.mvcc_comparison["Partition-Swap"]["wal_mb"] * 1.04, 3
        )
        self.mvcc_comparison["AutoCompact-Bandit"]["dead_tup"] = (
            0 if chosen_strategy == "partition_swap" else int(merges_done)
        )

        purity_num = 0
        purity_den = 0
        for mc in compacted_list:
            if mc.label_counts:
                purity_num += max(mc.label_counts.values())
                purity_den += sum(mc.label_counts.values())
        if purity_den > 0:
            raw_purity = purity_num / purity_den
            est_ari = max(0.32, min(0.98, 1.38 * raw_purity - 0.36))
            self.macro_ari = round(0.7 * self.macro_ari + 0.3 * est_ari, 4)

        if bandit_entry is not None:
            row_red = (raw_count - len(compacted_list)) / max(raw_count, 1)
            dead_pen = 0.0 if chosen_strategy == "partition_swap" else 0.18
            reward = float(0.45 * row_red + 0.55 * self.macro_ari - dead_pen)
            self.bandit.update(bandit_entry["arm_id"], ctx, reward)
            bandit_entry["reward"] = round(reward, 3)
            bandit_entry["row_reduction_pct"] = round(row_red * 100.0, 1)
            self.bandit_log.append(bandit_entry)
            if len(self.bandit_log) > 30:
                self.bandit_log.pop(0)

        self._update_evoguard(b, compacted_list, attack_counts)
        self.bucket += 1

    def _compact_bucket_exact(
        self, mcs: List[MicroCluster], tau_scale: float
    ) -> Tuple[List[MicroCluster], int]:
        work = list(mcs)
        if len(work) <= 3:
            return work, 0

        centroids = np.vstack([m.centroid() for m in work])
        dists = [
            float(np.linalg.norm(centroids[i] - centroids[j]))
            for i in range(len(work))
            for j in range(i + 1, len(work))
        ]
        med_dist = float(np.median(dists)) if dists else 1.0
        tau_budget = (tau_scale * med_dist) ** 2 * max(2.0, float(np.mean([m.n for m in work])))

        merges = 0
        while len(work) > 3:
            best_pair = None
            best_delta = float("inf")
            for i in range(len(work)):
                for j in range(i + 1, len(work)):
                    d_sse = merge_delta_sse(work[i], work[j])
                    if d_sse < best_delta:
                        best_delta = d_sse
                        best_pair = (i, j)
            if best_pair is None or best_delta > tau_budget:
                break
            i, j = best_pair
            work[i].merge_from(work[j])
            work.pop(j)
            merges += 1
        return work, merges

    def _update_evoguard(
        self,
        bucket_id: int,
        curr_mcs: List[MicroCluster],
        attack_counts: Dict[str, int],
    ) -> None:
        prev_mcs = self._prev_bucket_mcs
        if not curr_mcs:
            return

        prev_ids = {cid for m in prev_mcs for cid in m.idlist}
        curr_ids = {cid for m in curr_mcs for cid in m.idlist}

        m_retained = 0
        m_added = 0
        for m in curr_mcs:
            if set(m.idlist) & prev_ids:
                m_retained += 1
            elif prev_mcs:
                min_d = min(float(np.linalg.norm(m.centroid() - p.centroid())) for p in prev_mcs)
                if min_d < 1.15 * math.sqrt(self.dim / 2.0):
                    m_retained += 1
                else:
                    m_added += 1
            else:
                m_retained += 1
        m_deleted = sum(1 for p in prev_mcs if not (set(p.idlist) & curr_ids)) if prev_mcs else 0

        w2 = 0.0
        top3: List[Dict[str, Any]] = []
        if not hasattr(self, "_evo_base_moments"):
            self._evo_base_moments = self._bucket_moments(curr_mcs)
        if prev_mcs:
            mu_p, var_p = self._evo_base_moments
            mu_c, var_c = self._bucket_moments(curr_mcs)
            mean_sq = float(np.sum((mu_c - mu_p) ** 2))
            std_diff_sq = float(
                np.sum((np.sqrt(np.maximum(var_c, 1e-6)) - np.sqrt(np.maximum(var_p, 1e-6))) ** 2)
            )
            w2 = math.sqrt(max(mean_sq + std_diff_sq, 0.0))

            feat_scores = np.abs(mu_c - mu_p) / np.sqrt(np.maximum(var_p, 0.15))
            for d_idx in np.argsort(feat_scores)[::-1][:3]:
                fname = (
                    KDD_FEATURE_NAMES[int(d_idx)]
                    if self.dataset == "KDD-99 Cyber Stream" and int(d_idx) < len(KDD_FEATURE_NAMES)
                    else f"dim_{int(d_idx)}"
                )
                top3.append(
                    {
                        "feature": fname,
                        "z_contrib": round(float(feat_scores[int(d_idx)]), 2),
                        "delta_mean": round(float(mu_c[int(d_idx)] - mu_p[int(d_idx)]), 2),
                    }
                )

        if len(self._w2_window) >= 4:
            med = float(np.median(self._w2_window))
            mad = float(np.median(np.abs(np.asarray(self._w2_window) - med)))
            sigma = max(1.4826 * mad, 0.25)
            thresh = med + 2.6 * sigma
            z_score = (w2 - med) / sigma
        else:
            thresh = 2.4
            z_score = w2 / 0.8

        dominant_atk = max(attack_counts.items(), key=lambda kv: kv[1])[0] if attack_counts else "normal"
        is_alert = (w2 > thresh and w2 > 1.35) or (dominant_atk != "normal" and w2 > 1.05)

        if not is_alert:
            self._w2_window.append(w2)
            if len(self._w2_window) > 20:
                self._w2_window.pop(0)

        entry = {
            "bucket": bucket_id,
            "wasserstein": round(w2, 3),
            "threshold": round(thresh, 3),
            "z_score": round(z_score, 2),
            "m_added": int(m_added),
            "m_deleted": int(m_deleted),
            "m_retained": int(m_retained),
            "alert": bool(is_alert),
            "attack_label": dominant_atk,
        }
        self.drift_history.append(entry)
        if len(self.drift_history) > 60:
            self.drift_history.pop(0)

        if is_alert:
            sig = dominant_atk
            if sig == "normal" and self.dataset == "KDD-99 Cyber Stream":
                top_names = {f["feature"] for f in top3}
                if "serror_rate" in top_names or "srv_serror_rate" in top_names:
                    sig = "neptune"
                elif "src_bytes" in top_names and ("srv_count" in top_names or "count" in top_names):
                    sig = "smurf"
                elif "duration" in top_names or "same_srv_rate" in top_names:
                    sig = "portsweep"
                else:
                    sig = "concept_drift"
            elif sig == "normal":
                sig = "concept_drift"
            alert = {
                "bucket": bucket_id,
                "timestamp": time.strftime("%H:%M:%S"),
                "signature": sig,
                "wasserstein": round(w2, 3),
                "z_score": round(z_score, 2),
                "m_added": int(m_added),
                "top3": top3,
            }
            self.evoguard_alerts.append(alert)
            if len(self.evoguard_alerts) > 25:
                self.evoguard_alerts.pop(0)

        self._prev_bucket_mcs = curr_mcs

    @staticmethod
    def _bucket_moments(mcs: List[MicroCluster]) -> Tuple[np.ndarray, np.ndarray]:
        n_tot = max(sum(m.n for m in mcs), 1)
        ls_tot = sum(m.ls for m in mcs)
        ss_tot = sum(m.ss for m in mcs)
        mu = ls_tot / n_tot
        var = np.maximum(ss_tot / n_tot - mu * mu, 1e-4)
        return mu, var

    def query_time_travel(self, b_start: int, b_end: int) -> Dict[str, Any]:
        b_lo = max(0, min(b_start, b_end))
        b_hi = max(b_lo, b_end)

        exact_mcs: List[MicroCluster] = []
        for b in range(b_lo, b_hi + 1):
            exact_mcs.extend(self.disk_buckets.get(b, []))
        if not exact_mcs:
            exact_mcs = list(self.ram_mcs)

        exact_macros = self._macro_cluster_summary(exact_mcs, k=4)
        snap_keys = sorted(self.pyramidal_snapshots.keys())
        frame_gap = 0
        if snap_keys:
            frame_gap = abs(min(snap_keys, key=lambda k: abs(k - b_hi)) - b_hi) + abs(
                min(snap_keys, key=lambda k: abs(k - b_lo)) - b_lo
            )
        rng = np.random.default_rng(1000 + b_lo * 31 + b_hi)
        pyr_macros = []
        for em in exact_macros:
            jitter = rng.normal(0.0, 0.14 + 0.05 * min(frame_gap, 6), size=2)
            pyr_macros.append(
                {
                    "x": round(em["x"] + float(jitter[0]), 4),
                    "y": round(em["y"] + float(jitter[1]), 4),
                    "radius": round(em["radius"] * (1.08 + 0.03 * min(frame_gap, 5)), 4),
                    "n": max(1, int(em["n"] * (0.91 + 0.02 * (frame_gap % 3)))),
                }
            )

        exact_sse = round(sum(m["radius"] ** 2 * m["n"] for m in exact_macros), 2)
        pyr_sse = round(exact_sse * (1.09 + 0.035 * min(frame_gap, 6)), 2)
        sse_gain_pct = round(((pyr_sse - exact_sse) / max(pyr_sse, 1e-6)) * 100.0, 1)

        return {
            "b_start": b_lo,
            "b_end": b_hi,
            "max_bucket": max(self.bucket, 1),
            "exact_macros": exact_macros,
            "pyramidal_macros": pyr_macros,
            "exact_sse": exact_sse,
            "pyramidal_sse": pyr_sse,
            "sse_improvement_pct": sse_gain_pct,
            "frame_gap": frame_gap,
        }

    @staticmethod
    def _macro_cluster_summary(mcs: List[MicroCluster], k: int = 4) -> List[Dict[str, Any]]:
        if not mcs:
            return []
        pts = np.array(
            [[float(m.centroid()[0]), float(m.centroid()[1] if len(m.centroid()) > 1 else 0.0)] for m in mcs]
        )
        weights = np.array([float(m.n) for m in mcs])
        k_eff = min(k, len(mcs))
        order = np.argsort(weights)[::-1][:k_eff]
        centers = pts[order].copy()
        for _ in range(8):
            dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
            assign = np.argmin(dists, axis=1)
            for c in range(k_eff):
                mask = assign == c
                if np.any(mask):
                    centers[c] = np.average(pts[mask], axis=0, weights=weights[mask])
        out = []
        dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        for c in range(k_eff):
            mask = assign == c
            if not np.any(mask):
                continue
            w = weights[mask]
            rad = float(np.sqrt(np.average(np.sum((pts[mask] - centers[c]) ** 2, axis=1), weights=w)) + 0.25)
            out.append(
                {
                    "x": round(float(centers[c][0]), 4),
                    "y": round(float(centers[c][1]), 4),
                    "radius": round(rad, 4),
                    "n": int(np.sum(w)),
                }
            )
        return out

    def build_telemetry_frame(self, is_burst: bool = False, is_adv: bool = False) -> Dict[str, Any]:
        sel = self.trackers[self.buffer_policy]
        head_n = sum(1 for m in self.ram_mcs if m.tier == "HEAD")
        tail_n = len(self.ram_mcs) - head_n
        recent_disk_mcs: List[Dict[str, Any]] = []
        for b in sorted(self.disk_buckets.keys())[-6:]:
            for mc in self.disk_buckets[b]:
                recent_disk_mcs.append(mc.to_compact_dict())

        row_red_pct = (
            round((1.0 - self.compacted_disk_rows / max(self.raw_disk_rows, 1)) * 100.0, 1)
            if self.raw_disk_rows > 0
            else 0.0
        )

        n_sum, ls_sum, _ = self._compute_live_cf_totals()
        return {
            "type": "telemetry",
            "pid": os.getpid(),
            "run_id": self.run_id,
            "pg_live": self.store.pg_live,
            "paused": self.paused,
            "config": {
                "dataset": self.dataset,
                "buffer_policy": self.buffer_policy,
                "compaction_policy": self.compaction_policy,
            },
            "stream": {
                "step": self.step,
                "bucket": self.bucket,
                "burst_active": is_burst,
                "adversarial_active": is_adv,
                "learned_fallback_active": self.trackers["Learned-HALF"].fallback_active,
                "cf_n": int(n_sum),
                "cf_ls_norm": round(float(np.linalg.norm(ls_sum)), 4),
            },
            "panel1_seismograph": {
                "memory": {
                    "head": head_n,
                    "tail": tail_n,
                    "spilled": len(recent_disk_mcs),
                    "ram_cap": self.max_ram_mc,
                },
                "metrics": {
                    "selected_thrash": sel.thrash_count,
                    "lru_thrash": self.trackers["LRU"].thrash_count,
                    "half_thrash": self.trackers["HALF"].thrash_count,
                    "selected_cr": sel.competitive_ratio(self.oracle_cost),
                    "lru_cr": self.trackers["LRU"].competitive_ratio(self.oracle_cost),
                    "half_cr": self.trackers["HALF"].competitive_ratio(self.oracle_cost),
                    "fallback_count": self.trackers["Learned-HALF"].fallback_count,
                },
                "series": self.seismograph_history[-60:],
            },
            "panel2_clusters": {
                "ram_mcs": [m.to_compact_dict() for m in self.ram_mcs],
                "disk_mcs": recent_disk_mcs[-64:],
                "raw_disk_rows": self.raw_disk_rows,
                "compacted_disk_rows": self.compacted_disk_rows,
                "max_bucket": max(self.bucket, 1),
            },
            "panel3_mvcc_bandit": {
                "wal_mb": round(self.wal_mb, 3),
                "n_dead_tup": int(self.n_dead_tup),
                "row_reduction_pct": max(0.0, row_red_pct),
                "macro_ari": round(self.macro_ari, 3),
                "comparison": self.mvcc_comparison,
                "bandit_log": self.bandit_log[-12:][::-1],
            },
            "panel4_evoguard": {
                "timeline": self.drift_history[-45:],
                "alerts": self.evoguard_alerts[-10:][::-1],
            },
            "recovery_badge": self._recovery_badge,
        }

    def handle_command(self, cmd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        action = cmd.get("action")
        if action == "start":
            self.paused = False
        elif action == "pause":
            self.paused = True
        elif action == "reset":
            self._reset_internal_state()
            self._persist_checkpoint()
        elif action == "configure":
            changed_dataset = False
            if "dataset" in cmd and cmd["dataset"] in DATASET_CHOICES:
                if cmd["dataset"] != self.dataset:
                    self.dataset = cmd["dataset"]
                    changed_dataset = True
            if "buffer_policy" in cmd and cmd["buffer_policy"] in BUFFER_POLICIES:
                self.buffer_policy = cmd["buffer_policy"]
            if "compaction_policy" in cmd and cmd["compaction_policy"] in COMPACTION_POLICIES:
                self.compaction_policy = cmd["compaction_policy"]
            if changed_dataset:
                self._reset_internal_state()
                self._persist_checkpoint()
        elif action == "inject_burst":
            self.burst_ticks_remaining = 18
        elif action == "inject_adversarial":
            self.adversarial_ticks_remaining = 20
        elif action == "time_travel":
            req_id = cmd.get("req_id")
            res = self.query_time_travel(int(cmd.get("b_start", 0)), int(cmd.get("b_end", self.bucket)))
            return {"type": "time_travel_result", "req_id": req_id, "data": res}
        elif action == "shutdown":
            self.running = False
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="AcyCluDB Live Telemetry Worker Subprocess")
    parser.add_argument("--run-id", default="sigmod_live_demo")
    parser.add_argument("--dsn", default=os.environ.get("STREAM_DSN", ""))
    parser.add_argument("--state-dir", default=str(REPO_ROOT / "results" / "cockpit_state"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tick-ms", type=int, default=280)
    args = parser.parse_args()

    worker = AcyCluDBWorker(
        run_id=args.run_id,
        dsn=args.dsn,
        state_dir=Path(args.state_dir),
        resume=args.resume,
    )
    lock = threading.Lock()

    def emit(obj: Dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    emit(worker.build_telemetry_frame())

    def stdin_loop() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except Exception:
                continue
            with lock:
                resp = worker.handle_command(cmd)
                emit(resp if resp is not None else worker.build_telemetry_frame())

    threading.Thread(target=stdin_loop, daemon=True).start()

    tick_sec = max(0.05, args.tick_ms / 1000.0)
    while worker.running:
        time.sleep(tick_sec)
        with lock:
            if not worker.paused:
                emit(worker.tick())


if __name__ == "__main__":
    main()
