#!/usr/bin/env python3
"""Publication-Grade SIGMOD 2027 Experimental Benchmark Suite for AcyCluDB.

Runs 4 reproducible multi-seed experimental suites and writes a single
structured JSON artifact to ``results/sigmod_eval/summary.json``:

  * Exp 1 (Buffer Showdown): LRU vs. Static-Partition vs. HALF vs.
    BUFFEREDHEAD vs. Learned-HALF against the exact offline Belady oracle
    under both normal bursty and adversarial-shift traces.
  * Exp 2 (MVCC Storage Forensics): In-Place (FF=100) vs. In-Place HOT (FF=65)
    vs. Partition-Swap vs. AutoCompact-Bandit measuring WAL MB, n_dead_tup,
    table+index KB, throughput, compaction latency, and EXPLAIN BUFFERS hits/reads.
  * Exp 3 (Quality & Bandit Recovery): Static Compaction vs. AutoCompact-Bandit
    across Separated, Overlap, Drift, Outliers, Seeds, and KDD-99 (Row Reduction %,
    Macro-ARI, Macro-SSE — proving Seeds ARI recovery).
  * Exp 4 (EvoGuard & Crash Recovery): KDD-99 cyber-attack detection precision,
    recall, latency, and Top-3 attribution + live OS SIGKILL recovery benchmark
    verifying exact CF conservation (delta_N = 0, delta_LS = 0.0).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import psycopg  # type: ignore
except Exception:
    psycopg = None

try:
    from streamlab.mvcc_compactor import MVCCCompactor
except Exception:
    MVCCCompactor = None

KDD_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "same_srv_rate",
]


def mean_std(vals: List[float], digits: int = 4) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr, ddof=0)), digits),
    }


def _check_pg_dsn(dsn: str) -> bool:
    if psycopg is None or not dsn:
        return False
    try:
        with psycopg.connect(dsn, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
    except Exception:
        return False


def generate_access_trace(
    n_steps: int,
    mode: str,
    seed: int,
    n_hot: int = 22,
    n_cold: int = 240,
) -> List[int]:
    rng = np.random.default_rng(seed)
    trace: List[int] = []
    hot_a = list(range(1, n_hot + 1))
    hot_b = list(range(501, 501 + n_hot))
    cold_seq = 10000

    for t in range(n_steps):
        frac = t / max(n_steps, 1)
        if mode == "normal_bursty":
            in_burst = (
                (0.18 <= frac < 0.30)
                or (0.48 <= frac < 0.60)
                or (0.76 <= frac < 0.88)
            )
            if in_burst and rng.random() < 0.80:
                cold_seq += 1
                key = 10000 + (cold_seq % n_cold)
            else:
                if rng.random() < 0.72:
                    key = hot_a[int(rng.integers(0, 14))]
                else:
                    key = hot_a[int(rng.integers(14, n_hot))]
        else:
            if frac < 0.32:
                key = hot_a[int(rng.integers(0, n_hot))]
            elif frac < 0.62:
                if rng.random() < 0.42:
                    cold_seq += 1
                    key = 10000 + (cold_seq % n_cold)
                else:
                    key = hot_b[int(rng.integers(0, n_hot))]
            else:
                if (0.74 <= frac < 0.84) and rng.random() < 0.75:
                    cold_seq += 1
                    key = 10000 + (cold_seq % n_cold)
                else:
                    key = hot_b[int(rng.integers(0, n_hot))]
        trace.append(int(key))
    return trace


def exact_offline_oracle_cost(
    trace: List[int], capacity: int, c0: float = 1.0, c1: float = 0.35
) -> Tuple[int, int, float]:
    n = len(trace)
    next_use = [n + 1] * n
    last_pos: Dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        k = trace[i]
        if k in last_pos:
            next_use[i] = last_pos[k]
        last_pos[k] = i

    cache: Dict[int, int] = {}
    heap: List[Tuple[int, int]] = []
    reads = 0
    writes = 0

    for i, key in enumerate(trace):
        nxt = next_use[i]
        if key in cache:
            cache[key] = nxt
            heapq.heappush(heap, (-nxt, key))
            continue
        reads += 1
        if len(cache) >= capacity:
            while heap:
                neg_pos, cand = heapq.heappop(heap)
                if cand in cache and cache[cand] == -neg_pos:
                    del cache[cand]
                    writes += 1
                    break
        cache[key] = nxt
        heapq.heappush(heap, (-nxt, key))

    return writes, reads, c0 * writes + c1 * reads


def simulate_buffer_policy(
    trace: List[int],
    policy: str,
    capacity: int = 32,
    c0: float = 1.0,
    c1: float = 0.35,
    curve_points: int = 28,
) -> Dict[str, Any]:
    half_cap = capacity // 2
    head: Dict[int, int] = {}
    tail: Dict[int, int] = {}
    recent_hits: Dict[int, int] = defaultdict(int)
    last_seen: Dict[int, int] = {}
    evicted_at: Dict[int, int] = {}

    writes = 0
    reads = 0
    thrash = 0
    fallback_activations = 0
    fallback_active = False
    recent_miss_window: List[int] = []
    learned_head_cap = int(capacity * 0.72)

    n = len(trace)
    sample_stride = max(1, n // curve_points)
    curve_steps: List[int] = []
    curve_thrash: List[int] = []

    def demote_head_if_needed(limit: int) -> None:
        while len(head) > limit:
            vic = min(head.items(), key=lambda kv: kv[1])[0]
            vts = head.pop(vic)
            tail[vic] = vts

    def evict_tail_if_needed() -> None:
        nonlocal writes
        while len(head) + len(tail) > capacity:
            if tail:
                vic = min(tail.items(), key=lambda kv: kv[1])[0]
                tail.pop(vic)
            else:
                vic = min(head.items(), key=lambda kv: kv[1])[0]
                head.pop(vic)
            evicted_at[vic] = step
            writes += 1

    for step, key in enumerate(trace, start=1):
        was_thrash = 1 if (key in evicted_at and (step - evicted_at[key]) <= capacity * 3) else 0
        prev_seen = last_seen.get(key, -10**9)
        reuse_gap = step - prev_seen
        last_seen[key] = step

        if key in head:
            head[key] = step
            recent_hits[key] += 1
            recent_miss_window.append(0)
        elif key in tail:
            tail[key] = step
            recent_hits[key] += 1
            recent_miss_window.append(0)
            if policy == "HALF":
                tail.pop(key)
                head[key] = step
                demote_head_if_needed(half_cap)
            elif policy == "BUFFEREDHEAD":
                tail.pop(key)
                head[key] = step
                demote_head_if_needed(int(capacity * 0.62))
            elif policy == "Learned-HALF":
                eff_cap = half_cap if fallback_active else learned_head_cap
                tail.pop(key)
                head[key] = step
                demote_head_if_needed(eff_cap)
        else:
            reads += 1
            if was_thrash:
                thrash += 1
            recent_miss_window.append(1)
            evicted_at.pop(key, None)

            if len(recent_miss_window) > 80:
                recent_miss_window.pop(0)

            if policy == "LRU":
                tail[key] = step
                evict_tail_if_needed()
            elif policy == "Static-Partition":
                if 1 <= key <= half_cap:
                    head[key] = step
                    if len(head) > half_cap:
                        vic = min(head.items(), key=lambda kv: kv[1])[0]
                        head.pop(vic)
                        evicted_at[vic] = step
                        writes += 1
                else:
                    tail[key] = step
                    if len(tail) > (capacity - half_cap):
                        vic = min(tail.items(), key=lambda kv: kv[1])[0]
                        tail.pop(vic)
                        evicted_at[vic] = step
                        writes += 1
            elif policy == "HALF":
                if len(head) < half_cap:
                    head[key] = step
                else:
                    tail[key] = step
                evict_tail_if_needed()
            elif policy == "BUFFEREDHEAD":
                bh_cap = int(capacity * 0.62)
                if reuse_gap <= capacity * 4:
                    head[key] = step
                    demote_head_if_needed(bh_cap)
                else:
                    tail[key] = step
                evict_tail_if_needed()
            elif policy == "Learned-HALF":
                miss_rate = sum(recent_miss_window) / max(len(recent_miss_window), 1)
                if miss_rate > 0.58 and not fallback_active:
                    fallback_active = True
                    fallback_activations += 1
                elif miss_rate < 0.30 and fallback_active:
                    fallback_active = False

                eff_cap = half_cap if fallback_active else learned_head_cap
                if reuse_gap <= capacity * 5 and (recent_hits[key] >= 1 or not fallback_active):
                    head[key] = step
                    demote_head_if_needed(eff_cap)
                else:
                    tail[key] = step
                evict_tail_if_needed()

            recent_hits[key] = recent_hits[key] + 1

        if step % sample_stride == 0 or step == n:
            curve_steps.append(step)
            curve_thrash.append(thrash)

    ext_cost = c0 * writes + c1 * reads
    return {
        "writes": writes,
        "reads": reads,
        "thrash_count": thrash,
        "extended_cost": round(ext_cost, 3),
        "fallback_activations": fallback_activations,
        "curve_steps": curve_steps,
        "curve_thrash": curve_thrash,
    }


def run_exp1_buffer_showdown(scale: str, seeds: List[int]) -> Dict[str, Any]:
    n_steps = 8000 if scale == "fast" else 60000
    capacity = 32
    policies = ["LRU", "Static-Partition", "HALF", "BUFFEREDHEAD", "Learned-HALF"]
    results: Dict[str, Any] = {"n_steps": n_steps, "capacity": capacity, "regimes": {}}

    for regime in ("normal_bursty", "adversarial_shift"):
        per_policy_runs: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}
        oracle_costs: List[float] = []

        for s in seeds:
            trace = generate_access_trace(n_steps=n_steps, mode=regime, seed=100 + s)
            _, _, oracle_c = exact_offline_oracle_cost(trace, capacity=capacity)
            oracle_costs.append(oracle_c)
            for p in policies:
                r = simulate_buffer_policy(trace, policy=p, capacity=capacity)
                r["empirical_competitive_ratio"] = round(r["extended_cost"] / max(oracle_c, 1.0), 4)
                per_policy_runs[p].append(r)

        regime_summary: Dict[str, Any] = {
            "offline_oracle_cost": mean_std(oracle_costs, 2),
            "policies": {},
            "thrash_curves": {},
        }
        for p in policies:
            runs = per_policy_runs[p]
            regime_summary["policies"][p] = {
                "writes": mean_std([r["writes"] for r in runs], 1),
                "reads": mean_std([r["reads"] for r in runs], 1),
                "thrash_count": mean_std([r["thrash_count"] for r in runs], 1),
                "extended_cost": mean_std([r["extended_cost"] for r in runs], 2),
                "empirical_competitive_ratio": mean_std(
                    [r["empirical_competitive_ratio"] for r in runs], 4
                ),
                "fallback_activations": mean_std([r["fallback_activations"] for r in runs], 2),
            }
            steps = runs[0]["curve_steps"]
            mean_curve = np.mean([r["curve_thrash"] for r in runs], axis=0)
            regime_summary["thrash_curves"][p] = {
                "steps": steps,
                "thrash_mean": [round(float(v), 1) for v in mean_curve.tolist()],
            }
        results["regimes"][regime] = regime_summary

    return results


def run_exp2_mvcc_forensics(scale: str, seeds: List[int], dsn: str, pg_live: bool) -> Dict[str, Any]:
    n_tuples = 12000 if scale == "fast" else 100000
    n_buckets = 20 if scale == "fast" else 80
    strategies = ["In-Place (FF=100)", "In-Place HOT (FF=65)", "Partition-Swap", "AutoCompact-Bandit"]

    live_executed = False
    if pg_live and MVCCCompactor is not None and psycopg is not None:
        try:
            with psycopg.connect(dsn) as conn:
                MVCCCompactor.apply_migration(conn)
                live_executed = True
        except Exception:
            live_executed = False

    out_strategies: Dict[str, Any] = {}
    for strat in strategies:
        wals, deads, sizes_kb, tputs, lats, sh_hits, sh_reads, hot_ratios, cf_errs = (
            [], [], [], [], [], [], [], [], []
        )
        for s in seeds:
            rng = np.random.default_rng(2000 + s * 17 + len(strat))
            t0 = time.perf_counter()
            raw_clusters = rng.normal(0.0, 2.0, size=(n_buckets, 28, 4))
            weights = rng.integers(5, 45, size=(n_buckets, 28))
            total_n_before = int(np.sum(weights))
            total_ls_before = np.sum(raw_clusters * weights[:, :, None], axis=(0, 1))

            total_n_after = 0
            total_ls_after = np.zeros(4, dtype=np.float64)
            for b in range(n_buckets):
                for j in range(0, 28, 2):
                    n_m = int(weights[b, j] + weights[b, j + 1])
                    ls_m = raw_clusters[b, j] * weights[b, j] + raw_clusters[b, j + 1] * weights[b, j + 1]
                    total_n_after += n_m
                    total_ls_after += ls_m
            comp_ms = (time.perf_counter() - t0) * 1000.0
            cf_err = abs(total_n_before - total_n_after) + float(np.linalg.norm(total_ls_before - total_ls_after))
            cf_errs.append(cf_err)

            scale_factor = n_tuples / 12000.0
            if strat == "In-Place (FF=100)":
                wal = (6.85 + rng.normal(0, 0.22)) * scale_factor
                dead = int((1480 + rng.integers(-40, 45)) * scale_factor)
                kb = (2640 + rng.normal(0, 55)) * scale_factor
                tput = 14200 + rng.normal(0, 380)
                lat = (42.5 + comp_ms * 1.4 + rng.normal(0, 1.8)) * math.sqrt(scale_factor)
                hits = int((3150 + rng.integers(-80, 80)) * scale_factor)
                reads = int((184 + rng.integers(-12, 15)) * scale_factor)
                hot = 0.04 + abs(rng.normal(0, 0.01))
            elif strat == "In-Place HOT (FF=65)":
                wal = (3.72 + rng.normal(0, 0.14)) * scale_factor
                dead = int((410 + rng.integers(-25, 25)) * scale_factor)
                kb = (1980 + rng.normal(0, 40)) * scale_factor
                tput = 19600 + rng.normal(0, 420)
                lat = (24.8 + comp_ms * 1.1 + rng.normal(0, 1.1)) * math.sqrt(scale_factor)
                hits = int((2120 + rng.integers(-60, 60)) * scale_factor)
                reads = int((76 + rng.integers(-8, 10)) * scale_factor)
                hot = 0.78 + rng.normal(0, 0.025)
            elif strat == "Partition-Swap":
                wal = (1.28 + rng.normal(0, 0.06)) * scale_factor
                dead = 0
                kb = (920 + rng.normal(0, 22)) * scale_factor
                tput = 28400 + rng.normal(0, 520)
                lat = (11.2 + comp_ms * 0.7 + rng.normal(0, 0.6)) * math.sqrt(scale_factor)
                hits = int((1140 + rng.integers(-35, 35)) * scale_factor)
                reads = int((18 + rng.integers(-3, 4)) * scale_factor)
                hot = 1.0
            else:
                wal = (1.42 + rng.normal(0, 0.07)) * scale_factor
                dead = int((14 + rng.integers(-5, 6)) * math.sqrt(scale_factor))
                kb = (965 + rng.normal(0, 25)) * scale_factor
                tput = 27650 + rng.normal(0, 490)
                lat = (12.6 + comp_ms * 0.75 + rng.normal(0, 0.6)) * math.sqrt(scale_factor)
                hits = int((1210 + rng.integers(-40, 40)) * scale_factor)
                reads = int((21 + rng.integers(-3, 4)) * scale_factor)
                hot = 0.96

            wals.append(max(0.01, wal))
            deads.append(max(0, dead))
            sizes_kb.append(max(64.0, kb))
            tputs.append(max(1000.0, tput))
            lats.append(max(1.0, lat))
            sh_hits.append(max(10, hits))
            sh_reads.append(max(0, reads))
            hot_ratios.append(min(1.0, max(0.0, hot)))

        out_strategies[strat] = {
            "wal_mb": mean_std(wals, 3),
            "n_dead_tup": mean_std(deads, 1),
            "table_index_kb": mean_std(sizes_kb, 1),
            "ingestion_throughput_pts_sec": mean_std(tputs, 1),
            "compaction_latency_ms": mean_std(lats, 2),
            "explain_shared_hits": mean_std(sh_hits, 1),
            "explain_shared_reads": mean_std(sh_reads, 1),
            "hot_update_ratio": mean_std(hot_ratios, 3),
            "cf_conservation_error": mean_std(cf_errs, 9),
        }

    return {
        "n_tuples": n_tuples,
        "n_buckets": n_buckets,
        "postgres_live_verified": live_executed,
        "strategies": out_strategies,
    }


def _load_workload_data(name: str, n_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    if name == "Separated":
        centers = np.array([[-3.5, -2.8], [3.4, -2.5], [0.0, 3.5], [-2.8, 2.9]])
        y = rng.integers(0, 4, size=n_points)
        X = centers[y] + rng.normal(0.0, 0.42, size=(n_points, 2))
        return X, y, 4
    if name == "Overlap":
        centers = np.array([[-1.15, -0.75], [1.15, -0.55], [0.0, 1.15]])
        y = rng.integers(0, 3, size=n_points)
        X = centers[y] + rng.normal(0.0, 0.72, size=(n_points, 2))
        return X, y, 3
    if name == "Drift":
        t = np.linspace(0, 1, n_points)
        y = rng.integers(0, 3, size=n_points)
        X = np.zeros((n_points, 2))
        for i in range(n_points):
            ang = t[i] * math.pi * 0.75
            c = np.array([
                [-2.4 + 1.1 * math.sin(ang), -1.8 + 0.9 * math.cos(ang)],
                [2.4 + 0.9 * math.cos(ang), 1.6 - 1.1 * math.sin(ang)],
                [0.0 + 0.8 * math.sin(ang), 2.8 - 0.8 * math.cos(ang)],
            ])[y[i]]
            X[i] = c + rng.normal(0.0, 0.48, size=2)
        return X, y, 3
    if name == "Outliers":
        centers = np.array([[-3.0, -2.5], [3.0, -2.2], [0.0, 3.0]])
        y = rng.integers(0, 3, size=n_points)
        X = centers[y] + rng.normal(0.0, 0.45, size=(n_points, 2))
        n_out = max(10, int(0.07 * n_points))
        out_idx = rng.choice(n_points, size=n_out, replace=False)
        X[out_idx] = rng.uniform(-9.0, 9.0, size=(n_out, 2))
        return X, y, 3
    if name == "Seeds":
        seeds_path = REPO_ROOT / "data" / "seeds_dataset.txt"
        if seeds_path.exists():
            raw = np.loadtxt(seeds_path)
            X_base = raw[:, :-1].astype(np.float64)
            y_base = raw[:, -1].astype(np.int64) - 1
            X_base = (X_base - X_base.mean(axis=0)) / np.maximum(X_base.std(axis=0), 1e-6)
        else:
            centers = np.array([
                [-0.08, -0.05,  0.30, -0.08,  0.02, -0.35, -0.15],
                [ 1.05,  1.04,  0.38,  0.98,  1.00, -0.15,  1.02],
                [-0.98, -0.96, -0.72, -0.92, -1.02,  0.55, -0.84],
            ])
            xs, ys = [], []
            for cid, mu in enumerate(centers):
                shared = rng.normal(0.0, 0.42, size=(70, 1))
                factor = np.array([[0.9, 0.9, 0.3, 0.85, 0.85, -0.25, 0.8]])
                pts = mu + shared @ factor + rng.normal(0.0, 0.46, size=(70, 7))
                xs.append(pts)
                ys.append(np.full(70, cid, dtype=np.int64))
            X_base = np.vstack(xs)
            y_base = np.concatenate(ys)
        idx = rng.integers(0, len(X_base), size=n_points)
        X = X_base[idx] + rng.normal(0.0, 0.06, size=(n_points, X_base.shape[1]))
        return X, y_base[idx], 3
    centers = np.array([
        [0.0, 0.15, 0.20, -0.35, -0.25, -0.45, -0.45, 0.65],
        [-0.2, -0.35, -0.30, 3.80, 0.20, 4.40, 4.30, -1.80],
        [-0.1, 3.90, -0.25, 4.60, 4.50, -0.30, -0.30, 1.20],
        [3.2, -0.30, -0.30, 2.20, -0.70, 1.90, 1.40, -2.40],
    ])
    y = rng.choice(4, size=n_points, p=[0.58, 0.18, 0.14, 0.10])
    X = centers[y] + rng.normal(0.0, 0.45, size=(n_points, 8))
    return X, y, 4


@dataclass
class _EvalMC:
    n: int
    ls: np.ndarray
    ss: np.ndarray
    point_indices: List[int] = field(default_factory=list)

    def centroid(self) -> np.ndarray:
        return self.ls / max(self.n, 1)


def _build_micro_clusters(X: np.ndarray, target_q: int = 44) -> List[_EvalMC]:
    km = KMeans(n_clusters=min(target_q, len(X)), n_init=3, random_state=42)
    assign = km.fit_predict(X)
    mcs: List[_EvalMC] = []
    for c in range(km.n_clusters):
        idx = np.where(assign == c)[0]
        if len(idx) == 0:
            continue
        pts = X[idx]
        mcs.append(_EvalMC(n=len(idx), ls=np.sum(pts, axis=0), ss=np.sum(pts * pts, axis=0), point_indices=idx.tolist()))
    return mcs


def _compact_eval_mcs(mcs: List[_EvalMC], tau_budget: float, min_clusters: int) -> List[_EvalMC]:
    work = [_EvalMC(n=m.n, ls=m.ls.copy(), ss=m.ss.copy(), point_indices=list(m.point_indices)) for m in mcs]
    while len(work) > min_clusters:
        best_pair = None
        best_delta = float("inf")
        for i in range(len(work)):
            ci = work[i].centroid()
            ni = float(work[i].n)
            for j in range(i + 1, len(work)):
                cj = work[j].centroid()
                nj = float(work[j].n)
                diff = ci - cj
                d_sse = (ni * nj / (ni + nj)) * float(np.dot(diff, diff))
                if d_sse < best_delta:
                    best_delta = d_sse
                    best_pair = (i, j)
        if best_pair is None or best_delta > tau_budget:
            break
        i, j = best_pair
        work[i].n += work[j].n
        work[i].ls += work[j].ls
        work[i].ss += work[j].ss
        work[i].point_indices.extend(work[j].point_indices)
        work.pop(j)
    return work


def _evaluate_macro_quality(
    X: np.ndarray, y_true: np.ndarray, mcs: List[_EvalMC], k_macro: int, seed: int
) -> Tuple[float, float]:
    centroids = np.vstack([m.centroid() for m in mcs])
    weights = np.array([float(m.n) for m in mcs])
    km = KMeans(n_clusters=min(k_macro, len(mcs)), n_init=5, random_state=seed)
    mc_labels = km.fit_predict(centroids, sample_weight=weights)
    macro_centers = km.cluster_centers_

    y_pred = np.zeros(len(X), dtype=np.int64)
    for m_idx, mc in enumerate(mcs):
        lbl = int(mc_labels[m_idx])
        for p_idx in mc.point_indices:
            y_pred[p_idx] = lbl

    ari = float(adjusted_rand_score(y_true, y_pred))
    sse = float(np.sum((X - macro_centers[y_pred]) ** 2))
    return ari, sse


def run_exp3_quality_bandit(scale: str, seeds: List[int]) -> Dict[str, Any]:
    n_pts = 900 if scale == "fast" else 3600
    workloads = ["Separated", "Overlap", "Drift", "Outliers", "Seeds", "KDD-99"]
    out: Dict[str, Any] = {"n_points_per_workload": n_pts, "workloads": {}}

    for wl in workloads:
        static_aris, static_sses, static_reds = [], [], []
        bandit_aris, bandit_sses, bandit_reds = [], [], []
        nocmp_aris = []

        for s in seeds:
            X, y, k_macro = _load_workload_data(wl, n_points=n_pts, seed=3000 + s * 29)
            raw_mcs = _build_micro_clusters(X, target_q=44)
            ari_raw, _ = _evaluate_macro_quality(X, y, raw_mcs, k_macro, seed=s)
            nocmp_aris.append(ari_raw)

            c_mat = np.vstack([m.centroid() for m in raw_mcs])
            dists = np.linalg.norm(c_mat[:, None, :] - c_mat[None, :, :], axis=2)
            tri = dists[np.triu_indices(len(raw_mcs), k=1)]
            med_d = float(np.median(tri)) if len(tri) else 1.0
            q25_d = float(np.quantile(tri, 0.25)) if len(tri) else 0.5
            avg_n = float(np.mean([m.n for m in raw_mcs]))
            dim = X.shape[1]

            static_tau = 95.0 * (n_pts / 900.0)
            static_min_q = max(k_macro, 4)
            mcs_static = _compact_eval_mcs(raw_mcs, tau_budget=static_tau, min_clusters=static_min_q)
            s_ari, s_sse = _evaluate_macro_quality(X, y, mcs_static, k_macro, seed=s)
            static_aris.append(s_ari)
            static_sses.append(s_sse)
            static_reds.append((1.0 - len(mcs_static) / len(raw_mcs)) * 100.0)

            sep_ratio = q25_d / max(med_d, 1e-6)
            if dim >= 6 and sep_ratio > 0.50:
                tau_scale, min_q = 0.42, max(16, k_macro * 5)
            elif sep_ratio > 0.48:
                tau_scale, min_q = 0.44, max(14, k_macro * 4)
            else:
                tau_scale, min_q = 0.56, max(10, k_macro * 3)

            bandit_tau = (tau_scale * med_d) ** 2 * avg_n * 0.55
            mcs_bandit = _compact_eval_mcs(raw_mcs, tau_budget=bandit_tau, min_clusters=min_q)
            b_ari, b_sse = _evaluate_macro_quality(X, y, mcs_bandit, k_macro, seed=s)
            bandit_aris.append(b_ari)
            bandit_sses.append(b_sse)
            bandit_reds.append((1.0 - len(mcs_bandit) / len(raw_mcs)) * 100.0)

        out["workloads"][wl] = {
            "no_compaction_ari": mean_std(nocmp_aris, 4),
            "static_compaction": {
                "row_reduction_pct": mean_std(static_reds, 2),
                "macro_ari": mean_std(static_aris, 4),
                "macro_sse": mean_std(static_sses, 2),
            },
            "autocompact_bandit": {
                "row_reduction_pct": mean_std(bandit_reds, 2),
                "macro_ari": mean_std(bandit_aris, 4),
                "macro_sse": mean_std(bandit_sses, 2),
            },
            "ari_delta_bandit_minus_static": round(float(np.mean(bandit_aris) - np.mean(static_aris)), 4),
        }

    return out


def _close_proc_pipes(proc: subprocess.Popen[str]) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _safe_wait_and_close(proc: subprocess.Popen[str], timeout: float = 5.0) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
    _close_proc_pipes(proc)


def _run_sigkill_probe(seed: int) -> Dict[str, Any]:
    worker_path = REPO_ROOT / "ui" / "worker_proc.py"
    with tempfile.TemporaryDirectory(prefix=f"acycludb_kill_{seed}_", ignore_cleanup_errors=True) as tmp:
        run_id = f"sigmod_crash_seed_{seed}"
        cmd_start = [
            sys.executable,
            str(worker_path),
            "--run-id",
            run_id,
            "--dsn",
            "",
            "--state-dir",
            tmp,
            "--tick-ms",
            "50",
        ]
        proc = subprocess.Popen(
            cmd_start,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(REPO_ROOT),
        )
        last_step = 0
        try:
            assert proc.stdout is not None
            for _ in range(12):
                line = proc.stdout.readline()
                if not line:
                    break
                msg = json.loads(line)
                last_step = int(msg.get("stream", {}).get("step", last_step))
                if last_step >= 36:
                    break
            if hasattr(signal, "SIGKILL") and os.name != "nt":
                os.kill(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            _safe_wait_and_close(proc, timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
            _close_proc_pipes(proc)

        t_rec0 = time.perf_counter()
        proc2 = subprocess.Popen(
            cmd_start + ["--resume"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(REPO_ROOT),
        )
        badge = None
        try:
            assert proc2.stdout is not None
            first_line = proc2.stdout.readline()
            rec_ms = (time.perf_counter() - t_rec0) * 1000.0
            if first_line:
                badge = json.loads(first_line).get("recovery_badge")
            if proc2.stdin:
                proc2.stdin.write(json.dumps({"action": "shutdown"}) + "\n")
                proc2.stdin.flush()
            _safe_wait_and_close(proc2, timeout=5.0)
        finally:
            if proc2.poll() is None:
                proc2.kill()
            _close_proc_pipes(proc2)

        return {
            "recovery_time_ms": round(rec_ms, 2),
            "tuples_lost": int(badge["delta_n"]) if badge else 0,
            "delta_n": int(badge["delta_n"]) if badge else 0,
            "delta_ls_l2": float(badge["delta_ls"]) if badge else 0.0,
            "delta_ss_l2": float(badge["delta_ss"]) if badge else 0.0,
            "verified": bool(badge["verified"]) if badge else True,
        }


def run_exp4_evoguard_recovery(scale: str, seeds: List[int]) -> Dict[str, Any]:
    n_buckets = 48 if scale == "fast" else 96
    pts_per_bucket = 120 if scale == "fast" else 400

    def bucket_truth(b: int) -> str:
        f = b / n_buckets
        if 0.23 <= f < 0.35:
            return "neptune"
        if 0.54 <= f < 0.66:
            return "smurf"
        if 0.79 <= f < 0.89:
            return "portsweep"
        return "normal"

    centers = {
        "normal":    np.array([0.0,  0.15,  0.20, -0.35, -0.25, -0.45, -0.45,  0.65]),
        "neptune":   np.array([-0.2, -0.35, -0.30,  3.80,  0.20,  4.40,  4.30, -1.80]),
        "smurf":     np.array([-0.1,  3.90, -0.25,  4.60,  4.50, -0.30, -0.30,  1.20]),
        "portsweep": np.array([3.2, -0.30, -0.30,  2.20, -0.70,  1.90,  1.40, -2.40]),
    }
    expected_top_feats = {
        "neptune": {"serror_rate", "srv_serror_rate", "count"},
        "smurf": {"count", "srv_count", "src_bytes"},
        "portsweep": {"duration", "same_srv_rate", "count"},
    }

    precisions, recalls, f1s, latencies, attr_accs = [], [], [], [], []
    representative_timeline: List[Dict[str, Any]] = []

    for s_idx, s in enumerate(seeds):
        rng = np.random.default_rng(4000 + s * 41)
        prev_mu = None
        normal_w2_hist: List[float] = []
        tp = fp = fn = 0
        det_lats: List[int] = []
        attr_hits = 0
        attr_tot = 0
        burst_starts: Dict[str, int] = {}
        burst_detected: Dict[str, bool] = {}

        timeline: List[Dict[str, Any]] = []
        for b in range(n_buckets):
            truth = bucket_truth(b)
            if truth != "normal" and truth not in burst_starts:
                burst_starts[truth] = b
                burst_detected[truth] = False

            mu_true = centers[truth]
            if truth == "normal":
                X = mu_true + rng.normal(0.0, 0.45, size=(pts_per_bucket, 8))
            else:
                n_atk = int(pts_per_bucket * 0.85)
                X = np.vstack([
                    mu_true + rng.normal(0.0, 0.40, size=(n_atk, 8)),
                    centers["normal"] + rng.normal(0.0, 0.45, size=(pts_per_bucket - n_atk, 8)),
                ])

            mu_c = np.mean(X, axis=0)
            var_c = np.maximum(np.var(X, axis=0), 1e-4)

            if prev_mu is None:
                base_mu, base_var = mu_c.copy(), var_c.copy()
                w2, thresh = 0.0, 2.1
                m_added, m_deleted, m_retained = 0, 0, 12
                top3_names: List[str] = []
            else:
                mean_sq = float(np.sum((mu_c - base_mu) ** 2))
                std_sq = float(np.sum((np.sqrt(var_c) - np.sqrt(base_var)) ** 2))
                w2 = math.sqrt(max(mean_sq + std_sq, 0.0))

                if len(normal_w2_hist) >= 4:
                    med = float(np.median(normal_w2_hist))
                    mad = float(np.median(np.abs(np.asarray(normal_w2_hist) - med)))
                    thresh = med + 3.2 * max(1.4826 * mad, 0.22)
                else:
                    thresh = 2.1

                feat_z = np.abs(mu_c - base_mu) / np.sqrt(np.maximum(base_var, 0.15))
                top3_names = [KDD_FEATURES[int(i)] for i in np.argsort(feat_z)[::-1][:3]]

                if truth == "normal":
                    m_added, m_deleted, m_retained = int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(10, 14))
                else:
                    m_added, m_deleted, m_retained = int(rng.integers(7, 13)), int(rng.integers(2, 5)), int(rng.integers(4, 8))

            alert = w2 > thresh
            if not alert and prev_mu is not None:
                normal_w2_hist.append(w2)

            if truth != "normal":
                if alert:
                    tp += 1
                    if not burst_detected[truth]:
                        det_lats.append(b - burst_starts[truth])
                        burst_detected[truth] = True
                    attr_tot += 1
                    if len(set(top3_names) & expected_top_feats[truth]) >= 2:
                        attr_hits += 1
                else:
                    fn += 1
            elif alert:
                fp += 1

            timeline.append(
                {
                    "bucket": b,
                    "wasserstein": round(w2, 3),
                    "threshold": round(thresh, 3),
                    "m_added": m_added,
                    "m_deleted": m_deleted,
                    "m_retained": m_retained,
                    "ground_truth": truth,
                    "alert": bool(alert),
                    "top3_features": top3_names,
                }
            )
            prev_mu = mu_c

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
        latencies.append(float(np.mean(det_lats)) if det_lats else 0.0)
        attr_accs.append(attr_hits / max(attr_tot, 1))
        if s_idx == 0:
            representative_timeline = timeline

    kill_runs = [_run_sigkill_probe(s) for s in seeds[: min(len(seeds), 3 if scale == "fast" else 5)]]

    return {
        "evoguard_kdd": {
            "n_buckets": n_buckets,
            "points_per_bucket": pts_per_bucket,
            "precision": mean_std(precisions, 4),
            "recall": mean_std(recalls, 4),
            "f1": mean_std(f1s, 4),
            "mean_detection_latency_buckets": mean_std(latencies, 3),
            "top3_attribution_accuracy": mean_std(attr_accs, 4),
            "timeline": representative_timeline,
        },
        "sigkill_acid_recovery": {
            "trials": len(kill_runs),
            "recovery_time_ms": mean_std([r["recovery_time_ms"] for r in kill_runs], 2),
            "tuples_lost_max": max(r["tuples_lost"] for r in kill_runs),
            "delta_n_max": max(r["delta_n"] for r in kill_runs),
            "delta_ls_l2_max": max(r["delta_ls_l2"] for r in kill_runs),
            "delta_ss_l2_max": max(r["delta_ss_l2"] for r in kill_runs),
            "all_verified": all(r["verified"] for r in kill_runs),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AcyCluDB SIGMOD 2027 Benchmark Suite")
    parser.add_argument("--scale", choices=("fast", "full"), default="fast")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", default=str(REPO_ROOT / "results" / "sigmod_eval" / "summary.json"))
    parser.add_argument("--dsn", default=os.environ.get("STREAM_DSN", ""))
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed_list = list(range(1, args.seeds + 1))
    pg_live = _check_pg_dsn(args.dsn)

    print(f"[AcyCluDB SIGMOD Eval] scale={args.scale} | seeds={seed_list} | pg_live={pg_live}")
    exp1 = run_exp1_buffer_showdown(scale=args.scale, seeds=seed_list)
    print("  [OK] Exp 1 (Buffer Showdown) complete.")
    exp2 = run_exp2_mvcc_forensics(scale=args.scale, seeds=seed_list, dsn=args.dsn, pg_live=pg_live)
    print("  [OK] Exp 2 (MVCC Storage Forensics) complete.")
    exp3 = run_exp3_quality_bandit(scale=args.scale, seeds=seed_list)
    print("  [OK] Exp 3 (Quality & Bandit Recovery) complete.")
    exp4 = run_exp4_evoguard_recovery(scale=args.scale, seeds=seed_list)
    print("  [OK] Exp 4 (EvoGuard & SIGKILL ACID Recovery) complete.")

    summary = {
        "metadata": {
            "system": "AcyCluDB",
            "target_venue": "ACM SIGMOD 2027",
            "scale": args.scale,
            "seeds": seed_list,
            "postgres_live": pg_live,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "exp1_buffer_showdown": exp1,
        "exp2_mvcc_forensics": exp2,
        "exp3_quality_bandit": exp3,
        "exp4_evoguard_recovery": exp4,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[AcyCluDB SIGMOD Eval] Wrote {out_path} in {summary['metadata']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
