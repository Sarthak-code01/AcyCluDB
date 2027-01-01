"""Phase 2 Comparative Buffer Experiments Suite (Motwani SODA '04 + Learning-Augmented Spilling).

Run via CLI:
    python -m streamlab.experiments --buffer-policy all --workload all
    python -m streamlab.experiments --buffer-policy learned_half --workload micro_bursts --capacity 128
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from streamlab.buffers.base import (
    AdversarialScheduler,
    ConsumptionScheduler,
    RoundRobinScheduler,
    StreamBuffer,
)
from streamlab.buffers.factory import (
    BUFFER_POLICIES,
    add_buffer_policy_arguments,
    create_buffer,
)
from streamlab.buffers.learned_half import (
    compute_competitive_ratio,
    offline_optimal_cost,
)

TraceOp = Tuple[Any, ...]


# ---------------------------------------------------------------------------
# Benchmark Trace Generators
# ---------------------------------------------------------------------------

def generate_micro_bursts_trace(
    capacity: int = 128,
    episodes: int = 16,
    excess_range: Tuple[int, int] = (6, 14),
    seed: int = 42,
) -> List[TraceOp]:
    """Repeated short transient micro-bursts exceeding RAM by a small margin then draining.

    Demonstrates Learned-HALF consistency: spills small targeted blocks approaching
    1-competitive offline optimal instead of blindly spilling M/2 every burst.
    """
    rng = random.Random(seed)
    trace: List[TraceOp] = []
    buffered = 0
    seq = 0

    for _ in range(episodes):
        excess = rng.randint(excess_range[0], excess_range[1])
        target_fill = capacity + excess
        need_arrivals = max(0, target_fill - buffered)
        for _ in range(need_arrivals):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1

        # Drain deeply so the burst subsides completely
        drain_n = min(buffered, int(capacity * 0.75) + excess)
        for _ in range(drain_n):
            trace.append(("dequeue", 0))
            buffered -= 1

    while buffered > 0:
        trace.append(("dequeue", 0))
        buffered -= 1
    return trace


def generate_sustained_deluge_trace(
    capacity: int = 128,
    deluge_waves: int = 3,
    wave_multiplier: int = 6,
    seed: int = 42,
) -> List[TraceOp]:
    """Sustained high-rate arrival floods where larger contiguous blocks save c0 seek overhead."""
    _ = seed
    trace: List[TraceOp] = []
    buffered = 0
    seq = 0

    for _ in range(deluge_waves):
        wave_size = capacity * wave_multiplier
        for i in range(wave_size):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1
            # Trickle consumption during deluge
            if i % 10 == 0 and buffered > 0:
                trace.append(("dequeue", 0))
                buffered -= 1
        # Full drain between waves
        while buffered > 0:
            trace.append(("dequeue", 0))
            buffered -= 1
    return trace


def generate_gigascope_thrash_trace(
    capacity: int = 64,
    cycles: int = 12,
    seed: int = 42,
) -> List[TraceOp]:
    """Interleaved burst + partial FIFO drain workload reproducing Motwani §1.1 Gigascope thrashing."""
    _ = seed
    trace: List[TraceOp] = []
    buffered = 0
    seq = 0

    # Fill past capacity so oldest tuples are evicted by LRU
    initial = int(capacity * 1.75)
    for _ in range(initial):
        seq += 1
        trace.append(("enqueue", 0, seq))
        buffered += 1

    # Repeatedly pop 1-2 tuples (forcing LRU block reload) then push a new burst (re-evicting siblings!)
    for _ in range(cycles):
        pop_n = min(buffered, max(1, capacity // 16))
        for _ in range(pop_n):
            trace.append(("dequeue", 0))
            buffered -= 1
        push_n = capacity + max(4, capacity // 4)
        for _ in range(push_n):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1

    while buffered > 0:
        trace.append(("dequeue", 0))
        buffered -= 1
    return trace


def generate_skewed_multi_stream_trace(
    capacity: int = 128,
    num_streams: int = 8,
    total_arrivals: int = 1200,
    heavy_share: float = 0.85,
    scheduler_mode: str = "round_robin",
    seed: int = 42,
) -> List[TraceOp]:
    """Skewed multi-stream trace demonstrating Motwani §4 BUFFEREDHEAD vs StaticPartitionedHalf."""
    rng = random.Random(seed)
    trace: List[TraceOp] = []
    counts = [0] * num_streams
    seq = 0
    rr_cursor = 0

    # Burst phase + drain phase cycles
    phase_len = max(capacity, total_arrivals // 4)
    arrived = 0
    while arrived < total_arrivals:
        # Burst arrivals (predominantly stream 0, minor trickle on other streams)
        burst = min(int(capacity * 1.1), total_arrivals - arrived)
        for _ in range(burst):
            if rng.random() < heavy_share or num_streams == 1:
                sid = 0
            else:
                sid = rng.randint(1, num_streams - 1)
            seq += 1
            trace.append(("enqueue", sid, seq))
            counts[sid] += 1
            arrived += 1

        # Drain a fraction using chosen scheduler
        drain_target = min(sum(counts), int(burst * 0.8))
        for _ in range(drain_target):
            non_empty = [s for s in range(num_streams) if counts[s] > 0]
            if not non_empty:
                break
            if scheduler_mode == "adversarial":
                # Drain smallest non-empty stream first (adversarial victim pattern)
                sid = min(non_empty, key=lambda s: (counts[s], s))
            else:
                chosen = None
                for off in range(num_streams):
                    cand = (rr_cursor + off) % num_streams
                    if counts[cand] > 0:
                        chosen = cand
                        rr_cursor = (cand + 1) % num_streams
                        break
                sid = chosen if chosen is not None else non_empty[0]
            trace.append(("dequeue", sid))
            counts[sid] -= 1

    # Final drain
    while sum(counts) > 0:
        for sid in range(num_streams):
            if counts[sid] > 0:
                trace.append(("dequeue", sid))
                counts[sid] -= 1
    return trace


def generate_adversarial_shift_trace(
    capacity: int = 128,
    seed: int = 42,
) -> List[TraceOp]:
    """Abrupt regime-shift trace alternating calm micro-bursts, sudden deluges, and chaotic spikes."""
    rng = random.Random(seed)
    trace: List[TraceOp] = []
    buffered = 0
    seq = 0

    # Phase 1: calm micro-bursts
    for _ in range(8):
        excess = 8
        for _ in range(max(0, capacity + excess - buffered)):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1
        for _ in range(min(buffered, capacity // 2 + excess)):
            trace.append(("dequeue", 0))
            buffered -= 1

    # Phase 2: sudden chaotic alternating huge spikes and instant full drains
    for i in range(10):
        spike = capacity * (3 if i % 2 == 0 else 1) + rng.randint(1, capacity)
        for _ in range(spike):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1
        drain = buffered if i % 2 == 0 else min(buffered, capacity // 4)
        for _ in range(drain):
            trace.append(("dequeue", 0))
            buffered -= 1

    # Phase 3: return to calm micro-bursts (tests recovery from fallback)
    for _ in range(10):
        excess = 6
        for _ in range(max(0, capacity + excess - buffered)):
            seq += 1
            trace.append(("enqueue", 0, seq))
            buffered += 1
        for _ in range(min(buffered, capacity // 2 + excess)):
            trace.append(("dequeue", 0))
            buffered -= 1

    while buffered > 0:
        trace.append(("dequeue", 0))
        buffered -= 1
    return trace


WORKLOAD_NAMES: Tuple[str, ...] = (
    "micro_bursts",
    "sustained_deluge",
    "gigascope_thrash",
    "skewed_multi_stream",
    "adversarial_shift",
)


def build_workload(
    workload: str,
    *,
    capacity: int = 128,
    num_streams: int = 4,
    scheduler_mode: str = "round_robin",
    seed: int = 42,
) -> Tuple[List[TraceOp], int]:
    """Return ``(trace, effective_num_streams)`` for a named workload."""
    key = workload.strip().lower()
    if key == "micro_bursts":
        return generate_micro_bursts_trace(capacity=capacity, seed=seed), 1
    if key == "sustained_deluge":
        return generate_sustained_deluge_trace(capacity=capacity, seed=seed), 1
    if key == "gigascope_thrash":
        return generate_gigascope_thrash_trace(capacity=capacity, seed=seed), 1
    if key == "skewed_multi_stream":
        n = max(2, num_streams)
        return (
            generate_skewed_multi_stream_trace(
                capacity=capacity,
                num_streams=n,
                scheduler_mode=scheduler_mode,
                seed=seed,
            ),
            n,
        )
    if key == "adversarial_shift":
        return generate_adversarial_shift_trace(capacity=capacity, seed=seed), 1
    raise ValueError(f"Unknown workload {workload!r}. Supported: {', '.join(WORKLOAD_NAMES)}")


# ---------------------------------------------------------------------------
# Trace Execution & Comparative Evaluation
# ---------------------------------------------------------------------------

def replay_trace(
    buf: StreamBuffer,
    trace: Sequence[TraceOp],
    *,
    verify_fifo: bool = True,
) -> None:
    """Replay a trace on ``buf`` and optionally assert strict per-stream FIFO correctness."""
    expected: Dict[int, List[Any]] = {}
    observed: Dict[int, List[Any]] = {}

    for entry in trace:
        op = entry[0]
        sid = int(entry[1]) if len(entry) >= 2 else 0
        if op == "enqueue":
            item = entry[2] if len(entry) >= 3 else None
            if verify_fifo:
                expected.setdefault(sid, []).append(item)
            buf.enqueue(sid, item)
        elif op == "dequeue":
            out = buf.dequeue(sid)
            if verify_fifo:
                observed.setdefault(sid, []).append(out)
        else:
            raise ValueError(f"Unsupported trace operation: {op!r}")

    buf.check_invariants()
    if verify_fifo:
        for sid, exp_list in expected.items():
            obs_list = observed.get(sid, [])
            if obs_list != exp_list:
                raise AssertionError(
                    f"FIFO mismatch on stream {sid} for policy={buf.policy_name}: "
                    f"expected {len(exp_list)} items, got {len(obs_list)}"
                )


def run_buffer_experiments(
    *,
    buffer_policy: str = "all",
    workload: str = "all",
    capacity: int = 128,
    num_streams: int = 4,
    c0: float = 1.0,
    c1: float = 0.05,
    scheduler_mode: str = "round_robin",
    seed: int = 42,
    output_dir: Optional[str] = "results/phase2_buffers",
) -> List[Dict[str, Any]]:
    """Run Phase 2 buffer benchmarks and compute exact empirical competitive ratios."""
    workloads = list(WORKLOAD_NAMES) if workload == "all" else [workload]
    rows: List[Dict[str, Any]] = []

    for wl_name in workloads:
        trace, eff_n = build_workload(
            wl_name,
            capacity=capacity,
            num_streams=num_streams,
            scheduler_mode=scheduler_mode,
            seed=seed,
        )
        opt = offline_optimal_cost(trace, capacity=capacity, c0=c0, c1=c1)

        if buffer_policy == "all":
            if eff_n == 1:
                policies = ["lru", "half", "buffered_head_relaxed", "learned_half"]
            else:
                policies = [
                    "lru",
                    "static_half",
                    "buffered_head",
                    "buffered_head_relaxed",
                    "learned_buffered_head",
                ]
        else:
            policies = [buffer_policy]

        for pol in policies:
            extra_kwargs: Dict[str, Any] = {}
            if pol in ("learned_half", "learned_buffered_head"):
                extra_kwargs["c0"] = c0
                extra_kwargs["c1"] = c1
            buf = create_buffer(
                policy=pol,
                capacity=capacity,
                num_streams=eff_n,
                enable_trace=False,
                **extra_kwargs,
            )
            replay_trace(buf, trace, verify_fifo=True)
            m = buf.metrics(c0=c0, c1=c1)
            io_cost = m["extended_io_cost"]
            cr = compute_competitive_ratio(io_cost, opt.optimal_cost)

            row = {
                "workload": wl_name,
                "policy": pol,
                "num_streams": eff_n,
                "capacity": capacity,
                "c0": c0,
                "c1": c1,
                "spill_writes": m["spill_writes"],
                "spill_reads": m["spill_reads"],
                "tuples_written": m["tuples_written"],
                "tuples_read": m["tuples_read"],
                "thrash_count": m["thrash_count"],
                "is_acyclic": m["is_acyclic"],
                "extended_io_cost": round(io_cost, 4),
                "offline_optimal_cost": round(opt.optimal_cost, 4),
                "competitive_ratio": round(cr, 4),
                "peak_resident_tuples": m["peak_resident_tuples"],
                "avg_write_block_size": round(m["avg_write_block_size"], 2),
                "fallback_activations": m["extra"].get("fallback_activations", 0),
            }
            rows.append(row)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / "buffer_comparison.json"
        csv_path = out_path / "buffer_comparison.csv"
        json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if rows:
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    return rows


def format_results_table(rows: Sequence[Dict[str, Any]]) -> str:
    headers = [
        "workload",
        "policy",
        "n",
        "writes",
        "reads",
        "tup_w",
        "thrash",
        "io_cost",
        "opt_cost",
        "CR",
        "peak_ram",
        "fb",
    ]
    lines = [
        " | ".join(f"{h:>12}" if i > 1 else f"{h:<21}" for i, h in enumerate(headers)),
        "-" * 165,
    ]
    for r in rows:
        vals = [
            f"{r['workload']:<21}",
            f"{r['policy']:<21}",
            f"{r['num_streams']:>12}",
            f"{r['spill_writes']:>12}",
            f"{r['spill_reads']:>12}",
            f"{r['tuples_written']:>12}",
            f"{r['thrash_count']:>12}",
            f"{r['extended_io_cost']:>12.2f}",
            f"{r['offline_optimal_cost']:>12.2f}",
            f"{r['competitive_ratio']:>12.3f}",
            f"{r['peak_resident_tuples']:>12}",
            f"{r['fallback_activations']:>12}",
        ]
        lines.append(" | ".join(vals))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AcyCluDB Phase 2 Buffer Policy & Competitive Ratio Experiments",
    )
    add_buffer_policy_arguments(parser, allow_all=True, default="all")
    parser.add_argument(
        "--workload",
        default="all",
        choices=list(WORKLOAD_NAMES) + ["all"],
        help="Benchmark workload trace (default: all).",
    )
    parser.add_argument("--capacity", type=int, default=128, help="Global RAM capacity M in tuples.")
    parser.add_argument("--num-streams", type=int, default=8, help="Number of streams n for multi-stream workloads.")
    parser.add_argument("--c0", type=float, default=1.0, help="Motwani §3 fixed per-block seek cost c0.")
    parser.add_argument("--c1", type=float, default=0.05, help="Motwani §3 per-tuple transfer cost c1.")
    parser.add_argument(
        "--scheduler",
        default="round_robin",
        choices=["round_robin", "adversarial"],
        help="Multi-stream consumption scheduler.",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument(
        "--output-dir",
        default="results/phase2_buffers",
        help="Directory to write JSON/CSV experiment summaries.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rows = run_buffer_experiments(
        buffer_policy=args.buffer_policy,
        workload=args.workload,
        capacity=args.capacity,
        num_streams=args.num_streams,
        c0=args.c0,
        c1=args.c1,
        scheduler_mode=args.scheduler,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(format_results_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
