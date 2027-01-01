"""Reproducible finite workloads: separated, overlap, drift, outliers, and UCI seeds."""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

DEFAULT_SEEDS_PATH = Path(__file__).resolve().parent.parent / "data" / "seeds_dataset.txt"
WORKLOAD_NAMES = ("separated", "overlap", "drift", "outliers", "seeds")


def _load_seeds(seed: int, seeds_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(seeds_path) if seeds_path is not None else DEFAULT_SEEDS_PATH
    raw_rows: list[tuple[float, float, int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 8:
                raise ValueError(f"Expected 8 columns in {path}, got {len(parts)}")
            area = float(parts[0])
            asym = float(parts[5])
            label = int(float(parts[7])) - 1
            raw_rows.append((area, asym, label))

    n = len(raw_rows)
    if n == 0:
        raise ValueError(f"Empty seeds dataset at {path}")

    mean_a = sum(r[0] for r in raw_rows) / n
    mean_s = sum(r[1] for r in raw_rows) / n
    std_a = math.sqrt(sum((r[0] - mean_a) ** 2 for r in raw_rows) / n) or 1.0
    std_s = math.sqrt(sum((r[1] - mean_s) ** 2 for r in raw_rows) / n) or 1.0

    standardized = [((a - mean_a) / std_a, (s - mean_s) / std_s, lbl) for a, s, lbl in raw_rows]
    rng = random.Random(seed)
    rng.shuffle(standardized)

    records = [(seq, float(seq), (x, y)) for seq, (x, y, _) in enumerate(standardized)]
    labels = [lbl for _, _, lbl in standardized]
    return {"name": "seeds", "records": records, "labels": labels, "k": 3}


def load(
    name: str,
    count: int = 2000,
    seed: int = 42,
    seeds_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load named benchmark workload returning records, ground-truth labels, and macro k."""
    if name not in WORKLOAD_NAMES:
        raise ValueError(f"Unknown workload {name!r}; choose from {WORKLOAD_NAMES}")
    if name == "seeds":
        return _load_seeds(seed=seed, seeds_path=seeds_path)
    if count <= 0:
        raise ValueError(f"count must be > 0, got {count}")

    rng = random.Random(seed)
    records: list[tuple[int, float, tuple[float, float]]] = []
    labels: list[int] = []

    if name == "separated":
        centers = [(-6.0, -6.0), (-6.0, 6.0), (6.0, -6.0), (6.0, 6.0)]
        sigma = 0.5
        for seq in range(count):
            c = rng.randrange(4)
            cx, cy = centers[c]
            records.append((seq, float(seq), (rng.gauss(cx, sigma), rng.gauss(cy, sigma))))
            labels.append(c)
    elif name == "overlap":
        centers = [(-1.5, -1.5), (-1.5, 1.5), (1.5, -1.5), (1.5, 1.5)]
        sigma = 1.15
        for seq in range(count):
            c = rng.randrange(4)
            cx, cy = centers[c]
            records.append((seq, float(seq), (rng.gauss(cx, sigma), rng.gauss(cy, sigma))))
            labels.append(c)
    elif name == "drift":
        early = [(-5.0, -5.0), (-5.0, 5.0), (5.0, -5.0), (5.0, 5.0)]
        late = [(-2.0, 0.0), (2.0, 0.0), (0.0, -6.0), (0.0, 6.0)]
        half = count // 2
        sigma = 0.6
        for seq in range(count):
            c = rng.randrange(4)
            cx, cy = early[c] if seq < half else late[c]
            records.append((seq, float(seq), (rng.gauss(cx, sigma), rng.gauss(cy, sigma))))
            labels.append(c)
    elif name == "outliers":
        centers = [(-5.0, -5.0), (-5.0, 5.0), (5.0, -5.0), (5.0, 5.0)]
        sigma = 0.55
        for seq in range(count):
            if rng.random() < 0.08:
                pt = (rng.uniform(-12.0, 12.0), rng.uniform(-12.0, 12.0))
                lbl = 4
            else:
                lbl = rng.randrange(4)
                cx, cy = centers[lbl]
                pt = (rng.gauss(cx, sigma), rng.gauss(cy, sigma))
            records.append((seq, float(seq), pt))
            labels.append(lbl)

    return {"name": name, "records": records, "labels": labels, "k": 4}
