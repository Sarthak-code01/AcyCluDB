"""Streaming synthetic and CSV point generators."""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterator

Record = tuple[int, float, tuple[float, float]]


def synthetic(count: int = 5000, seed: int = 42) -> Iterator[Record]:
    """Yield `(seq, event_time, (x, y))` from four drifting Gaussian clusters."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    rng = random.Random(seed)
    base_centers = [(-4.0, -4.0), (-4.0, 4.0), (4.0, -4.0), (4.0, 4.0)]
    denom = max(1, count - 1)
    for seq in range(count):
        progress = seq / denom
        drift_x = 1.5 * progress
        drift_y = -1.0 * progress
        cx, cy = base_centers[seq % 4]
        x = rng.gauss(cx + drift_x, 0.45)
        y = rng.gauss(cy + drift_y, 0.45)
        yield (seq, float(seq), (x, y))


def read_csv(path: str | Path) -> Iterator[Record]:
    """Stream rows lazily from a CSV containing `x`, `y`, and optional `event_time`."""
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "x" not in reader.fieldnames or "y" not in reader.fieldnames:
            raise ValueError(f"CSV {p} must contain 'x' and 'y' header columns")
        has_time = "event_time" in reader.fieldnames
        for seq, row in enumerate(reader):
            x = float(row["x"])
            y = float(row["y"])
            t = float(row["event_time"]) if (has_time and row["event_time"] != "") else float(seq)
            yield (seq, t, (x, y))
