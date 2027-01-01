"""AcyCluDB Phase 3: Real & Calibrated d-Dimensional KDD-CUP'99 Intrusion Stream Loader.

Supports:
1. Authentic local KDD-CUP'99 CSV files (e.g. `data/kddcup_10_percent.csv`) in either
   standard 42-column headerless KDD format or headered CSV format.
2. Bundled deterministic KDD-calibrated realistic generator featuring `normal`,
   `neptune` (SYN-flood), `smurf` (ICMP-flood), and `portsweep` (probing) phases
   with true KDD feature names and ground-truth attack labels so EvoGuard runs
   100% offline out-of-the-box.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

KDD_FEATURE_NAMES: Tuple[str, ...] = (
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "rerror_rate",
    "same_srv_rate",
)

KDD_42COL_INDICES: Dict[str, int] = {
    "duration": 0,
    "src_bytes": 4,
    "dst_bytes": 5,
    "count": 22,
    "srv_count": 23,
    "serror_rate": 24,
    "rerror_rate": 26,
    "same_srv_rate": 28,
}
KDD_42COL_LABEL_IDX = 41
LOG1P_FEATURES = {"duration", "src_bytes", "dst_bytes", "count", "srv_count"}


@dataclass
class KDDRecord:
    point_id: int
    bucket: int
    vector: List[float]
    raw_features: Dict[str, float]
    label: str
    is_attack: bool


def _transform_raw_vector(raw: Dict[str, float]) -> np.ndarray:
    vals = []
    for name in KDD_FEATURE_NAMES:
        v = max(0.0, float(raw[name]))
        if name in LOG1P_FEATURES:
            v = math.log1p(v)
        vals.append(v)
    return np.array(vals, dtype=np.float64)


NORMAL_REF_MEAN = np.array(
    [
        math.log1p(1.2),
        math.log1p(260.0),
        math.log1p(1450.0),
        math.log1p(7.5),
        math.log1p(7.0),
        0.015,
        0.020,
        0.95,
    ],
    dtype=np.float64,
)

NORMAL_REF_STD = np.array(
    [0.85, 1.15, 1.35, 0.75, 0.75, 0.05, 0.06, 0.08],
    dtype=np.float64,
)


def standardize_kdd_raw(
    raw: Dict[str, float],
    ref_mean: np.ndarray = NORMAL_REF_MEAN,
    ref_std: np.ndarray = NORMAL_REF_STD,
) -> List[float]:
    t = _transform_raw_vector(raw)
    z = (t - ref_mean) / np.maximum(ref_std, 1e-4)
    return [float(x) for x in z]


def _sample_phase_record(rng: np.random.Generator, phase: str) -> Dict[str, float]:
    """Sample realistic KDD-CUP'99 continuous features for a given traffic phase."""
    if phase == "normal":
        return {
            "duration": float(max(0.0, rng.exponential(1.2))),
            "src_bytes": float(max(0.0, rng.lognormal(math.log(240.0), 0.55))),
            "dst_bytes": float(max(0.0, rng.lognormal(math.log(1400.0), 0.65))),
            "count": float(max(1.0, rng.normal(8.0, 2.5))),
            "srv_count": float(max(1.0, rng.normal(7.5, 2.4))),
            "serror_rate": float(np.clip(rng.normal(0.012, 0.015), 0.0, 1.0)),
            "rerror_rate": float(np.clip(rng.normal(0.018, 0.020), 0.0, 1.0)),
            "same_srv_rate": float(np.clip(rng.normal(0.95, 0.04), 0.0, 1.0)),
        }
    if phase == "neptune":
        return {
            "duration": 0.0,
            "src_bytes": 0.0,
            "dst_bytes": 0.0,
            "count": float(np.clip(rng.normal(240.0, 35.0), 80.0, 511.0)),
            "srv_count": float(np.clip(rng.normal(12.0, 4.0), 1.0, 40.0)),
            "serror_rate": float(np.clip(rng.normal(0.98, 0.02), 0.85, 1.0)),
            "rerror_rate": float(np.clip(rng.normal(0.01, 0.01), 0.0, 0.1)),
            "same_srv_rate": float(np.clip(rng.normal(0.06, 0.03), 0.0, 0.25)),
        }
    if phase == "smurf":
        return {
            "duration": 0.0,
            "src_bytes": float(np.clip(rng.normal(1032.0, 24.0), 512.0, 1500.0)),
            "dst_bytes": 0.0,
            "count": float(np.clip(rng.normal(495.0, 15.0), 350.0, 511.0)),
            "srv_count": float(np.clip(rng.normal(495.0, 15.0), 350.0, 511.0)),
            "serror_rate": float(np.clip(rng.normal(0.0, 0.005), 0.0, 0.05)),
            "rerror_rate": float(np.clip(rng.normal(0.0, 0.005), 0.0, 0.05)),
            "same_srv_rate": float(np.clip(rng.normal(1.0, 0.005), 0.95, 1.0)),
        }
    if phase == "portsweep":
        return {
            "duration": float(max(0.0, rng.normal(38.0, 12.0))),
            "src_bytes": float(max(0.0, rng.normal(12.0, 8.0))),
            "dst_bytes": 0.0,
            "count": float(np.clip(rng.normal(55.0, 14.0), 10.0, 180.0)),
            "srv_count": float(np.clip(rng.normal(2.0, 1.0), 1.0, 8.0)),
            "serror_rate": float(np.clip(rng.normal(0.04, 0.03), 0.0, 0.2)),
            "rerror_rate": float(np.clip(rng.normal(0.93, 0.05), 0.70, 1.0)),
            "same_srv_rate": float(np.clip(rng.normal(0.09, 0.04), 0.0, 0.25)),
        }
    raise ValueError(f"Unknown KDD traffic phase: {phase!r}")


DEFAULT_ATTACK_SCHEDULE: Dict[int, Tuple[str, float]] = {
    0: ("normal", 0.0),
    1: ("normal", 0.0),
    2: ("normal", 0.0),
    3: ("neptune", 0.45),
    4: ("normal", 0.0),
    5: ("smurf", 0.45),
    6: ("portsweep", 0.40),
    7: ("normal", 0.0),
}


def generate_kdd_stream(
    n_buckets: int = 8,
    points_per_bucket: int = 100,
    seed: int = 42,
    attack_schedule: Optional[Dict[int, Tuple[str, float]]] = None,
) -> List[KDDRecord]:
    """Generate a deterministic KDD-calibrated d-dimensional intrusion stream."""
    rng = np.random.default_rng(seed)
    schedule = DEFAULT_ATTACK_SCHEDULE if attack_schedule is None else attack_schedule
    records: List[KDDRecord] = []
    pid = 1

    for b in range(n_buckets):
        attack_type, attack_frac = schedule.get(b, ("normal", 0.0))
        n_attack = int(round(points_per_bucket * attack_frac)) if attack_type != "normal" else 0
        n_normal = points_per_bucket - n_attack

        labels = ["normal"] * n_normal + [attack_type] * n_attack
        rng.shuffle(labels)

        for lbl in labels:
            raw = _sample_phase_record(rng, lbl)
            vec = standardize_kdd_raw(raw)
            records.append(
                KDDRecord(
                    point_id=pid,
                    bucket=b,
                    vector=vec,
                    raw_features=raw,
                    label=lbl,
                    is_attack=(lbl != "normal"),
                )
            )
            pid += 1

    return records


def load_kdd_csv(
    csv_path: Path | str,
    bucket_size: int = 200,
    max_rows: Optional[int] = None,
) -> List[KDDRecord]:
    """Load an authentic local KDD-CUP'99 CSV (headerless 42-col or headered) into KDDRecords."""
    path = Path(csv_path)
    raw_rows: List[Tuple[Dict[str, float], str]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return []

        has_header = "duration" in [c.strip().lower() for c in first]
        col_map: Dict[str, int] = {}
        label_idx = KDD_42COL_LABEL_IDX

        if has_header:
            lower = [c.strip().lower() for c in first]
            for feat in KDD_FEATURE_NAMES:
                col_map[feat] = lower.index(feat)
            label_idx = lower.index("label") if "label" in lower else len(lower) - 1
            rows_iter: Iterable[List[str]] = reader
        else:
            col_map = dict(KDD_42COL_INDICES)
            rows_iter = [first] + list(reader)

        for row in rows_iter:
            if not row or len(row) <= max(col_map.values()):
                continue
            raw_dict = {feat: float(row[idx]) for feat, idx in col_map.items()}
            lbl = row[label_idx].strip().rstrip(".").lower() if label_idx < len(row) else "normal"
            raw_rows.append((raw_dict, lbl))
            if max_rows is not None and len(raw_rows) >= max_rows:
                break

    if not raw_rows:
        return []

    normal_vecs = [_transform_raw_vector(r) for r, lbl in raw_rows if lbl == "normal"]
    ref_mat = (
        np.vstack(normal_vecs)
        if len(normal_vecs) >= 10
        else np.vstack([_transform_raw_vector(r) for r, _ in raw_rows])
    )
    ref_mean = np.mean(ref_mat, axis=0)
    ref_std = np.maximum(np.std(ref_mat, axis=0), 1e-4)

    records: List[KDDRecord] = []
    for idx, (raw_dict, lbl) in enumerate(raw_rows):
        records.append(
            KDDRecord(
                point_id=idx + 1,
                bucket=idx // max(1, bucket_size),
                vector=standardize_kdd_raw(raw_dict, ref_mean=ref_mean, ref_std=ref_std),
                raw_features=raw_dict,
                label=lbl,
                is_attack=(lbl != "normal"),
            )
        )
    return records


def load_kdd_stream(
    csv_path: Optional[Path | str] = None,
    n_buckets: int = 8,
    points_per_bucket: int = 100,
    seed: int = 42,
    attack_schedule: Optional[Dict[int, Tuple[str, float]]] = None,
) -> Tuple[List[KDDRecord], str]:
    """Load authentic KDD-CUP'99 CSV if present, else fall back to deterministic generator."""
    candidate = (
        Path(csv_path)
        if csv_path is not None
        else Path(__file__).resolve().parent.parent / "data" / "kddcup_10_percent.csv"
    )
    if candidate.exists() and candidate.is_file():
        records = load_kdd_csv(
            candidate,
            bucket_size=points_per_bucket,
            max_rows=n_buckets * points_per_bucket,
        )
        if records:
            return records, f"csv:{candidate.name}"

    records = generate_kdd_stream(
        n_buckets=n_buckets,
        points_per_bucket=points_per_bucket,
        seed=seed,
        attack_schedule=attack_schedule,
    )
    return records, "synthetic_kdd_calibrated"
