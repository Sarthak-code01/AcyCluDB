"""Deterministic weighted Lloyd k-means, summary SSE, and Adjusted Rand Index (ARI)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from streamlab.model import MicroCluster, dist_sq


def centers_for(
    points: Sequence[Sequence[float]],
    k: int,
    weights: Sequence[float] | None = None,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> list[tuple[float, ...]]:
    """Run deterministic weighted Lloyd k-means with farthest-first initialization."""
    n = len(points)
    if n == 0 or k <= 0:
        return []
    dim = len(points[0])
    w = [1.0] * n if weights is None else [float(v) for v in weights]
    if len(w) != n:
        raise ValueError("weights length must match points length")

    # Deterministic first center: heaviest point, tie-broken by coordinates then index.
    first_idx = max(range(n), key=lambda i: (w[i], tuple(-x for x in points[i]), -i))
    centers: list[list[float]] = [list(points[first_idx])]
    chosen = {first_idx}

    while len(centers) < min(k, n):
        best_idx = -1
        best_score = -1.0
        for i in range(n):
            if i in chosen:
                continue
            min_d2 = min(dist_sq(points[i], c) for c in centers)
            if min_d2 > best_score:
                best_score = min_d2
                best_idx = i
        if best_idx < 0:
            break
        chosen.add(best_idx)
        centers.append(list(points[best_idx]))

    k_eff = len(centers)
    for _ in range(max_iter):
        sums = [[0.0] * dim for _ in range(k_eff)]
        wsums = [0.0] * k_eff
        for pt, wt in zip(points, w):
            best_c = 0
            best_d2 = dist_sq(pt, centers[0])
            for c_idx in range(1, k_eff):
                d2 = dist_sq(pt, centers[c_idx])
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c_idx
            wsums[best_c] += wt
            for d in range(dim):
                sums[best_c][d] += pt[d] * wt

        shift_sq = 0.0
        for c_idx in range(k_eff):
            if wsums[c_idx] > 0.0:
                new_c = [s / wsums[c_idx] for s in sums[c_idx]]
                shift_sq = max(shift_sq, dist_sq(centers[c_idx], new_c))
                centers[c_idx] = new_c
        if shift_sq <= tol:
            break

    return [tuple(c) for c in centers]


def _comb2(v: int) -> int:
    return v * (v - 1) // 2


def adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Compute exact Adjusted Rand Index (Hubert & Arabie 1985)."""
    n = len(labels_true)
    if n != len(labels_pred):
        raise ValueError("Label sequences must have identical length")
    if n < 2:
        return 1.0

    contingency = Counter(zip(labels_true, labels_pred))
    row_sums = Counter(labels_true)
    col_sums = Counter(labels_pred)

    sum_comb_c = sum(_comb2(v) for v in contingency.values())
    sum_comb_a = sum(_comb2(v) for v in row_sums.values())
    sum_comb_b = sum(_comb2(v) for v in col_sums.values())
    total_pairs = _comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) < 1e-15:
        return 1.0 if sum_comb_c == expected else 0.0
    return (sum_comb_c - expected) / denom


def score(
    points: Sequence[Sequence[float]],
    labels: Sequence[int] | None,
    centers: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Evaluate macro centers on raw points, returning SSE, ARI, and centers."""
    if not points or not centers:
        return {"sse": 0.0, "ari": None, "centers": [list(c) for c in centers]}
    total_sse = 0.0
    preds: list[int] = []
    for pt in points:
        best_c = 0
        best_d2 = dist_sq(pt, centers[0])
        for i in range(1, len(centers)):
            d2 = dist_sq(pt, centers[i])
            if d2 < best_d2:
                best_d2 = d2
                best_c = i
        total_sse += best_d2
        preds.append(best_c)
    ari = adjusted_rand_index(labels, preds) if labels is not None else None
    return {"sse": total_sse, "ari": ari, "centers": [list(c) for c in centers]}


def summary_sse(items: Sequence[MicroCluster | dict[str, Any]]) -> float:
    """Compute exact sum of within-summary SSE over MicroClusters or DB row dicts."""
    total = 0.0
    for item in items:
        if isinstance(item, MicroCluster):
            total += item.sse
        else:
            n = float(item["n"])
            ls_vec = item.get("ls_vec")
            ss_vec = item.get("ss_vec")
            if ls_vec is not None and ss_vec is not None:
                sse = sum(max(0.0, float(s) - (float(l) * float(l)) / n) for l, s in zip(ls_vec, ss_vec))
            else:
                ls_x, ls_y = float(item["ls_x"]), float(item["ls_y"])
                ss_x, ss_y = float(item["ss_x"]), float(item["ss_y"])
                sse = max(0.0, ss_x - (ls_x * ls_x) / n) + max(0.0, ss_y - (ls_y * ls_y) / n)
            total += sse
    return total
