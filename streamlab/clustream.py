"""Reference CluStream online maintenance and pyramidal timeframe snapshots (Aggarwal et al., VLDB 2003)."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Sequence

from streamlab import quality, workloads
from streamlab.model import MicroCluster, dist_sq, validate_point, validate_time

_STD_NORM = NormalDist(0.0, 1.0)


@dataclass
class Snapshot:
    clock: int
    order: int
    event_time: float
    clusters: list[MicroCluster]


class PyramidalSnapshots:
    """Pyramidal time-frame snapshot store retaining `alpha**l + 1` snapshots per order."""

    def __init__(self, alpha: int = 2, l: int = 2, tick: int = 32) -> None:
        if alpha < 2:
            raise ValueError(f"alpha must be >= 2, got {alpha}")
        if l < 1:
            raise ValueError(f"l must be >= 1, got {l}")
        if tick < 1:
            raise ValueError(f"tick must be >= 1, got {tick}")
        self.alpha = int(alpha)
        self.l = int(l)
        self.tick = int(tick)
        self.max_per_order = (self.alpha ** self.l) + 1
        self.arrivals: int = 0
        self.clock: int = 0
        self.orders: dict[int, list[Snapshot]] = {}
        self.total_stored: int = 0

    def maybe_capture(self, event_time: float, active_clusters: Sequence[MicroCluster]) -> bool:
        """Capture a snapshot every `tick` arrivals at the highest pyramidal order dividing clock."""
        self.arrivals += 1
        if self.arrivals % self.tick != 0:
            return False

        self.clock += 1
        order = 0
        while self.clock % (self.alpha ** (order + 1)) == 0:
            order += 1

        snap = Snapshot(
            clock=self.clock,
            order=order,
            event_time=float(event_time),
            clusters=[c.copy() for c in active_clusters],
        )
        bucket = self.orders.setdefault(order, [])
        bucket.append(snap)
        if len(bucket) > self.max_per_order:
            bucket.pop(0)
        self.total_stored += 1
        return True

    def all_snapshots(self) -> list[Snapshot]:
        snaps: list[Snapshot] = []
        for lst in self.orders.values():
            snaps.extend(lst)
        snaps.sort(key=lambda s: (s.event_time, s.clock))
        return snaps

    def count(self) -> int:
        return sum(len(lst) for lst in self.orders.values())

    def latest_at_or_before(self, target_time: float) -> Snapshot | None:
        candidates = [s for s in self.all_snapshots() if s.event_time <= target_time]
        if not candidates:
            return None
        return candidates[-1]

    def horizon(
        self,
        current_clusters: Sequence[MicroCluster],
        current_time: float,
        length: float,
    ) -> dict[str, Any]:
        """Subtract latest retained snapshot at or before `current_time - length` via lineage IDs."""
        if length < 0:
            raise ValueError(f"Horizon length must be >= 0, got {length}")
        requested_start = float(current_time) - float(length)
        snap = self.latest_at_or_before(requested_start)

        if snap is None:
            diff_clusters = [c.copy() for c in current_clusters]
            actual_start = 0.0
            snap_clock = None
        else:
            actual_start = snap.event_time
            snap_clock = snap.clock
            # Map each snapshot micro-cluster by its constituent IDs.
            snap_entries = [(set(sc.idlist), sc) for sc in snap.clusters]
            diff_clusters = []
            for cur in current_clusters:
                cur_ids = set(cur.idlist)
                n = cur.n
                ls = list(cur.ls)
                ss = list(cur.ss)
                lt = cur.lt
                st = cur.st
                matched_any = False
                for s_ids, sc in snap_entries:
                    if s_ids.issubset(cur_ids):
                        matched_any = True
                        n -= sc.n
                        for i in range(len(ls)):
                            ls[i] -= sc.ls[i]
                            ss[i] -= sc.ss[i]
                        lt -= sc.lt
                        st -= sc.st
                if n <= 0:
                    continue
                if matched_any:
                    mean = [l_i / n for l_i in ls]
                    m2 = [max(0.0, s_i - (l_i * l_i) / n) for l_i, s_i in zip(ls, ss)]
                    diff_clusters.append(
                        MicroCluster(
                            cluster_id=cur.cluster_id,
                            bucket=cur.bucket,
                            n=n,
                            ls=ls,
                            ss=[max(0.0, v) for v in ss],
                            mean=mean,
                            m2=m2,
                            lt=lt,
                            st=max(0.0, st),
                            first_time=cur.first_time,
                            last_time=cur.last_time,
                            idlist=list(cur.idlist),
                        )
                    )
                else:
                    diff_clusters.append(cur.copy())

        represented_n = sum(c.n for c in diff_clusters)
        return {
            "requested_start": requested_start,
            "actual_start": actual_start,
            "current_time": float(current_time),
            "snapshot_clock": snap_clock,
            "represented_n": represented_n,
            "cluster_count": len(diff_clusters),
            "clusters": diff_clusters,
        }


class CluStream:
    """Reference CluStream online phase with warmup k-means, timestamp relevance, and snapshots."""

    def __init__(
        self,
        q: int = 32,
        warmup: int = 128,
        m: int = 10,
        age_threshold: float = 500.0,
        t_factor: float = 2.0,
        alpha: int = 2,
        l: int = 2,
        tick: int = 32,
        dim: int = 2,
    ) -> None:
        if q < 2:
            raise ValueError(f"q must be >= 2, got {q}")
        if warmup < q:
            raise ValueError(f"warmup ({warmup}) must be >= q ({q})")
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        if age_threshold < 0:
            raise ValueError(f"age_threshold must be >= 0, got {age_threshold}")

        self.q = int(q)
        self.warmup = int(warmup)
        self.m = int(m)
        self.age_threshold = float(age_threshold)
        self.t_factor = float(t_factor)
        self.dim = int(dim)

        self.snapshots = PyramidalSnapshots(alpha=alpha, l=l, tick=tick)
        self._warmup_buf: list[tuple[tuple[float, ...], float]] = []
        self.initialized: bool = False
        self.active: list[MicroCluster] = []
        self.next_cluster_id: int = 1

        self.processed: int = 0
        self.last_time: float = 0.0
        self.merges: int = 0
        self.replacements: int = 0
        self.discarded_n: int = 0

    def relevance(self, cluster: MicroCluster) -> float:
        """Compute CluStream relevance stamp (mean if N < 2m, else normal lower m/(2N) quantile)."""
        mean_t = cluster.lt / cluster.n
        if cluster.n < 2 * self.m:
            return mean_t
        var_t = max(0.0, (cluster.st / cluster.n) - (mean_t * mean_t))
        std_t = math.sqrt(var_t)
        if std_t == 0.0:
            return mean_t
        p = self.m / (2.0 * cluster.n)
        return mean_t + std_t * _STD_NORM.inv_cdf(p)

    def _init_from_warmup(self) -> None:
        if not self._warmup_buf:
            return
        pts = [p for p, _ in self._warmup_buf]
        k_init = min(self.q, len(pts))
        centers = quality.centers_for(pts, k=k_init)
        groups: dict[int, list[tuple[tuple[float, ...], float]]] = {i: [] for i in range(len(centers))}
        for pt, t in self._warmup_buf:
            best = min(range(len(centers)), key=lambda i: dist_sq(pt, centers[i]))
            groups[best].append((pt, t))

        self.active = []
        for idx in sorted(groups):
            members = groups[idx]
            if not members:
                continue
            cid = self.next_cluster_id
            self.next_cluster_id += 1
            mc = MicroCluster.from_point(cid, 0, members[0][0], members[0][1], dim=self.dim)
            for pt, t in members[1:]:
                mc.update(pt, t)
            self.active.append(mc)
        self._warmup_buf.clear()
        self.initialized = True

    def _admission_radius(self, target_idx: int) -> float:
        target = self.active[target_idx]
        if target.n > 1 and target.radius > 0.0:
            return self.t_factor * target.radius
        if len(self.active) == 1:
            return 0.0
        tc = target.centroid
        best_sq = min(
            dist_sq(tc, other.centroid)
            for i, other in enumerate(self.active)
            if i != target_idx
        )
        return math.sqrt(best_sq)

    def process(self, point: Sequence[float], event_time: float) -> None:
        coords = validate_point(point, dim=self.dim)
        t = validate_time(event_time)
        if self.processed > 0 and t < self.last_time:
            raise ValueError(f"Non-monotone timestamp: {t} < {self.last_time}")

        self.processed += 1
        self.last_time = t

        if not self.initialized:
            self._warmup_buf.append((coords, t))
            if len(self._warmup_buf) >= self.warmup:
                self._init_from_warmup()
                self.snapshots.maybe_capture(t, self.active)
            else:
                self.snapshots.arrivals += 1
            return

        best_idx = min(range(len(self.active)), key=lambda i: dist_sq(coords, self.active[i].centroid))
        d = math.sqrt(dist_sq(coords, self.active[best_idx].centroid))
        if d <= self._admission_radius(best_idx):
            self.active[best_idx].update(coords, t)
        else:
            if len(self.active) >= self.q:
                relevances = [(self.relevance(c), i) for i, c in enumerate(self.active)]
                min_rel, oldest_idx = min(relevances, key=lambda pair: (pair[0], self.active[pair[1]].cluster_id))
                if (t - min_rel) > self.age_threshold:
                    removed = self.active.pop(oldest_idx)
                    self.replacements += 1
                    self.discarded_n += removed.n
                else:
                    best_pair = (0, 1)
                    best_pair_d2 = math.inf
                    n_act = len(self.active)
                    for i in range(n_act):
                        ci = self.active[i].centroid
                        for j in range(i + 1, n_act):
                            d2 = dist_sq(ci, self.active[j].centroid)
                            if d2 < best_pair_d2:
                                best_pair_d2 = d2
                                best_pair = (i, j)
                    i, j = best_pair
                    merged = self.active[i].merge(self.active[j])
                    self.active.pop(j)
                    self.active[i] = merged
                    self.merges += 1

            cid = self.next_cluster_id
            self.next_cluster_id += 1
            self.active.append(MicroCluster.from_point(cid, 0, coords, t, dim=self.dim))

        self.snapshots.maybe_capture(t, self.active)

    def finalize_warmup_if_short(self) -> None:
        if not self.initialized and self._warmup_buf:
            self._init_from_warmup()

    def horizon(self, length: float) -> dict[str, Any]:
        self.finalize_warmup_if_short()
        return self.snapshots.horizon(self.active, self.last_time, length)

    def run_records(
        self,
        records: Iterable[tuple[int, float, Sequence[float]]],
        labels: Sequence[int] | None = None,
        k: int = 4,
        horizon_length: float = 500.0,
    ) -> dict[str, Any]:
        pts: list[tuple[float, ...]] = []
        times: list[float] = []
        for _, ev_time, pt in records:
            self.process(pt, ev_time)
            pts.append(tuple(float(v) for v in pt))
            times.append(float(ev_time))
        self.finalize_warmup_if_short()

        global_centers = quality.centers_for(
            [c.centroid for c in self.active],
            k=k,
            weights=[float(c.n) for c in self.active],
        )
        global_quality = quality.score(pts, labels, global_centers)

        h = self.horizon(horizon_length)
        h_clusters: list[MicroCluster] = h["clusters"]
        h_centers = quality.centers_for(
            [c.centroid for c in h_clusters],
            k=k,
            weights=[float(c.n) for c in h_clusters],
        )
        h_pts = [p for p, t in zip(pts, times) if t >= h["actual_start"]]
        h_labels = (
            [lbl for lbl, t in zip(labels, times) if t >= h["actual_start"]]
            if labels is not None
            else None
        )
        h_quality = quality.score(h_pts, h_labels, h_centers)

        return {
            "processed": self.processed,
            "active_clusters": len(self.active),
            "active_n": sum(c.n for c in self.active),
            "merges": self.merges,
            "replacements": self.replacements,
            "discarded_n": self.discarded_n,
            "snapshots_retained": self.snapshots.count(),
            "snapshots_total_captured": self.snapshots.total_stored,
            "global_quality": global_quality,
            "horizon": {
                "length": float(horizon_length),
                "requested_start": h["requested_start"],
                "actual_start": h["actual_start"],
                "represented_n": h["represented_n"],
                "cluster_count": h["cluster_count"],
                "quality": h_quality,
            },
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reference CluStream maintenance and pyramidal horizon query")
    parser.add_argument("--workload", choices=workloads.WORKLOAD_NAMES, default="drift")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=float, default=500.0)
    parser.add_argument("--q", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--output", default="results/baseline.json")
    args = parser.parse_args(argv)

    wl = workloads.load(args.workload, count=args.count, seed=args.seed)
    q_val = args.q if args.q is not None else (16 if args.workload == "seeds" else 32)
    w_val = args.warmup if args.warmup is not None else (64 if args.workload == "seeds" else 128)

    cs = CluStream(q=q_val, warmup=w_val)
    result = cs.run_records(wl["records"], labels=wl["labels"], k=wl["k"], horizon_length=args.horizon)
    result["workload"] = args.workload
    result["seed"] = args.seed

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
