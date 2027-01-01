"""Micro-cluster statistical summaries with Welford numerical stability (2D and d-D)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

MAX_COORD = 1e6


def validate_point(
    point: Sequence[float],
    dim: int | None = 2,
    max_abs: float = MAX_COORD,
) -> tuple[float, ...]:
    """Validate coordinate tuple: finite floats, bounded magnitude, valid dimensionality."""
    if isinstance(point, (str, bytes)) or not isinstance(point, Sequence):
        raise ValueError("Point must be a numeric sequence")
    if len(point) < 2:
        raise ValueError(f"Point dimensionality must be >= 2, got {len(point)}")
    if dim is not None and len(point) != dim:
        raise ValueError(f"Expected {dim}-D point, got {len(point)}-D")
    coords: list[float] = []
    for v in point:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Non-numeric coordinate: {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite coordinate: {v!r}")
        if abs(fv) > max_abs:
            raise ValueError(f"Coordinate magnitude {abs(fv)} exceeds limit {max_abs}")
        coords.append(fv)
    return tuple(coords)


def validate_time(event_time: float) -> float:
    """Validate finite numeric timestamp."""
    if isinstance(event_time, bool) or not isinstance(event_time, (int, float)):
        raise ValueError(f"Non-numeric timestamp: {event_time!r}")
    t = float(event_time)
    if not math.isfinite(t):
        raise ValueError(f"Non-finite timestamp: {event_time!r}")
    return t


def dist_sq(a: Sequence[float], b: Sequence[float]) -> float:
    """Squared Euclidean distance between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Dimension mismatch: {len(a)} vs {len(b)}")
    total = 0.0
    for x, y in zip(a, b):
        d = x - y
        total += d * d
    return total


@dataclass
class MicroCluster:
    """Cluster Feature (CF) vector with Welford mean/M2 for stable variance and SSE."""

    cluster_id: int
    bucket: int
    n: int
    ls: list[float]
    ss: list[float]
    mean: list[float]
    m2: list[float]
    lt: float
    st: float
    first_time: float
    last_time: float
    idlist: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.idlist:
            self.idlist = [int(self.cluster_id)]

    @classmethod
    def from_point(
        cls,
        cluster_id: int,
        bucket: int,
        point: Sequence[float],
        event_time: float,
        dim: int | None = None,
    ) -> MicroCluster:
        coords = validate_point(point, dim=dim)
        t = validate_time(event_time)
        ls = list(coords)
        ss = [x * x for x in coords]
        mean = list(coords)
        m2 = [0.0 for _ in coords]
        return cls(
            cluster_id=int(cluster_id),
            bucket=int(bucket),
            n=1,
            ls=ls,
            ss=ss,
            mean=mean,
            m2=m2,
            lt=t,
            st=t * t,
            first_time=t,
            last_time=t,
            idlist=[int(cluster_id)],
        )

    @property
    def dim(self) -> int:
        return len(self.ls)

    @property
    def centroid(self) -> tuple[float, ...]:
        return tuple(self.mean)

    @property
    def sse(self) -> float:
        return max(0.0, sum(self.m2))

    @property
    def radius(self) -> float:
        if self.n <= 1:
            return 0.0
        return math.sqrt(max(0.0, sum(self.m2) / self.n))

    @property
    def mean_time(self) -> float:
        return self.lt / self.n

    def update(self, point: Sequence[float], event_time: float) -> None:
        coords = validate_point(point, dim=self.dim)
        t = validate_time(event_time)
        self.n += 1
        inv_n = 1.0 / self.n
        for i, x in enumerate(coords):
            self.ls[i] += x
            self.ss[i] += x * x
            delta = x - self.mean[i]
            self.mean[i] += delta * inv_n
            delta2 = x - self.mean[i]
            self.m2[i] += delta * delta2
        self.lt += t
        self.st += t * t
        if t < self.first_time:
            self.first_time = t
        if t > self.last_time:
            self.last_time = t

    def merge(self, other: MicroCluster) -> MicroCluster:
        """Return a new MicroCluster combining moments and Welford M2 via Chan's formula."""
        if self.dim != other.dim:
            raise ValueError(f"Cannot merge clusters of dim {self.dim} and {other.dim}")
        n1, n2 = self.n, other.n
        n = n1 + n2
        ls = [a + b for a, b in zip(self.ls, other.ls)]
        ss = [a + b for a, b in zip(self.ss, other.ss)]
        mean: list[float] = []
        m2: list[float] = []
        factor = (n1 * n2) / n
        w2 = n2 / n
        for i in range(self.dim):
            delta = other.mean[i] - self.mean[i]
            mean.append(self.mean[i] + delta * w2)
            m2.append(self.m2[i] + other.m2[i] + delta * delta * factor)
        merged_ids = sorted(set(self.idlist) | set(other.idlist))
        return MicroCluster(
            cluster_id=min(self.cluster_id, other.cluster_id),
            bucket=min(self.bucket, other.bucket),
            n=n,
            ls=ls,
            ss=ss,
            mean=mean,
            m2=m2,
            lt=self.lt + other.lt,
            st=self.st + other.st,
            first_time=min(self.first_time, other.first_time),
            last_time=max(self.last_time, other.last_time),
            idlist=merged_ids,
        )

    def copy(self) -> MicroCluster:
        return MicroCluster(
            cluster_id=self.cluster_id,
            bucket=self.bucket,
            n=self.n,
            ls=list(self.ls),
            ss=list(self.ss),
            mean=list(self.mean),
            m2=list(self.m2),
            lt=self.lt,
            st=self.st,
            first_time=self.first_time,
            last_time=self.last_time,
            idlist=list(self.idlist),
        )

    def record(self) -> dict[str, Any]:
        """Return a PostgreSQL-ready dictionary matching `micro_clusters` columns."""
        return {
            "cluster_id": int(self.cluster_id),
            "bucket": int(self.bucket),
            "n": int(self.n),
            "ls_x": float(self.ls[0]),
            "ls_y": float(self.ls[1]),
            "ss_x": float(self.ss[0]),
            "ss_y": float(self.ss[1]),
            "ls_vec": [float(v) for v in self.ls],
            "ss_vec": [float(v) for v in self.ss],
            "lt": float(self.lt),
            "st": float(self.st),
            "first_time": float(self.first_time),
            "last_time": float(self.last_time),
            "idlist": [int(i) for i in self.idlist],
        }

    def to_dict(self) -> dict[str, Any]:
        """Full lossless serialization including Welford mean/M2 for checkpoint recovery."""
        return {
            "cluster_id": int(self.cluster_id),
            "bucket": int(self.bucket),
            "n": int(self.n),
            "ls": [float(v) for v in self.ls],
            "ss": [float(v) for v in self.ss],
            "mean": [float(v) for v in self.mean],
            "m2": [float(v) for v in self.m2],
            "lt": float(self.lt),
            "st": float(self.st),
            "first_time": float(self.first_time),
            "last_time": float(self.last_time),
            "idlist": [int(i) for i in self.idlist],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MicroCluster:
        return cls(
            cluster_id=int(data["cluster_id"]),
            bucket=int(data["bucket"]),
            n=int(data["n"]),
            ls=[float(v) for v in data["ls"]],
            ss=[float(v) for v in data["ss"]],
            mean=[float(v) for v in data["mean"]],
            m2=[float(v) for v in data["m2"]],
            lt=float(data["lt"]),
            st=float(data["st"]),
            first_time=float(data["first_time"]),
            last_time=float(data["last_time"]),
            idlist=[int(i) for i in data.get("idlist", [int(data["cluster_id"])])],
        )


def merge_cost(a: MicroCluster, b: MicroCluster) -> float:
    """Exact added within-summary SSE from merging micro-clusters a and b."""
    return ((a.n * b.n) / (a.n + b.n)) * dist_sq(a.centroid, b.centroid)
