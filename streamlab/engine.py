"""Online micro-cluster archive engine with LRU-half archiving and coordinated checkpointing."""
from __future__ import annotations

import math
import uuid
from typing import Any, Callable, Protocol, Sequence

from streamlab.model import MicroCluster, dist_sq, validate_point, validate_time


class ArchiveSink(Protocol):
    def write_batch(
        self,
        run_id: str,
        receipt_id: str,
        rows: list[dict[str, Any]],
        checkpoint: dict[str, Any] | None = None,
    ) -> bool: ...


class Engine:
    """Maintains up to `q` active micro-clusters and archives disjoint fragments per time bucket.

    Note: Engine's LRU-half summary archiving policy is strictly separate from Algorithm HALF.
    """

    def __init__(
        self,
        run_id: str,
        archive: ArchiveSink,
        capacity: int = 32,
        bucket_width: float = 1000.0,
        dim: int = 2,
        checkpoint_meta_fn: Callable[[], dict[str, Any]] | None = None,
        enable_checkpoints: bool = True,
    ) -> None:
        if capacity < 2:
            raise ValueError(f"cluster_capacity must be >= 2, got {capacity}")
        if bucket_width <= 0:
            raise ValueError(f"bucket_width must be > 0, got {bucket_width}")
        self.run_id = str(run_id)
        self.archive = archive
        self.capacity = int(capacity)
        self.bucket_width = float(bucket_width)
        self.dim = int(dim)
        self._checkpoint_meta_fn = checkpoint_meta_fn
        self.enable_checkpoints = bool(enable_checkpoints)

        self.active: list[MicroCluster] = []
        self.current_bucket: int | None = None
        self.last_time: float | None = None
        self.last_seq: int = -1
        self.next_cluster_id: int = 1

        self.processed: int = 0
        self.peak_active: int = 0
        self.submitted_rows: int = 0
        self.submitted_sse: float = 0.0
        self.batches_written: int = 0

        # Pending batch retained across transient archive errors:
        # (receipt_id, clusters_to_archive, remaining_active, checkpoint_payload)
        self._pending: tuple[str, list[MicroCluster], list[MicroCluster], dict[str, Any] | None] | None = None

    def _build_checkpoint(
        self,
        remaining_active: list[MicroCluster],
        checkpoint_seq: int,
        checkpoint_time: float,
        projected_submitted_rows: int,
        projected_submitted_sse: float,
    ) -> dict[str, Any] | None:
        if not self.enable_checkpoints:
            return None
        queue_meta = self._checkpoint_meta_fn() if self._checkpoint_meta_fn else {}
        engine_meta = {
            "next_cluster_id": self.next_cluster_id,
            "current_bucket": self.current_bucket,
            "processed": self.processed,
            "peak_active": self.peak_active,
            "submitted_rows": projected_submitted_rows,
            "submitted_sse": projected_submitted_sse,
            "batches_written": self.batches_written + 1,
            "dim": self.dim,
            "bucket_width": self.bucket_width,
        }
        return {
            "last_seq": int(checkpoint_seq),
            "event_time": float(checkpoint_time),
            "active_clusters": [c.to_dict() for c in remaining_active],
            "queue_meta": {"queue": queue_meta, "engine": engine_meta},
        }

    def _commit_pending(self) -> None:
        if self._pending is None:
            return
        receipt_id, to_archive, remaining_active, checkpoint = self._pending
        rows = [c.record() for c in to_archive]
        self.archive.write_batch(self.run_id, receipt_id, rows, checkpoint=checkpoint)
        self.submitted_rows += len(to_archive)
        self.submitted_sse += sum(c.sse for c in to_archive)
        self.batches_written += 1
        self.active = remaining_active
        self._pending = None

    def _persist(self, to_archive: list[MicroCluster], remaining_active: list[MicroCluster]) -> None:
        if not to_archive:
            return
        receipt_id = str(uuid.uuid4())
        proj_rows = self.submitted_rows + len(to_archive)
        proj_sse = self.submitted_sse + sum(c.sse for c in to_archive)
        ckpt_time = self.last_time if self.last_time is not None else 0.0
        checkpoint = self._build_checkpoint(
            remaining_active=remaining_active,
            checkpoint_seq=self.last_seq,
            checkpoint_time=ckpt_time,
            projected_submitted_rows=proj_rows,
            projected_submitted_sse=proj_sse,
        )
        self._pending = (receipt_id, to_archive, remaining_active, checkpoint)
        self._commit_pending()

    def retry_pending(self) -> None:
        """Retry an interrupted archive batch with its original receipt_id."""
        self._commit_pending()

    def _admission_radius(self, target_idx: int) -> float:
        target = self.active[target_idx]
        if target.n > 1:
            return 2.0 * target.radius
        if len(self.active) == 1:
            return 0.25
        best_sq = math.inf
        tc = target.centroid
        for i, other in enumerate(self.active):
            if i == target_idx:
                continue
            d2 = dist_sq(tc, other.centroid)
            if d2 < best_sq:
                best_sq = d2
        return min(0.5, math.sqrt(best_sq))

    def process(self, point: Sequence[float], event_time: float, seq: int | None = None) -> None:
        self._commit_pending()
        coords = validate_point(point, dim=self.dim)
        t = validate_time(event_time)

        if self.last_time is not None and t < self.last_time:
            raise ValueError(f"Non-monotone timestamp: {t} < {self.last_time}")

        bucket = int(math.floor(t / self.bucket_width))
        if bucket < 0:
            raise ValueError(f"Negative bucket derived from timestamp {t}")

        if self.current_bucket is not None and bucket != self.current_bucket:
            if self.active:
                self._persist(list(self.active), [])
            self.current_bucket = bucket
        elif self.current_bucket is None:
            self.current_bucket = bucket

        admitted = False
        if self.active:
            best_idx = 0
            best_d2 = dist_sq(coords, self.active[0].centroid)
            for i in range(1, len(self.active)):
                d2 = dist_sq(coords, self.active[i].centroid)
                if d2 < best_d2:
                    best_d2 = d2
                    best_idx = i
            bound = self._admission_radius(best_idx)
            if math.sqrt(best_d2) <= bound:
                self.active[best_idx].update(coords, t)
                admitted = True

        if not admitted:
            if len(self.active) >= self.capacity:
                # Archive least-recently-updated half before creating a new summary.
                ordered = sorted(self.active, key=lambda c: (c.last_time, c.cluster_id))
                half = max(1, len(ordered) // 2)
                to_archive = ordered[:half]
                remaining = ordered[half:]
                self._persist(to_archive, remaining)

            cid = self.next_cluster_id
            self.next_cluster_id += 1
            self.active.append(MicroCluster.from_point(cid, bucket, coords, t, dim=self.dim))

        self.processed += 1
        self.last_time = t
        self.last_seq = int(seq) if seq is not None else (self.last_seq + 1)
        if len(self.active) > self.peak_active:
            self.peak_active = len(self.active)

    def flush(self) -> None:
        self._commit_pending()
        if self.active:
            self._persist(list(self.active), [])

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "last_seq": self.last_seq,
            "event_time": self.last_time if self.last_time is not None else 0.0,
            "active_clusters": [c.to_dict() for c in self.active],
            "engine": {
                "next_cluster_id": self.next_cluster_id,
                "current_bucket": self.current_bucket,
                "processed": self.processed,
                "peak_active": self.peak_active,
                "submitted_rows": self.submitted_rows,
                "submitted_sse": self.submitted_sse,
                "batches_written": self.batches_written,
                "dim": self.dim,
                "bucket_width": self.bucket_width,
            },
        }

    def restore_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore exact Engine state from a persisted `stream_checkpoints` row."""
        self.active = [MicroCluster.from_dict(d) for d in checkpoint.get("active_clusters", [])]
        self.last_seq = int(checkpoint["last_seq"])
        self.last_time = float(checkpoint["event_time"]) if self.last_seq >= 0 else None
        qmeta = checkpoint.get("queue_meta", {})
        emeta = qmeta.get("engine", checkpoint.get("engine", {}))
        self.next_cluster_id = int(emeta.get("next_cluster_id", self.next_cluster_id))
        cb = emeta.get("current_bucket")
        self.current_bucket = int(cb) if cb is not None else None
        self.processed = int(emeta.get("processed", 0))
        self.peak_active = int(emeta.get("peak_active", len(self.active)))
        self.submitted_rows = int(emeta.get("submitted_rows", 0))
        self.submitted_sse = float(emeta.get("submitted_sse", 0.0))
        self.batches_written = int(emeta.get("batches_written", 0))
        self._pending = None
