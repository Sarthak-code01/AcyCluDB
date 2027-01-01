"""Buffer policy factory, CLI integration helpers, and Phase 1 HalfQueue adapter."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

from streamlab.buffers.base import StreamBuffer
from streamlab.buffers.buffered_head import BufferedHead, HalfBuffer, StaticPartitionedHalf
from streamlab.buffers.learned_half import LearnedBufferedHead, LearnedHalfQueue
from streamlab.buffers.lru_baseline import LRUBuffer


BUFFER_POLICIES: Tuple[str, ...] = (
    "half",
    "lru",
    "static_half",
    "buffered_head",
    "buffered_head_relaxed",
    "learned_half",
    "learned_buffered_head",
)


def create_buffer(
    policy: str = "half",
    capacity: int = 128,
    num_streams: int = 1,
    store: Optional[Any] = None,
    **kwargs: Any,
) -> StreamBuffer:
    """Instantiate a ``StreamBuffer`` by policy name."""
    key = policy.strip().lower()
    if key == "half":
        if num_streams != 1:
            return BufferedHead(capacity=capacity, num_streams=num_streams, store=store, relaxed=False, **kwargs)
        return HalfBuffer(capacity=capacity, store=store, **kwargs)
    if key == "lru":
        return LRUBuffer(capacity=capacity, num_streams=num_streams, store=store, **kwargs)
    if key == "static_half":
        return StaticPartitionedHalf(capacity=capacity, num_streams=num_streams, store=store, **kwargs)
    if key == "buffered_head":
        return BufferedHead(capacity=capacity, num_streams=num_streams, store=store, relaxed=False, **kwargs)
    if key == "buffered_head_relaxed":
        return BufferedHead(capacity=capacity, num_streams=num_streams, store=store, relaxed=True, **kwargs)
    if key == "learned_half":
        if num_streams != 1:
            return LearnedBufferedHead(capacity=capacity, num_streams=num_streams, store=store, **kwargs)
        return LearnedHalfQueue(capacity=capacity, store=store, **kwargs)
    if key == "learned_buffered_head":
        return LearnedBufferedHead(capacity=capacity, num_streams=num_streams, store=store, **kwargs)
    raise ValueError(
        f"Unknown buffer policy {policy!r}. Supported policies: {', '.join(BUFFER_POLICIES)}"
    )


def add_buffer_policy_arguments(
    parser: argparse.ArgumentParser,
    *,
    allow_all: bool = False,
    default: str = "half",
) -> None:
    """Add ``--buffer-policy`` cleanly to an ``argparse.ArgumentParser``."""
    choices = list(BUFFER_POLICIES) + (["all"] if allow_all else [])
    parser.add_argument(
        "--buffer-policy",
        default=default,
        choices=choices,
        help=f"Spilling buffer policy (default: {default}).",
    )


class HalfQueueAdapter:
    """Drop-in compatibility wrapper exposing Phase 1 ``HalfQueue`` methods & telemetry over any Phase 2 ``StreamBuffer``.

    Supports:
      - Core operations: ``push(item)``, ``pop()``, ``__len__()``, ``__bool__()``, ``empty()``, ``is_empty()``
      - Phase 1 lifecycle: ``check()``, ``flush_pending()``, ``state_meta()``, ``restore_meta(meta)``
      - Complete Phase 1 & Phase 2 telemetry properties: ``ram_count``, ``disk_count``, ``total_count``,
        ``disk_blocks``, ``peak_ram``, ``peak_disk``, ``peak_total``, ``spill_writes``, ``spill_reads``,
        ``tuples_written``, ``tuples_read``, ``thrash_count``, ``max_writes_per_item``, ``extended_io_cost()``,
        ``metrics()``, ``stats()``, ``summary()``.
    """

    def __init__(
        self,
        policy: str = "half",
        capacity: int = 128,
        store: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        self.policy = policy
        self.capacity = int(capacity)
        self.buffer: StreamBuffer = create_buffer(
            policy=policy,
            capacity=capacity,
            num_streams=1,
            store=store,
            **kwargs,
        )

    # --- Core queue operations ---

    def push(self, item: Any) -> None:
        self.buffer.enqueue(0, item)

    def pop(self) -> Any:
        return self.buffer.dequeue(0)

    def __len__(self) -> int:
        return len(self.buffer)

    def __bool__(self) -> bool:
        return len(self.buffer) > 0

    def empty(self) -> bool:
        return len(self.buffer) == 0

    def is_empty(self) -> bool:
        return len(self.buffer) == 0

    def check(self) -> bool:
        self.buffer.check_invariants()
        return True

    def flush_pending(self) -> int:
        return 0

    def state_meta(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "capacity": self.capacity,
            "ram_count": self.ram_count,
            "disk_count": self.disk_count,
            "disk_blocks": self.disk_blocks,
            "resident": self.ram_count,
            "spilled": self.disk_count,
            "spill_writes": self.spill_writes,
            "spill_reads": self.spill_reads,
            "tuples_written": self.tuples_written,
            "tuples_read": self.tuples_read,
            "thrash_count": self.thrash_count,
            "peak_ram": self.peak_ram,
            "peak_disk": self.peak_disk,
            "peak_total": self.peak_total,
            "peak_resident_tuples": self.peak_resident_tuples,
        }

    def restore_meta(self, meta: Optional[Dict[str, Any]]) -> None:
        if not meta:
            return
        self.buffer.telemetry.extra["restored_meta"] = dict(meta)

    def extended_io_cost(self, c0: float = 1.0, c1: float = 0.05) -> float:
        return self.buffer.extended_io_cost(c0=c0, c1=c1)

    def metrics(self, c0: float = 1.0, c1: float = 0.05) -> Dict[str, Any]:
        return self.buffer.metrics(c0=c0, c1=c1)

    def stats(self) -> Dict[str, Any]:
        return self.metrics()

    def summary(self) -> Dict[str, Any]:
        return self.metrics()

    def to_dict(self) -> Dict[str, Any]:
        return self.metrics()

    # --- Current occupancy properties ---

    @property
    def ram_count(self) -> int:
        return self.buffer.resident_count()

    @property
    def mem_count(self) -> int:
        return self.buffer.resident_count()

    @property
    def memory_count(self) -> int:
        return self.buffer.resident_count()

    @property
    def in_ram(self) -> int:
        return self.buffer.resident_count()

    @property
    def in_memory(self) -> int:
        return self.buffer.resident_count()

    @property
    def resident(self) -> int:
        return self.buffer.resident_count()

    @property
    def resident_count(self) -> int:
        return self.buffer.resident_count()

    @property
    def ram(self) -> int:
        return self.buffer.resident_count()

    @property
    def disk_count(self) -> int:
        return self.buffer.spilled_count()

    @property
    def spilled_count(self) -> int:
        return self.buffer.spilled_count()

    @property
    def on_disk(self) -> int:
        return self.buffer.spilled_count()

    @property
    def spilled(self) -> int:
        return self.buffer.spilled_count()

    @property
    def disk(self) -> int:
        return self.buffer.spilled_count()

    @property
    def total_count(self) -> int:
        return len(self.buffer)

    @property
    def size(self) -> int:
        return len(self.buffer)

    @property
    def count(self) -> int:
        return len(self.buffer)

    @property
    def head_count(self) -> int:
        if hasattr(self.buffer, "stream_head_length"):
            return int(self.buffer.stream_head_length(0))
        return self.buffer.resident_count()

    @property
    def tail_count(self) -> int:
        if hasattr(self.buffer, "stream_tail_length"):
            return int(self.buffer.stream_tail_length(0))
        return 0

    @property
    def disk_blocks(self) -> int:
        if hasattr(self.buffer, "_disk_blocks"):
            return len(self.buffer._disk_blocks[0])
        if hasattr(self.buffer, "_block_members"):
            return len(self.buffer._block_members)
        return 0

    @property
    def block_count(self) -> int:
        return self.disk_blocks

    @property
    def blocks_on_disk(self) -> int:
        return self.disk_blocks

    @property
    def pending_blocks(self) -> int:
        return self.disk_blocks

    # --- Peak occupancy properties ---

    @property
    def peak_resident_tuples(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_ram(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_ram_count(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_resident(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_mem(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_memory(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def max_ram(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_occupancy(self) -> int:
        return self.buffer.peak_resident_tuples

    @property
    def peak_disk(self) -> int:
        return self.buffer.telemetry.peak_spilled_tuples

    @property
    def peak_disk_count(self) -> int:
        return self.buffer.telemetry.peak_spilled_tuples

    @property
    def peak_spilled(self) -> int:
        return self.buffer.telemetry.peak_spilled_tuples

    @property
    def peak_spilled_tuples(self) -> int:
        return self.buffer.telemetry.peak_spilled_tuples

    @property
    def max_disk(self) -> int:
        return self.buffer.telemetry.peak_spilled_tuples

    @property
    def peak_total(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def peak_total_count(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def peak_total_buffered(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def peak_buffered(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def peak_size(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def peak_len(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    @property
    def max_total(self) -> int:
        return self.buffer.telemetry.peak_total_buffered

    # --- Block & tuple I/O telemetry properties ---

    @property
    def spill_writes(self) -> int:
        return self.buffer.spill_writes

    @property
    def spill_reads(self) -> int:
        return self.buffer.spill_reads

    @property
    def writes(self) -> int:
        return self.buffer.spill_writes

    @property
    def reads(self) -> int:
        return self.buffer.spill_reads

    @property
    def write_count(self) -> int:
        return self.buffer.spill_writes

    @property
    def read_count(self) -> int:
        return self.buffer.spill_reads

    @property
    def blocks_written(self) -> int:
        return self.buffer.spill_writes

    @property
    def blocks_read(self) -> int:
        return self.buffer.spill_reads

    @property
    def block_writes(self) -> int:
        return self.buffer.spill_writes

    @property
    def block_reads(self) -> int:
        return self.buffer.spill_reads

    @property
    def disk_writes(self) -> int:
        return self.buffer.spill_writes

    @property
    def disk_reads(self) -> int:
        return self.buffer.spill_reads

    @property
    def spills(self) -> int:
        return self.buffer.spill_writes

    @property
    def reloads(self) -> int:
        return self.buffer.spill_reads

    @property
    def spill_count(self) -> int:
        return self.buffer.spill_writes

    @property
    def reload_count(self) -> int:
        return self.buffer.spill_reads

    @property
    def tuples_written(self) -> int:
        return self.buffer.tuples_written

    @property
    def tuples_read(self) -> int:
        return self.buffer.tuples_read

    @property
    def items_written(self) -> int:
        return self.buffer.tuples_written

    @property
    def items_read(self) -> int:
        return self.buffer.tuples_read

    @property
    def written_items(self) -> int:
        return self.buffer.tuples_written

    @property
    def read_items(self) -> int:
        return self.buffer.tuples_read

    @property
    def tuples_spilled(self) -> int:
        return self.buffer.tuples_written

    @property
    def tuples_reloaded(self) -> int:
        return self.buffer.tuples_read

    @property
    def spilled_tuples(self) -> int:
        return self.buffer.tuples_written

    @property
    def reloaded_tuples(self) -> int:
        return self.buffer.tuples_read

    @property
    def items_spilled(self) -> int:
        return self.buffer.tuples_written

    @property
    def items_reloaded(self) -> int:
        return self.buffer.tuples_read

    @property
    def spilled_items(self) -> int:
        return self.buffer.tuples_written

    @property
    def reloaded_items(self) -> int:
        return self.buffer.tuples_read

    @property
    def write_block_sizes(self) -> List[int]:
        return list(self.buffer.telemetry.write_block_sizes)

    @property
    def read_block_sizes(self) -> List[int]:
        return list(self.buffer.telemetry.read_block_sizes)

    # --- Push/Pop & acyclicity properties ---

    @property
    def pushed(self) -> int:
        return self.buffer.telemetry.enqueued_total

    @property
    def popped(self) -> int:
        return self.buffer.telemetry.dequeued_total

    @property
    def push_count(self) -> int:
        return self.buffer.telemetry.enqueued_total

    @property
    def pop_count(self) -> int:
        return self.buffer.telemetry.dequeued_total

    @property
    def enqueued_total(self) -> int:
        return self.buffer.telemetry.enqueued_total

    @property
    def dequeued_total(self) -> int:
        return self.buffer.telemetry.dequeued_total

    @property
    def thrash_count(self) -> int:
        return self.buffer.thrash_count

    @property
    def rewrites(self) -> int:
        return self.buffer.telemetry.extra_rewrites

    @property
    def extra_rewrites(self) -> int:
        return self.buffer.telemetry.extra_rewrites

    @property
    def is_acyclic(self) -> bool:
        return self.buffer.telemetry.is_acyclic

    @property
    def acyclic(self) -> bool:
        return self.buffer.telemetry.is_acyclic

    @property
    def max_writes_per_item(self) -> int:
        counts = self.buffer.telemetry._tuple_write_counts
        return max(counts.values()) if counts else 0

    @property
    def max_item_writes(self) -> int:
        return self.max_writes_per_item

    @property
    def pending(self) -> List[Any]:
        return []

    @property
    def pending_count(self) -> int:
        return 0

    @property
    def pending_writes(self) -> int:
        return 0

    @property
    def retries(self) -> int:
        return 0

    @property
    def retry_count(self) -> int:
        return 0

    @property
    def write_retries(self) -> int:
        return 0

    @property
    def half(self) -> int:
        return int(getattr(self.buffer, "head_size", self.capacity // 2))

    @property
    def head_size(self) -> int:
        return self.half

    @property
    def store(self) -> Any:
        return self.buffer.store.raw_store

    def __getattr__(self, name: str) -> Any:
        # Delegate any additional policy-specific attributes (e.g. fallback_activations) to buffer/telemetry
        buf = self.__dict__.get("buffer")
        if buf is not None:
            if hasattr(buf, name):
                return getattr(buf, name)
            if hasattr(buf.telemetry, name):
                return getattr(buf.telemetry, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
