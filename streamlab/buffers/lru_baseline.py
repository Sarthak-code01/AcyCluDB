"""Traditional LRU disk-spilling FIFO buffer baseline (Motwani & Thomas §1.1 Gigascope thrashing)."""

from __future__ import annotations

from collections import OrderedDict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from streamlab.buffers.base import StreamBuffer, TrackedTuple


class LRUBuffer(StreamBuffer):
    """Traditional LRU buffer pool evicting least-recently-used (oldest) tuples on overflow.

    Demonstrates the exact Gigascope FIFO thrashing pathology analyzed in Motwani & Thomas §1.1:
    under bursty arrival/drain workloads, LRU evicts the oldest (soonest-needed) tuples to disk
    in blocks; when FIFO consumption reloads those blocks, subsequent arrivals age the remaining
    reloaded tuples to the LRU tail and bounce them back to disk repeatedly (``thrash_count > 0``).
    """

    policy_name: str = "lru"

    def __init__(
        self,
        capacity: int = 128,
        store: Optional[Any] = None,
        *,
        num_streams: int = 1,
        block_size: Optional[int] = None,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        super().__init__(
            capacity=capacity,
            num_streams=num_streams,
            store=store,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        if block_size is None:
            default_bs = max(2, capacity // 4) if capacity >= 4 else 1
            block_size = min(default_bs, max(1, capacity // 2))
        if block_size < 1 or block_size > capacity:
            raise ValueError(f"block_size must be in [1, {capacity}], got {block_size}")
        self.block_size: int = int(block_size)

        # Exact FIFO order of tuple_ids per stream
        self._stream_fifos: List[Deque[int]] = [deque() for _ in range(self.num_streams)]
        self._stream_resident: List[int] = [0] * self.num_streams
        self._stream_spilled: List[int] = [0] * self.num_streams

        # Global RAM LRU cache: tuple_id -> TrackedTuple (front = LRU/oldest, back = MRU/newest)
        self._ram_lru: "OrderedDict[int, TrackedTuple]" = OrderedDict()

        # On-disk tracking: tuple_id -> block_token, and block_token -> set of live tuple_ids
        self._tid_to_block: Dict[int, str] = {}
        self._block_members: Dict[str, List[int]] = {}
        self._spilled_total: int = 0

    def _evict_lru_block(self, min_count: int = 1) -> None:
        """Evict the oldest (least-recently-used) block of tuples from RAM to disk."""
        if not self._ram_lru:
            raise RuntimeError("Cannot evict from empty RAM")

        evict_n = min(len(self._ram_lru), max(min_count, self.block_size))
        evicted: List[TrackedTuple] = []
        for _ in range(evict_n):
            _, item = self._ram_lru.popitem(last=False)
            evicted.append(item)

        primary_stream = evicted[0].stream_id
        token = self.store.write_tuples(primary_stream, evicted)
        self.telemetry.record_write(evicted)

        member_ids: List[int] = []
        for item in evicted:
            self._stream_resident[item.stream_id] -= 1
            self._stream_spilled[item.stream_id] += 1
            self._tid_to_block[item.tuple_id] = token
            member_ids.append(item.tuple_id)

        self._block_members[token] = member_ids
        self._spilled_total += len(evicted)

        self.telemetry.observe_occupancy(
            event="spill_write",
            stream_id=primary_stream,
            resident=len(self._ram_lru),
            spilled=self._spilled_total,
            block_size=len(evicted),
        )

    def _reload_block(self, token: str, requesting_stream: int) -> None:
        """Reload a spilled block from disk into RAM, evicting LRU resident blocks if full."""
        tuples = self.store.read_tuples(token)
        self.telemetry.record_read(tuples)

        self._block_members.pop(token, None)
        for item in tuples:
            self._tid_to_block.pop(item.tuple_id, None)
            self._stream_spilled[item.stream_id] -= 1
        self._spilled_total -= len(tuples)

        # Make room in RAM by evicting least-recently-used resident tuples
        while len(self._ram_lru) + len(tuples) > self.capacity:
            deficit = len(self._ram_lru) + len(tuples) - self.capacity
            self._evict_lru_block(min_count=deficit)

        # Insert reloaded block into RAM at MRU end
        for item in tuples:
            self._ram_lru[item.tuple_id] = item
            self._stream_resident[item.stream_id] += 1

        self.telemetry.observe_occupancy(
            event="spill_read",
            stream_id=requesting_stream,
            resident=len(self._ram_lru),
            spilled=self._spilled_total,
            block_size=len(tuples),
        )

    def enqueue(self, stream_id: int, item: Any) -> None:
        sid = self._validate_stream_id(stream_id)
        if len(self._ram_lru) >= self.capacity:
            self._evict_lru_block(min_count=1)

        tracked = self._allocate_tuple(sid, item)
        self._stream_fifos[sid].append(tracked.tuple_id)
        self._ram_lru[tracked.tuple_id] = tracked
        self._stream_resident[sid] += 1
        self.telemetry.enqueued_total += 1

        self.telemetry.observe_occupancy(
            event="enqueue",
            stream_id=sid,
            resident=len(self._ram_lru),
            spilled=self._spilled_total,
        )

    def dequeue(self, stream_id: int) -> Any:
        sid = self._validate_stream_id(stream_id)
        if not self._stream_fifos[sid]:
            raise IndexError(f"dequeue from empty stream {sid}")

        tid = self._stream_fifos[sid][0]
        if tid not in self._ram_lru:
            token = self._tid_to_block[tid]
            self._reload_block(token, requesting_stream=sid)

        self._stream_fifos[sid].popleft()
        tracked = self._ram_lru.pop(tid)
        self._stream_resident[sid] -= 1
        self.telemetry.dequeued_total += 1

        self.telemetry.observe_occupancy(
            event="dequeue",
            stream_id=sid,
            resident=len(self._ram_lru),
            spilled=self._spilled_total,
        )
        return tracked.payload

    def resident_count(self) -> int:
        return len(self._ram_lru)

    def spilled_count(self) -> int:
        return self._spilled_total

    def stream_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._stream_fifos[sid])

    def stream_resident_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return self._stream_resident[sid]

    def stream_spilled_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return self._stream_spilled[sid]
