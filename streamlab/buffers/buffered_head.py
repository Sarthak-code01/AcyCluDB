"""Motwani & Thomas SODA '04 Acyclic Queueing: HALF, BUFFEREDHEAD (§4), and StaticPartitionedHalf."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, List, Optional, Tuple

from streamlab.buffers.base import StreamBuffer, TrackedTuple


class BufferedHead(StreamBuffer):
    """Faithful implementation of Motwani & Thomas §4 Algorithm ``BUFFEREDHEAD``.

    For ``n`` concurrent streams sharing a single global RAM buffer of size ``M`` tuples:
      - Dynamically shares global memory across all queues (no static ``M / n`` partitioning).
      - Strictly protects the oldest ``h = floor(M / (2n))`` tuples of every active queue
        (the ``HEAD`` region) so they are NEVER evicted to disk -> ``thrash_count == 0`` always.
      - On RAM overflow, selects the queue ``j*`` with the largest unprotected ``TAIL`` in RAM
        and spills ``h = floor(M / (2n))`` tuples (or up to ``max_safe_block`` in the Footnote 2/3
        ``relaxed=True`` variant) to ``BlockStore`` (tagged by ``stream_id``).

    When ``num_streams == 1`` and ``relaxed == False``, this reduces identically to Motwani's
    single-queue Algorithm ``HALF`` (protecting ``floor(M / 2)`` oldest tuples, spilling ``floor(M / 2)``).
    """

    policy_name: str = "buffered_head"

    def __init__(
        self,
        capacity: int = 128,
        num_streams: int = 1,
        store: Optional[Any] = None,
        *,
        relaxed: bool = False,
        spill_block_size: Optional[int] = None,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        if capacity < 2 * num_streams:
            raise ValueError(
                f"BufferedHead requires capacity >= 2 * num_streams "
                f"(got capacity={capacity}, num_streams={num_streams})"
            )
        super().__init__(
            capacity=capacity,
            num_streams=num_streams,
            store=store,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self.relaxed: bool = bool(relaxed)
        if self.relaxed and self.policy_name == "buffered_head":
            self.policy_name = "buffered_head_relaxed"

        # Protected HEAD size per queue: floor(M / (2n))
        self.head_size: int = self.capacity // (2 * self.num_streams)

        # Maximum reload-safe block size ensuring n * max_safe_block <= M - max(1, M // 4) < M
        # Guarantees that even if all n queues reload a max-sized block simultaneously under an
        # adversarial scheduler, RAM never overflows and no protected/reloaded tuple is ever evicted.
        headroom = max(1, self.capacity // 4)
        self.max_safe_block: int = max(
            self.head_size,
            (self.capacity - headroom) // self.num_streams,
        )

        if spill_block_size is not None:
            if spill_block_size < 1 or spill_block_size > self.max_safe_block:
                raise ValueError(
                    f"spill_block_size must be in [1, {self.max_safe_block}], got {spill_block_size}"
                )
            self.fixed_spill_size: Optional[int] = int(spill_block_size)
        else:
            self.fixed_spill_size = None

        # Per-stream acyclic FIFO partitions: head_ram -> disk_blocks -> tail_ram
        self._head_ram: List[Deque[TrackedTuple]] = [deque() for _ in range(self.num_streams)]
        self._disk_blocks: List[Deque[Tuple[str, int]]] = [deque() for _ in range(self.num_streams)]
        self._tail_ram: List[Deque[TrackedTuple]] = [deque() for _ in range(self.num_streams)]

        self._resident: int = 0
        self._spilled_total: int = 0
        self._spilled_per_stream: List[int] = [0] * self.num_streams

    def _promote_tail_to_head(self, sid: int) -> None:
        """Maintain FIFO promotion when no disk blocks lie between head_ram and tail_ram."""
        if not self._disk_blocks[sid]:
            head = self._head_ram[sid]
            tail = self._tail_ram[sid]
            while len(head) < self.head_size and tail:
                head.append(tail.popleft())

    def _select_spill_victim(self) -> int:
        """Select stream j* with the largest unprotected tail_ram in RAM."""
        best_sid = -1
        best_len = 0
        for sid in range(self.num_streams):
            tlen = len(self._tail_ram[sid])
            if tlen > best_len:
                best_len = tlen
                best_sid = sid
        if best_sid < 0 or best_len == 0:
            raise RuntimeError(
                "BufferedHead invariant violation: no unprotected tail tuples available to spill."
            )
        return best_sid

    def _choose_spill_size(self, sid: int, available_tail: int, *, min_needed: int = 1) -> int:
        """Determine spill block size for stream ``sid`` (override point for learned policies)."""
        if self.fixed_spill_size is not None:
            target = self.fixed_spill_size
        elif self.relaxed:
            # Footnote 2/3 relaxed variant: flush larger contiguous unprotected batch up to max_safe_block
            target = min(available_tail, self.max_safe_block)
        else:
            # Standard Motwani §4 Theorem 4.1: spill floor(M / (2n)) tuples
            target = self.head_size
        target = max(target, min_needed)
        return min(available_tail, self.max_safe_block, max(1, target))

    def _spill_one_block(self, *, min_needed: int = 1, fallback_active: bool = False) -> Tuple[int, int]:
        """Spill an unprotected block from the largest unprotected queue to disk."""
        sid = self._select_spill_victim()
        tail = self._tail_ram[sid]
        spill_n = self._choose_spill_size(sid, len(tail), min_needed=min_needed)

        # Pop oldest unprotected tuples from front of tail_ram so FIFO order
        # head_ram -> disk_blocks -> tail_ram is strictly preserved.
        batch: List[TrackedTuple] = [tail.popleft() for _ in range(spill_n)]
        token = self.store.write_tuples(sid, batch)
        self.telemetry.record_write(batch)

        self._disk_blocks[sid].append((token, spill_n))
        self._resident -= spill_n
        self._spilled_total += spill_n
        self._spilled_per_stream[sid] += spill_n

        self.telemetry.observe_occupancy(
            event="spill_write",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
            block_size=spill_n,
            fallback_active=fallback_active,
        )
        return sid, spill_n

    def _reload_head_block(self, sid: int, *, fallback_active: bool = False) -> None:
        """Reload the oldest disk block of stream ``sid`` into its empty ``head_ram``."""
        token, blk_size = self._disk_blocks[sid][0]

        # Ensure sufficient RAM BEFORE reading block; only spills unprotected tail_ram.
        while self._resident + blk_size > self.capacity:
            deficit = self._resident + blk_size - self.capacity
            self._spill_one_block(min_needed=min(deficit, self.head_size), fallback_active=fallback_active)

        self._disk_blocks[sid].popleft()
        tuples = self.store.read_tuples(token)
        self.telemetry.record_read(tuples)

        self._spilled_total -= blk_size
        self._spilled_per_stream[sid] -= blk_size
        self._head_ram[sid].extend(tuples)
        self._resident += len(tuples)

        self.telemetry.observe_occupancy(
            event="spill_read",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
            block_size=len(tuples),
            fallback_active=fallback_active,
        )

    def enqueue(self, stream_id: int, item: Any) -> None:
        sid = self._validate_stream_id(stream_id)
        if self._resident >= self.capacity:
            self._spill_one_block(min_needed=1)

        tracked = self._allocate_tuple(sid, item)
        if (
            not self._disk_blocks[sid]
            and not self._tail_ram[sid]
            and len(self._head_ram[sid]) < self.head_size
        ):
            self._head_ram[sid].append(tracked)
        else:
            self._tail_ram[sid].append(tracked)

        self._resident += 1
        self.telemetry.enqueued_total += 1
        self.telemetry.observe_occupancy(
            event="enqueue",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
        )

    def dequeue(self, stream_id: int) -> Any:
        sid = self._validate_stream_id(stream_id)
        if self.stream_length(sid) == 0:
            raise IndexError(f"dequeue from empty stream {sid}")

        if not self._head_ram[sid]:
            if self._disk_blocks[sid]:
                self._reload_head_block(sid)
            else:
                self._promote_tail_to_head(sid)

        if self._head_ram[sid]:
            tracked = self._head_ram[sid].popleft()
        else:
            tracked = self._tail_ram[sid].popleft()

        self._resident -= 1
        self.telemetry.dequeued_total += 1
        self._promote_tail_to_head(sid)

        self.telemetry.observe_occupancy(
            event="dequeue",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
        )
        return tracked.payload

    def resident_count(self) -> int:
        return self._resident

    def spilled_count(self) -> int:
        return self._spilled_total

    def stream_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._head_ram[sid]) + len(self._tail_ram[sid]) + self._spilled_per_stream[sid]

    def stream_resident_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._head_ram[sid]) + len(self._tail_ram[sid])

    def stream_spilled_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return self._spilled_per_stream[sid]

    def stream_head_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._head_ram[sid])

    def stream_tail_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._tail_ram[sid])

    def check_invariants(self) -> None:
        super().check_invariants()
        if self.thrash_count != 0:
            raise AssertionError(f"Acyclicity violated: thrash_count={self.thrash_count}")


class HalfBuffer(BufferedHead):
    """Single-queue Motwani & Thomas Algorithm ``HALF`` (exact ``n=1`` specialization)."""

    policy_name: str = "half"

    def __init__(
        self,
        capacity: int = 128,
        store: Optional[Any] = None,
        *,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        super().__init__(
            capacity=capacity,
            num_streams=1,
            store=store,
            relaxed=False,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self.policy_name = "half"


class StaticPartitionedHalf(StreamBuffer):
    """Static ``floor(M / n)`` per-queue partitioning baseline (Motwani §4 skewed-stream baseline).

    Each stream receives an isolated RAM partition of size ``floor(M / n)`` managed by
    Algorithm ``HALF``. Even if ``n - 1`` streams are completely idle, an active heavy-hitter
    stream cannot borrow their unused RAM, empirically demonstrating Motwani §4's skewed-stream
    separation between static partitioning and ``BUFFEREDHEAD``.
    """

    policy_name: str = "static_half"

    def __init__(
        self,
        capacity: int = 128,
        num_streams: int = 1,
        store: Optional[Any] = None,
        *,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        if capacity < 2 * num_streams:
            raise ValueError(
                f"StaticPartitionedHalf requires capacity >= 2 * num_streams "
                f"(got capacity={capacity}, num_streams={num_streams})"
            )
        super().__init__(
            capacity=capacity,
            num_streams=num_streams,
            store=store,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self.per_stream_capacity: int = self.capacity // self.num_streams
        self.head_size: int = self.per_stream_capacity // 2

        self._head_ram: List[Deque[TrackedTuple]] = [deque() for _ in range(self.num_streams)]
        self._disk_blocks: List[Deque[Tuple[str, int]]] = [deque() for _ in range(self.num_streams)]
        self._tail_ram: List[Deque[TrackedTuple]] = [deque() for _ in range(self.num_streams)]

        self._resident: int = 0
        self._spilled_total: int = 0
        self._spilled_per_stream: List[int] = [0] * self.num_streams

    def _promote_tail_to_head(self, sid: int) -> None:
        if not self._disk_blocks[sid]:
            head = self._head_ram[sid]
            tail = self._tail_ram[sid]
            while len(head) < self.head_size and tail:
                head.append(tail.popleft())

    def _spill_stream(self, sid: int) -> None:
        tail = self._tail_ram[sid]
        spill_n = min(len(tail), self.head_size)
        if spill_n <= 0:
            raise RuntimeError(f"StaticPartitionedHalf stream {sid} has no tail to spill.")
        batch = [tail.popleft() for _ in range(spill_n)]
        token = self.store.write_tuples(sid, batch)
        self.telemetry.record_write(batch)

        self._disk_blocks[sid].append((token, spill_n))
        self._resident -= spill_n
        self._spilled_total += spill_n
        self._spilled_per_stream[sid] += spill_n

        self.telemetry.observe_occupancy(
            event="spill_write",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
            block_size=spill_n,
        )

    def _reload_stream(self, sid: int) -> None:
        token, blk_size = self._disk_blocks[sid][0]
        while self.stream_resident_length(sid) + blk_size > self.per_stream_capacity:
            self._spill_stream(sid)

        self._disk_blocks[sid].popleft()
        tuples = self.store.read_tuples(token)
        self.telemetry.record_read(tuples)

        self._spilled_total -= blk_size
        self._spilled_per_stream[sid] -= blk_size
        self._head_ram[sid].extend(tuples)
        self._resident += len(tuples)

        self.telemetry.observe_occupancy(
            event="spill_read",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
            block_size=len(tuples),
        )

    def enqueue(self, stream_id: int, item: Any) -> None:
        sid = self._validate_stream_id(stream_id)
        if self.stream_resident_length(sid) >= self.per_stream_capacity:
            self._spill_stream(sid)

        tracked = self._allocate_tuple(sid, item)
        if (
            not self._disk_blocks[sid]
            and not self._tail_ram[sid]
            and len(self._head_ram[sid]) < self.head_size
        ):
            self._head_ram[sid].append(tracked)
        else:
            self._tail_ram[sid].append(tracked)

        self._resident += 1
        self.telemetry.enqueued_total += 1
        self.telemetry.observe_occupancy(
            event="enqueue",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
        )

    def dequeue(self, stream_id: int) -> Any:
        sid = self._validate_stream_id(stream_id)
        if self.stream_length(sid) == 0:
            raise IndexError(f"dequeue from empty stream {sid}")

        if not self._head_ram[sid]:
            if self._disk_blocks[sid]:
                self._reload_stream(sid)
            else:
                self._promote_tail_to_head(sid)

        if self._head_ram[sid]:
            tracked = self._head_ram[sid].popleft()
        else:
            tracked = self._tail_ram[sid].popleft()

        self._resident -= 1
        self.telemetry.dequeued_total += 1
        self._promote_tail_to_head(sid)

        self.telemetry.observe_occupancy(
            event="dequeue",
            stream_id=sid,
            resident=self._resident,
            spilled=self._spilled_total,
        )
        return tracked.payload

    def resident_count(self) -> int:
        return self._resident

    def spilled_count(self) -> int:
        return self._spilled_total

    def stream_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._head_ram[sid]) + len(self._tail_ram[sid]) + self._spilled_per_stream[sid]

    def stream_resident_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return len(self._head_ram[sid]) + len(self._tail_ram[sid])

    def stream_spilled_length(self, stream_id: int) -> int:
        sid = self._validate_stream_id(stream_id)
        return self._spilled_per_stream[sid]

    def check_invariants(self) -> None:
        super().check_invariants()
        if self.thrash_count != 0:
            raise AssertionError(f"Acyclicity violated: thrash_count={self.thrash_count}")
        for sid in range(self.num_streams):
            if self.stream_resident_length(sid) > self.per_stream_capacity:
                raise AssertionError(
                    f"Per-stream partition exceeded on stream {sid}: "
                    f"{self.stream_resident_length(sid)} > {self.per_stream_capacity}"
                )
