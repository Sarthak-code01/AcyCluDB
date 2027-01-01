"""Motwani & Thomas (SODA 2004) Algorithm HALF acyclic out-of-core FIFO queue."""
from __future__ import annotations

import hashlib
import json
import uuid
from collections import deque
from typing import Any, Protocol


def _payload_digest(items: list[Any]) -> str:
    raw = json.dumps(items, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class BlockStore(Protocol):
    """Out-of-core FIFO block store contract."""

    def put(self, token: str, items: list[Any]) -> None: ...
    def take(self) -> list[Any]: ...


class MemoryBlocks:
    """In-memory BlockStore fake for deterministic unit tests and fault injection."""

    def __init__(self) -> None:
        self._blocks: deque[list[Any]] = deque()
        self._seen: dict[str, str] = {}
        self.fail_next_put: int = 0
        self.ambiguous_next_put: bool = False
        self.put_calls: int = 0
        self.take_calls: int = 0

    def put(self, token: str, items: list[Any]) -> None:
        self.put_calls += 1
        digest = _payload_digest(items)
        if self.fail_next_put > 0:
            self.fail_next_put -= 1
            raise RuntimeError("Simulated store.put failure before commit")
        if token in self._seen:
            if self._seen[token] != digest:
                raise ValueError("Duplicate token with mismatched payload digest")
            return
        self._seen[token] = digest
        self._blocks.append(list(items))
        if self.ambiguous_next_put:
            self.ambiguous_next_put = False
            raise RuntimeError("Simulated ambiguous failure after commit")

    def take(self) -> list[Any]:
        self.take_calls += 1
        if not self._blocks:
            raise IndexError("No spilled blocks available")
        return self._blocks.popleft()

    def __len__(self) -> int:
        return len(self._blocks)


class HalfQueue:
    """Algorithm HALF bounded-RAM acyclic FIFO queue (M resident limit, M/2 spills).

    Invariants:
      - `len(head) + len(tail) <= capacity`
      - When `disk_count == 0`, `len(tail) == 0`
      - When `disk_count > 0`, `len(head) <= capacity // 2` and `len(tail) <= capacity // 2`
      - Every spilled tuple is written to disk at most once (strictly acyclic).
    """

    def __init__(self, capacity: int = 128, store: BlockStore | None = None) -> None:
        if capacity < 2 or capacity % 2 != 0:
            raise ValueError(f"HALF capacity must be an even integer >= 2, got {capacity}")
        self.capacity = int(capacity)
        self.half = self.capacity // 2
        self.store: BlockStore = store if store is not None else MemoryBlocks()

        self.head: deque[Any] = deque()
        self.tail: deque[Any] = deque()
        self.disk_count: int = 0
        self.disk_blocks: int = 0

        self.writes: int = 0
        self.reads: int = 0
        self.peak_resident: int = 0
        self.enqueued: int = 0
        self.dequeued: int = 0

        # Pending write payload retained across retries with a stable token:
        # tuple of (token, items, origin) where origin is "head" or "tail".
        self._pending: tuple[str, list[Any], str] | None = None

    @property
    def resident(self) -> int:
        return len(self.head) + len(self.tail)

    def __len__(self) -> int:
        return len(self.head) + len(self.tail) + self.disk_count

    def check(self) -> None:
        res = self.resident
        assert res <= self.capacity, f"Resident {res} exceeded capacity {self.capacity}"
        if self.disk_count == 0:
            assert len(self.tail) == 0, f"Non-empty tail ({len(self.tail)}) with empty disk"
        else:
            assert len(self.head) <= self.half, f"Head ({len(self.head)}) > half ({self.half}) while spilled"
            assert len(self.tail) <= self.half, f"Tail ({len(self.tail)}) > half ({self.half}) while spilled"

    def _commit_pending(self) -> None:
        if self._pending is None:
            return
        token, items, origin = self._pending
        self.store.put(token, items)
        # Only mutate in-memory deques after store.put succeeds.
        if origin == "head":
            for _ in range(len(items)):
                self.head.pop()
        elif origin == "tail":
            self.tail.clear()
        else:
            raise AssertionError(f"Unexpected pending origin: {origin}")
        self.disk_count += len(items)
        self.disk_blocks += 1
        self.writes += 1
        self._pending = None

    def _write(self, items: list[Any], origin: str) -> None:
        if self._pending is None:
            token = uuid.uuid4().hex
            self._pending = (token, items, origin)
        self._commit_pending()

    def flush_pending(self) -> None:
        """Explicitly retry any previously failed spill write."""
        self._commit_pending()
        self.check()

    def push(self, item: Any) -> None:
        self._commit_pending()
        if self.disk_count == 0:
            if len(self.head) < self.capacity:
                self.head.append(item)
            else:
                # Spill newest half of head; preserve oldest half for immediate pop.
                newest_half = list(self.head)[self.half :]
                self._write(newest_half, origin="head")
                self.tail.append(item)
        else:
            if len(self.tail) == self.half:
                self._write(list(self.tail), origin="tail")
            self.tail.append(item)

        self.enqueued += 1
        res = self.resident
        if res > self.peak_resident:
            self.peak_resident = res
        self.check()

    def pop(self) -> Any:
        self._commit_pending()
        if not self.head:
            if self.disk_count > 0:
                block = self.store.take()
                self.reads += 1
                self.disk_count -= len(block)
                self.disk_blocks -= 1
                if self.disk_count < 0:
                    raise RuntimeError("Corrupted disk_count after store.take()")
                self.head.extend(block)
                if self.disk_count == 0 and self.tail:
                    self.head.extend(self.tail)
                    self.tail.clear()
                res = self.resident
                if res > self.peak_resident:
                    self.peak_resident = res
            else:
                raise IndexError("pop from empty HalfQueue")

        item = self.head.popleft()
        self.dequeued += 1
        if not self.head and self.disk_count == 0 and self.tail:
            self.head.extend(self.tail)
            self.tail.clear()
        self.check()
        return item

    def state_meta(self) -> dict[str, Any]:
        """Lightweight metadata snapshot for coordinated checkpointing."""
        return {
            "capacity": self.capacity,
            "writes": self.writes,
            "reads": self.reads,
            "peak_resident": self.peak_resident,
            "enqueued": self.enqueued,
            "dequeued": self.dequeued,
        }

    def restore_meta(self, meta: dict[str, Any]) -> None:
        self.writes = int(meta.get("writes", 0))
        self.reads = int(meta.get("reads", 0))
        self.peak_resident = int(meta.get("peak_resident", 0))
        self.enqueued = int(meta.get("enqueued", 0))
        self.dequeued = int(meta.get("dequeued", 0))
