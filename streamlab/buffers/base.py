"""Core abstractions, telemetry, block-store adapters, and schedulers for AcyCluDB Phase 2."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple
import copy


# ---------------------------------------------------------------------------
# Internal tracked tuple wrapper
# ---------------------------------------------------------------------------

@dataclass
class TrackedTuple:
    """Internal wrapper attaching a unique sequence ID and stream ID to every tuple."""

    tuple_id: int
    stream_id: int
    payload: Any

    def to_record(self) -> Dict[str, Any]:
        return {
            "_acy_tid": self.tuple_id,
            "_acy_sid": self.stream_id,
            "payload": self.payload,
        }

    @classmethod
    def from_record(cls, rec: Any) -> "TrackedTuple":
        if isinstance(rec, TrackedTuple):
            return rec
        if isinstance(rec, dict) and "_acy_tid" in rec and "_acy_sid" in rec:
            return cls(
                tuple_id=int(rec["_acy_tid"]),
                stream_id=int(rec["_acy_sid"]),
                payload=rec["payload"],
            )
        raise TypeError(f"Cannot reconstruct TrackedTuple from {type(rec)!r}")


# ---------------------------------------------------------------------------
# BlockStore adapters (100% compatible with Phase 1 MemoryBlocks & PostgresBlocks)
# ---------------------------------------------------------------------------

class InMemoryBlockStore:
    """Fast in-memory BlockStore preserving stream tags and Python payloads."""

    def __init__(self, preserve_objects: bool = True) -> None:
        self._blocks: Dict[str, Tuple[int, List[Any]]] = {}
        self._seq: int = 0
        self._preserve_objects = preserve_objects

    def write_block(self, stream_id: int, items: List[Any]) -> str:
        self._seq += 1
        token = f"mem:s{stream_id}:{self._seq}"
        stored = list(items) if self._preserve_objects else copy.deepcopy(items)
        self._blocks[token] = (stream_id, stored)
        return token

    def read_block(self, token: str, *, delete: bool = True) -> List[Any]:
        if token not in self._blocks:
            raise KeyError(f"Unknown block token: {token}")
        _, items = self._blocks.pop(token) if delete else self._blocks[token]
        return list(items)

    def stream_of(self, token: str) -> Optional[int]:
        entry = self._blocks.get(token)
        return entry[0] if entry is not None else None

    def pending_blocks(self) -> int:
        return len(self._blocks)

    # Compatibility aliases with Phase 1 BlockStore conventions
    def put(self, items: List[Any]) -> str:
        return self.write_block(0, items)

    def get(self, token: str) -> List[Any]:
        return self.read_block(token, delete=True)

    def write(self, items: List[Any]) -> str:
        return self.write_block(0, items)

    def read(self, token: str) -> List[Any]:
        return self.read_block(token, delete=True)


class BlockStoreAdapter:
    """Duck-typed adapter wrapping Phase 1 MemoryBlocks, PostgresBlocks, or InMemoryBlockStore.

    Supports:
      - Native ``InMemoryBlockStore`` (zero-copy Python payloads).
      - Direct PostgreSQL ``queue_blocks`` persistence for Phase 1 ``PostgresBlocks(conn, run_id)``
        (supports keyed per-token multi-stream reads & writes with zero schema changes and
        transaction-status-safe commits).
      - Keyed 1-arg or 2-arg external stores exposing common BlockStore method pairs
        (``write_block/read_block``, ``put/get``, ``write/read``, ``push_block/pop_block``,
        ``enqueue/dequeue``, ``spill/reload``, ``save/load``, ``push/pop``, etc.).
      - Zero-arg FIFO external stores (with local prefetch map so out-of-order multi-stream
        token reads remain exact).
    """

    _WRITE_CANDIDATES = (
        "write_block",
        "put_block",
        "push_block",
        "append_block",
        "store_block",
        "save_block",
        "spill_block",
        "insert_block",
        "enqueue_block",
        "enqueue",
        "put",
        "write",
        "save",
        "store",
        "append",
        "spill",
        "push",
        "add",
    )
    _READ_CANDIDATES = (
        "read_block",
        "get_block",
        "pop_block",
        "take_block",
        "load_block",
        "fetch_block",
        "pull_block",
        "reload_block",
        "dequeue_block",
        "pop_oldest",
        "read_oldest",
        "pop_front",
        "popleft",
        "dequeue",
        "reload",
        "take",
        "pull",
        "consume",
        "shift",
        "get",
        "read",
        "load",
        "fetch",
        "pop",
    )

    def __init__(self, store: Optional[Any] = None) -> None:
        if store is None:
            self._store = InMemoryBlockStore()
            self._is_native = True
        elif isinstance(store, InMemoryBlockStore):
            self._store = store
            self._is_native = True
        else:
            self._store = store
            self._is_native = False

        self._pg_conn: Optional[Any] = None
        self._pg_run_id: Optional[Any] = None
        self._is_pg_direct: bool = False

        self._write_fn: Optional[Callable[..., Any]] = None
        self._read_fn: Optional[Callable[..., Any]] = None
        self._delete_fn: Optional[Callable[..., Any]] = None
        self._write_mode: str = "items_only"
        self._read_takes_token: bool = True
        self._token_seq: int = 0
        self._token_streams: Dict[str, int] = {}
        self._fifo_tokens: Deque[str] = deque()
        self._fifo_prefetch: Dict[str, List[TrackedTuple]] = {}

        if not self._is_native:
            self._bind_external_methods(store)

    def _detect_pg_blocks(self, store: Any) -> bool:
        """Detect Phase 1 PostgresBlocks(conn, run_id) for direct keyed queue_blocks SQL access."""
        conn = getattr(store, "conn", None)
        if conn is None:
            conn = getattr(store, "_conn", None)
        run_id = getattr(store, "run_id", None)
        if run_id is None:
            run_id = getattr(store, "_run_id", None)

        if conn is not None and run_id is not None and callable(getattr(conn, "cursor", None)):
            self._pg_conn = conn
            self._pg_run_id = run_id
            self._is_pg_direct = True
            return True
        return False

    def _bind_external_methods(self, store: Any) -> None:
        import inspect

        # Direct PostgreSQL queue_blocks integration (supports multi-stream keyed token reads/writes)
        if self._detect_pg_blocks(store):
            return

        for w_name in self._WRITE_CANDIDATES:
            fn = getattr(store, w_name, None)
            if callable(fn):
                self._write_fn = fn
                break
        for r_name in self._READ_CANDIDATES:
            fn = getattr(store, r_name, None)
            if callable(fn):
                self._read_fn = fn
                break
        for d_name in ("delete", "delete_block", "remove", "remove_block", "drop", "ack"):
            fn = getattr(store, d_name, None)
            if callable(fn):
                self._delete_fn = fn
                break

        if self._write_fn is None or self._read_fn is None:
            public_methods = sorted(
                name for name in dir(store)
                if not name.startswith("_") and callable(getattr(store, name, None))
            )
            raise TypeError(
                f"External store {type(store).__name__} does not expose a compatible "
                f"BlockStore interface (found methods: {public_methods})."
            )

        # Inspect write signature to detect (items), (token, items), (items, token), or (stream_id, items)
        try:
            w_params = [
                p for p in inspect.signature(self._write_fn).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            w_params = []

        w_req = [p for p in w_params if p.default is inspect.Parameter.empty]
        if len(w_params) >= 2 and (len(w_req) >= 2 or getattr(self._write_fn, "__name__", "") == "write_block"):
            p0 = w_params[0].name.lower()
            p1 = w_params[1].name.lower()
            if "stream" in p0:
                self._write_mode = "stream_items"
            elif any(k in p0 for k in ("token", "key", "id", "name")):
                self._write_mode = "token_items"
            elif any(k in p1 for k in ("token", "key", "id", "name")):
                self._write_mode = "items_token"
            else:
                self._write_mode = "token_items"
        else:
            self._write_mode = "items_only"

        # Inspect read signature to detect whether read/pop takes a token argument
        try:
            r_params = [
                p for p in inspect.signature(self._read_fn).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            r_params = []
        self._read_takes_token = len(r_params) >= 1

    @property
    def raw_store(self) -> Any:
        return self._store

    def _next_token(self, stream_id: int) -> str:
        self._token_seq += 1
        return f"acy:s{stream_id}:{self._token_seq}"

    @staticmethod
    def _should_commit_pg(conn: Any, was_idle: bool) -> bool:
        if getattr(conn, "autocommit", False):
            return False
        return was_idle

    @staticmethod
    def _pg_conn_is_idle(conn: Any) -> bool:
        info = getattr(conn, "info", None)
        status = getattr(info, "transaction_status", None)
        if status is None:
            return True
        # psycopg3 TransactionStatus.IDLE == 0
        return int(status) == 0

    def _pg_write_block(self, token: str, records: List[Dict[str, Any]]) -> None:
        import hashlib
        import json

        payload_json = json.dumps(records, separators=(",", ":"), sort_keys=True)
        digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        conn = self._pg_conn
        was_idle = self._pg_conn_is_idle(conn)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO queue_blocks (run_id, token, payload_digest, items) "
                "VALUES (%s, %s, %s, %s::jsonb)",
                (self._pg_run_id, token, digest, payload_json),
            )
        if self._should_commit_pg(conn, was_idle):
            conn.commit()

    def _pg_read_block(self, token: str) -> List[Any]:
        import json

        conn = self._pg_conn
        was_idle = self._pg_conn_is_idle(conn)
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM queue_blocks WHERE run_id = %s AND token = %s RETURNING items",
                (self._pg_run_id, token),
            )
            row = cur.fetchone()
        if self._should_commit_pg(conn, was_idle):
            conn.commit()
        if row is None:
            raise KeyError(f"Block token not found in queue_blocks: {token}")
        raw_items = row["items"] if isinstance(row, dict) else row[0]
        if isinstance(raw_items, str):
            raw_items = json.loads(raw_items)
        return list(raw_items)

    def write_tuples(self, stream_id: int, tuples: Sequence[TrackedTuple]) -> str:
        if self._is_native:
            token = self._store.write_block(stream_id, list(tuples))
            self._token_streams[token] = stream_id
            return token

        records = [t.to_record() for t in tuples]
        gen_token = self._next_token(stream_id)

        if self._is_pg_direct:
            self._pg_write_block(gen_token, records)
            self._token_streams[gen_token] = stream_id
            return gen_token

        if self._write_mode == "stream_items":
            ret = self._write_fn(stream_id, records)
        elif self._write_mode == "token_items":
            ret = self._write_fn(gen_token, records)
        elif self._write_mode == "items_token":
            ret = self._write_fn(records, gen_token)
        else:
            ret = self._write_fn(records)

        token = str(ret) if isinstance(ret, (str, int)) and str(ret) else gen_token
        self._token_streams[token] = stream_id
        if not self._read_takes_token:
            self._fifo_tokens.append(token)
        return token

    def read_tuples(self, token: str) -> List[TrackedTuple]:
        self._token_streams.pop(token, None)
        if self._is_native:
            return list(self._store.read_block(token, delete=True))

        if self._is_pg_direct:
            raw_items = self._pg_read_block(token)
            return [TrackedTuple.from_record(rec) for rec in raw_items]

        if self._read_takes_token:
            raw_items = self._read_fn(token)
            if self._delete_fn is not None and getattr(self._read_fn, "__name__", "") not in (
                "pop",
                "pop_block",
                "pop_oldest",
                "dequeue",
                "dequeue_block",
                "get",
                "get_block",
                "take",
                "take_block",
            ):
                try:
                    self._delete_fn(token)
                except Exception:
                    pass
            return [TrackedTuple.from_record(rec) for rec in raw_items]

        # Zero-arg FIFO store fallback (handles out-of-order multi-stream reloads cleanly)
        if token in self._fifo_prefetch:
            return self._fifo_prefetch.pop(token)

        while self._fifo_tokens:
            front_tok = self._fifo_tokens.popleft()
            raw_items = self._read_fn()
            reconstructed = [TrackedTuple.from_record(rec) for rec in raw_items]
            if front_tok == token:
                return reconstructed
            self._fifo_prefetch[front_tok] = reconstructed

        raise KeyError(f"Block token not found in FIFO store: {token}")

    def stream_of(self, token: str) -> Optional[int]:
        return self._token_streams.get(token)


# ---------------------------------------------------------------------------
# Telemetry & Trace Tracking
# ---------------------------------------------------------------------------

@dataclass
class TracePoint:
    """Single point in a buffer's rolling time-series trace."""

    step: int
    event: str
    stream_id: int
    resident_tuples: int
    spilled_tuples: int
    total_buffered: int
    spill_writes: int
    spill_reads: int
    thrash_count: int
    block_size: int = 0
    fallback_active: bool = False


class BufferTelemetry:
    """Exact per-tuple and per-block telemetry for Motwani §3 cost & acyclicity proofs."""

    def __init__(self, trace_maxlen: Optional[int] = 20000, enable_trace: bool = True) -> None:
        self.spill_writes: int = 0
        self.spill_reads: int = 0
        self.tuples_written: int = 0
        self.tuples_read: int = 0
        self.enqueued_total: int = 0
        self.dequeued_total: int = 0
        self.peak_resident_tuples: int = 0
        self.peak_total_buffered: int = 0
        self.peak_spilled_tuples: int = 0

        self.write_block_sizes: List[int] = []
        self.read_block_sizes: List[int] = []

        # Exact per-tuple write counts -> proves acyclicity when thrash_count == 0
        self._tuple_write_counts: Dict[int, int] = {}
        self._thrash_tuples: int = 0
        self._extra_rewrites: int = 0

        # Rolling time-series trace
        self.enable_trace: bool = enable_trace
        self.trace_maxlen: Optional[int] = trace_maxlen
        self.trace: Deque[TracePoint] = deque(maxlen=trace_maxlen)
        self._step: int = 0

        # Extra policy-specific counters (e.g. ML fallback activations)
        self.extra: Dict[str, Any] = {}

    @property
    def thrash_count(self) -> int:
        """Exact count of distinct tuples written to disk MORE than once."""
        return self._thrash_tuples

    @property
    def extra_rewrites(self) -> int:
        """Total redundant disk writes beyond the first write per tuple."""
        return self._extra_rewrites

    @property
    def is_acyclic(self) -> bool:
        """True iff no tuple has ever been written to disk more than once."""
        return self._thrash_tuples == 0

    def record_write(self, tuples: Sequence[TrackedTuple]) -> None:
        size = len(tuples)
        if size == 0:
            return
        self.spill_writes += 1
        self.tuples_written += size
        self.write_block_sizes.append(size)
        for item in tuples:
            tid = item.tuple_id
            prev = self._tuple_write_counts.get(tid, 0)
            new_cnt = prev + 1
            self._tuple_write_counts[tid] = new_cnt
            if new_cnt == 2:
                self._thrash_tuples += 1
                self._extra_rewrites += 1
            elif new_cnt > 2:
                self._extra_rewrites += 1

    def record_read(self, tuples: Sequence[TrackedTuple]) -> None:
        size = len(tuples)
        if size == 0:
            return
        self.spill_reads += 1
        self.tuples_read += size
        self.read_block_sizes.append(size)

    def observe_occupancy(
        self,
        *,
        event: str,
        stream_id: int,
        resident: int,
        spilled: int,
        block_size: int = 0,
        fallback_active: bool = False,
    ) -> None:
        total = resident + spilled
        if resident > self.peak_resident_tuples:
            self.peak_resident_tuples = resident
        if spilled > self.peak_spilled_tuples:
            self.peak_spilled_tuples = spilled
        if total > self.peak_total_buffered:
            self.peak_total_buffered = total

        self._step += 1
        if self.enable_trace:
            self.trace.append(
                TracePoint(
                    step=self._step,
                    event=event,
                    stream_id=stream_id,
                    resident_tuples=resident,
                    spilled_tuples=spilled,
                    total_buffered=total,
                    spill_writes=self.spill_writes,
                    spill_reads=self.spill_reads,
                    thrash_count=self._thrash_tuples,
                    block_size=block_size,
                    fallback_active=fallback_active,
                )
            )

    def extended_io_cost(self, c0: float = 1.0, c1: float = 0.05) -> float:
        """Compute Motwani §3 extended I/O cost: sum(c0 + c1 * block_size) across writes & reads."""
        write_cost = sum(c0 + c1 * b for b in self.write_block_sizes)
        read_cost = sum(c0 + c1 * b for b in self.read_block_sizes)
        return float(write_cost + read_cost)

    def extended_io_breakdown(self, c0: float = 1.0, c1: float = 0.05) -> Dict[str, float]:
        write_cost = float(sum(c0 + c1 * b for b in self.write_block_sizes))
        read_cost = float(sum(c0 + c1 * b for b in self.read_block_sizes))
        return {
            "write_cost": write_cost,
            "read_cost": read_cost,
            "total_cost": write_cost + read_cost,
        }

    def avg_write_block_size(self) -> float:
        if not self.write_block_sizes:
            return 0.0
        return float(sum(self.write_block_sizes) / len(self.write_block_sizes))

    def to_dict(self, c0: float = 1.0, c1: float = 0.05) -> Dict[str, Any]:
        return {
            "spill_writes": self.spill_writes,
            "spill_reads": self.spill_reads,
            "tuples_written": self.tuples_written,
            "tuples_read": self.tuples_read,
            "thrash_count": self.thrash_count,
            "extra_rewrites": self.extra_rewrites,
            "is_acyclic": self.is_acyclic,
            "extended_io_cost": self.extended_io_cost(c0=c0, c1=c1),
            "c0": c0,
            "c1": c1,
            "peak_resident_tuples": self.peak_resident_tuples,
            "peak_spilled_tuples": self.peak_spilled_tuples,
            "peak_total_buffered": self.peak_total_buffered,
            "enqueued_total": self.enqueued_total,
            "dequeued_total": self.dequeued_total,
            "avg_write_block_size": self.avg_write_block_size(),
            "trace_length": len(self.trace),
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# Consumption Schedulers (Round-Robin & Adversarial)
# ---------------------------------------------------------------------------

class ConsumptionScheduler(ABC):
    """Selects which non-empty stream to dequeue from next in multi-stream ingestion."""

    @abstractmethod
    def select_stream(self, buf: "StreamBuffer") -> Optional[int]:
        """Return the next stream_id to dequeue from, or None if all streams are empty."""


class RoundRobinScheduler(ConsumptionScheduler):
    """Deterministic fair round-robin scheduler over active non-empty streams."""

    def __init__(self, num_streams: int) -> None:
        if num_streams < 1:
            raise ValueError("num_streams must be >= 1")
        self.num_streams = int(num_streams)
        self._cursor: int = 0

    def select_stream(self, buf: "StreamBuffer") -> Optional[int]:
        for offset in range(self.num_streams):
            sid = (self._cursor + offset) % self.num_streams
            if buf.stream_length(sid) > 0:
                self._cursor = (sid + 1) % self.num_streams
                return sid
        return None


class AdversarialScheduler(ConsumptionScheduler):
    """Adversarial consumption scheduler (Motwani §4).

    Strategies:
      - ``"drain_smallest_ram"`` (default): always dequeues from the non-empty stream
        with the fewest resident tuples in RAM (forcing rapid disk reloads and
        stress-testing head protection across concurrent queues).
      - ``"drain_most_spilled"``: targets the non-empty stream with the highest spilled
        disk backlog to maximize reload pressure.
      - ``"drain_victim"``: relentlessly drains a pinned victim stream (or rotates to the
        most-spilled stream once empty) to induce worst-case single-queue head depletion.
    """

    def __init__(
        self,
        num_streams: int,
        strategy: str = "drain_smallest_ram",
        victim_stream: int = 0,
    ) -> None:
        if num_streams < 1:
            raise ValueError("num_streams must be >= 1")
        if strategy not in ("drain_smallest_ram", "drain_most_spilled", "drain_victim"):
            raise ValueError(f"Unknown adversarial strategy: {strategy!r}")
        self.num_streams = int(num_streams)
        self.strategy = strategy
        self.victim_stream = victim_stream % self.num_streams

    def select_stream(self, buf: "StreamBuffer") -> Optional[int]:
        non_empty = [sid for sid in range(self.num_streams) if buf.stream_length(sid) > 0]
        if not non_empty:
            return None

        if self.strategy == "drain_victim":
            if self.victim_stream in non_empty:
                return self.victim_stream
            return max(non_empty, key=lambda s: (buf.stream_spilled_length(s), buf.stream_length(s), -s))

        if self.strategy == "drain_most_spilled":
            return max(non_empty, key=lambda s: (buf.stream_spilled_length(s), -buf.stream_resident_length(s), -s))

        # Default: drain_smallest_ram (prioritize streams that have spilled blocks & fewest RAM head items)
        return min(
            non_empty,
            key=lambda s: (
                0 if buf.stream_spilled_length(s) > 0 else 1,
                buf.stream_resident_length(s),
                -buf.stream_spilled_length(s),
                s,
            ),
        )


# ---------------------------------------------------------------------------
# Abstract StreamBuffer Base Class
# ---------------------------------------------------------------------------

class StreamBuffer(ABC):
    """Abstract multi-stream (n >= 1) and single-stream (n = 1) spill-capable FIFO buffer."""

    policy_name: str = "base"

    def __init__(
        self,
        capacity: int,
        num_streams: int = 1,
        store: Optional[Any] = None,
        *,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        if capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {capacity}")
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        self.capacity: int = int(capacity)
        self.num_streams: int = int(num_streams)
        self.store: BlockStoreAdapter = BlockStoreAdapter(store)
        self.telemetry: BufferTelemetry = BufferTelemetry(
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self._next_tuple_id: int = 0

    def _validate_stream_id(self, stream_id: int) -> int:
        if not (0 <= stream_id < self.num_streams):
            raise IndexError(f"stream_id {stream_id} out of range [0, {self.num_streams})")
        return int(stream_id)

    def _allocate_tuple(self, stream_id: int, item: Any) -> TrackedTuple:
        self._next_tuple_id += 1
        return TrackedTuple(tuple_id=self._next_tuple_id, stream_id=stream_id, payload=item)

    # --- Core multi-stream API ---

    @abstractmethod
    def enqueue(self, stream_id: int, item: Any) -> None:
        """Append ``item`` to the tail of ``stream_id``."""

    @abstractmethod
    def dequeue(self, stream_id: int) -> Any:
        """Pop and return the oldest (FIFO head) item from ``stream_id``."""

    @abstractmethod
    def resident_count(self) -> int:
        """Current number of tuples resident in RAM across all streams."""

    @abstractmethod
    def spilled_count(self) -> int:
        """Current number of tuples stored on disk across all streams."""

    @abstractmethod
    def stream_length(self, stream_id: int) -> int:
        """Total buffered tuples (RAM + disk) belonging to ``stream_id``."""

    @abstractmethod
    def stream_resident_length(self, stream_id: int) -> int:
        """Number of RAM-resident tuples belonging to ``stream_id``."""

    @abstractmethod
    def stream_spilled_length(self, stream_id: int) -> int:
        """Number of disk-spilled tuples belonging to ``stream_id``."""

    # --- Single-queue (n=1) convenience API ---

    def push(self, item: Any) -> None:
        """Single-queue convenience enqueue on stream 0."""
        self.enqueue(0, item)

    def pop(self) -> Any:
        """Single-queue convenience dequeue from stream 0."""
        return self.dequeue(0)

    # --- Scheduler-driven multi-stream dequeue ---

    def dequeue_next(self, scheduler: ConsumptionScheduler) -> Optional[Tuple[int, Any]]:
        """Dequeue one item using the given scheduler, returning ``(stream_id, item)`` or ``None``."""
        sid = scheduler.select_stream(self)
        if sid is None:
            return None
        return sid, self.dequeue(sid)

    # --- Telemetry & invariant helpers ---

    def __len__(self) -> int:
        return self.resident_count() + self.spilled_count()

    def is_empty(self) -> bool:
        return len(self) == 0

    @property
    def spill_writes(self) -> int:
        return self.telemetry.spill_writes

    @property
    def spill_reads(self) -> int:
        return self.telemetry.spill_reads

    @property
    def tuples_written(self) -> int:
        return self.telemetry.tuples_written

    @property
    def tuples_read(self) -> int:
        return self.telemetry.tuples_read

    @property
    def thrash_count(self) -> int:
        return self.telemetry.thrash_count

    @property
    def peak_resident_tuples(self) -> int:
        return self.telemetry.peak_resident_tuples

    def extended_io_cost(self, c0: float = 1.0, c1: float = 0.05) -> float:
        return self.telemetry.extended_io_cost(c0=c0, c1=c1)

    def metrics(self, c0: float = 1.0, c1: float = 0.05) -> Dict[str, Any]:
        data = self.telemetry.to_dict(c0=c0, c1=c1)
        data["policy"] = self.policy_name
        data["capacity"] = self.capacity
        data["num_streams"] = self.num_streams
        data["current_resident"] = self.resident_count()
        data["current_spilled"] = self.spilled_count()
        return data

    def check_invariants(self) -> None:
        """Assert hard RAM-bound and tuple-conservation invariants."""
        res = self.resident_count()
        sp = self.spilled_count()
        if res > self.capacity:
            raise AssertionError(f"RAM capacity violated: resident={res} > capacity={self.capacity}")
        if res < 0 or sp < 0:
            raise AssertionError(f"Negative occupancy: resident={res}, spilled={sp}")
        expected_buffered = self.telemetry.enqueued_total - self.telemetry.dequeued_total
        if res + sp != expected_buffered:
            raise AssertionError(
                f"Tuple conservation violated: resident({res}) + spilled({sp}) != "
                f"enqueued({self.telemetry.enqueued_total}) - dequeued({self.telemetry.dequeued_total})"
            )
