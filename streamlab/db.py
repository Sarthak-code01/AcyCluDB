"""PostgreSQL 17 integration: out-of-core blocks, atomic archive + checkpointing, and compaction."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


def get_dsn(dsn: str | None = None) -> str:
    resolved = dsn or os.environ.get("STREAM_DSN")
    if not resolved:
        raise RuntimeError(
            "STREAM_DSN is not set. Example: "
            "'host=127.0.0.1 port=55439 dbname=streamdb user=stream password=local_demo_only'"
        )
    return resolved


def connect(dsn: str | None = None) -> psycopg.Connection:
    """Open an autocommit psycopg connection."""
    return psycopg.connect(get_dsn(dsn), autocommit=True, row_factory=dict_row)


def initialize(conn: psycopg.Connection, schema_path: Path | str | None = None) -> None:
    """Execute sql/schema.sql idempotently."""
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    sql = path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)


def new_run(
    conn: psycopg.Connection,
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    """Register a new run UUID with its JSON configuration."""
    rid = str(run_id) if run_id is not None else str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO runs(run_id, config) VALUES (%s, %s)",
            (rid, Jsonb(config or {})),
        )
    return rid


def _digest(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PostgresBlocks:
    """PostgreSQL-backed BlockStore for Algorithm HALF (`queue_blocks`)."""

    def __init__(self, conn: psycopg.Connection, run_id: str) -> None:
        self.conn = conn
        self.run_id = str(run_id)

    def put(self, token: str, items: list[Any]) -> None:
        digest = _digest(items)
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT payload_digest
                    FROM queue_blocks
                    WHERE run_id = %s AND token = %s
                    FOR UPDATE
                    """,
                    (self.run_id, token),
                )
                existing = cur.fetchone()
                if existing is not None:
                    if existing["payload_digest"] != digest:
                        raise ValueError("queue_blocks token retry with mismatched digest")
                    return
                cur.execute(
                    """
                    INSERT INTO queue_blocks(run_id, token, payload_digest, items)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (self.run_id, token, digest, Jsonb(items)),
                )

    def take(self) -> list[Any]:
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM queue_blocks
                    WHERE (run_id, seq) = (
                        SELECT run_id, seq
                        FROM queue_blocks
                        WHERE run_id = %s
                        ORDER BY seq ASC
                        LIMIT 1
                        FOR UPDATE SKIP LOCKED
                    )
                    RETURNING items
                    """,
                    (self.run_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise IndexError("No queue_blocks available for run")
                return list(row["items"])

    def clear(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM queue_blocks WHERE run_id = %s", (self.run_id,))
            return int(cur.rowcount or 0)

    def count(self) -> int:
        return queue_block_count(self.conn, self.run_id)


class PostgresArchive:
    """Transactional archive writer for `batch_receipts`, `micro_clusters`, and `stream_checkpoints`."""

    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    def write_batch(
        self,
        run_id: str,
        receipt_id: str,
        rows_to_insert: list[dict[str, Any]],
        checkpoint: dict[str, Any] | None = None,
    ) -> bool:
        """Atomically persist receipt, micro-cluster rows, and optional crash checkpoint.

        Returns True if inserted fresh, False if idempotently deduplicated by receipt_id.
        """
        rid = str(run_id)
        rcpt = str(receipt_id)
        digest = _digest(rows_to_insert)

        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT payload_digest
                    FROM batch_receipts
                    WHERE run_id = %s AND receipt_id = %s
                    FOR UPDATE
                    """,
                    (rid, rcpt),
                )
                existing = cur.fetchone()
                if existing is not None:
                    if existing["payload_digest"] != digest:
                        raise ValueError(
                            f"Duplicate receipt_id {rcpt} with mismatched payload digest"
                        )
                    return False

                cur.execute(
                    """
                    INSERT INTO batch_receipts(run_id, receipt_id, payload_digest, row_count)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (rid, rcpt, digest, len(rows_to_insert)),
                )

                if rows_to_insert:
                    cur.executemany(
                        """
                        INSERT INTO micro_clusters(
                            run_id, cluster_id, bucket, n,
                            ls_x, ls_y, ss_x, ss_y,
                            ls_vec, ss_vec,
                            lt, st, first_time, last_time, idlist
                        )
                        VALUES (
                            %(run_id)s, %(cluster_id)s, %(bucket)s, %(n)s,
                            %(ls_x)s, %(ls_y)s, %(ss_x)s, %(ss_y)s,
                            %(ls_vec)s, %(ss_vec)s,
                            %(lt)s, %(st)s, %(first_time)s, %(last_time)s, %(idlist)s
                        )
                        """,
                        [{"run_id": rid, **r} for r in rows_to_insert],
                    )

                if checkpoint is not None:
                    cur.execute(
                        """
                        INSERT INTO stream_checkpoints(
                            run_id, last_seq, event_time,
                            active_clusters_json, queue_meta_json, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, now())
                        ON CONFLICT (run_id) DO UPDATE SET
                            last_seq = EXCLUDED.last_seq,
                            event_time = EXCLUDED.event_time,
                            active_clusters_json = EXCLUDED.active_clusters_json,
                            queue_meta_json = EXCLUDED.queue_meta_json,
                            updated_at = now()
                        """,
                        (
                            rid,
                            int(checkpoint["last_seq"]),
                            float(checkpoint["event_time"]),
                            Jsonb(checkpoint["active_clusters"]),
                            Jsonb(checkpoint.get("queue_meta", {})),
                        ),
                    )
        return True

    def save_checkpoint(self, run_id: str, checkpoint: dict[str, Any]) -> None:
        rid = str(run_id)
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO stream_checkpoints(
                    run_id, last_seq, event_time,
                    active_clusters_json, queue_meta_json, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, now())
                ON CONFLICT (run_id) DO UPDATE SET
                    last_seq = EXCLUDED.last_seq,
                    event_time = EXCLUDED.event_time,
                    active_clusters_json = EXCLUDED.active_clusters_json,
                    queue_meta_json = EXCLUDED.queue_meta_json,
                    updated_at = now()
                """,
                (
                    rid,
                    int(checkpoint["last_seq"]),
                    float(checkpoint["event_time"]),
                    Jsonb(checkpoint["active_clusters"]),
                    Jsonb(checkpoint.get("queue_meta", {})),
                ),
            )


def load_checkpoint(conn: psycopg.Connection, run_id: str) -> dict[str, Any] | None:
    """Load the latest coordinated checkpoint for `run_id`, or None if none exists."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT run_id, last_seq, event_time,
                   active_clusters_json, queue_meta_json, updated_at
            FROM stream_checkpoints
            WHERE run_id = %s
            """,
            (str(run_id),),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row["run_id"]),
            "last_seq": int(row["last_seq"]),
            "event_time": float(row["event_time"]),
            "active_clusters": list(row["active_clusters_json"]),
            "queue_meta": dict(row["queue_meta_json"]),
            "updated_at": row["updated_at"].isoformat(),
        }


def queue_block_count(conn: psycopg.Connection, run_id: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) AS cnt FROM queue_blocks WHERE run_id = %s",
            (str(run_id),),
        )
        return int(cur.fetchone()["cnt"])


def totals(conn: psycopg.Connection, run_id: str) -> dict[str, Any]:
    """Return aggregate moment conservation totals for `run_id`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                COALESCE(SUM(n), 0)::bigint AS total_n,
                COALESCE(SUM(ls_x), 0.0)::double precision AS total_ls_x,
                COALESCE(SUM(ls_y), 0.0)::double precision AS total_ls_y,
                COALESCE(SUM(ss_x), 0.0)::double precision AS total_ss_x,
                COALESCE(SUM(ss_y), 0.0)::double precision AS total_ss_y,
                COALESCE(SUM(lt), 0.0)::double precision AS total_lt,
                COALESCE(SUM(st), 0.0)::double precision AS total_st,
                MIN(first_time) AS min_time,
                MAX(last_time) AS max_time,
                COALESCE(SUM(
                    GREATEST(0.0, ss_x - (ls_x * ls_x) / n)
                    + GREATEST(0.0, ss_y - (ls_y * ls_y) / n)
                ), 0.0)::double precision AS summary_sse_2d
            FROM micro_clusters
            WHERE run_id = %s
            """,
            (str(run_id),),
        )
        res = dict(cur.fetchone())
        cur.execute(
            "SELECT COALESCE(SUM(spent), 0.0)::double precision AS total_spent FROM compaction_budgets WHERE run_id = %s",
            (str(run_id),),
        )
        res["total_spent"] = float(cur.fetchone()["total_spent"])
        res["queue_blocks"] = queue_block_count(conn, run_id)
        return res


def rows(
    conn: psycopg.Connection,
    run_id: str,
    bucket_first: int | None = None,
    bucket_last: int | None = None,
) -> list[dict[str, Any]]:
    """Materialize archived micro-cluster rows for offline evaluation or bucket queries."""
    clauses = ["run_id = %s"]
    params: list[Any] = [str(run_id)]
    if bucket_first is not None:
        clauses.append("bucket >= %s")
        params.append(int(bucket_first))
    if bucket_last is not None:
        clauses.append("bucket <= %s")
        params.append(int(bucket_last))
    where = " AND ".join(clauses)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT cluster_id, bucket, n,
                   ls_x, ls_y, ss_x, ss_y,
                   ls_vec, ss_vec,
                   lt, st, first_time, last_time, idlist,
                   grid_x, grid_y
            FROM micro_clusters
            WHERE {where}
            ORDER BY bucket ASC, cluster_id ASC
            """,
            params,
        )
        return [dict(r) for r in cur.fetchall()]


def compact(
    conn: psycopg.Connection,
    run_id: str,
    max_delta: float = 2.0,
    max_dist: float = 1.0,
    cand_limit: int = 128,
    budget: float = 200.0,
    use_grid: bool = True,
) -> dict[str, Any]:
    """Invoke `compact_step_v2` and return step statistics."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT examined, merges, added_sse FROM compact_step_v2(%s, %s, %s, %s, %s, %s)",
            (str(run_id), float(max_delta), float(max_dist), int(cand_limit), float(budget), bool(use_grid)),
        )
        row = cur.fetchone()
        return {
            "examined": int(row["examined"]),
            "merges": int(row["merges"]),
            "added_sse": float(row["added_sse"]),
        }


def budget_summary(conn: psycopg.Connection, run_id: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT bucket, budget, spent
            FROM compaction_budgets
            WHERE run_id = %s
            ORDER BY bucket ASC
            """,
            (str(run_id),),
        )
        return [dict(r) for r in cur.fetchall()]


def compaction_log_summary(conn: psycopg.Connection, run_id: str) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)::integer AS calls,
                COALESCE(SUM(examined), 0)::bigint AS examined,
                COALESCE(SUM(merges), 0)::bigint AS merges,
                COALESCE(SUM(added_sse), 0.0)::double precision AS added_sse,
                COALESCE(SUM(duration_ms), 0.0)::double precision AS duration_ms
            FROM compaction_log
            WHERE run_id = %s
            """,
            (str(run_id),),
        )
        return dict(cur.fetchone())
