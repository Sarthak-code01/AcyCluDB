"""Complete-bucket SQL macro-clustering queries over PostgreSQL micro-clusters."""
from __future__ import annotations

import argparse
import json
from typing import Any

from streamlab import db, quality


def bucket_query(
    conn: Any,
    run_id: str,
    first_bucket: int,
    last_bucket: int,
    k: int = 4,
) -> dict[str, Any]:
    """Query PostgreSQL for complete inclusive buckets and compute weighted macro-clusters."""
    if first_bucket < 0 or last_bucket < first_bucket:
        raise ValueError(f"Invalid inclusive bucket interval [{first_bucket}, {last_bucket}]")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")

    archived = db.rows(conn, run_id, bucket_first=first_bucket, bucket_last=last_bucket)
    if not archived:
        return {
            "run_id": str(run_id),
            "first_bucket": int(first_bucket),
            "last_bucket": int(last_bucket),
            "k": int(k),
            "row_count": 0,
            "represented_n": 0,
            "summary_sse": 0.0,
            "centers": [],
        }

    centroids: list[tuple[float, ...]] = []
    weights: list[float] = []
    represented_n = 0
    for r in archived:
        n = int(r["n"])
        ls_vec = r.get("ls_vec")
        if ls_vec is not None:
            centroids.append(tuple(float(v) / n for v in ls_vec))
        else:
            centroids.append((float(r["ls_x"]) / n, float(r["ls_y"]) / n))
        weights.append(float(n))
        represented_n += n

    centers = quality.centers_for(centroids, k=k, weights=weights)
    return {
        "run_id": str(run_id),
        "first_bucket": int(first_bucket),
        "last_bucket": int(last_bucket),
        "k": int(k),
        "row_count": len(archived),
        "represented_n": represented_n,
        "summary_sse": quality.summary_sse(archived),
        "centers": [list(c) for c in centers],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Complete-bucket SQL macro-clustering query")
    parser.add_argument("--run-id", required=True, help="Run UUID in PostgreSQL")
    parser.add_argument("--first", type=int, required=True, help="First inclusive bucket")
    parser.add_argument("--last", type=int, required=True, help="Last inclusive bucket")
    parser.add_argument("--k", type=int, default=4, help="Number of macro-clusters")
    parser.add_argument("--dsn", default=None, help="Override STREAM_DSN")
    args = parser.parse_args(argv)

    with db.connect(args.dsn) as conn:
        result = bucket_query(
            conn,
            run_id=args.run_id,
            first_bucket=args.first,
            last_bucket=args.last,
            k=args.k,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
