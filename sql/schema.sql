-- AcyCluDB Phase 1 Schema (PostgreSQL 17)
-- Idempotent initialization for baseline streaming archive + d-D vectors + atomic crash checkpointing.

CREATE TABLE IF NOT EXISTS runs (
    run_id UUID PRIMARY KEY,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS queue_blocks (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    seq BIGSERIAL,
    token TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    items JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, seq),
    UNIQUE (run_id, token)
);

CREATE INDEX IF NOT EXISTS idx_queue_blocks_run_seq
    ON queue_blocks (run_id, seq);

CREATE TABLE IF NOT EXISTS batch_receipts (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    receipt_id UUID NOT NULL,
    payload_digest TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, receipt_id)
);

CREATE TABLE IF NOT EXISTS micro_clusters (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    cluster_id BIGINT NOT NULL,
    bucket BIGINT NOT NULL CHECK (bucket >= 0),
    n BIGINT NOT NULL CHECK (n > 0),
    ls_x DOUBLE PRECISION NOT NULL,
    ls_y DOUBLE PRECISION NOT NULL,
    ss_x DOUBLE PRECISION NOT NULL CHECK (ss_x >= 0),
    ss_y DOUBLE PRECISION NOT NULL CHECK (ss_y >= 0),
    ls_vec DOUBLE PRECISION[] NOT NULL,
    ss_vec DOUBLE PRECISION[] NOT NULL,
    lt DOUBLE PRECISION NOT NULL,
    st DOUBLE PRECISION NOT NULL CHECK (st >= 0),
    first_time DOUBLE PRECISION NOT NULL,
    last_time DOUBLE PRECISION NOT NULL,
    idlist BIGINT[] NOT NULL DEFAULT '{}'::bigint[],
    checked_count BIGINT NOT NULL DEFAULT 0,
    grid_x INTEGER GENERATED ALWAYS AS (floor(ls_x / n)::integer) STORED,
    grid_y INTEGER GENERATED ALWAYS AS (floor(ls_y / n)::integer) STORED,
    PRIMARY KEY (run_id, cluster_id),
    CHECK (last_time >= first_time),
    CHECK (array_length(ls_vec, 1) >= 2 AND array_length(ls_vec, 1) = array_length(ss_vec, 1)),
    CHECK (ss_x + 1e-6 >= (ls_x * ls_x) / n),
    CHECK (ss_y + 1e-6 >= (ls_y * ls_y) / n)
);

-- In-place migration for existing persistent volumes.
ALTER TABLE micro_clusters
    ADD COLUMN IF NOT EXISTS checked_count BIGINT NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_micro_clusters_run_bucket_grid
    ON micro_clusters (run_id, bucket, grid_x, grid_y, cluster_id);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_run_bucket_cid
    ON micro_clusters (run_id, bucket, cluster_id);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_run_checked
    ON micro_clusters (run_id, checked_count, bucket, cluster_id);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_idlist_gin
    ON micro_clusters USING GIN (idlist);

CREATE TABLE IF NOT EXISTS compaction_budgets (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    bucket BIGINT NOT NULL CHECK (bucket >= 0),
    budget DOUBLE PRECISION NOT NULL CHECK (budget >= 0),
    spent DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (spent >= 0 AND spent <= budget + 1e-9),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, bucket)
);

CREATE TABLE IF NOT EXISTS compaction_log (
    log_id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    strategy TEXT NOT NULL CHECK (strategy IN ('grid', 'all_pairs')),
    examined INTEGER NOT NULL CHECK (examined >= 0),
    merges INTEGER NOT NULL CHECK (merges >= 0),
    added_sse DOUBLE PRECISION NOT NULL CHECK (added_sse >= 0),
    duration_ms DOUBLE PRECISION NOT NULL CHECK (duration_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_compaction_log_run_id
    ON compaction_log (run_id, log_id);

CREATE TABLE IF NOT EXISTS stream_checkpoints (
    run_id UUID PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    last_seq BIGINT NOT NULL CHECK (last_seq >= -1),
    event_time DOUBLE PRECISION NOT NULL,
    active_clusters_json JSONB NOT NULL,
    queue_meta_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Vector math helpers supporting fast-path 2D and general d-D vectors.
CREATE OR REPLACE FUNCTION acy_vec_add(
    a DOUBLE PRECISION[],
    b DOUBLE PRECISION[]
) RETURNS DOUBLE PRECISION[]
LANGUAGE SQL
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN array_length(a, 1) = 2 THEN
            ARRAY[a[1] + b[1], a[2] + b[2]]
        ELSE
            ARRAY(
                SELECT a[i] + b[i]
                FROM generate_subscripts(a, 1) AS i
                ORDER BY i
            )
    END;
$$;

CREATE OR REPLACE FUNCTION acy_vec_dist_sq(
    a_ls DOUBLE PRECISION[],
    a_n BIGINT,
    b_ls DOUBLE PRECISION[],
    b_n BIGINT
) RETURNS DOUBLE PRECISION
LANGUAGE SQL
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN array_length(a_ls, 1) = 2 THEN
            power((a_ls[1] / a_n) - (b_ls[1] / b_n), 2)
            + power((a_ls[2] / a_n) - (b_ls[2] / b_n), 2)
        ELSE (
            SELECT COALESCE(SUM(power((a_ls[i] / a_n) - (b_ls[i] / b_n), 2)), 0.0)
            FROM generate_subscripts(a_ls, 1) AS i
        )
    END;
$$;

CREATE OR REPLACE FUNCTION acy_idlist_union(
    a BIGINT[],
    b BIGINT[]
) RETURNS BIGINT[]
LANGUAGE SQL
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT COALESCE(
        ARRAY(
            SELECT DISTINCT x
            FROM unnest(a || b) AS x
            ORDER BY x
        ),
        '{}'::bigint[]
    );
$$;

-- Bounded-error in-database compaction with cumulative per-bucket SSE budgets
-- and round-robin candidate check ordering (no cross-bucket starvation).
CREATE OR REPLACE FUNCTION compact_step_v2(
    p_run_id UUID,
    p_max_delta DOUBLE PRECISION DEFAULT 2.0,
    p_max_dist DOUBLE PRECISION DEFAULT 1.0,
    p_cand_limit INTEGER DEFAULT 128,
    p_budget DOUBLE PRECISION DEFAULT 200.0,
    p_use_grid BOOLEAN DEFAULT TRUE
) RETURNS TABLE(examined INTEGER, merges INTEGER, added_sse DOUBLE PRECISION)
LANGUAGE plpgsql
AS $$
DECLARE
    v_t0 TIMESTAMPTZ := clock_timestamp();
    v_examined INTEGER := 0;
    v_merges INTEGER := 0;
    v_added_sse DOUBLE PRECISION := 0.0;
    v_cell_rad INTEGER;
    v_max_dist_sq DOUBLE PRECISION;
    v_cid BIGINT;
    r1 micro_clusters%ROWTYPE;
    r2 micro_clusters%ROWTYPE;
    v_dist_sq DOUBLE PRECISION;
    v_delta DOUBLE PRECISION;
    v_bgt DOUBLE PRECISION;
    v_spent DOUBLE PRECISION;
    v_duration_ms DOUBLE PRECISION;
BEGIN
    IF p_max_delta < 0 OR p_max_dist < 0 OR p_cand_limit <= 0 OR p_budget < 0 THEN
        RAISE EXCEPTION 'Invalid compaction parameters: max_delta=%, max_dist=%, cand_limit=%, budget=%',
            p_max_delta, p_max_dist, p_cand_limit, p_budget;
    END IF;

    -- Serialize concurrent compactors on the same run without blocking other runs.
    PERFORM pg_advisory_xact_lock(hashtextextended(p_run_id::text, 0));

    v_max_dist_sq := p_max_dist * p_max_dist;
    v_cell_rad := GREATEST(1, floor(p_max_dist)::integer + 1);

    FOR v_cid IN
        SELECT m.cluster_id
        FROM micro_clusters m
        WHERE m.run_id = p_run_id
        ORDER BY m.checked_count ASC, m.bucket ASC, m.cluster_id ASC
        LIMIT p_cand_limit
    LOOP
        SELECT *
        INTO r1
        FROM micro_clusters m
        WHERE m.run_id = p_run_id AND m.cluster_id = v_cid
        FOR UPDATE SKIP LOCKED;

        IF NOT FOUND THEN
            CONTINUE;
        END IF;

        -- Enforce immutable per-run/bucket cumulative SSE budget on first touch.
        INSERT INTO compaction_budgets(run_id, bucket, budget, spent)
        VALUES (p_run_id, r1.bucket, p_budget, 0.0)
        ON CONFLICT (run_id, bucket) DO NOTHING;

        SELECT cb.budget, cb.spent
        INTO v_bgt, v_spent
        FROM compaction_budgets cb
        WHERE cb.run_id = p_run_id AND cb.bucket = r1.bucket
        FOR UPDATE;

        IF abs(v_bgt - p_budget) > 1e-9 THEN
            RAISE EXCEPTION 'Compaction budget is immutable for run % bucket % (existing=%, requested=%)',
                p_run_id, r1.bucket, v_bgt, p_budget;
        END IF;

        v_examined := v_examined + 1;

        IF p_use_grid THEN
            SELECT m.*
            INTO r2
            FROM micro_clusters m
            WHERE m.run_id = p_run_id
              AND m.bucket = r1.bucket
              AND m.cluster_id <> r1.cluster_id
              AND m.grid_x BETWEEN r1.grid_x - v_cell_rad AND r1.grid_x + v_cell_rad
              AND m.grid_y BETWEEN r1.grid_y - v_cell_rad AND r1.grid_y + v_cell_rad
              AND array_length(m.ls_vec, 1) = array_length(r1.ls_vec, 1)
              AND acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) <= v_max_dist_sq + 1e-12
              AND ((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) <= p_max_delta + 1e-12
              AND v_spent + (((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n)) <= v_bgt + 1e-9
            ORDER BY
                (((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n)) ASC,
                acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) ASC,
                m.cluster_id ASC
            LIMIT 1
            FOR UPDATE OF m SKIP LOCKED;
        ELSE
            SELECT m.*
            INTO r2
            FROM micro_clusters m
            WHERE m.run_id = p_run_id
              AND m.bucket = r1.bucket
              AND m.cluster_id <> r1.cluster_id
              AND array_length(m.ls_vec, 1) = array_length(r1.ls_vec, 1)
              AND acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) <= v_max_dist_sq + 1e-12
              AND ((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) <= p_max_delta + 1e-12
              AND v_spent + (((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n)) <= v_bgt + 1e-9
            ORDER BY
                (((r1.n::double precision * m.n::double precision) / (r1.n + m.n)::double precision)
                  * acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n)) ASC,
                acy_vec_dist_sq(r1.ls_vec, r1.n, m.ls_vec, m.n) ASC,
                m.cluster_id ASC
            LIMIT 1
            FOR UPDATE OF m SKIP LOCKED;
        END IF;

        IF NOT FOUND THEN
            UPDATE micro_clusters
            SET checked_count = r1.checked_count + 1
            WHERE run_id = p_run_id AND cluster_id = r1.cluster_id;
            CONTINUE;
        END IF;

        v_dist_sq := acy_vec_dist_sq(r1.ls_vec, r1.n, r2.ls_vec, r2.n);
        v_delta := ((r1.n::double precision * r2.n::double precision)
                    / (r1.n + r2.n)::double precision) * v_dist_sq;

        IF v_delta < 0 THEN
            v_delta := 0.0;
        END IF;

        UPDATE micro_clusters
        SET n = r1.n + r2.n,
            ls_x = r1.ls_x + r2.ls_x,
            ls_y = r1.ls_y + r2.ls_y,
            ss_x = r1.ss_x + r2.ss_x,
            ss_y = r1.ss_y + r2.ss_y,
            ls_vec = acy_vec_add(r1.ls_vec, r2.ls_vec),
            ss_vec = acy_vec_add(r1.ss_vec, r2.ss_vec),
            lt = r1.lt + r2.lt,
            st = r1.st + r2.st,
            first_time = LEAST(r1.first_time, r2.first_time),
            last_time = GREATEST(r1.last_time, r2.last_time),
            idlist = acy_idlist_union(r1.idlist, r2.idlist),
            checked_count = GREATEST(r1.checked_count, r2.checked_count) + 1
        WHERE run_id = p_run_id AND cluster_id = r1.cluster_id;

        DELETE FROM micro_clusters
        WHERE run_id = p_run_id AND cluster_id = r2.cluster_id;

        UPDATE compaction_budgets
        SET spent = spent + v_delta,
            updated_at = clock_timestamp()
        WHERE run_id = p_run_id AND bucket = r1.bucket;

        v_merges := v_merges + 1;
        v_added_sse := v_added_sse + v_delta;
    END LOOP;

    v_duration_ms := GREATEST(0.0, EXTRACT(EPOCH FROM (clock_timestamp() - v_t0)) * 1000.0);

    INSERT INTO compaction_log(run_id, strategy, examined, merges, added_sse, duration_ms)
    VALUES (
        p_run_id,
        CASE WHEN p_use_grid THEN 'grid' ELSE 'all_pairs' END,
        v_examined,
        v_merges,
        v_added_sse,
        v_duration_ms
    );

    RETURN QUERY SELECT v_examined, v_merges, v_added_sse;
END;
$$;

CREATE OR REPLACE FUNCTION compact_step(p_run_id UUID)
RETURNS TABLE(examined INTEGER, merges INTEGER, added_sse DOUBLE PRECISION)
LANGUAGE SQL
AS $$
    SELECT * FROM compact_step_v2(p_run_id, 2.0, 1.0, 128, 200.0, TRUE);
$$;

CREATE OR REPLACE FUNCTION compact_micro_clusters(p_run_id UUID)
RETURNS TABLE(examined INTEGER, merges INTEGER, added_sse DOUBLE PRECISION)
LANGUAGE SQL
AS $$
    SELECT * FROM compact_step_v2(p_run_id, 2.0, 1.0, 128, 200.0, TRUE);
$$;
