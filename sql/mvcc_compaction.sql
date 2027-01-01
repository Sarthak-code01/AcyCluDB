-- =============================================================================
-- AcyCluDB Phase 3: MVCC-Aware Partition-Swap Compaction, LinUCB Bandit Logs,
-- and SQL-Native EvoGuard Cyber-Attack Lineage Tables & Functions
-- Idempotent PostgreSQL 17 Migration (100% compatible with Phase 1 & Phase 2)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Mode A: Baseline In-Place Compaction Table (fillfactor = 100 + secondary idx)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS micro_clusters_inplace (
    run_id     TEXT NOT NULL,
    bucket     BIGINT NOT NULL,
    mc_id      BIGINT NOT NULL,
    n          BIGINT NOT NULL CHECK (n > 0),
    ls         DOUBLE PRECISION[] NOT NULL,
    ss         DOUBLE PRECISION[] NOT NULL,
    idlist     BIGINT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, bucket, mc_id)
) WITH (fillfactor = 100);

CREATE INDEX IF NOT EXISTS idx_mc_inplace_idlist_gin
    ON micro_clusters_inplace USING GIN (idlist);

CREATE INDEX IF NOT EXISTS idx_mc_inplace_run_bucket_n
    ON micro_clusters_inplace (run_id, bucket, n);

-- -----------------------------------------------------------------------------
-- 2. Mode B: HOT-Tuned In-Place Compaction Table (fillfactor = 65, no idx on
--    mutated columns n/ls/ss/idlist/updated_at so PostgreSQL HOT updates trigger)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS micro_clusters_hot (
    run_id     TEXT NOT NULL,
    bucket     BIGINT NOT NULL,
    mc_id      BIGINT NOT NULL,
    n          BIGINT NOT NULL CHECK (n > 0),
    ls         DOUBLE PRECISION[] NOT NULL,
    ss         DOUBLE PRECISION[] NOT NULL,
    idlist     BIGINT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, bucket, mc_id)
) WITH (fillfactor = 65);

-- -----------------------------------------------------------------------------
-- 3. Mode C: Declaratively Range-Partitioned Archive Table (partition_swap)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS micro_clusters_part (
    run_id     TEXT NOT NULL,
    bucket     BIGINT NOT NULL,
    mc_id      BIGINT NOT NULL,
    n          BIGINT NOT NULL CHECK (n > 0),
    ls         DOUBLE PRECISION[] NOT NULL,
    ss         DOUBLE PRECISION[] NOT NULL,
    idlist     BIGINT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, bucket, mc_id)
) PARTITION BY RANGE (bucket);

-- Helper: Ensure a single-bucket range partition exists with local GIN index
CREATE OR REPLACE FUNCTION ensure_mc_bucket_partition(p_bucket BIGINT)
RETURNS TEXT
LANGUAGE plpgsql
AS $$
DECLARE
    v_part_name TEXT;
    v_idx_name  TEXT;
BEGIN
    v_part_name := format('micro_clusters_part_b%s', p_bucket);
    v_idx_name  := format('idx_mc_part_b%s_idlist_gin', p_bucket);

    IF to_regclass(format('%I', v_part_name)) IS NULL THEN
        EXECUTE format(
            'CREATE TABLE %I PARTITION OF micro_clusters_part '
            'FOR VALUES FROM (%L) TO (%L)',
            v_part_name, p_bucket, p_bucket + 1
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS %I ON %I USING GIN (idlist)',
            v_idx_name, v_part_name
        );
    END IF;

    RETURN v_part_name;
END;
$$;

-- -----------------------------------------------------------------------------
-- 4. Exact Additive CF Delta-SSE SQL Helper
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION mc_merge_delta_sse(
    n1 BIGINT, ls1 DOUBLE PRECISION[],
    n2 BIGINT, ls2 DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    d INT;
    i INT;
    diff DOUBLE PRECISION;
    sq_dist DOUBLE PRECISION := 0.0;
BEGIN
    IF n1 <= 0 OR n2 <= 0 THEN
        RETURN 0.0;
    END IF;
    d := COALESCE(array_length(ls1, 1), 0);
    FOR i IN 1..d LOOP
        diff := (ls1[i] / n1::DOUBLE PRECISION) - (ls2[i] / n2::DOUBLE PRECISION);
        sq_dist := sq_dist + diff * diff;
    END LOOP;
    RETURN ((n1::DOUBLE PRECISION * n2::DOUBLE PRECISION) / (n1 + n2)::DOUBLE PRECISION) * sq_dist;
END;
$$;

-- -----------------------------------------------------------------------------
-- 5. MVCC Forensics Metrics Table
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS mvcc_compaction_metrics (
    metric_id            BIGSERIAL PRIMARY KEY,
    run_id               TEXT NOT NULL,
    bucket               BIGINT NOT NULL,
    mode                 TEXT NOT NULL CHECK (mode IN ('inplace', 'inplace_hot', 'partition_swap', 'off')),
    target_relation      TEXT NOT NULL,
    rows_before          BIGINT NOT NULL,
    rows_after           BIGINT NOT NULL,
    merges_performed     BIGINT NOT NULL,
    added_sse            DOUBLE PRECISION NOT NULL,
    wal_bytes            BIGINT NOT NULL,
    n_live_tup           BIGINT NOT NULL,
    n_dead_tup           BIGINT NOT NULL,
    n_tup_upd            BIGINT NOT NULL,
    n_tup_hot_upd        BIGINT NOT NULL,
    hot_update_ratio     DOUBLE PRECISION NOT NULL,
    total_relation_bytes BIGINT NOT NULL,
    shared_hit_blocks    BIGINT NOT NULL DEFAULT 0,
    shared_read_blocks   BIGINT NOT NULL DEFAULT 0,
    elapsed_ms           DOUBLE PRECISION NOT NULL,
    recorded_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_mvcc_metrics_run_bucket
    ON mvcc_compaction_metrics (run_id, bucket, mode);

-- -----------------------------------------------------------------------------
-- 6. Contextual Bandit Decision Log Table (AutoCompactBandit / LinUCB)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS bandit_decisions (
    decision_id       BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL,
    bucket            BIGINT NOT NULL,
    context_vec       DOUBLE PRECISION[] NOT NULL,
    ucb_scores        JSONB NOT NULL,
    chosen_arm_idx    INT NOT NULL,
    chosen_arm_name   TEXT NOT NULL,
    arm_config        JSONB NOT NULL,
    reward            DOUBLE PRECISION,
    reward_components JSONB,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_bandit_decisions_run_bucket
    ON bandit_decisions (run_id, bucket);

-- -----------------------------------------------------------------------------
-- 7. EvoGuard Cyber-Attack Radar Alerts Table
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evoguard_alerts (
    alert_id          BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL,
    bucket_prev       BIGINT NOT NULL,
    bucket_curr       BIGINT NOT NULL,
    m_added_count     INT NOT NULL,
    m_deleted_count   INT NOT NULL,
    m_retained_count  INT NOT NULL,
    wasserstein_dist  DOUBLE PRECISION NOT NULL,
    z_score           DOUBLE PRECISION NOT NULL,
    is_alert          BOOLEAN NOT NULL,
    top_features      JSONB NOT NULL,
    summary           TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_evoguard_alerts_run_bucket
    ON evoguard_alerts (run_id, bucket_curr);
