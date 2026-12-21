"""SQLite schema definitions for the workspace store.

Defines the table schema used by :class:`WorkspaceStore`:
``runs``, ``pipelines``, ``chains``, ``predictions``,
``artifacts``, ``logs``, ``projects``, ``conformal_results``,
``tuning_results`` and ``robustness_results``.

Dense prediction arrays (y_true, y_pred, etc.) are stored in Parquet
sidecar files managed by :class:`ArrayStore`, not in SQLite.

The schema uses ``IF NOT EXISTS`` for all DDL statements, making
:func:`create_schema` safe to call repeatedly (idempotent).
"""

from __future__ import annotations

import sqlite3
import time

# =========================================================================
# Schema version
# =========================================================================

# Bump when the schema changes in a non-additive or otherwise
# version-significant way. Stamped into the database via PRAGMA user_version.
SCHEMA_VERSION: int = 5

# =========================================================================
# Refit context constants
# =========================================================================

REFIT_CONTEXT_STANDALONE: str = "standalone"
"""Refit context for a standalone refit (single model, no stacking)."""

REFIT_CONTEXT_STACKING: str = "stacking"
"""Refit context for a stacking-context refit (base model inside a stack)."""

# =========================================================================
# Table DDL
# =========================================================================

SCHEMA_DDL: str = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config TEXT,
    datasets TEXT,
    status TEXT DEFAULT 'running',
    created_at TIMESTAMP DEFAULT current_timestamp,
    completed_at TIMESTAMP,
    summary TEXT,
    error TEXT,
    project_id TEXT
);

CREATE TABLE IF NOT EXISTS pipelines (
    pipeline_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    name TEXT NOT NULL,
    expanded_config TEXT,
    original_template TEXT,
    generator_choices TEXT,
    dataset_name TEXT NOT NULL,
    dataset_hash TEXT,
    status TEXT DEFAULT 'running',
    created_at TIMESTAMP DEFAULT current_timestamp,
    completed_at TIMESTAMP,
    best_val REAL,
    best_test REAL,
    metric TEXT,
    duration_ms INTEGER,
    error TEXT
);

CREATE TABLE IF NOT EXISTS chains (
    chain_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES pipelines(pipeline_id),
    steps TEXT NOT NULL,
    model_step_idx INTEGER NOT NULL,
    model_class TEXT NOT NULL,
    preprocessings TEXT DEFAULT '',
    fold_strategy TEXT DEFAULT 'per_fold',
    fold_artifacts TEXT,
    shared_artifacts TEXT,
    branch_path TEXT,
    source_index INTEGER,
    model_name TEXT,
    metric TEXT,
    task_type TEXT,
    best_params TEXT,
    dataset_name TEXT,
    cv_val_score REAL,
    cv_test_score REAL,
    cv_train_score REAL,
    cv_fold_count INTEGER DEFAULT 0,
    cv_scores TEXT,
    final_test_score REAL,
    final_train_score REAL,
    final_scores TEXT,
    final_agg_test_score REAL,
    final_agg_train_score REAL,
    final_agg_scores TEXT,
    relation_replay_manifest TEXT,
    relation_replay_version INTEGER,
    relation_replay_fingerprint TEXT,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES pipelines(pipeline_id),
    chain_id TEXT REFERENCES chains(chain_id),
    dataset_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_class TEXT NOT NULL,
    fold_id TEXT NOT NULL,
    partition TEXT NOT NULL,
    val_score REAL,
    test_score REAL,
    train_score REAL,
    metric TEXT NOT NULL,
    task_type TEXT NOT NULL,
    n_samples INTEGER,
    n_features INTEGER,
    scores TEXT,
    best_params TEXT,
    preprocessings TEXT DEFAULT '',
    branch_id INTEGER,
    branch_name TEXT,
    exclusion_count INTEGER DEFAULT 0,
    exclusion_rate REAL DEFAULT 0.0,
    refit_context TEXT DEFAULT NULL,
    prediction_scope TEXT,
    prediction_level TEXT,
    evaluation_scope TEXT,
    reduction_role TEXT,
    reduction_id TEXT,
    physical_sample_id TEXT,
    origin_sample_id TEXT,
    derived_unit_id TEXT,
    unit_level TEXT,
    unit_id TEXT,
    row_id TEXT,
    sample_influence_weight REAL,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    artifact_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    operator_class TEXT,
    artifact_type TEXT,
    format TEXT DEFAULT 'joblib',
    size_bytes INTEGER,
    ref_count INTEGER DEFAULT 1,
    chain_path_hash TEXT,
    input_data_hash TEXT,
    dataset_hash TEXT,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS logs (
    log_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES pipelines(pipeline_id),
    step_idx INTEGER NOT NULL,
    operator_class TEXT,
    event TEXT NOT NULL,
    duration_ms INTEGER,
    message TEXT,
    details TEXT,
    level TEXT DEFAULT 'info',
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    color TEXT DEFAULT '#14b8a6',
    created_at TIMESTAMP DEFAULT current_timestamp,
    updated_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS conformal_results (
    conformal_id TEXT PRIMARY KEY,
    name TEXT DEFAULT '',
    run_id TEXT REFERENCES runs(run_id),
    pipeline_id TEXT REFERENCES pipelines(pipeline_id),
    chain_id TEXT REFERENCES chains(chain_id),
    prediction_id TEXT REFERENCES predictions(prediction_id),
    artifact_fingerprint TEXT NOT NULL,
    result_fingerprint TEXT NOT NULL,
    target_name TEXT,
    coverages TEXT NOT NULL,
    artifact_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS tuning_results (
    tuning_id TEXT PRIMARY KEY,
    name TEXT DEFAULT '',
    run_id TEXT REFERENCES runs(run_id),
    pipeline_id TEXT REFERENCES pipelines(pipeline_id),
    chain_id TEXT REFERENCES chains(chain_id),
    tuning_fingerprint TEXT NOT NULL,
    result_fingerprint TEXT NOT NULL,
    engine TEXT NOT NULL,
    metric TEXT NOT NULL,
    direction TEXT NOT NULL,
    best_value REAL NOT NULL,
    n_trials INTEGER NOT NULL,
    tuning_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS robustness_results (
    robustness_id TEXT PRIMARY KEY,
    name TEXT DEFAULT '',
    run_id TEXT REFERENCES runs(run_id),
    pipeline_id TEXT REFERENCES pipelines(pipeline_id),
    chain_id TEXT REFERENCES chains(chain_id),
    conformal_id TEXT REFERENCES conformal_results(conformal_id),
    prediction_id TEXT REFERENCES predictions(prediction_id),
    result_fingerprint TEXT NOT NULL,
    mode TEXT NOT NULL,
    scenario_count INTEGER NOT NULL,
    slice_by TEXT NOT NULL,
    report_json TEXT NOT NULL,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT current_timestamp
);
"""

# =========================================================================
# View DDL
# =========================================================================

VIEW_DDL: str = """
CREATE VIEW IF NOT EXISTS v_chain_summary AS
SELECT
    c.chain_id,
    c.pipeline_id,
    c.model_class,
    c.model_step_idx,
    c.model_name,
    c.preprocessings,
    c.branch_path,
    c.source_index,
    c.metric,
    c.task_type,
    c.best_params,
    c.dataset_name,
    c.cv_val_score,
    c.cv_test_score,
    c.cv_train_score,
    c.cv_fold_count,
    c.cv_scores,
    c.final_test_score,
    c.final_train_score,
    c.final_scores,
    c.final_agg_test_score,
    c.final_agg_train_score,
    c.final_agg_scores,
    c.relation_replay_manifest,
    c.relation_replay_version,
    c.relation_replay_fingerprint,
    pl.run_id,
    pl.status AS pipeline_status
FROM chains c
JOIN pipelines pl ON c.pipeline_id = pl.pipeline_id
WHERE EXISTS (
    SELECT 1
    FROM predictions p
    WHERE p.chain_id = c.chain_id
);
"""

# =========================================================================
# Index DDL
# =========================================================================

INDEX_DDL: str = """
CREATE INDEX IF NOT EXISTS idx_pipelines_run_id ON pipelines(run_id);
CREATE INDEX IF NOT EXISTS idx_pipelines_dataset ON pipelines(dataset_name);
CREATE INDEX IF NOT EXISTS idx_chains_pipeline_id ON chains(pipeline_id);
CREATE INDEX IF NOT EXISTS idx_predictions_pipeline_id ON predictions(pipeline_id);
CREATE INDEX IF NOT EXISTS idx_predictions_chain_id ON predictions(chain_id);
CREATE INDEX IF NOT EXISTS idx_predictions_dataset ON predictions(dataset_name);
CREATE INDEX IF NOT EXISTS idx_predictions_val_score ON predictions(val_score);
CREATE INDEX IF NOT EXISTS idx_predictions_partition ON predictions(partition);
CREATE UNIQUE INDEX IF NOT EXISTS idx_predictions_natural_key_v2 ON predictions(pipeline_id, chain_id, fold_id, partition, model_name, branch_id);
CREATE INDEX IF NOT EXISTS idx_logs_pipeline_id ON logs(pipeline_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_content_hash ON artifacts(content_hash);
CREATE INDEX IF NOT EXISTS idx_artifacts_cache_key ON artifacts(chain_path_hash, input_data_hash);
CREATE INDEX IF NOT EXISTS idx_artifacts_dataset_hash ON artifacts(dataset_hash);
CREATE INDEX IF NOT EXISTS idx_runs_project_id ON runs(project_id);
CREATE INDEX IF NOT EXISTS idx_conformal_results_run_id ON conformal_results(run_id);
CREATE INDEX IF NOT EXISTS idx_conformal_results_chain_id ON conformal_results(chain_id);
CREATE INDEX IF NOT EXISTS idx_conformal_results_result_fingerprint ON conformal_results(result_fingerprint);
CREATE INDEX IF NOT EXISTS idx_tuning_results_run_id ON tuning_results(run_id);
CREATE INDEX IF NOT EXISTS idx_tuning_results_pipeline_id ON tuning_results(pipeline_id);
CREATE INDEX IF NOT EXISTS idx_tuning_results_result_fingerprint ON tuning_results(result_fingerprint);
CREATE INDEX IF NOT EXISTS idx_tuning_results_tuning_fingerprint ON tuning_results(tuning_fingerprint);
CREATE INDEX IF NOT EXISTS idx_robustness_results_run_id ON robustness_results(run_id);
CREATE INDEX IF NOT EXISTS idx_robustness_results_chain_id ON robustness_results(chain_id);
CREATE INDEX IF NOT EXISTS idx_robustness_results_result_fingerprint ON robustness_results(result_fingerprint);
CREATE INDEX IF NOT EXISTS idx_robustness_results_mode ON robustness_results(mode);
"""

# =========================================================================
# Table names (ordered by dependency)
# =========================================================================

TABLE_NAMES: list[str] = [
    "runs",
    "pipelines",
    "chains",
    "predictions",
    "artifacts",
    "logs",
    "projects",
    "conformal_results",
    "tuning_results",
    "robustness_results",
]


def _current_view_definitions(conn: sqlite3.Connection) -> bool:
    """Compare the small view definitions without locking or scanning user data."""
    expected = " ".join(VIEW_DDL.strip().rstrip(";").split()).replace(" IF NOT EXISTS", "", 1)
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='view' AND name='v_chain_summary'").fetchone()
    return bool(row and row[0] and " ".join(row[0].strip().rstrip(";").split()) == expected)


def _check_supported_version(conn: sqlite3.Connection) -> int:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    unversioned = False
    if version == 0:
        # Read both together so a concurrent initialization cannot appear to
        # be a populated unversioned database.
        version, unversioned = conn.execute(
            "SELECT user_version, user_version = 0 AND EXISTS (SELECT 1 FROM sqlite_schema) FROM pragma_user_version"
        ).fetchone()
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"Workspace SQLite schema version {version} is newer than this nirs4all supports (max {SCHEMA_VERSION}). Upgrade nirs4all to open this workspace.")
    if unversioned or version not in (0, SCHEMA_VERSION):
        raise RuntimeError(
            f"Workspace SQLite schema version {version} is unsupported. This nirs4all requires schema {SCHEMA_VERSION}. "
            "Use a new workspace for this version of nirs4all."
        )
    return int(version)


def _enable_wal(conn: sqlite3.Connection) -> None:
    # Changing journal mode can report SQLITE_BUSY immediately when two
    # connections both try to initialize the same file. Respect the caller's
    # busy timeout while retrying the mode change.
    timeout = int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) / 1000
    deadline = time.monotonic() + timeout
    while conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            remaining = deadline - time.monotonic()
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or remaining <= 0:
                raise
            time.sleep(min(0.01, remaining))
            _check_supported_version(conn)


def create_schema(conn: sqlite3.Connection) -> None:
    """Initialize an empty database or open the current workspace schema.

    Initialization and current-version view repair are atomic. Concurrent
    initializers serialize schema changes. An existing caller transaction
    is preserved with a savepoint.
    """
    existing_version = _check_supported_version(conn)
    conn.execute("PRAGMA foreign_keys=ON")
    if existing_version == SCHEMA_VERSION and _current_view_definitions(conn):
        return

    # SQLite cannot change journal mode inside a caller-owned transaction.
    if not conn.in_transaction:
        _enable_wal(conn)

    owns_transaction = not conn.in_transaction
    conn.execute("BEGIN IMMEDIATE" if owns_transaction else "SAVEPOINT nirs4all_schema")
    try:
        # Another initializer may have completed while we waited for its lock.
        existing_version = _check_supported_version(conn)
        if existing_version == 0:
            for ddl in (SCHEMA_DDL, INDEX_DDL, VIEW_DDL):
                for statement in ddl.strip().rstrip(";").split(";"):
                    conn.execute(statement.strip())
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif not _current_view_definitions(conn):
            conn.execute("DROP VIEW IF EXISTS v_chain_summary")
            conn.execute(VIEW_DDL.strip())
    except BaseException:
        if owns_transaction:
            conn.rollback()
        else:
            conn.execute("ROLLBACK TO SAVEPOINT nirs4all_schema")
            conn.execute("RELEASE SAVEPOINT nirs4all_schema")
        raise
    else:
        if owns_transaction:
            conn.commit()
        else:
            conn.execute("RELEASE SAVEPOINT nirs4all_schema")
