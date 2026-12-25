"""Reusable SQL query builders for :class:`WorkspaceStore`.

This module provides parameterised SQL constants and helper functions
for building dynamic ``WHERE`` clauses.  All queries use ``?``
style positional parameters for safe parameterised execution via SQLite.
"""

from __future__ import annotations

from nirs4all.core.task_type import _TASK_TYPE_ALIASES

# =========================================================================
# Run queries
# =========================================================================


INSERT_RUN = """
INSERT INTO runs (run_id, name, config, datasets, status)
VALUES (?, ?, ?, ?, 'running')
"""

COMPLETE_RUN = """
UPDATE runs
SET status = 'completed',
    completed_at = current_timestamp,
    summary = ?
WHERE run_id = ?
"""

FAIL_RUN = """
UPDATE runs
SET status = 'failed',
    completed_at = current_timestamp,
    error = ?
WHERE run_id = ?
"""

# =========================================================================
# Pipeline queries
# =========================================================================

GET_PIPELINE = "SELECT * FROM pipelines WHERE pipeline_id = ?"


INSERT_PIPELINE = """
INSERT INTO pipelines
    (pipeline_id, run_id, name, expanded_config, original_template,
     generator_choices, dataset_name, dataset_hash, status)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running')
"""

COMPLETE_PIPELINE = """
UPDATE pipelines
SET status = 'completed',
    completed_at = current_timestamp,
    best_val = ?,
    best_test = ?,
    metric = ?,
    duration_ms = ?
WHERE pipeline_id = ?
"""

FAIL_PIPELINE = """
UPDATE pipelines
SET status = 'failed',
    completed_at = current_timestamp,
    error = ?
WHERE pipeline_id = ?
"""

# =========================================================================
# Chain queries
# =========================================================================

GET_CHAIN = "SELECT * FROM chains WHERE chain_id = ?"

GET_CHAINS_FOR_PIPELINE = "SELECT * FROM chains WHERE pipeline_id = ?"

INSERT_CHAIN = """
INSERT INTO chains
    (chain_id, pipeline_id, steps, model_step_idx, model_class,
     preprocessings, fold_strategy, fold_artifacts, shared_artifacts,
     branch_path, source_index, dataset_name, relation_replay_manifest,
     relation_replay_version, relation_replay_fingerprint)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

UPDATE_CHAIN_SUMMARY = """
UPDATE chains SET
    model_name = ?,
    metric = ?,
    task_type = ?,
    best_params = ?,
    cv_val_score = ?,
    cv_test_score = ?,
    cv_train_score = ?,
    cv_fold_count = ?,
    cv_scores = ?,
    final_test_score = ?,
    final_train_score = ?,
    final_scores = ?,
    final_agg_test_score = ?,
    final_agg_train_score = ?,
    final_agg_scores = ?
WHERE chain_id = ?
"""

# =========================================================================
# Prediction queries
# =========================================================================

GET_PREDICTION = "SELECT * FROM predictions WHERE prediction_id = ?"

INSERT_PREDICTION = """
INSERT INTO predictions
    (prediction_id, pipeline_id, chain_id, dataset_name, model_name,
     model_class, fold_id, partition, val_score, test_score, train_score,
     metric, task_type, n_samples, n_features, scores, best_params,
     preprocessings, branch_id, branch_name, exclusion_count, exclusion_rate,
     refit_context, prediction_scope, prediction_level, evaluation_scope,
     reduction_role, reduction_id, physical_sample_id, origin_sample_id,
     derived_unit_id, unit_level, unit_id, row_id, sample_influence_weight)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

DELETE_PREDICTION = "DELETE FROM predictions WHERE prediction_id = ?"


# =========================================================================
# Conformal result queries
# =========================================================================


# =========================================================================
# Tuning result queries
# =========================================================================


# =========================================================================
# Robustness result queries
# =========================================================================


# =========================================================================
# Artifact queries
# =========================================================================

GET_ARTIFACT = "SELECT * FROM artifacts WHERE artifact_id = ?"

GET_ARTIFACT_BY_HASH = "SELECT * FROM artifacts WHERE content_hash = ?"

INSERT_ARTIFACT = """
INSERT INTO artifacts
    (artifact_id, artifact_path, content_hash, operator_class,
     artifact_type, format, size_bytes, ref_count)
VALUES (?, ?, ?, ?, ?, ?, ?, 1)
"""


INCREMENT_ARTIFACT_REF = """
UPDATE artifacts SET ref_count = ref_count + 1 WHERE artifact_id = ?
"""

DECREMENT_ARTIFACT_REF = """
UPDATE artifacts SET ref_count = ref_count - 1 WHERE artifact_id = ?
"""

GC_ARTIFACTS = """
SELECT artifact_id, artifact_path FROM artifacts WHERE ref_count <= 0
"""


# =========================================================================
# Log queries
# =========================================================================

INSERT_LOG = """
INSERT INTO logs
    (log_id, pipeline_id, step_idx, operator_class, event,
     duration_ms, message, details, level)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# =========================================================================
# Project queries
# =========================================================================


# =========================================================================
# Deletion queries
# =========================================================================


# --- Manual cascade queries ---


# =========================================================================
# Dynamic query builders
# =========================================================================

# ---- Chain summary (from v_chain_summary VIEW) --------------------------


def resolve_task_type_sql(filter_value: str) -> tuple[str, list[str]]:
    """Resolve a user-supplied task_type filter into a SQL condition fragment.

    Returns:
        ``(sql_fragment, params)`` — e.g. ``("task_type = ?", ["regression"])``
        or ``("task_type LIKE ?", ["%classification%"])``.
    """
    resolved = _TASK_TYPE_ALIASES.get(filter_value.lower())
    if resolved is None:
        return "task_type = ?", [filter_value]
    if resolved == "_any_classification":
        return "task_type LIKE ?", ["%classification%"]
    return "task_type = ?", [resolved]


def build_chain_predictions_query(
    *,
    chain_id: str,
    partition: str | None = None,
    fold_id: str | None = None,
) -> tuple[str, list[object]]:
    """Build a drill-down query for individual predictions of a chain.

    Args:
        chain_id: Required chain identifier.
        partition: Optional partition filter (``"train"``, ``"val"``, ``"test"``).
        fold_id: Optional fold identifier filter.

    Returns:
        ``(sql, params)`` ready for ``conn.execute(sql, params)``.
    """
    conditions: list[str] = ["chain_id = ?"]
    params: list[object] = [chain_id]

    if partition is not None:
        conditions.append("partition = ?")
        params.append(partition)

    if fold_id is not None:
        conditions.append("fold_id = ?")
        params.append(fold_id)

    where = " WHERE " + " AND ".join(conditions)
    sql = f"SELECT * FROM predictions{where} ORDER BY partition, fold_id"
    return sql, params


def build_prediction_query(
    *,
    dataset_name: str | None = None,
    model_class: str | None = None,
    partition: str | None = None,
    fold_id: str | None = None,
    branch_id: int | None = None,
    pipeline_id: str | None = None,
    run_id: str | None = None,
    task_type: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> tuple[str, list[object]]:
    """Build a full ``SELECT`` query for the predictions table.

    Supports joining through ``pipelines`` when filtering by *run_id*.

    Args:
        task_type: Filter by task type.  Supports aliases:
            ``"regression"``/``"reg"``, ``"classification"``/``"clf"``
            (matches both binary and multiclass), ``"binary"``,
            ``"multiclass"``.

    Returns:
        ``(sql, params)`` ready for ``conn.execute(sql, params)``.
    """
    needs_join = run_id is not None
    base = "SELECT pr.* FROM predictions pr JOIN pipelines pl ON pr.pipeline_id = pl.pipeline_id" if needs_join else "SELECT * FROM predictions"

    conditions: list[str] = []
    params: list[object] = []
    prefix = "pr." if needs_join else ""

    for col, val in [
        ("dataset_name", dataset_name),
        ("model_class", model_class),
        ("partition", partition),
        ("fold_id", fold_id),
        ("branch_id", branch_id),
        ("pipeline_id", pipeline_id),
    ]:
        if val is None:
            continue
        full_col = f"{prefix}{col}"
        if isinstance(val, str) and "%" in val:
            conditions.append(f"{full_col} LIKE ?")
        else:
            conditions.append(f"{full_col} = ?")
        params.append(val)

    if run_id is not None:
        conditions.append("pl.run_id = ?")
        params.append(run_id)

    if task_type is not None:
        sql_frag, tt_params = resolve_task_type_sql(task_type)
        conditions.append(f"{prefix}{sql_frag}" if prefix else sql_frag)
        params.extend(tt_params)

    where = ""
    if conditions:
        where = " WHERE " + " AND ".join(conditions)

    order = f" ORDER BY {prefix}created_at DESC"
    pagination = ""
    if limit is not None:
        pagination += " LIMIT ?"
        params.append(limit)
    if offset:
        pagination += " OFFSET ?"
        params.append(offset)

    return base + where + order + pagination, params


# =========================================================================
# Chain summary query builders (v_chain_summary VIEW)
# =========================================================================


def _append_filter_conditions(
    conditions: list[str],
    params: list[object],
    pairs: list[tuple[str, object]],
) -> None:
    """Append list-aware AND filter conditions for ``(column, value)`` pairs.

    ``None`` values are skipped; lists/tuples become ``IN (...)``; strings
    containing ``%`` become ``LIKE``; everything else an equality match.
    """
    for col, val in pairs:
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            if len(val) == 0:
                continue
            if len(val) == 1:
                conditions.append(f"{col} = ?")
                params.append(val[0])
            else:
                placeholders = ", ".join("?" for _ in val)
                conditions.append(f"{col} IN ({placeholders})")
                params.extend(val)
        elif isinstance(val, str) and "%" in val:
            conditions.append(f"{col} LIKE ?")
            params.append(val)
        else:
            conditions.append(f"{col} = ?")
            params.append(val)


def _scoped_chain_summary_source(score_scope: str | None) -> str:
    """Join raw prediction aggregates for an explicitly requested score scope."""
    if score_scope is None:
        return "v_chain_summary"
    if score_scope not in {"cv", "all", "final"}:
        raise ValueError(f"Invalid score_scope: {score_scope!r}")
    final = "(refit_context IS NOT NULL OR fold_id IN ('final', 'fold_final'))"
    condition = {"cv": f"NOT {final}", "final": final, "all": "1"}[score_scope]
    return f"""v_chain_summary JOIN (
        SELECT chain_id AS scope_chain_id,
               '{score_scope}' AS score_scope,
               AVG(val_score) AS avg_val_score, MIN(val_score) AS min_val_score, MAX(val_score) AS max_val_score,
               AVG(test_score) AS avg_test_score, MIN(test_score) AS min_test_score, MAX(test_score) AS max_test_score,
               AVG(train_score) AS avg_train_score, MIN(train_score) AS min_train_score, MAX(train_score) AS max_train_score,
               COUNT(*) AS prediction_count, COUNT(DISTINCT fold_id) AS fold_count,
               json_group_array(prediction_id) AS prediction_ids, json_group_array(DISTINCT fold_id) AS fold_ids
        FROM predictions WHERE {condition}
            AND fold_id NOT IN ('avg', 'w_avg', 'fold_avg', 'fold_w_avg') AND SUBSTR(fold_id, -4) != '_agg'
        GROUP BY chain_id
    ) scoped ON scoped.scope_chain_id = v_chain_summary.chain_id"""


def build_chain_summary_query(
    *,
    run_id: str | list[str] | None = None,
    pipeline_id: str | list[str] | None = None,
    chain_id: str | list[str] | None = None,
    dataset_name: str | list[str] | None = None,
    model_class: str | list[str] | None = None,
    metric: str | None = None,
    task_type: str | None = None,
    score_scope: str | None = None,
) -> tuple[str, list[object]]:
    """Build a query against the ``v_chain_summary`` VIEW.

    Returns one row per chain with CV averages, final scores,
    multi-metric JSON, and chain metadata.

    All filters are optional and combined with ``AND``.
    String filters accept a single value or a list of values (``IN``).

    Returns:
        ``(sql, params)`` ready for ``conn.execute(sql, params)``.
    """
    conditions: list[str] = []
    params: list[object] = []

    _append_filter_conditions(
        conditions,
        params,
        [
            ("run_id", run_id),
            ("pipeline_id", pipeline_id),
            ("chain_id", chain_id),
            ("dataset_name", dataset_name),
            ("model_class", model_class),
            ("metric", metric),
            ("task_type", task_type),
        ],
    )

    where = ""
    if conditions:
        where = " WHERE " + " AND ".join(conditions)

    source = _scoped_chain_summary_source(score_scope)
    return f"SELECT * FROM {source}{where} ORDER BY chain_id ASC", params


