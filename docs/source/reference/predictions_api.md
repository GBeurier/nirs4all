# Predictions API Reference

This page is the API reference for the prediction-related classes. For conceptual guidance and practical workflows, see the [Predictions User Guide](/user_guide/predictions/index.md).

## Module-Level Functions

### nirs4all.predict()

```python
nirs4all.predict(
    model=None,          # Path to .n4a bundle, prediction dict, or Path
    data=None,           # numpy array, tuple, dict, path, or SpectroDataset
    *,
    chain_id=None,       # Chain ID for store-based prediction (alternative to model)
    trust_host_state=False, # Allow the Python model of a reopened workspace
    workspace_path=None, # Workspace root (required with chain_id outside a session)
    name="prediction_dataset",
    output=None,         # Name of one output, for a model with several outputs
    all_predictions=False,
    session=None,
    verbose=0,
    coverage=None,      # Select already-materialized conformal intervals
    save_to_workspace=False,
    workspace_metadata=None,
    workspace_result_metadata=None,
    **runner_kwargs,
) -> PredictResult
```

Main prediction paths:

- **Store-based** (preferred): pass `chain_id` to replay a stored chain directly from the workspace.
- **Model-based**: pass `model` (bundle path, prediction dict, or config path).
- **Calibrated replayed-array**: pass a `CalibratedRunResult` or conformal result archive as `model`, plus `data={"y_pred": ..., "sample_ids": ...}`.
- **Attached conformal model bundle**: `predict()` gives the points of a model `.n4a` bundle carrying a conformal sidecar, and refuses `coverage=...`. Give the points to `nirs4all.predict_calibrated(bundle, y_pred=..., prediction_sample_ids=...)` to get the intervals.

`coverage` accepts one finite coverage or a non-empty list of finite, unique coverages that were materialized during calibration. It selects existing intervals and updates `conformal_guarantee_status`; it does not fit a new calibrator. `predict_calibrated()` validates the sidecar of a bundle.

The contract of the direct call `predict(bundle, coverage=...)`, which this release refuses, is: `all_predictions=True` remains fail-closed until every returned prediction entry can carry calibrated identity mapping. If a model bundle contains an invalid `conformal/` sidecar, prediction fails validation instead of falling back to an uncalibrated path. A structurally complete sidecar whose `calibrated_result.json` has non-empty predictions but no canonical physical `sample_ids` is also rejected before the raw model prediction runs.

`save_to_workspace=True` publishes the returned prediction through
`nirs4all.save_workspace_predict_result(...)`, adds
`workspace_prediction_id` to `result.metadata`, and stores optional
`workspace_metadata` / `workspace_result_metadata` alongside row-aligned
executable `X` when it is available from `data`. It publishes prediction
evidence only; conformal result artifacts and interval guarantees remain owned
by `save_workspace_calibrated_result(...)`.

`model` and `chain_id` are mutually exclusive.

See: {doc}`/user_guide/predictions/making_predictions`

### nirs4all.run()

```python
nirs4all.run(
    pipeline,            # List of steps, dict, path, or PipelineConfigs
    dataset,             # Path, arrays, dict, SpectroDataset, or DatasetConfigs
    *,
    name="",
    session=None,
    verbose=1,
    save_artifacts=True,
    save_charts=True,
    plots_visible=False,
    random_state=None,
    refit=True,           # Refit the best variant; {"top_k": n} refits the best n; False: no refit
    cache=None,           # Leave unset: every CacheConfig is refused
    project=None,         # Optional project name to tag the run with
    report_naming="nirs", # Titles of the scores in result.report(): "nirs" or "ml"
    **runner_kwargs,
) -> RunResult
```

See: {doc}`/user_guide/predictions/analyzing_results`

### nirs4all.retrain()

```python
nirs4all.retrain(
    source,              # Prediction dict, path to .n4a bundle, or config path
    data,                # New dataset
    *,
    mode="full",         # "full" or "transfer" ("finetune" is refused)
    name="retrain_dataset",
    new_model=None,
    epochs=None,
    session=None,
    verbose=1,
    save_artifacts=True,
    **kwargs,
) -> RunResult
```

See: {doc}`/user_guide/predictions/advanced_predictions`

### nirs4all.explain()

```python
nirs4all.explain(
    model,               # Result of run, one of its rows, or path of a .n4a file
    data,                # Data to explain
    *,
    name="explain_dataset",
    session=None,
    verbose=1,
    plots_visible=True,
    n_samples=None,
    explainer_type="auto",
    **shap_params,
) -> ExplainResult
```

See: {doc}`/user_guide/predictions/advanced_predictions`

---

## Result Classes

### RunResult

Returned by `nirs4all.run()` and `nirs4all.retrain()`.

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `best` | dict | Best prediction entry (ranked by validation score) |
| `best_score` | float | Best model's primary test score |
| `best_rmse` | float | Best model's RMSE (NaN if unavailable) |
| `best_r2` | float | Best model's R2 (NaN if unavailable) |
| `best_accuracy` | float | Best model's accuracy (NaN if unavailable) |
| `num_predictions` | int | Total number of predictions |
| `artifacts_path` | Path or None | Path to run artifacts directory |

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `top(n, **kwargs)` | PredictionResultsList | Top N predictions by ranking |
| `filter(**kwargs)` | list[dict] | Filter predictions by criteria |
| `get_datasets()` | list[str] | Unique dataset names |
| `get_models()` | list[str] | Unique model names |
| `export(output_path, format="n4a", source=None, chain_id=None)` | Path | Export model to bundle |
| `export_model(output_path, source=None, format=None, fold=None)` | Path | Export model artifact only |
| `summary()` | str | Multi-line summary string |
| `report(naming=None)` | list[dict] | Report table: one row for each model, with its scores |
| `validate(...)` | dict | Check for common issues |

**top() keyword arguments:**

- `rank_metric`: Metric to rank by (default: stored metric)
- `rank_partition`: Partition to rank on (default: `"val"`)
- `display_metrics`: List of additional metrics to compute for display
- `display_partition`: Partition for display metrics (default: `"test"`)
- `ascending`: Sort order (None infers from metric)
- `group_by`: Group results by column(s) -- returns top N per group
- `return_grouped`: If True with group_by, return dict of group to results
- `by_repetition` (or `aggregate`): Aggregate the predictions of each sample. `True` uses the `repetition` column of the dataset; a string is a metadata column or `"y"`
- `repetition_method` (or `aggregate_method`): `"mean"`, `"median"`, or `"vote"`. No effect for a classifier: the method of the dataset decides

### PredictResult

Returned by `nirs4all.predict()`.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `y_pred` | numpy.ndarray | Predicted values |
| `metadata` | dict | Additional prediction metadata |
| `sample_indices` | numpy.ndarray or None | Indices of predicted samples |
| `sample_ids` | list[str] or None | Identities of predicted samples |
| `y_proba` | numpy.ndarray or None | Class probabilities |
| `class_names` | list or None | Classes, in the order of the `y_proba` columns |
| `model_name` | str | Name of the model used |
| `preprocessing_steps` | list[str] | Preprocessing steps applied |
| `intervals` | dict[float, Any] | Materialized conformal intervals keyed by coverage |

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `values` | numpy.ndarray | Alias for y_pred |
| `shape` | tuple | Shape of prediction array |
| `is_multioutput` | bool | True if multi-output prediction |
| `interval_coverages` | tuple[float, ...] | Materialized interval coverages in deterministic order |
| `conformal_guarantee_status` | dict or None | Fail-loud guarantee metadata: status, engine, method, selected coverage, calibration replay source and invalidation reasons |
| `calibration_replay_source` | dict or None | Direct accessor for conformal calibration replay provenance, falling back from `conformal_guarantee_status` to top-level metadata |
| `tuning_calibration_source` | dict or None | Direct accessor for native tuning calibration provenance, including whether final conformal evidence came from `tuning.winner` instead of `tuning.score_data` |
| `robustness_evidence` | dict or None | Published robustness replay evidence metadata, read from `metadata.robustness_evidence` or `metadata.result_metadata.robustness_evidence` |
| `spectral_replay_evidence_status` | dict | Fail-closed readiness diagnostic for spectral/OOD replay evidence: reports whether published `X`/spectra markers, executable row-aligned `X`/spectra arrays, and a saved `predictor_bundle`/`model_path` are present |

Use `prediction.calibration_replay_source` when callers need the replay lane
directly without reaching into nested metadata.
Use `prediction.tuning_calibration_source` for the tuning/calibration boundary
when `run(tuning=..., calibration=...)` needs to show that `score_data` ranked
trials but did not supply final conformal evidence.
When a calibrated conformal result is loaded from a store or workspace with
`load_workspace_calibrated_result(...)`, call
`calibrated.to_predict_result()` to recover the same public prediction accessors
and interval API without re-parsing the serialized conformal payload.
Bindings and notebooks can use
`load_workspace_calibrated_predict_result(workspace, conformal_id)` for the same
conversion in one public call.
Use `prediction.spectral_replay_evidence_status` to inspect the available
spectral/OOD inputs. The diagnostic reports
`has_executable_X_or_spectra` for finite 2D arrays whose row count matches
`len(prediction)`. Provenance markers such as `"prediction_arrays.X"` do not
supply a matrix. A bundle locator is evidence of a declared replay source.
Execution still requires a compatible bundle from a trusted source.

Publish or load a standalone prediction through the public SDK:

```python
import nirs4all

# X_new, sample_ids and y_true contain the same observations in the same order.
prediction = nirs4all.predict(
    model="model.n4a",
    data={"X": X_new, "sample_ids": sample_ids},
)
prediction_id = nirs4all.save_workspace_predict_result(
    "workspace/",
    prediction,
    dataset_name="wheat",
    X=X_new,
    result_metadata={"robustness_evidence": {"predictor_bundle": "model.n4a"}},
)

restored = nirs4all.load_workspace_predict_result("workspace/", prediction_id)
all_predictions = nirs4all.load_workspace_predict_results("workspace/", dataset_name="wheat")
report = nirs4all.robustness_from_workspace_prediction(
    "workspace/",
    prediction_id,
    y_true=y_true,
    scenarios=[{"kind": "spectral_offset", "severity": 0.01}],
    save_to_workspace=True,
    workspace_robustness_id="wheat-spectral-audit",
)
```

`save_workspace_predict_result` retains row-aligned `X` or `spectra` as a
typed IO attachment. `load_workspace_predict_result` returns the restored
matrix, sample identities and replay metadata. The plural loader reads matching
standalone predictions and point-bearing evaluations. To publish at prediction
time, use `predict(..., save_to_workspace=True, workspace_result_metadata=...)`.
The returned metadata carries the new `workspace_prediction_id`.

`Predictions.from_workspace`, `store.query_predictions` and `store.get_prediction`
list this prediction with the rows of the runs. Its row has
`partition="prediction"` and `refit_context="standalone_prediction"`, and no run,
chain, fold or score. `top`, `get_best` and `store.top_predictions` never return
it, and it has no model to export.

For a supported workspace run created with `retain_inputs=True`, pass the
prediction ID of the measured final train or held-out test block to
`nirs4all.robustness_from_workspace_prediction(..., trust_host_state=True)`.
This authorizes Python execution of the recorded final REFIT. The SDK checks
the retained inputs, observation identities and baseline prediction before
perturbation. Validation folds cannot use this final model. The readiness
diagnostic exposes `trust_host_state_required` for the retained REFIT route.
Leave trusted execution disabled when inspecting results.

`Predictions.from_workspace(..., load_arrays=True)` reads SDK evaluation rows.
For the buffered table use `get_predict_result_by_id()` or
`to_predict_results()`. Metadata-only rows do not carry the point and spectral
arrays needed for these conversions. Use the public conformal result loaders
for separately persisted calibration artifacts and guarantees.

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `nirs4all.save_workspace_predict_result(workspace_path, result, X=None, spectra=None, result_metadata=None, ...)` | prediction id | Public publisher that writes a `PredictResult` and optional executable spectral/OOD evidence into the workspace prediction store |
| `nirs4all.load_workspace_predict_result(workspace_path, prediction_id)` | PredictResult | Public one-record workspace loader that opens the workspace with arrays and returns a native `PredictResult` |
| `nirs4all.load_workspace_predict_results(workspace_path, dataset_name=None)` | list[PredictResult] | Public bulk workspace loader that opens the workspace with arrays and converts all matching predictions into native `PredictResult` objects |
| `from_prediction_record(record)` | PredictResult | Class method converting a workspace/store prediction record loaded with arrays into a `PredictResult` while preserving conformal/tuning/robustness replay metadata |
| `Predictions.get_predict_result_by_id(prediction_id)` | PredictResult or None | Convenience method returning one buffered prediction as a native `PredictResult` |
| `Predictions.to_predict_results()` | list[PredictResult] | Bulk conversion of buffered prediction records into native `PredictResult` objects |
| `to_numpy()` | numpy.ndarray | Predictions as numpy array |
| `to_list()` | list[float] | Predictions as Python list |
| `to_dataframe(include_indices=True)` | pandas.DataFrame | Predictions as DataFrame |
| `flatten()` | numpy.ndarray | Flattened 1D predictions |
| `interval(coverage)` | Any | Interval block for one materialized coverage |

When conformal intervals are present, `str(result)` also reports the guarantee
status, effective engine and selected coverages so interactive Python users do
not have to infer a statistical guarantee from interval arrays alone.

### ExplainResult

Returned by `nirs4all.explain()`.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `shap_values` | Any | SHAP values (Explanation or ndarray) |
| `feature_names` | list[str] or None | Feature names |
| `base_value` | float or ndarray or None | Baseline prediction |
| `visualizations` | dict[str, Path] | Generated plot files |
| `explainer_type` | str | Method used, such as `linear_shap` |
| `model_name` | str | Explained model name |
| `n_samples` | int | Number of samples explained |

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `values` | numpy.ndarray | Raw SHAP values array |
| `shape` | tuple | Shape of SHAP values |
| `mean_abs_shap` | numpy.ndarray | Mean absolute SHAP per feature |
| `top_features` | list[str] | Features sorted by importance (descending) |

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `get_feature_importance(top_n=None, normalize=False)` | dict[str, float] | Feature importance ranking |
| `get_sample_explanation(idx)` | dict[str, float] | SHAP values for one sample |
| `to_dataframe(include_feature_names=True)` | pandas.DataFrame | SHAP values as DataFrame |

---

## PredictionResultsList

Returned by `RunResult.top()` and `Predictions.top()`. Extends Python's built-in `list` with additional methods.

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `save(path="results", filename=None)` | None | Save all predictions to structured CSV |
| `get(prediction_id)` | PredictionResult or None | Retrieve prediction by ID |

Supports all standard list operations: indexing, slicing, iteration, `len()`, etc.

## PredictionResult

A dict subclass representing a single prediction. Returned as elements of `PredictionResultsList`.

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `id` | str | Prediction identifier |
| `dataset_name` | str | Dataset name |
| `model_name` | str | Model name |
| `fold_id` | str | Fold identifier |
| `config_name` | str | Configuration name |
| `step_idx` | int | Pipeline step index |
| `op_counter` | int | Operation counter |

Additional fields are accessible via dict access (e.g., `pred["model_classname"]`, `pred.get("preprocessings")`).

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `save_to_csv(path_or_file, filename=None)` | None | Save to CSV file |
| `eval_score(metrics=None)` | dict | Compute metrics for this prediction |

---

## WorkspaceStore (Prediction Queries)

For store-level queries across runs. See full API in the storage reference.

**Prediction query methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `get_prediction(id, load_arrays=False)` | dict or None | Single prediction record |
| `query_predictions(**filters)` | polars.DataFrame | Filtered prediction records |
| `query_top_chains(metric=None, n=10, offset=0, **filters)` | polars.DataFrame | Best chains, ranked by validation score |

Use `query_predictions(...).write_parquet(path)` to write the rows to a Parquet file.

**Filter arguments for query_predictions:**

- `dataset_name`, `model_class`, `partition`, `fold_id`, `branch_id`, `pipeline_id`, `run_id`, `limit`, `offset`

## See Also

- {doc}`/user_guide/predictions/index` -- Predictions user guide (overview)
- {doc}`/user_guide/predictions/making_predictions` -- Practical prediction workflows
- {doc}`/user_guide/predictions/analyzing_results` -- Querying and visualization
- {doc}`/user_guide/predictions/exporting_models` -- Export formats
- {doc}`/user_guide/predictions/advanced_predictions` -- Transfer, retrain, SHAP
