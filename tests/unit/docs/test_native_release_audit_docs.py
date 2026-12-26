"""The changelog states the limits of native tuning and calibration."""

from __future__ import annotations

from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[3] / "CHANGELOG.md"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def test_changelog_publishes_invalid_conformal_sidecar_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "invalid `conformal/` sidecar" in text
    assert "fails sidecar validation instead of falling back to uncalibrated prediction" in text
    assert "A structurally complete sidecar whose `calibrated_result.json` has non-empty predictions" in text
    assert "but no canonical physical `sample_ids` is rejected before raw model prediction runs" in text
    assert "invalid conformal identity cannot be hidden by a successful uncalibrated replay" in text


def test_changelog_publishes_conformal_reload_identity_fail_closed_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Conformal reload identity is fail-closed" in text
    assert "Filesystem conformal stores, workspace `conformal_results` rows and `.n4a` conformal sidecars" in text
    assert "whose non-empty prediction cohort lacks canonical physical `sample_ids` fails reload" in text
    assert "Corrupted workspace conformal rows with the same missing prediction identity are rejected" in text
    assert "`load_workspace_calibrated_result(...)` and `load_workspace_calibrated_predict_result(...)`" in text
    assert "before a partial `CalibratedRunResult` or conformal `PredictResult` can be exposed" in text
    assert "Empirical `ConformalMetricSet` diagnostics now fail closed" in text
    assert "observed coverage, coverage gap, width, interval score or count consistency" in text
    assert "positive infinity remains valid for unbounded interval metrics" in text
    assert "Direct `ConformalIntervalBlock` and `CalibratedPredictionBlock` construction now fails closed" in text
    assert "coverage-key mismatches, interval shape mismatches, inverted bounds" in text
    assert "negative or non-row-aligned `qhat` values" in text
    assert "Direct `SplitConformalCalibrator` construction now validates retained residual scores" in text
    assert "negative scores, edited `qhat` values or unsupported vocabulary fail closed" in text
    assert "Version fields on conformal cohort manifests, calibration artifacts and calibrated results are strict integer contract tags" in text
    assert "numeric strings fail closed instead of being coerced to schema version `1`" in text
    assert "Optional conformal artifact identity strings" in text
    assert "invalid direct-construction and reload payloads fail closed before provenance publication" in text
    assert "Guarantee metadata string fields" in text
    assert "fail closed instead of being stringified" in text
    assert "Workspace conformal-row metadata is validated before insertion" in text
    assert "Public conformal result metadata now uses the same strict JSON-native boundary" in text
    assert "`predict_calibrated(..., result_metadata=...)` before generated guarantee" in text
    assert "keyword registry publishes both entries with the same strict schema" in text
    assert "Robustness workspace metadata uses the same strict JSON-native row boundary" in text
    assert "`save_workspace_robustness_report(...)` and" in text
    assert "`robustness(..., workspace_path=..., workspace_metadata=...)` fail closed" in text
    assert "Prediction workspace publication now applies the same strict JSON-native boundary" in text
    assert "`save_workspace_predict_result(..., metadata=..., result_metadata=...)`" in text
    assert "conformal_guarantee_status.version` must be the strict integer `1`" in text
    assert "`ConformalCalibrationSpec` validates direct construction the same way as" in text
    assert "coverage values must be real numeric scalars, not booleans or numeric strings" in text
    assert "strict non-boolean integer grouped `n_samples` summaries" in text
    assert "Conformal calibration cohort rows built directly or reloaded from JSON now require" in text
    assert "strict JSON-native metadata with string keys, before the cohort manifest can be fingerprinted" in text
    assert "optional serialized `n_samples` summary must also be a strict non-boolean integer matching the row count" in text
    assert "Serialized method/unit contract fields reject arbitrary Python objects instead of accepting their" in text
    assert "`__str__` output as evidence" in text
    assert "Row-aligned calibration metadata supplied as either column mappings or per-row mappings uses the same strict key rule" in text
    assert "non-string or whitespace-padded metadata keys fail before manifest JSON coercion" in text
    assert "Status `predictor_fingerprint`, `calibration_data_fingerprint`, `guarantee`, and `scope`" in text
    assert "must also match the embedded artifact on construction and reload" in text
    assert "A persisted status must include the complete generated field set" in text
    assert "otherwise `invalidated`" in text
    assert "The generated `limitations` list must also match the embedded artifact's guarantee mode exactly" in text
    assert "edited, shortened, empty or non-string limitation payloads fail closed" in text


def test_changelog_publishes_conformal_reload_interval_derivation_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Conformal reload intervals are artifact-derived" in text
    assert "Stored conformal quantiles must recompute from retained non-negative residual scores" in text
    assert "each materialized interval must equal `y_pred ± qhat`" in text
    assert "reject edited intervals or quantiles even when the stored JSON has been made self-consistent" in text


def test_changelog_publishes_grouped_conformal_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Grouped replayed-array conformal calibration" in text
    assert "`nirs4all.calibrate(..., group_by=...)` now executes grouped split conformal" in text
    assert "`prediction_groups` and `prediction_metadata` route prediction rows to retained group quantiles" in text
    assert "missing or unseen groups fail closed without global fallback" in text
    assert "Filesystem stores, workspace `conformal_results` rows, conformal-only `.n4a` bundles and model `.n4a` sidecars" in text
    assert "preserve `group_keys`, `group_calibrators`, row-aligned grouped `qhat` vectors" in text
    assert "strict non-boolean integer grouped `n_samples` summaries" in text
    assert "revalidate them on reload" in text


def test_changelog_publishes_joint_max_conformal_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Joint-max multi-target conformal calibration" in text
    assert '`nirs4all.calibrate(..., multi_target="joint_max")` now supports' in text
    assert "two-dimensional replayed-array regression outputs" in text
    assert "`max(abs(y_true - y_pred))` across target columns" in text
    assert "simultaneous target-vector guarantee" in text


def test_changelog_publishes_dagml_cache_namespace_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "DAG-ML D10 cache namespace boundary published" in text
    assert "Native training/replay objects carrying `cache_namespace_fingerprints`" in text
    assert "nirs4all forwards them unchanged through the native client" in text
    assert "DAG-ML owns validation, namespace-aware handle derivation" in text
    assert "file-store payload naming and columnar manifest exposure" in text
    assert "no nirs4all keyword for post-signature mutation" in text


def test_changelog_publishes_native_hpo_force_params_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Native HPO warm-start contract published" in text
    assert "`force_params` as a strict HPO contract key" in text
    assert "requires keys to be a subset of `tuning.space`" in text
    assert "preserves public decoded categorical values in results" in text
    assert "fails closed when n4m bindings do not expose native `optimizer.enqueue(...)`" in text


def test_changelog_publishes_n4m_failed_trial_reporting_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "n4m failed-trial reporting is fail-closed" in text
    assert "requires native bindings to expose either `optimizer.tell_result(...)`" in text
    assert '`optimizer.tell(...)` before it can preserve `TrialResult(state="FAIL")`' in text
    assert "Older bindings that cannot report failed candidates fail closed" in text
    assert "silently losing HPO tape evidence" in text


def test_changelog_publishes_optuna_pruned_trial_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Optuna pruned trials remain distinct in the HPO tape" in text
    assert '`optuna.exceptions.TrialPruned` as `TrialResult(state="PRUNED", value=None)`' in text
    assert '`score_extractor="pruned"`' in text
    assert "`TuningResult.summary_artifact()` counts `PRUNED` separately from `FAIL`" in text


def test_changelog_publishes_n4m_pruned_trial_boundary() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "n4m pruned trials use native `TrialStatus.PRUNED` or fail closed" in text
    assert 'preserves shared-objective prune exceptions as `TrialResult(state="PRUNED", value=None)`' in text
    assert "optimizer.tell_result(..., TrialStatus.PRUNED)" in text
    assert "Older bindings that cannot record a pruned terminal state fail closed" in text


def test_changelog_publishes_compact_tuning_summary_diagnostics() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Compact tuning summary diagnostics" in text
    assert "`TuningResult.summary_artifact()` now includes scalar `trials[*].diagnostics` fields" in text
    assert "`error_type`, `score_family`, `score_extractor`, `search_space_fingerprint` and `tuning_fingerprint`" in text
    assert "Candidate params and raw exception messages stay out of the compact summary" in text


def test_changelog_publishes_optuna_storage_resume_diagnostics() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Optuna storage resume reconstructs compact trial diagnostics" in text
    assert '`score_extractor="optuna_storage"`' in text
    assert '`score_extractor="failed"` and pruned rows use `score_extractor="pruned"`' in text
    assert "`TuningResult.trials` and summary artifacts" in text
    assert "existing materialized trial params do not match the current `tuning.space` keys" in text
    assert "mixing incompatible search spaces under the same `study_name`/`storage`" in text
    assert "Existing categorical values must also remain present in the current choices for their key" in text
    assert "removed or renamed choices fail closed before optimizer execution" in text
    assert "Existing numeric values must also remain inside the current range for their key" in text
    assert "narrowed ranges that exclude stored trials fail closed before optimizer execution" in text
    assert "stored values must also lie on that grid" in text
    assert "During storage-backed resume, `n_trials` is now treated as the target total trial count" in text
    assert "instead of an unconditional number of additional trials" in text
    assert "persist nirs4all `study.user_attrs`" in text
    assert "optimizer contract fingerprint and search-space fingerprint" in text
    assert "mismatched fingerprints fail closed during resume" in text
    assert "Restored Optuna `COMPLETE` rows must carry a finite numeric value" in text
    assert "missing or non-finite storage values fail closed" in text
    assert "Restored non-`COMPLETE` rows must not carry a final storage value" in text
    assert "failed, pruned or in-flight rows with final values are rejected" in text
    assert "Restored `RUNNING` rows fail closed during resume" in text
    assert "interrupted active trials cannot be safely recovered into a terminal HPO tape" in text
    assert "Restored terminal Optuna rows must keep exactly the current `tuning.space` parameter keys" in text
    assert "stored parameter table was removed fail closed" in text
    assert "Restored queued Optuna `WAITING` rows that already carry materialized params or `fixed_params`" in text
    assert "incompatible values are rejected before Optuna can consume them" in text
    assert "Restored Optuna trial numbers must be canonical unique integers" in text
    assert "non-integer or duplicate trial numbers fails closed" in text


def test_changelog_publishes_n4m_optimizer_checkpoint_resume() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "n4m optimizer checkpoints are resumable in the shared objective seam" in text
    assert '`storage="file:///absolute/checkpoint-dir"`' in text
    assert "native N4MOPT checkpoint bytes" in text
    assert "resume=True` reloads only a matching optimizer contract" in text
    assert "checkpoint with one completed trial and `n_trials=2` runs one remaining trial" in text
    assert "Restored trial rows are decoded back to public `TrialResult.params`" in text
    assert "ordered canonically by numeric trial id" in text
    assert "duplicate restored trial ids or ids that are not canonical integers" in text
    assert "Restored `COMPLETE` rows must carry a finite numeric score" in text
    assert "missing, boolean or non-finite scores fail closed" in text
    assert "Restored n4m non-`COMPLETE` rows must not carry a final score" in text
    assert "failed, pruned or cancelled checkpoint rows with scores are rejected" in text
    assert "Named categorical `options` whose optimizer labels differ from" in text
    assert "Restored checkpoint row params must still match the current `tuning.space` keys" in text
    assert "edited or incompatible checkpoint keys, categorical choices, numeric ranges or numeric steps fail closed" in text
    assert '`score_extractor="failed"`, `score_extractor="pruned"` or' in text
    assert '`score_extractor="cancelled"` diagnostics for summary cards' in text
    assert "Non-terminal checkpoint rows such as `RUNNING` fail closed during resume" in text


def test_changelog_publishes_workspace_predict_result_helper() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Direct workspace prediction-to-`PredictResult` helper" in text
    assert "`nirs4all.save_workspace_predict_result(workspace_path, result, ...)`" in text
    assert "`nirs4all.predict(..., save_to_workspace=True, workspace_result_metadata=...)`" in text
    assert "`nirs4all.load_workspace_predict_result(workspace_path, prediction_id)`" in text
    assert "`nirs4all.load_workspace_predict_results(workspace_path, dataset_name=None)`" in text
    assert "explicit publisher, prediction-time publisher shortcut, one-record loader and bulk workspace/store bridges as public APIs" in text
    assert "publisher writes `PredictResult` values plus optional executable `X`/`spectra` evidence and `result_metadata`" in text
    assert "convert through `PredictResult.from_prediction_record()`" in text
    assert "preserve sample ids, model metadata, intervals and conformal/tuning/robustness replay provenance" in text


def test_changelog_publishes_workspace_prediction_robustness_helper() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Direct workspace prediction-to-robustness helper" in text
    assert "`nirs4all.robustness_from_workspace_prediction(workspace_path, prediction_id, ...)`" in text
    assert "loads one stored prediction through the public `PredictResult` bridge" in text
    assert "consumes executable stored `X`/`spectra` plus `predictor_bundle` evidence" in text
    assert "linked to the same `prediction_id`" in text
    assert "workspace robustness from-prediction --prediction-id" in text
    assert "`--y-true`/`--y-true-json`, `--scenarios-json`, optional slicing metadata" in text
    assert "same JSON/summary/Markdown/HTML/Parquet/artifact output formats" in text
    assert "Executable spectral/OOD evidence publishing through `Predictions`" in text
    assert "accepts `X=...`, `spectra=...`, and `result_metadata=...`" in text
    assert "preserves the same sidecar evidence during workspace consolidation" in text


def test_changelog_publishes_native_keyword_effect_quick_map() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Native keyword/effect quick map published" in text
    assert "links each supported syntax" in text
    assert "`run.tuning.force_params`, `run.tuning.score_data`, temporary conformal scoring" in text
    assert "workspace `Predictions` bridge" in text
    assert "runtime effect, published evidence and fail-closed boundary" in text
    assert "release audit and extended Python API index point to the same map" in text
    assert "`PredictResult.calibration_replay_source`" in text
    assert "`PredictResult.tuning_calibration_source`" in text
    assert "`PredictResult.spectral_replay_evidence_status`" in text
    assert "instead of scraping sidecar rows or synthesizing missing spectral replay inputs" in text


def test_changelog_publishes_fail_loud_predict_result_guarantee_display() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Fail-loud conformal guarantee display in `PredictResult`" in text
    assert "string representation reports the guarantee status, effective engine and selected coverages" in text


def test_changelog_publishes_fail_loud_robustness_guarantee_exports() -> None:
    text = _normalized(CHANGELOG.read_text(encoding="utf-8"))

    assert "Markdown and HTML robustness exports now render fail-loud conformal guarantee details" in text
    assert "requested/effective engine, method, unit, selected and calibrated coverages" in text
    assert "robustness `summary.json` artifact and its JSON Schema now also carry optional `conformal_guarantee_status` and `spectral_replay`" in text
    assert "spectral replay provenance without parsing the full report" in text
