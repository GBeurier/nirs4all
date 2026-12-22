"""Transfer search failures cannot publish a predictor from a reduced search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
import nirs4all.analysis.selector as selector_module
from nirs4all.analysis import (
    TransferCandidateRecord,
    TransferPreprocessingSelector,
    TransferResult,
    TransferSelectionError,
    TransferSelectionResults,
    get_base_preprocessings,
)
from nirs4all.controllers.data.auto_transfer_preproc import AutoTransferPreprocessingController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.bundle.generator import write_single_model_bundle
from nirs4all.pipeline.bundle.loader import BundleLoader
from nirs4all.pipeline.dagml.auto_transfer import DagMLAutoTransferPreprocessor, transfer_selection_metadata
from nirs4all.pipeline.dagml.host_container import open_n4a_source

from ._dagml_cli import dagml_cli_path

pytestmark = pytest.mark.parity

_SG_FAILURE = "injected applicable SG15d1 candidate failure"


@pytest.fixture
def transfer_views() -> tuple[np.ndarray, np.ndarray]:
    """Small deterministic cohorts with enough channels for the real SG15d1."""
    random = np.random.default_rng(1951)
    return random.normal(size=(24, 31)), random.normal(loc=0.15, size=(12, 31))


def _selector(**kwargs) -> TransferPreprocessingSelector:
    base = get_base_preprocessings()
    return TransferPreprocessingSelector(
        preset=None,
        preprocessings={name: base[name] for name in ("snv", "savgol15_d1", "gaussian")},
        n_components=3,
        k_neighbors=3,
        verbose=0,
        **kwargs,
    )


def _inject_sg_failure(monkeypatch) -> list[str]:
    original = selector_module.apply_pipeline
    reached: list[str] = []

    def apply_pipeline(features, transforms):
        if any(getattr(transform, "window_length", None) == 15 and getattr(transform, "deriv", None) == 1 for transform in transforms):
            reached.append("savgol15_d1")
            raise RuntimeError(_SG_FAILURE)
        return original(features, transforms)

    monkeypatch.setattr(selector_module, "apply_pipeline", apply_pipeline)
    return reached


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_applicable_sg_failure_retains_every_candidate_and_refuses_selection(transfer_views, monkeypatch, n_jobs: int) -> None:
    reached = _inject_sg_failure(monkeypatch)
    selector = _selector(n_jobs=n_jobs)
    with pytest.raises(TransferSelectionError, match=_SG_FAILURE) as error:
        selector.fit(*transfer_views)
    assert reached
    assert selector.results_ is None
    records = {record.name: record for record in error.value.candidate_records}
    assert set(records) == {"snv", "savgol15_d1", "gaussian"}
    assert records["savgol15_d1"].status == "failed"
    assert records["savgol15_d1"].exception_type == "RuntimeError"
    assert records["savgol15_d1"].message == _SG_FAILURE
    assert records["snv"].status == records["gaussian"].status == "completed"
    assert selector.candidate_records_ == error.value.candidate_records


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_non_finite_candidate_score_refuses_selection(transfer_views, monkeypatch, score: float) -> None:
    monkeypatch.setattr(selector_module, "compute_transfer_score", lambda *args, **kwargs: score)
    selector = _selector(n_jobs=2)
    with pytest.raises(TransferSelectionError) as error:
        selector.fit(*transfer_views)
    assert selector.results_ is None
    assert {record.name for record in error.value.candidate_records} == {"snv", "savgol15_d1", "gaussian"}
    assert all(record.status == "non_finite" and record.score is None for record in error.value.candidate_records)
    assert all(record.message for record in error.value.candidate_records)


def test_declared_applicability_excludes_before_transform_computation(transfer_views, monkeypatch) -> None:
    reached = _inject_sg_failure(monkeypatch)
    source, target = (features[:, :9] for features in transfer_views)

    def sg_applicability(source_features, target_features):
        assert source_features.shape[1] == target_features.shape[1] == 9
        return "declared SG15 window requires at least 15 channels"

    selector = _selector(n_jobs=2, applicability_checks={"savgol15_d1": sg_applicability})
    results = selector.fit(source, target)
    assert reached == []
    assert results.complete is True
    results.require_complete()
    records = {record.name: record for record in results.candidate_records}
    assert records["savgol15_d1"].status == "excluded"
    assert records["savgol15_d1"].reason == "declared SG15 window requires at least 15 channels"
    assert records["snv"].status == records["gaussian"].status == "completed"
    assert {result.name for result in results.ranking} == {"snv", "gaussian"}


def test_applicability_check_exception_is_failure_not_exclusion(transfer_views) -> None:
    def broken_applicability(source, target):
        raise RuntimeError("declared applicability provider failed")

    selector = _selector(n_jobs=1, applicability_checks={"savgol15_d1": broken_applicability})
    with pytest.raises(TransferSelectionError, match="declared applicability provider failed") as error:
        selector.fit(*transfer_views)
    failed = next(record for record in error.value.candidate_records if record.name == "savgol15_d1")
    assert failed.status == "failed"
    assert failed.exception_type == "RuntimeError"
    assert failed.reason is None


def test_failed_refit_clears_previous_successful_result(transfer_views, monkeypatch) -> None:
    selector = _selector(n_jobs=1)
    previous = selector.fit(*transfer_views)
    assert previous.complete
    assert all(record.status == "completed" for record in selector.candidate_records_)
    _inject_sg_failure(monkeypatch)
    with pytest.raises(TransferSelectionError):
        selector.fit(*transfer_views)
    assert selector.results_ is None
    assert len(selector.candidate_records_) == 3
    assert sum(record.status == "failed" for record in selector.candidate_records_) == 1


@pytest.mark.parametrize("conversion", ["best", "top_k", "to_preprocessing_list", "to_pipeline_spec"])
def test_incomplete_selection_cannot_be_converted_to_executable_recommendation(conversion: str) -> None:
    completed = TransferResult("snv", "single", ["snv"], 0.9, {}, 1.0)
    result = TransferSelectionResults(
        ranking=[completed], raw_metrics={}, complete=False,
        candidate_records=[TransferCandidateRecord("savgol15_d1", "single", "failed", exception_type="RuntimeError", message=_SG_FAILURE)],
    )
    with pytest.raises(TransferSelectionError):
        if conversion == "best":
            _ = result.best
        else:
            getattr(result, conversion)()


@pytest.mark.parametrize("failure", ["sg_exception", "non_finite"])
def test_production_run_refuses_incomplete_selection_before_model_fit(transfer_views, monkeypatch, tmp_path, failure: str) -> None:
    if failure == "sg_exception":
        _inject_sg_failure(monkeypatch)
        message = _SG_FAILURE
    else:
        monkeypatch.setattr(selector_module, "compute_transfer_score", lambda *args, **kwargs: np.nan)
        message = "non_finite"
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    model_fit_calls = []

    def unexpected_model_fit(*args, **kwargs):
        model_fit_calls.append(True)
        raise AssertionError("model fit must not follow an incomplete transfer search")

    monkeypatch.setattr(PLSRegression, "fit", unexpected_model_fit)
    source, target = transfer_views
    dataset = SpectroDataset("transfer_failure_refusal")
    dataset.add_samples(source, {"partition": "train"})
    dataset.add_samples(target, {"partition": "test"})
    dataset.add_targets(np.arange(len(source) + len(target), dtype=float).reshape(-1, 1))
    with pytest.raises(Exception, match=message):  # noqa: PT011 -- engine envelopes preserve the original candidate failure
        nirs4all.run(
            [{"auto_transfer_preproc": {"preset": "fast", "verbose": 0}}, PLSRegression(3)],
            dataset, engine="dag-ml", allow_fallback=False, workspace_path=tmp_path,
            save_artifacts=False, save_charts=False, verbose=0,
        )
    assert model_fit_calls == []


def _exclude_declared_sg15(source: np.ndarray, target: np.ndarray) -> str:
    """A caller-declared search restriction, retained separately from failures."""
    return "SG15d1 explicitly outside this qualification search"


@pytest.mark.parametrize("mode", ["1", "0"])
def test_native_archive_preserves_completed_candidate_records(transfer_views, monkeypatch, tmp_path, mode: str) -> None:
    cli = dagml_cli_path()
    if mode == "0" and not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", mode)
    monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    source, target = transfer_views
    dataset = SpectroDataset("transfer_record_archive")
    dataset.add_samples(source, {"partition": "train"})
    dataset.add_samples(target, {"partition": "test"})
    dataset.add_targets(np.concatenate((source[:, 0], target[:, 0])).reshape(-1, 1))
    config = {
        "preset": "fast", "top_k": 2, "use_augmentation": True, "verbose": 0,
    }
    result = nirs4all.run(
        [{"auto_transfer_preproc": config}, PLSRegression(3)], dataset,
        engine="dag-ml", allow_fallback=False, workspace_path=tmp_path / "workspace",
        save_charts=False, verbose=0,
    )
    try:
        expected = {"artifacts": [
            {"artifact_id": artifact["artifact_id"], "selections": transfer_selection_metadata(artifact["estimator"])}
            for artifact in result._dagml_refit_artifacts
        ]}
        assert expected["artifacts"]
        for artifact in expected["artifacts"]:
            assert artifact["selections"]
            for selection in artifact["selections"]:
                recommendation = selection["recommendation"]
                assert recommendation["complete"] is True
                records = {record["name"]: record for record in recommendation["candidate_records"]}
                assert records["savgol15_d1"]["status"] == "completed"
                assert records.keys() == get_base_preprocessings().keys()
                assert all(record["status"] == "completed" for record in records.values())
        archive = result.export(tmp_path / "complete_search.n4a")
        manifest = json.loads((result._dagml_results_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["transfer_preprocessing_selection"] == expected
        with open_n4a_source(archive) as source_archive:
            stored = source_archive.require_host().bundle_manifest
            assert stored["transfer_preprocessing_selection"] == expected

        def forbidden_selection(*args, **kwargs):
            raise AssertionError("archive replay must not repeat transfer selection")

        monkeypatch.setattr(TransferPreprocessingSelector, "fit", forbidden_selection)
        replay = nirs4all.predict(archive, target)
        assert np.isfinite(np.asarray(replay.y_pred)).all()
    finally:
        result.close()


def test_fitted_host_chain_preserves_declared_exclusions_in_archive(transfer_views, monkeypatch, tmp_path) -> None:
    source, target = transfer_views
    preprocessing = DagMLAutoTransferPreprocessor({
        "preset": "fast", "verbose": 0,
        "applicability_checks": {"savgol15_d1": _exclude_declared_sg15},
    })
    preprocessing.fit_with_views({"train": (source, None), "test": (target, None)})
    model = PLSRegression(3).fit(preprocessing.transform(source), source[:, 0])
    fitted = make_pipeline(preprocessing, model)
    selections = transfer_selection_metadata(fitted)
    assert len(selections) == 1
    recommendation = selections[0]["recommendation"]
    assert recommendation["complete"] is True
    records = {record["name"]: record for record in recommendation["candidate_records"]}
    assert records["savgol15_d1"]["status"] == "excluded"
    assert records["savgol15_d1"]["reason"] == _exclude_declared_sg15(source, target)
    assert any(record["status"] == "completed" for record in records.values())
    metadata = {"artifacts": [{"artifact_id": "qualification:fitted-host-chain", "selections": selections}]}
    archive = write_single_model_bundle(fitted, tmp_path / "declared_exclusions.n4a", provenance={"transfer_preprocessing_selection": metadata})
    with open_n4a_source(archive) as stored:
        assert stored.require_host().bundle_manifest["transfer_preprocessing_selection"] == metadata

    def forbidden_selection(*args, **kwargs):
        raise AssertionError("saved host inference must not repeat transfer selection")

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", forbidden_selection)
    np.testing.assert_array_equal(BundleLoader(archive).predict(target), fitted.predict(target))


def test_fit_selected_refuses_incomplete_recommendation(transfer_views) -> None:
    preprocessing = DagMLAutoTransferPreprocessor()
    recommendation = {"pipeline_spec": "snv", "complete": False, "candidate_records": []}
    with pytest.raises(TransferSelectionError, match="incomplete"):
        preprocessing.fit_selected(recommendation, transfer_views[0])
    assert not hasattr(preprocessing, "recommendation_")


def test_failed_selected_name_clears_previous_fitted_recommendation(transfer_views) -> None:
    source, target = transfer_views
    preprocessing = DagMLAutoTransferPreprocessor({"preset": "fast", "verbose": 0})
    preprocessing.fit_with_views({"train": (source, None), "test": (target, None)})
    recommendation = {**preprocessing.recommendation_, "pipeline_spec": "undeclared_owner_preprocessing"}
    completed = recommendation["candidate_records"]
    assert completed and all(record["status"] == "completed" for record in completed)
    with pytest.raises(TransferSelectionError, match="unknown transfer preprocessing") as error:
        preprocessing.fit_selected(recommendation, source)
    assert sum(record.status == "completed" for record in error.value.candidate_records) == len(completed)
    assert any(record.status == "failed" and record.stage == "recommendation" for record in error.value.candidate_records)
    assert not hasattr(preprocessing, "recommendation_")
    with pytest.raises(NotFittedError):
        preprocessing.transform(source)


def _candidate_failure_dataset(transfer_views) -> SpectroDataset:
    source, target = transfer_views
    dataset = SpectroDataset("transfer_candidate_outcomes")
    dataset.add_samples(source, {"partition": "train"})
    dataset.add_samples(target, {"partition": "test"})
    dataset.add_targets(np.concatenate((source[:, 0], target[:, 0])).reshape(-1, 1))
    return dataset


def _invalid_pca_selection() -> dict:
    return {"auto_transfer_preproc": {"preset": "fast", "verbose": 0, "preprocessing_spec": {"_or_": [PCA(n_components=1000), "snv"]}}}


def test_parallel_selectors_propagate_real_candidate_failure_with_records(transfer_views) -> None:
    """Caller-managed loky workers must retain the full selector failure."""
    from joblib import Parallel, delayed

    invalid = TransferPreprocessingSelector(**_invalid_pca_selection()["auto_transfer_preproc"], n_jobs=1)
    with pytest.raises(TransferSelectionError, match="n_components") as error:
        Parallel(n_jobs=2, backend="loky")(
            delayed(selector.fit)(*transfer_views) for selector in (invalid, _selector(n_jobs=1))
        )
    assert error.value.candidate_records
    assert any(record.status == "failed" and record.exception_type == "ValueError" and record.message is not None and "n_components" in record.message for record in error.value.candidate_records)
    assert error.value.__cause__ is not None
    assert "n_components" in str(error.value.__cause__)


def test_parallel_runner_option_refused_before_any_transfer_candidate(transfer_views, tmp_path, monkeypatch) -> None:
    from nirs4all.pipeline.dagml.rt import RtError

    pipeline = [{"_or_": [_invalid_pca_selection(), {"auto_transfer_preproc": {"preset": "fast", "verbose": 0}}]}, PLSRegression(3)]
    monkeypatch.setattr(TransferPreprocessingSelector, "fit", lambda *a, **k: pytest.fail("selector reached fit"))
    project = tmp_path / "unsupported"
    with pytest.raises(RtError, match="n_jobs") as error:
        nirs4all.run(
            pipeline, _candidate_failure_dataset(transfer_views), engine="dag-ml", n_jobs=2,
            refit=False, workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
        )
    assert error.value.cause == "unsupported_shape"
    assert not project.exists()


def _check_transfer_failure_with_runner_options(dataset, pipeline, tmp_path, monkeypatch):
    from dag_ml import DagMlRuntimeError
    from nirs4all_core import native_workspace

    from nirs4all.pipeline.dagml.rt import RtError

    model_fits = []
    failures = []
    original = DagMLAutoTransferPreprocessor.select_with_views

    def unexpected_fit(*args, **kwargs):
        model_fits.append(True)
        raise AssertionError("an incomplete declared search cannot reach model fitting")

    def capture_failure(self, views):
        try:
            return original(self, views)
        except TransferSelectionError as error:
            failures.append(error)
            raise

    monkeypatch.setattr(PLSRegression, "fit", unexpected_fit)
    monkeypatch.setattr(DagMLAutoTransferPreprocessor, "select_with_views", capture_failure)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    options = {"engine": "dag-ml", "save_artifacts": False, "save_charts": False, "verbose": 0}
    with pytest.raises(RtError, match="continue_on_error") as error:
        nirs4all.run(pipeline, dataset, continue_on_error=True, workspace_path=tmp_path / "unsupported", **options)
    assert error.value.cause == "unsupported_shape"
    assert failures == model_fits == []
    assert not (tmp_path / "unsupported").exists()

    with pytest.raises(DagMlRuntimeError, match="TransferSelectionError"):
        nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "strict", **options)
    assert model_fits == []
    (failure,) = failures
    assert native_workspace(tmp_path / "strict", "list", read_only=True)["result"]["runs"] == []
    return failure


def test_continue_on_error_cannot_publish_partial_pipeline_after_candidate_failure(transfer_views, tmp_path, monkeypatch) -> None:
    pipeline = [{"_or_": [_invalid_pca_selection()]}, PLSRegression(3)]
    failure = _check_transfer_failure_with_runner_options(
        _candidate_failure_dataset(transfer_views), pipeline, tmp_path, monkeypatch,
    )
    assert "n_components" in str(failure)
    assert failure.candidate_records


def test_generator_supervised_validation_uses_stored_transform_objects(transfer_views) -> None:
    source, target = transfer_views
    selector = TransferPreprocessingSelector(
        preset=None, preprocessing_spec={"_or_": [StandardScaler(), PCA(n_components=3)]},
        n_components=3, k_neighbors=3, n_jobs=1, run_stage4=True,
        stage4_models=["ridge"], stage4_cv_folds=2, stage4_top_k=2, verbose=0,
    )
    result = selector.fit(source, target, source[:, 0])
    assert result.complete
    assert len(result.ranking) == 2
    assert all(candidate.signal_score is not None and np.isfinite(candidate.signal_score) for candidate in result.ranking)
    validation = [record for record in result.candidate_records if record.stage == "validation:ridge"]
    assert len(validation) == 2
    assert all(record.status == "completed" and record.score is not None and np.isfinite(record.score) for record in validation)


@pytest.mark.parametrize("stacking", [False, True])
def test_refit_candidate_failure_cannot_return_successful_cv_result(transfer_views, tmp_path, monkeypatch, stacking: bool) -> None:
    """A valid CV pass cannot hide an applicable-candidate error during REFIT."""
    from dag_ml import DagMlRuntimeError
    from nirs4all_core import native_workspace

    from nirs4all.pipeline.dagml import node_runner
    from nirs4all.pipeline.dagml.rt import RtError

    original_train = node_runner._run_fitted_transform_node
    original_apply = selector_module.apply_pipeline
    phase = None
    observed = []
    failed = []

    def train_mode(task, *args, **kwargs):
        nonlocal phase
        prior, phase = phase, task["phase"]
        try:
            result = original_train(task, *args, **kwargs)
            observed.append(phase)
            return result
        except TransferSelectionError as error:
            failed.extend(error.candidate_records)
            raise
        finally:
            phase = prior

    def apply_pipeline(features, transforms):
        if phase == "REFIT" and any(
            getattr(transform, "window_length", None) == 15 and getattr(transform, "deriv", None) == 1 for transform in transforms
        ):
            raise RuntimeError(_SG_FAILURE)
        return original_apply(features, transforms)

    monkeypatch.setattr(node_runner, "_run_fitted_transform_node", train_mode)
    monkeypatch.setattr(selector_module, "apply_pipeline", apply_pipeline)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    pipeline = [{"auto_transfer_preproc": {"preset": "fast", "verbose": 0}}, KFold(2)]
    if stacking:
        pipeline.extend([{"branch": [[PLSRegression(2)], [PLSRegression(3)]]}, {"merge": "predictions"}, PLSRegression(2)])
    else:
        pipeline.append(PLSRegression(3))
    request = {
        "engine": "dag-ml", "refit": True, "workspace_path": tmp_path, "save_charts": False, "verbose": 0,
    }
    dataset = _candidate_failure_dataset(transfer_views)
    if stacking:
        with pytest.raises(RtError, match="this richer stacking shape is not yet wired") as error:
            nirs4all.run(pipeline, dataset, **request)
        assert error.value.cause == "unsupported_shape"
        assert observed == failed == []
    else:
        with pytest.raises(DagMlRuntimeError, match=_SG_FAILURE):
            nirs4all.run(pipeline, dataset, **request)
        assert observed == ["FIT_CV", "FIT_CV"]
        assert any(record.name == "savgol15_d1" and record.status == "failed" for record in failed)
    result = native_workspace(tmp_path, "list", read_only=True)["result"]
    assert result["runs"] == []


def test_declared_generation_failure_cannot_be_skipped_with_continue_on_error(transfer_views, tmp_path, monkeypatch) -> None:
    config = {"preset": "balanced", "verbose": 0, "preprocessing_spec": {"_or_": [StandardScaler(), PCA(n_components=3)]}}
    pipeline = [{"auto_transfer_preproc": config}, PLSRegression(3)]
    failure = _check_transfer_failure_with_runner_options(
        _candidate_failure_dataset(transfer_views), pipeline, tmp_path, monkeypatch,
    )
    assert any(record.status == "completed" for record in failure.candidate_records)
    assert any(record.status == "failed" for record in failure.candidate_records)


def test_invalid_serialized_candidate_cannot_be_skipped(transfer_views, tmp_path, monkeypatch) -> None:
    """Constructor failures retain their cause before any downstream fit."""
    dataset = _candidate_failure_dataset(transfer_views)
    fitted = []

    def forbidden_fit(*args, **kwargs):
        fitted.append(True)
        raise AssertionError("A failed transfer specification must not train a model")

    monkeypatch.setattr(PLSRegression, "fit", forbidden_fit)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    config = {
        "preprocessing_spec": {"_or_": [{"class": "sklearn.decomposition.PCA", "params": {"bogus": 1}}]},
        "verbose": 0,
    }
    # The same guarded specification boundary used by the selector is
    # independently covered even though the public run rejects it earlier.
    controller = AutoTransferPreprocessingController()
    with pytest.raises(TransferSelectionError, match="bogus") as error:
        controller._build_selector_kwargs(controller._parse_config(config))
    (candidate,) = error.value.candidate_records
    assert candidate.stage == "specification"
    assert "bogus" in candidate.message

    with pytest.raises(ValueError, match="bogus"):
        nirs4all.run(
            [{"auto_transfer_preproc": config}, PLSRegression(2)], dataset,
            engine="dag-ml", continue_on_error=True, workspace_path=tmp_path, verbose=0,
        )
    assert fitted == []


@pytest.mark.parametrize("pipeline_type", ["single", "stacked", "augmented"])
def test_generated_recommendation_canonical_recipe_preserves_exact_parameters(transfer_views, pipeline_type: str) -> None:
    """Names alone cannot distinguish these real same-class generated candidates."""
    from copy import deepcopy

    from nirs4all.analysis.transfer_utils import resolve_transfer_preprocessing
    from nirs4all.pipeline.config.component_serialization import serialize_component

    source, target = transfer_views
    spec = {"_or_": [StandardScaler(with_mean=False), StandardScaler(with_std=False)]}
    if pipeline_type != "single":
        spec["arrange" if pipeline_type == "stacked" else "pick"] = 2
    results = TransferPreprocessingSelector(
        preset=None, preprocessing_spec=spec, n_components=3, k_neighbors=3, n_jobs=1, verbose=0,
    ).fit(source, target)
    candidates = [candidate for candidate in results.ranking if candidate.pipeline_type == pipeline_type]
    assert candidates
    identities = set()
    for candidate in candidates:
        selected = TransferSelectionResults([candidate], results.raw_metrics, candidate_records=results.candidate_records)
        # Existing display conversion remains available without changing names.
        assert selected.to_pipeline_spec() == candidate.name
        executable = json.loads(json.dumps(selected.to_pipeline_spec(resolve_transforms=True)))
        assert isinstance(executable, list) and len(executable) == 1
        recipe = executable[0]
        name, components = resolve_transfer_preprocessing(recipe)
        identities.add(name)
        actual = source.copy()
        for _, transform in components:
            actual = transform.fit_transform(actual)
        expected = source.copy()
        if pipeline_type == "augmented":
            expected = np.hstack([deepcopy(transform).fit_transform(source) for transform in candidate.transforms])
        else:
            for transform in candidate.transforms:
                expected = deepcopy(transform).fit_transform(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        assert serialize_component(components[0][1]) == recipe
    assert len(identities) == len(candidates)


@pytest.mark.parametrize("use_augmentation", [False, True])
def test_same_class_selected_recipes_fit_all_channels_without_losing_parameters(transfer_views, use_augmentation: bool) -> None:
    """The source-local DAG fit consumes a JSON selection made on the joint view."""
    from nirs4all.pipeline.config.component_serialization import serialize_component

    source, target = transfer_views
    config = {"preset": "fast", "top_k": 2, "use_augmentation": use_augmentation, "verbose": 0,
              "preprocessing_spec": {"_or_": [StandardScaler(with_mean=False), StandardScaler(with_std=False)]}}
    shared = DagMLAutoTransferPreprocessor(config).select_with_views({"train": (source, None), "test": (target, None)})
    recommendation = json.loads(json.dumps(shared.recommendation_))
    specs = recommendation["pipeline_spec"]["feature_augmentation"] if use_augmentation else recommendation["pipeline_spec"]
    assert len(specs) == 2 and specs[0] != specs[1]
    train_x, predict_x = source[:, :7], target[:, :7]
    local = DagMLAutoTransferPreprocessor(config)
    local.set_input_channels((3, 4))
    local.fit_selected(recommendation, train_x)
    expected_parts = [predict_x[:, :3], predict_x[:, 3:]] if use_augmentation else []
    for channel in ([0] if use_augmentation else [0, 1]):
        train = train_x[:, :3] if channel == 0 else train_x[:, 3:]
        predict = predict_x[:, :3] if channel == 0 else predict_x[:, 3:]
        for recipe in specs:
            params = recipe.get("params", {})
            transform = StandardScaler(**params).fit(train)
            transformed = transform.transform(predict)
            if use_augmentation:
                expected_parts.append(transformed)
            else:
                train, predict = transform.transform(train), transformed
        if not use_augmentation:
            expected_parts.append(predict)
    np.testing.assert_allclose(local.transform(predict_x), np.hstack(expected_parts), rtol=1e-5, atol=1e-8)
    chains = local._chains if use_augmentation else local._channel_chains[0]
    assert [serialize_component(chain[0]) for chain in chains] == specs


def _assert_historical_transfer(node: str, row: dict, archive: Path) -> None:
    path = Path(__file__).with_name("fixtures") / "historical-transfer-recipes.json"
    historical = json.loads(path.read_text(encoding="utf-8"))[node]
    np.testing.assert_array_equal(row["sample_indices"], historical["sample_indices"])
    np.testing.assert_allclose(
        np.asarray(row["y_pred"]).ravel(), historical["predictions"], rtol=1e-5, atol=1e-8,
    )
    with open_n4a_source(archive) as source:
        (artifact,) = source.require_host().bundle_manifest["transfer_preprocessing_selection"]["artifacts"]
        (selection,) = artifact["selections"]
    recommendation = selection["recommendation"]
    assert recommendation["complete"] is True
    assert {
        "pipeline_spec": recommendation["pipeline_spec"],
        "best_name": recommendation["best_name"],
        "records": [
            {"name": record["name"], "status": record["status"]} for record in recommendation["candidate_records"]
        ],
    } == historical["recommendation"]


@pytest.mark.parametrize("use_augmentation", [False, True])
@pytest.mark.parametrize("top_k", [1, 2])
def test_real_generated_selection_pipeline_and_archive_preserve_recipes(transfer_views, tmp_path, monkeypatch, use_augmentation: bool, top_k: int) -> None:
    """A successful generated search must be executable, archived and replayable."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    dataset = _candidate_failure_dataset(transfer_views)
    config = {"preset": "fast", "top_k": top_k, "use_augmentation": use_augmentation, "verbose": 0,
              "preprocessing_spec": {"_or_": [StandardScaler(with_mean=False), StandardScaler(with_std=False)]}}
    with nirs4all.run(
        [{"auto_transfer_preproc": config}, PLSRegression(3)], dataset, engine="dag-ml",
        workspace_path=tmp_path / "workspace", save_artifacts=True, save_charts=False, refit=False, verbose=0,
    ) as result:
        rows = result.predictions.filter_predictions(partition="test", load_arrays=True)
        assert len(rows) == 1
        expected = np.asarray(rows[0]["y_pred"]).ravel()
        assert np.isfinite(expected).all()
        archive = result.export(tmp_path / "generated.n4a")
        _assert_historical_transfer(
            f"test_real_generated_selection_pipeline_and_archive_preserve_recipes[{top_k}-{use_augmentation}-legacy]",
            rows[0], archive,
        )

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("replay must not repeat selection or fit a preprocessing")

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", forbidden_fit)
    monkeypatch.setattr(StandardScaler, "fit", forbidden_fit)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}), engine="dag-ml", verbose=0)
    np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), expected, rtol=1e-5, atol=1e-8)


def test_outer_generator_preserves_controller_owned_candidate_search() -> None:
    """Outer alternatives vary pipelines, not the candidates within a search."""
    from nirs4all.pipeline.config.generator import count_combinations, expand_spec, expand_spec_with_choices

    search = {"_or_": [StandardScaler(with_mean=False), PCA(n_components=3)]}
    spec = [{"auto_transfer_preproc": {"top_k": {"_or_": [1, 2]}, "preprocessing_spec": search}}]
    assert count_combinations(spec) == 2
    plain = expand_spec(spec)
    tracked = expand_spec_with_choices(spec)
    assert [variant for variant, _ in tracked] == plain
    assert [variant[0]["auto_transfer_preproc"]["top_k"] for variant in plain] == [1, 2]
    assert all(variant[0]["auto_transfer_preproc"]["preprocessing_spec"] == search for variant in plain)
    assert all(len(choices) == 1 for _, choices in tracked)


@pytest.mark.parametrize("engine", ["legacy", "dag-ml"])
def test_analysis_only_preserves_display_recommendation_and_features(transfer_views, engine: str) -> None:
    """Do not change a valid 1.6.0 analysis-only recommendation into an executable recipe."""
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext

    source, target = transfer_views
    config = {"preset": "fast", "apply_recommendation": False, "verbose": 0,
              "preprocessing_spec": {"_or_": [StandardScaler(with_mean=False)]}}
    if engine == "legacy":
        dataset = _candidate_failure_dataset(transfer_views)
        before = dataset.x({}).copy()
        controller = AutoTransferPreprocessingController()
        context, artifacts = controller._execute_train_mode(controller._parse_config(config), dataset, ExecutionContext(), RuntimeContext())
        recommendation = context.custom["transfer_preprocessing_recommendation"]
        assert len(artifacts) == 1 and artifacts[0][0] == recommendation
        np.testing.assert_array_equal(dataset.x({}), before)
    else:
        preprocessor = DagMLAutoTransferPreprocessor(config).fit_with_views({"train": (source, None), "test": (target, None)})
        recommendation = preprocessor.recommendation_
        np.testing.assert_array_equal(preprocessor.transform(target), target)
    # The published 1.6.0 analysis-only path returned this display string;
    # canonical executable conversion is only needed when applying the choice.
    assert recommendation["pipeline_spec"] == recommendation["best_name"] == "StandardScaler"
    assert recommendation["complete"] is True
    assert len(recommendation["candidate_records"]) == 1
    assert recommendation["candidate_records"][0]["status"] == "completed"


def test_evaluated_augmented_candidate_isolates_inplace_branches(transfer_views) -> None:
    """A real candidate keeps each branch's original input and feature names."""
    from sklearn.pipeline import make_union

    from nirs4all.analysis.transfer_utils import resolve_transfer_preprocessing
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component

    source, target = transfer_views
    params = [{"with_mean": False, "copy": False}, {"with_std": False, "copy": False}]
    results = TransferPreprocessingSelector(
        preset="fast", preprocessing_spec={"_or_": [StandardScaler(**p) for p in params], "pick": 2}, verbose=0,
    ).fit(source, target)
    candidate = next(result for result in results.ranking if result.pipeline_type == "augmented")
    selected = TransferSelectionResults([candidate], results.raw_metrics, candidate_records=results.candidate_records)
    [recipe] = json.loads(json.dumps(selected.to_pipeline_spec(resolve_transforms=True)))
    _, components = resolve_transfer_preprocessing(recipe)
    union = components[0][1]
    source_before, target_before = source.copy(), target.copy()
    union.fit(source)
    actual = union.transform(target)
    expected = np.hstack([StandardScaler(**p).fit(source_before.copy()).transform(target_before.copy()) for p in params])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(source, source_before)
    np.testing.assert_array_equal(target, target_before)
    assert not np.array_equal(actual[:, :source.shape[1]], actual[:, source.shape[1]:])
    reference = make_union(*[StandardScaler(**p) for p in params]).fit(source.copy())
    np.testing.assert_array_equal(union.get_feature_names_out(), reference.get_feature_names_out())
    for (_, branch), expected_params in zip(union.transformer_list, params, strict=True):
        assert branch.steps[0][1].func is np.copy
        assert branch.steps[0][1].kw_args == {"order": "C"}
        assert branch.steps[0][1].feature_names_out == "one-to-one"
        assert branch.steps[-1][1].get_params() == StandardScaler(**expected_params).get_params()
    assert serialize_component(np.copy) == {"function": "numpy.copy"}
    assert deserialize_component(serialize_component(np.copy), strict_imports=True) is np.copy


def test_real_inplace_augmentation_selects_trains_and_replays_without_mutation(transfer_views, tmp_path, monkeypatch) -> None:
    """A declared centroid-only search really selects and archives the augmented candidate."""
    from sklearn.linear_model import Ridge

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    dataset = _candidate_failure_dataset(transfer_views)
    raw_train = dataset.x({"partition": "train"}).copy()
    raw_test = dataset.x({"partition": "test"}).copy()
    y_train = dataset.y({"partition": "train"}).copy()
    params = [{"copy": False}, {"with_std": False, "copy": False}]
    config = {"preset": "fast", "verbose": 0,
              "preprocessing_spec": {"_or_": [StandardScaler(**p) for p in params], "pick": 2},
              "metric_weights": {"centroid": 1., "cka": 0., "spread": 0., "evr": 0.}}
    selection = TransferPreprocessingSelector(
        preset="fast", preprocessing_spec=config["preprocessing_spec"], metric_weights=config["metric_weights"], verbose=0,
    ).fit(raw_train.copy(), raw_test.copy())
    assert selection.best.pipeline_type == "augmented"
    train_parts, test_parts = [], []
    for p in params:
        scaler = StandardScaler(**p).fit(raw_train.copy())
        train_parts.append(scaler.transform(raw_train.copy()))
        test_parts.append(scaler.transform(raw_test.copy()))
    expected = Ridge(alpha=1.7).fit(np.hstack(train_parts), y_train).predict(np.hstack(test_parts)).ravel()
    with nirs4all.run(
        [{"auto_transfer_preproc": config}, Ridge(alpha=1.7)], dataset, engine="dag-ml",
        workspace_path=tmp_path / "workspace", save_artifacts=True, save_charts=False, refit=False, verbose=0,
    ) as result:
        rows = result.predictions.filter_predictions(partition="test", load_arrays=True)
        assert len(rows) == 1
        np.testing.assert_allclose(np.asarray(rows[0]["y_pred"]).ravel(), expected, rtol=1e-5, atol=1e-8)
        archive = result.export(tmp_path / "inplace_augmentation.n4a")
        _assert_historical_transfer(
            "test_real_inplace_augmentation_selects_trains_and_replays_without_mutation[legacy]", rows[0], archive,
        )

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("archive replay must not select or fit a branch again")

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", forbidden_fit)
    monkeypatch.setattr(StandardScaler, "fit", forbidden_fit)
    heldout = raw_test.copy()
    actual = np.asarray(nirs4all.predict(archive, heldout, engine="dag-ml", verbose=0).y_pred).ravel()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(heldout, raw_test)

    # A fresh interpreter receives only the archive and raw inputs. It cannot
    # reopen the producing workspace or fit/reselect to repair missing state.
    import os
    import subprocess
    import sys

    inputs = tmp_path / "cold_inputs.npz"
    np.savez(inputs, x=raw_test, expected=expected)
    child = r"""
import os,sys
from pathlib import Path
import numpy as np
import nirs4all
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from nirs4all.analysis import TransferPreprocessingSelector
from nirs4all.pipeline.storage import WorkspaceStore
workspace=Path(sys.argv[3]).resolve()
accesses=[]
def audit(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        name=Path(os.fsdecode(args[0])).resolve()
        if name==workspace or name.is_relative_to(workspace):
            accesses.append(str(name))
            raise AssertionError('cold replay cannot access the producer workspace')
sys.addaudithook(audit)
def forbidden(*args,**kwargs):
    raise AssertionError('cold replay cannot fit/select/create a workspace')
StandardScaler.fit=forbidden
Ridge.fit=forbidden
TransferPreprocessingSelector.fit=forbidden
WorkspaceStore.__init__=forbidden
inputs=np.load(sys.argv[2]);raw=inputs['x'];before=raw.copy()
actual=np.asarray(nirs4all.predict(sys.argv[1],raw,engine="dag-ml",verbose=0).y_pred).ravel()
np.testing.assert_allclose(actual,inputs['expected'],rtol=1e-5,atol=1e-8)
np.testing.assert_array_equal(raw,before)
assert not accesses
print('COLD_REPLAY_PASS',nirs4all.__file__)
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(archive), str(inputs), str(tmp_path / "workspace")],
        cwd=tmp_path, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "COLD_REPLAY_PASS" in result.stdout
