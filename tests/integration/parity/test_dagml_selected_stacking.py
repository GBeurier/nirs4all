"""Public parity oracles for selected and weighted stacking inputs."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.models.meta import MetaModel, StackingConfig
from nirs4all.operators.models.meta import TestAggregation as FoldAggregation
from nirs4all.operators.models.selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, TopKByMetricSelector
from nirs4all.pipeline.dagml.detect import (
    _detect_proba_mean_stacking_branch,
    _detect_sequential_metamodel,
)
from tests import _legacy_oracle

from ._datasets import dataset_path


def _data():
    return make_regression(n_samples=48, n_features=6, noise=0.1, random_state=42)


def _expected_branch_stacking_oof(mode):
    """Independent sklearn oracle: outer KFold, inner identity-sorted round-robin OOF.

    The native regression contract partitions each outer-training cohort into
    two alternating folds after sorting its wire sample IDs. Candidate ranking
    and inverse-error weights use the mean of those two inner validation RMSEs.
    No native predictions, scores, estimators or selection helpers enter this oracle.
    """
    from sklearn.base import clone

    x, y = _data()
    x, y = x.astype(np.float32), y.astype(np.float32).astype(float)
    models = [[PLSRegression(n_components=2), Ridge(alpha=10000)],
              [Ridge(alpha=1), Ridge(alpha=1000)]]
    expected = np.empty(len(y))
    for outer_train, outer_val in KFold(3, shuffle=True, random_state=42).split(x):
        ordered = np.asarray(sorted(outer_train, key=lambda sample: f"s{sample}"))
        train_features, val_features = [], []
        for branch in models:
            inner_oof = np.empty((len(ordered), len(branch)))
            outer_predictions, errors = [], []
            for column, template in enumerate(branch):
                fold_errors = []
                for fold in range(2):
                    held_out = np.arange(len(ordered)) % 2 == fold
                    fitted = clone(template).fit(x[ordered[~held_out]], y[ordered[~held_out]])
                    prediction = fitted.predict(x[ordered[held_out]]).ravel()
                    inner_oof[held_out, column] = prediction
                    fold_errors.append(np.sqrt(np.mean((y[ordered[held_out]] - prediction) ** 2)))
                errors.append(np.mean(fold_errors))
                outer_predictions.append(clone(template).fit(x[outer_train], y[outer_train]).predict(x[outer_val]).ravel())
            outer_predictions = np.column_stack(outer_predictions)
            if mode in ("mean", "weighted_mean"):
                weights = np.ones(len(branch)) if mode == "mean" else 1.0 / (np.asarray(errors) + 1e-10)
                train_features.append(np.average(inner_oof, axis=1, weights=weights).reshape(-1, 1))
                val_features.append(np.average(outer_predictions, axis=1, weights=weights).reshape(-1, 1))
            else:
                selected = np.argsort(errors, kind="stable")[:1 if mode == "best" else 2]
                train_features.append(inner_oof[:, selected])
                val_features.append(outer_predictions[:, selected])
        meta = Ridge(alpha=0.1).fit(np.column_stack(train_features), y[ordered])
        expected[outer_val] = meta.predict(np.column_stack(val_features)).ravel()
    return expected, float(np.sqrt(np.mean((y - expected) ** 2)))


def test_legacy_all_previous_selector_fails_during_set_serialization():
    pipeline = [
        KFold(2, shuffle=True, random_state=42),
        Ridge(alpha=10),
        {"model": MetaModel(Ridge(alpha=1), selector=AllPreviousModelsSelector())},
    ]
    assert _detect_sequential_metamodel(pipeline) is None
    with pytest.raises(AttributeError, match="__dict__"):
        _legacy_oracle.run(pipeline, _data(), engine="legacy", refit=False,
                     save_artifacts=False, save_charts=False, verbose=0)


def test_legacy_meta_finetune_trials_are_infinite_for_nested_model_param(monkeypatch):
    import optuna

    from nirs4all.controllers.models.meta_model import MetaModelController

    studies = []
    original_optimize = optuna.study.Study.optimize

    def capture_optimize(study, *args, **kwargs):
        outcome = original_optimize(study, *args, **kwargs)
        studies.append(study)
        return outcome

    monkeypatch.setattr(optuna.study.Study, "optimize", capture_optimize)
    pipeline = [
        KFold(2, shuffle=True, random_state=42),
        Ridge(alpha=10),
        {"model": MetaModel(Ridge(alpha=7), finetune_space={
            "model__alpha": [0.1, 0.2], "n_trials": 2, "sampler": "grid",
        })},
    ]
    data = make_regression(n_samples=40, n_features=5, noise=0.1, random_state=42)
    legacy = _legacy_oracle.run(pipeline, data, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    assert len(studies) == 1
    assert len(studies[0].trials) == 2
    assert all(trial.value == float("inf") for trial in studies[0].trials)
    assert {trial.params["model__alpha"] for trial in studies[0].trials} == {0.1, 0.2}
    with pytest.raises(ValueError, match="Invalid parameter 'model'"):
        MetaModelController()._get_model_instance(
            None, {"model_instance": MetaModel(Ridge(alpha=7))}, force_params={"model": {"alpha": 0.1}},
        )


def test_selector_ledger_records_legacy_limits():
    ledger = json.loads(Path(__file__).with_name("feature_gaps.json").read_text(encoding="utf-8"))
    divergences = {entry["id"]: entry for entry in ledger["documented_divergences"]}
    assert "test_legacy_all_previous_selector_fails_during_set_serialization" in divergences[
        "legacy_all_previous_selector_set_serialization"
    ]["evidence"]
    assert "test_legacy_meta_finetune_trials_are_infinite_for_nested_model_param" in divergences[
        "legacy_metamodel_finetune_trials_infinite"
    ]["evidence"]


def test_sequential_metamodel_selects_named_source(tmp_path):
    meta_by_source = {}
    for source in ("PLSRegression", "Ridge"):
        pipeline = [
            KFold(3, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=2)},
            {"model": Ridge(alpha=10000)},
            {"model": MetaModel(Ridge(alpha=1), source_models=[source])},
        ]
        detected = _detect_sequential_metamodel(pipeline)
        assert detected is not None
        assert detected[2] == [{"model": "branch:0.node:0"}]
        legacy = _legacy_oracle.run(pipeline, _data(), engine="legacy", refit=False,
                             save_artifacts=False, save_charts=False, verbose=0)
        assert np.isfinite(legacy.cv_best_score)
        native = nirs4all.run(pipeline, _data(), engine="dag-ml", refit=False,
                             allow_fallback=False, workspace_path=tmp_path / source,
                             save_artifacts=False, save_charts=False, verbose=0)
        try:
            assert native.execution_engine == "dag-ml"
            assert np.isfinite(native.cv_best_score)
            meta_by_source[source] = {
                block["fold_id"]: np.asarray(block["values"], dtype=float)
                for node in native._dagml_node_results
                for block in node.get("predictions", [])
                if block.get("producer_node") == "merge:stack"
                and block.get("partition") == "validation"
            }
        finally:
            native.close()
    assert meta_by_source["PLSRegression"].keys() == meta_by_source["Ridge"].keys()
    assert any(
        not np.allclose(meta_by_source["PLSRegression"][fold], meta_by_source["Ridge"][fold])
        for fold in meta_by_source["PLSRegression"]
    )


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_public_meta_selector_uses_native_producer_and_archive(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), source_models=["Ridge"], selector=ExplicitModelSelector(["PLSRegression"]))},
    ]
    detected = _detect_sequential_metamodel(pipeline)
    assert detected is not None
    assert detected[2] == [{"model": "branch:0.node:0"}]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.cv_best_score)
        fitted = next(artifact["estimator"] for artifact in native._dagml_refit_artifacts
                      if artifact["controller_id"] == "controller:nirs4all.meta_model")
        assert fitted.n_features_in_ == 1
        archive = native.export(tmp_path / "selector.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_public_top_k_meta_selector_ranks_fold_candidates_natively(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), selector=TopKByMetricSelector(k=2))},
    ]
    detected = _detect_sequential_metamodel(pipeline)
    assert detected is not None
    assert detected[2] == [{"select": {"fold_candidates_top_k": 2}, "metric": "val_score"}]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.cv_best_score)
        assert native._dagml_stacking_selectors == [
            {"select": {"fold_candidates_top_k": 2}, "metric": "rmse"}
        ]
        fitted = next(artifact["estimator"] for artifact in native._dagml_refit_artifacts
                      if artifact["controller_id"] == "controller:nirs4all.meta_model")
        assert 1 <= fitted.n_features_in_ <= 2
        archive = native.export(tmp_path / "top-k.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("selector_kind", ["diversity", "top_k_per_class"])
def test_public_diversity_meta_selector_uses_native_classes_and_archive(tmp_path, monkeypatch, mechanism, selector_kind):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    selector = (DiversitySelector(max_per_class=1, preferred_classes=["Ridge"])
                if selector_kind == "diversity" else TopKByMetricSelector(k=1, per_class=True, ascending=True))
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=1),
        Ridge(alpha=100),
        {"model": MetaModel(Ridge(alpha=1), selector=selector)},
    ]
    detected = _detect_sequential_metamodel(pipeline)
    assert detected is not None
    expected = {"max_per_class": 1, "preferred_classes": ["Ridge"]} if selector_kind == "diversity" else {
        "max_per_class": 1, "preferred_classes": [], "ascending": True,
    }
    assert detected[2] == [{"select": {"diverse_fold_candidates": expected}, "metric": "val_score"}]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.cv_best_score)
        fitted = next(artifact["estimator"] for artifact in native._dagml_refit_artifacts
                      if artifact["controller_id"] == "controller:nirs4all.meta_model")
        assert fitted.n_features_in_ == 2
        archive = native.export(tmp_path / "diverse.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_selected_source_archive_matches_native_final_test(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=2)},
        {"model": Ridge(alpha=10000)},
        {"model": MetaModel(Ridge(alpha=1), source_models=["PLSRegression"])},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        archive = native.export(tmp_path / "selected.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("aggregation", [FoldAggregation.BEST_FOLD, FoldAggregation.WEIGHTED_MEAN])
def test_sequential_fold_test_features_and_archive_replay(tmp_path, monkeypatch, mechanism, aggregation):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), stacking_config=StackingConfig(
            test_aggregation=aggregation,
        ))},
    ]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.best_rmse)
        fold_models = [artifact["estimator"] for artifact in native._dagml_refit_artifacts
                       if hasattr(artifact["estimator"], "fold_estimators")]
        assert len(fold_models) == 2
        if aggregation == FoldAggregation.BEST_FOLD:
            assert all(estimator.selected_fold in estimator.fold_estimators for estimator in fold_models)
        else:
            assert all(estimator.weights is not None and sum(estimator.weights.values()) == pytest.approx(1.0)
                       for estimator in fold_models)
        archive = native.export(tmp_path / "best_fold.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        if aggregation == FoldAggregation.WEIGHTED_MEAN:
            for estimator, model_name in zip(fold_models, ("PLSRegression", "Ridge"), strict=True):
                legacy_average = next(row for row in legacy.predictions._buffer
                                      if row.get("model_name") == model_name and row.get("partition") == "test"
                                      and row.get("fold_id") == "w_avg")
                np.testing.assert_allclose(np.asarray(estimator.predict(x_test)).ravel(),
                                           np.asarray(legacy_average["y_pred"]).ravel(), atol=1e-4)
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_legacy_weighted_test_aggregation_uses_inverse_rmse_average():
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), stacking_config=StackingConfig(
            test_aggregation=FoldAggregation.WEIGHTED_MEAN,
        ))},
    ]
    legacy = _legacy_oracle.run(pipeline, dataset_path("regression"), engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    try:
        rows = [row for row in legacy.predictions._buffer
                if row.get("model_name") == "PLSRegression" and row.get("partition") == "test"]
        folds = sorted((row for row in rows if str(row.get("fold_id", "")).isdigit()),
                       key=lambda row: int(row["fold_id"]))
        aggregate = next(row for row in rows if row.get("fold_id") == "w_avg")
        assert len(folds) == 3
        errors = np.asarray([row["val_score"] for row in folds], dtype=float)
        predictions = np.asarray([row["y_pred"] for row in folds], dtype=float)
        np.testing.assert_allclose(np.asarray(aggregate["y_pred"]), np.average(predictions, axis=0, weights=1.0 / errors))
        assert not np.allclose(np.asarray(aggregate["y_pred"]),
                               np.average(predictions, axis=0, weights=errors))
    finally:
        legacy.close()


def test_branch_numeric_prediction_aggregation(tmp_path):
    meta_by_aggregate = {}
    for aggregate in ("mean", "weighted_mean"):
        pipeline = [
            KFold(3, shuffle=True, random_state=42),
            {"branch": [
                [{"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
                [{"model": Ridge(alpha=1)}, {"model": Ridge(alpha=1000)}],
            ]},
            {"merge": {"predictions": [
                {"branch": 0, "aggregate": aggregate},
                {"branch": 1, "aggregate": aggregate},
            ]}},
            {"model": Ridge(alpha=0.1)},
        ]
        detected = _detect_proba_mean_stacking_branch(pipeline)
        assert detected is not None
        assert [selector["aggregate"] for selector in detected[2]] == [aggregate, aggregate]
        legacy = _legacy_oracle.run(pipeline, _data(), engine="legacy", refit=False,
                             save_artifacts=False, save_charts=False, verbose=0)
        assert np.isfinite(legacy.cv_best_score)
        from nirs4all.pipeline.dagml.rt import RtError

        with pytest.raises(RtError, match="requires CV-only lowering") as refused:
            nirs4all.run(pipeline, _data(), engine="dag-ml", refit=False,
                         save_artifacts=False, save_charts=False, verbose=0)
        assert refused.value.cause == "unsupported_shape"
        expected, expected_rmse = _expected_branch_stacking_oof(aggregate)
        native = nirs4all.run(pipeline, _data(), engine="dag-ml", refit=True,
                             allow_fallback=False, workspace_path=tmp_path / aggregate,
                             save_artifacts=False, save_charts=False, verbose=0)
        try:
            assert native.execution_engine == "dag-ml"
            assert native.cv_best_score == pytest.approx(expected_rmse, rel=1e-6, abs=1e-5)
            covered = []
            for node in native._dagml_node_results:
                for block in node.get("predictions", []):
                    if block.get("producer_node") == "merge:stack" and block.get("partition") == "validation":
                        samples = [int(sample.rsplit(".s", 1)[1]) for sample in block["sample_ids"]]
                        covered.extend(samples)
                        np.testing.assert_allclose(np.asarray(block["values"]).ravel(), expected[samples], rtol=1e-6, atol=1e-5)
            assert sorted(covered) == list(range(len(expected))), "OOF must cover every base sample exactly once"
            meta_by_aggregate[aggregate] = {
                block["fold_id"]: np.asarray(block["values"], dtype=float)
                for node in native._dagml_node_results
                for block in node.get("predictions", [])
                if block.get("producer_node") == "merge:stack"
                and block.get("partition") == "validation"
            }
        finally:
            native.close()
            legacy.close()
    assert meta_by_aggregate["mean"].keys() == meta_by_aggregate["weighted_mean"].keys()
    assert any(
        not np.allclose(meta_by_aggregate["mean"][fold], meta_by_aggregate["weighted_mean"][fold])
        for fold in meta_by_aggregate["mean"]
    )


@pytest.mark.parametrize("selection", ["best", {"top_k": 2}])
def test_branch_model_selection_feeds_native_stacking(tmp_path, selection):
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": [
            [{"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
            [{"model": Ridge(alpha=1)}, {"model": Ridge(alpha=1000)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "select": selection, "metric": "rmse"},
            {"branch": 1, "select": selection, "metric": "rmse"},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]
    detected = _detect_proba_mean_stacking_branch(pipeline)
    assert detected is not None
    assert [selector["select"] for selector in detected[2]] == [selection, selection]
    legacy = _legacy_oracle.run(
        pipeline, _data(), engine="legacy", refit=False,
        save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(legacy.cv_best_score)
    from nirs4all.pipeline.dagml.rt import RtError

    with pytest.raises(RtError, match="requires CV-only lowering") as refused:
        nirs4all.run(pipeline, _data(), engine="dag-ml", refit=False,
                     save_artifacts=False, save_charts=False, verbose=0)
    assert refused.value.cause == "unsupported_shape"
    expected, expected_rmse = _expected_branch_stacking_oof("best" if selection == "best" else "top_k")
    native = nirs4all.run(
        pipeline, _data(), engine="dag-ml", refit=True, allow_fallback=False,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        assert native.execution_engine == "dag-ml"
        assert native.cv_best_score == pytest.approx(expected_rmse, rel=1e-6, abs=1e-5)
        covered = []
        for node in native._dagml_node_results:
            for block in node.get("predictions", []):
                if block.get("producer_node") == "merge:stack" and block.get("partition") == "validation":
                    samples = [int(sample.rsplit(".s", 1)[1]) for sample in block["sample_ids"]]
                    covered.extend(samples)
                    np.testing.assert_allclose(np.asarray(block["values"]).ravel(), expected[samples], rtol=1e-6, atol=1e-5)
        assert sorted(covered) == list(range(len(expected))), "OOF must cover every base sample exactly once"
    finally:
        native.close()
        legacy.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_best_branch_selection_archive_replays_fitted_meta_features(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": [
            [{"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
            [{"model": Ridge(alpha=1)}, {"model": Ridge(alpha=1000)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "select": "best", "metric": "rmse"},
            {"branch": 1, "select": "best", "metric": "rmse"},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(
        pipeline, path, engine="dag-ml", allow_fallback=False, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        archive = native.export(tmp_path / "selected.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_weighted_branch_archive_matches_native_final_test(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": [
            [{"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
            [{"model": Ridge(alpha=1)}, {"model": Ridge(alpha=1000)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "aggregate": "weighted_mean"},
            {"branch": 1, "aggregate": "weighted_mean"},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        archive = native.export(tmp_path / "weighted.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_explicit_branch_model_names_and_archive_replay(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": [
            [StandardScaler(), {"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
            [{"model": Ridge(alpha=1)}, {"model": DecisionTreeRegressor(max_depth=3, random_state=42)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "select": ["PLSRegression"]},
            {"branch": 1, "select": ["DecisionTreeRegressor"]},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]
    detected = _detect_proba_mean_stacking_branch(pipeline)
    assert detected is not None
    assert [selector["select"] for selector in detected[2]] == [["PLSRegression"], ["DecisionTreeRegressor"]]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.cv_best_score)
        assert [selector["select"]["models"] for selector in native._dagml_stacking_selectors] == [
            ["branch:0.node:1"], ["branch:1.node:1"],
        ]
        archive = native.export(tmp_path / "explicit.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_explicit_merge_model_order_survives_native_fit_and_archive(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": [
            [{"model": PLSRegression(n_components=2)}, {"model": Ridge(alpha=10000)}],
            [{"model": DecisionTreeRegressor(max_depth=3, random_state=42)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "select": ["Ridge", "PLSRegression"]},
            {"branch": 1, "select": ["DecisionTreeRegressor"]},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]
    path = dataset_path("regression")
    legacy = _legacy_oracle.run(pipeline, path, engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native._dagml_stacking_source_orders["merge:stack"] == [
            "branch:0.node:1", "branch:0.node:0", "branch:1.node:0",
        ]
        archive = native.export(tmp_path / "ordered.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()
