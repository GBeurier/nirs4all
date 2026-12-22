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

from ._datasets import dataset_path
from ._oracle import assert_finite_validation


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


def test_all_previous_selector_fails_closed_and_default_lowers(tmp_path, monkeypatch):
    from nirs4all.pipeline.dagml.rt import RtError

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    pipeline = [
        KFold(2, shuffle=True, random_state=42),
        Ridge(alpha=10),
        {"model": MetaModel(Ridge(alpha=1), selector=AllPreviousModelsSelector())},
    ]
    assert _detect_sequential_metamodel(pipeline) is None
    with pytest.raises(RtError, match="sequential MetaModel requires a supported native OOF feature contract") as rejected:
        nirs4all.run(pipeline, _data(), allow_fallback=False, refit=False,
                    workspace_path=tmp_path / "unsupported", save_artifacts=False, save_charts=False, verbose=0)
    assert rejected.value.cause == "unsupported_shape"

    pipeline[-1] = {"model": MetaModel(Ridge(alpha=1))}
    with nirs4all.run(pipeline, _data(), allow_fallback=False, refit=False,
                      workspace_path=tmp_path / "default", save_artifacts=False, save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        assert np.isfinite(result.cv_best_score)
        folds = [row for row in result.predictions.filter_predictions(partition="val")
                 if row["fold_id"] in {"0", "1"}]
        assert len(folds) == 2
        assert sorted(sample for row in folds for sample in row["sample_indices"]) == list(range(48))
        assert all(np.isfinite(row["y_pred"]).all() for row in folds)


def test_native_meta_finetune_binds_nested_model_parameter(tmp_path, monkeypatch):
    from nirs4all.pipeline.dagml.general_archive import load_general_archive

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    space = {"model__alpha": [0.1, 0.2], "n_trials": 2, "sampler": "grid"}
    pipeline = [
        KFold(2, shuffle=True, random_state=42),
        Ridge(alpha=10),
        {"model": MetaModel(Ridge(alpha=7), finetune_space=space)},
    ]
    data = make_regression(n_samples=40, n_features=5, noise=0.1, random_state=42)
    with nirs4all.run(pipeline, data, refit=True, allow_fallback=False,
                      workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        assert np.isfinite(result.cv_best_score)
        archive = result.export(tmp_path / "meta_search.n4a")
        searches = load_general_archive(archive)["manifest"]["host_hpo"]["searches"]
        assert [search["scope"]["phase"] for search in searches] == ["FIT_CV", "FIT_CV", "REFIT"]
        for search in searches:
            trials = search["trials"]
            assert len(trials) == 2
            assert {trial["params"]["alpha"] for trial in trials} == {0.1, 0.2}
            assert all(np.isfinite(trial["score"]) for trial in trials)
            winner = min(trials, key=lambda trial: (trial["score"], trial["trial_index"]))
            assert search["selected_params"] == winner["params"]
            assert search["evaluation"]["outer_validation_used"] is False
            assert search["evaluation"]["test_used"] is False

    pipeline[-1] = {"model": MetaModel(Ridge(alpha=7), finetune_space={"model__model__alpha": [0.1, 0.2], "n_trials": 2})}
    with pytest.raises(ValueError, match="Unknown MetaModel finetune_space key.*model__model__alpha"):
        nirs4all.run(pipeline, data, refit=True, allow_fallback=False,
                     workspace_path=tmp_path / "invalid", save_artifacts=False, save_charts=False, verbose=0)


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
        native = nirs4all.run(pipeline, _data(), engine="dag-ml", refit=False,
                             allow_fallback=False, workspace_path=tmp_path / source,
                             save_artifacts=False, save_charts=False, verbose=0)
        try:
            assert native.execution_engine == "dag-ml"
            assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_finite_validation(native)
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
            from sklearn.base import clone

            x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
            y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
            splitter = KFold(3, shuffle=True, random_state=42)
            for estimator, base in zip(fold_models, (PLSRegression(n_components=2), Ridge(alpha=10000)), strict=True):
                points, errors = [], []
                for train, validation in splitter.split(x_train):
                    model = clone(base).fit(x_train[train], y_train[train])
                    points.append(model.predict(x_test).ravel())
                    errors.append(np.sqrt(np.mean((model.predict(x_train[validation]).ravel() - y_train[validation]) ** 2)))
                expected = np.average(points, axis=0, weights=1 / np.asarray(errors))
                np.testing.assert_allclose(np.asarray(estimator.predict(x_test)).ravel(), expected, atol=1e-4)
                assert not np.allclose(expected, np.average(points, axis=0, weights=errors))
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best_rmse, rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_native_weighted_test_aggregation_uses_inverse_rmse_average(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    splitter = KFold(3, shuffle=True, random_state=42)
    pipeline = [
        splitter,
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), stacking_config=StackingConfig(
            test_aggregation=FoldAggregation.WEIGHTED_MEAN,
        ))},
    ]
    path = dataset_path("regression")
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    with nirs4all.run(pipeline, path, allow_fallback=False, refit=True,
                      workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        (base,) = [artifact["estimator"] for artifact in result._dagml_refit_artifacts
                   if hasattr(artifact["estimator"], "fold_estimators")
                   and all(isinstance(model, PLSRegression) for model in artifact["estimator"].fold_estimators.values())]
        assert len(base.fold_estimators) == 3
        errors, points = [], []
        for train, validation in splitter.split(x_train):
            pls = PLSRegression(n_components=2).fit(x_train[train], y_train[train])
            errors.append(np.sqrt(np.mean((pls.predict(x_train[validation]).ravel() - y_train[validation]) ** 2)))
            points.append(pls.predict(x_test).ravel())
        predicted = np.asarray(base.predict(x_test)).ravel()
        np.testing.assert_allclose(predicted, np.average(points, axis=0, weights=1 / np.asarray(errors)))
        assert not np.allclose(predicted, np.average(points, axis=0, weights=errors))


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
            assert_finite_validation(native)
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
        assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert_finite_validation(native)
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
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_finite_validation(native)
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
