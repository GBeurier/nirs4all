"""Public parity oracles for selected and weighted stacking inputs."""


import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.selection import DiversitySelector, ExplicitModelSelector, TopKByMetricSelector
from tests._core_reads import assert_validation_rows, lines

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


def _stacked(bases, meta, dataset):
    """The test predictions of a stack: the last model learns the out-of-fold predictions of `bases`, in this order."""
    x, x_test = (np.asarray(dataset.x({"partition": part}, layout="2d")) for part in ("train", "test"))
    y = np.ravel(dataset.y({"partition": "train"}))
    folds = KFold(3, shuffle=True, random_state=42)
    learned = np.column_stack([np.ravel(cross_val_predict(base, x, y, cv=folds)) for base in bases])
    return meta.fit(learned, y).predict(np.column_stack([np.ravel(base.fit(x, y).predict(x_test)) for base in bases]))


def test_a_metamodel_reads_all_the_models_before_it(tmp_path):
    pipeline = [
        KFold(2, shuffle=True, random_state=42),
        Ridge(alpha=10),
        {"model": MetaModel(Ridge(alpha=1))},
    ]
    with nirs4all.run(pipeline, _data(), refit=False,
                      workspace_path=tmp_path / "default", save_artifacts=False, save_charts=False, verbose=0) as result:
        assert np.isfinite(result.best.score())
        folds = [row for row in lines(result, partition="cv")
                 if row["fold"] in {"fold0", "fold1"} and row["id"] == result.best.id]
        assert len(folds) == 2
        assert sorted(sample for row in folds for sample in row["positions"]) == list(range(48))
        assert all(np.isfinite(row["predicted"]).all() for row in folds)


def test_sequential_metamodel_selects_named_source(tmp_path):
    meta_by_source = {}
    for source in ("PLSRegression", "Ridge"):
        pipeline = [
            KFold(3, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=2)},
            {"model": Ridge(alpha=10000)},
            {"model": MetaModel(Ridge(alpha=1), source_models=[source])},
        ]
        native = nirs4all.run(pipeline, _data(), refit=False,
                             workspace_path=tmp_path / source,
                             save_artifacts=False, save_charts=False, verbose=0)
        try:
            meta_by_source[source] = {row["fold"]: row["predicted"] for row in lines(native, partition="cv")
                                      if row["name"].startswith("MetaModel") and ".inner." not in row["fold"]}
        finally:
            native.close()
    assert meta_by_source["PLSRegression"].keys() == meta_by_source["Ridge"].keys()
    assert any(
        not np.allclose(meta_by_source["PLSRegression"][fold], meta_by_source["Ridge"][fold])
        for fold in meta_by_source["PLSRegression"]
    )


def test_public_meta_selector_uses_native_producer_and_archive(tmp_path):
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=10000),
        {"model": MetaModel(Ridge(alpha=1), source_models=["Ridge"], selector=ExplicitModelSelector(["PLSRegression"]))},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_validation_rows(native)
        archive = native.export(tmp_path / "selector.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        expected = _stacked([PLSRegression(n_components=2)], Ridge(alpha=1), dataset)
        np.testing.assert_allclose(replay, expected, rtol=1e-6)
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


@pytest.mark.parametrize("selector_kind", ["diversity", "top_k_per_class"])
def test_public_diversity_meta_selector_uses_native_classes_and_archive(tmp_path, selector_kind):
    selector = (DiversitySelector(max_per_class=1)
                if selector_kind == "diversity" else TopKByMetricSelector(k=1, per_class=True, ascending=True))
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=1),
        Ridge(alpha=100),
        {"model": MetaModel(Ridge(alpha=1), selector=selector)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_validation_rows(native)
        archive = native.export(tmp_path / "diverse.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        # One model of each class: the PLS, and the Ridge with the lowest validation error.
        x, y = np.asarray(dataset.x({"partition": "train"}, layout="2d")), np.ravel(dataset.y({"partition": "train"}))
        ridge = min((Ridge(alpha=1), Ridge(alpha=100)), key=lambda model: root_mean_squared_error(
            y, cross_val_predict(model, x, y, cv=KFold(3, shuffle=True, random_state=42))))
        np.testing.assert_allclose(replay, _stacked([PLSRegression(n_components=2), ridge], Ridge(alpha=1), dataset), rtol=1e-6)
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_selected_source_archive_matches_native_final_test(tmp_path):
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=2)},
        {"model": Ridge(alpha=10000)},
        {"model": MetaModel(Ridge(alpha=1), source_models=["PLSRegression"])},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        archive = native.export(tmp_path / "selected.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_branch_numeric_prediction_aggregation(tmp_path):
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
        expected, expected_rmse = _expected_branch_stacking_oof(aggregate)
        native = nirs4all.run(pipeline, _data(), refit=True,
                             workspace_path=tmp_path / aggregate,
                             save_artifacts=False, save_charts=False, verbose=0)
        try:
            assert_validation_rows(native)
            assert native.best.score() == pytest.approx(expected_rmse, rel=1e-6, abs=1e-5)
            row = native.best
            assert sorted(row.predictions("cv").positions) == list(range(len(expected)))
            np.testing.assert_allclose(np.ravel(row.predictions("cv").predicted), expected[row.predictions("cv").positions], rtol=1e-6, atol=1e-5)
        finally:
            native.close()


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
    expected, expected_rmse = _expected_branch_stacking_oof("best" if selection == "best" else "top_k")
    native = nirs4all.run(
        pipeline, _data(), refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        assert_validation_rows(native)
        assert native.best.score() == pytest.approx(expected_rmse, rel=1e-6, abs=1e-5)
        row = native.best
        assert sorted(row.predictions("cv").positions) == list(range(len(expected)))
        np.testing.assert_allclose(np.ravel(row.predictions("cv").predicted), expected[row.predictions("cv").positions], rtol=1e-6, atol=1e-5)
    finally:
        native.close()


def test_best_branch_selection_archive_replays_fitted_meta_features(tmp_path):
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
        pipeline, path, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        archive = native.export(tmp_path / "selected.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_weighted_branch_archive_matches_native_final_test(tmp_path):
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
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        archive = native.export(tmp_path / "weighted.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        assert replay.shape == y_test.shape
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_explicit_branch_model_names_and_archive_replay(tmp_path):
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
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_validation_rows(native)
        archive = native.export(tmp_path / "explicit.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        expected = _stacked([make_pipeline(StandardScaler(), PLSRegression(n_components=2)), DecisionTreeRegressor(max_depth=3, random_state=42)], Ridge(alpha=0.1), dataset)
        np.testing.assert_allclose(replay, expected, rtol=1e-6)
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()


def test_explicit_merge_model_order_survives_native_fit_and_archive(tmp_path):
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
    native = nirs4all.run(pipeline, path,
                         workspace_path=tmp_path / "train", save_artifacts=False,
                         save_charts=False, verbose=0)
    try:
        assert_validation_rows(native)
        archive = native.export(tmp_path / "ordered.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        bases = [Ridge(alpha=10000), PLSRegression(n_components=2), DecisionTreeRegressor(max_depth=3, random_state=42)]
        np.testing.assert_allclose(replay, _stacked(bases, Ridge(alpha=0.1), dataset), rtol=1e-6)
        assert np.sqrt(np.mean((y_test - replay) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-6, abs=1e-6)
    finally:
        native.close()
