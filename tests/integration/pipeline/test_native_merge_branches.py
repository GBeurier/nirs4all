"""Native branch merge dimensions, ordering and out-of-fold identity."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.transforms import StandardNormalVariate

pytestmark = pytest.mark.sklearn


def _merge_dataset(*, historical_per_branch: bool = False) -> tuple[SpectroDataset, np.ndarray]:
    rng = np.random.RandomState(42) if historical_per_branch else np.random.default_rng(42)
    x = rng.standard_normal((100, 50))
    y = np.sum(x[:, :5], axis=1) + rng.standard_normal(len(x)) * 0.1
    ids = np.asarray([f"sample-{(row * 29) % 101:03}" for row in range(len(x))])
    dataset = SpectroDataset(name="test_merge_per_branch" if historical_per_branch else "test_merge_mixed")
    for start, stop, partition in ((0, 80, "train"), (80, 100, "test")):
        dataset.add_samples(x[start:stop], indexes={"partition": partition})
        dataset.add_targets(y[start:stop])
    dataset.add_metadata(ids[:, None], headers=["specimen"])
    dataset.set_identity_columns(sample_id="specimen")
    return dataset, ids



def _assert_fold_predictions(rows, expected, ids, y) -> None:
    assert len(rows) == len(expected)
    assert {str(row["fold_id"]) for row in rows} == set(expected)
    for row in rows:
        evaluated, values = expected[str(row["fold_id"])]
        actual_ids = row["metadata"]["physical_sample_id"]
        assert len(actual_ids) == len(evaluated)
        assert set(actual_ids) == set(ids[evaluated])
        by_id = {sample_id: index for index, sample_id in enumerate(actual_ids)}
        positions = [by_id[sample_id] for sample_id in ids[evaluated]]
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel()[positions], y[evaluated])
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel()[positions], values, rtol=1e-6, atol=1e-6)
        score_key = "val_score" if row["partition"] == "val" else "test_score"
        assert row[score_key] == pytest.approx(root_mean_squared_error(y[evaluated], values), abs=1e-6)


@pytest.mark.parametrize(("widths", "named"), [((5, 25), False), ((10, 30), True)])
def test_feature_merge_preserves_each_branch_width_order_and_fold_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, widths: tuple[int, int], named: bool,
) -> None:
    dataset, ids = _merge_dataset()
    # The concrete feature merge presents float64 inputs to both branches.
    x = dataset.x({}, layout="2d").astype(np.float64)
    y = dataset.y({}).ravel()
    splitter = ShuffleSplit(n_splits=3, test_size=0.2, random_state=42)
    names = ("z-normalized", "a-scatter")

    def branches() -> list:
        return [[StandardNormalVariate(), PCA(n_components=widths[0])],
                [roles.MSC(), PCA(n_components=widths[1])]]

    def oracle(fitting, evaluated):
        paths = [make_pipeline(*steps).fit(x[fitting]) for steps in branches()]
        transformed = np.column_stack([path.transform(x[fitting]) for path in paths])
        values = Ridge(alpha=1.0).fit(transformed, y[fitting]).predict(
            np.column_stack([path.transform(x[evaluated]) for path in paths])
        )
        return transformed, values

    partitions = [*splitter.split(x[:80]), (np.arange(80), np.arange(80, 100))]
    expected = {}
    fitted_rows = {}
    for fold, (fitting, evaluated) in zip(("0", "1", "2", "final"), partitions, strict=True):
        matrix, values = oracle(fitting, evaluated)
        expected[fold] = (evaluated, values)
        fitted_rows[frozenset(y[fitting])] = (y[fitting], matrix)
    assert len(set(y)) == len(y)

    fit = Ridge.fit
    seen = set()

    def observe(estimator: Ridge, matrix: np.ndarray, targets: np.ndarray, **kwargs: Any) -> Any:
        key = frozenset(targets.ravel())
        expected_targets, expected_matrix = fitted_rows[key]
        assert key not in seen and matrix.shape == expected_matrix.shape
        seen.add(key)
        np.testing.assert_allclose(matrix[np.argsort(targets.ravel())], expected_matrix[np.argsort(expected_targets)], rtol=1e-6, atol=1e-6)
        return fit(estimator, matrix, targets, **kwargs)

    monkeypatch.setattr(Ridge, "fit", observe)
    branch_spec = dict(zip(names, branches(), strict=True)) if named else branches()
    pipeline = [splitter, {"branch": branch_spec}, {"merge": "features"}, {"model": Ridge(alpha=1.0)}]
    with nirs4all.run(pipeline, dataset, engine="dag-ml", refit=True, save_artifacts=False,
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        rows = [row for row in result.predictions.to_dicts()
                if (row["partition"], str(row["fold_id"])) in {("val", "0"), ("val", "1"), ("val", "2"), ("test", "final")}]
        assert {row["n_features"] for row in rows} == {sum(widths)}
        _assert_fold_predictions(rows, expected, ids, y)
    assert seen == set(fitted_rows)


@pytest.mark.parametrize("named", [False, True], ids=["indices", "named"])
def test_mixed_best_selection_pairs_oof_predictions_and_features_by_identity(tmp_path: Path, named: bool) -> None:
    dataset, ids = _merge_dataset()
    x = dataset.x({}, layout="2d")
    y = dataset.y({}).ravel()
    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    components = (3, 5, 7)
    model_branch = [StandardNormalVariate(), *[{"model": PLSRegression(n_components=c)} for c in components]]
    feature_branch = [roles.MSC(), PCA(n_components=15)]
    branch_spec = {"z-spectral-models": model_branch, "a-components": feature_branch} if named else [model_branch, feature_branch]
    model_selector, feature_selector = ("z-spectral-models", "a-components") if named else (0, 1)
    pipeline = [splitter, {"branch": branch_spec},
                {"merge": {"predictions": [{"branch": model_selector, "select": "best", "metric": "rmse"}], "features": [feature_selector]}},
                {"model": Ridge(alpha=1.0)}]

    def base(n_components, fit, evaluate):
        return make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components)).fit(x[fit], y[fit]).predict(x[evaluate]).ravel()

    outer = list(splitter.split(x[:80]))
    expected = {}
    for fold, (train, validation) in enumerate(outer):
        ids_order = train[np.argsort(ids[train])]
        inner_points, errors = [], []
        for n_components in components:
            points = np.empty(len(train))
            fold_errors = []
            for side in range(2):
                valid = ids_order[side::2]
                estimates = base(n_components, ids_order[1 - side::2], valid)
                points[side::2] = estimates
                fold_errors.append(root_mean_squared_error(y[valid], estimates))
            errors.append(np.mean(fold_errors))
            inner_points.append(points)
        winner = int(np.argmin(errors))
        assert np.min(np.delete(errors, winner)) - errors[winner] > 1e-5
        features = make_pipeline(roles.MSC(), PCA(n_components=15)).fit(x[train])
        model = Ridge(alpha=1.0).fit(np.column_stack([inner_points[winner], features.transform(x[ids_order])]), y[ids_order])
        expected[str(fold)] = (validation, model.predict(
            np.column_stack([base(components[winner], train, validation), features.transform(x[validation])])
        ))

    with nirs4all.run(pipeline, dataset, engine="dag-ml", refit=True, save_artifacts=False,
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        rows = [row for row in result.predictions.to_dicts() if row["partition"] == "val" and str(row["fold_id"]) in expected]
        _assert_fold_predictions(rows, expected, ids, y)
        measured = [sample for row in rows for sample in row["metadata"]["physical_sample_id"]]
        assert len(measured) == len(set(measured)) == 80
        assert set(measured) == set(ids[:80])


def test_per_branch_best_and_mean_share_oof_rows_without_filling_unmeasured_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, ids = _merge_dataset(historical_per_branch=True)
    x = dataset.x({}, layout="2d")
    y = dataset.y({}).ravel()
    splitter = ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)

    def branch_models() -> tuple[list, list]:
        return ([make_pipeline(StandardNormalVariate(), PLSRegression(n_components=c)) for c in (3, 5)],
                [make_pipeline(roles.MSC(), Ridge(alpha=alpha)) for alpha in (0.5, 1.0)])

    names = ("PLS-three", "PLS-five", "Ridge-half", "Ridge-one")
    branches = [
        [StandardNormalVariate(), *[{"model": PLSRegression(n_components=c), "name": name} for c, name in zip((3, 5), names[:2], strict=True)]],
        [roles.MSC(), *[{"model": Ridge(alpha=alpha), "name": name} for alpha, name in zip((0.5, 1.0), names[2:], strict=True)]],
    ]
    pipeline = [splitter, {"branch": dict(zip(("z-pick", "a-mean"), branches, strict=True))}, {"merge": {"predictions": [
        {"branch": 0, "select": "best", "metric": "rmse", "aggregate": "separate"},
        {"branch": 1, "select": "all", "aggregate": "mean"},
    ]}}, {"model": LinearRegression()}]
    expected_producers = [
        (f"branch:{branch}.node:{step}", branch, branch_name, names[branch * 2 + step - 1])
        for branch, branch_name in enumerate(("z-pick", "a-mean"))
        for step in (1, 2)
    ]

    def oracle(train, evaluation):
        ordered = train[np.argsort(ids[train])]
        inner = np.empty((len(train), 4))
        external = np.empty((len(evaluation), 4))
        errors = []
        for column, estimator in enumerate(estimator for branch in branch_models() for estimator in branch):
            fold_errors = []
            for side in range(2):
                valid = ordered[side::2]
                fit_idx = ordered[1 - side::2]
                inner[side::2, column] = estimator.fit(x[fit_idx], y[fit_idx]).predict(x[valid]).ravel()
                fold_errors.append(root_mean_squared_error(y[valid], inner[side::2, column]))
            errors.append(np.mean(fold_errors))
            external[:, column] = estimator.fit(x[train], y[train]).predict(evaluation).ravel()
        assert abs(errors[0] - errors[1]) > 1e-5
        winner = int(np.argmin(errors[:2]))
        joined = np.column_stack([inner[:, winner], inner[:, 2:].mean(axis=1)])
        targets = np.column_stack([external[:, winner], external[:, 2:].mean(axis=1)])
        meta = LinearRegression().fit(joined, y[ordered])
        return external, meta.predict(targets)

    expected = {}
    base_expected = {producer: {} for producer, *_ in expected_producers}
    for fold, (train, validation) in enumerate(splitter.split(x[:80])):
        base, terminal = oracle(train, x[validation])
        expected[str(fold)] = (validation, terminal)
        for column, (producer, *_) in enumerate(expected_producers):
            base_expected[producer][str(fold)] = (validation, base[:, column])
    fresh = np.random.default_rng(16).standard_normal((7, x.shape[1])).astype(x.dtype)
    fresh_ids = ["q-19", "q-2", "q-07", "q-0", "q-28", "q-3", "q-11"]
    fresh_bases, fresh_terminal = oracle(np.arange(80), fresh)
    assert all(
        np.max(np.abs(fresh_bases[:, first] - fresh_bases[:, second])) > 1e-3
        for first, second in ((0, 1), (2, 3))
    )

    def producer(row):
        return row["result_metadata"]["dagml_projection"]["producer_node"]

    archives = {}
    with nirs4all.run(pipeline, dataset, engine="dag-ml", refit=True, save_artifacts=False,
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        predictions = result.predictions.to_dicts()
        rows = [row for row in predictions if row["partition"] == "val" and str(row["fold_id"]) in expected]
        declaration = list(dict.fromkeys(
            (producer(row), row["branch_id"], row["branch_name"], row["model_name"])
            for row in rows if producer(row) != "merge:stack"
        ))
        assert declaration == expected_producers
        for node, *_ in expected_producers:
            _assert_fold_predictions([row for row in rows if producer(row) == node], base_expected[node], ids, y)
        _assert_fold_predictions([row for row in rows if producer(row) == "merge:stack"], expected, ids, y)
        for node in [*base_expected, "merge:stack"]:
            selected, = [row for row in predictions if producer(row) == node and row["partition"] == "test" and str(row["fold_id"]) == "final"]
            archives[node] = result.export(tmp_path / f"{node.replace(':', '-')}.n4a", source=selected)

    def no_training(*args, **kwargs):
        pytest.fail("Archive prediction attempted to train a fitted branch or terminal")

    for model_type in (StandardNormalVariate, roles.MSC, PLSRegression, Ridge, LinearRegression):
        monkeypatch.setattr(model_type, "fit", no_training)
    for node, points in zip([*base_expected, "merge:stack"], [*fresh_bases.T, fresh_terminal], strict=True):
        replay = nirs4all.predict(archives[node], fresh, sample_ids=fresh_ids, verbose=0)
        assert replay.sample_ids == fresh_ids
        np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), points, rtol=1e-6, atol=1e-6)
