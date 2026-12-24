"""Independent Python estimator oracles through the current public runner."""

from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all


class _PlainRidge:
    """A model without a base class of scikit-learn, and without ``get_params``."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PlainRidge":
        self.fitted_ = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.fitted_.predict(X)


class _DoubledRidge(_PlainRidge):
    """The attribute is not the argument, so the argument cannot be read back."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = 2 * alpha


@pytest.mark.parametrize(("model", "alpha"), [(_PlainRidge(), 1.0), (_PlainRidge(50.0), 50.0), (_DoubledRidge(), 2.0)], ids=["default", "argument", "changed-argument"])
def test_a_model_without_a_base_class_runs_with_folds(model: _PlainRidge, alpha: float, tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(50, 6))
    y = x @ np.arange(6) + rng.normal(size=50)
    reference = Ridge(alpha=alpha)
    validated = cross_val_predict(reference, x[:40], y[:40], cv=KFold(4))
    with nirs4all.run([KFold(4), model], (x, y, {"train": 40}), workspace_path=tmp_path / "run", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((validated - y[:40]) ** 2)), rel=1e-5)
        predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), x[40:]).y_pred
    np.testing.assert_allclose(np.ravel(predicted), reference.fit(x[:40], y[:40]).predict(x[40:]), rtol=1e-4)


@pytest.mark.parametrize("width", [1, 1000], ids=["one_band", "wide_pls"])
def test_full_train_spectral_width_boundaries(
    width: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(625)
    x = rng.normal(size=(50, width)).astype(np.float32)
    x[40:] += 2
    y = (2 * x[:, 0] + 0.1 * rng.normal(size=len(x))).astype(np.float32)
    if width == 1:
        steps = [LinearRegression()]
    else:
        steps = [StandardScaler(), PLSRegression(n_components=5)]

    reference = make_pipeline(*(clone(step) for step in steps)).fit(x[:40], y[:40]).predict(x[40:]).ravel()
    project = tmp_path / "workspace"
    with nirs4all.run(
        steps,
        (x, y, {"train": 40}),
        engine="dag-ml",
        workspace_path=project,
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result:
        (evaluation,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        assert not result.predictions.filter_predictions(partition="val", fold_id="0")
        np.testing.assert_array_equal(evaluation["sample_indices"], np.arange(40, 50))
        np.testing.assert_array_equal(np.ravel(evaluation["y_true"]), y[40:])
        np.testing.assert_allclose(np.ravel(evaluation["y_pred"]), reference, atol=1e-5, rtol=1e-5)
        rmse = np.sqrt(np.mean(np.square(y[40:] - reference)))
        assert evaluation["test_score"] == pytest.approx(rmse, abs=1e-5)
        archive = result.export(tmp_path / "fitted.n4a")

    with open_workspace(project) as workspace:
        (entry,) = workspace.runs()
        assert entry["model_retained"]
        rows = workspace.query_predictions(entry["run_id"])
        assert {row["partition"] for row in rows} == {"train", "test"}
        (stored,) = [row for row in rows if row["partition"] == "test"]
        np.testing.assert_array_equal(stored["y_pred"], evaluation["y_pred"])
        np.testing.assert_array_equal(stored["y_true"], evaluation["y_true"])

    request_order = [8, 2, 5]
    with monkeypatch.context() as guard:
        for step in steps:
            guard.setattr(type(step), "fit", lambda *args, **kwargs: pytest.fail("fitted archive must not train again"))
        replay = nirs4all.predict(archive, x[40:][request_order], verbose=0)
    np.testing.assert_allclose(np.ravel(replay.y_pred), reference[request_order], atol=1e-5, rtol=1e-5)


def test_seeded_forest_repeats_real_validation_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(625)
    x = rng.normal(size=(45, 7)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] ** 2 + 0.1 * rng.normal(size=len(x))).astype(np.float32)
    train_x, train_y = x[:36], y[:36]
    splitter = ShuffleSplit(n_splits=2, test_size=0.4, random_state=42)
    model = RandomForestRegressor(n_estimators=5, random_state=42)
    folds = list(splitter.split(train_x))
    assert set(folds[0][1]) & set(folds[1][1])  # Repeated validation occurrences stay fold-specific.
    expected = [make_pipeline(StandardScaler(), clone(model)).fit(train_x[fit], train_y[fit]) for fit, _ in folds]

    def run(label: str) -> list[tuple[np.ndarray, np.ndarray]]:
        points = []
        with nirs4all.run(
            [StandardScaler(), splitter, clone(model)],
            (x, y, {"train": 36}),
            engine="dag-ml",
            refit=False,
            save_artifacts=False,
            save_charts=False,
            workspace_path=tmp_path / label,
            random_state=42,
            verbose=0,
        ) as result:
            for fold, ((_, validation), estimator) in enumerate(zip(folds, expected, strict=True)):
                (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
                ids = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(np.sort(ids), np.sort(validation))
                np.testing.assert_array_equal(np.ravel(row["y_true"]), y[ids])
                reference = estimator.predict(x[ids])
                np.testing.assert_allclose(np.ravel(row["y_pred"]), reference, atol=1e-5, rtol=1e-5)
                rmse = np.sqrt(np.mean(np.square(y[ids] - reference)))
                assert row["val_score"] == pytest.approx(rmse, abs=1e-5)
                points.append((ids, np.asarray(row["y_pred"])))
        return points

    for first, again in zip(run("first"), run("again"), strict=True):
        np.testing.assert_array_equal(first[0], again[0])
        np.testing.assert_array_equal(first[1], again[1])
