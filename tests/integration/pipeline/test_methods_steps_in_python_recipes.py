"""A recipe that runs with a scikit-learn step runs with the n4m step that computes the same values, and predicts the same."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel

roles = pytest.importorskip("n4m.roles")
pytestmark = pytest.mark.methods

TRAIN, WIDTH = 48, 14


class HostSNV(TransformerMixin, BaseEstimator):
    """Each spectrum centred and divided by its own standard deviation."""

    def fit(self, X: Any, y: Any = None) -> HostSNV:
        self.n_features_in_ = np.shape(X)[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X, np.float64)
        return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


class HostMSC(TransformerMixin, BaseEstimator):
    """Each spectrum corrected by its least-squares line on the mean training spectrum."""

    def fit(self, X: Any, y: Any = None) -> HostMSC:
        self.reference_ = np.asarray(X, np.float64).mean(axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X, np.float64)
        centred = self.reference_ - self.reference_.mean()
        rows = X - X.mean(axis=1, keepdims=True)
        return rows / (rows @ centred / (centred @ centred))[:, None] + self.reference_.mean()


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.normal(size=(60, 23)), axis=1) / 5 + 6).astype(np.float32)
    x[:, WIDTH:] += 5
    return x, x[:, 5] - 0.5 * x[:, 20] + rng.normal(scale=0.1, size=60)


X, Y = _data()
CV = KFold(3, shuffle=True, random_state=42)
GRID = {"engine": "optuna", "sampler": "grid", "n_trials": 2}


def _dataset(sources: bool) -> SpectroDataset:
    data = SpectroDataset("shapes")
    for partition, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, None))):
        data.add_samples([X[rows, :WIDTH], X[rows, WIDTH:]] if sources else X[rows], {"partition": partition})
        data.add_targets(Y[rows])
    return data


def _copies() -> dict[str, Any]:
    """One copy of each row, without noise: a learned step before it draws other copies for each fold."""
    return {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=1e-12)], "count": 1, "selection": "all", "random_state": 42}}


def _outliers() -> dict[str, Any]:
    return {"exclude": roles.YOutlierFilter(method="zscore", threshold=1.5)}


def _tuned(model: Any, **params: Any) -> dict[str, Any]:
    return {"model": model, "finetune_params": {**GRID, "model_params": params}}


# Each recipe takes the constructors of a row-wise step, a learned step and a model.
SHAPES: dict[str, Callable[..., list[Any]]] = {
    "copies-after-a-learned-step": lambda snv, msc, pls: [CV, StandardScaler(), _copies(), snv(), Ridge()],
    "model-on-copies-after-a-learned-step": lambda snv, msc, pls: [CV, StandardScaler(), _copies(), pls()],
    "copies-before-and-after-a-learned-step": lambda snv, msc, pls: [CV, _copies(), snv(), PCA(4, random_state=0), _copies(), Ridge()],
    "branches-on-copies-after-a-step": lambda snv, msc, pls: [CV, _copies(), msc(), {"branch": [[PCA(3, random_state=0)], [StandardScaler()]]}, {"merge": "features"}, Ridge()],
    "two-models-around-a-step-on-copies": lambda snv, msc, pls: [CV, _copies(), {"y_processing": StandardScaler()}, Ridge(50.0), msc(), Ridge()],
    "model-before-copies": lambda snv, msc, pls: [CV, pls(), _copies(), Ridge()],
    "model-with-target-scaling": lambda snv, msc, pls: [CV, snv(), {"y_processing": StandardScaler()}, pls()],
    "two-target-steps": lambda snv, msc, pls: [CV, snv(), {"y_processing": MinMaxScaler()}, {"y_processing": StandardScaler()}, Ridge()],
    "search-after-a-learned-step": lambda snv, msc, pls: [CV, msc(), _tuned(Ridge(), alpha=[0.1, 30.0])],
    "search-on-the-model": lambda snv, msc, pls: [CV, msc(), _tuned(pls(), n_components=[1, 4])],
    "model-options": lambda snv, msc, pls: [CV, snv(), {"model": pls(), "train_params": {"n_components": 2}}],
    "exclusion-and-target-scaling": lambda snv, msc, pls: [CV, _outliers(), snv(), {"y_processing": StandardScaler()}, pls()],
    "exclusion-and-search": lambda snv, msc, pls: [CV, _outliers(), msc(), _tuned(Ridge(), alpha=[0.1, 30.0])],
    "learned-and-row-wise-choices-before-copies": lambda snv, msc, pls: [CV, {"_or_": [StandardScaler(), snv()]}, _copies(), Ridge()],
    "steps-after-a-feature-merge": lambda snv, msc, pls: [CV, {"branch": [[snv()], [StandardScaler()]]}, {"merge": "features"}, snv(), Ridge()],
    "models-in-branches": lambda snv, msc, pls: [CV, {"branch": [[snv(), pls()], [Ridge()]]}, {"merge": "mean"}],
    "stacked-models": lambda snv, msc, pls: [CV, {"branch": [[msc(), pls()], [Ridge()]]}, {"merge": "predictions"}, Ridge()],
    "models-under-a-metamodel": lambda snv, msc, pls: [CV, pls(), Ridge(), {"model": MetaModel(Ridge())}],
    "sources-model": lambda snv, msc, pls: [CV, snv(), pls()],
    "sources-copies": lambda snv, msc, pls: [CV, _copies(), msc(), Ridge()],
    "sources-without-a-splitter": lambda snv, msc, pls: [msc(), Ridge()],
}


def _final(result: Any) -> list[np.ndarray]:
    """The validation predictions of each fold and the final test predictions of each model, in the order of the rows."""
    rows = result.predictions.filter_predictions(load_arrays=True)
    return [np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])] for row in rows
            if (row["partition"], str(row["fold_id"])) in {("val", "0"), ("val", "1"), ("val", "2"), ("test", "final")}]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", SHAPES)
def test_an_n4m_step_runs_where_a_python_step_runs(tmp_path, name: str) -> None:
    predictions = []
    for snv, msc, pls in ((HostSNV, HostMSC, lambda: PLSRegression(3)), (roles.SNV, roles.MSC, lambda: roles.PLSRegression(n_components=3))):
        workspace = tmp_path / snv.__name__
        with nirs4all.run(SHAPES[name](snv, msc, pls), _dataset(name.startswith("sources")), workspace_path=workspace, save_charts=False, verbose=0) as result:
            replay = nirs4all.predict(result.export(workspace / "model.n4a"), X[TRAIN:]).y_pred
            predictions.append([*_final(result), np.ravel(replay), result.best_score])
    assert len(predictions[0]) == len(predictions[1]) > 2
    for expected, measured in zip(*predictions, strict=True):
        np.testing.assert_allclose(measured, expected, atol=2e-5)


@pytest.mark.filterwarnings("ignore")
def test_recipes_in_python_match_independent_fits() -> None:
    """Fits on the training rows only: a scaled target, sources with copies, and a model before the copies."""
    x = X.astype(np.float64)
    train, new, targets = x[:TRAIN], x[TRAIN:], Y[:TRAIN]
    twice, both = np.vstack([train, train]), np.tile(targets, 2)

    def final(steps: list[Any], sources: bool = False) -> list[np.ndarray]:
        return _final(nirs4all.run(steps, _dataset(sources), save_artifacts=False, save_charts=False, verbose=0))

    pls = roles.PLSRegression(n_components=3)
    folds = list(CV.split(train))
    scaled = TransformedTargetRegressor(make_pipeline(HostSNV(), PLSRegression(3)), transformer=MinMaxScaler())
    measured = final([CV, roles.SNV(), {"y_processing": MinMaxScaler()}, pls])
    for fold, (fit, validation) in enumerate(folds):
        assert min(np.abs(row - np.ravel(scaled.fit(train[fit], targets[fit]).predict(train[validation]))).max() for row in measured if len(row) == 16) < 1e-6, fold
    # Without a source branch, a step reads each source alone, with or without copies.
    lines = [HostMSC().fit(part) for part in (twice[:, :WIDTH], twice[:, WIDTH:])]
    each = [np.hstack([lines[0].transform(rows[:, :WIDTH]), lines[1].transform(rows[:, WIDTH:])]) for rows in (twice, new)]
    for step in (HostMSC(), roles.MSC()):
        (predicted,) = [row for row in final([CV, _copies(), step, Ridge()], sources=True) if len(row) == 12]
        np.testing.assert_allclose(predicted, Ridge().fit(each[0], both).predict(each[1]), atol=1e-5)
    # A model before the augmentation learns from the 48 measured rows alone. Its noisy copies would change it.
    noisy = {"sample_augmentation": {**_copies()["sample_augmentation"], "transformers": [roles.GaussianNoise(sigma=0.5)]}}
    result = nirs4all.run([CV, pls, noisy, Ridge()], _dataset(False), save_artifacts=False, save_charts=False, verbose=0)
    (row,) = (row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True) if row["model_name"] == "PLSRegression")
    np.testing.assert_allclose(np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])], np.ravel(PLSRegression(3).fit(train, targets).predict(new)), atol=1e-5)


FITS: list[int] = []


class CountingRidge(Ridge):
    """Records that a training took place."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CountingRidge:
        FITS.append(len(X))
        return super().fit(X, y, sample_weight=sample_weight)


BASE = {"model": CountingRidge()}
MERGED = {"merge": "predictions"}


def _weighted(model: Any) -> dict[str, Any]:
    return {"model": model, "fit_inputs": {"sample_weight": "w"}}


@pytest.mark.parametrize(("name", "steps"), [
    ("WeightedPLS", [{"branch": [[_weighted(roles.WeightedPLS(n_components=2))], [BASE]]}, MERGED, BASE]),
    ("WeightedPLS", [{"branch": [[BASE], [{"model": Ridge(3.0)}]]}, MERGED, _weighted(roles.WeightedPLS(n_components=1))]),
    ("WeightedPLS", [{"branch": [[_weighted(roles.WeightedPLS(n_components=2))], [BASE]]}, {"merge": "mean"}]),
    ("WeightedPLS", [{"branch": {"by_metadata": "group", "steps": [_weighted(roles.WeightedPLS(n_components=2))]}}, {"merge": "concat"}]),
    ("weighted", [{"branch": [[{**_weighted(CountingRidge()), "name": "weighted"}], [BASE]]}, MERGED, BASE]),
    ("EPO", [{"branch": [[{"preprocessing": roles.EPO(), "fit_inputs": {"external_parameter": "w"}}, BASE], [BASE]]}, MERGED, BASE]),
    ("Ridge", [BASE, _weighted(Ridge()), {"model": MetaModel(Ridge())}]),
], ids=["base", "head", "mean", "by_metadata", "scikit-learn", "transformer", "MetaModel"])
def test_a_declared_column_is_refused_before_training_where_no_step_reads_it(name, steps):
    x, y = _data()
    data = {"X": x, "y": y, "metadata": {"w": np.arange(1.0, 61), "group": np.repeat(["a", "b"], 30)}}
    FITS.clear()
    with pytest.raises(Exception, match=f"{name} declares `fit_inputs`, which this pipeline shape does not read.*'merge': 'features'"):
        nirs4all.run([KFold(3), *steps], data, verbose=0, save_charts=False)
    assert not FITS


@pytest.mark.parametrize("steps", [
    [KFold(3)],
    [KFold(3), {"branch": [[StandardScaler()], [roles.SNV()]]}, {"merge": "features"}],
    [KFold(3), {"sample_augmentation": {"transformers": [roles.LinearDrift()], "count": 1}}, {"branch": [[StandardScaler()], [roles.SNV()]]}, {"merge": "features"}],
    [{"branch": [[StandardScaler()], [roles.SNV()]]}, {"merge": "features"}],
], ids=["alone", "feature-merge", "augmentation-and-feature-merge", "feature-merge-without-splitter"])
def test_a_single_chain_reads_the_declared_column(steps):
    x, y = _data()
    data = {"X": x, "y": y, "metadata": {"w": np.arange(1.0, 61)}}
    model = roles.WeightedPLS(n_components=2)
    fitted = []
    for step in (_weighted(model), {"model": model}):
        with nirs4all.run([*steps, step], data, verbose=0, save_charts=False, random_state=0) as result:
            fitted.append(np.ravel(result._dagml_refit_artifacts[0]["estimator"].predict(x)))
    assert np.abs(fitted[0] - fitted[1]).max() > 1e-3


def test_a_scikit_learn_model_reads_the_declared_column():
    x, y = _data()
    x = x.astype(float)  # Core fits in 64 bits.
    weights, held = np.arange(1.0, 61), np.empty(60)
    for fit, rows in KFold(3).split(x):
        held[rows] = Ridge().fit(x[fit], y[fit], sample_weight=weights[fit]).predict(x[rows])
    result = nirs4all.run([KFold(3), _weighted(Ridge())], {"X": x, "y": y, "metadata": {"w": weights}}, verbose=0, save_charts=False)
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held - y) ** 2)), rel=1e-6)


@pytest.mark.parametrize("second", [roles.Ridge(alpha=1.0), Ridge(alpha=1.0)], ids=["n4m", "scikit-learn"])
def test_a_choice_of_models_written_alone_is_a_choice_of_models(second):
    """A PLS of Methods is also a transform, and DAG-ML refused the choice."""
    x, y = _data()
    choices = [roles.PLSRegression(n_components=2), second]
    scores = []
    for step in ({"_or_": choices}, {"_or_": [{"model": model} for model in choices]}):
        with nirs4all.run([KFold(3), step], {"X": x, "y": y}, verbose=0, save_charts=False) as result:
            scores.append({row["model_name"]: row["val_score"] for row in result.predictions.top(20) if row["fold_id"] == "avg"})
    assert set(scores[0]) == {"PLSRegression", "Ridge"} and scores[0] == scores[1]
