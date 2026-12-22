"""Hyperparameter search inside outer folds, for both optimizers.

The 1.10.0 checks observed the retired controller during a search. Here every
actual ``Ridge.fit`` call is recorded and compared with a selector fitted
independently on the rows that this call was allowed to see.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all


@pytest.fixture(autouse=True)
def _in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")


def _run(pipeline: list, dataset, workspace: Path, **options):
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0, **options,
    )


@pytest.mark.parametrize(("engine", "approach", "phases"), [
    ("optuna", "grouped", False), ("optuna", "individual", False), ("optuna", "single", False),
    ("optuna", "grouped", True), ("optuna", "single", True),
    ("n4m", "grouped", False), ("n4m", "individual", False), ("n4m", "single", False),
])
def test_every_trial_selects_features_on_its_own_training_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, approach: str, phases: bool,
) -> None:
    rng = np.random.default_rng(19)
    x, y = rng.normal(size=(36, 12)), rng.normal(size=36)
    fits = []
    fit = Ridge.fit

    def observe(self, X, y, *args, **kwargs):
        fits.append((np.array(X), np.ravel(y).copy()))
        return fit(self, X, y, *args, **kwargs)

    tuning = {"engine": engine, "approach": approach, "n_trials": 1, "model_params": {"alpha": [1.0]}, "seed": 3}
    if phases:
        tuning["phases"] = [{"n_trials": 1, "sampler": "random"}, {"n_trials": 1, "sampler": "random"}]
    with monkeypatch.context() as scoped:
        scoped.setattr(Ridge, "fit", observe)
        pipeline = [KFold(3), SelectKBest(f_regression, k=2), {"model": Ridge(), "finetune_params": tuning}]
        with _run(pipeline, (x, y), tmp_path, refit=False, save_artifacts=False) as result:
            validation = {row["fold_id"]: row for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}

    outer = [(set(train), held) for train, held in KFold(3).split(x)]
    scopes = {frozenset(train): 0 for train, _ in outer}
    inner_fits = 0
    for observed, targets in fits:
        rows = np.array([int(np.flatnonzero(np.isclose(y, value, rtol=0, atol=1e-6))[0]) for value in targets])
        assert len(set(rows)) == len(rows)
        # Which columns survive depends on the training rows alone.
        expected = SelectKBest(f_regression, k=2).fit(x[rows], y[rows]).transform(x[rows])
        np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-6)
        if frozenset(rows) in scopes:
            scopes[frozenset(rows)] += 1
        else:
            assert any(set(rows) < train for train, _ in outer), "a trial saw an outer validation row"
            inner_fits += 1
    assert all(count >= 1 for count in scopes.values())
    assert inner_fits >= len(outer) * (2 if phases else 1)
    for fold, (train, held) in enumerate(KFold(3).split(x)):
        row = validation[str(fold)]
        ids = np.asarray(row["sample_indices"])
        np.testing.assert_array_equal(np.sort(ids), held)
        expected = make_pipeline(SelectKBest(f_regression, k=2), Ridge(alpha=1.0)).fit(x[train], y[train]).predict(x[ids])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-5, atol=1e-5)


def _latent_data() -> tuple[np.ndarray, np.ndarray]:
    """Four latent variables: the useful number of PLS components is interior."""
    rng = np.random.default_rng(8)
    latent = rng.normal(size=(60, 4))
    x = latent @ rng.normal(size=(4, 25)) + 0.05 * rng.normal(size=(60, 25))
    return x, latent @ np.array([1.0, -2.0, 0.5, 1.5]) + 0.1 * rng.normal(size=60)


@pytest.mark.parametrize("case", ["single", "grouped", "categorical", "multiphase"])
def test_binary_search_keeps_the_best_measured_component_count(tmp_path: Path, case: str) -> None:
    x, y = _latent_data()
    splitter = ShuffleSplit(n_splits=2, test_size=0.3, random_state=42)
    tuning = {"n_trials": 6, "sampler": "binary", "seed": 42, "verbose": 0, "approach": "grouped" if case == "grouped" else "single",
              "model_params": {"n_components": ("int", 1, 12)}}
    if case == "categorical":
        tuning["model_params"]["scale"] = [True, False]
    if case == "multiphase":
        del tuning["n_trials"], tuning["sampler"]
        tuning["phases"] = [{"n_trials": 4, "sampler": "binary"}, {"n_trials": 2, "sampler": "tpe"}]
    pipeline = [StandardScaler(), splitter, {"model": PLSRegression(), "finetune_params": tuning}]

    def execute(label: str) -> tuple[dict, dict[str, np.ndarray]]:
        with _run(pipeline, (x, y, {"train": 48}), tmp_path / label) as result:
            (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            folds = {row["fold_id"]: np.ravel(row["y_pred"]) for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}
            return final, folds

    final, folds = execute("first")
    params = final["best_params"]
    components = params["n_components"]
    assert 1 <= components <= 12
    if case == "categorical":
        assert params["scale"] in (True, False)
    # The final model is the declared recipe with the reported parameters.
    expected = make_pipeline(StandardScaler(), PLSRegression(**params)).fit(x[:48], y[:48]).predict(x[48:])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(expected), rtol=1e-5, atol=1e-5)
    # An exhaustive scikit-learn search finds nothing much better on the same folds.
    def error(count: int) -> float:
        candidate = make_pipeline(StandardScaler(), PLSRegression(count))
        return float(np.mean([
            np.sqrt(np.mean((np.ravel(candidate.fit(x[fit], y[fit]).predict(x[held])) - y[held]) ** 2))
            for fit, held in splitter.split(x[:48])
        ]))

    errors = {count: error(count) for count in range(1, 13)}
    assert errors[components] <= 1.15 * min(errors.values()) < 0.5 * errors[1]

    again, repeated = execute("second")
    assert again["best_params"] == params
    np.testing.assert_array_equal(again["y_pred"], final["y_pred"])
    assert folds.keys() == repeated.keys()
    for fold, values in folds.items():
        np.testing.assert_array_equal(repeated[fold], values)
