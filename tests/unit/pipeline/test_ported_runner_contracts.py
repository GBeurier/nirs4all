"""Run-level behaviour of the 1.10.0 runner suite, checked against scikit-learn.

The 1.10.0 tests drove ``PipelineRunner`` and mostly asserted that predictions
exist. These tests run the public API and compare every prediction with an
estimator fitted here on the same rows.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.pipeline import PipelineConfigs
from nirs4all.workspace.store import WorkspaceStore

N_TRAIN = 24


def _data(seed: int = 11, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, 6))
    return x, 3 * x[:, 0] - x[:, 4] + 0.2 * rng.normal(size=len(x)) + shift


def _run(pipeline, dataset, workspace: Path, **options):
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0, **options,
    )


def _rows(result, **filters) -> list[dict]:
    return result.predictions.filter_predictions(load_arrays=True, **filters)


def _rmse(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.ravel(truth) - np.ravel(predicted)) ** 2)))


def _assert_matches_sklearn(result, estimator, x, y, folds, *, model_name: str | None = None, dataset_name: str | None = None) -> None:
    """Compare every fold and the final fit with independent estimators."""
    filters = {key: value for key, value in {"model_name": model_name, "dataset_name": dataset_name}.items() if value}
    train_x, train_y = x[:N_TRAIN], y[:N_TRAIN]
    for fold, (fit, held) in enumerate(folds):
        (row,) = _rows(result, partition="val", fold_id=str(fold), **filters)
        np.testing.assert_array_equal(np.sort(row["sample_indices"]), held)
        ids = np.asarray(row["sample_indices"])
        np.testing.assert_array_equal(np.ravel(row["y_true"]), train_y[ids])
        expected = clone(estimator).fit(train_x[fit], train_y[fit]).predict(train_x[ids])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(expected), rtol=1e-5, atol=1e-5)
        assert row["val_score"] == pytest.approx(_rmse(train_y[ids], expected), abs=1e-5)
    (row,) = _rows(result, partition="test", fold_id="final", **filters)
    np.testing.assert_array_equal(row["sample_indices"], np.arange(N_TRAIN, len(x)))
    np.testing.assert_array_equal(np.ravel(row["y_true"]), y[N_TRAIN:])
    expected = clone(estimator).fit(train_x, train_y).predict(x[N_TRAIN:])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(expected), rtol=1e-5, atol=1e-5)
    assert row["test_score"] == pytest.approx(_rmse(y[N_TRAIN:], expected), abs=1e-5)


def _spectro(x, y) -> SpectroDataset:
    dataset = SpectroDataset("lot")
    dataset.add_samples(x[:N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset


def _mapping(x, y, name: str = "lot") -> dict:
    return {"name": name, "train_x": x[:N_TRAIN], "train_y": y[:N_TRAIN], "test_x": x[N_TRAIN:], "test_y": y[N_TRAIN:]}


@pytest.mark.parametrize("form", ["tuple", "mapping", "spectro_dataset", "dataset_configs"])
@pytest.mark.parametrize("recipe", ["steps", "mapping", "pipeline_configs"])
def test_every_input_form_fits_the_same_rows(tmp_path: Path, form: str, recipe: str) -> None:
    x, y = _data()
    dataset = {
        "tuple": lambda: (x, y, {"train": N_TRAIN}),
        "mapping": lambda: _mapping(x, y),
        "spectro_dataset": lambda: _spectro(x, y),
        "dataset_configs": lambda: DatasetConfigs(_mapping(x, y)),
    }[form]()
    steps = [MinMaxScaler(), KFold(3), {"model": Ridge(alpha=0.3)}]
    pipeline = {"steps": steps, "mapping": {"pipeline": steps}, "pipeline_configs": PipelineConfigs(steps, "named")}[recipe]
    with _run(pipeline, dataset, tmp_path / "workspace") as result:
        _assert_matches_sklearn(result, make_pipeline(MinMaxScaler(), Ridge(alpha=0.3)), x, y, list(KFold(3).split(x[:N_TRAIN])))


def test_each_dataset_of_a_batch_keeps_its_own_rows_and_targets(tmp_path: Path) -> None:
    cohorts = {"harvest_a": _data(11), "harvest_b": _data(12, shift=50.0)}
    recipes = [[StandardScaler(), KFold(3), {"model": Ridge(alpha=1.0), "name": "ridge"}],
               [KFold(3), {"model": PLSRegression(2), "name": "pls"}]]
    estimators = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)), "pls": PLSRegression(2)}
    project = tmp_path / "workspace"
    with _run(recipes, [_mapping(x, y, name) for name, (x, y) in cohorts.items()], project) as result:
        for name, (x, y) in cohorts.items():
            for model, estimator in estimators.items():
                _assert_matches_sklearn(result, estimator, x, y, list(KFold(3).split(x[:N_TRAIN])), model_name=model, dataset_name=name)
        rows = _rows(result)
        assert len({row["id"] for row in rows}) == len(rows)
        live = {row["id"]: row for row in rows}

    # Each prediction read back from the project still belongs to its dataset.
    with WorkspaceStore.open_readonly(project) as store:
        stored = {row["prediction_id"]: row for row in store.iter_prediction_records()}
        assert stored.keys() == live.keys()
        for prediction_id, row in stored.items():
            assert (row["dataset_name"], row["model_name"]) == (live[prediction_id]["dataset_name"], live[prediction_id]["model_name"])
            _, y = cohorts[row["dataset_name"]]
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[row["sample_indices"]])
            np.testing.assert_array_equal(row["y_pred"], live[prediction_id]["y_pred"])


def test_every_model_is_scored_and_the_lowest_cv_error_wins(tmp_path: Path) -> None:
    x, y = _data()
    models = {"ridge": Ridge(alpha=0.1), "shrunk": Ridge(alpha=500.0), "constant": DummyRegressor()}
    folds = list(KFold(3).split(x[:N_TRAIN]))
    oof = {
        name: np.concatenate([clone(model).fit(x[fit], y[fit]).predict(x[held]) for fit, held in folds])
        for name, model in models.items()
    }
    scores = {name: _rmse(y[:N_TRAIN], predicted) for name, predicted in oof.items()}
    # The winner is neither the first nor the last declared model.
    order = ["shrunk", "ridge", "constant"]
    branches = {"branch": {name: [{"model": models[name], "name": name}] for name in order}}
    with _run([KFold(3), branches], (x, y, {"train": N_TRAIN}), tmp_path / "workspace") as result:
        for name, model in models.items():
            _assert_matches_sklearn(result, model, x, y, folds, model_name=name)
        assert min(scores, key=scores.get) == "ridge"
        assert result.cv_best["model_name"] == "ridge"
        assert result.cv_best_score == pytest.approx(scores["ridge"], abs=1e-5)


@pytest.mark.parametrize("model", [LogisticRegression(), KNeighborsClassifier(3)], ids=["logistic", "knn"])
def test_classifier_folds_and_final_model_match_sklearn(tmp_path: Path, model) -> None:
    x, latent = _data()
    y = np.array(["high", "low"])[(latent < np.median(latent)).astype(int)]
    splitter = StratifiedKFold(3, shuffle=True, random_state=4)
    dataset = SpectroDataset("grades")
    dataset.set_task_type("classification")
    dataset.add_samples(x[:N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    with _run([StandardScaler(), splitter, clone(model)], dataset, tmp_path / "workspace") as result:
        decode = result.predictions.classification_labels
        estimator = make_pipeline(StandardScaler(), model)
        for fold, (fit, held) in enumerate(splitter.split(x[:N_TRAIN], y[:N_TRAIN])):
            (row,) = _rows(result, partition="val", fold_id=str(fold))
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), held)
            expected = clone(estimator).fit(x[fit], y[fit]).predict(x[ids])
            np.testing.assert_array_equal(decode(row, "y_true"), y[ids])
            np.testing.assert_array_equal(decode(row, "y_pred"), expected)
            recall = np.mean([np.mean(expected[y[ids] == label] == label) for label in np.unique(y[ids])])
            assert row["val_score"] == pytest.approx(recall)
        (row,) = _rows(result, partition="test", fold_id="final")
        np.testing.assert_array_equal(decode(row, "y_true"), y[N_TRAIN:])
        np.testing.assert_array_equal(decode(row, "y_pred"), clone(estimator).fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:]))


@pytest.mark.parametrize("pipeline", [
    [],
    [StandardScaler(), KFold(3)],
    [KFold(3), {"model": "sklearn.linear_model.Rigde"}],
    ["sklearn.preprocessing.StandrdScaler", KFold(3), {"model": Ridge()}],
], ids=["empty", "no_model", "misspelled_model", "misspelled_transform"])
def test_incomplete_or_misspelled_recipe_is_refused_without_a_recorded_run(tmp_path: Path, pipeline: list, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("a refused recipe trained a model"))
    project = tmp_path / "workspace"
    with pytest.raises(Exception) as refusal:  # noqa: PT011 - the engine and the SDK refuse with their own types
        _run(pipeline, (x, y), project)
    assert str(refusal.value), "the refusal must say what is wrong with the recipe"
    if project.exists():
        with WorkspaceStore.open_readonly(project) as store:
            assert store.query_predictions().is_empty()
            assert store.query_chain_summaries().is_empty()


def test_a_failing_dataset_stops_the_batch_and_keeps_the_completed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data()
    fit = Ridge.fit

    def saturate(self, X, y, *args, **kwargs):
        if np.mean(y) > 25:
            raise RuntimeError("detector saturated")
        return fit(self, X, y, *args, **kwargs)

    project = tmp_path / "workspace"
    with monkeypatch.context() as scoped:
        scoped.setattr(Ridge, "fit", saturate)
        with pytest.raises(Exception, match="detector saturated"):
            _run([KFold(3), {"model": Ridge()}], [_mapping(x, y, "ok"), _mapping(x, y + 50, "saturated")], project)
    with WorkspaceStore.open_readonly(project) as store:
        records = list(store.iter_prediction_records())
    assert {row["dataset_name"] for row in records} == {"ok"}
    (final,) = [row for row in records if (row["partition"], row["fold_id"]) == ("test", "final")]
    expected = Ridge().fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-5, atol=1e-5)


def test_successive_runs_accumulate_without_changing_earlier_predictions(tmp_path: Path) -> None:
    x, y = _data()
    project = tmp_path / "workspace"
    pipeline = [KFold(3), {"model": Ridge(alpha=1.0)}]
    with _run(pipeline, (x, y, {"train": N_TRAIN}), project, name="first") as first:
        kept = {row["id"]: row for row in _rows(first)}
    with _run(pipeline, (x, y, {"train": N_TRAIN}), project, name="second") as second:
        added = {row["id"]: row for row in _rows(second)}
    assert kept.keys().isdisjoint(added)
    with WorkspaceStore.open_readonly(project) as store:
        stored = {row["prediction_id"]: row for row in store.iter_prediction_records()}
    assert stored.keys() == kept.keys() | added.keys()
    for prediction_id, row in {**kept, **added}.items():
        for field in ("sample_indices", "y_true", "y_pred"):
            np.testing.assert_array_equal(stored[prediction_id][field], row[field])
    # The same recipe on the same rows gives the same numbers in both runs.
    def values(rows):
        return {(row["partition"], row["fold_id"]): np.ravel(row["y_pred"]) for row in rows.values()}
    again = values(added)
    for key, predicted in values(kept).items():
        np.testing.assert_array_equal(again[key], predicted)
