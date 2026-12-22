"""Declared folds, tags, filters, generators, classification and tuning against direct scikit-learn fits.

Replaces 1.10.0 integration tests that checked file names, private column names or finite scores.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.optimization.optuna import stack_params
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 50, 70
TOLERANCE = 5e-6
SHUFFLE = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(TOTAL, 20)) + 4).astype(np.float32)
    return x, x[:, :4].sum(axis=1) + 0.3 * x[:, 5] ** 2 + rng.normal(scale=0.2, size=TOTAL)


def _run(steps: list[Any], x: Any, y: np.ndarray, tmp_path: Path, **options: Any) -> Any:
    return nirs4all.run(steps, (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0, **options)


def _rows(result: Any, **filters: Any) -> dict[tuple[str, str], dict[str, Any]]:
    rows = result.predictions.filter_predictions(load_arrays=True, **filters)
    scoped = {(row["partition"], str(row["fold_id"])): row for row in rows}
    assert len(scoped) == len(rows)
    return scoped


def _check(rows: dict[tuple[str, str], dict[str, Any]], model: Any, folds: Any, x: np.ndarray, y: np.ndarray, kept: np.ndarray | None = None) -> float:
    """Every fold and the REFIT equal ``model`` fitted on the declared rows. Return the pooled validation RMSE."""
    kept = np.arange(TRAIN) if kept is None else kept
    pooled: dict[int, list[float]] = {}
    for fold, (fit, validation) in enumerate(folds):
        fitted = clone(model).fit(x[fit], y[fit])
        for partition, ids in [("train", fit), ("val", validation)]:
            row = rows[partition, str(fold)]
            indices = np.asarray(row["sample_indices"])
            assert sorted(indices) == sorted(ids)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(fitted.predict(x[indices])), rtol=TOLERANCE, atol=TOLERANCE)
        for index, value in zip(indices, np.ravel(row["y_pred"]), strict=True):
            pooled.setdefault(int(index), []).append(value)
    final = rows["test", "final"]
    refit = clone(model).fit(x[kept], y[kept])
    assert sorted(rows["train", "final"]["sample_indices"]) == sorted(kept)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(refit.predict(x[final["sample_indices"]])), rtol=TOLERANCE, atol=TOLERANCE)
    measured = sorted(pooled)
    score = root_mean_squared_error(y[measured], [np.mean(pooled[index]) for index in measured])
    assert final["val_score"] == pytest.approx(score, abs=TOLERANCE)
    return score


# --- Declared folds ---------------------------------------------------------------------------------

LISTED = [(list(range(35)), list(range(35, 50))), (list(range(15, 50)), list(range(15)))]


def _records(path: Path, dump: Callable[[Any], str], folds: Any = LISTED) -> Any:
    path.write_text(dump([{"train": fit, "val": validation} for fit, validation in folds]))
    return folds


def _csv(path: Path) -> Any:
    """A column lists the training rows of one fold; its validation rows are the others."""
    path.write_text("fold_0,fold_1\n" + "".join(f"{index},{index + 25}\n" for index in range(25)))
    halves = list(range(25)), list(range(25, 50))
    return [halves, halves[::-1]]


@pytest.mark.parametrize("name, write", [
    ("folds.json", lambda path: _records(path, json.dumps)), ("folds.yaml", lambda path: _records(path, yaml.dump)), ("folds.csv", _csv),
    ("one.json", lambda path: _records(path, json.dumps, [(list(range(40)), list(range(40, 50)))])),
])
def test_fold_file_membership_drives_every_fit_and_replays(name: str, write: Any, cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    folds = write(tmp_path / name)
    model = make_pipeline(MinMaxScaler(), PLSRegression(5))
    with _run([MinMaxScaler(), {"split": str(tmp_path / name)}, PLSRegression(5)], x, y, tmp_path / "workspace") as result:
        _check(_rows(result), model, folds, x, y)
        archive = result.export(tmp_path / "model.n4a")
    (tmp_path / name).unlink()  # Prediction needs the fitted model, never the fold file.
    replay = nirs4all.predict(archive, x[TRAIN:], verbose=0)
    np.testing.assert_allclose(np.ravel(replay.y_pred), np.ravel(model.fit(x[:TRAIN], y[:TRAIN]).predict(x[TRAIN:])), rtol=TOLERANCE, atol=TOLERANCE)


def test_fold_file_written_from_public_rows_reproduces_the_splitter(cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    observed = []
    path = tmp_path / "folds.json"
    for number, split in enumerate([KFold(3, shuffle=True, random_state=42), {"split": str(path)}]):
        with _run([MinMaxScaler(), split, PLSRegression(5)], x, y, tmp_path / f"run-{number}") as result:
            rows = _rows(result)
        folds = [([int(i) for i in rows["train", str(f)]["sample_indices"]], [int(i) for i in rows["val", str(f)]["sample_indices"]]) for f in range(3)]
        _records(path, json.dumps, folds)
        observed.append({key: dict(zip(row["sample_indices"], np.ravel(row["y_pred"]), strict=True)) for key, row in rows.items()})
    assert observed[0].keys() == observed[1].keys()
    for key, points in observed[0].items():
        assert points == pytest.approx(observed[1][key], rel=1e-12)


# --- Tags and exclusions ----------------------------------------------------------------------------

def _outlying(cohort: Any) -> tuple[np.ndarray, np.ndarray, list[int]]:
    x, y = cohort
    y = y.copy()
    y[[3, 17, 44]] = [900.0, -900.0, 950.0]
    low, high = np.quantile(y[:TRAIN], [0.25, 0.75])
    outliers = np.flatnonzero((y[:TRAIN] < low - 1.5 * (high - low)) | (y[:TRAIN] > high + 1.5 * (high - low)))
    assert {3, 17, 44} <= set(outliers)
    return x, y, outliers.tolist()


def _iqr() -> roles.YOutlierFilter:
    return roles.YOutlierFilter(method="iqr", threshold=1.5)


@pytest.mark.parametrize("tag", [
    {"tag": _iqr()}, {"tag": {"y_outliers": _iqr(), "x_outliers": roles.HighLeverageFilter(method="pca", n_components=5)}},
    {"tag": [_iqr(), roles.YOutlierFilter(method="zscore")]},
], ids=["one", "named", "listed"])
def test_tagging_alone_never_removes_a_row(tag: Any, cohort: Any, tmp_path: Path) -> None:
    x, y, _ = _outlying(cohort)
    with _run([tag, MinMaxScaler(), SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        _check(_rows(result), make_pipeline(MinMaxScaler(), PLSRegression(5)), SHUFFLE.split(x[:TRAIN]), x, y)


def test_exclusion_after_a_tag_removes_the_outliers_from_every_fit(cohort: Any, tmp_path: Path) -> None:
    """The replaced tests used the ``sample_filter`` keyword, which published 1.10.0 already refused."""
    x, y, outliers = _outlying(cohort)
    with _run([{"tag": {"y_outliers": _iqr()}}, {"exclude": _iqr()}, MinMaxScaler(), SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        rows = _rows(result)
    for fold, (fit, _) in enumerate(SHUFFLE.split(x[:TRAIN])):
        used = np.setdiff1d(fit, outliers)
        assert sorted(rows["train", str(fold)]["sample_indices"]) == sorted(used)
        validation = rows["val", str(fold)]
        points = make_pipeline(MinMaxScaler(), PLSRegression(5)).fit(x[used], y[used]).predict(x[validation["sample_indices"]])
        np.testing.assert_allclose(np.ravel(validation["y_pred"]), np.ravel(points), rtol=TOLERANCE, atol=TOLERANCE)
    kept = np.setdiff1d(np.arange(TRAIN), outliers)
    final = rows["test", "final"]
    model = make_pipeline(MinMaxScaler(), PLSRegression(5)).fit(x[kept], y[kept])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(model.predict(x[final["sample_indices"]])), rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("step", [
    {"sample_filter": {"filters": [_iqr()], "mode": "any"}}, {"branch": {"by": "outlier_excluder"}},
    {"branch": {"by": "sample_partitioner"}}, {"branch": {"by": "metadata_partitioner"}},
], ids=["sample_filter", "outlier_excluder", "sample_partitioner", "metadata_partitioner"])
def test_retired_filter_and_branch_spellings_are_refused_before_any_fit(step: Any, cohort: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("a retired spelling was ignored"))
    with pytest.raises(RtError, match="unsupported_shape"):
        _run([step, SHUFFLE, Ridge()], *cohort, tmp_path)


# --- Generators, resampling and recommended preprocessing -------------------------------------------

@pytest.mark.parametrize("scalers", [[MinMaxScaler()], [StandardNormalVariate(), FirstDerivative()]], ids=["range", "or-and-range"])
def test_generated_variants_match_direct_fits(scalers: list[Any], cohort: Any, tmp_path: Path) -> None:
    """The replaced tests compared a step cache on and off. The public engine has none; direct fits are the reference."""
    x, y = cohort
    first = {"_or_": scalers} if len(scalers) > 1 else scalers[0]
    steps = [first, SHUFFLE, {"model": PLSRegression(), "_range_": [2, 8, 2], "param": "n_components"}]
    with _run(steps, x, y, tmp_path, refit=False) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        best = result.cv_best_score
    folds = list(SHUFFLE.split(x[:TRAIN]))
    variants = list(product(scalers, [2, 4, 6, 8]))
    matched: Counter[int] = Counter()
    pooled: dict[int, dict[int, list[float]]] = {}
    for fold, (fit, validation) in enumerate(folds):
        mine = [row for row in rows if str(row["fold_id"]) == str(fold)]
        assert len(mine) == len(variants)
        for row in mine:
            indices = np.asarray(row["sample_indices"])
            assert sorted(indices) == sorted(validation)
            errors = [np.abs(np.ravel(make_pipeline(clone(scaler), PLSRegression(count)).fit(x[fit], y[fit]).predict(x[indices])) - np.ravel(row["y_pred"])).max()
                      for scaler, count in variants]
            variant, = np.flatnonzero(np.asarray(errors) < 1e-5)
            matched[int(variant)] += 1
            for index, value in zip(indices, np.ravel(row["y_pred"]), strict=True):
                pooled.setdefault(int(variant), {}).setdefault(int(index), []).append(value)
    assert matched == dict.fromkeys(range(len(variants)), len(folds))
    scores = [root_mean_squared_error(y[sorted(points)], [np.mean(points[index]) for index in sorted(points)]) for points in pooled.values()]
    assert best == pytest.approx(min(scores), abs=TOLERANCE)


def test_step_cache_request_is_refused_instead_of_ignored(cohort: Any, tmp_path: Path) -> None:
    from nirs4all.config.cache_config import CacheConfig

    with pytest.raises(RtError, match="cannot honor a CacheConfig"):
        _run([SHUFFLE, Ridge()], *cohort, tmp_path, cache=CacheConfig(step_cache_enabled=True))


@pytest.mark.parametrize("n_sources", [1, 2])
@pytest.mark.parametrize("save_artifacts", [False, True])
def test_resampling_interpolates_each_source_and_writes_no_spectra_file(n_sources: int, save_artifacts: bool, tmp_path: Path) -> None:
    grid, target = np.array([1000.0, 1250.0, 1500.0, 1750.0, 2000.0]), np.array([1125.0, 1375.0, 1625.0, 1875.0])
    rng = np.random.default_rng(313)
    sources = [rng.normal(size=(24, 5)) for _ in range(n_sources)]
    y = 2 * sources[0][:, 0] - sources[0][:, 1]
    dataset = SpectroDataset("resampling")
    for partition, rows in (("train", slice(0, 18)), ("test", slice(18, 24))):
        headers = {"headers": [grid.tolist()] * n_sources, "header_unit": "cm-1"} if partition == "train" else {}
        dataset.add_samples([block[rows] for block in sources] if n_sources > 1 else sources[0][rows], {"partition": partition}, **headers)
    dataset.add_targets(y)
    with nirs4all.run([roles.Resampler(target_wavelengths=target, method="linear"), KFold(2), Ridge()], dataset, engine="dag-ml",
                      workspace_path=tmp_path, save_artifacts=save_artifacts, save_charts=False, verbose=0) as result:
        rows = _rows(result)
    x = np.hstack([np.stack([np.interp(target, grid, spectrum) for spectrum in block]) for block in sources])
    for key, fit in [*((("val", str(i)), fit) for i, (fit, _) in enumerate(KFold(2).split(x[:18]))), (("test", "final"), np.arange(18))]:
        np.testing.assert_allclose(np.ravel(rows[key]["y_pred"]), Ridge().fit(x[fit], y[fit]).predict(x[rows[key]["sample_indices"]]), atol=1e-5)
        assert rows[key]["n_features"] == x.shape[1]
    assert not list(tmp_path.rglob("*.csv"))


def test_recommended_transfer_preprocessing_is_what_the_pipeline_applies(cohort: Any, tmp_path: Path) -> None:
    from nirs4all.analysis import TransferPreprocessingSelector, get_base_preprocessings

    x, y = cohort
    base = {name: get_base_preprocessings()[name] for name in ("snv", "d1", "savgol")}
    selector = TransferPreprocessingSelector(preset="fast", preprocessings=base, n_components=4, verbose=0, n_jobs=1)
    recommended = selector.fit(x[:TRAIN], x[TRAIN:] * 1.3 + 0.5).best.name
    steps = [base[name] for name in recommended.split(">")]
    with _run([MinMaxScaler(), *steps, SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        _check(_rows(result), make_pipeline(MinMaxScaler(), *map(clone, steps), PLSRegression(5)), SHUFFLE.split(x[:TRAIN]), x, y)


@pytest.mark.xfail(raises=RtError, strict=True, reason="the recommendation names its operators and a run refuses names, also in published 1.10.0")
@pytest.mark.parametrize("options", [{}, {"top_k": 2, "use_augmentation": True}], ids=["best", "two-views"])
def test_transfer_recommendation_is_a_pipeline_step(options: dict[str, Any], cohort: Any, tmp_path: Path) -> None:
    from nirs4all.analysis import TransferPreprocessingSelector, get_base_preprocessings

    x, y = cohort
    base = {name: get_base_preprocessings()[name] for name in ("snv", "d1", "savgol")}
    results = TransferPreprocessingSelector(preset="fast", preprocessings=base, n_components=4, verbose=0, n_jobs=1).fit(x[:TRAIN], x[TRAIN:] * 1.3 + 0.5)
    chains = [make_pipeline(*(clone(base[name]) for name in ranked.name.split(">"))) for ranked in results.ranking[:options.get("top_k", 1)]]
    features = chains[0] if len(chains) == 1 else FeatureUnion([("raw", FunctionTransformer()), *((str(index), chain) for index, chain in enumerate(chains))])
    with _run([MinMaxScaler(), results.to_pipeline_spec(**options), SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        _check(_rows(result), make_pipeline(MinMaxScaler(), features, PLSRegression(5)), SHUFFLE.split(x[:TRAIN]), x, y)


# --- Classification ---------------------------------------------------------------------------------

def _forest(max_depth: int = 5) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=15, max_depth=max_depth, random_state=42)


def _views(*steps: Any) -> FeatureUnion:
    return FeatureUnion([("raw", FunctionTransformer()), *((type(step).__name__, step) for step in steps)])


@pytest.mark.parametrize("steps, model", [
    pytest.param([StandardScaler(), SHUFFLE, _forest()], make_pipeline(StandardScaler(), _forest()), id="scaled"),
    pytest.param([{"feature_augmentation": [Gaussian(), StandardNormalVariate()]}, SHUFFLE, _forest()],
                 make_pipeline(_views(Gaussian(), StandardNormalVariate()), _forest()), id="augmented-features"),
    pytest.param([{"feature_augmentation": [Gaussian(), FirstDerivative()]}, StandardScaler(), SHUFFLE, _forest()],
                 make_pipeline(_views(Gaussian(), FirstDerivative()), StandardScaler(), _forest()), id="augmented-then-scaled"),
])
def test_classifier_labels_probabilities_and_scores_match_direct_fits(steps: list[Any], model: Any, cohort: Any, tmp_path: Path) -> None:
    x, continuous = cohort
    y = np.digitize(continuous, np.quantile(continuous, [0.35, 0.7]))
    with _run(steps, x, y, tmp_path) as result:
        rows = _rows(result)
        assert result.cv_best_score == rows["val", "avg"]["val_score"]
    scopes = [(("val", str(i)), fit, ids) for i, (fit, ids) in enumerate(SHUFFLE.split(x[:TRAIN]))]
    votes: dict[int, list[int]] = {}
    for key, fit, ids in [*scopes, (("test", "final"), np.arange(TRAIN), np.arange(TRAIN, TOTAL))]:
        row = rows[key]
        indices = np.asarray(row["sample_indices"])
        assert sorted(indices) == sorted(ids)
        fitted = clone(model).fit(x[fit], y[fit])
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), fitted.predict(x[indices]))
        np.testing.assert_allclose(row["y_proba"], fitted.predict_proba(x[indices]), atol=TOLERANCE)
        assert row[f"{key[0]}_score"] == pytest.approx(balanced_accuracy_score(y[indices], fitted.predict(x[indices])), abs=1e-9)
        if key[0] == "val":
            for index, label in zip(indices, fitted.predict(x[indices]), strict=True):
                votes.setdefault(int(index), []).append(int(label))
    measured = sorted(votes)
    labels = [int(np.bincount(votes[index]).argmax()) for index in measured]
    assert rows["val", "avg"]["val_score"] == pytest.approx(balanced_accuracy_score(y[measured], labels), abs=1e-9)


def test_spxy_holds_out_its_own_rows_for_a_classifier(cohort: Any, tmp_path: Path) -> None:
    """SPXY is a deterministic hold-out: the validated classifier never sees the rows it reserves."""
    x, continuous = cohort
    y = (continuous > np.median(continuous)).astype(int)
    splitter = roles.SPXY(test_size=0.25)
    fit, held_out = next(iter(splitter.split(x[:TRAIN], y[:TRAIN])))
    assert not set(fit) & set(held_out) and len(fit) + len(held_out) == TRAIN
    with _run([splitter, _forest()], x, y, tmp_path) as result:
        rows = _rows(result)
    validation, train = rows["val", "0"], rows["train", "0"]
    assert sorted(validation["sample_indices"]) == sorted(held_out) and sorted(train["sample_indices"]) == sorted(fit)
    fitted = _forest().fit(x[fit], y[fit])
    np.testing.assert_array_equal(np.ravel(validation["y_pred"]), fitted.predict(x[validation["sample_indices"]]))


@pytest.mark.xfail(raises=RtError, strict=True, reason="a splitter after another splitter is refused by published 1.10.0 and by the current engine")
def test_folds_after_a_declared_split_are_kept(cohort: Any, tmp_path: Path) -> None:
    """The private engine of the 1.10.0 test suite trained on the last splitter. Published 1.10.0 refuses the pair."""
    x, continuous = cohort
    y = (continuous > np.median(continuous)).astype(int)
    with _run([roles.SPXY(test_size=0.25), SHUFFLE, _forest()], x, y, tmp_path) as result:
        rows = _rows(result)
    for fold, (fit, validation) in enumerate(SHUFFLE.split(x[:TRAIN])):
        row = rows["val", str(fold)]
        assert sorted(row["sample_indices"]) == sorted(validation)
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), _forest().fit(x[fit], y[fit]).predict(x[row["sample_indices"]]))


# --- Tuning -----------------------------------------------------------------------------------------

def _stack(alpha: float) -> StackingRegressor:
    return StackingRegressor([("pls", PLSRegression(3))], final_estimator=Ridge(alpha=alpha), cv=2)


TUNED: dict[str, tuple[list[Any], list[Any], dict[str, Any], list[Any]]] = {
    "grid": ([], [], {"model": PLSRegression(), "finetune_params": {"sampler": "grid", "n_trials": 6, "model_params": {"n_components": [1, 2, 3, 4, 5, 6]}}},
             [PLSRegression(count) for count in range(1, 7)]),
    "random": ([], [], {"model": PLSRegression(), "finetune_params": {
        "sampler": "random", "n_trials": 40, "seed": 3, "model_params": {"n_components": ("int", 1, 4)}}}, [PLSRegression(count) for count in range(1, 5)]),
    "augmented-features": ([{"feature_augmentation": [Gaussian(), StandardNormalVariate()]}], [_views(Gaussian(), StandardNormalVariate())],
                           {"model": PLSRegression(), "finetune_params": {"sampler": "grid", "n_trials": 5, "model_params": {"n_components": [1, 2, 3, 4, 5]}}},
                           [PLSRegression(count) for count in range(1, 6)]),
    "stack-params": ([], [], {"model": _stack(1.0), "finetune_params": {
        "sampler": "grid", "n_trials": 3, "model_params": stack_params(final_estimator_params={"alpha": [0.1, 10.0, 1000.0]})}},
        [_stack(alpha) for alpha in (0.1, 10.0, 1000.0)]),
}


@pytest.mark.optuna
@pytest.mark.parametrize("name", TUNED)
def test_tuning_selects_inside_each_training_scope(name: str, cohort: Any, tmp_path: Path) -> None:
    """Each fold and the REFIT search their own training rows on one inner hold-out, never the rows they are scored on."""
    pytest.importorskip("optuna")
    x, y = cohort
    steps, transforms, tuned, candidates = TUNED[name]
    tuned = {**tuned, "name": "Tuned", "finetune_params": {"verbose": 0, "approach": "single", **tuned["finetune_params"]}}
    models = [make_pipeline(MinMaxScaler(), *map(clone, transforms), candidate) for candidate in candidates]
    with _run([MinMaxScaler(), *steps, SHUFFLE, tuned], x, y, tmp_path) as result:
        rows = _rows(result)
        assert result.best_final["model_name"] == "Tuned"
    scopes = [(("val", str(fold)), fit, ids) for fold, (fit, ids) in enumerate(SHUFFLE.split(x[:TRAIN]))]
    for key, fit, ids in [*scopes, (("test", "final"), np.arange(TRAIN), np.arange(TRAIN, TOTAL))]:
        inner, held_out = next(ShuffleSplit(1, test_size=0.2, random_state=42).split(fit))
        errors = [root_mean_squared_error(y[fit][held_out], np.ravel(clone(model).fit(x[fit][inner], y[fit][inner]).predict(x[fit][held_out]))) for model in models]
        winner = clone(models[int(np.argmin(errors))]).fit(x[fit], y[fit])
        assert sorted(rows[key]["sample_indices"]) == sorted(ids)
        np.testing.assert_allclose(np.ravel(rows[key]["y_pred"]), np.ravel(winner.predict(x[rows[key]["sample_indices"]])), rtol=TOLERANCE, atol=TOLERANCE)
