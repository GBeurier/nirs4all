"""Duplication branches: every branch is an independent model fitted in its own training scope.

Replaces the 1.10.0 branch artifact, generator, nesting, prediction and round-trip tests, which only
checked that rows and files existed. scikit-learn recomputes each branch here: fold membership, fold
fits, REFIT, scores, ranking and the prediction of unseen samples from the exported archive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

import nirs4all
from nirs4all.operators.models import MetaModel
from tests._core_reads import lines, numbers

pytestmark = pytest.mark.sklearn

TRAIN = 36
TOLERANCE = 2e-6


def _step(cls: type, **params: Any) -> dict[str, Any]:
    step: dict[str, Any] = {"class": f"{cls.__module__.rsplit('._', 1)[0]}.{cls.__name__}"}
    return {**step, "params": params} if params else step


STD, MINMAX, MAXABS, ROBUST = (_step(cls) for cls in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler))
WIDE, NARROW = _step(PCA, n_components=6), _step(PCA, n_components=3)
RIDGE = {"model": Ridge(alpha=1.0)}


def _shuffle() -> ShuffleSplit:
    return ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)


def _ridge(*transforms: Any) -> Pipeline:
    return make_pipeline(*transforms, Ridge(alpha=1.0))


# id: (splitter, steps after the splitter, [(name or name tokens, independent model)]).
SUPPORTED: dict[str, tuple[Any, list[Any], list[tuple[Any, Pipeline]]]] = {
    "listed": (_shuffle(), [{"branch": [[STD], [MINMAX]]}, RIDGE], [
        ("branch_0", _ridge(StandardScaler())), ("branch_1", _ridge(MinMaxScaler()))]),
    "listed-instances": (_shuffle(), [{"branch": [[StandardScaler()], [MinMaxScaler()]]}, RIDGE], [
        ("branch_0", _ridge(StandardScaler())), ("branch_1", _ridge(MinMaxScaler()))]),
    "named": (_shuffle(), [{"branch": {"z_standard": [STD], "a_minmax": [MINMAX]}}, RIDGE], [
        ("z_standard", _ridge(StandardScaler())), ("a_minmax", _ridge(MinMaxScaler()))]),
    "same-operator": (_shuffle(), [{"branch": [[STD], [STD]]}, RIDGE], [
        ("branch_0", _ridge(StandardScaler())), ("branch_1", _ridge(StandardScaler()))]),
    "single": (_shuffle(), [{"branch": [[STD]]}, RIDGE], [("branch_0", _ridge(StandardScaler()))]),
    "three": (_shuffle(), [{"branch": [[STD], [MINMAX], [ROBUST]]}, RIDGE], [
        ("branch_0", _ridge(StandardScaler())), ("branch_1", _ridge(MinMaxScaler())), ("branch_2", _ridge(RobustScaler()))]),
    "multi-step": (_shuffle(), [{"branch": [[STD, WIDE], [MINMAX]]}, RIDGE], [
        ("branch_0", _ridge(StandardScaler(), PCA(6))), ("branch_1", _ridge(MinMaxScaler()))]),
    "models-in-branches": (_shuffle(), [{"branch": {"ridge": [STD, RIDGE], "pls": [STD, {"model": PLSRegression(5)}]}}], [
        ("ridge", _ridge(StandardScaler())), ("pls", make_pipeline(StandardScaler(), PLSRegression(5)))]),
}

_PCA_PAIR = {"branch": [[WIDE], [NARROW]]}


def _product(first: list[Any], second: list[Any], third: list[Any] | None = None) -> list[Pipeline]:
    return [
        _ridge(*(make() for make in combination))
        for combination in [(a, b, *c) for a in first for b in second for c in ([(x,) for x in third] if third else [()])]
    ]


def _wide() -> PCA:
    return PCA(6)


def _narrow() -> PCA:
    return PCA(3)


def _best(k: int) -> Any:
    return lambda: SelectKBest(f_regression, k=k)


_SCALER_PAIR = {"_or_": [STD, MINMAX]}
_SCALER_ORACLES = [_ridge(StandardScaler()), _ridge(MinMaxScaler())]

# id: (splitter, steps after the splitter, independent model of each path).
GENERATED: dict[str, tuple[Any, list[Any], list[Pipeline]]] = {
    "generated": (_shuffle(), [{"branch": _SCALER_PAIR}, RIDGE], _SCALER_ORACLES),
    "generated-kfold": (KFold(3, shuffle=True, random_state=42), [{"branch": _SCALER_PAIR}, RIDGE], _SCALER_ORACLES),
    "generated-in-list": (_shuffle(), [{"branch": [_SCALER_PAIR]}, RIDGE], _SCALER_ORACLES),
    "explicit-and-generated": (_shuffle(), [{"branch": [[STD], {"_or_": [MINMAX, MAXABS]}]}, RIDGE], [
        _ridge(StandardScaler()), _ridge(MinMaxScaler()), _ridge(MaxAbsScaler())]),
    "generated-multi-step": (_shuffle(), [{"branch": {"_or_": [[STD, WIDE], [MINMAX]]}}, RIDGE], [
        _ridge(StandardScaler(), PCA(6)), _ridge(MinMaxScaler())]),
    "nested": (_shuffle(), [{"branch": [[STD], [MINMAX]]}, _PCA_PAIR, RIDGE],
               _product([StandardScaler, MinMaxScaler], [_wide, _narrow])),
    "nested-named": (_shuffle(), [{"branch": {"std": [STD], "mm": [MINMAX]}}, {"branch": {"pca6": [WIDE], "pca3": [NARROW]}}, RIDGE], [
        _ridge(StandardScaler(), PCA(6)), _ridge(StandardScaler(), PCA(3)),
        _ridge(MinMaxScaler(), PCA(6)), _ridge(MinMaxScaler(), PCA(3))]),
    "nested-three-levels": (_shuffle(), [
        {"branch": [[STD], [MINMAX]]}, _PCA_PAIR,
        {"branch": [[SelectKBest(f_regression, k=2)], [SelectKBest(f_regression, k=3)]]}, RIDGE,
    ], _product([StandardScaler, MinMaxScaler], [_wide, _narrow], [_best(2), _best(3)])),
    "nested-generated": (_shuffle(), [{"branch": _SCALER_PAIR}, _PCA_PAIR, RIDGE],
                         _product([StandardScaler, MinMaxScaler], [_wide, _narrow])),
    "nested-one-by-two": (_shuffle(), [{"branch": [[STD]]}, _PCA_PAIR, RIDGE], _product([StandardScaler], [_wide, _narrow])),
    "nested-two-by-one": (_shuffle(), [{"branch": [[STD], [MINMAX]]}, {"branch": [[WIDE]]}, RIDGE],
                          _product([StandardScaler, MinMaxScaler], [_wide])),
}


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(44, 12)) * np.geomspace(1, 30, 12) + 5).astype(np.float32)
    y = x[:, :5] @ np.array([1.0, -0.5, 0.7, 0.2, 0.4]) + 0.1 * rng.normal(size=len(x))
    unseen = (rng.normal(size=(7, 12)) * np.geomspace(1, 30, 12) + 5).astype(np.float32)
    return x, y, unseen


def _rmse(truth: np.ndarray, points: np.ndarray) -> float:
    return float(np.sqrt(np.mean((truth - points) ** 2)))


def _point(model: Pipeline, x: np.ndarray, y: np.ndarray, fit: np.ndarray, evaluate: np.ndarray) -> np.ndarray:
    return np.asarray(model.fit(x[fit], y[fit]).predict(x[evaluate])).ravel()


def _check_row(row: dict[str, Any], ids: np.ndarray, expected: np.ndarray, y: np.ndarray) -> None:
    indices = np.asarray(row["positions"])
    assert sorted(indices) == sorted(ids) and len(set(indices)) == len(indices)
    by_id = dict(zip(ids, expected, strict=True))
    aligned = np.array([by_id[index] for index in indices])
    np.testing.assert_array_equal(np.ravel(row["measured"]), y[indices])
    np.testing.assert_allclose(np.ravel(row["predicted"]), aligned, rtol=TOLERANCE, atol=TOLERANCE)
    assert row["score"] == pytest.approx(_rmse(y[indices], aligned), abs=TOLERANCE)


def _check_branches(steps: list[Any], splitter: Any, expected: list[tuple[Any, Pipeline]], cohort: Any,
                    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y, unseen = cohort
    train, test = np.arange(TRAIN), np.arange(TRAIN, len(x))
    folds = list(splitter.split(x[:TRAIN]))
    references, scores = [], []
    names = [name if isinstance(name, str) else f"choice{branch}" for branch, (name, _) in enumerate(expected)]
    with nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0, keep_predictions="all") as result:
        assert {row["branch"] for row in lines(result)} == set(names)
        for name, (_, model) in zip(names, expected, strict=True):
            selected = lines(result, branch=name)
            best, = result.models.filter(branch=name).top(1, by="cv.rmse")
            assert best.branch == [name]
            by_scope = {(row["partition"], str(row["fold"])): row for row in selected}
            assert len(by_scope) == len(selected)

            oof: dict[int, list[float]] = {}
            errors: list[float] = []
            for fold, (fit, validation) in enumerate(folds):
                points = _point(model, x, y, fit, validation)
                _check_row(by_scope["cv", f"fold{fold}"], validation, points, y)
                for part, ids in (("train", fit), ("test", test)):
                    _check_row(by_scope[part, f"fold{fold}"], ids, np.ravel(model.predict(x[ids])), y)
                errors += (points - y[validation]).tolist()
                for index, value in zip(validation, points, strict=True):
                    oof.setdefault(int(index), []).append(value)
            measured = np.array(sorted(oof))
            pooled = np.array([np.mean(oof[index]) for index in measured])
            _check_row(by_scope["cv", "average"], measured, pooled, y)
            # The score that chooses counts each prediction of a fold: a row that two folds predict counts twice.
            scores.append(float(np.sqrt(np.mean(np.square(errors)))))
            assert by_scope["cv", "folds"]["score"] == pytest.approx(scores[-1], abs=TOLERANCE)

            final_points = _point(model, x, y, train, test)
            references.append(np.ravel(model.predict(unseen)))
            _check_row(by_scope["test", "refit"], test, final_points, y)
            _check_row(by_scope["train", "refit"], train, np.ravel(model.predict(x[train])), y)
        winner = int(np.argmin(scores))
        assert result.best.score() == pytest.approx(min(scores), abs=TOLERANCE)
        assert result.best.branch == [names[winner]] and result.best.refitted
        archive = result.export(tmp_path / "model.n4a")

    for cls in (StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, PCA, SelectKBest, Ridge, PLSRegression):
        monkeypatch.setattr(cls, "fit", lambda *args, **kwargs: pytest.fail("prediction fitted an operator"))
    ids = [f"unseen-{index}" for index in reversed(range(len(unseen)))]
    replay = nirs4all.predict(archive, {"X": unseen[::-1], "sample_ids": ids})
    assert list(replay.sample_ids) == ids
    np.testing.assert_allclose(numbers(replay.predicted), references[winner][::-1], rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("name", SUPPORTED)
def test_each_branch_is_fitted_scored_and_replayed_independently(name, cohort, tmp_path, monkeypatch) -> None:
    splitter, steps, expected = SUPPORTED[name]
    _check_branches(steps, splitter, expected, cohort, tmp_path, monkeypatch)


def _pooled_error(model: Pipeline, splitter: Any, x: np.ndarray, y: np.ndarray) -> float:
    errors = [_point(model, x, y, fit, validation) - y[validation] for fit, validation in splitter.split(x[:TRAIN])]
    return float(np.sqrt(np.mean(np.square(np.concatenate(errors)))))


@pytest.mark.parametrize("name", GENERATED)
def test_generated_and_consecutive_branches_give_one_model_for_each_path(name, cohort, tmp_path) -> None:
    x, y, _ = cohort
    splitter, steps, models = GENERATED[name]
    with nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = lines(result, partition="cv", fold="folds")
    expected = sorted(_pooled_error(model, splitter, x, y) for model in models)
    # A path that several choices share has one row for each choice.
    found = np.unique(np.round([row["score"] for row in rows], 7))
    np.testing.assert_allclose(found, expected, rtol=TOLERANCE, atol=TOLERANCE)


def test_generated_branch_count_keeps_that_many_distinct_alternatives(cohort, tmp_path) -> None:
    x, y, _ = cohort
    splitter = _shuffle()
    errors = [_pooled_error(_ridge(cls()), splitter, x, y) for cls in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler)]
    pipeline = [splitter, {"branch": {"_or_": [STD, MINMAX, MAXABS, ROBUST], "count": 2}}, RIDGE]
    with nirs4all.run(pipeline, (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = lines(result, partition="cv", fold="folds")
    assert len({int(np.argmin(np.abs(np.subtract(errors, row["score"])))) for row in rows}) == len(rows) == 2


def test_a_named_stack_replays_from_its_archive(cohort: Any, tmp_path: Path, monkeypatch: Any) -> None:
    """The last model reads named bases and their meta models, and predicts the same values cold, whatever the batch size.

    Each of them has a row for the test samples. The file of the run holds them all, and the row names the one that answers."""
    x, y, _ = cohort
    selection = [{"branch": index, "select": "best", "metric": "rmse"} for index in range(2)]
    meta = {"name": "Meta", "model": MetaModel(Ridge(alpha=1.0))}
    steps = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": {"latent": [StandardScaler(), {"concat_transform": [PCA(2), SelectKBest(f_regression, k=2)]}, {"name": "PLS", "model": PLSRegression(2)}, meta],
                    "ridge": [MinMaxScaler(), {"name": "Base", "model": Ridge(alpha=0.5)}, meta]}},
        {"merge": {"predictions": selection}},
        {"model": Ridge(alpha=0.1), "name": "Last"},
    ]
    with nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = lines(result, partition="test", fold="refit")
        last = next(row for row in rows if row["name"] == "Last")
        files = [(row, row["model"].export(tmp_path / f"{index}.n4a")) for index, row in enumerate(rows)]
    assert {(row["branch"], row["name"]) for row in rows} == {
        ("latent", "PLS"), ("latent", "Meta"), ("ridge", "Base"), ("ridge", "Meta"), (None, "Last")}
    for model in (PLSRegression, PCA, SelectKBest, Ridge, StandardScaler, MinMaxScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **kwargs: pytest.fail("a replay must not fit"))
    for row, archive in files:
        spectra, expected = x[row["positions"]], np.ravel(row["predicted"])
        for batch in (slice(None), slice(0, 1), slice(1, None), slice(None, None, -1)) if row is last else (slice(None),):
            np.testing.assert_allclose(numbers(nirs4all.predict(archive, spectra[batch]).predicted), expected[batch], rtol=1e-6)


def test_a_base_model_answers_alone_and_after_a_training_on_other_rows(cohort: Any, tmp_path: Path) -> None:
    x, y, _ = cohort
    labels = np.where(y > np.median(y), "high", "low")
    models = {"A": (StandardScaler(), LogisticRegression()), "B": (MinMaxScaler(), KNeighborsClassifier(5))}
    branches = {name: [scaler, {"name": name, "model": model}] for name, (scaler, model) in models.items()}
    steps = [KFold(3), {"branch": branches}, {"merge": "predictions"}, {"model": LogisticRegression(), "name": "Last"}]
    with nirs4all.run(steps, (x[:TRAIN], labels[:TRAIN]), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = lines(result, fold="refit")
        files = {row["name"]: row["model"].export(tmp_path / f"{row['name']}.n4a") for row in rows}
    assert files.keys() == {"A", "B", "Last"}
    for name, chain in models.items():
        for file, first in ((nirs4all.load_model(files[name]), 0), (nirs4all.retrain(files[name], (x[10:], labels[10:])).best, 10)):
            alone = make_pipeline(*chain).fit(x[first:TRAIN if first == 0 else None], labels[first:TRAIN if first == 0 else None])
            answer = nirs4all.predict(file, x)
            np.testing.assert_array_equal(numbers(answer.predicted), alone.predict(x))
            assert file.name == name


# id: (steps, base models, whether the last model also reads the scaled spectra). Two models of "homonyms" share a name.
_LAST = {"model": Ridge(alpha=0.1), "name": "Last"}
STACKS: dict[str, tuple[list[Any], list[Any], bool]] = {
    "original-features": ([StandardScaler(), {"branch": {"z": [MinMaxScaler(), {"model": Ridge(alpha=0.5)}], "a": [{"model": Ridge(alpha=20.0)}]}},
                           {"merge": {"predictions": [0, 1], "include_original": True}}, _LAST],
                          [make_pipeline(StandardScaler(), MinMaxScaler(), Ridge(alpha=0.5)), make_pipeline(StandardScaler(), Ridge(alpha=20.0))], True),
    "homonyms": ([StandardScaler(), {"branch": {
        "z": [{"concat_transform": [PCA(2), PCA(1)]}, {"model": Ridge(alpha=0.5), "name": "Base"}],
        "a": [{"model": Ridge(alpha=2.0), "name": "Same"}, {"model": Ridge(alpha=200.0), "name": "Same"}]}}, {"merge": "predictions"}, _LAST],
        [make_pipeline(StandardScaler(), make_union(PCA(2), PCA(1)), Ridge(alpha=0.5)), *(make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in (2.0, 200.0))], False),
    "scaled-target": ([{"y_processing": StandardScaler()}, {"branch": [[{"model": Ridge(alpha=0.5)}], [{"model": Ridge(alpha=20.0)}]]}, {"merge": "predictions"}, _LAST],
                      [Ridge(alpha=0.5), Ridge(alpha=20.0)], False),
    "sequential": ([MinMaxScaler(), {"model": PLSRegression(3), "name": "Base"}, {"model": MetaModel(Ridge(alpha=0.1)), "name": "Last"}],
                   [make_pipeline(MinMaxScaler(), PLSRegression(3))], False),
}
