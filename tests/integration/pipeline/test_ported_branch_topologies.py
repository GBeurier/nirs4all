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
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

import nirs4all
from nirs4all.data.predictions import Predictions
from nirs4all.operators.models import MetaModel
from nirs4all.pipeline.dagml.rt import RtError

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


def _product(first: list[Any], second: list[Any], third: list[Any] | None = None) -> list[tuple[Any, Pipeline]]:
    return [
        (None, _ridge(*(make() for make in combination)))
        for combination in [(a, b, *c) for a in first for b in second for c in ([(x,) for x in third] if third else [()])]
    ]


def _wide() -> PCA:
    return PCA(6)


def _narrow() -> PCA:
    return PCA(3)


def _best(k: int) -> Any:
    return lambda: SelectKBest(f_regression, k=k)


_SCALER_PAIR = {"_or_": [STD, MINMAX]}
_SCALER_ORACLES = [(("StandardScaler",), _ridge(StandardScaler())), (("MinMaxScaler",), _ridge(MinMaxScaler()))]

# Documented in user_guide/pipelines/branching.md and run by the private engine of the 1.10.0 test suite.
# Published 1.10.0 refused them before any fit, and so does the current engine. The oracle is ready for the day the topology is accepted.
REFUSED: dict[str, tuple[Any, list[Any], list[tuple[Any, Pipeline]]]] = {
    "generated": (_shuffle(), [{"branch": _SCALER_PAIR}, RIDGE], _SCALER_ORACLES),
    "generated-kfold": (KFold(3, shuffle=True, random_state=42), [{"branch": _SCALER_PAIR}, RIDGE], _SCALER_ORACLES),
    "generated-in-list": (_shuffle(), [{"branch": [_SCALER_PAIR]}, RIDGE], _SCALER_ORACLES),
    "explicit-and-generated": (_shuffle(), [{"branch": [[STD], {"_or_": [MINMAX, MAXABS]}]}, RIDGE], [
        (None, _ridge(StandardScaler())), (None, _ridge(MinMaxScaler())), (None, _ridge(MaxAbsScaler()))]),
    "generated-multi-step": (_shuffle(), [{"branch": {"_or_": [[STD, WIDE], [MINMAX]]}}, RIDGE], [
        (None, _ridge(StandardScaler(), PCA(6))), (None, _ridge(MinMaxScaler()))]),
    "nested": (_shuffle(), [{"branch": [[STD], [MINMAX]]}, _PCA_PAIR, RIDGE],
               _product([StandardScaler, MinMaxScaler], [_wide, _narrow])),
    "nested-named": (_shuffle(), [{"branch": {"std": [STD], "mm": [MINMAX]}}, {"branch": {"pca6": [WIDE], "pca3": [NARROW]}}, RIDGE], [
        (("std", "pca6"), _ridge(StandardScaler(), PCA(6))), (("std", "pca3"), _ridge(StandardScaler(), PCA(3))),
        (("mm", "pca6"), _ridge(MinMaxScaler(), PCA(6))), (("mm", "pca3"), _ridge(MinMaxScaler(), PCA(3)))]),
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
    indices = np.asarray(row["sample_indices"])
    assert sorted(indices) == sorted(ids) and len(set(indices)) == len(indices)
    by_id = dict(zip(ids, expected, strict=True))
    aligned = np.array([by_id[index] for index in indices])
    np.testing.assert_array_equal(np.ravel(row["y_true"]), y[indices])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), aligned, rtol=TOLERANCE, atol=TOLERANCE)
    assert row[f"{row['partition']}_score"] == pytest.approx(_rmse(y[indices], aligned), abs=TOLERANCE)


def _check_branches(steps: list[Any], splitter: Any, expected: list[tuple[Any, Pipeline]], cohort: Any,
                    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y, unseen = cohort
    train, test = np.arange(TRAIN), np.arange(TRAIN, len(x))
    folds = list(splitter.split(x[:TRAIN]))
    chains, references, scores = [], [], []
    with nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0) as result:
        rows = result.predictions.to_dicts()
        names = {row["branch_id"]: row["branch_name"] for row in rows}
        assert list(names) == list(range(len(expected)))
        assert len(set(names.values())) == len(expected)
        assert set(result.predictions.get_unique_values("branch_name")) == set(names.values())
        for branch, (name, model) in enumerate(expected):
            if isinstance(name, str):
                assert names[branch] == name
            elif name is not None:
                assert all(token in names[branch] for token in name)
            selected = result.predictions.filter_predictions(branch_id=branch, load_arrays=True)
            assert {row["id"] for row in selected} == {row["id"] for row in rows if row["branch_id"] == branch}
            assert {row["id"] for row in result.predictions.filter_predictions(branch_name=names[branch])} == {row["id"] for row in selected}
            best, = result.predictions.top(n=1, rank_metric="rmse", branch_id=branch)
            assert best["branch_id"] == branch
            by_scope = {(row["partition"], str(row["fold_id"])): row for row in selected}
            assert len(by_scope) == len(selected)

            oof: dict[int, list[float]] = {}
            for fold, (fit, validation) in enumerate(folds):
                points = _point(model, x, y, fit, validation)
                _check_row(by_scope["val", str(fold)], validation, points, y)
                _check_row(by_scope["train", str(fold)], fit, np.ravel(model.predict(x[fit])), y)
                _check_row(by_scope["test", str(fold)], test, np.ravel(model.predict(x[test])), y)
                for index, value in zip(validation, points, strict=True):
                    oof.setdefault(int(index), []).append(value)
            measured = np.array(sorted(oof))
            pooled = np.array([np.mean(oof[index]) for index in measured])
            _check_row(by_scope["val", "avg"], measured, pooled, y)
            scores.append(_rmse(y[measured], pooled))

            _check_row(by_scope["test", "final"], test, _point(model, x, y, train, test), y)
            _check_row(by_scope["train", "final"], train, np.ravel(model.predict(x[train])), y)
            assert by_scope["test", "final"]["n_features"] == model[-1].n_features_in_
            references.append(np.ravel(model.predict(unseen)))
            chains.append(by_scope["test", "final"]["chain_id"])
        winner = int(np.argmin(scores))
        # Branches with their own models are separate experiments; the others share one selected REFIT.
        replayed = range(len(expected)) if "branch" in steps[-1] else [winner]
        archives = {branch: result.export(tmp_path / f"branch-{branch}.n4a", chain_id=chains[branch]) for branch in replayed}
        assert result.cv_best_score == pytest.approx(min(scores), abs=TOLERANCE)
        assert result.cv_best["branch_id"] == result.best_final["branch_id"] == winner
        selected_final = result.best_final

    for cls in (StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, PCA, SelectKBest, Ridge, PLSRegression):
        monkeypatch.setattr(cls, "fit", lambda *args, **kwargs: pytest.fail("prediction fitted an operator"))
    ids = [f"unseen-{index}" for index in reversed(range(len(unseen)))]
    for branch, archive in archives.items():
        replay = nirs4all.predict(archive, {"X": unseen[::-1], "sample_ids": ids}, verbose=0)
        assert replay.sample_ids == ids
        np.testing.assert_allclose(np.ravel(replay.y_pred), references[branch][::-1], rtol=TOLERANCE, atol=TOLERANCE)
    reopened = nirs4all.predict(selected_final, unseen, workspace_path=tmp_path / "workspace", trust_host_state=True, verbose=0)
    np.testing.assert_allclose(np.ravel(reopened.y_pred), references[winner], rtol=TOLERANCE, atol=TOLERANCE)
    with pytest.raises(ValueError, match="no retained workspace REFIT"):
        nirs4all.predict({**selected_final, "chain_id": "unknown-branch"}, unseen, workspace_path=tmp_path / "workspace",
                         trust_host_state=True, verbose=0)


@pytest.mark.parametrize("name", SUPPORTED)
def test_each_branch_is_fitted_scored_and_replayed_independently(name, cohort, tmp_path, monkeypatch) -> None:
    splitter, steps, expected = SUPPORTED[name]
    _check_branches(steps, splitter, expected, cohort, tmp_path, monkeypatch)


@pytest.mark.parametrize("name", ["listed", "named", "three", "multi-step"])
def test_every_refitted_branch_can_predict_unseen_samples(name, cohort, tmp_path) -> None:
    x, y, unseen = cohort
    splitter, steps, expected = SUPPORTED[name]
    with nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0) as result:
        for row in result.predictions.filter_predictions(partition="test", fold_id="final"):
            archive = result.export(tmp_path / f"{row['branch_id']}.n4a", chain_id=row["chain_id"])
            reference = expected[row["branch_id"]][1].fit(x[:TRAIN], y[:TRAIN]).predict(unseen)
            replay = nirs4all.predict(archive, unseen, verbose=0)
            np.testing.assert_allclose(np.ravel(replay.y_pred), np.ravel(reference), rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.xfail(raises=(RtError, ValueError), strict=True, reason="generated and consecutive duplication branches are refused by published 1.10.0 and by the current engine")
@pytest.mark.parametrize("name", REFUSED)
def test_generated_and_consecutive_branches_expand_to_independent_models(name, cohort, tmp_path, monkeypatch) -> None:
    splitter, steps, expected = REFUSED[name]
    _check_branches(steps, splitter, expected, cohort, tmp_path, monkeypatch)


@pytest.mark.xfail(raises=(RtError, ValueError), strict=True, reason="generated duplication branches are refused by published 1.10.0 and by the current engine")
def test_generated_branch_count_keeps_that_many_distinct_alternatives(cohort, tmp_path) -> None:
    x, y, _ = cohort
    oracles = {cls.__name__: _ridge(cls()) for cls in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler)}
    pipeline = [_shuffle(), {"branch": {"_or_": [STD, MINMAX, MAXABS, ROBUST], "count": 2}}, RIDGE]
    with nirs4all.run(pipeline, (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    matches = [
        name for row in finals for name, model in oracles.items()
        if np.allclose(np.ravel(row["y_pred"]), _point(model, x, y, np.arange(TRAIN), np.asarray(row["sample_indices"])), atol=TOLERANCE)
    ]
    assert len(finals) == len(set(matches)) == 2


@pytest.mark.parametrize("name", REFUSED)
def test_refused_branch_topologies_never_fit_a_partial_pipeline(name, cohort, tmp_path, monkeypatch) -> None:
    """A refusal is safe only when no simplified topology was trained or published."""
    x, y, _ = cohort
    splitter, steps, _ = REFUSED[name]
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("a refused topology was trained"))
    with pytest.raises((RtError, ValueError)):
        nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0)


def test_every_final_model_of_a_named_stack_replays_from_its_archive(cohort: Any, tmp_path: Path, monkeypatch: Any) -> None:
    """Named bases, their meta models and the last model predict the same values cold, whatever the batch size."""
    x, y, _ = cohort
    selection = [{"branch": index, "select": "best", "metric": "rmse"} for index in range(2)]
    steps = [
        KFold(3, shuffle=True, random_state=42),
        {"branch": {"latent": [StandardScaler(), {"concat_transform": [PCA(2), SelectKBest(f_regression, k=2)]}, {"name": "PLS", "model": PLSRegression(2)}],
                    "ridge": [MinMaxScaler(), {"name": "Base", "model": Ridge(alpha=0.5)}]}},
        {"name": "Meta", "model": MetaModel(Ridge(alpha=1.0))},
        {"merge": {"predictions": selection, "output_as": "features"}},
        {"model": Ridge(alpha=0.1), "name": "Last"},
    ]
    with nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        archives = [result.export(tmp_path / f"{index}.n4a", source=row) for index, row in enumerate(rows)]
    assert {(row["branch_name"], row["model_name"]) for row in rows} == {
        ("latent", "PLS"), ("latent", "Meta"), ("ridge", "Base"), ("ridge", "Meta"), (None, "Last")}
    for model in (PLSRegression, PCA, SelectKBest, Ridge, StandardScaler, MinMaxScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **kwargs: pytest.fail("a replay must not fit"))
    for row, archive in zip(rows, archives, strict=True):
        spectra, expected = x[row["sample_indices"]], np.ravel(row["y_pred"])
        for batch in (slice(None), slice(0, 1), slice(1, None), slice(None, None, -1)):
            np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, spectra[batch]).y_pred), expected[batch], rtol=1e-6)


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


@pytest.mark.parametrize("name", STACKS)
def test_a_stack_read_back_from_its_workspace_equals_scikit_learn(name: str, cohort: Any, tmp_path: Path, monkeypatch: Any) -> None:
    """The final stack learns from out-of-fold columns; after the run is closed, its stored copy predicts new rows without a fit."""
    x, y, _ = cohort
    steps, bases, original = STACKS[name]
    splitter, project = KFold(3, shuffle=True, random_state=42), tmp_path / "workspace"
    shifted = x.copy()
    shifted[TRAIN:] += 5  # A step fitted on the test rows would change every prediction.
    nirs4all.run([splitter, *steps], (shifted, y, {"train": TRAIN}), workspace_path=project, save_charts=False, verbose=0).close()

    fit, query = np.arange(TRAIN), np.arange(TRAIN, len(x))
    columns = np.column_stack([cross_val_predict(base, shifted[fit], y[fit], cv=splitter) for base in bases])
    future = np.column_stack([base.fit(shifted[fit], y[fit]).predict(shifted[query]) for base in bases])
    if original:
        scaler = StandardScaler().fit(shifted[fit])
        columns, future = np.hstack([scaler.transform(shifted[fit]), columns]), np.hstack([scaler.transform(shifted[query]), future])
    expected = Ridge(alpha=0.1).fit(columns, y[fit]).predict(future)  # Always in the units of the target.

    (row,) = [row for row in Predictions.from_workspace(project).filter_predictions(partition="test", fold_id="final", load_arrays=True) if row["model_name"] == "Last"]
    np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[np.asarray(row["sample_indices"]) - TRAIN], rtol=2e-5, atol=2e-5)
    for model in (Ridge, PLSRegression, PCA, StandardScaler, MinMaxScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **kwargs: pytest.fail("a replay must not fit"))
    for batch in (slice(None, None, -1), slice(0, 1)):
        replay = nirs4all.predict(data=shifted[query][batch], chain_id=row["chain_id"], workspace_path=project, trust_host_state=True, verbose=0)
        np.testing.assert_allclose(np.ravel(replay.y_pred), expected[batch], rtol=2e-5, atol=2e-5)
