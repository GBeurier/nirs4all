"""Models on two spectral sources: per-source preprocessing, scores, stacking and replay.

Replaces the 1.10.0 multisource integration tests, which checked that rows, names and finite scores
existed. The oracle fits each transform on one source of the training rows, then joins the columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m.roles import FirstDerivative, Gaussian
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 60, 75
TOLERANCE = 5e-6
SPLITTER = ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)
Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def _pls(n_components: int = 5) -> PLSRegression:
    return PLSRegression(n_components=n_components)


def _forest() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=10, random_state=42)


def _stacking() -> StackingRegressor:
    return StackingRegressor([("pls", _pls()), ("forest", _forest())], final_estimator=Ridge(), cv=2)


SCALE_Y = {"y_processing": MinMaxScaler()}
Case = tuple[list[Any], dict[tuple[str, str], tuple[list[list[Any]], Any]]]


def _power() -> PowerTransformer:
    return PowerTransformer()


def _quantile() -> QuantileTransformer:
    return QuantileTransformer(n_quantiles=20)


# id: (steps, {(branch, model): (views of each source, estimator)}). A view is a transform chain fitted on one source.
CASES: dict[str, Case] = {
    "one-model": ([MinMaxScaler(), SCALE_Y, SPLITTER, {"model": _pls(8), "name": "PLS_8"}], {("", "PLS_8"): ([[]], _pls(8))}),
    "three-models": ([MinMaxScaler(), SCALE_Y, SPLITTER, {"model": _pls(5), "name": "PLS_5"}, {"model": _pls(10), "name": "PLS_10"},
                      ElasticNet(alpha=0.01, random_state=42)], {
        ("", "PLS_5"): ([[]], _pls(5)), ("", "PLS_10"): ([[]], _pls(10)), ("", "ElasticNet"): ([[]], ElasticNet(alpha=0.01, random_state=42))}),
    "branches": ([MinMaxScaler(), SPLITTER, {"branch": {"power": [_power()], "quantile": [_quantile()]}}, _pls()], {
        ("power", "PLSRegression"): ([[_power()]], _pls()), ("quantile", "PLSRegression"): ([[_quantile()]], _pls())}),
    "models-in-branches": ([MinMaxScaler(), SCALE_Y, SPLITTER, {"branch": {"pls": [_power(), _pls()], "forest": [_quantile(), _forest()]}}], {
        ("pls", "PLSRegression"): ([[_power()]], _pls()), ("forest", "RandomForestRegressor"): ([[_quantile()]], _forest())}),
    "sklearn-stacking": ([MinMaxScaler(), SCALE_Y, SPLITTER, {"model": _stacking(), "name": "Stacking"}], {("", "Stacking"): ([[]], _stacking())}),
    "sklearn-stacking-in-branches": ([MinMaxScaler(), SPLITTER, {"branch": {"power": [_power()], "quantile": [_quantile()]}},
                                      {"model": _stacking(), "name": "Stacking"}], {
        ("power", "Stacking"): ([[_power()]], _stacking()), ("quantile", "Stacking"): ([[_quantile()]], _stacking())}),
    "augmented-features": ([MinMaxScaler(), SCALE_Y, {"feature_augmentation": [Gaussian(), StandardNormalVariate()]}, SPLITTER,
                            {"model": _pls(), "name": "PLS_5"}], {("", "PLS_5"): ([[], [Gaussian()], [StandardNormalVariate()]], _pls())}),
}

# Control for ROW_WISE: the explicit per-source form gives the per-source result.
CASES["by-source-spectrum-operator"] = ([SPLITTER, {"branch": {"by_source": True, "steps": [MinMaxScaler(), StandardNormalVariate()]}},
                                         {"merge": {"sources": "concat"}}, _pls()], {("", "PLSRegression"): ([[StandardNormalVariate()]], _pls())})

# A spectrum operator must never read across the boundary between two instruments.
ROW_WISE: dict[str, Case] = {
    **{type(step).__name__: ([MinMaxScaler(), SPLITTER, step, _pls()], {("", "PLSRegression"): ([[step]], _pls())})
       for step in (StandardNormalVariate(), SavitzkyGolay(), FirstDerivative(), Gaussian())},
    "branches": ([MinMaxScaler(), SPLITTER, {"branch": {"snv": [StandardNormalVariate()], "savgol": [SavitzkyGolay()]}}, _pls()], {
        ("snv", "PLSRegression"): ([[StandardNormalVariate()]], _pls()), ("savgol", "PLSRegression"): ([[SavitzkyGolay()]], _pls())}),
}

REFUSED: dict[str, Case] = {
    "scaled-target-branches": ([MinMaxScaler(), SCALE_Y, SPLITTER, {"branch": {"power": [_power()], "quantile": [_quantile()]}}, _pls()], CASES["branches"][1]),
}


@pytest.fixture(scope="module")
def cohort() -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(42)

    def spectra(rows: int, width: int) -> np.ndarray:
        return (rng.normal(size=(rows, width)).cumsum(axis=1) + 10).astype(np.float32)

    blocks = [spectra(TOTAL, 24), spectra(TOTAL, 16)]
    y = blocks[0][:, 5] - blocks[0][:, 12] + 0.5 * blocks[1][:, 3] + rng.normal(scale=0.1, size=TOTAL)
    return blocks, y, [spectra(6, 24), spectra(6, 16)]


def _dataset(blocks: list[np.ndarray], y: np.ndarray, groups: np.ndarray | None = None) -> SpectroDataset:
    dataset = SpectroDataset("two_sources")
    for partition, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, TOTAL))):
        dataset.add_samples([block[rows] for block in blocks] if len(blocks) > 1 else blocks[0][rows], {"partition": partition})
        dataset.add_targets(y[rows])
        if groups is not None:
            dataset.add_metadata(groups[rows].reshape(-1, 1), headers=["group"])
    return dataset


def _points(views: list[list[Any]], estimator: Any, blocks: list[np.ndarray], y: np.ndarray, fit: np.ndarray, future: list[np.ndarray],
            scale_y: bool) -> np.ndarray:
    chains = [make_pipeline(MinMaxScaler(), *map(clone, view)).fit(block[fit]) for block in blocks for view in views]
    sources = [index for index in range(len(blocks)) for _ in views]
    train = np.hstack([chain.transform(blocks[index][fit]) for chain, index in zip(chains, sources, strict=True)])
    query = np.hstack([chain.transform(future[index]) for chain, index in zip(chains, sources, strict=True)])
    model = TransformedTargetRegressor(clone(estimator), transformer=MinMaxScaler()) if scale_y else clone(estimator)
    return np.ravel(model.fit(train, y[fit]).predict(query))


def _check(case: Case, blocks: list[np.ndarray], y: np.ndarray, unseen: list[np.ndarray], tmp_path: Path) -> None:
    steps, expected = case
    scale_y = any(step is SCALE_Y for step in steps)
    folds, train, test = list(SPLITTER.split(np.arange(TRAIN))), np.arange(TRAIN), np.arange(TRAIN, TOTAL)
    with nirs4all.run(steps, _dataset(blocks, y), engine="dag-ml", workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        ranked = result.predictions.top(n=len(expected), rank_metric="rmse", display_metrics=["rmse"])
        final = result.best_final
    assert {(row["branch_name"] or "", row["model_name"]) for row in rows} == set(expected)
    pooled = {}
    for (branch, model), (views, estimator) in expected.items():
        mine = {(row["partition"], str(row["fold_id"])): row for row in rows if (row["branch_name"] or "", row["model_name"]) == (branch, model)}
        errors: dict[int, list[float]] = {}
        for partition, fold, fit, ids in [*(("val", str(i), *fold) for i, fold in enumerate(folds)), ("test", "final", train, test)]:
            row = mine[partition, fold]
            indices = np.asarray(row["sample_indices"])
            assert sorted(indices) == sorted(ids)
            points = _points(views, estimator, blocks, y, fit, [block[indices] for block in blocks], scale_y)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), points, rtol=TOLERANCE, atol=TOLERANCE)
            assert row[f"{partition}_score"] == pytest.approx(root_mean_squared_error(y[indices], points), abs=TOLERANCE)
            if partition == "val":
                for index, value in zip(indices, points, strict=True):
                    errors.setdefault(int(index), []).append(value)
        measured = sorted(errors)
        pooled[branch, model] = root_mean_squared_error(y[measured], [np.mean(errors[index]) for index in measured])
    winner = min(pooled, key=pooled.__getitem__)
    assert (final["branch_name"] or "", final["model_name"]) == winner
    assert final["val_score"] == pytest.approx(pooled[winner], abs=TOLERANCE)
    assert ranked and all(np.isfinite(row["rmse"]) for row in ranked)

    replay = nirs4all.predict(final, np.hstack(unseen), workspace_path=tmp_path / "workspace", trust_host_state=True, verbose=0)
    np.testing.assert_allclose(np.ravel(replay.y_pred), _points(*expected[winner], blocks, y, train, unseen, scale_y), rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("name", CASES)
def test_two_source_models_match_independent_fits_and_replay(name: str, cohort: Any, tmp_path: Path) -> None:
    _check(CASES[name], *cohort, tmp_path)


@pytest.mark.xfail(raises=AssertionError, strict=True, reason="spectrum operators read the concatenated sources instead of each source, as in published 1.10.0")
@pytest.mark.parametrize("name", ROW_WISE)
def test_spectrum_operators_process_each_source_separately(name: str, cohort: Any, tmp_path: Path) -> None:
    _check(ROW_WISE[name], *cohort, tmp_path)


@pytest.mark.xfail(raises=RtError, strict=True, reason="target processing before duplication branches that share a later model is refused by published 1.10.0 and by the current engine")
@pytest.mark.parametrize("name", REFUSED)
def test_branches_with_target_processing(name: str, cohort: Any, tmp_path: Path) -> None:
    _check(REFUSED[name], *cohort, tmp_path)


def _halves(ids: np.ndarray, groups: np.ndarray | None = None) -> Folds:
    """Two folds inside the training rows. Groups, when declared, stay whole and alternate."""
    if groups is None:
        order = np.asarray(sorted(ids, key=lambda index: f"s{index}"))
        return [(order[1::2], order[::2]), (order[::2], order[1::2])]
    return list(GroupKFold(2).split(ids, groups=groups[ids]))


def _stack(bases: list[Any], prefix: list[Any], scale_y: bool, x: np.ndarray, y: np.ndarray, fit: np.ndarray, splits: Folds, query: np.ndarray) -> np.ndarray:
    """Base predictions stay in target units; a target scaler, if any, is fitted by each model on its own rows."""

    def fitted(estimator: Any, features: np.ndarray, target: np.ndarray) -> Any:
        return (TransformedTargetRegressor(clone(estimator), transformer=MinMaxScaler()) if scale_y else clone(estimator)).fit(features, target)

    columns, future = np.empty((TOTAL, len(bases))), np.empty((len(query), len(bases)))
    for column, base in enumerate(bases):
        chain = make_pipeline(*map(clone, prefix), clone(base))
        for inner, held_out in splits:
            columns[held_out, column] = np.ravel(fitted(chain, x[inner], y[inner]).predict(x[held_out]))
        future[:, column] = np.ravel(fitted(chain, x[fit], y[fit]).predict(x[query]))
    return np.ravel(fitted(Ridge(), columns[fit], y[fit]).predict(future))


def _check_stack(models: dict[str, Any], named: bool, order: list[str] | None, prefix: list[Any], scale_y: bool, cohort: Any, tmp_path: Path) -> None:
    blocks, y, _ = cohort
    splitter = KFold(3, shuffle=True, random_state=42)
    bases = [{"model": model, "name": name} if named else model for name, model in models.items()]
    pipeline = [*prefix, *([SCALE_Y] if scale_y else []), splitter, *bases, {"model": MetaModel(Ridge(), **({"source_models": order} if order else {}))}]
    with nirs4all.run(pipeline, _dataset(blocks[:1], y), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = {(row["partition"], str(row["fold_id"])): row for row in result.predictions.filter_predictions(load_arrays=True)
                if row["result_metadata"]["dagml_projection"]["producer_node"] == "merge:stack"}
    folds, train = list(splitter.split(np.arange(TRAIN))), np.arange(TRAIN)
    kept = [models[name] for name in order or models]
    for key, fit, splits in [*((("val", str(i)), fold[0], _halves(fold[0])) for i, fold in enumerate(folds)), (("test", "final"), train, folds)]:
        indices = np.asarray(rows[key]["sample_indices"])
        points = _stack(kept, prefix, scale_y, blocks[0], y, fit, splits, indices)
        np.testing.assert_allclose(np.ravel(rows[key]["y_pred"]), points, rtol=TOLERANCE, atol=TOLERANCE)
        assert rows[key]["n_features"] == len(kept)


def _bases() -> dict[str, Any]:
    return {"PLSRegression": _pls(3), "RandomForestRegressor": _forest(), "Ridge": Ridge()}


@pytest.mark.parametrize("order", [None, ["Ridge", "PLSRegression"]], ids=["all-previous", "declared-subset"])
def test_meta_model_stacks_out_of_fold_predictions(order: list[str] | None, cohort: Any, tmp_path: Path) -> None:
    _check_stack(_bases(), False, order, [], False, cohort, tmp_path)


@pytest.mark.xfail(raises=RtError, strict=True, reason="documented MetaModel pipeline (user_guide/pipelines/stacking.md) refused by published 1.10.0 and by the current engine")
@pytest.mark.parametrize("named, order, prefix, scale_y", [
    pytest.param(False, None, [MinMaxScaler()], False, id="documented-quickstart"),
    pytest.param(False, None, [], True, id="target-processing"),
    pytest.param(True, None, [], False, id="named-bases"),
    pytest.param(True, ["PLS_7", "PLS_3"], [], False, id="named-sources"),
])
def test_documented_meta_model_pipelines(named: bool, order: list[str] | None, prefix: list[Any], scale_y: bool, cohort: Any, tmp_path: Path) -> None:
    models = {"PLS_3": _pls(3), "PLS_7": _pls(7), "Forest": _forest()} if named else _bases()
    _check_stack(models, named, order, prefix, scale_y, cohort, tmp_path)


def test_grouped_stacking_never_splits_a_group_between_fit_and_validation(cohort: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocks, y, _ = cohort
    x = blocks[0]
    groups = np.random.default_rng(8).permutation(np.repeat(np.arange(TOTAL // 5), 5)[:TOTAL])
    groups[TRAIN:] += 100
    row_of = {block.tobytes(): index for index, block in enumerate(x)}
    fitted: list[frozenset[int]] = []
    original = PLSRegression.fit
    monkeypatch.setattr(PLSRegression, "fit", lambda model, features, target, **kwargs: (
        fitted.append(frozenset(row_of[np.asarray(row, dtype=np.float32).tobytes()] for row in features)), original(model, features, target, **kwargs))[1])
    pipeline = [{"split": GroupKFold(3), "group": "group"}, _pls(), {"model": MetaModel(Ridge())}]
    with nirs4all.run(pipeline, _dataset([x], y, groups), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = {str(row["fold_id"]): row for row in result.predictions.filter_predictions(partition="val", load_arrays=True)
                if row["result_metadata"]["dagml_projection"]["producer_node"] == "merge:stack"}
        final, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    folds = list(GroupKFold(3).split(np.arange(TRAIN), groups=groups[:TRAIN]))
    everything = frozenset(range(TRAIN))
    for index, (fit, validation) in enumerate(folds):
        row = rows[str(index)]
        assert sorted(row["sample_indices"]) == sorted(validation)
        scope = frozenset(fit.tolist())
        halves = {rows for rows in fitted if rows < scope}
        assert len(halves) == 2 and scope in fitted
        first, second = (np.asarray(sorted(half)) for half in halves)
        assert not set(groups[first]) & set(groups[second]) and len(first) + len(second) == len(fit)
        columns = np.empty(TOTAL)
        for inner, held_out in [(first, second), (second, first)]:
            columns[held_out] = np.ravel(original(_pls(), x[inner], y[inner]).predict(x[held_out]))
        meta = Ridge().fit(columns[fit, None], y[fit])
        points = meta.predict(original(_pls(), x[fit], y[fit]).predict(x[row["sample_indices"]]).reshape(-1, 1))
        np.testing.assert_allclose(np.ravel(row["y_pred"]), points, rtol=TOLERANCE, atol=TOLERANCE)
    assert everything in fitted
    assert all(not set(groups[list(everything - rows)]) & set(groups[list(rows)]) or any(rows < frozenset(fit.tolist()) for fit, _ in folds) for rows in fitted)
    outer = np.empty(TOTAL)
    for fit, validation in folds:
        outer[validation] = np.ravel(original(_pls(), x[fit], y[fit]).predict(x[validation]))
    points = Ridge().fit(outer[:TRAIN, None], y[:TRAIN]).predict(original(_pls(), x[:TRAIN], y[:TRAIN]).predict(x[final["sample_indices"]]).reshape(-1, 1))
    np.testing.assert_allclose(np.ravel(final["y_pred"]), points, rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("steps", [
    pytest.param([_pls(), {"model": MetaModel(Ridge())}], id="without-cross-validation"),
    pytest.param([KFold(3), _pls(), {"model": MetaModel(Ridge(), source_models=["Missing"])}], id="unknown-source"),
])
def test_meta_model_without_valid_out_of_fold_sources_is_refused(steps: list[Any], cohort: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocks, y, _ = cohort
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("the meta-model was fitted"))
    with pytest.raises(RtError, match="unsupported_shape"):
        nirs4all.run(steps, _dataset(blocks[:1], y), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0)
