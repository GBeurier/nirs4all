"""Separation branches: one model per source or per metadata group, with and without generators.

Replaces the 1.10.0 separation-generator tests, which counted expanded configurations and checked that
some prediction existed. Each variant of each branch is recomputed with scikit-learn on its own rows.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 64, 80
TOLERANCE = 2e-6
SPLITTER = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)
SOURCES = {"merge": {"sources": "concat"}}
SCALERS = {"_or_": [StandardScaler(), Normalizer()]}
Options = list[tuple[Any, ...]]


def _components(*values: int) -> dict[str, Any]:
    return {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": {"_or_": list(values)}}}}


FIXED: Options = [(StandardScaler(), PLSRegression(5))]
SCALED: Options = [(StandardScaler(), PLSRegression(5)), (Normalizer(), PLSRegression(5))]

# id: (branch steps, merge steps, independent alternatives of each source).
SUPPORTED: dict[str, tuple[Any, list[Any], tuple[Options, Options]]] = {
    "fixed": ({"source_0": [StandardScaler(), PLSRegression(5)], "source_1": [Normalizer(), PLSRegression(3)]}, [SOURCES],
              (FIXED, [(Normalizer(), PLSRegression(3))])),
    "or": ({"source_0": [SCALERS, PLSRegression(5)], "source_1": [StandardScaler(), PLSRegression(5)]}, [SOURCES], (SCALED, FIXED)),
    "or-in-both": ({"source_0": [SCALERS, PLSRegression(5)], "source_1": [SCALERS, PLSRegression(5)]}, [SOURCES], (SCALED, SCALED)),
}

_CARTESIAN = {"_cartesian_": [SCALERS, {"_or_": [None, PCA(6)]}]}
REFUSED: dict[str, tuple[Any, list[Any], tuple[Options, Options]]] = {
    "without-merge": (SUPPORTED["fixed"][0], [], SUPPORTED["fixed"][2]),
    "shared-steps": ([StandardScaler(), PLSRegression(5)], [SOURCES], (FIXED, FIXED)),
    "shared-or": ([SCALERS, PLSRegression(5)], [SOURCES], (SCALED, SCALED)),
    "cartesian": ({"source_0": [_CARTESIAN, PLSRegression(5)], "source_1": [StandardScaler(), PLSRegression(5)]}, [SOURCES],
                  ([(*scaler, *rest) for scaler in ((StandardScaler(),), (Normalizer(),)) for rest in ((PLSRegression(5),), (PCA(6), PLSRegression(5)))], FIXED)),
    "chain": ({"source_0": [{"_chain_": [StandardScaler(), Normalizer()]}, PLSRegression(5)], "source_1": [StandardScaler(), PLSRegression(5)]},
              [SOURCES], (SCALED, FIXED)),
}
PARAMETERS = ({"source_0": [StandardScaler(), _components(3, 5, 7)], "source_1": [StandardScaler(), PLSRegression(5)]}, [SOURCES],
              ([(StandardScaler(), PLSRegression(count)) for count in (3, 5, 7)], FIXED))


@pytest.fixture(scope="module")
def sources() -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(42)
    blocks = [(rng.normal(size=(TOTAL, width)) * np.geomspace(1, 5, width) + 4).astype(np.float32) for width in (14, 9)]
    return blocks, blocks[0][:, :5].sum(axis=1) + 0.5 * blocks[1][:, 0] + rng.normal(scale=0.1, size=TOTAL)


@pytest.fixture(scope="module")
def sites() -> np.ndarray:
    return np.where(np.random.default_rng(3).permutation(TOTAL) % 2, "site_A", "site_B")


def _dataset(blocks: list[np.ndarray], y: np.ndarray, sites: np.ndarray | None = None) -> SpectroDataset:
    dataset = SpectroDataset("separation")
    for partition, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, TOTAL))):
        dataset.add_samples([block[rows] for block in blocks] if len(blocks) > 1 else blocks[0][rows], {"partition": partition})
        dataset.add_targets(y[rows])
        if sites is not None:
            dataset.add_metadata(sites[rows].reshape(-1, 1), headers=["site"])
    return dataset


def _run(pipeline: list[Any], dataset: SpectroDataset, tmp_path: Path, best: float | None = None, **options: Any) -> list[dict[str, Any]]:
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0, **options) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        lowest = min(row["val_score"] for row in rows if row["fold_id"] == "avg" and row["partition"] == "val")
        best = lowest if best is None else best
        assert result.cv_best_score == pytest.approx(best, abs=TOLERANCE)
        assert result.best_final["fold_id"] == "final" and result.best_final["val_score"] == pytest.approx(best, abs=TOLERANCE)
    return rows


def _points(option: tuple[Any, ...], x: np.ndarray, y: np.ndarray, fit: np.ndarray, ids: np.ndarray) -> np.ndarray:
    model = TransformedTargetRegressor(make_pipeline(*option), transformer=MinMaxScaler())
    return np.ravel(model.fit(x[fit], y[fit]).predict(x[ids]))


def _check_sources(case: tuple[Any, list[Any], tuple[Options, Options]], sources: Any, tmp_path: Path) -> None:
    blocks, y = sources
    steps, merge, options = case
    pipeline = [{"y_processing": MinMaxScaler()}, SPLITTER, {"branch": {"by_source": True, "steps": steps}}, *merge]
    rows = _run(pipeline, _dataset(blocks, y), tmp_path, save_artifacts=False)
    folds = list(SPLITTER.split(np.arange(TRAIN)))
    everything = np.arange(TRAIN)
    variants = {row["result_metadata"]["dagml_projection"]["variant_id"] for row in rows}
    matched, final = {}, set()
    for variant, source in product(variants, range(2)):
        mine = {(row["partition"], str(row["fold_id"])): row for row in rows
                if row["branch_id"] == source and row["result_metadata"]["dagml_projection"]["variant_id"] == variant}
        scopes = [(("val", str(fold)), fit, validation) for fold, (fit, validation) in enumerate(folds)]
        if ("test", "final") in mine:
            scopes.append((("test", "final"), everything, np.arange(TRAIN, TOTAL)))
            final.add(variant)

        def same(option: tuple[Any, ...], mine: dict[Any, Any] = mine, scopes: list[Any] = scopes, block: np.ndarray = blocks[source]) -> bool:
            for key, fit, ids in scopes:
                row = mine[key]
                indices = np.asarray(row["sample_indices"])
                assert sorted(indices) == sorted(ids)
                np.testing.assert_allclose(np.ravel(row["y_true"]), y[indices], rtol=1e-12)
                points = _points(option, block, y, fit, indices)
                if not np.allclose(np.ravel(row["y_pred"]), points, rtol=TOLERANCE, atol=TOLERANCE):
                    return False
                assert row[f"{key[0]}_score"] == pytest.approx(root_mean_squared_error(y[indices], points), abs=TOLERANCE)
            return True

        matched[variant, source], = [index for index, option in enumerate(options[source]) if same(option)]
    combinations = [(matched[variant, 0], matched[variant, 1]) for variant in variants]
    assert sorted(combinations) == list(product(*(range(len(alternatives)) for alternatives in options)))
    assert len(final) == 1, "one jointly selected variant is refitted for every source"


@pytest.mark.parametrize("name", SUPPORTED)
def test_each_source_fits_every_generated_alternative_on_its_own_block(name, sources, tmp_path) -> None:
    _check_sources(SUPPORTED[name], sources, tmp_path)


@pytest.mark.parametrize("name", REFUSED)
def test_refused_by_source_forms_match_independent_fits(name, sources, tmp_path) -> None:
    _check_sources(REFUSED[name], sources, tmp_path)


def test_by_source_model_parameter_generator(sources, tmp_path) -> None:
    _check_sources(PARAMETERS, sources, tmp_path)


def _group_points(scalers: list[Any], sources: Any, sites: np.ndarray) -> tuple[dict[Any, Any], dict[Any, dict[int, float]], tuple[int, ...]]:
    """Predictions of each (site, scaler, scope), and the scaler with the lowest validation error of each site."""
    blocks, y = sources
    x, names = blocks[0], np.unique(sites)
    scopes = {("val", str(fold)): scope for fold, scope in enumerate(SPLITTER.split(np.arange(TRAIN)))}
    scopes["test", "final"] = np.arange(TRAIN), np.arange(TRAIN, TOTAL)
    points: dict[Any, dict[int, float]] = {}
    for site, (index, scaler), (scope, (fit, ids)) in product(names, enumerate(scalers), scopes.items()):
        train, evaluate = fit[sites[fit] == site], ids[sites[ids] == site]
        points[site, index, scope] = dict(zip(evaluate, make_pipeline(scaler, Ridge()).fit(x[train], y[train]).predict(x[evaluate]), strict=True))

    def error(site: Any, index: int) -> float:
        return float(np.mean([(value - y[row]) ** 2 for scope in scopes if scope[0] == "val" for row, value in points[site, index, scope].items()]))

    return scopes, points, tuple(min(range(len(scalers)), key=lambda index: error(site, index)) for site in names)


def _check_groups(scalers: list[Any], pipeline: list[Any], sources: Any, sites: np.ndarray, tmp_path: Path) -> None:
    """Each site has its own choice of scaler, and the final fit keeps the choice with the lowest validation error of each site."""
    blocks, y = sources
    names = np.unique(sites)
    scopes, points, best = _group_points(scalers, sources, sites)
    # The score of the run covers the rows of all sites. A row that two folds validate has the mean of its predictions.
    repeated: dict[int, list[float]] = {}
    for (site, index, scope), values in points.items():
        if scope[0] == "val" and index == best[list(names).index(site)]:
            for row, value in values.items():
                repeated.setdefault(row, []).append(value)
    score = root_mean_squared_error(y[list(repeated)], [np.mean(values) for values in repeated.values()])
    rows = _run(pipeline, _dataset([blocks[0]], y, sites), tmp_path, score)
    for scope, (_, ids) in scopes.items():
        observed: dict[Any, dict[int, float]] = {}
        for row in rows:
            if (row["partition"], str(row["fold_id"])) == scope:
                key = row["result_metadata"]["dagml_projection"]["variant_id"]
                observed.setdefault(key, {}).update(zip(row["sample_indices"], np.ravel(row["y_pred"]), strict=True))
        found = []
        for values in observed.values():
            assert sorted(values) == sorted(ids)
            found += [choice for choice in product(range(len(scalers)), repeat=len(names)) if all(
                np.isclose(values[row], value, rtol=TOLERANCE, atol=TOLERANCE)
                for site, index in zip(names, choice, strict=True) for row, value in points[site, index, scope].items())]
        assert sorted(found) == ([best] if scope[0] == "test" else list(product(range(len(scalers)), repeat=len(names))))


def _by_site(*steps: Any) -> dict[str, Any]:
    return {"branch": {"by_metadata": "site", "steps": list(steps)}}


def test_each_metadata_group_is_fitted_on_its_own_training_rows(sources, sites, tmp_path) -> None:
    _check_groups([StandardScaler()], [SPLITTER, _by_site(StandardScaler(), Ridge()), {"merge": "concat"}], sources, sites, tmp_path)


def test_each_metadata_group_keeps_its_scores_without_a_merge(sources, sites, tmp_path) -> None:
    _check_groups([StandardScaler()], [SPLITTER, _by_site(StandardScaler(), Ridge())], sources, sites, tmp_path)


def test_each_metadata_group_chooses_its_own_operator(sources, sites, tmp_path) -> None:
    _check_groups([StandardScaler(), Normalizer()], [SPLITTER, _by_site(SCALERS, Ridge())], sources, sites, tmp_path)


@pytest.mark.filterwarnings("ignore:The branch has choices")
def test_generated_metadata_groups_with_a_join_keep_the_selected_models(sources, sites, tmp_path) -> None:
    blocks, y = sources
    pipeline = [SPLITTER, _by_site(SCALERS, Ridge()), {"merge": "concat"}]
    with nirs4all.run(pipeline, _dataset([blocks[0]], y, sites), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "groups.n4a")
    replay = np.ravel(nirs4all.predict(archive, _dataset([blocks[0]], y, sites)).y_pred)
    _, points, best = _group_points([StandardScaler(), Normalizer()], sources, sites)
    expected = {row: value for site, index in zip(np.unique(sites), best, strict=True) for row, value in points[site, index, ("test", "final")].items()}
    np.testing.assert_allclose(replay[-len(expected):], [expected[row] for row in sorted(expected)], rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.filterwarnings("ignore:The branch has choices")
@pytest.mark.xfail(raises=ValueError, strict=True, reason="DAG-ML removes the join from the plan of a generated variant, so the joined rows have no score; same in published 1.10.0")
def test_generated_metadata_groups_can_be_joined(sources, sites, tmp_path) -> None:
    _check_groups([StandardScaler(), Normalizer()], [SPLITTER, _by_site(SCALERS, Ridge()), {"merge": "concat"}], sources, sites, tmp_path)
