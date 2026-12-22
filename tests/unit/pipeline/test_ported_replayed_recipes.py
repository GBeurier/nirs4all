"""Recipes with fitted dictionaries and scoring functions, replayed from storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import SparseCoder
from sklearn.feature_selection import SelectFdr, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

N_TRAIN = 48


def _recipe(name: str) -> tuple[object, np.ndarray, np.ndarray]:
    x = np.random.default_rng(117).normal(size=(60, 6)).astype(np.float32)
    if name == "sparse_coder":
        dictionary = np.linalg.qr(np.random.default_rng(3).normal(size=(6, 6)))[0]
        return SparseCoder(dictionary=dictionary, transform_n_nonzero_coefs=2), x, x[:, 0] + 0.2 * x[:, 1] ** 2
    # Only two of the six bands carry signal, so the selector must drop columns.
    return SelectFdr(score_func=f_regression, alpha=0.2), x, 4.0 * x[:, 0] - 2.0 * x[:, 1] + 0.01 * x[:, 2]


@pytest.mark.parametrize("name", ["sparse_coder", "scoring_function"])
def test_each_model_of_a_recipe_replays_from_workspace_and_archive(tmp_path: Path, name: str) -> None:
    transform, x, y = _recipe(name)
    models = {"Ridge": Ridge(), "LinearRegression": LinearRegression()}
    project = tmp_path / "project"
    chains = {}
    for label, model in models.items():
        with nirs4all.run(
            [clone(transform), KFold(2), clone(model)], (x, y, {"train": N_TRAIN}), engine="dag-ml",
            workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            chains[label] = result.best["chain_id"]
            for fold, (fit, held_out) in enumerate(KFold(2).split(x[:N_TRAIN])):
                (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
                expected = make_pipeline(clone(transform), clone(model)).fit(x[fit], y[fit]).predict(x[held_out])
                np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-5, atol=1e-5)

    assert len(set(chains.values())) == len(models)
    for label, model in models.items():
        expected = make_pipeline(clone(transform), clone(model)).fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:])
        with WorkspaceStore.open_readonly(project) as store:
            archive = store.export_chain(chains[label], tmp_path / f"{label}.n4a")
        stored = nirs4all.predict(
            chain_id=chains[label], data=x[N_TRAIN:], workspace_path=project, trust_host_state=True, verbose=0,
        )
        exported = nirs4all.predict(model=archive, data=x[N_TRAIN:], verbose=0)
        np.testing.assert_allclose(np.ravel(stored.y_pred), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.ravel(exported.y_pred), expected, rtol=1e-5, atol=1e-5)
