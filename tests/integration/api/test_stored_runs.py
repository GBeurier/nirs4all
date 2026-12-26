"""Runs that a workspace keeps: what a later process predicts with them, and what stays when a run leaves."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.base import clone
from sklearn.decomposition import SparseCoder
from sklearn.feature_selection import SelectFdr, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored


def _run(steps, data, workspace, **options):
    return nirs4all.run(steps, data, workspace_path=workspace, random_state=17, save_charts=False, verbose=0, **options)


@pytest.mark.parametrize("change", ["saved", "removed"])
def test_a_run_is_stored_when_the_user_changes_his_code_during_the_training(tmp_path, monkeypatch, change):
    source = tmp_path / "n4a_user_model.py"
    source.write_text("from sklearn.linear_model import Ridge\n\n\nclass Mine(Ridge):\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "n4a_user_model", raising=False)
    mine = import_module("n4a_user_model").Mine
    fit = Ridge.fit

    def change_during_fit(self, *args, **kwargs):
        if source.exists():
            source.unlink() if change == "removed" else source.write_text("# Something else", encoding="utf-8")
        return fit(self, *args, **kwargs)

    x = np.random.default_rng(3).normal(size=(24, 5))
    monkeypatch.setattr(Ridge, "fit", change_during_fit)
    result = _run([KFold(2), mine(alpha=2.0)], (x, x[:, 0]), tmp_path / "project")
    monkeypatch.undo()
    expected = Ridge(alpha=2.0).fit(x, x[:, 0]).predict(x[:3])
    np.testing.assert_allclose(np.ravel(predict_stored(tmp_path / "project", result.best["run_id"], x[:3]).y_pred), expected)


@pytest.mark.parametrize("name", ["sparse_coder", "scoring_function"])
def test_each_run_predicts_from_the_workspace_as_after_the_training(tmp_path: Path, name: str) -> None:
    x = np.random.default_rng(117).normal(size=(60, 6))
    if name == "sparse_coder":
        dictionary = np.linalg.qr(np.random.default_rng(3).normal(size=(6, 6)))[0]
        transform, y = SparseCoder(dictionary=dictionary, transform_n_nonzero_coefs=2), x[:, 0] + 0.2 * x[:, 1] ** 2
    else:
        transform, y = SelectFdr(score_func=f_regression, alpha=0.2), 4.0 * x[:, 0] - 2.0 * x[:, 1] + 0.01 * x[:, 2]
    stored = {}
    for model in (Ridge(), LinearRegression()):
        result = _run([clone(transform), KFold(2), clone(model)], (x[:48], y[:48]), tmp_path / "project")
        for fold, (train, held_out) in enumerate(KFold(2).split(x[:48])):
            (row,) = result.filter(partition="val", fold_id=f"fold{fold}")
            expected = make_pipeline(clone(transform), clone(model)).fit(x[train], y[train]).predict(x[held_out])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-6)
        stored[result.best["run_id"]] = make_pipeline(clone(transform), model).fit(x[:48], y[:48]).predict(x[48:])
    assert len(stored) == 2
    for run_id, expected in stored.items():
        np.testing.assert_allclose(np.ravel(predict_stored(tmp_path / "project", run_id, x[48:]).y_pred), expected, rtol=1e-6)


def test_a_model_of_several_sources_predicts_from_the_workspace_in_the_order_of_the_new_samples(tmp_path):
    nir, vis = np.random.default_rng(16).normal(size=(2, 24, 3))
    y = 2 * nir[:, 1] + vis[:, 2] - 3 * vis[:, 0]
    ids = [f"specimen-{31 - 2 * i}" for i in range(24)]

    def sources(rows):
        names = [ids[i] for i in rows]
        return {name: TensorSource(values[rows], names, representation_id="signal_1d") for name, values in (("nir", nir), ("vis", vis))}, names

    everything, names = sources(list(range(24)))
    data = MultimodalDataset(everything, sample_ids=names, y=y, partitions=["train"] * 18 + ["test"] * 6, name="two instruments")
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": StandardScaler()}, make_pipeline(StandardScaler(), Ridge(alpha=0.4)))
    result = _run([KFold(3), {"model": model}], data, tmp_path / "project")

    order = [22, 18, 23]
    some, names = sources(order)
    predicted = predict_stored(tmp_path / "project", result.best["run_id"], MultimodalDataset(some, sample_ids=names, partitions=["predict"] * 3))
    blocks = [(StandardScaler().fit(block[:18]), block) for block in (nir, vis)]
    train, new = (np.column_stack([scaler.transform(block[rows]) for scaler, block in blocks]) for rows in (slice(18), order))
    assert list(predicted.sample_ids) == names
    np.testing.assert_allclose(np.ravel(predicted.y_pred), make_pipeline(StandardScaler(), Ridge(alpha=0.4)).fit(train, y[:18]).predict(new), rtol=1e-6)


def test_a_run_that_leaves_the_workspace_takes_nothing_from_its_twin(tmp_path):
    x = np.random.default_rng(42).normal(size=(24, 4))
    y = x[:, 0] + x[:, 1] ** 2
    steps = [StandardScaler(), KFold(3), LinearRegression()]
    removed, kept = (_run(steps, (x, y), tmp_path / "project").best["run_id"] for _ in range(2))
    assert removed != kept
    with open_workspace(tmp_path / "project") as workspace:
        workspace.remove_run(removed)
        assert [run["run_id"] for run in workspace.find_runs()] == [kept]
        workspace.backup(tmp_path / "copy")
    expected = make_pipeline(StandardScaler(), LinearRegression()).fit(x, y).predict(x[:4])
    for folder in ("project", "copy"):
        np.testing.assert_allclose(np.ravel(predict_stored(tmp_path / folder, kept, x[:4]).y_pred), expected)


@pytest.mark.parametrize(("recipes", "datasets"), [(1, 2), (2, 1), (2, 2)])
def test_several_recipes_on_several_datasets_give_one_run_for_each_pair(tmp_path, recipes, datasets):
    x = np.random.default_rng(314159).normal(size=(36, 12))
    y = 2 * x[:, 0] - x[:, 1]
    steps = [[StandardScaler(), KFold(3, shuffle=True, random_state=42), {"model": Ridge(index + 1)}] for index in range(recipes)]
    data = [(x + index * 0.1, y + index * 0.2) for index in range(datasets)]
    result = _run(steps if recipes > 1 else steps[0], data if datasets > 1 else data[0], tmp_path)
    assert len(result.runs) == recipes * datasets
    assert len({run.best["run_id"] for run in result.runs}) == recipes * datasets
    assert result.num_predictions == sum(run.num_predictions for run in result.runs)
    assert all(np.isfinite(run.cv_best_score) for run in result.runs)
    assert len(result.per_dataset) == datasets
