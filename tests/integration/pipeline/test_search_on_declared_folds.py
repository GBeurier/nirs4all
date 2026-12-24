"""A search inside declared folds uses the other declared folds.

The expected values come from a nested search written with scikit-learn only.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset

ALPHAS = [0.1, 3.0, 30.0, 300.0, 3000.0]
SEARCH = {"engine": "optuna", "sampler": "grid", "n_trials": len(ALPHAS), "eval_mode": "mean", "model_params": {"alpha": ALPHAS}}
_rng = np.random.default_rng(0)
X = _rng.normal(size=(66, 14)).astype(np.float32)
# Plants of unequal size, with their own effect of column 5: the search must hold out a whole plant to see it.
PLANT = np.repeat([0, 1, 2, 3], [12, 15, 18, 21])[_rng.permutation(66)]
Y = X[:, :5] @ np.array([1.0, -0.6, 0.4, 0.3, 0.2]) + np.array([0.0, 1.5, -1.5, 4.0])[PLANT] * X[:, 5] + _rng.normal(size=66) * 1.5
ALWAYS_TRAIN = np.where(PLANT == 3, -1, PLANT)


def _dataset(specimens: np.ndarray | None = None) -> SpectroDataset:
    dataset = SpectroDataset("declared")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(Y)
    if specimens is not None:
        dataset.add_metadata(specimens.astype(str).astype(object)[:, None], headers=["specimen"])
    return dataset


def _rows(fold: np.ndarray, kept: np.ndarray | None = None) -> list[dict[str, list[int]]]:
    kept = np.ones(len(fold), dtype=bool) if kept is None else kept
    return [{"train": np.flatnonzero((fold != k) & kept).tolist(), "val": np.flatnonzero((fold == k) & kept).tolist()} for k in range(fold.max() + 1)]


def _run(steps, dataset, tmp_path):
    """Return the chosen alpha per fold and for the final model, with the predictions of each."""
    with nirs4all.run(steps, dataset, verbose=0, save_charts=False, workspace_path=tmp_path / "workspace") as result:
        history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history
        chosen = [entry["selected_params"]["alpha"] for entry in history if entry["scope"]["phase"] == "FIT_CV"]
        chosen.append(next(entry["selected_params"]["alpha"] for entry in history if entry["scope"]["phase"] == "REFIT"))
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        held_out = {int(row["fold_id"]): np.ravel(row["y_pred"]) for row in rows if str(row["fold_id"]).isdigit()}
        final = np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), X, verbose=0).y_pred)
        return chosen, held_out, final, history


def _search(rows: np.ndarray, cv) -> GridSearchCV:
    grid = {"ridge__alpha": ALPHAS}
    return GridSearchCV(make_pipeline(StandardScaler(), Ridge()), grid, scoring="neg_root_mean_squared_error", cv=cv).fit(X[rows], Y[rows])


def test_the_data_tell_the_declared_folds_from_other_inner_folds():
    for other in (KFold(4), ShuffleSplit(1, test_size=0.2, random_state=42)):
        training = [np.flatnonzero(k != PLANT) for k in range(4)]
        assert [_search(rows, other).best_params_ for rows in training] != [_search(rows, PredefinedSplit(PLANT[rows])).best_params_ for rows in training]


def _assert_nested(fold: np.ndarray, found, inner=None) -> None:
    chosen, held_out, final, _ = found
    expected = []
    for k in range(fold.max() + 1):
        rows = np.flatnonzero(fold != k)
        search = _search(rows, PredefinedSplit(fold[rows]) if inner is None else inner)
        expected.append(search.best_params_["ridge__alpha"])
        np.testing.assert_allclose(held_out[k], search.predict(X[fold == k]), rtol=0, atol=1e-9)
    search = _search(np.arange(len(fold)), PredefinedSplit(fold))
    assert chosen == [*expected, search.best_params_["ridge__alpha"]]
    np.testing.assert_allclose(final, search.predict(X), rtol=0, atol=1e-9)


@pytest.mark.parametrize("fold", [PLANT, ALWAYS_TRAIN], ids=["every-row-held-out", "rows-always-in-training"])
@pytest.mark.parametrize("form", ["predefined", "file", "set_folds"])
def test_the_inner_folds_are_the_other_declared_folds(tmp_path, fold, form):
    dataset = _dataset()
    steps = [StandardScaler(), {"model": Ridge(), "finetune_params": SEARCH}]
    if form == "predefined":
        steps.insert(0, PredefinedSplit(fold))
    elif form == "file":
        path = tmp_path / "folds.json"
        path.write_text(json.dumps(_rows(fold)))
        steps.insert(0, {"split": str(path)})
    else:
        dataset.set_folds([(item["train"], item["val"]) for item in _rows(fold)])
    found = _run(steps, dataset, tmp_path)
    assert len(set(found[0])) > 1
    _assert_nested(fold, found)


def test_two_declared_folds_leave_the_ordinary_inner_holdout(tmp_path):
    fold = PLANT % 2
    found = _run([PredefinedSplit(fold), StandardScaler(), {"model": Ridge(), "finetune_params": {**SEARCH, "seed": 5}}], _dataset(), tmp_path)
    _assert_nested(fold, found, inner=ShuffleSplit(1, test_size=0.2, random_state=5))


def test_rows_in_no_declared_fold_stay_out_of_the_search(tmp_path):
    kept = np.arange(len(PLANT)) % 11 != 4
    path = tmp_path / "folds.json"
    path.write_text(json.dumps(_rows(PLANT, kept)))
    with pytest.warns(UserWarning, match="6 of 66 training rows are in no fold"):
        *_, history = _run([{"split": str(path)}, StandardScaler(), {"model": Ridge(), "finetune_params": SEARCH}], _dataset(), tmp_path)
    left_out = set(np.flatnonzero(~kept).tolist())
    assert len(history) == 5
    for entry in history:
        assert left_out.isdisjoint(int(sample.rsplit(".s", 1)[1]) for sample in entry["scope"]["training_sample_ids"])


@pytest.mark.parametrize("group_by", [False, True], ids=["repetition", "group_by"])
def test_declared_folds_with_repeated_samples(tmp_path, group_by):
    """Folds that keep the rows of each sample together are used as they are, for the outer folds and for the search."""
    order = np.argsort(PLANT, kind="stable")
    specimen = np.empty(len(PLANT), dtype=int)
    specimen[order] = np.arange(len(PLANT)) // 3
    dataset = _dataset(specimen)
    if not group_by:
        dataset.set_repetition("specimen")
    split = {"split": PredefinedSplit(PLANT), "group_by": "specimen"} if group_by else PredefinedSplit(PLANT)
    _assert_nested(PLANT, _run([split, StandardScaler(), {"model": Ridge(), "finetune_params": SEARCH}], dataset, tmp_path))


@pytest.mark.parametrize("form", ["predefined", "group_by", "file", "set_folds"])
def test_declared_folds_that_separate_repeated_samples_are_refused(tmp_path, form):
    """The message names up to five samples that are on both sides, and what to do."""
    specimen = np.arange(len(PLANT)) // 3
    dataset = _dataset(specimen)
    if form != "group_by":
        dataset.set_repetition("specimen")
    steps = [Ridge()]
    if form == "file":
        path = tmp_path / "folds.json"
        path.write_text(json.dumps(_rows(PLANT)))
        steps.insert(0, {"split": str(path)})
    elif form == "set_folds":
        dataset.set_folds([(item["train"], item["val"]) for item in _rows(PLANT)])
    else:
        steps.insert(0, {"split": PredefinedSplit(PLANT), "group_by": "specimen"} if form == "group_by" else PredefinedSplit(PLANT))
    leaked = [name for name in range(22) if len(set(PLANT[specimen == name])) > 1]
    names = ", ".join(f"`{name}`" for name in leaked[:5])
    expected = f"leak {len(leaked)} of 22 samples or groups across train/validation: {names} and {len(leaked) - 5} more. .* or use a splitter such as KFold"
    with pytest.raises(ValueError, match=expected):
        nirs4all.run(steps, dataset, verbose=0, save_charts=False, workspace_path=tmp_path / "workspace")


def test_declared_folds_on_independent_rows_are_not_checked(tmp_path):
    """Without a repetition or a group, a column that repeats a value does not refuse the folds."""
    dataset = _dataset(np.arange(len(PLANT)) // 3)
    with nirs4all.run([PredefinedSplit(PLANT), Ridge()], dataset, verbose=0, save_charts=False, workspace_path=tmp_path / "workspace") as result:
        assert np.isfinite(result.cv_best_score)
