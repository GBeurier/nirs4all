"""A search inside declared folds uses the other declared folds.

The expected values come from a nested search written with scikit-learn only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import searches

ALPHAS = [0.1, 3.0, 30.0, 300.0, 3000.0]
_rng = np.random.default_rng(0)
X = _rng.normal(size=(66, 14))
# Plants of unequal size, with their own effect of column 5: the search must hold out a whole plant to see it.
PLANT = np.repeat([0, 1, 2, 3], [12, 15, 18, 21])[_rng.permutation(66)]
Y = X[:, :5] @ np.array([1.0, -0.6, 0.4, 0.3, 0.2]) + np.array([0.0, 1.5, -1.5, 4.0])[PLANT] * X[:, 5] + _rng.normal(size=66) * 1.5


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


def _search(rows: np.ndarray, cv) -> GridSearchCV:
    grid = {"ridge__alpha": ALPHAS}
    return GridSearchCV(make_pipeline(StandardScaler(), Ridge()), grid, scoring="neg_root_mean_squared_error", cv=cv).fit(X[rows], Y[rows])


def test_the_data_tell_the_declared_folds_from_other_inner_folds():
    for other in (KFold(4), ShuffleSplit(1, test_size=0.2, random_state=42)):
        training = [np.flatnonzero(k != PLANT) for k in range(4)]
        assert [_search(rows, other).best_params_ for rows in training] != [_search(rows, PredefinedSplit(PLANT[rows])).best_params_ for rows in training]


def test_a_fold_file_that_keeps_the_groups_together_gives_no_warning(tmp_path, recwarn):
    path = tmp_path / "folds.json"
    path.write_text(json.dumps(_rows(PLANT)))
    with nirs4all.run([{"split": str(path), "group_by": "specimen"}, Ridge()], _dataset(PLANT), verbose=0, save_charts=False, workspace_path=tmp_path / "workspace"):
        assert not [item for item in recwarn if "groups of" in str(item.message)]
    with pytest.raises(ValueError, match="specimen"):
        nirs4all.run([{"split": str(path), "group_by": "specimn"}, Ridge()], _dataset(PLANT), verbose=0, save_charts=False, workspace_path=tmp_path / "typo")


@pytest.mark.parametrize("missing", ["", None, np.nan])
def test_rows_without_a_repetition_name_do_not_refuse_the_declared_folds(tmp_path, missing):
    """Nobody knows the sample of these rows: they are not one sample that the folds separate."""
    names = np.array([f"s{row}" for row in range(len(PLANT))], dtype=object)
    names[::7] = missing
    dataset = _dataset()
    dataset.add_metadata(pd.DataFrame({"specimen": names}))
    dataset.set_repetition("specimen")
    with pytest.warns(UserWarning, match="10 of 66 training rows have no label in 'specimen'"):
        result = nirs4all.run([PredefinedSplit(PLANT), Ridge()], dataset, verbose=0, save_charts=False, workspace_path=tmp_path / "workspace")
    with result:
        errors = np.concatenate([Ridge().fit(X[PLANT != k], Y[PLANT != k]).predict(X[PLANT == k]) - Y[PLANT == k] for k in range(4)])
        assert result.best.score() == pytest.approx(np.sqrt(np.mean(errors**2)), abs=1e-5)


def test_declared_folds_on_independent_rows_are_not_checked(tmp_path):
    """Without a repetition or a group, a column that repeats a value does not refuse the folds."""
    dataset = _dataset(np.arange(len(PLANT)) // 3)
    with nirs4all.run([PredefinedSplit(PLANT), Ridge()], dataset, verbose=0, save_charts=False, workspace_path=tmp_path / "workspace") as result:
        assert np.isfinite(result.best.score())


@pytest.mark.filterwarnings("ignore:6 of 66 training rows are in no fold")
def test_rows_in_no_declared_fold_stay_out_of_the_search(tmp_path):
    """Other targets on these rows change no trial and no choice, in the search of each fold and in the final one."""
    kept = np.arange(len(PLANT)) % 11 != 4
    path = tmp_path / "folds.json"
    path.write_text(json.dumps(_rows(PLANT, kept)))
    found = []
    for shift in (0.0, 100.0):
        dataset = SpectroDataset("declared")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(Y + shift * ~kept)
        steps = [{"split": str(path)}, StandardScaler(), {"model": Ridge(), "finetune_params": {"sampler": "grid", "model_params": {"alpha": ALPHAS}}}]
        with nirs4all.run(steps, dataset, verbose=0, save_charts=False, workspace_path=tmp_path / str(shift)) as result:
            found.append([(search["params"], [trial["score"] for trial in search["trials"]]) for search in searches(result)])
    assert len(found[0]) == 5 and found[0] == found[1]
    rows = np.flatnonzero(kept)
    chosen = [_search(part, PredefinedSplit(PLANT[part])).best_params_["ridge__alpha"] for part in (*(rows[PLANT[rows] != k] for k in range(4)), rows)]
    assert [params["alpha"] for params, _ in found[0]] == chosen
