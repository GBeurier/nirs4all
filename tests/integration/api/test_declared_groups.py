"""A group declared in an IO specification, such as a patient, in recipes with branches."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.meta import MetaModel

PATIENT = np.arange(40) // 2
STACK = [{"branch": [[Ridge(1.0)], [KNeighborsRegressor(3)]]}, {"merge": "predictions"}, Ridge(0.1)]


def _data(folder: Path, declared: bool) -> DatasetConfigs:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(40, 4)) + PATIENT[:, None] * 0.3, columns=["x1", "x2", "x3", "x4"])
    frame = frame.assign(sample=[f"S{i}" for i in range(40)], patient=PATIENT, y=PATIENT * 0.3 + rng.normal(size=40) * 0.1)
    frame.to_csv(folder / "table.csv", index=False)
    columns = [{"role": "features", "select": ["x1", "x2", "x3", "x4"]}, {"role": "targets", "select": ["y"]}, {"role": "metadata", "select": ["patient"]}]
    return DatasetConfigs.from_io({
        "schema_version": 1, "name": "patients",
        "sample_index": {"by": "id", "key": "sample", **({"group_id": "patient"} if declared else {})},
        "sources": [{"id": "nir", "role": "mixed", "kind": "table", "input": str(folder / "table.csv"), "key": "sample",
                     "params": {"delimiter": ","}, "columns": columns}],
    })


@pytest.mark.parametrize("steps", [
    pytest.param([{"branch": [[StandardScaler()], [MinMaxScaler()]]}, {"merge": "features"}, Ridge(1.0)], id="joined features"),
    pytest.param(STACK, id="stack"),
    pytest.param([STACK[0], {"merge": {"predictions": [0, 1], "include_original": True}}, Ridge(0.1)], id="stack with the spectra"),
    pytest.param([{"branch": {"a": [Ridge(1.0)], "b": [KNeighborsRegressor(3)]}}], id="separate models"),
    pytest.param([Ridge(1.0), KNeighborsRegressor(3), MetaModel(model=Ridge(0.1))], id="MetaModel"),
])
def test_branches_keep_a_declared_group_whole(tmp_path: Path, steps: list[Any]) -> None:
    """The result is the one of the same column in ``group_by``, and scikit-learn sorts whole numbers as numbers."""
    expected = [np.sort(held) for _, held in GroupKFold(4).split(PATIENT, groups=PATIENT)]
    values = []
    for declared, split in ((True, {}), (False, {"group_by": "patient"})):
        folder = tmp_path / str(declared)
        folder.mkdir()
        recipe = [{"split": GroupKFold(4), **split}, *steps]
        with nirs4all.run(recipe, _data(folder, declared), workspace_path=folder / "workspace", save_charts=False, verbose=0) as result:
            rows = result.predictions.filter_predictions()
        for row in rows:
            fold = str(row["fold_id"]).removeprefix("fold")
            if row["partition"] == "val" and fold.isdigit():
                np.testing.assert_array_equal(np.sort(row["sample_indices"]), expected[int(fold)])
        values.append({(row["model_name"], row["branch_name"], row["partition"], row["fold_id"]): np.ravel(row["y_pred"]) for row in rows})
    assert values[0] and values[0].keys() == values[1].keys()
    for key, predicted in values[0].items():
        np.testing.assert_array_equal(predicted, values[1][key])


class GroupModel(Ridge):
    def predict(self, X, groups=None, sample_ids=None, metadata=None):
        values = X[:, 0].copy()
        if groups is not None:
            values += np.asarray(groups, dtype=float)
        if metadata and "offset" in metadata[0]:
            values += np.array([float(row["offset"]) for row in metadata])
        if sample_ids is not None:
            values += np.array([float(name.removeprefix("leaf")) if name.startswith("leaf") else 0 for name in sample_ids])
        return values


def test_new_rows_keep_their_groups_and_names(tmp_path: Path) -> None:
    x = np.arange(60.0).reshape(30, 2)
    g = np.arange(30) // 2
    y = x[:, 0] + g
    train = (x[:24], y[:24], {"groups": g[:24]})
    result = nirs4all.run([GroupKFold(3), GroupModel()], train, workspace_path=tmp_path, save_charts=False, verbose=0)
    rows = (x[24:], y[24:], {"groups": g[24:]})
    np.testing.assert_allclose(nirs4all.predict(result, rows).y_pred, y[24:])
    names = [f"leaf{i}" for i in range(6)]
    data = {"X": x[24:], "groups": g[24:], "metadata": {"offset": np.arange(6)}, "sample_ids": names}
    expected = nirs4all.predict(result, data).y_pred
    np.testing.assert_allclose(expected, y[24:] + 2 * np.arange(6))
    why = nirs4all.explain(result, data, sample_indices=[4, 1], n_permutations=3, plots_visible=False, verbose=0)
    np.testing.assert_allclose(np.ravel(why.base_value) + why.values.sum(axis=1), expected[[4, 1]])
