"""The dataset key ``group_by`` is another name of ``aggregate``: a warning says it."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs


@pytest.fixture
def config(tmp_path):
    """Six rows in the batches a, a, b, b, c, c."""
    pd.DataFrame(np.arange(12.0).reshape(6, 2) ** 2, columns=["1000", "1010"]).to_csv(tmp_path / "x.csv", sep=";", index=False)
    pd.DataFrame({"y": [0.0, 2.0, 10.0, 12.0, 20.0, 22.0]}).to_csv(tmp_path / "y.csv", sep=";", index=False)
    pd.DataFrame({"batch": list("aabbcc"), "sample": list("uvwxyz")}).to_csv(tmp_path / "m.csv", sep=";", index=False)
    return {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "train_group": str(tmp_path / "m.csv")}


@pytest.mark.parametrize("key", ["group_by", "groupby"])
def test_group_by_combines_predictions_and_no_spectra(config, key) -> None:
    with pytest.warns(UserWarning, match=f"The dataset key '{key}' is read as 'aggregate'.*'split': <splitter>, 'group_by': 'batch'"):
        dataset = DatasetConfigs({**config, "task_type": "regression", key: "batch"})
    result = nirs4all.run([KFold(3), DummyRegressor()], dataset, verbose=0, refit=False, save_artifacts=False, save_charts=False)
    rows = {str(row["fold_id"]): (row["n_samples"], row["val_score"]) for row in result.predictions.filter_predictions(partition="val")}

    # Each fold holds one batch, with the means 1, 11 and 21. The other batches predict 16, 11 and 6.
    assert sorted(rows[f"fold{fold}_agg"][1] for fold in range(3)) == pytest.approx([0.0, 15.0, 15.0], abs=1e-9)
    # Per spectrum, the errors are 16 and 14, 1 and 1, 14 and 16: no spectrum was averaged.
    assert sorted(rows[f"fold{fold}"][1] for fold in range(3)) == pytest.approx([1.0, 226**0.5, 226**0.5])
    assert [rows[f"fold{fold}"][0] for fold in range(3)] == [2, 2, 2]


@pytest.mark.parametrize("extra", [{"group_by": ["batch", "sample"]}, {"aggregate": "sample", "group_by": "batch"}])
def test_a_group_by_that_is_not_read_says_so(config, extra) -> None:
    with pytest.warns(UserWarning, match="'group_by' is not used"):
        DatasetConfigs({**config, **extra})


def test_the_other_names_give_no_warning(config) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DatasetConfigs({**config, "aggregate": "batch"})
        DatasetConfigs({**config, "repetition": "sample", "group_by": None})
