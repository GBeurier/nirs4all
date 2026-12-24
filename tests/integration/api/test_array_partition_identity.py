"""Tuple partition selectors must preserve the identity of each original row."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.dataset import _wrap_in_memory_arrays


@pytest.mark.parametrize("partition", [
    {"train": 14, "test": 6},
    {"train": list(range(14)), "test": [-7, 14, 15]},
    {"train": np.arange(20) < 14, "test": np.arange(20) >= 13},
    {"train": slice(14), "test": slice(13, None)},
    {"train": [*range(14), -20], "test": slice(14, None)},
    {"train": 14, "test": [14, -6]},
])
def test_repeated_input_row_refused_before_cv(tmp_path: Path, partition: dict[str, Any]) -> None:
    x = np.random.default_rng(413).normal(size=(20, 7))
    with pytest.raises(ValueError, match="source row"):
        nirs4all.run([KFold(2), Ridge()], (x, x[:, 0], partition), workspace_path=tmp_path, save_charts=False, verbose=0)


@pytest.mark.parametrize(("partition", "train", "test"), [
    ({"train": 14}, list(range(14)), list(range(14, 20))),
    ({"train": np.arange(20) < 14}, list(range(14)), list(range(14, 20))),
    ({"train": slice(6, None)}, list(range(6, 20)), []),
    ({"train": [5, 0, 3, 10]}, [5, 0, 3, 10], list(range(11, 20))),
    ({"train": [4, -1, 0]}, [4, 19, 0], []),
    ({"train": slice(13, None, -1), "test": [-1, -3]}, list(range(13, -1, -1)), [19, 17]),
])
def test_resolve_indices_before_assigning_new_ids(partition: dict[str, Any], train: list[int], test: list[int]) -> None:
    x = np.arange(60).reshape(20, 3)
    y = np.arange(20)
    dataset = _wrap_in_memory_arrays((x, y, partition))
    for role, expected in (("train", train), ("test", test)):
        selector = {"partition": role}
        assert len(dataset.index_column("sample", selector)) == len(expected)
        if expected:
            np.testing.assert_array_equal(dataset.x(selector, layout="2d"), x[expected])
            np.testing.assert_array_equal(dataset.y({**selector, "y": "raw"}).ravel(), y[expected])


def test_boolean_prefix_uses_only_the_unseen_suffix_for_scoring(tmp_path: Path) -> None:
    rng = np.random.default_rng(413)
    x, y = rng.normal(size=(20, 7)), rng.normal(size=20)
    mask = np.arange(20) < 14
    result = nirs4all.run(
        [StandardScaler(), KFold(2), Ridge(4.0)], (x, y, {"train": mask}),
        workspace_path=tmp_path, save_charts=False, verbose=0,
    )
    assert isinstance(result, nirs4all.RunResult)
    with result:
        test, = result.predictions.filter_predictions(partition="test", fold_id="final")
        expected = make_pipeline(StandardScaler(), Ridge(4.0)).fit(x[mask], y[mask]).predict(x[~mask])
        np.testing.assert_allclose(np.ravel(test["y_true"]), y[~mask])
        np.testing.assert_allclose(np.ravel(test["y_pred"]), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("partition", [{"train": 18}, {"train": np.arange(24) < 18}, {"train": slice(18), "test": slice(18, 24)}], ids=["size", "mask", "slices"])
@pytest.mark.parametrize("as_target", [pd.Series, pd.DataFrame])
def test_pandas_targets_are_paired_by_position(as_target: Any, partition: dict[str, Any]) -> None:
    """After ``train_test_split``, the index of ``y`` holds the former row numbers."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 5))
    values = x[:, 0] * 3 + rng.normal(size=24)
    y = as_target(values, index=rng.permutation(24))
    dataset = _wrap_in_memory_arrays((x, y, partition))
    np.testing.assert_allclose(dataset.y({"partition": "train"}).ravel(), values[:18], rtol=1e-6)
    np.testing.assert_allclose(dataset.y({"partition": "test"}).ravel(), values[18:], rtol=1e-6)
    errors = [values[val] - Ridge().fit(x[train], values[train]).predict(x[val]) for train, val in KFold(3).split(x[:18])]
    result = nirs4all.run([KFold(3), Ridge()], (x, y, partition), verbose=0, save_artifacts=False, save_charts=False)
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-6)
