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
