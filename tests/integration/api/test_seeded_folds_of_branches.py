"""The seed of a run fixes the folds of an unseeded splitter, with branches too."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ShuffleSplit

import nirs4all


@pytest.mark.parametrize("state", [7, 8])
def test_random_state_fixes_the_folds_of_unmerged_branches(tmp_path, state):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    y = x[:, 0] + rng.normal(size=60)
    expected = [
        root_mean_squared_error(y[validation], Ridge(alpha).fit(x[train], y[train]).predict(x[validation]))
        for alpha in (1.0, 2.0)
        for train, validation in ShuffleSplit(3, random_state=42).split(x[:48])
    ]

    np.random.seed(state)  # What the session drew before the run has no effect.
    with nirs4all.run(
        [ShuffleSplit(3), {"branch": [[Ridge(1.0)], [Ridge(2.0)]]}], (x, y, {"train": 48}),
        random_state=42, workspace_path=tmp_path, save_charts=False, verbose=0,
    ) as result:
        rows = [row["val_score"] for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in ("0", "1", "2")]

    np.testing.assert_allclose(rows, expected, rtol=1e-5)
