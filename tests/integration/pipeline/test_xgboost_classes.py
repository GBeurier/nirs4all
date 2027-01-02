"""XGBoost learns any numbered classes, as the other classifiers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import numbers

xgboost = pytest.importorskip("xgboost")
pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize("names", [[1, 2], [1, 2, 5], [0, 1, 2]], ids=str)
@pytest.mark.parametrize("nested", [False, True], ids=["alone", "in a Pipeline"])
def test_the_classes_keep_their_numbers(names: list[int], nested: bool, tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    codes = np.arange(60) % len(names)
    x, y = rng.normal(size=(60, 4)) + codes[:, None], np.array(names)[codes]
    model = xgboost.XGBClassifier(n_estimators=4, max_depth=2, n_jobs=1, random_state=0, device="cpu")
    alone = xgboost.XGBClassifier(**model.get_params()).fit(x[:45], codes[:45])

    steps = make_pipeline(StandardScaler(), model) if nested else model
    with nirs4all.run([KFold(3), steps], (x, y, {"train": 45}), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    found = nirs4all.predict(archive, x[45:])
    np.testing.assert_array_equal(numbers(found.predicted), np.array(names)[alone.predict(x[45:])])
