"""scikit-learn estimators with their own ``cv`` on repeated scans."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.sklearn

SPECIMENS = np.repeat(np.arange(18), 3)


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(18, 5))
    x = (centres[SPECIMENS] + 0.05 * rng.normal(size=(54, 5))).astype(np.float32)
    return x, centres[SPECIMENS] @ [1.0, -0.5, 0.2, 0.0, 0.0] + 0.1 * rng.normal(size=18)[SPECIMENS]


def _stack() -> StackingRegressor:
    return StackingRegressor([("low", Ridge(0.1)), ("high", Ridge(10.0))], final_estimator=Ridge(1.0), cv=3)


def _run(steps: list[Any], path: Path, repetition: bool = True) -> tuple[list[str], np.ndarray]:
    """Warnings about inner folds, and the predictions of the final model."""
    x, y = _data()
    dataset = SpectroDataset("scans")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(pd.DataFrame({"specimen": SPECIMENS}))
    if repetition:
        dataset.set_repetition("specimen")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with nirs4all.run([KFold(3, shuffle=True, random_state=0), *steps], dataset, random_state=0, workspace_path=path,
                          save_charts=False, verbose=0) as result:
            predictions = np.ravel(nirs4all.predict(result.export(path / "model.n4a"), x).predicted)
    return [str(entry.message) for entry in caught if "its own `cv`" in str(entry.message)], predictions


@pytest.mark.parametrize("name, model", [
    ("StackingRegressor", _stack()),
    ("GridSearchCV", GridSearchCV(Ridge(), {"alpha": [0.1, 1.0]}, cv=3)),
    ("RidgeCV", TransformedTargetRegressor(make_pipeline(StandardScaler(), RidgeCV()))),
], ids=["stack", "search", "inside-a-pipeline"])
def test_inner_folds_that_split_specimens_give_one_warning(name: str, model: Any, tmp_path: Path) -> None:
    x, y = _data()
    messages, predictions = _run([{"model": model}], tmp_path)
    assert len(messages) == 1
    assert name in messages[0]
    assert 'merge' in messages[0]
    np.testing.assert_allclose(predictions, model.fit(x, y).predict(x), atol=1e-4)


@pytest.mark.parametrize("steps, repetition", [
    ([_stack()], False),
    ([Ridge()], True),
], ids=["no-repetition", "no-inner-folds"])
def test_no_warning_without_such_folds(steps: list[Any], repetition: bool, tmp_path: Path) -> None:
    assert _run(steps, tmp_path, repetition)[0] == []
