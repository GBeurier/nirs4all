"""An operator generator without validation keeps every refit and ranks none.

Published SDK 1.10.0 returned the variant with the lowest test error, which
selects on the test set. Both refits stay available here. Each must equal the
same recipe run alone, and the variant that 1.10.0 published must keep its
measured error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.transforms.scalers import StandardNormalVariate
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning

from ._datasets import dataset_path
from ._float32_targets import float32_target_copy

pytestmark = pytest.mark.parity

_PUBLISHED_1_10_0_RMSE = 17.084351194267626


def _run(choice: object, path: str, workspace: Path) -> nirs4all.RunResult:
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42,
    }}
    with pytest.warns(NoSplitEvaluationWarning):
        return nirs4all.run(
            [augmentation, choice, {"model": PLSRegression(n_components=3)}], path,
            engine="dag-ml", workspace_path=workspace, save_artifacts=False, save_charts=False, verbose=0,
        )


def _held_out(result: nirs4all.RunResult) -> dict[int, float]:
    (row,) = [
        row for row in result.predictions.filter_predictions(partition="test", load_arrays=True)
        if row["fold_id"] == "final"
    ]
    return dict(zip(row["sample_indices"], np.ravel(row["y_pred"]).tolist(), strict=True))


def test_unranked_variants_equal_the_same_recipes_run_alone(tmp_path) -> None:
    path = float32_target_copy(dataset_path("regression"), tmp_path)
    alone = [_run(step, path, tmp_path / f"alone-{index}") for index, step in enumerate([StandardNormalVariate(), StandardScaler()])]
    generated = _run({"_or_": [StandardNormalVariate(), StandardScaler()]}, path, tmp_path / "generated")
    assert generated.best == {}
    assert len(generated.runs) == 2
    expected = sorted(alone, key=lambda result: result.best_rmse)
    observed = sorted(generated.runs, key=lambda result: result.best_rmse)
    for left, right in zip(observed, expected, strict=True):
        assert left.best_rmse == pytest.approx(right.best_rmse, abs=1e-9)
        points, reference = _held_out(left), _held_out(right)
        assert points.keys() == reference.keys()
        np.testing.assert_allclose([points[sample] for sample in reference], list(reference.values()), rtol=0, atol=1e-9)
    assert expected[1].best_rmse - expected[0].best_rmse > 1e-3
    assert min(abs(result.best_rmse - _PUBLISHED_1_10_0_RMSE) for result in generated.runs) < 1e-9
