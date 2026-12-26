"""Changing the targets of a validation fold must not change its predictions.

The check needs no reference implementation: it compares two public runs.
Published SDK 1.10.0 passes it. The private pre-1.7 engine behind the
historical tests did not for chained meta-models, which it fitted on outer
validation targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.residual import ResidualModel

pytestmark = pytest.mark.parity

_SPLITTER = KFold(3, shuffle=True, random_state=11)

_RECIPES: dict[str, list[Any]] = {
    "target_scaling": [{"y_processing": StandardScaler()}, _SPLITTER, PLSRegression(n_components=2)],
    "balanced_augmentation": [
        {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "balance": "y", "max_factor": 2.0, "random_state": 42}},
        _SPLITTER, Ridge(alpha=1.0),
    ],
    "target_exclusion": [{"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}, _SPLITTER, Ridge(alpha=1.0)],
    "wavelength_selection": [
        roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1), _SPLITTER, Ridge(alpha=1.0),
    ],
    "chained_meta_models": [
        _SPLITTER, Ridge(alpha=1.0),
        {"model": MetaModel(Ridge(alpha=0.5), source_models=["Ridge"], name="first")},
        {"model": MetaModel(Ridge(alpha=2.0), source_models=["first"], name="second")},
    ],
    "merged_predictions": [
        _SPLITTER, {"branch": [[{"model": PLSRegression(n_components=2)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": "predictions"}, {"model": Ridge(alpha=0.2)},
    ],
    "residual_gate": [_SPLITTER, {"model": ResidualModel(base=PLSRegression(n_components=1), learner=Ridge(alpha=1.0), gate="auto")}],
}


@pytest.mark.parametrize("recipe", list(_RECIPES))
def test_validation_targets_never_reach_their_own_fold(tmp_path, recipe: str) -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(48, 8)).astype(np.float32)
    y = 10 + x @ np.arange(1.0, 9.0) + rng.normal(size=48)
    changed_rows = next(_SPLITTER.split(x))[1]
    altered = y.copy()
    altered[changed_rows] = altered[changed_rows][::-1] * 3 + 40

    def fold_predictions(targets: np.ndarray, label: str) -> dict[str, dict[int, float]]:
        with nirs4all.run(
            _RECIPES[recipe], (x, targets), workspace_path=tmp_path / label,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            last = result.cv_best["model_id"]
            rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in {"fold0", "fold1", "fold2"}]
        points = {row["fold_id"]: dict(zip(row["sample_indices"], np.ravel(row["y_pred"]).tolist(), strict=True)) for row in rows if row["model_id"] == last}
        assert points.keys() == {"fold0", "fold1", "fold2"}
        return points

    before, after = fold_predictions(y, "before"), fold_predictions(altered, "after")
    assert sorted(before["fold0"]) == changed_rows.tolist()
    np.testing.assert_allclose([after["fold0"][row] for row in before["fold0"]], list(before["fold0"].values()), rtol=0, atol=1e-9)
    # The altered rows train the other folds, so their predictions must move.
    for fold in ("fold1", "fold2"):
        assert max(abs(after[fold][row] - value) for row, value in before[fold].items()) > 1
