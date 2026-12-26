"""The training rows of a fold are the rows that the filter keeps, without their copies.

`test_copies_of_training_rows.py` calculates the scores of these recipes.
"""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.config import DatasetConfigs

from ._datasets import dataset_path


@pytest.mark.parity
def test_the_training_rows_of_a_fold_are_the_kept_rows_without_copies() -> None:
    pipeline = [
        {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42}},
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)},
    ]
    result = nirs4all.run(pipeline, dataset_path("regression"), save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    x, y = dataset.x({"partition": "train"}, layout="2d"), dataset.y({"partition": "train"}).ravel()
    rows = {(row["fold_id"], row["partition"]): row for row in result.predictions.filter_predictions()}
    for fold, (train, validation) in enumerate(KFold(3, shuffle=True, random_state=42).split(x)):
        kept = y[train][roles.YOutlierFilter(method="iqr", threshold=1.0).fit(x[train], y[train]).get_mask(x[train], y[train])]
        assert len(kept) < len(train)
        np.testing.assert_allclose(np.sort(np.ravel(rows[f"fold{fold}", "train"]["y_true"])), np.sort(kept))
        assert len(rows[f"fold{fold}", "train"]["y_pred"]) == len(kept)
        # The validation rows are all scored: a filter leaves rows out of the training only.
        np.testing.assert_allclose(np.sort(np.ravel(rows[f"fold{fold}", "val"]["y_true"])), np.sort(y[validation]))
