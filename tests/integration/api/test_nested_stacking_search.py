"""Public nested stack isolation and fitted archive replay on retained samples."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import RunResult
from nirs4all.operators.models import MetaModel


def test_mixed_cv_aligns_processed_features_by_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the downstream training matrix with independent fold-local sklearn fits."""
    x, y = make_regression(n_samples=48, n_features=4, random_state=17)
    x = x.astype(np.float32)
    captured = []
    fit = Ridge.fit

    def record(estimator: Ridge, features: np.ndarray, targets: np.ndarray, **kwargs: Any) -> Any:
        if features.shape[1] == 5:
            captured.append((features.copy(), targets.copy()))
        return fit(estimator, features, targets, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record)
    pipeline = [
        KFold(3), {"branch": [[{"model": Ridge(alpha=0.1)}, {"model": Ridge(alpha=1e6)}], [StandardScaler()]]},
        {"merge": {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}], "features": [1],
                   "output_as": "features", "on_missing": "warn"}}, {"model": Ridge()},
    ]
    run = nirs4all.run(pipeline, (x, y), refit=False, workspace_path=tmp_path, verbose=0)
    assert isinstance(run, RunResult)
    try:
        for (train, _), (matrix, targets) in zip(KFold(3).split(x), captured, strict=True):
            ordered = np.asarray(sorted(train, key=lambda i: f"s{i}"))
            predicted = np.empty(len(train))
            for fold in range(2):
                valid = np.arange(len(train)) % 2 == fold
                model = Ridge(alpha=0.1).fit(x[ordered[~valid]], y[ordered[~valid]])
                predicted[valid] = model.predict(x[ordered[valid]])
            # Targets are unique and identify the received order independently.
            lookup = np.argsort(y[ordered])
            pos = np.argsort(targets.ravel())
            np.testing.assert_allclose(targets.ravel()[pos], y[ordered][lookup], rtol=1e-6)
            np.testing.assert_allclose(matrix[pos, 0], predicted[lookup], rtol=1e-5, atol=1e-4)
            processed = StandardScaler().fit(x[train]).transform(x[ordered])
            np.testing.assert_allclose(matrix[pos, 1:], processed[lookup], atol=1e-6)
    finally:
        run.close()


def test_branch_meta_tuning_cv_only(tmp_path: Path) -> None:
    pipeline = [
        KFold(2), {"branch": [[StandardScaler(), {"model": Ridge()}], [{"model": Ridge(alpha=10)}]]},
        {"merge": "predictions"},
        {"model": MetaModel(model=Ridge(), finetune_space={"model__alpha": [0.1, 10.0], "n_trials": 2, "sampler": "grid"})},
    ]
    run = nirs4all.run(pipeline, make_regression(n_samples=48, n_features=4, random_state=17),
                       refit=False, workspace_path=tmp_path, verbose=0)
    assert isinstance(run, RunResult)
    try:
        assert np.isfinite(run.cv_best_score)
    finally:
        run.close()
