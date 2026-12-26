"""Shared preprocessing is a fold-local prefix of each stacked base learner."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from tests._core_reads import score_set


def test_shared_stacking_prefix_equals_explicit_branch_prefixes(monkeypatch):
    import nirs4all

    rng = np.random.default_rng(371)
    X = rng.normal(size=(36, 6))
    X[-12:] += 30
    y = X @ np.arange(1.0, 7.0)
    split = KFold(n_splits=3)
    explicit = nirs4all.run(
        [split, {"branch": [[StandardScaler(), Ridge(1)], [StandardScaler(), Ridge(2)]]}, {"merge": "predictions"}, Ridge(0.1)],
        (X, y), save_artifacts=False,
    )
    fitted_rows = []
    original_fit = StandardScaler.fit

    def fit(estimator, values, *args, **kwargs):
        fitted_rows.append(len(values))
        return original_fit(estimator, values, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", fit)
    shared = nirs4all.run(
        [StandardScaler(), split, {"branch": [[Ridge(1)], [Ridge(2)]]}, {"merge": "predictions"}, Ridge(0.1)],
        (X, y), save_artifacts=False,
    )
    assert score_set(shared) is not None
    assert fitted_rows.count(36) == 1  # one final fit for both branches, and none before the folds
    assert any(size < 24 for size in fitted_rows)  # nested inner training views actually ran
    assert shared.cv_best_score == explicit.cv_best_score
