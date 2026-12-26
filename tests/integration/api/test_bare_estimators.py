"""Public bare-estimator syntax must survive the DAG migration."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from tests._core_reads import score_set


@pytest.mark.parametrize("classification", [False, True])
def test_normalized_shorthand_executes_real_dag_without_legacy(classification, monkeypatch, tmp_path):
    import nirs4all

    rng = np.random.default_rng(314159)
    X = rng.normal(size=(48, 300))
    y = X[:, 0] * 2 - X[:, 1]
    model = LogisticRegression(max_iter=300) if classification else Ridge()
    splitter = StratifiedKFold(3, shuffle=True, random_state=42) if classification else KFold(3, shuffle=True, random_state=42)
    if classification:
        y = (y > np.median(y)).astype(int)
    result = nirs4all.run([StandardScaler(), splitter, model], (X, y), verbose=0, random_state=42, workspace_path=tmp_path)
    assert result.num_predictions > 0
    assert score_set(result) is not None
    assert np.isfinite(result.cv_best_score)
