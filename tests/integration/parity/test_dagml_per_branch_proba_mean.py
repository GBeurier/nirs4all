"""Public legacy/DAG oracle for per-branch classifier probability aggregation."""


import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import nirs4all


def _pipeline() -> list:
    return [
        StratifiedKFold(3, shuffle=True, random_state=17),
        {"branch": [
            [{"model": LogisticRegression(C=0.3, max_iter=300)},
             {"model": LogisticRegression(C=1.0, max_iter=300)}],
            [{"model": LogisticRegression(C=0.5, max_iter=300)},
             {"model": LogisticRegression(C=2.0, max_iter=300)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "aggregate": "proba_mean"},
            {"branch": 1, "aggregate": "proba_mean"},
        ]}},
        {"model": LogisticRegression(max_iter=300)},
    ]


@pytest.mark.parametrize("metric", ["f1", "auc", "log_loss"])
def test_legacy_merge_selection_metrics_complete_native_stacking(tmp_path, metric):
    rng = np.random.default_rng(731)
    features = rng.normal(size=(60, 6))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0).astype(int)
    pipeline = _pipeline()
    pipeline[2]["merge"]["predictions"][0].update({"select": "best", "metric": metric})
    native = nirs4all.run(pipeline, (features, labels), refit=True,
                         workspace_path=tmp_path / metric,
                         save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.cv_best_score)
        # The ranking has a value of the metric for each of the four base models in each fold.
        base = [row for row in native.filter(partition="val") if row["branch_name"] is not None and row["fold_id"] in {"fold0", "fold1", "fold2"}]
        assert len(base) >= 4 * 3
        assert all(np.isfinite(row["scores"]["val"][{"auc": "roc_auc"}.get(metric, metric)]) for row in base)
    finally:
        native.close()
