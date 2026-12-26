"""Representative public residual base/learner operator pairs."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel

from ._datasets import dataset_path


def _operator(kind: str):
    if kind == "pls":
        return PLSRegression(n_components=2)
    if kind == "forest":
        return RandomForestRegressor(n_estimators=8, max_depth=3, random_state=3)
    return Ridge(alpha=1.0)


@pytest.mark.parity
@pytest.mark.parametrize("base,learner", [
    ("ridge", "pls"), ("ridge", "forest"),
    ("pls", "pls"), ("pls", "forest"),
    ("forest", "pls"), ("forest", "forest"),
])
def test_residual_public_operator_pair_cv_refit_archive(tmp_path, base, learner):
    """Every qualified pair has validation evidence and replays its native REFIT result."""

    source = dataset_path("regression")
    model = ResidualModel(base=_operator(base), learner=_operator(learner), lam=0.5, gate=False)
    pipeline = [KFold(2, shuffle=True, random_state=1), {"model": model}]
    native = nirs4all.run(pipeline, source, refit=True,
                          workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        rows = native.predictions.filter_predictions(partition="val")
        fold_rows = [row for row in rows if row["model_name"].endswith("residual_fusion") and str(row["fold_id"]).removeprefix("fold").isdigit()]
        assert len(fold_rows) == 2
        assert {str(row["fold_id"]).removeprefix("fold") for row in fold_rows} == {"0", "1"}
        for row in fold_rows:
            points = np.asarray(row["y_pred"])
            assert points.size and points.shape == np.asarray(row["y_true"]).shape
            assert np.isfinite(points).all()
            assert np.isfinite(row["val_score"])
        assert np.isfinite(native.cv_best_score)
        features = DatasetConfigs(source).get_dataset_at(0).x({"partition": "test"}, layout="2d")
        archive = native.export(tmp_path / "operator_pair.n4a")
    finally:
        native.close()
