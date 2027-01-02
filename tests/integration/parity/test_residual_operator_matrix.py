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
from tests._core_reads import lines

from ._datasets import dataset_path
from .test_ported_a_residual_oof_oracle import _Residual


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
        rows = lines(native, name=f"Residual_{type(model.base).__name__}+{type(model.learner).__name__}", partition="cv")
        fold_rows = [row for row in rows if str(row["fold"]).removeprefix("fold").isdigit()]
        assert len(fold_rows) == 2
        assert {str(row["fold"]).removeprefix("fold") for row in fold_rows} == {"0", "1"}
        for row in fold_rows:
            points = np.asarray(row["predicted"])
            assert points.size and points.shape == np.asarray(row["measured"]).shape
            assert np.isfinite(points).all()
            assert np.isfinite(row["score"])
        assert np.isfinite(native.best.score())
        dataset = DatasetConfigs(source).get_dataset_at(0)
        x, features = (np.asarray(dataset.x({"partition": part}, layout="2d")) for part in ("train", "test"))
        by_hand = _Residual(x, np.ravel(dataset.y({"partition": "train"})), lambda: _operator(base), lambda: _operator(learner), 0.5)
        archive = native.export(tmp_path / "operator_pair.n4a")
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, features).predicted), by_hand.predict(np.arange(len(x)), features), rtol=1e-8)
    finally:
        native.close()
