"""Cross-check fitted preprocessing and target restoration on every chain reader."""

import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.manifold import MDS
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

pytestmark = pytest.mark.sklearn


def _replay(tmp_path: Path, route: str, X: np.ndarray, transforms: list[Any], target: bool, model: Ridge) -> np.ndarray:
    with WorkspaceStore(tmp_path / "workspace") as store:
        run = store.begin_run("predict", {}, [{"name": "synthetic"}])
        configs = [{"y_processing" if target else "transform": type(t).__name__} for t in transforms]
        pipeline = store.begin_pipeline(run, "predict", [*configs, {"model": "Ridge"}], [], "synthetic", "hash")
        shared = {
            str(i): [store.save_artifact(t, type(t).__name__, "transformer", "joblib")]
            for i, t in enumerate(transforms, start=1)
        }
        fitted = store.save_artifact(model, "Ridge", "model", "joblib")
        idx = len(transforms) + 1
        steps = [{"step_idx": i} for i in range(1, idx + 1)]
        chain = store.save_chain(pipeline, steps, idx, "Ridge", "", "per_fold", {"fold_final": fitted}, shared)
        if route == "store":
            return np.asarray(store.replay_chain(chain, X))
        path = store.export_chain(chain, tmp_path / f"model.{route}", format=route)
        if route == "n4a":
            with BundleLoader(path) as loader:
                return np.asarray(loader.predict(X))
        return np.asarray(runpy.run_path(str(path))["predict"](X))


@pytest.mark.parametrize("route", ["store", "n4a", "n4a.py"])
@pytest.mark.parametrize("target", [False, True])
def test_prediction_refuses_non_replayable_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, target: bool) -> None:
    X = np.arange(16.0).reshape(8, 2)
    model = Ridge().fit(X, X[:, 0])
    # Equal input and output widths make silent omission indistinguishable by shape.
    transformer = Normalizer().fit(X[:, :1]) if target else MDS(n_components=2, n_init=1, random_state=1).fit(X)
    monkeypatch.setattr(MDS, "fit_transform", lambda *args, **kwargs: pytest.fail("Prediction refitted MDS"))
    if not target:
        monkeypatch.setattr(Ridge, "predict", lambda *args, **kwargs: pytest.fail("Prediction skipped an unsupported feature step"))
    with pytest.raises(TypeError, match="Normalizer.*inverse_transform" if target else "MDS.*transform"):
        _replay(tmp_path, route, X[::-1], [transformer], target, model)


@pytest.mark.parametrize("route", ["store", "n4a", "n4a.py"])
def test_prediction_inverts_all_target_stages_in_reverse_order(tmp_path: Path, route: str) -> None:
    X = np.arange(16.0).reshape(8, 2)
    y = (30 + X[:, 0] ** 2).reshape(-1, 1)
    first = StandardScaler().fit(y)
    second = MinMaxScaler().fit(first.transform(y))
    model = Ridge().fit(X, second.transform(first.transform(y)).ravel())
    fresh = X[::-1] + 0.125
    expected = first.inverse_transform(second.inverse_transform(model.predict(fresh).reshape(-1, 1))).ravel()
    actual = _replay(tmp_path, route, fresh, [first, second], True, model)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
