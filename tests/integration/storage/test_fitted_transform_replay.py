"""Cross-check fitted preprocessing and target restoration on every chain reader."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.manifold import MDS
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

import nirs4all
from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore
from tests._legacy_store.workspace_store import WorkspaceStore as PublishedStore

pytestmark = pytest.mark.sklearn

X = np.arange(16.0).reshape(8, 2)


def _run_and_replay(project: Path, fresh: np.ndarray, steps: list[Any], y: np.ndarray) -> np.ndarray:
    """Train the steps and a Ridge in a workspace, then predict with the stored chain."""
    nirs4all.run([*steps, Ridge()], (X, y), workspace_path=project, save_charts=False, verbose=0).close()
    with WorkspaceStore.open_readonly(project) as store:
        (chain,) = store.query_chain_summaries().to_dicts()
        return np.asarray(store.replay_chain(chain["chain_id"], fresh, trust_host_state=True))


def _replay_archive(project: Path, fresh: np.ndarray, transforms: list[Any], target: bool, model: Ridge) -> np.ndarray:
    """Predict with an archive of these fitted objects, written by the store of nirs4all 1.10.0."""
    with PublishedStore(project) as store:
        run = store.begin_run("predict", {}, [{"name": "synthetic"}])
        configs = [{"y_processing" if target else "transform": type(t).__name__} for t in transforms]
        pipeline = store.begin_pipeline(run, "predict", [*configs, {"model": "Ridge"}], [], "synthetic", "hash")
        shared = {str(i): [store.save_artifact(t, type(t).__name__, "transformer", "joblib")] for i, t in enumerate(transforms, start=1)}
        fitted = store.save_artifact(model, "Ridge", "model", "joblib")
        idx = len(transforms) + 1
        chain = store.save_chain(pipeline, [{"step_idx": i} for i in range(1, idx + 1)], idx, "Ridge", "", "per_fold", {"fold_final": fitted}, shared)
        archive = store.export_chain(chain, project / "model.n4a")
    with BundleLoader(archive) as loader:
        return np.asarray(loader.predict(fresh))


@pytest.mark.parametrize("route", ["store", "n4a"])
@pytest.mark.parametrize("target", [False, True])
def test_prediction_refuses_non_replayable_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, target: bool) -> None:
    """A run refuses the step before it trains, the reader of an archive before it predicts."""
    project, y = tmp_path / "workspace", X[:, 0]
    model = Ridge().fit(X, y)
    # Equal input and output widths make silent omission indistinguishable by shape.
    transformer = Normalizer().fit(X[:, :1]) if target else MDS(n_components=2, n_init=1, random_state=1).fit(X)
    monkeypatch.setattr(MDS, "fit_transform", lambda *args, **kwargs: pytest.fail("MDS was fitted"))
    if not target:
        monkeypatch.setattr(Ridge, "predict", lambda *args, **kwargs: pytest.fail("Prediction skipped an unsupported feature step"))
    if route == "store":
        monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("The run skipped an unsupported step"))
        with pytest.raises(RtError, match="inverse_transform.*Normalizer has none" if target else "MDS.*needs fit/transform"):
            _run_and_replay(project, X[::-1], [{"y_processing": transformer} if target else transformer], y)
        if project.exists():
            with WorkspaceStore.open_readonly(project) as store:
                assert store.query_chain_summaries().is_empty()
    else:
        with pytest.raises(TypeError, match="Normalizer.*inverse_transform" if target else "MDS.*transform"):
            _replay_archive(project, X[::-1], [transformer], target, model)


@pytest.mark.parametrize("route", ["store", "n4a"])
def test_prediction_inverts_all_target_stages_in_reverse_order(tmp_path: Path, route: str) -> None:
    project, y = tmp_path / "workspace", (30 + X[:, 0] ** 2).reshape(-1, 1)
    first = StandardScaler().fit(y)
    second = MinMaxScaler().fit(first.transform(y))
    spectra = np.float32 if route == "store" else np.float64  # A dataset holds its spectra in 32 bits.
    model = Ridge().fit(X.astype(spectra), second.transform(first.transform(y)).ravel())
    fresh = X[::-1] + 0.125
    scaled = model.predict(fresh.astype(spectra)).astype(np.float64).reshape(-1, 1)
    expected = first.inverse_transform(second.inverse_transform(scaled)).ravel()
    if route == "store":
        steps = [{"y_processing": StandardScaler()}, {"y_processing": MinMaxScaler()}]
        actual = _run_and_replay(project, fresh, steps, y.ravel())
    else:
        with patch.object(Ridge, "fit", side_effect=AssertionError("Replay fitted a model")):
            actual = _replay_archive(project, fresh, [first, second], True, model)
    np.testing.assert_allclose(np.ravel(actual), expected, rtol=0, atol=1e-12)
