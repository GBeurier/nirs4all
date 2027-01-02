"""General Python API workflows execute on DAG-ML without implicit legacy."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all


@pytest.mark.parametrize("input_form", ["tuple", "mapping", "spectro"])
@pytest.mark.parametrize("scale_target", [False, True])
def test_default_general_run_accepts_historical_inputs(input_form, scale_target, tmp_path):
    rng = np.random.default_rng(37)
    X = rng.normal(size=(24, 6))
    y = X @ np.arange(1.0, 7.0) + rng.normal(scale=0.05, size=24)
    if input_form == "spectro":
        from nirs4all.data import SpectroDataset

        dataset = SpectroDataset("general-api")
        dataset.add_samples(X[:18], {"partition": "train"})
        dataset.add_targets(y[:18])
        dataset.add_samples(X[18:], {"partition": "test"})
        dataset.add_targets(y[18:])
    else:
        dataset = (X, y) if input_form == "tuple" else {"X": X, "y": y}
    pipeline = [MinMaxScaler()]
    if scale_target:
        pipeline.append({"y_processing": MinMaxScaler()})
    pipeline.extend([KFold(3), {"model": PLSRegression(2)}])
    with nirs4all.run(pipeline, dataset, verbose=0, workspace_path=tmp_path) as result:
        assert len(result.models) > 0
        assert np.isfinite(result.best.score())


def test_general_memory_only_request_does_not_open_workspace(monkeypatch, tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.delenv("N4A_NATIVE_RESULTS", raising=False)
    X = np.random.default_rng(2).normal(size=(18, 6))
    with nirs4all.run([KFold(3), PLSRegression(2)], (X, X[:, 0]), verbose=0, save_artifacts=False) as result:
        assert result.best.refitted
    assert not list(folder.iterdir())


