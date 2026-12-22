"""Materialized inputs remain independent of fitted state and source files."""

import hashlib
import json

import numpy as np
import pytest
from nirs4all_core import native_workspace
from nirs4all_io import Dataset
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore


@pytest.fixture
def spectra():
    rng = np.random.default_rng(108)
    X = rng.normal(size=(48, 12)).astype(np.float32)
    y = X[:, 0] + X[:, 5] - X[:, 8]
    return X, {"train_x": X[:36], "train_y": y[:36], "test_x": X[36:], "test_y": y[36:]}


@pytest.mark.parametrize("save_artifacts", [False, True])
def test_inputs_are_linked_to_the_experiment_in_one_revision(tmp_path, spectra, save_artifacts):
    root = tmp_path / "project"
    X, dataset = spectra
    expected = X.copy()
    nirs4all.run(
        [KFold(3), StandardScaler(), Ridge()], dataset=dataset, workspace_path=root, retain_inputs=True,
        save_artifacts=save_artifacts, save_charts=False, verbose=0,
    )
    X.fill(-999)
    project = native_workspace(root, "list", read_only=True)
    assert project["revision"] == 1
    entry, = project["result"]["datasets"]
    run, = project["result"]["runs"]
    assert run["model_retained"] is save_artifacts
    record, = project["result"]["records"]
    assert record["references"] == [
        {"kind": "run", "run_id": run["run_id"], "sha256": run["sha256"]},
        {"kind": "dataset", "dataset_id": entry["dataset_id"], "sha256": entry["sha256"]},
    ]
    path = tmp_path / "inputs.json"
    native_workspace(root, "export_dataset", dataset_id=entry["dataset_id"], destination=str(path), read_only=True)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    source = Dataset.from_dict(json.loads(raw)).multimodal.sources["X"]
    assert source.values.dtype == expected.dtype
    np.testing.assert_array_equal(source.values, expected)
    assert source.feature_names == tuple(f"feature_{i}" for i in range(12))
    assert not any(source.axis_units.values())
    with WorkspaceStore.open_readonly(root) as store:
        rows = list(store.iter_prediction_records())
    assert len(rows) == 17
    for row in rows:
        assert [source.sample_ids[i] for i in row["sample_indices"]] == list(row["sample_ids"])


def test_inputs_are_private_by_default_and_require_boolean_consent(tmp_path, spectra, monkeypatch):
    root = tmp_path / "project"
    _, dataset = spectra
    nirs4all.run([KFold(3), Ridge()], dataset=dataset, workspace_path=root, verbose=0)
    before = native_workspace(root, "list", read_only=True)
    assert "datasets" not in before["result"]
    assert [ref["kind"] for ref in before["result"]["records"][0]["references"]] == ["run"]
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("invalid request must not fit"))
    with pytest.raises(TypeError, match="retain_inputs must be a bool"):
        nirs4all.run([KFold(3), Ridge()], dataset=dataset, workspace_path=root, retain_inputs="false", verbose=0)
    assert native_workspace(root, "list", read_only=True) == before


@pytest.mark.parametrize("unit", ["nm", "cm-1"])
def test_retention_preserves_original_coordinates_and_units(tmp_path, spectra, unit):
    from nirs4all.data.dataset import SpectroDataset

    root = tmp_path / "project"
    X, _ = spectra
    axis = 1600.25 - np.arange(X.shape[1]) * 2.5
    data = SpectroDataset("spectra")
    data.add_samples(X, {"partition": "train"}, headers=[str(x) for x in axis], header_unit=unit)
    data.add_targets(X[:, 0] + X[:, 1])
    nirs4all.run([KFold(3), Ridge()], dataset=data, workspace_path=root, retain_inputs=True, save_artifacts=False, verbose=0)
    entry, = native_workspace(root, "list", read_only=True)["result"]["datasets"]
    path = tmp_path / "inputs.json"
    native_workspace(root, "export_dataset", dataset_id=entry["dataset_id"], destination=str(path), read_only=True)
    source = Dataset.from_dict(json.loads(path.read_bytes())).multimodal.sources["X"]
    assert source.representation_id == "signal_1d"
    assert source.axis_units["wavelength"] == unit
    np.testing.assert_array_equal(source.axis_coordinates["wavelength"], axis)
    np.testing.assert_array_equal(source.values, X)
