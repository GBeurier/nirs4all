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


def test_input_receipts_are_bound_to_the_current_result_without_loading_models(tmp_path, spectra, monkeypatch):
    import joblib

    _, dataset = spectra
    root = tmp_path / "project"

    def run(project, retain):
        return nirs4all.run(
            [KFold(3), StandardScaler(), Ridge()], dataset=dataset, workspace_path=project, retain_inputs=retain,
            save_charts=False, verbose=0,
        )

    with run(root, False) as private, run(root, True) as retained, run(tmp_path / "other", True) as other:
        monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("inspection loaded a model"))
        with WorkspaceStore.open_readonly(root) as store:
            with pytest.raises(ValueError, match="retained inputs"):
                store.retained_input_evidence(private.predictions)
            with pytest.raises(ValueError, match="published workspace runs"):
                store.retained_input_evidence(other.predictions)
            receipts = store.retained_input_evidence(retained.predictions)
            assert len(receipts) == len({row["prediction_id"] for row in receipts}) == 17
            assert len({row["workspace_run"]["run_id"] for row in receipts}) == 1
            assert all(row["has_executable_X_or_spectra"] and "X" not in row for row in receipts)
            assert all(not row["has_predictor_bundle"] and row["input_dataset"]["kind"] == "dataset" for row in receipts)
            ready = [row for row in receipts if row["status"] == "ready_for_spectral_replay"]
            assert len(ready) == 2
            assert all(row["trust_host_state_required"] for row in ready)
            assert ready[0]["predictor_refit"] == ready[1]["predictor_refit"]
            assert len(ready[0]["predictor_refit"]["sha256"]) == 64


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


def test_inputs_are_gathered_by_physical_id_after_relocation(tmp_path, spectra, monkeypatch):
    from nirs4all.pipeline.dagml import workspace_inputs

    capture = workspace_inputs.capture_inputs

    def reversed_io_order(dataset):
        stored = Dataset.from_dict(json.loads(capture(dataset)))
        data = Dataset.from_sources({"X": stored.multimodal.sources["X"].values[::-1]}, sample_ids=stored.sample_ids[::-1])
        return json.dumps(data.to_dict(), allow_nan=False).encode()

    monkeypatch.setattr(workspace_inputs, "capture_inputs", reversed_io_order)
    X, dataset = spectra
    root = tmp_path / "source"
    nirs4all.run([KFold(3), StandardScaler(), Ridge()], dataset=dataset, workspace_path=root, retain_inputs=True, verbose=0)
    project = root.rename(tmp_path / "cold")
    with WorkspaceStore.open_readonly(project) as store:
        assert all("X" not in row for row in store.iter_prediction_records())
        with pytest.raises(ValueError, match="requires load_arrays"):
            list(store.iter_prediction_records(include_inputs=True, load_arrays=False))
        rows = list(store.iter_prediction_records(include_inputs=True))
    assert len(rows) == 17
    for row in rows:
        np.testing.assert_array_equal(row["X"], X[row["sample_indices"]])
        evidence = row["result_metadata"]["robustness_evidence"]
        assert ("predictor_refit" in evidence) is (row["fold_id"] == "final")
    final, = (r for r in rows if r["partition"] == "test" and r["fold_id"] == "final")
    result = nirs4all.load_workspace_predict_result(project, final["prediction_id"])
    assert list(result.sample_ids) == list(final["sample_ids"])
    np.testing.assert_array_equal(result.metadata["X"], X[36:])
    assert result.robustness_evidence == final["result_metadata"]["robustness_evidence"]
    assert result.spectral_replay_evidence_status["has_executable_X_or_spectra"]


def test_missing_observation_refuses_retained_inputs_without_losing_results(tmp_path, spectra, monkeypatch):
    from nirs4all.pipeline.dagml import workspace_inputs

    capture = workspace_inputs.capture_inputs

    def other_observation(dataset):
        stored = Dataset.from_dict(json.loads(capture(dataset)))
        data = Dataset.from_sources({"X": stored.multimodal.sources["X"].values}, sample_ids=[*stored.sample_ids[:-1], "another-id"])
        return json.dumps(data.to_dict(), allow_nan=False).encode()

    monkeypatch.setattr(workspace_inputs, "capture_inputs", other_observation)
    _, dataset = spectra
    root = tmp_path / "project"
    nirs4all.run([KFold(3), Ridge()], dataset=dataset, workspace_path=root, retain_inputs=True, verbose=0)
    with WorkspaceStore.open_readonly(root) as store:
        final, = (r for r in store.iter_prediction_records() if r["partition"] == "test" and r["fold_id"] == "final")
        with pytest.raises(ValueError, match="missing a prediction observation ID"):
            store.get_prediction(final["prediction_id"], load_arrays=True, include_inputs=True)
    with pytest.raises(ValueError, match="missing a prediction observation ID"):
        nirs4all.load_workspace_predict_result(root, final["prediction_id"])


def test_trusted_workspace_replay_checks_the_baseline_before_perturbing(tmp_path, spectra, monkeypatch):
    from nirs4all.pipeline.dagml import general_archive

    X, dataset = spectra
    root = tmp_path / "source"
    nirs4all.run([KFold(3), StandardScaler(), Ridge(alpha=2.5)], dataset=dataset, workspace_path=root, retain_inputs=True, verbose=0)
    with WorkspaceStore.open_readonly(root) as store:
        rows = list(store.iter_prediction_records(include_inputs=True))
    final, = (r for r in rows if r["partition"] == "test" and r["fold_id"] == "final")
    cv, = (r for r in rows if r["partition"] == "test" and r["fold_id"] == "0")
    archive = tmp_path / "run.n4w"
    native_workspace(root, "pack", destination=str(archive), read_only=True)
    project = tmp_path / "closed"
    native_workspace(project, "unpack", archive=str(archive))
    scaler = StandardScaler().fit(X[:36])
    model = Ridge(alpha=2.5).fit(scaler.transform(X[:36]), dataset["train_y"])
    scenarios = [{"kind": "spectral_offset", "severity": 0.125}, {"kind": "spectral_offset", "severity": 0.5}]
    expected = [model.predict(scaler.transform(X[36:] + s["severity"])) for s in scenarios]
    monkeypatch.setattr(Ridge, "fit", lambda *a, **k: pytest.fail("replay refitted the estimator"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *a, **k: pytest.fail("replay refitted preprocessing"))
    read = general_archive._read_general_archive
    loads = []

    def counted(*args, **kwargs):
        loads.append(kwargs["expected_archive_fingerprint"])
        return read(*args, **kwargs)

    monkeypatch.setattr(general_archive, "_read_general_archive", counted)

    def audit(row, **kwargs):
        return nirs4all.robustness_from_workspace_prediction(project, row["prediction_id"], scenarios=scenarios, **kwargs)

    with pytest.raises(ValueError, match="trust_host_state=True"):
        audit(final)
    with pytest.raises(ValueError, match="measured final prediction"):
        audit(cv, trust_host_state=True)
    with pytest.raises(ValueError, match="measured workspace targets"):
        audit(final, trust_host_state=True, y_true=dataset["test_y"][::-1])
    with pytest.raises(ValueError, match="cannot override"):
        audit(final, trust_host_state=True, X=X[36:][::-1])
    assert loads == []
    report = audit(final, trust_host_state=True, save_to_workspace=True, workspace_robustness_id="offset")
    evidence = final["result_metadata"]["robustness_evidence"]
    assert loads == ["sha256:" + evidence["predictor_refit"]["sha256"]]
    for shifted, scenario in zip(expected, report.scenarios, strict=True):
        rmse = np.sqrt(np.mean(np.square(shifted.astype(float) - dataset["test_y"])))
        assert scenario.to_dict()["metrics"]["rmse"] == pytest.approx(rmse, abs=1e-6)
    assert report.metadata["sample_ids"] == list(final["sample_ids"])
    assert report.metadata["spectral_replay"] == {
        "route": "nirs4all.workspace.host_refit", "sample_ids_forwarded": True, "source": "predictor",
    }
    assert report.metadata["workspace_refit"] == {
        "workspace_run": final["result_metadata"]["workspace_run"], "input_dataset": evidence["input_dataset"],
        "predictor_refit": evidence["predictor_refit"], "prediction_id": final["prediction_id"],
    }
    assert nirs4all.load_workspace_robustness_report(project, "offset").to_dict() == report.to_dict()
    before = native_workspace(project, "list", read_only=True)
    predict = general_archive.predict_general_archive
    calls = []

    def drift(*args, **kwargs):
        result = predict(*args, **kwargs)
        calls.append(result)
        result.y_pred = np.nextafter(np.asarray(result.y_pred, dtype=float), np.inf)
        return result

    monkeypatch.setattr(general_archive, "predict_general_archive", drift)
    with pytest.raises(ValueError, match="stored baseline predictions"):
        audit(final, trust_host_state=True, save_to_workspace=True)
    assert len(calls) == 1
    assert native_workspace(project, "list", read_only=True) == before


def test_an_augmented_run_keeps_the_inputs_of_its_original_rows(tmp_path, spectra):
    X, dataset = spectra
    root = tmp_path / "project"
    augmentation = {"sample_augmentation": {"transformers": [StandardScaler()], "count": 2, "random_state": 0}}
    with nirs4all.run([KFold(3), augmentation, Ridge()], dataset=dataset, workspace_path=root, retain_inputs=True, verbose=0) as result:
        with WorkspaceStore.open_readonly(root) as store:
            receipts = {row["prediction_id"]: row for row in store.retained_input_evidence(result.predictions)}
            rows = list(store.iter_prediction_records(include_inputs=True))
    fold_training = [row for row in rows if row["partition"] == "train" and row["fold_id"] in {"0", "1", "2"}]
    assert len(rows) == len(receipts) == 17 and len(fold_training) == 3
    for row in rows:
        missing = receipts[row["prediction_id"]]["missing"]
        if row["prediction_id"] in {item["prediction_id"] for item in fold_training}:
            assert row["n_samples"] == 72 and "X" not in row
            assert "row_aligned_executable_X_or_spectra" in missing
            continue
        # The targets are a function of the spectra, so they show the alignment of the rows.
        np.testing.assert_allclose(row["X"][:, 0] + row["X"][:, 5] - row["X"][:, 8], np.ravel(row["y_true"]), rtol=1e-5)
        assert missing == ([] if row["fold_id"] == "final" else ["predictor_bundle"])
    final, = (row for row in rows if row["partition"] == "test" and row["fold_id"] == "final")
    np.testing.assert_array_equal(final["X"], X[36:])
