"""Archives exported by published versions still predict what those versions predicted.

``tests/fixtures/published_archives/make_archives.py`` made the archives with the published
packages. ``expected.npz`` holds the predictions of the exporting version. Never replace it with
values of the current version: a difference here is a regression.
"""

import hashlib
import importlib.util
import json
import zlib
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from nirs4all_core import write_n4a_file

import nirs4all
from nirs4all.data.dataset import SpectroDataset

ROOT = Path(__file__).parents[1] / "fixtures" / "published_archives"


def _load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"published_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load(ROOT / "make_archives.py")
cohorts = _load(ROOT / "cohorts.py")


def _expected(version: str, name: str) -> np.ndarray:
    with np.load(ROOT / version / "expected.npz") as values:
        return values[name]


def _assert_same(actual: Any, expected: np.ndarray) -> None:
    actual = np.asarray(actual)
    if expected.dtype.kind == "U":
        assert actual.astype(str).tolist() == expected.tolist()
    else:
        # The models compute in float32, whose last digit depends on the CPU.
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("name", make.DAG)
def test_archives_of_1_10_predict_the_same_values(name: str) -> None:
    rows = make.new_rows(make.DAG[name][1])
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows).y_pred, _expected("1.10.0", f"{name}/y_pred"))


@pytest.mark.parametrize("name", ["learned_target_bins", "native_target_bins"])
def test_new_measurements_have_the_classes_of_1_10(name: str) -> None:
    result = nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", make.new_rows({}))
    scoring = result.scoring_targets(make.MEASURED)
    np.testing.assert_array_equal(scoring["values"], _expected("1.10.0", f"{name}/scoring"))
    assert scoring["task_type"] == "multiclass_classification" and set(scoring["values"][scoring["validity_mask"]]) == {0, 1, 2}


def test_a_transferred_model_of_1_10_predicts_the_same_values() -> None:
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / "transferred.n4a", make.new_rows({})).y_pred, _expected("1.10.0", "transferred/y_pred"))


@pytest.mark.parametrize("name", ["aom_regressor", "aom_role", "bipls", "sweep_aom", "sweep_robust", "sweep_cppls", "tuned_branches"])
def test_the_models_of_n4m_in_1_10_predict(name: str) -> None:
    """The exporting version stored no predictions of these models. They follow the target of the rows."""
    rows = make.wide_spectra(2)[: make.NEW]
    assert np.corrcoef(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows).y_pred, rows[:, [5, 20]] @ [3, -2])[0, 1] > 0.98


def test_a_multimodal_archive_of_1_10_predicts_the_same_values() -> None:
    rows = cohorts.four_modalities(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "multimodal_early_fusion.n4a", rows)
    _assert_same(result.y_pred, _expected("1.10.0", "multimodal_early_fusion/y_pred"))


@pytest.mark.torch
def test_a_torch_stack_of_1_10_predicts_the_same_values() -> None:
    pytest.importorskip("torch")
    rows = cohorts.four_small_sources(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "torch_late_fusion.n4a", rows)
    _assert_same(result.y_pred[:, None], _expected("1.10.0", "torch_late_fusion/y_pred"))


def test_the_files_of_the_native_engine_of_1_10_predict_the_same_values() -> None:
    rows, names = make.spectra(50, make.NEW), [f"new{at}" for at in range(make.NEW)]
    result = nirs4all.predict(ROOT / "1.10.0" / "native_engine.n4a", rows, sample_ids=names)
    _assert_same(result.y_pred, _expected("1.10.0", "native_engine/y_pred").ravel())
    assert result.sample_ids == names
    result = nirs4all.predict(ROOT / "1.10.0" / "canonical.n4a", {"record": make.record(rows, None, "predict"), "partition": "predict"})
    _assert_same(result.y_pred, _expected("1.10.0", "canonical/y_pred").ravel())
    assert result.sample_ids == [f"predict{at}" for at in range(make.NEW)]


@pytest.mark.parametrize("name", ["preprocessing", "native_engine"])
def test_a_session_of_a_1_10_archive_keeps_what_it_read(name: str, tmp_path: Path) -> None:
    path = tmp_path / "model.n4a"
    path.write_bytes((ROOT / "1.10.0" / f"{name}.n4a").read_bytes())
    session = nirs4all.load_session(path)
    path.write_bytes(b"another file")
    rows = make.new_rows({})
    _assert_same(session.predict(rows).y_pred, _expected("1.10.0", f"{name}/y_pred").ravel())
    _assert_same(nirs4all.predict(session.save(tmp_path / "copy.n4a"), rows).y_pred, _expected("1.10.0", f"{name}/y_pred").ravel())
    with pytest.raises(ValueError, match="not a model"):
        nirs4all.load_session(path)


def test_inspection_loads_no_object_of_a_1_10_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nirs4all.archive_1_10._Reader", None)
    manifest = nirs4all.inspect_n4a(ROOT / "1.10.0" / "preprocessing.n4a")["readability"]["manifest"]
    assert "host/bundle_manifest.json" in {member["path"] for member in manifest["members"]}


def test_1_10_archives_predict_only() -> None:
    archive = ROOT / "1.10.0" / "preprocessing.n4a"
    for call in (lambda: nirs4all.retrain(archive, make.RETRAIN_DATA), lambda: nirs4all.explain(archive, make.new_rows({})), lambda: nirs4all.load_session(archive).retrain(make.RETRAIN_DATA)):
        with pytest.raises(ValueError, match="nirs4all 1.11 or later"):
            call()


def test_a_missing_metadata_column_is_named() -> None:
    with pytest.raises(ValueError, match="needs the metadata column 'site'"):
        nirs4all.predict(ROOT / "1.10.0" / "model_per_site.n4a", make.new_rows({}))


def test_a_changed_model_of_1_10_is_refused_before_it_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nirs4all.archive_1_10._Reader", None)
    changed = tmp_path / "changed.n4a"
    with ZipFile(ROOT / "1.10.0" / "scaled_target.n4a") as source, ZipFile(changed, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            target.writestr(name, zlib.compress(zlib.decompress(content), 1) if name.endswith(".joblib") and content[:1] == b"x" else content + b" " * name.endswith(".joblib"))
    with pytest.raises(ValueError, match="is not the one that nirs4all wrote"):
        nirs4all.predict(changed, np.zeros((2, 5)))


def test_a_large_description_of_a_1_10_model_is_read(tmp_path: Path) -> None:
    """1.10 wrote the wavelengths and the metadata of a dataset in the description: more than 1 MiB for a large one."""
    member, large = "host/bundle_manifest.json", tmp_path / "large.n4a"
    with ZipFile(ROOT / "1.10.0" / "scaled_target.n4a") as source, ZipFile(large, "w") as target:
        described = json.dumps(json.loads(source.read(member)) | {"padding": "x" * 2**20}).encode()
        container = json.loads(source.read("manifest.json"))
        for entry in container["members"]:
            if entry["path"] == member:
                entry |= {"byte_length": len(described), "sha256": hashlib.sha256(described).hexdigest()}
        for name in source.namelist():
            target.writestr(name, {"manifest.json": json.dumps(container), member: described}.get(name) or source.read(name))
    _assert_same(nirs4all.predict(large, make.new_rows({})).y_pred, _expected("1.10.0", "scaled_target/y_pred"))


@pytest.mark.parametrize("use", [
    lambda path: nirs4all.predict(path, np.zeros((2, 4))), nirs4all.load_session,
    lambda path: nirs4all.retrain(path, (np.zeros((6, 4)), np.arange(6.0))), nirs4all.inspect_n4a,
], ids=["predict", "load_session", "retrain", "inspect"])
def test_a_model_of_web_says_that_it_opens_only_there(tmp_path: Path, use: Any) -> None:
    path, payload, member, feature = tmp_path / "web.n4a", b'{"format": "nirs4all-web/n4a"}', "host/bundle.json", "nirs4all-web-host@1"
    digest, owner, kind = hashlib.sha256(payload).hexdigest(), "nirs4all.web-host", "nirs4all.web-host.bundle"
    identity = {"owner": owner, "schema": kind, "schema_version": 1, "fingerprint_profile": "sha256.raw.v1", "fingerprint": digest}
    write_n4a_file(path, json.dumps({
        "schema": "nirs4all.n4a.container.v1", "schema_version": 1, "minimum_reader_version": 1, "container_id": "container:nirs4all.web-host.1",
        "required_features": [feature], "physical_profile": "zip-stored.v1", "links": [],
        "members": [{"path": member, "byte_length": len(payload), "sha256": digest}],
        "artifacts": [{"id": member, "kind": "model", "owner": owner, "content_type": {"id": kind, "version": 1}, "identity": identity,
                       "storage": {"kind": "embedded", "root_member": member, "member_paths": [member]}, "requirements": None}],
        "entrypoints": [{"id": "host-predict", "owner": owner, "operation": "host.predict", "root_artifact": member, "input_artifacts": [],
                         "required_features": [feature], "requirements": None}],
    }), [(member, payload)])
    with pytest.raises(ValueError, match=r"web\.n4a` was saved by nirs4all Web and opens only there"):
        use(path)
