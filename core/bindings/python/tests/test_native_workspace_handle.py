"""Public project handles with exact DAG inspection and prediction."""

import hashlib
import json
import os
import shutil
import sqlite3
import zipfile

import numpy as np
import pytest
from nirs4all_core._conformal import _on_dataset, calibrate_pipeline
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import command
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._results import open_results
from nirs4all_core._sdk import Sdk
from nirs4all_core._workspace import create_workspace, import_workspace, open_workspace
from reads import everything
from test_native_pipeline import fixture, saved_run

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    directory = tmp_path_factory.mktemp("experiment")
    return saved_run(directory, "run:trial")


def project(root, *folders):
    native_workspace(root, "create", project_id="trial", folders=[str(folder) for folder in folders])


def model_name(folder):
    (path,) = (folder / "models").iterdir()
    return f"models/{path.name}"


def without_model(folder, target):
    """A copy of results without their model file."""
    shutil.copytree(folder, target)
    (target / model_name(folder)).unlink()
    return target


def test_closed_workspace_replays_without_sdk_or_refit(tmp_path, trained, monkeypatch):
    folder, model = trained
    independent = fixture("new.")["dataset"]
    sample_ids = independent["sample_ids"][::-1]
    matrix = np.array(independent["sources"][0]["array"]["values"][::-1])
    original = load_model(model, Sdk()).predict(matrix, sample_ids)
    run = everything(open_results(folder))
    root = tmp_path / "source"
    project(root, folder)
    with open_workspace(root) as workspace:
        results = workspace.results()
        assert list(results.runs["run"]) == ["run:trial"]
        np.testing.assert_equal(everything(results), run)
        predicted = results.best.predict(matrix, sample_ids)
        assert predicted.sample_ids.tolist() == original.sample_ids.tolist() == sample_ids
        np.testing.assert_array_equal(predicted.predicted, original.predicted)
        assert predicted.targets == original.targets
        assert predicted.predicted.shape == (12,)
        assert len(predicted.intervals) == 0
        assert native_workspace(workspace.path, "identity")["revision"] == workspace.revision == 1
        archive = workspace.export(tmp_path / "révision 1.n4w")
        with pytest.raises(FileExistsError):
            workspace.export(archive)
    with pytest.raises(RuntimeError, match="closed"):
        workspace.results()

    monkeypatch.delenv("N4M_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    with import_workspace(archive, tmp_path / "restored") as restored:
        assert (restored.workspace_id, restored.revision) == (workspace.workspace_id, workspace.revision)
        again = restored.results(run="run:trial")
        np.testing.assert_equal(everything(again), run)
        assert not (restored.path / "store.sqlite").exists()
        # No variable names the library: the installed package has one.
        np.testing.assert_array_equal(again.best.predict(matrix, sample_ids).predicted, original.predicted)
        digest = restored.index()["runs"][0]["members"][model_name(folder)]
    (restored.path / "objects" / digest).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="object_integrity"):
        open_workspace(restored.path)


def test_fresh_open_returns_verified_snapshot_even_if_a_writer_commits_before_return(tmp_path, monkeypatch):
    from nirs4all_core import _workspace

    root = tmp_path / "project"
    native_workspace(root, "create", project_id="writer")
    operations = []

    def commit_after_catalog(path, operation, **options):
        snapshot = native_workspace(path, operation, **options)
        operations.append(operation)
        if operation == "list":
            native_workspace(path, "append_record", profile="note", record_id="one",
                             fingerprint="v1", payload_json='{"name":"first"}')
        return snapshot

    with monkeypatch.context() as scoped:
        scoped.setattr(_workspace, "native_workspace", commit_after_catalog)
        pinned = open_workspace(root)
    with pinned:
        assert operations == ["list"]
        assert pinned.revision == 0
        with pytest.raises(RuntimeError, match="revision_conflict"):
            pinned.records("note")
    with open_workspace(root) as latest:
        assert latest.revision == 1
        assert [row["record_id"] for row in latest.records("note")] == ["one"]


def test_handles_pin_identity_and_revision_before_writing_an_archive(tmp_path):
    root, archive = tmp_path / "project", tmp_path / "copy.n4w"
    with create_workspace(root) as handle:
        native_workspace(root, "append_record", profile="note", record_id="one",
                         fingerprint="v1", payload_json='{"name":"first"}')
        with pytest.raises(RuntimeError, match="revision_conflict"):
            handle.export(archive)
        assert not archive.exists()
    with open_workspace(root) as handle:
        root.rename(tmp_path / "original")
        native_workspace(root, "create", project_id="workspace")
        native_workspace(root, "append_record", profile="note", record_id="one",
                         fingerprint="v1", payload_json='{"name":"other"}')
        with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
            handle.export(archive)
        assert not archive.exists()


def test_a_snapshot_handle_keeps_its_state_until_a_run_is_removed(tmp_path, trained):
    root = tmp_path / "project"
    project(root, trained[0])
    with open_workspace(root, snapshot=True) as handle:
        results, index = handle.results(), handle.index()
        added = native_workspace(root, "append_record", profile="note", record_id="one",
                                 fingerprint="v1", payload_json='{"name":"first"}')
        assert handle.index() == index and len(index["runs"]) == 1
        np.testing.assert_equal(everything(results), everything(open_results(trained[0])))
        assert handle.records("note") == []
        assert handle.record("note", "one") is None
        np.testing.assert_equal(everything(handle.results()), everything(results))
        with pytest.raises(RuntimeError, match="revision_conflict"):
            handle.export(tmp_path / "stale.n4w")
        with pytest.raises(RuntimeError, match="revision_conflict"):
            native_workspace(root, "append_record", expected_revision=handle.revision, profile="note",
                             record_id="two", fingerprint="v1", payload_json="{}")
        native_workspace(root, "remove_run", expected_revision=added["revision"],
                         workspace_id=handle.workspace_id, run="run:trial")
        for read in (handle.index, lambda: handle.records("note"), handle.results):
            with pytest.raises(RuntimeError, match="revision_conflict"):
                read()
    with open_workspace(root) as latest:
        assert len(latest.results().runs) == 0
        assert len(latest.records("note")) == 1


def test_a_workspace_appears_with_all_its_folders_or_not_at_all(tmp_path, trained):
    folder, _ = trained
    reports = without_model(folder, tmp_path / "reports")
    with pytest.raises(RuntimeError):
        project(tmp_path / "work", folder, tmp_path / "absent")
    assert not (tmp_path / "work").exists()
    # The same run twice is one run, with the model that one of the folders has.
    for name, folders in (("same", (folder, folder)), ("model last", (reports, folder)), ("model first", (folder, reports))):
        project(tmp_path / name, *folders)
        (entry,) = native_workspace(tmp_path / name, "list")["result"]["runs"]
        assert model_name(folder) in entry["members"]
    project(tmp_path / "work", reports)
    with open_workspace(tmp_path / "work") as handle:
        results = handle.results(run="run:trial")
        np.testing.assert_equal(everything(results), everything(open_results(folder)))
        with pytest.raises(ValueError, match="cannot predict new samples"):
            results.best.predict(np.array(fixture()["dataset"]["sources"][0]["array"]["values"]))


def test_workspace_refuses_path_escape_and_extra_snapshot_members(tmp_path):
    with create_workspace(tmp_path / "project") as handle:
        archive = handle.export(tmp_path / "bad.n4w")
    with zipfile.ZipFile(archive, "a") as out:
        out.writestr("../escaped", "refused")
    with pytest.raises(RuntimeError):
        import_workspace(archive, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    assert not (tmp_path / "escaped").exists()


@pytest.mark.parametrize("change", [
    lambda entry: entry["best"].update(value=entry["best"]["value"] / 2),
    lambda entry: entry["best"].update(name="Another model"),
    lambda entry: entry.update(n_models=3),
    lambda entry: entry.update(dataset_id="0" * 64),
], ids=["score", "model", "count", "dataset"])
def test_an_import_compares_the_catalogue_with_the_files(tmp_path, trained, change):
    root = tmp_path / "project"
    project(root, trained[0])
    (entry,) = native_workspace(root, "list")["result"]["runs"]
    # The objects and their digests agree: only the catalogue says something else.
    change(entry)
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.execute("UPDATE entries SET metadata=? WHERE kind='run'", (json.dumps(entry),))
    db.close()
    archive, destination = tmp_path / "changed.n4w", tmp_path / "restored"
    native_workspace(root, "pack", path=str(archive))
    with pytest.raises(RuntimeError, match="is not the one of its files"):
        import_workspace(archive, destination)
    assert not destination.exists()


@pytest.mark.parametrize("statement", [
    "CREATE TABLE foreign_table(name TEXT)",
    "INSERT INTO workspace VALUES('other', 'project')",
    "CREATE TRIGGER foreign_trigger AFTER INSERT ON entries BEGIN DELETE FROM entries; END",
])
def test_snapshot_rejects_foreign_catalog_structure(tmp_path, statement):
    root = tmp_path / "workspace"
    with create_workspace(root) as handle:
        with sqlite3.connect(root / "catalog.sqlite") as db:
            db.execute(statement)
        with pytest.raises(RuntimeError, match="unsupported_workspace_catalog"):
            handle.export(tmp_path / "invalid.n4w")
    assert not (tmp_path / "invalid.n4w").exists()


def test_records_are_pinned_and_preserve_host_json_and_links(tmp_path, trained):
    root = tmp_path / "original"
    project(root, trained[0])
    with open_workspace(root) as handle:
        (run_entry,) = handle.index()["runs"]
        assert handle.record("note", "first") is None
        assert handle.records("note") == []
        link = {"kind": "run", "run_id": run_entry["run_id"], "sha256": run_entry["sha256"]}
        payload = '{"owner":"Mélanie", "id":9007199254740993}'
        for key in ("first", "second"):
            native_workspace(root, "append_record", profile="note", record_id=key, fingerprint="v1",
                             references=[link], payload_json=payload)
        with pytest.raises(RuntimeError, match="revision_conflict"):
            handle.record("note", "first")
    with open_workspace(root) as handle:
        archive = handle.export(tmp_path / "valid.n4w")
    with import_workspace(archive, tmp_path / "new") as restored:
        item = restored.record("note", "first")
        assert item["payload_json"] == payload
        assert item["references"] == [link]
        assert restored.records("note", offset=1, limit=1) == [item]
        assert [x["record_id"] for x in restored.records("note")] == ["second", "first"]


def test_workspace_retains_the_calibration_with_the_model(tmp_path, trained):
    folder, model = trained
    archive, saved = tmp_path / "calibrated.n4a", tmp_path / "calibrated"
    with pytest.warns(UserWarning, match="intervals are infinite"):
        calibration = calibrate_pipeline(model, fixture("cal."), coverages=[0.8, 0.999], small_sample_policy="unbounded", archive=archive)
    shutil.copytree(folder, saved)
    shutil.copy(archive, saved / model_name(folder))
    # The run knows its model file by its digest, so another file in its place is noticed.
    with pytest.raises(RuntimeError, match="is not the model file of this run"):
        project(tmp_path / "refused", saved)
    run = json.loads((saved / "run.json").read_bytes())
    run["model_files"][model_name(folder)] = hashlib.sha256(archive.read_bytes()).hexdigest()
    (saved / "run.json").write_text(json.dumps(run))
    project(tmp_path / "workspace", saved)
    native_workspace(tmp_path / "workspace", "export_run", run="run:trial", destination=str(tmp_path / "exported"))
    options = {"archive": tmp_path / "exported" / model_name(folder), "methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:predict"}
    prediction = command("calibrate", options, {"dataset": fixture("independent.")})
    assert [block["coverage"] for block in prediction["results"]] == [0.8, 0.999]
    for block, status in zip(prediction["results"], ("finite", "unbounded"), strict=True):
        assert all(cell["status"] == status for row in block["cells"] for cell in row)
    # The file names no calibration sample, and says so. The calibration that the user has names them.
    assert any("does not name its calibration samples" in told for told in prediction["warnings"])
    with pytest.raises(ValueError, match="used to calibrate"):
        _on_dataset(load_model(model, Sdk()), fixture("cal."), None, None, None, None, calibration=calibration)


@pytest.mark.parametrize("snapshot", [False, True])
def test_writes_pass_the_revision_even_for_snapshot_handles(tmp_path, snapshot):
    root = tmp_path / "workspace"
    recipe = ["n4m:preprocessing.scatter.snv"]
    with create_workspace(root) as writer, create_workspace(tmp_path / "other") as other:
        writer.save_recipe("one", recipe)
        other.save_recipe("three", recipe)
        with open_workspace(root, snapshot=snapshot) as stale:
            writer.save_recipe("two", recipe)
            for write, args in (
                (stale.merge, (other,)),
                (stale.save_recipe, ("three", recipe)), (stale.remove_recipe, ("one",)),
            ):
                with pytest.raises(RuntimeError, match="revision_conflict"):
                    write(*args)
