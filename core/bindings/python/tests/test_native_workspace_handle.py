"""Public project handles with exact DAG inspection and prediction."""

import hashlib
import json
import os
import sqlite3
import zipfile

import numpy as np
import pytest
from nirs4all_core._conformal import calibrate_pipeline
from nirs4all_core._native_pipeline import command
from nirs4all_core._fitted_model import load_model
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._results import save_experiment
from nirs4all_core._workspace import create_workspace, import_workspace, open_workspace
from test_native_pipeline import fixture, saved_run

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    directory = tmp_path_factory.mktemp("experiment")
    results, model = saved_run(directory, "run:trial")
    manifest = json.loads((results / "manifest.json").read_bytes())
    return save_experiment(results, directory / "saved", run_id="run:trial",
                           winner_variant_id=manifest["selected_variant_id"], model_archive=model)


def test_closed_workspace_replays_without_sdk_or_refit(tmp_path, trained, monkeypatch):
    independent = fixture("new.")["dataset"]
    sample_ids = independent["sample_ids"][::-1]
    matrix = independent["sources"][0]["array"]["values"][::-1]
    original = load_model(trained.model_archive).predict(matrix, sample_ids=sample_ids)["outputs"][0]["predictions"][0]
    root = tmp_path / "source"
    native_workspace(root, "create", project_id="trial", experiments=[str(trained.path)])
    with open_workspace(root) as workspace:
        run_id = workspace.runs()[0]["run_id"]
        assert run_id == "run:trial"
        assert workspace.query_predictions(run_id) == trained.predictions()
        local_model = workspace.experiment(run_id).model_archive
        assert local_model.read_bytes() == trained.model_archive.read_bytes()
        session = workspace.session(run_id)
        predicted = session.predict(np.asarray(matrix), sample_ids=sample_ids)
        assert predicted["sample_ids"] == original["sample_ids"] == sample_ids
        assert predicted["y_pred"] == original["values"]
        assert predicted["metadata"]["target_names"] == original["target_names"]
        assert predicted["metadata"]["archive_sha256"] == hashlib.sha256(local_model.read_bytes()).hexdigest()
        assert "archive_path" not in predicted["metadata"]
        assert predicted["shape"] == [12, 1]
        assert predicted["intervals"] == []
        assert native_workspace(workspace.path, "identity")["revision"] == workspace.revision == 1
        archive = workspace.export(tmp_path / "révision 1.n4w")
        with pytest.raises(FileExistsError):
            workspace.export(archive)
    assert session.closed and not local_model.exists()
    with pytest.raises(RuntimeError, match="closed"):
        session.predict(matrix, sample_ids=sample_ids)
    with pytest.raises(RuntimeError, match="closed"):
        workspace.query_predictions(run_id)

    monkeypatch.delenv("N4M_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    with import_workspace(archive, tmp_path / "restored") as restored:
        assert (restored.workspace_id, restored.revision) == (workspace.workspace_id, workspace.revision)
        assert restored.query_predictions(run_id) == trained.predictions()
        assert not (restored.path / "store.sqlite").exists()
        # No variable names the library: the installed package has one.
        assert restored.session(run_id).predict(matrix, sample_ids=sample_ids)["y_pred"] == original["values"]
        digest = restored.runs()[0]["members"]["model.n4a"]["sha256"]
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
    native_workspace(root, "create", project_id="trial", experiments=[str(trained.path)])
    with open_workspace(root, snapshot=True) as handle:
        [run] = handle.runs()
        index = handle.index
        added = native_workspace(root, "append_record", profile="note", record_id="one",
                                 fingerprint="v1", payload_json='{"name":"first"}')
        assert handle.index == index
        assert handle.runs() == [run]
        assert handle.query_predictions(run["run_id"]) == trained.predictions()
        assert handle.experiment(run["run_id"]).predictions() == trained.predictions()
        assert handle.records("note") == []
        assert handle.record("note", "one") is None
        with pytest.raises(RuntimeError, match="revision_conflict"):
            handle.export(tmp_path / "stale.n4w")
        with pytest.raises(RuntimeError, match="revision_conflict"):
            native_workspace(root, "append_record", expected_revision=handle.revision, profile="note",
                             record_id="two", fingerprint="v1", payload_json="{}")
        native_workspace(root, "remove_run", expected_revision=added["revision"],
                         workspace_id=handle.workspace_id, run_id=run["run_id"])
        for read in (lambda: handle.index, handle.runs, lambda: handle.query_predictions(run["run_id"])):
            with pytest.raises(RuntimeError, match="revision_conflict"):
                read()
    with open_workspace(root) as latest:
        assert latest.runs() == []
        assert len(latest.records("note")) == 1


def test_group_publication_rejects_duplicate_complementary_and_incomplete_runs(tmp_path, trained):
    results = save_experiment(trained.path / "results", tmp_path / "result",
                              run_id="run:trial", winner_variant_id=trained.winner_variant_id)
    destination = tmp_path / "work"
    for other in (results, trained):
        with pytest.raises(ValueError, match="Duplicate"):
            native_workspace(destination, "create", project_id="trial", experiments=[str(trained.path), str(other.path)])
        assert not destination.exists()
    with pytest.raises(RuntimeError):
        native_workspace(destination, "create", project_id="trial", experiments=[str(trained.path), str(tmp_path / "absent")])
    assert not destination.exists()
    native_workspace(destination, "create", project_id="trial", experiments=[str(results.path)])
    with open_workspace(destination) as handle:
        assert handle.query_predictions("run:trial") == trained.predictions()
        with pytest.raises(ValueError, match="model_not_retained"):
            handle.session("run:trial")


def test_workspace_refuses_path_escape_and_extra_snapshot_members(tmp_path):
    with create_workspace(tmp_path / "project") as handle:
        archive = handle.export(tmp_path / "bad.n4w")
    with zipfile.ZipFile(archive, "a") as out:
        out.writestr("../escaped", "refused")
    with pytest.raises(RuntimeError):
        import_workspace(archive, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    assert not (tmp_path / "escaped").exists()


def test_snapshot_rechecks_rehashed_scores_against_the_model(tmp_path, trained):
    root = tmp_path / "project"
    native_workspace(root, "create", project_id="trial", experiments=[str(trained.path)])
    with open_workspace(root) as handle:
        [entry] = handle.runs()
    members = entry["members"]

    def replace(name, change):
        digest = members[name]["sha256"]
        obj = json.loads((root / "objects" / digest).read_bytes())
        change(obj)
        encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        (root / "objects" / digest).write_bytes(encoded)
        members[name]["sha256"] = digest
        return digest

    # Add a score outside the displayed metrics so the row links still agree.
    # Even after rehashing, the report must agree with the trained model.
    scores = replace("results/score_set.json", lambda obj: obj["reports"][0]["metrics"].update(bias=1234.5))
    manifest = replace("results/manifest.json", lambda obj: obj.update(score_set_hash=scores))
    entry["sha256"] = replace("experiment.json", lambda obj: obj["results"].update({
        "score_set.json": scores, "manifest.json": manifest}))
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.execute("UPDATE entries SET metadata=? WHERE kind='run'", (json.dumps(entry),))
    archive = tmp_path / "changed.n4w"
    native_workspace(root, "pack", destination=str(archive))
    destination = tmp_path / "restored"
    with pytest.raises(RuntimeError, match="does not close over experiment winner"):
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
    native_workspace(root, "create", project_id="trial", experiments=[str(trained.path)])
    with open_workspace(root) as handle:
        [run_entry] = handle.runs()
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
    archive = tmp_path / "calibrated.n4a"
    with pytest.warns(UserWarning, match="intervals are infinite"):
        calibrate_pipeline(trained.model_archive, fixture("cal."), coverages=[0.8, 0.999],
                           small_sample_policy="unbounded", archive=archive)
    saved = save_experiment(trained.path / "results", tmp_path / "calibrated", run_id="run:trial",
                            winner_variant_id=trained.winner_variant_id, model_archive=archive)
    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="trial", experiments=[str(saved.path)])
    with open_workspace(root) as handle:
        model = handle.experiment("run:trial").model_archive
        options = {"archive": model, "methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:predict"}
        prediction = command("calibrate", options, {"dataset": fixture("independent.")})
        assert [block["coverage"] for block in prediction["results"]] == [0.8, 0.999]
        for block, status in zip(prediction["results"], ("finite", "unbounded"), strict=True):
            assert all(cell["status"] == status for row in block["cells"] for cell in row)
        with pytest.raises(RuntimeError, match="used to calibrate"):
            command("calibrate", options, {"dataset": fixture("cal.")})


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
