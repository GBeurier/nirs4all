"""Native publication survives conflicts and producer death."""

import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from nirs4all_core import (
    native_workspace,
    native_workspace_capabilities,
    open_workspace,
    run_multimodal,
)
from test_native_multimodal import ragged_fixture

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


def test_native_project_never_imports_or_reconstructs_an_sdk_store(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    marker = source / "store.sqlite"
    marker.write_bytes(b"private host data")
    root = tmp_path / "project"
    target = tmp_path / "destination"
    capabilities = native_workspace_capabilities()["operations"]
    for name, fields in [
        ("copy_sdk_v5", {"source": str(source), "project_id": "test"}),
        ("verify_sdk_v5", {"source": str(source)}),
        ("restore_sdk_v5", {"destination": str(target)}),
    ]:
        assert name not in capabilities
        with pytest.raises(RuntimeError, match="unknown variant"):
            native_workspace(root, name, **fields)
    assert not root.exists() and not target.exists()
    assert {file.name: file.read_bytes() for file in source.iterdir()} == {
        "store.sqlite": b"private host data"
    }


def test_native_workspace_history(tmp_path):
    root = tmp_path / "local project"
    native_workspace(root, "create", project_id="test")
    data, policies, pipeline, *_ = ragged_fixture()
    fields = {"pipeline": pipeline, "source_policies": policies}
    native_workspace(root, "save_recipe", recipe_id="one", **fields)
    run_id = "run:first"
    model = run_multimodal(data, pipeline, policies, run_id=run_id)
    path = model.export(tmp_path / "first")
    request = {"recipe_id": "one", "artifact": str(path), "run_id": run_id}
    with pytest.raises(RuntimeError, match="read_only"):
        native_workspace(root, "append", read_only=True, **request)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(root, "append", expected_revision=0, **request)
    assert (
        native_workspace(root, "append", expected_revision=1, **request)["revision"]
        == 2
    )
    original = native_workspace(root, "query", run_id=run_id)["result"]
    with pytest.raises(RuntimeError, match="unsupported_prediction_profile"):
        native_workspace(root, "query_predictions", run_ids=[run_id], limit=1)
    with pytest.raises(RuntimeError, match="run_identity_mismatch"):
        native_workspace(root, "append", **(request | {"run_id": "wrong"}))
    altered = model.to_dict()
    altered["target_models"][0]["model"]["training_outcome"]["score_set"]["reports"][0][
        "metrics"
    ]["rmse"] += 1
    bad = tmp_path / "bad"
    bad.write_text(json.dumps(altered))
    with pytest.raises(RuntimeError, match="invalid_artifact"):
        native_workspace(root, "append", **(request | {"artifact": str(bad)}))
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(
            root, "save_recipe", expected_revision=1, recipe_id="two", **fields
        )
    native_workspace(root, "save_recipe", recipe_id="two", **fields)
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(root, "append", **(request | {"recipe_id": "two"}))
    assert native_workspace(root, "append", **request)["revision"] == 2
    assert native_workspace(root, "query", run_id=run_id)["result"] == original
    view = native_workspace(root, "list")
    assert view["revision"] == 3 and len(view["result"]["runs"]) == 1
    entry = view["result"]["runs"][0]
    selected = tmp_path / "selected.json"
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(root, "list", expected_revision=2, read_only=True)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(
            root,
            "export_run",
            run_id=run_id,
            destination=str(selected),
            expected_revision=2,
        )
    assert not selected.exists()
    receipt = native_workspace(
        root,
        "export_run",
        run_id=run_id,
        destination=str(selected),
        expected_revision=view["revision"],
        read_only=True,
    )
    assert receipt["result"] == entry
    assert selected.read_bytes() == path.read_bytes()
    with pytest.raises(RuntimeError):
        native_workspace(root, "export_run", run_id=run_id, destination=str(selected))
    other = tmp_path / "second"
    created = native_workspace(other, "create", project_id="second")
    assert created["workspace_id"] != view["workspace_id"]
    native_workspace(other, "save_recipe", **view["result"]["recipes"][0])
    for _ in range(2):
        appended = native_workspace(
            other, "append", run_id=run_id, recipe_id="one", artifact=str(selected)
        )
        assert appended["revision"] == 2
    assert native_workspace(other, "list")["result"]["runs"] == [entry]
    assert native_workspace(other, "query", run_id=run_id)["result"] == original
    removed = native_workspace(
        other,
        "remove_run",
        workspace_id=created["workspace_id"],
        run_id=run_id,
        expected_revision=2,
    )
    assert removed["revision"] == 3
    assert removed["result"]["sha256"] == entry["sha256"]
    assert native_workspace(other, "list")["result"]["recipes"] == [
        view["result"]["recipes"][0]
    ]
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(other, "append", **request)
    assert native_workspace(other, "verify_objects")["result"]["object_count"] == 0
    assert native_workspace(root, "query", run_id=run_id)["result"] == original
    (root / "objects" / entry["sha256"]).write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(
            root, "export_run", run_id=run_id, destination=str(tmp_path / "bad-export")
        )
    assert not (tmp_path / "bad-export").exists()
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(root, "query", run_id=run_id)


def _wait_for_staged_objects(root, digests, writers):
    deadline = time.monotonic() + 60
    while not all((root / "objects" / digest).exists() for digest in digests):
        assert not any(writer.done() for writer in writers.values())
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_two_writers_compare_revision_after_staging(tmp_path):
    root = tmp_path / "project"
    native_workspace(root, "create", project_id="test")
    requirement = {"runtime": "r", "node": "fit", "lock_sha256": "a" * 64}
    states = {}
    for name in ("left", "right"):
        source = tmp_path / name
        source.write_bytes(name.encode())
        states[name] = {
            "artifact": str(source),
            "codec": "test",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }

    # Hold the writer slot until both CLI processes have staged distinct bytes.
    # Any pre-staging comparison alone would let both requests through.
    with ThreadPoolExecutor(max_workers=2) as pool:
        with sqlite3.connect(root / "catalog.sqlite") as db:
            db.execute("BEGIN IMMEDIATE")
            writers = {
                name: pool.submit(
                    native_workspace,
                    root,
                    "register",
                    expected_revision=0,
                    artifact_id=name,
                    controller="custom",
                    requirements=[requirement],
                    state=state,
                )
                for name, state in states.items()
            }
            _wait_for_staged_objects(
                root, [state["sha256"] for state in states.values()], writers
            )
        db.close()
    view = native_workspace(root, "list", expected_revision=1)
    [entry] = view["result"]["unavailable"]
    winner = writers.pop(entry["artifact_id"])
    assert winner.result()["revision"] == 1
    [loser] = writers.values()
    with pytest.raises(RuntimeError, match="revision_conflict"):
        loser.result()


def test_concurrent_append_snapshots_survive_relocation(tmp_path):
    """Each CLI reader or backup must see exactly the runs committed at its revision."""
    root = tmp_path / "project"
    native_workspace(root, "create", project_id="lab")
    data, policies, pipeline, *_ = ragged_fixture()
    native_workspace(
        root,
        "save_recipe",
        recipe_id="one",
        pipeline=pipeline,
        source_policies=policies,
    )
    initial = native_workspace(root, "list", read_only=True)
    candidates = {}
    for index, run_id in enumerate(("left", "right", "left")):
        if index == 2:
            data["dataset"]["y"]["values"][0][0] += 1.0
        model = run_multimodal(data, pipeline, policies, run_id=run_id)
        path = model.export(tmp_path / f"model-{index}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        candidates[digest] = {
            "run_id": run_id,
            "artifact": str(path),
            "recipe_id": "one",
        }
    assert len(candidates) == 3

    def backup(name):
        return native_workspace(
            root, "backup", destination=str(tmp_path / name), read_only=True
        )

    # Each invocation launches an independent CLI. Keep all three writes pending
    # for the first snapshot, then let the next two readers race publication.
    with ThreadPoolExecutor(max_workers=5) as pool:
        with sqlite3.connect(root / "catalog.sqlite") as db:
            db.execute("BEGIN IMMEDIATE")
            writers = {
                digest: pool.submit(native_workspace, root, "append", **request)
                for digest, request in candidates.items()
            }
            _wait_for_staged_objects(root, candidates, writers)
            assert native_workspace(root, "list", read_only=True) == initial
            staged = backup("staged")
            assert staged["revision"] == initial["revision"]
            reading = pool.submit(native_workspace, root, "list", read_only=True)
            saving = pool.submit(backup, "racing")
        db.close()

    final = native_workspace(root, "list", read_only=True)
    runs = final["result"]["runs"]
    assert final["revision"] == 3 and len(runs) == 2
    assert {run["run_id"] for run in runs} == {"left", "right"}
    for revision, run in enumerate(runs, 2):
        digest = run["sha256"]
        assert candidates[digest]["run_id"] == run["run_id"]
        assert writers.pop(digest).result()["revision"] == revision
    [(losing_digest, loser)] = writers.items()
    assert candidates[losing_digest]["run_id"] == "left"
    with pytest.raises(RuntimeError, match="identity_conflict"):
        loser.result()

    def snapshot(revision):
        assert initial["revision"] <= revision <= final["revision"]
        result = initial["result"] | {"runs": runs[: revision - initial["revision"]]}
        return initial | {"revision": revision, "result": result}

    view = reading.result()
    assert view == snapshot(view["revision"])
    saved = {
        "staged": staged,
        "racing": saving.result(),
        "complete": backup("complete"),
    }
    assert saved["complete"]["revision"] == final["revision"]
    root.rename(tmp_path / "offline")
    for name, receipt in saved.items():
        moved = (tmp_path / name).rename(tmp_path / f"moved-{name}")
        view = native_workspace(moved, "list", read_only=True)
        assert view == snapshot(receipt["revision"])
        hashes = {run["sha256"] for run in view["result"]["runs"]}
        assert {file.name for file in (moved / "objects").iterdir()} == hashes
        for run in view["result"]["runs"]:
            output = tmp_path / f"{name}-{run['run_id']}"
            native_workspace(
                moved,
                "export_run",
                run_id=run["run_id"],
                destination=str(output),
                read_only=True,
            )
            assert hashlib.sha256(output.read_bytes()).hexdigest() == run["sha256"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group interruption")
def test_interrupted_publication(tmp_path):
    root = tmp_path / "project"
    native_workspace(root, "create", project_id="test")
    data, policies, pipeline, *_ = ragged_fixture()
    native_workspace(
        root,
        "save_recipe",
        recipe_id="one",
        pipeline=pipeline,
        source_policies=policies,
    )
    for name in ("previous", "pending"):
        run_multimodal(data, pipeline, policies, run_id=name).export(tmp_path / name)
    native_workspace(
        root,
        "append",
        recipe_id="one",
        run_id="previous",
        artifact=str(tmp_path / "previous"),
    )
    before = native_workspace(root, "query", run_id="previous")
    artifact = tmp_path / "pending"
    request = {"recipe_id": "one", "artifact": str(artifact), "run_id": "pending"}
    inp = tmp_path / "request.json"
    inp.write_text(
        json.dumps(
            {
                "schema": "nirs4all.native-workspace.v1",
                "operation": dict(name="append", **request),
            }
        )
    )
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    # Block the catalog commit but allow reads and immutable object publication.
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.execute("BEGIN IMMEDIATE")
        child = subprocess.Popen(
            [
                os.environ["NIRS4ALL_CORE_CLI"],
                "workspace",
                "--workspace",
                root,
                "--input",
                inp,
            ],
            start_new_session=True,
            env=dict(os.environ, TMPDIR=str(tmp_path)),
        )
        try:
            deadline = time.monotonic() + 60
            while not (root / "objects" / digest).exists():
                assert child.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            assert child.poll() is None
            # The staged object is visible on disk but absent from this snapshot.
            saved = tmp_path / "saved"
            receipt = native_workspace(root, "backup", destination=str(saved))
            assert receipt["revision"] == before["revision"]
            assert not (saved / "objects" / digest).exists()
            checked = native_workspace(root, "verify_objects", read_only=True)
            assert checked["revision"] == receipt["revision"]
            assert checked["result"] == {
                "object_count": 1,
                "total_bytes": (tmp_path / "previous").stat().st_size,
            }
            assert native_workspace(saved, "query", run_id="previous") == before
        finally:
            if child.poll() is None and os.getpgid(child.pid) == child.pid:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    db.close()
    assert native_workspace(root, "query", run_id="previous") == before
    with pytest.raises(RuntimeError, match="unknown_entry"):
        native_workspace(root, "query", run_id="pending")
    assert native_workspace(root, "append", **request)["revision"] == 3


def test_opaque_state_backup(tmp_path):
    root = tmp_path / "source"
    native_workspace(root, "create", project_id="lab")
    source = tmp_path / "host-state"
    payload = b"\x80\x05opaque\x00\xff" * 10000
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    request = {
        "artifact_id": "custom",
        "controller": "lab.regressor",
        "requirements": [
            {"node": "learner", "runtime": "python", "lock_sha256": "b" * 64}
        ],
        "state": {"artifact": str(source), "codec": "future.v3", "sha256": digest},
    }
    source.write_bytes(b"substitution")
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(root, "register", **request)
    assert native_workspace(root, "list")["revision"] == 0
    source.write_bytes(payload)
    assert native_workspace(root, "register", **request)["revision"] == 1
    native_workspace(root, "register", **{**request, "artifact_id": "shared"})
    source.unlink()
    native_workspace(
        root, "register", **{**request, "artifact_id": "unavailable", "state": None}
    )
    with pytest.raises(RuntimeError, match="missing_state"):
        native_workspace(
            root, "export_state", artifact_id="unavailable", destination=str(source)
        )
    assert not source.exists()
    view = native_workspace(root, "list")
    external, shared, missing = view["result"]["unavailable"]
    assert "state" not in missing
    assert external["state"] == {"codec": "future.v3", "sha256": digest}
    assert shared["state"] == external["state"]
    checked = native_workspace(root, "verify_objects", read_only=True)
    assert checked["revision"] == view["revision"]
    assert checked["result"] == {"object_count": 1, "total_bytes": len(payload)}
    assert str(tmp_path) not in json.dumps(view)
    backup = tmp_path / "saved"
    native_workspace(root, "backup", destination=str(backup), read_only=True)
    with pytest.raises(RuntimeError, match="cannot reserve"):
        native_workspace(root, "backup", destination=str(backup))
    with pytest.raises(RuntimeError, match="inside_workspace"):
        native_workspace(root, "backup", destination=str(root / "nested"))
    retained = root / "objects" / digest
    retained.write_bytes(b"!" * len(payload))
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(root, "verify_objects", read_only=True)
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(root, "backup", destination=str(tmp_path / "invalid"))
    assert not (tmp_path / "invalid").exists()
    retained.unlink()
    with pytest.raises(RuntimeError, match=digest):
        native_workspace(root, "verify_objects", read_only=True)
    if os.name == "posix":
        retained.symlink_to(backup / "objects" / digest)
        with pytest.raises(RuntimeError, match="regular file"):
            native_workspace(root, "verify_objects", read_only=True)
    root.rename(tmp_path / "offline")
    assert native_workspace(backup, "verify_objects", read_only=True) == checked
    assert native_workspace(backup, "list") == view
    output = tmp_path / "state.bin"
    native_workspace(
        backup,
        "export_state",
        artifact_id="custom",
        destination=str(output),
        read_only=True,
    )
    assert output.read_bytes() == payload
    with pytest.raises(RuntimeError, match="unavailable_controller"):
        native_workspace(
            backup, "predict", artifact_id="custom", prediction_id="cold", dataset={}
        )


def test_import_experiment_keeps_model_optional_and_owner_bytes(tmp_path):
    from nirs4all_core._results import open_experiment, save_experiment
    from nirs4all_core._workflow import run
    from test_workflow_native import fixture

    triple = tmp_path / "native"
    fitted = run(
        fixture(),
        archive=tmp_path / "dense.n4a",
        results_directory=triple,
        run_id="run:dense",
    )
    manifest = json.loads((triple / "manifest.json").read_bytes())
    run_id = manifest["run_id"]
    for with_model in (False, True):
        base = tmp_path / str(with_model)
        source = base / "source"
        original = save_experiment(
            triple,
            source,
            run_id=run_id,
            winner_variant_id=manifest["selected_variant_id"],
            model_archive=fitted.archive if with_model else None,
        )
        root = base / "workspace"
        native_workspace(root, "create", project_id="dense")
        for _ in range(2):
            receipt = native_workspace(root, "import_experiment", artifact=str(source))
            assert receipt["revision"] == 1
        [entry] = native_workspace(root, "list")["result"]["runs"]
        assert entry["profile"] == "nirs4all.experiment.v2"
        assert entry["run_id"] == run_id
        assert entry["model_retained"] is with_model
        assert entry["winner_variant_id"] == manifest["selected_variant_id"]
        files = {
            f.relative_to(source): f.read_bytes()
            for f in source.rglob("*")
            if f.is_file()
        }
        (source / "results" / "predictions.parquet").write_bytes(b"corrupt")
        with pytest.raises(RuntimeError, match="hash mismatch"):
            native_workspace(root, "import_experiment", artifact=str(source))
        snapshot = base / "backup"
        native_workspace(root, "backup", destination=str(snapshot))
        retained = list((snapshot / "objects").iterdir())
        assert native_workspace(root, "verify_objects", read_only=True)["result"] == {
            "object_count": len(retained),
            "total_bytes": sum(path.stat().st_size for path in retained),
        }
        assert (
            native_workspace(snapshot, "query", run_id=run_id)["result"]
            == original.view
        )
        reason = "export_experiment_for_replay" if with_model else "model_not_retained"
        with pytest.raises(RuntimeError, match=reason):
            native_workspace(
                snapshot,
                "predict",
                artifact_id=run_id,
                prediction_id="cold",
                dataset={},
            )
        target = base / "exported"
        native_workspace(snapshot, "export_run", run_id=run_id, destination=str(target))
        assert {
            f.relative_to(target): f.read_bytes()
            for f in target.rglob("*")
            if f.is_file()
        } == files
        assert (
            open_experiment(target).summary()["validation_level"]
            == original.summary()["validation_level"]
        )


def test_unknown_run_profile_never_exports_an_incomplete_backup(tmp_path):
    root = tmp_path / "source"
    native_workspace(root, "create", project_id="lab")
    future = {"profile": "future.v1", "run_id": "unavailable", "sha256": "a" * 64}
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.execute(
            "INSERT INTO entries(revision,id,kind,metadata) VALUES(1,'unavailable','run',?)",
            [json.dumps(future)],
        )
    db.close()
    assert native_workspace(root, "list")["result"]["runs"] == [future]
    with pytest.warns(UserWarning, match="another version of nirs4all.*future.v1"), open_workspace(root) as opened:
        assert opened.runs() == [future]
    with pytest.raises(RuntimeError, match="unsupported_run_profile"):
        native_workspace(root, "verify_objects", read_only=True)
    with pytest.raises(RuntimeError, match="unsupported_run_profile"):
        native_workspace(root, "backup", destination=str(tmp_path / "saved"))
    assert not (tmp_path / "saved").exists()


def test_single_entry_catalog_keeps_its_layout_and_refuses_companions(tmp_path):
    root = tmp_path / "single"
    native_workspace(root, "create", project_id="single")
    # Private catalog layout shipped by Core 0.10.0. No automatic rewrites.
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.executescript("""DROP TABLE entries;
            PRAGMA user_version=1;
            CREATE TABLE entries(
            revision INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
            metadata TEXT NOT NULL
         );""")
    db.close()
    record = {"profile": "trial.v1", "record_id": "trial", "fingerprint": "a", "payload_json": "{}"}
    assert native_workspace(root, "append_record", **record)["revision"] == 1
    before = (root / "catalog.sqlite").read_bytes()
    with pytest.raises(RuntimeError, match="companion_requires_joint_publication_layout"):
        native_workspace(root, "import_experiment", artifact=str(tmp_path / "absent"), companion=record)
    native_workspace(root, "pack", read_only=True, destination=str(tmp_path / "saved.n4w"))
    assert (root / "catalog.sqlite").read_bytes() == before


def test_companion_identity_conflict_rolls_back_new_run(tmp_path):
    from nirs4all_core._results import save_experiment
    from nirs4all_core._workflow import run
    from test_workflow_native import fixture

    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="lab")
    record = {
        "profile": "run-member.v1", "record_id": "member.1",
        "fingerprint": "study:1", "payload_json": '{"trial":1}',
    }
    for index in (1, 2):
        run_id = f"run:copy:{index}"
        triple = tmp_path / f"triple{index}"
        run(
            fixture(),
            archive=tmp_path / f"model{index}.n4a",
            results_directory=triple,
            run_id=run_id,
        )
        manifest = json.loads((triple / "manifest.json").read_bytes())
        artifact = tmp_path / f"experiment{index}"
        save_experiment(
            triple,
            artifact,
            run_id=run_id,
            winner_variant_id=manifest["selected_variant_id"],
        )
        digest = hashlib.sha256((artifact / "experiment.json").read_bytes()).hexdigest()
        companion = {**record, "references": [{"kind": "run", "run_id": run_id, "sha256": digest}]}
        request = {"artifact": str(artifact), "companion": companion}
        if index == 1:
            with pytest.raises(RuntimeError, match="companion_run_mismatch"):
                native_workspace(root, "import_experiment", artifact=str(artifact), companion=record)
            assert native_workspace(root, "list")["revision"] == 0
            committed = native_workspace(root, "import_experiment", expected_revision=0, **request)
            before = native_workspace(root, "list")
            assert committed["revision"] == before["revision"] == 1
            assert before["result"]["records"] == [committed["result"]]
            assert committed["result"]["references"] == companion["references"]
            assert native_workspace(root, "import_experiment", **request) == committed
            assert native_workspace(root, "list") == before
            # Adding a companion later is a new transaction, even if the
            # identical experiment is already present and keeps its revision.
            second = tmp_path / "existing"
            native_workspace(second, "create", project_id="existing")
            native_workspace(second, "import_experiment", artifact=str(artifact))
            second_commit = native_workspace(second, "import_experiment", expected_revision=1, **request)
            assert second_commit["revision"] == 2
            assert native_workspace(second, "import_experiment", **request) == second_commit
            assert native_workspace(second, "list")["result"] == before["result"]
        else:
            with pytest.raises(RuntimeError, match="revision_conflict"):
                native_workspace(
                    root, "import_experiment", expected_revision=0, **request
                )
            with pytest.raises(RuntimeError, match="identity_conflict"):
                native_workspace(root, "import_experiment", **request)
            assert native_workspace(root, "list") == before

    # A tombstone preserves the referenced identity and digest. A new record
    # cannot bind a deleted experiment as if it were still live.
    entry = before["result"]["runs"][0]
    native_workspace(root, "remove_run", workspace_id=before["workspace_id"],
                     run_id=entry["run_id"], expected_revision=before["revision"])
    after = native_workspace(root, "list")
    assert after["revision"] == 2
    assert after["result"]["removed_runs"][0]["sha256"] == entry["sha256"]
    assert after["result"]["records"] == before["result"]["records"]
    with pytest.raises(RuntimeError, match="unknown_entry"):
        native_workspace(root, "append_record", **{**record, "record_id":"later"},
                         references=committed["result"]["references"])


def _check_prediction_source(root, retained, reports_only):
    """Only the retained variant can be named as the source of a cold prediction."""
    catalog = native_workspace(root, "list", read_only=True)
    pin = {"expected_workspace_id": catalog["workspace_id"], "expected_revision": catalog["revision"]}
    source = {"run_id": retained["run_id"], "sha256": retained["sha256"]}
    request = {
        "prediction_id": "standalone.cold",
        "prediction": {"schema_version": 1, "points": [[1.0], [3.0]], "sample_labels": ["lot-B", "lot-A"]},
        "source_run": source,
    }
    for missing in pin:
        with pytest.raises(RuntimeError, match="prediction_source_pin_required"):
            native_workspace(root, "append_prediction", **request, **{k: v for k, v in pin.items() if k != missing})
    for digest in (reports_only["sha256"], "0" * 64):
        wrong = {**request, "source_run": {**source, "sha256": digest}}
        with pytest.raises(RuntimeError, match="prediction_source_mismatch"):
            native_workspace(root, "append_prediction", **wrong, **pin)
    assert native_workspace(root, "list", read_only=True) == catalog
    receipt = native_workspace(root, "append_prediction", **request, **pin)
    assert receipt["result"]["source_run"] == source
    assert receipt["result"]["validation_level"] == "host_declared"
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(root, "append_prediction", **request, **pin)
    [original] = native_workspace(root, "read_predictions", read_only=True)["result"]
    assert original["source_run"] == source
    assert original["prediction"]["sample_labels"] == ["lot-B", "lot-A"]
    native_workspace(root, "remove_run", run_id=source["run_id"], workspace_id=catalog["workspace_id"],
                     expected_revision=receipt["revision"])
    restored = native_workspace(root, "read_prediction", prediction_id=request["prediction_id"], read_only=True)
    assert restored["result"] == original


def test_experiment_model_is_an_explicit_export_choice(tmp_path):
    from nirs4all_core import open_workspace, predict
    from nirs4all_core._results import save_experiment
    from nirs4all_core._workflow import run
    from test_conformal_native import cohort
    from test_workflow_native import fixture

    triple = tmp_path / "triple"
    run_id = "run:paired"
    fitted = run(
        fixture(),
        archive=tmp_path / "model.n4a",
        results_directory=triple,
        run_id=run_id,
    )
    manifest = json.loads((triple / "manifest.json").read_bytes())
    sources = {}
    for with_model in (False, True):
        source = tmp_path / f"source{with_model}"
        save_experiment(
            triple,
            source,
            run_id=run_id,
            winner_variant_id=manifest["selected_variant_id"],
            model_archive=fitted.archive if with_model else None,
        )
        digest = hashlib.sha256((source / "experiment.json").read_bytes()).hexdigest()
        sources[digest] = source

    changed = fixture()
    changed["dataset"]["y"]["values"][0] += 3
    foreign = tmp_path / "different"
    other = run(
        changed,
        archive=tmp_path / "foreign.n4a",
        results_directory=foreign,
        run_id=run_id,
    )
    other_manifest = json.loads((foreign / "manifest.json").read_bytes())
    conflict = tmp_path / "conflict"
    save_experiment(
        foreign,
        conflict,
        run_id=run_id,
        winner_variant_id=other_manifest["selected_variant_id"],
        model_archive=other.archive,
    )

    for order, pair in enumerate((list(sources), list(reversed(sources)))):
        root = tmp_path / f"project{order}"
        native_workspace(root, "create", project_id="paired")
        for _ in range(2):
            for revision, digest in enumerate(pair, 1):
                receipt = native_workspace(
                    root, "import_experiment", artifact=str(sources[digest])
                )
                assert receipt["revision"] == revision
                if revision == 1:
                    before = native_workspace(root, "list")
                    with pytest.raises(RuntimeError, match="identity_conflict"):
                        native_workspace(
                            root, "import_experiment", artifact=str(conflict)
                        )
                    assert native_workspace(root, "list") == before
        backup = tmp_path / f"backup{order}"
        native_workspace(root, "backup", destination=str(backup))
        catalog = native_workspace(backup, "list")["result"]
        [first] = catalog["runs"]
        [second] = catalog["experiment_variants"]
        assert [first["sha256"], second["sha256"]] == pair
        assert first["run_id"] == second["run_id"] == run_id
        assert first["model_retained"] != second["model_retained"]
        linked = tmp_path / f"prediction-source-{order}"
        native_workspace(backup, "backup", destination=str(linked))
        retained, reports_only = (first, second) if first["model_retained"] else (second, first)
        _check_prediction_source(linked, retained, reports_only)
        data = cohort("new.")["dataset"]
        x, ids = data["sources"][0]["array"]["values"], data["sample_ids"]
        expected = predict(fitted.archive, x, sample_ids=ids)["outputs"][0]["predictions"][0]
        with open_workspace(backup) as handle:
            assert handle.experiment(run_id).model_archive.read_bytes() == fitted.archive.read_bytes()
            with handle.session(run_id) as session:
                replay = session.predict(x, sample_ids=ids)
            assert replay["sample_ids"] == ids
            assert replay["y_pred"] == expected["values"]
        with pytest.raises(RuntimeError, match="export_experiment_for_replay"):
            native_workspace(
                backup, "predict", artifact_id=run_id, prediction_id="cold", dataset={}
            )
        for fields, reason in [
            ({}, "experiment_choice_required"),
            ({"experiment_sha256": "0" * 64}, "unknown_experiment"),
        ]:
            with pytest.raises(RuntimeError, match=reason):
                native_workspace(
                    backup,
                    "export_run",
                    run_id=run_id,
                    destination=str(tmp_path / "refused"),
                    **fields,
                )
            assert not (tmp_path / "refused").exists()
        for digest, source in sources.items():
            dest = tmp_path / f"export{order}-{digest}"
            native_workspace(
                backup,
                "export_run",
                run_id=run_id,
                destination=str(dest),
                experiment_sha256=digest,
            )
            assert {
                f.relative_to(dest): f.read_bytes()
                for f in dest.rglob("*")
                if f.is_file()
            } == {
                f.relative_to(source): f.read_bytes()
                for f in source.rglob("*")
                if f.is_file()
            }

        # Both retention choices belong to one run. Its second index holds
        # the highest revision and removing it must not recycle that revision.
        view = native_workspace(root, "list", read_only=True)
        args = {"run_id": run_id, "workspace_id": view["workspace_id"]}
        with pytest.raises(RuntimeError, match="revision_required"):
            native_workspace(root, "remove_run", **args)
        with pytest.raises(RuntimeError, match="read_only"):
            native_workspace(
                root, "remove_run", expected_revision=2, read_only=True, **args
            )
        with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
            native_workspace(
                root,
                "remove_run",
                run_id=run_id,
                workspace_id="other",
                expected_revision=2,
            )
        with pytest.raises(RuntimeError, match="revision_conflict"):
            native_workspace(root, "remove_run", expected_revision=1, **args)
        assert native_workspace(root, "list") == view

        stored = {path.name for path in (root / "objects").iterdir()}
        removed = native_workspace(root, "remove_run", expected_revision=2, **args)
        assert removed["revision"] == 3
        assert removed["result"] == {
            "run_id": run_id,
            "profile": first["profile"],
            "sha256": pair[0],
            "variant_sha256": pair[1],
            "removed_revision": 3,
        }
        assert {path.name for path in (root / "objects").iterdir()} == stored
        assert (
            native_workspace(root, "remove_run", expected_revision=3, **args) == removed
        )
        current = native_workspace(root, "list", read_only=True)
        assert current["result"]["runs"] == []
        assert "experiment_variants" not in current["result"]
        assert current["result"]["removed_runs"] == [removed["result"]]
        for operation in ("query", "plan_installations"):
            with pytest.raises(RuntimeError, match="unknown_entry"):
                native_workspace(root, operation, run_id=run_id)
        for digest in pair:
            with pytest.raises(RuntimeError, match="identity_conflict"):
                native_workspace(
                    root, "import_experiment", artifact=str(sources[digest])
                )
        compact = tmp_path / f"compact{order}"
        native_workspace(root, "backup", destination=str(compact), expected_revision=3)
        assert native_workspace(compact, "list", read_only=True) == current
        assert not list((compact / "objects").iterdir())
        assert native_workspace(backup, "list", read_only=True) == view
        assert native_workspace(backup, "query", run_id=run_id)["result"]["predictions"]


def test_record_retains_an_io_dataset_in_one_revision(tmp_path):
    root = tmp_path / "source"
    native_workspace(root, "create", project_id="fruit")
    data, *_ = ragged_fixture()
    artifact = tmp_path / "private spectra.json"
    original = json.dumps(data, allow_nan=False).encode()
    artifact.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()
    reference = {"kind": "dataset", "dataset_id": "input", "sha256": digest}
    request = {
        "profile": "analysis.v1",
        "record_id": "study",
        "fingerprint": "study:1",
        "payload_json": '{"input":"input"}',
    }

    def append(*refs):
        return native_workspace(root, "append_record", **request, references=list(refs))

    retained = {**reference, "artifact": str(artifact)}
    before = native_workspace(root, "list")
    with pytest.raises(RuntimeError, match="record_reference_mismatch"):
        append({**retained, "sha256": "0" * 64})
    # A failed second dependency must roll back the dataset catalog entry.
    with pytest.raises(RuntimeError, match="unknown_entry"):
        append(retained, {**reference, "dataset_id": "unknown"})
    assert native_workspace(root, "list") == before
    with pytest.raises(RuntimeError, match="unknown_entry"):
        native_workspace(
            root,
            "export_dataset",
            dataset_id="input",
            destination=str(tmp_path / "absent"),
        )

    receipt = append(retained)
    assert receipt["revision"] == 1
    assert receipt["result"]["references"] == [reference]
    assert append(retained) == append(reference) == receipt
    record = (root / "objects" / receipt["result"]["sha256"]).read_bytes()
    assert str(artifact).encode() not in record
    assert json.loads(record)["references"] == [reference]
    moved = tmp_path / "reformatted.json"
    moved.write_bytes(original + b"\n")
    conflict = {
        **retained,
        "artifact": str(moved),
        "sha256": hashlib.sha256(moved.read_bytes()).hexdigest(),
    }
    with pytest.raises(RuntimeError, match="identity_conflict"):
        append(conflict)
    with pytest.raises(RuntimeError, match="record_reference_mismatch"):
        append({**reference, "sha256": "0" * 64})
    native_workspace(
        root, "register_dataset", dataset_id="external", artifact=str(artifact)
    )
    with pytest.raises(RuntimeError, match="dataset_not_retained"):
        append({**reference, "dataset_id": "external"})
    artifact.unlink()

    archive = tmp_path / "portable.n4w"
    copy = tmp_path / "copy"
    native_workspace(root, "pack", destination=str(archive))
    native_workspace(copy, "unpack", archive=str(archive))
    observed = native_workspace(
        copy, "read_record", profile="analysis.v1", record_id="study"
    )
    assert observed["result"]["references"] == [reference]
    restored = tmp_path / "spectra.json"
    native_workspace(
        copy, "export_dataset", dataset_id="input", destination=str(restored)
    )
    assert restored.read_bytes() == original


def test_dataset_reference_and_opt_in_copy(tmp_path):
    """Distinguish IO content from retained bytes and bind both to the same run."""
    root = tmp_path / "source"
    native_workspace(root, "create", project_id="fruit")
    data, policies, pipeline, *_ = ragged_fixture()
    artifact = tmp_path / "private samples.json"
    original = json.dumps(data, allow_nan=False).encode()
    artifact.write_bytes(original)
    reference = native_workspace(
        root, "register_dataset", dataset_id="spectra", artifact=str(artifact)
    )
    assert reference["revision"] == 1
    assert set(reference["result"]) == {"dataset_id", "input_content_fingerprint"}
    assert not list((root / "objects").iterdir())
    with pytest.raises(RuntimeError, match="dataset_not_retained"):
        native_workspace(
            root,
            "export_dataset",
            dataset_id="spectra",
            destination=str(tmp_path / "no"),
        )
    retained = native_workspace(
        root,
        "register_dataset",
        dataset_id="copy",
        artifact=str(artifact),
        retain=True,
        expected_revision=1,
    )
    assert retained["result"]["sha256"] == hashlib.sha256(original).hexdigest()
    moved = tmp_path / "elsewhere"
    artifact.unlink()
    moved.write_text(json.dumps(data, indent=2, allow_nan=False))
    verified = native_workspace(
        root,
        "verify_dataset",
        dataset_id="spectra",
        artifact=str(moved),
        read_only=True,
    )
    assert verified["result"] == reference["result"]
    assert (
        native_workspace(
            root, "register_dataset", dataset_id="spectra", artifact=str(moved)
        )
        == reference
    )
    model = run_multimodal(data, pipeline, policies, run_id="run:one")
    native_workspace(
        root,
        "save_recipe",
        recipe_id="one",
        pipeline=pipeline,
        source_policies=policies,
    )
    fields = {
        "run_id": "run:one",
        "recipe_id": "one",
        "artifact": str(model.export(tmp_path / "one")),
    }
    data["dataset"]["y"]["values"][0][0] += 1
    moved.write_text(json.dumps(data, allow_nan=False))
    with pytest.raises(RuntimeError, match="dataset_mismatch"):
        native_workspace(
            root, "verify_dataset", dataset_id="spectra", artifact=str(moved)
        )
    native_workspace(root, "register_dataset", dataset_id="other", artifact=str(moved))
    with pytest.raises(RuntimeError, match="dataset_mismatch"):
        native_workspace(root, "append", dataset_id="other", **fields)
    native_workspace(root, "append", dataset_id="spectra", **fields)
    view = native_workspace(root, "list")["result"]
    assert view["runs"][0]["dataset_id"] == "spectra"
    assert (
        view["runs"][0]["input_content_fingerprint"]
        == reference["result"]["input_content_fingerprint"]
    )
    assert view["datasets"][:2] == [reference["result"], retained["result"]]
    backup = tmp_path / "backup"
    native_workspace(root, "backup", destination=str(backup))
    assert native_workspace(backup, "verify_objects")["result"]["object_count"] == 2
    output = tmp_path / "recovered"
    native_workspace(
        backup, "export_dataset", dataset_id="copy", destination=str(output)
    )
    assert output.read_bytes() == original
    native_workspace(
        backup, "verify_dataset", dataset_id="spectra", artifact=str(output)
    )
