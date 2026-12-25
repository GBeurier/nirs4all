"""Standalone installed-client check for an SDK project with opaque Python state.

Run with the SDK interpreter, NIRS4ALL_CORE_CLI, RSCRIPT, OCTAVE and
NIRS4ALL_MATLAB configured as for the shared workspace workflow.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nirs4all
import numpy as np
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from workspace import client_environment

HERE = Path(__file__).resolve().parent


def publish(project, *, name=None, parent=None):
    x = np.random.default_rng(42).standard_normal((29, 7))
    y = x[:, 0] + x[:, 3] ** 2
    if parent is None:
        native_workspace(project, "create", project_id="opaque")
    with nirs4all.run(
        [KFold(3), StandardScaler(), Ridge()],
        (x, y, {"train": 24}),
        engine="dag-ml",
        workspace_path=project,
        **({"name": name, "store_run_id": parent} if parent is not None else {}),
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result:
        (dataset,) = result.per_dataset.values()
        (final,) = (
            row
            for row in result.predictions.filter_predictions(partition="test")
            if row["fold_id"] == "final"
        )
        return dataset["run_id"], final["test_score"]


def run(root):
    project = root / "project"
    run_id, test_score = publish(project)
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert catalog["revision"] == 1 and entry["run_id"] == run_id
    assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
    assert entry["host_refit"]["requirement"]["runtime"] == "python"
    query = native_workspace(project, "query", run_id=run_id, read_only=True)
    result = query["result"]
    assert result["manifest"]["host_refit"] == entry["host_refit"]
    (held_out,) = (
        report
        for report in result["score_set"]["reports"]
        if report["partition"] == "test" and report["fold_id"] is None
    )
    assert held_out["row_count"] == 5
    np.testing.assert_allclose(held_out["metrics"]["rmse"], test_score)

    env = client_environment(root)
    rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    assert rscript and octave
    subprocess.run(
        [rscript, "--vanilla", HERE / "host_experiment.R"],
        cwd=root,
        env=env,
        check=True,
    )
    project.rename(root / "offline")
    (root / "snapshot").rename(root / "moved")
    subprocess.run(
        [octave, "-qf", HERE / "host_experiment.m"], cwd=root, env=env, check=True
    )

    # Compare raw JSON to preserve map keys, array shapes and full precision.
    for host in ("r", "octave"):
        for operation, expected in (("list", catalog), ("query", query)):
            path = root / f"{host}-{operation}.json"
            assert json.loads(path.read_bytes()) == expected, (host, operation)
    assert entry["members"]["host_state"]["sha256"] == entry["host_refit"]["sha256"]
    for member, reference in entry["members"].items():
        data = (root / "export" / member).read_bytes()
        assert hashlib.sha256(data).hexdigest() == reference["sha256"], member


def retirement(root):
    """Read one freshly packed closed-group retirement from all installed hosts."""
    from native_snapshot import extract_snapshot
    from nirs4all.workspace.store import WorkspaceStore
    from nirs4all_core import open_workspace

    project = root / "group-project"
    native_workspace(project, "create", project_id="group-retirement")
    with WorkspaceStore(project) as store:
        group = store.begin_run("Ridge comparison café", {}, [])
    for i in range(2):
        publish(project, name=f"Ridge {i}", parent=group)
    inventory = native_workspace(project, "list", read_only=True)
    children = [row["run_id"] for row in inventory["result"]["runs"]]
    assert len(set(children)) == 2, inventory["result"]
    group_profile = "nirs4all.python.run-group.v1"
    end_profile = "nirs4all.python.run-end.v1"
    retired_profile = "nirs4all.python.run-retired.v1"
    run_profile = "nirs4all.python.run.v1"
    with WorkspaceStore(project) as store:
        store.complete_run(group, {"completed_pipelines": 2})
    with open_workspace(project) as reader:
        keys = [(group_profile, group), (end_profile, group)]
        keys += [(run_profile, child) for child in children]
        history = [reader.record(*key) for key in keys]
        assert all(record is not None for record in history)
    before = native_workspace(project, "list", read_only=True)
    digests = {run["run_id"]: run["sha256"] for run in before["result"]["runs"]}
    assert set(digests) == set(children)
    with WorkspaceStore(project) as store:
        assert store.delete_run(group) > 2  # The runs with their pipelines, chains and predictions.

    after = native_workspace(project, "list", read_only=True)
    workspace_id, revision = after["workspace_id"], after["revision"]
    assert workspace_id == before["workspace_id"] and revision == before["revision"] + 1
    assert after["result"]["runs"] == []
    removed = after["result"]["removed_runs"]
    assert {
        row["run_id"]: (row["sha256"], row["removed_revision"]) for row in removed
    } == {child: (digests[child], revision) for child in children}

    archive = root / "fresh.n4w"
    restored = root / "restored"
    native_workspace(project, "pack", destination=str(archive), read_only=True)
    native_workspace(restored, "unpack", archive=str(archive))
    project.rename(root / "retired-offline")
    extract_snapshot(root, archive, workspace_id, revision)
    index = json.loads((root / "workspace.json").read_bytes())
    assert all(f"objects/{digest}" not in index["files"] for digest in digests.values())

    with open_workspace(restored) as reader:
        assert reader.runs() == []
        assert [reader.record(*key) for key in keys] == history
        marker = reader.record(retired_profile, group)
        assert json.loads(marker["payload_json"]) == {"run_id": group}
        expected_refs = [
            {
                "kind": "record",
                "profile": row["profile"],
                "record_id": group,
                "sha256": row["sha256"],
            }
            for row in before["result"]["records"]
            if row["record_id"] == group
            and row["profile"] in {group_profile, end_profile}
        ]
        expected_refs += [
            {"kind": "run", "run_id": child, "sha256": digests[child]}
            for child in children
        ]
        assert len(expected_refs) == 4
        assert sorted(marker["references"], key=lambda ref: ref["sha256"]) == sorted(
            expected_refs, key=lambda ref: ref["sha256"]
        )
    keys.append((retired_profile, group))
    verified = native_workspace(restored, "verify_objects", read_only=True)
    assert verified["result"]["object_count"] == len(keys)
    expected = {
        "catalog": after["result"],
        "keys": [{"profile": profile, "record_id": key} for profile, key in keys],
        "records": [*history, marker],
        "workspace_id": workspace_id,
        "revision": revision,
        "verified": verified["result"],
    }
    (root / "retirement.json").write_text(
        json.dumps(expected, ensure_ascii=False), encoding="utf-8"
    )

    env = dict(
        client_environment(root),
        NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"],
    )
    for host, exe, args in (
        (
            "r",
            os.environ.get("RSCRIPT", "Rscript"),
            ("--vanilla", HERE / "host_experiment.R", "retirement"),
        ),
        (
            "octave",
            os.environ.get("OCTAVE", "octave-cli"),
            ("-qf", HERE / "host_experiment.m", "retirement"),
        ),
        ("node", "node", (HERE / "host_experiment.mjs",)),
    ):
        executable = shutil.which(exe)
        assert executable, exe
        subprocess.run([executable, *args], cwd=root, env=env, check=True, timeout=30)
        if host != "node":
            catalog = json.loads((root / f"{host}-retirement-list.json").read_bytes())
            assert catalog == after
            objects = json.loads((root / f"{host}-retirement-verify.json").read_bytes())
            assert objects == verified
            for i, record in enumerate(expected["records"]):
                receipt = json.loads(
                    (root / f"{host}-retirement-{i}.json").read_bytes()
                )
                assert (receipt["workspace_id"], receipt["revision"]) == (
                    workspace_id,
                    revision,
                )
                assert receipt["result"] == record
    print(
        f"Fresh retirement snapshot verified by Python, R, Octave and Node for {len(children)} retired runs"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
    with tempfile.TemporaryDirectory() as folder:
        retirement(Path(folder))
    print("R backed up the Python experiment and Octave exported its verified members")
