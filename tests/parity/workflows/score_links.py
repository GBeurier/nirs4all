"""Read one SDK Ridge backup through the installed Core workspace clients."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE_FIELDS = (
    "producer_node",
    "producer_port",
    "variant_id",
    "partition",
    "fold_id",
    "level",
)


def check_links(view):
    assert view["manifest"]["score_links"] == "dag-ml.score-links.v1"
    rows = view["predictions"]
    reports = view["score_set"]["reports"]
    producer = view["manifest"]["host_refit"]["requirement"]["node"]
    winner = view["manifest"]["selected_variant_id"]
    by_key = {
        tuple(report.get(field) for field in REFERENCE_FIELDS): report
        for report in reports
    }
    assert len(by_key) == len(reports)
    edges = {}
    primary = set()
    for row in rows:
        partition, fold = row["partition"], row["fold_id"]
        links = row["score_links"]
        assert links.keys() == row["scores"].keys(), (partition, fold)
        for role, link in links.items():
            reference = link["report"]
            assert set(reference) == set(REFERENCE_FIELDS)
            key = tuple(reference[field] for field in REFERENCE_FIELDS)
            report = by_key[key]
            assert reference["producer_node"] == producer
            assert reference["producer_port"] == "oof"
            assert reference["level"] == "sample"
            assert report["target_names"] == row["target_names"] == ["y"]
            assert report["target_width"] == row["target_width"] == 1
            assert all(
                report["metrics"][name] == value
                for name, value in row["scores"][role].items()
            )
            assert link["purpose"] in {"measurement", "model_selection"}
            edges[partition, fold, role] = (*key[2:5], link["purpose"])
            if role == partition:
                assert link["purpose"] == "measurement"
                assert (
                    report["row_count"] == len(row["sample_ids"]) == len(row["y_pred"])
                )
                primary.add(key)
    assert len(primary) == len(rows)
    assert len(by_key.keys() - primary) == 3
    assert {by_key[key]["partition"] for key in by_key.keys() - primary} == {
        "train_pool"
    }
    assert edges["val", "0", "val"] == (winner, "validation", "fold0", "measurement")
    assert edges["val", "avg", "val"] == (None, "validation", "avg", "measurement")
    assert edges["val", "w_avg", "val"] == (None, "validation", "w_avg", "measurement")
    assert edges["train", "w_avg", "test"] == (None, "test", "w_avg", "measurement")
    assert edges["test", "w_avg", "val"] == (None, "validation", "avg", "measurement")
    assert edges["test", "final", "test"] == (winner, "test", None, "measurement")
    assert edges["test", "final", "val"] == (
        None,
        "validation",
        "avg",
        "model_selection",
    )


def inspect_backup(root, backup, env, go_reader, *, linked=True):
    """Compare one immutable backup; the catalogue always exercises linked mode."""
    from nirs4all_core import native_workspace, open_workspace_experiment

    catalog = native_workspace(backup, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    run_id, revision = entry["run_id"], catalog["revision"]

    def invoke(command, host):
        process = subprocess.run(
            command, cwd=root, env=env, check=True, stdout=subprocess.PIPE
        )
        (root / f"{host}-query.json").write_bytes(process.stdout)
        return process.stdout.strip()

    request = root / "query-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": catalog["schema"],
                "read_only": True,
                "expected_revision": revision,
                "operation": {"name": "query", "run_id": run_id},
            }
        ),
        encoding="utf-8",
    )
    cli = env["NIRS4ALL_CORE_CLI"]
    expected = invoke(
        [cli, "workspace", "--workspace", backup, "--input", request], "cli"
    )
    receipt = json.loads(expected)
    assert (
        receipt["workspace_id"] == catalog["workspace_id"]
        and receipt["revision"] == revision
    )
    view = receipt["result"]
    assert view["manifest"]["run_id"] == run_id
    assert len(view["predictions"]) == 17 and len(view["score_set"]["reports"]) == 20
    if linked:
        check_links(view)
    else:
        assert "score_links" not in view["manifest"]
        assert all("score_links" not in row for row in view["predictions"])

    experiment = open_workspace_experiment(
        backup, run_id, expected_revision=revision, cli=cli
    )
    assert (
        experiment.workspace_id == receipt["workspace_id"]
        and experiment.workspace_revision == revision
    )
    assert experiment.predictions() == view["predictions"] and experiment.view == view
    assert [
        {key: value for key, value in report.items() if key != "is_winner"}
        for report in experiment.compare()
    ] == view["score_set"]["reports"]

    args = (backup, run_id, str(revision))
    executables = {
        "node": ("node", (HERE / "score_links.mjs", *args)),
        "r": (
            os.environ.get("RSCRIPT", "Rscript"),
            ("--vanilla", HERE / "score_links.R", *args),
        ),
        "octave": (
            os.environ.get("OCTAVE", "octave-cli"),
            ("-qf", HERE / "score_links.m", *args),
        ),
    }
    for host, (exe, flags) in executables.items():
        command = shutil.which(exe)
        assert command, exe
        assert invoke([command, *flags], host) == expected, host
    assert (
        invoke([go_reader, backup, run_id, "--revision", str(revision)], "go")
        == expected
    )
    assert (
        native_workspace(backup, "list", read_only=True, expected_revision=revision)
        == catalog
    )
    return [
        {
            "host": host,
            "operation": "query",
            "case": "ridge-experiment-backup",
            "outcome": "passed",
            "response_sha256": hashlib.sha256(expected).hexdigest(),
        }
        for host in ("cli", "python", "node", "go", "r", "octave")
    ]


def run(root, env, go_reader):
    from host_experiment import publish
    from nirs4all_core import native_workspace

    project, backup = root / "project", root / "backup"
    run_id, _ = publish(project)
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert entry["run_id"] == run_id
    native_workspace(
        project,
        "backup",
        read_only=True,
        destination=str(backup),
        expected_revision=catalog["revision"],
    )
    project.rename(root / "offline")
    env = dict(env, NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"])
    return inspect_backup(root, backup, env, go_reader)
