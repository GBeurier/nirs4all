"""Read SDK Ridge backups through the installed Core workspace clients."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CV_CASE = "ridge-experiment-backup"
REFIT_CASE = "ridge-full-train-no-validation"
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


def check_full_train_links(view):
    import numpy as np

    assert view["manifest"]["score_links"] == "dag-ml.score-links.v1"
    rows = {row["partition"]: row for row in view["predictions"]}
    score_set = view["score_set"]
    reports = {report["partition"]: report for report in score_set["reports"]}
    assert len(view["predictions"]) == len(score_set["reports"]) == 2
    assert set(rows) == {"train", "test"}
    assert set(reports) == {"final", "test"}
    assert score_set.get("selection_metric") is None
    references = {
        role: {field: reports[part].get(field) for field in REFERENCE_FIELDS}
        for role, part in (("train", "final"), ("test", "test"))
    }
    producer = view["manifest"]["host_refit"]["requirement"]["node"]
    variant = view["manifest"]["selected_variant_id"]
    for row in rows.values():
        assert row["fold_id"] == "final"
        assert set(row["scores"]) == set(row["score_links"]) == {"train", "test"}
        for role, reference in references.items():
            assert row["score_links"][role] == {
                "report": reference,
                "purpose": "measurement",
            }
            assert reference["producer_node"] == producer
            assert reference["producer_port"] == "oof"
            assert reference["variant_id"] == variant
            assert reference["fold_id"] is None and reference["level"] == "sample"

    train, test = rows["train"], rows["test"]
    assert train["sample_indices"] == [0, 1, 2, 3]
    assert test["sample_indices"] == [4, 5]
    ids = train["sample_ids"] + test["sample_ids"]
    assert len(ids) == len(set(ids)) == 6
    assert [sample_id.rsplit(".", 1)[-1] for sample_id in ids] == [
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
    ]
    assert test["target_names"] == reports["test"]["target_names"] == ["y"]
    assert test["target_width"] == reports["test"]["target_width"] == 1
    assert reports["test"]["row_count"] == 2
    assert test["y_true"] == [7.0, -5.0]
    # The centered ridge coefficient is (2 * 10) / (10 + 2), with intercept 1.
    np.testing.assert_allclose(test["y_pred"], [6.0, -4.0], rtol=0, atol=2e-6)
    np.testing.assert_allclose(
        reports["test"]["metrics"]["rmse"], 1.0, rtol=0, atol=2e-6
    )
    assert test["scores"]["test"]["rmse"] == reports["test"]["metrics"]["rmse"]


def publish_full_train(project):
    import nirs4all
    import numpy as np
    from nirs4all.data import SpectroDataset
    from nirs4all_core import native_workspace
    from sklearn.linear_model import Ridge

    data = SpectroDataset("score-links-refit")
    data.set_task_type("regression", forced=True)
    data.add_samples(np.array([[-2.0], [-1.0], [1.0], [2.0]]), {"partition": "train"})
    data.add_samples(np.array([[3.0], [-3.0]]), {"partition": "test"})
    data.add_targets(np.array([-3.0, -1.0, 3.0, 5.0, 7.0, -5.0]))
    native_workspace(project, "create", project_id="score-links-refit")
    with nirs4all.run(
        [Ridge(alpha=2.0)],
        data,
        engine="dag-ml",
        workspace_path=project,
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result:
        (dataset,) = result.per_dataset.values()
        return dataset["run_id"]


def inspect_backup(root, backup, env, go_reader, *, linked=True, case=CV_CASE):
    """Compare one immutable backup with the same readers for both cases."""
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
    if case == REFIT_CASE:
        check_full_train_links(view)
    else:
        assert (
            len(view["predictions"]) == 17 and len(view["score_set"]["reports"]) == 20
        )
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
            "case": case,
            "outcome": "passed",
            "response_sha256": hashlib.sha256(expected).hexdigest(),
        }
        for host in ("cli", "python", "node", "go", "r", "octave")
    ]


def refuse_wrong_target(root, backup, env):
    """Refuse a linked report with a different target axis, even with correct hashes."""
    from unittest import TestCase

    from dag_ml import DagMlValidationError
    from nirs4all_core import native_workspace, open_experiment

    original, changed = root / "experiment", root / "wrong-target"
    catalog = native_workspace(backup, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    native_workspace(
        backup,
        "export_run",
        run_id=entry["run_id"],
        destination=str(original),
        expected_workspace_id=catalog["workspace_id"],
        expected_revision=catalog["revision"],
        read_only=True,
    )
    source = open_experiment(original)
    check_links(source.view)
    shutil.copytree(original, changed)

    def store_json(relative, data):
        payload = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        (changed / relative).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    view = json.loads((changed / "result_view.json").read_bytes())
    (row,) = [
        row
        for row in view["predictions"]
        if (row["partition"], row["fold_id"]) == ("test", "final")
    ]
    reference = row["score_links"]["test"]["report"]
    (report,) = [
        report
        for report in view["score_set"]["reports"]
        if all(report.get(field) == reference[field] for field in REFERENCE_FIELDS)
    ]
    assert report["target_names"] == row["target_names"] == ["y"]
    report["target_names"] = ["foreign-target"]
    view["manifest"]["score_set_hash"] = store_json(
        "results/score_set.json", view["score_set"]
    )
    index = json.loads((changed / "experiment.json").read_bytes())
    index["results"]["score_set.json"] = view["manifest"]["score_set_hash"]
    index["results"]["manifest.json"] = store_json(
        "results/manifest.json", view["manifest"]
    )
    index["result_view_sha256"] = store_json("result_view.json", view)
    store_json("experiment.json", index)
    assert (changed / "results/predictions.parquet").read_bytes() == (
        original / "results/predictions.parquet"
    ).read_bytes()

    reason = "score link disagrees with producer, variant, level or target axis"
    with TestCase().assertRaisesRegex(DagMlValidationError, reason) as python:
        open_experiment(changed)
    messages = [("python", str(python.exception))]
    cli = env["NIRS4ALL_CORE_CLI"]
    output = root / "wrong-target-cli.json"
    commands = {
        "cli": [cli, "experiment-open", "--input", changed, "--output", output],
        "r": [
            os.environ.get("RSCRIPT", "Rscript"),
            "--vanilla",
            HERE / "score_links.R",
            original,
            changed,
        ],
        "octave": [
            os.environ.get("OCTAVE", "octave-cli"),
            "-qf",
            HERE / "score_links.m",
            original,
            changed,
        ],
    }
    for host, (exe, *args) in commands.items():
        command = shutil.which(exe)
        assert command, exe
        process = subprocess.run(
            [command, *args],
            env=dict(env, NIRS4ALL_MATLAB=os.environ["NIRS4ALL_MATLAB"]),
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert process.returncode != 0 and not process.stdout, (host, process)
        assert reason in process.stderr, (host, process.stderr)
        messages.append((host, process.stderr.strip()))
    assert not output.exists()

    node = shutil.which("node")
    assert node
    projection = json.loads(
        subprocess.run(
            [node, HERE / "score_links.mjs", "--projection-target", original, changed],
            cwd=root,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
    )
    assert projection == {
        "validation_level": "hashed_native_projection",
        "model_prediction_closure": False,
        "message": "Projected score target axis differs from prediction row",
    }
    return [
        {
            "host": host,
            "operation": "open_experiment",
            "case": "wrong-score-target",
            "outcome": "invalid_score_target",
            "message": message,
        }
        for host, message in messages
    ] + [
        {
            "host": "js",
            "operation": "open_experiment",
            "case": "wrong-score-target",
            "outcome": "inconsistent_projection_target",
            **projection,
        }
    ]


def run(root, env, go_reader):
    from host_experiment import publish
    from nirs4all_core import native_workspace

    rows = []
    for case in (CV_CASE, REFIT_CASE):
        case_root = root / case
        case_root.mkdir()
        project, backup = case_root / "project", case_root / "backup"
        run_id = publish(project)[0] if case == CV_CASE else publish_full_train(project)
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
        project.rename(case_root / "offline")
        client_env = dict(env, NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"])
        rows.extend(inspect_backup(case_root, backup, client_env, go_reader, case=case))
        if case == CV_CASE:
            rows.extend(refuse_wrong_target(case_root, backup, client_env))
    return rows
