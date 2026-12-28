"""Read selected DAG blocks from the same model-free backup in four installed clients."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPE = ("run_id", "outcome_fingerprint", "selected_variant_id", "selection_output_id")


def import_targets(root, targets):
    from nirs4all_core._native_workspace import native_workspace

    project = root / "training"
    view = native_workspace(project, "create", project_id="observations")
    discard = set()
    for target in targets:
        model = target["model"]
        fields = {}
        for name, value in (
            ("outcome", model["training_outcome"]),
            ("package", model["package"]),
        ):
            path = root / f"{target['target_name']}-{name}.json"
            path.write_text(json.dumps(value, allow_nan=False))
            fields[name] = str(path)
        fields["requirements"] = [
            {"node": node, "runtime": "fixture", "lock_sha256": "0" * 64}
            for node in model["package"]["predictor_node_ids"]
        ]
        view = native_workspace(
            project, "import_training", expected_revision=view["revision"], **fields
        )
        assert native_workspace(project, "import_training", **fields) == view
        members = view["result"]["members"]
        discard.update(
            members[name]["sha256"] for name in ("package", "outcome", "score_set")
        )

    assert view["revision"] == len(targets) == 2
    backup = root / "backup"
    native_workspace(
        project,
        "backup",
        read_only=True,
        destination=str(backup),
        expected_revision=view["revision"],
    )
    for digest in discard:
        (backup / "objects" / digest).unlink()
    return {key: value for key, value in view.items() if key != "result"}


def cases(target, dataset, header):
    name = target["target_name"]
    outcome = target["model"]["training_outcome"]
    blocks = outcome["oof_averages"] + outcome["ensemble_averages"]
    scope = {key: outcome[key] for key in SCOPE}
    base = {"run_id": scope["run_id"], "expected_revision": header["revision"]}
    average = blocks[0]
    prediction, truth = average["predictions"], average["y_true"]
    assert prediction["target_names"] == truth["target_names"] == [name]
    assert prediction["unit_ids"] == truth["unit_ids"]
    masks = dict(
        zip(dataset["sample_ids"], dataset["target_mask"]["values"], strict=True)
    )
    column = dataset["target_names"].index(name)
    valid = [[masks[unit["id"]][column]] for unit in truth["unit_ids"]]
    assert truth["validity_masks"] == valid and valid.count([False]) == 3
    unit = truth["unit_ids"][valid.index([False])]
    selector = dict(
        base,
        producer_node=prediction["producer_node"],
        producer_port=prediction["producer_port"],
        partition="validation",
        fold_id="avg",
        target_name=name,
        unit=unit,
    )
    for label, fields, expected in (
        ("all", base, blocks),
        ("masked", selector, [average]),
        ("wrong-level", dict(selector, unit=dict(unit, level="group")), []),
        ("wrong-id", dict(selector, unit=dict(unit, id="absent")), []),
    ):
        yield (
            f"{name}-{label}",
            fields,
            dict(header, result=dict(scope, blocks=expected)),
        )
    if name == "grade":
        # The independent classification oracle already verified both train
        # votes. Select the same sample in each block where the labels differ.
        train = {
            b["predictions"]["fold_id"]: b
            for b in blocks
            if b["predictions"]["partition"] == "train"
        }
        equal = train["avg"]["predictions"]
        weighted = train["w_avg"]["predictions"]
        different = [
            u
            for u, label in zip(equal["unit_ids"], equal["values"], strict=True)
            if label != weighted["values"][weighted["unit_ids"].index(u)]
        ]
        assert different, "grade must distinguish equal and weighted train votes"
        for fold in ("avg", "w_avg"):
            fields = dict(selector, partition="train", fold_id=fold, unit=different[0])
            yield (
                f"{name}-train-{fold}",
                fields,
                dict(header, result=dict(scope, blocks=[train[fold]])),
            )
    for key, wrong in (
        ("producer_node", "model:other"),
        ("producer_port", "other"),
        ("partition", "test"),
        ("fold_id", "core.fold.0"),
        ("target_name", "absent"),
    ):
        yield (
            f"{name}-wrong-{key}",
            {**selector, key: wrong},
            dict(header, result=dict(scope, blocks=[])),
        )
    yield (
        f"{name}-stale",
        dict(base, expected_revision=header["revision"] - 1),
        "revision_conflict",
    )


def python_query(backup, fields):
    from nirs4all_core._native_workspace import native_workspace

    try:
        return native_workspace(backup, "query_observations", read_only=True, **fields)
    except RuntimeError as error:
        if "revision_conflict" not in str(error):
            raise
        return "revision_conflict"


def snapshot(backup):
    return {
        p: hashlib.sha256(p.read_bytes()).digest()
        for p in backup.rglob("*")
        if p.is_file()
    }


def run(root, env):
    """Read both targets of the verified Python export without the fitted models."""
    targets = json.loads((root / "selected-python.json").read_bytes())["target_models"]
    dataset = json.loads((root / "train.json").read_bytes())["dataset"]
    work = root / "observations"
    work.mkdir()
    header = import_targets(work, targets)
    backup = work / "backup"
    before = snapshot(backup)
    requests, expected = [], {}
    for target in targets:
        replies = {}
        for key, fields, reply in cases(target, dataset, header):
            requests.append({"key": key, "fields": fields})
            replies[key] = reply
        expected[target["target_name"]] = replies

    (work / "requests.json").write_text(json.dumps(requests))
    python = {q["key"]: python_query(backup, q["fields"]) for q in requests}
    clients = {
        "r": [
            shutil.which(os.environ.get("RSCRIPT", "Rscript")),
            "--vanilla",
            HERE / "observations.R",
        ],
        "octave": [
            shutil.which(os.environ.get("OCTAVE", "octave-cli")),
            "-qf",
            HERE / "observations.m",
        ],
        "node": [shutil.which("node"), HERE / "observations.mjs"],
    }
    for host, command in clients.items():
        client = env
        if host == "node" and "NIRS4ALL_RAGGED_NODE" in os.environ:
            client = dict(env, NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"])
        subprocess.run(command, cwd=work, check=True, env=client)

    rows = []
    for name, replies in expected.items():
        for host in ("python", *clients):
            actual = {
                key: python[key]
                if host == "python"
                else json.loads((work / f"{host}-{key}.json").read_bytes())
                for key in replies
            }
            # Keep JSON booleans distinct from numeric 0/1 when comparing masks.
            encoded = json.dumps(actual, sort_keys=True)
            assert encoded == json.dumps(replies, sort_keys=True), (host, name)
            rows.append(
                {
                    "host": host,
                    "operation": "query_observations",
                    "case": name,
                    "outcome": "passed",
                    "response_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                }
            )
    assert snapshot(backup) == before
    return rows
