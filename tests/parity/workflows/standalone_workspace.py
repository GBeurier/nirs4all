"""Exercise a prediction-only workspace through the installed clients."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPERATIONS = ("list", "read_prediction", "verify_objects")
RECORD_CASE = "host-record-backup"


def record_fixture(work):
    record = {
        "profile": "sample.result.v1",
        "record_id": "étude:1",
        "fingerprint": "sample-result:1",
        "payload_json": '{\n  "métadonnées": ["Thé vert n° 12", "\\u76f8"],\n'
        '  "values": [9007199254740993, 18446744073709551617, -0.0, 1.2300]\n}\n',
    }
    key = {field: record[field] for field in ("profile", "record_id")}
    lookups = {
        "record": key,
        "unknown-profile": {**key, "profile": "unknown.v1"},
        "unknown-id": {**key, "record_id": "étude:404"},
    }
    (work / "record.json").write_text(json.dumps({"record": record, "lookups": lookups}), encoding="utf-8")
    return record, lookups


def check_record(work, native_workspace, record, lookups):
    backup = work / "record-backup"
    appended = json.loads((work / "r-append-record.json").read_bytes())
    assert appended["revision"] == native_workspace(backup, "verify_objects", read_only=True)["revision"] == 2
    result = appended["result"]
    assert result["validation_level"] == "host_declared"
    assert result["record_id"] == record["record_id"]
    assert result["profile"] == record["profile"]
    assert result["fingerprint"] == record["fingerprint"]

    def row(host, operation, case, response):
        return {
            "host": host,
            "operation": operation,
            "case": case,
            "outcome": "passed",
            "response_sha256": hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest(),
        }

    rows = [row("r", "append_record", RECORD_CASE, appended)]
    for label, lookup in lookups.items():
        python = native_workspace(backup, "read_record", read_only=True, **lookup)
        expected = record if label == "record" else None
        assert python["result"] == expected
        rows.append(row("python", "read_record", f"{RECORD_CASE}-{label}", python))
        for host in ("r", "node"):
            observed = json.loads((work / f"{host}-{label}.json").read_bytes())
            assert observed == python, (host, label)
            rows.append(row(host, "read_record", f"{RECORD_CASE}-{label}", observed))
    return rows


def run_go(work, env, reader, prediction_id, summary):
    def invoke(project, request_path, *, write=False, output=None):
        response = subprocess.run(
            [
                reader,
                "--workspace-operation",
                project,
                request_path,
                *(["--write"] if write else []),
            ],
            cwd=work,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if output is not None:
            (work / output).write_bytes(response)
        return json.loads(response)

    requests = {}
    for operation in OPERATIONS:
        request = {"name": operation}
        if operation == "read_prediction":
            request["prediction_id"] = prediction_id
        request_path = work / f"go-{operation}-request.json"
        request_path.write_text(json.dumps(request))
        requests[operation] = request_path
        invoke("backup", request_path, output=f"go-{operation}.json")

    create = work / "go-create-request.json"
    create.write_text(json.dumps({"name": "create", "project_id": "standalone"}))
    invoke("go-project", create, write=True)
    receipt = invoke("go-project", work / "append.json", write=True)
    assert receipt["revision"] == 1
    assert receipt["result"] == summary
    backup = work / "go-backup-request.json"
    backup.write_text(
        json.dumps({"name": "backup", "destination": str(work / "go-backup")})
    )
    invoke("go-project", backup)
    (work / "go-project").rename(work / "go-offline")
    invoke("go-backup", requests["read_prediction"], output="go-write.json")


def run(root, env, go_reader):
    from nirs4all_core._native_workspace import native_workspace

    work = root / "standalone-workspace"
    work.mkdir()
    fixture = HERE.parent / "fixtures" / "standalone_prediction.json"
    shutil.copyfile(fixture, work / "fixture.json")
    case = json.loads(fixture.read_bytes())
    record, lookups = record_fixture(work)
    request = {
        key: case[key]
        for key in ("prediction_id", "prediction", "bounds", "annotation")
    }
    (work / "append.json").write_text(
        json.dumps({"name": "append_prediction", **request})
    )
    source = work / "original"
    native_workspace(source, "create", project_id="standalone")
    native_workspace(source, "append_prediction", **request)
    backup = work / "backup"
    native_workspace(source, "backup", destination=str(backup), read_only=True)
    source.rename(work / "offline")

    replies = {
        operation: native_workspace(
            backup,
            operation,
            read_only=True,
            **(
                {"prediction_id": case["prediction_id"]}
                if operation == "read_prediction"
                else {}
            ),
        )
        for operation in OPERATIONS
    }
    (summary,) = replies["list"]["result"]["predictions"]
    assert summary["profile"] == case["profile"]
    assert replies["verify_objects"]["result"]["object_count"] == 1
    expected_result = {
        "prediction_id": case["prediction_id"],
        "prediction": case["prediction"],
        "intervals": case["bounds"],
        "annotation": case["annotation"],
        "result_fingerprint": summary["result_fingerprint"],
    }
    # JSON comparison distinguishes signed zeros and preserves array order.
    expected = json.dumps(expected_result, sort_keys=True)
    assert json.dumps(replies["read_prediction"]["result"], sort_keys=True) == expected
    assert (
        replies["read_prediction"]["result"]["prediction"]["sample_labels"][0]
        == "Thé vert n° 12"
    )
    assert replies["read_prediction"]["result"]["intervals"][1]["bounds"] is None

    for host, exe, flags, suffix in (
        ("r", os.environ.get("RSCRIPT", "Rscript"), ("--vanilla",), "R"),
        ("octave", os.environ.get("OCTAVE", "octave-cli"), ("-qf",), "m"),
        ("node", "node", (), "mjs"),
    ):
        executable = shutil.which(exe)
        assert executable, exe
        client_env = env
        if host == "node":
            client_env = dict(
                env, NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"]
            )
        subprocess.run(
            [executable, *flags, HERE / f"standalone_workspace.{suffix}"],
            cwd=work,
            env=client_env,
            check=True,
        )
    run_go(work, env, go_reader, case["prediction_id"], summary)

    rows = []
    for host in ("r", "octave", "node", "go"):
        for operation in OPERATIONS:
            reply = json.loads((work / f"{host}-{operation}.json").read_bytes())
            encoded = json.dumps(reply, sort_keys=True)
            assert encoded == json.dumps(replies[operation], sort_keys=True), (
                host,
                operation,
            )
            rows.append(
                {
                    "host": host,
                    "operation": operation,
                    "case": "standalone-prediction-backup",
                    "outcome": "passed",
                    "response_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                }
            )
    octave_reopened = native_workspace(
        work / "octave-project",
        "read_prediction",
        prediction_id=case["prediction_id"],
        read_only=True,
    )
    for host in ("r", "octave", "go"):
        written = json.loads((work / f"{host}-write.json").read_bytes())
        encoded = json.dumps(written["result"], sort_keys=True)
        assert written["revision"] == 1
        assert encoded == expected, host
        if host == "octave":
            assert json.dumps(written, sort_keys=True) == json.dumps(
                octave_reopened, sort_keys=True
            )
        rows.append(
            {
                "host": host,
                "operation": "append_prediction",
                "case": "standalone-prediction-fixture",
                "outcome": "passed",
                "response_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
            }
        )
    return rows + check_record(work, native_workspace, record, lookups)
