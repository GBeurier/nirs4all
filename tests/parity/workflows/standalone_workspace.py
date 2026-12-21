"""Exercise a prediction-only workspace through the installed clients."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPERATIONS = ("list", "read_prediction", "verify_objects")


def run(root, env):
    from nirs4all_core import native_workspace

    work = root / "standalone-workspace"
    work.mkdir()
    fixture = HERE.parent / "fixtures" / "standalone_prediction.json"
    shutil.copyfile(fixture, work / "fixture.json")
    case = json.loads(fixture.read_bytes())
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

    rows = []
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
    for host in ("r", "octave"):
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
    return rows
