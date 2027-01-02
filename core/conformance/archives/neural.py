"""Train once, exchange one neural pipeline and compare five prediction paths."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nirs4all
import nirs4all_core
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

HERE = Path(__file__).resolve().parent
BINDINGS = HERE.parents[1] / "bindings"
FEATURES = list("abcde")
TARGETS = ["y1", "y2"]
PROFILE = "onnx-neural-regression@1"


def train_pipeline():
    torch.manual_seed(173)
    torch.set_num_threads(1)
    signal = torch.randn(80, 5).numpy()
    train = signal[:64]
    y = np.column_stack(
        (
            np.maximum(train[:, 0], 0) - 0.5 * train[:, 1],
            train[:, 2] + 2 * np.maximum(train[:, 4], 0),
        )
    )
    # These differences disappear if any reader rounds before centering.
    x = 1.0 + signal.astype(np.float64) * 1e-9
    assert np.unique(x.astype(np.float32), axis=0).shape[0] == 1
    network = nn.Sequential(nn.Linear(5, 12), nn.ReLU(), nn.Linear(12, 2))
    pipeline = [
        KFold(2),
        StandardScaler(),
        {
            "model": network,
            "train_params": {
                "epochs": 20,
                "batch_size": 32,
                "device": "cpu",
                "verbose": 0,
            },
        },
    ]
    return nirs4all.run(
        pipeline, (x[:64], y), random_state=173, verbose=0, save_artifacts=False
    ), x[64:]


def check(work):
    node_script = BINDINGS / "wasm/tests/conformance/neural.mjs"
    if os.getenv("NODE_CLIENT"):
        # Resolve both packages from the installed client, outside the source tree.
        node_script = Path(shutil.copy(node_script, work))
    model, held_out = train_pipeline()
    archive = work / "pipeline.n4a"
    payload = nirs4all.export_onnx_neural(
        model,
        feature_names=FEATURES,
        target_names=TARGETS,
        input_representation="raw",
        output_representation="original",
    )
    archive.write_bytes(payload)
    info = nirs4all_core.inspect_onnx_neural(payload)
    assert info["container_sha256"] == hashlib.sha256(payload).hexdigest()
    assert (
        info["profile"] == PROFILE
        and info["scaled"]
        and info["input_dtype"] == "float64"
    )
    print("Archive", info["container_sha256"])
    for count in (1, 7, 16):
        batch = held_out[:count]
        expected = nirs4all.predict(model, batch).predicted
        if count > 1:
            assert np.unique(expected, axis=0).shape[0] > 1
        ids = [f"id-{i}" for i in reversed(range(1, count + 1))]
        data = {
            "profile": PROFILE,
            "X": batch.tolist(),
            "feature_names": FEATURES,
            "sample_ids": ids,
            "input_representation": "raw",
        }
        (work / "data.json").write_text(json.dumps(data))
        request = {
            key: data[key]
            for key in ("feature_names", "sample_ids", "input_representation")
        }
        (work / "request.json").write_text(
            json.dumps(dict(request, archive=str(archive), values=data["X"]))
        )
        py = nirs4all.predict(archive, data)
        hosts = {
            "rust": [
                os.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
                "onnx-neural-predict",
                "--input",
                "request.json",
                "--output",
                "rust.json",
            ],
            "r": [os.getenv("RSCRIPT", "Rscript"), HERE / "neural.R"],
            "octave": [os.getenv("OCTAVE", "octave-cli"), "-qf", HERE / "neural.m"],
            "node": [
                os.getenv("NODE", "node"),
                node_script,
            ],
        }
        for host, command in hosts.items():
            output = work / f"{host}.json"
            output.unlink(missing_ok=True)
            subprocess.run(command, cwd=work, check=True)
        for host in ("python", *hosts):
            result = (
                dict(
                    info,
                    values=py.predicted,
                    sample_ids=list(py.sample_ids),
                    target_names=[target["name"] for target in py.targets],
                )
                if host == "python"
                else json.loads((work / f"{host}.json").read_bytes())
            )
            for key in (
                "container_sha256",
                "graph_sha256",
                "model_fingerprint",
                "output_representation",
                "profile",
            ):
                assert result[key] == info[key], (host, key)
            assert result["sample_ids"] == ids and result["target_names"] == TARGETS, (
                host
            )
            actual = np.asarray(result["values"])
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=2e-6, err_msg=host
            )
            print(host, count, float(np.max(np.abs(actual - expected))))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=os.getenv("NODE_CLIENT")) as folder:
        check(Path(folder).resolve())
