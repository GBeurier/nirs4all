"""Exchange fitted ONNX linear archives across Python and JavaScript CPU runtimes."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from unittest import TestCase

CASES = ("ridge", "scaled_ridge")
FEATURE_NAMES = ["temperature", "pressure", "humidity"]
TARGET_NAMES = ["response", "reference"]
SAMPLE_IDS = ["new-z", "new-a", "new-k"]
REPRESENTATION = "raw"
TOLERANCE = 3e-5
HERE = Path(__file__).resolve().parent


def expected_observations():
    for case in CASES:
        yield "onnx_linear", "sdk", "export", case, "passed"
        yield "onnx_linear", "node", "write", case, "passed"
        for host in ("python", "node"):
            yield "onnx_linear", host, "predict", case, "passed"
            yield (
                "onnx_linear",
                host,
                "predict",
                f"{case}-reordered-features",
                "invalid_feature_order",
            )
            if case == "scaled_ridge":
                yield (
                    "onnx_linear",
                    host,
                    "predict",
                    f"{case}-wrong-input-representation",
                    "input_representation_mismatch",
                )


def run():
    import nirs4all
    from nirs4all_core import _n4a, _onnx_linear
    import numpy as np
    import onnxruntime as ort
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(42)
    x = (rng.normal(size=(24, 3)) * [1.0, 4.0, 0.2] + [4.0, -2.0, 1.0]).astype(
        np.float32
    )
    y = (
        x @ np.array([[2.0, -1.0], [0.75, 0.0], [-4.0, 3.0]], dtype=np.float32)
        + [2.0, 4.0]
    ).astype(np.float32)
    probe = x[[23, 18, 20]]
    axes = {
        "feature_names": FEATURE_NAMES,
        "target_names": TARGET_NAMES,
        "input_representation": REPRESENTATION,
        "output_representation": "original",
    }
    observations = []
    with tempfile.TemporaryDirectory(prefix="onnx-linear-") as directory:
        root = Path(directory)
        (root / "request.json").write_text(
            json.dumps({**axes, "sample_ids": SAMPLE_IDS, "values": probe.tolist()})
        )
        for case in CASES:
            ridge = Ridge(alpha=0.2)
            model = (
                make_pipeline(StandardScaler(), ridge)
                if case == "scaled_ridge"
                else ridge
            )
            model.fit(x[:18], y[:18])
            expected = model.predict(probe)
            archive = nirs4all.export_onnx_linear(model, **axes)
            info = _onnx_linear.inspect_onnx_linear(archive)
            members = _n4a.open_n4a_container(archive).artifact_members("model")
            (graph,) = (
                value
                for value in members.values()
                if hashlib.sha256(value).hexdigest() == info["graph_sha256"]
            )
            assert info["container_sha256"] == hashlib.sha256(archive).hexdigest()
            assert info["scaled"] == (case == "scaled_ridge")
            assert all(info[key] == value for key, value in axes.items())
            (root / "python.n4a").write_bytes(archive)
            (root / "graph.onnx").write_bytes(graph)
            subprocess.run(
                ["node", str(HERE / "onnx_linear.mjs")], cwd=root, check=True
            )
            js = json.loads((root / "node.json").read_bytes())
            assert js["info"] == info
            node_archive = (root / "node.n4a").read_bytes()
            assert node_archive == archive
            assert _onnx_linear.inspect_onnx_linear(node_archive) == info
            options = {
                "feature_names": FEATURE_NAMES,
                "sample_ids": SAMPLE_IDS,
                "input_representation": REPRESENTATION,
                "ort": ort,
            }
            predicted = _onnx_linear.predict_onnx_linear(node_archive, probe, **options)
            assert predicted["values"].dtype == np.float32
            assert predicted["values"].shape == expected.shape
            assert predicted["runtime"]["version"] == ort.__version__
            with TestCase().assertRaisesRegex(ValueError, "invalid_feature_order"):
                _onnx_linear.predict_onnx_linear(
                    node_archive,
                    probe,
                    **(options | {"feature_names": FEATURE_NAMES[::-1]}),
                )
            assert js["refused"] == "invalid_feature_order"

            if case == "scaled_ridge":
                # Supplying prior-scaled data to a raw-input archive would scale twice.
                with TestCase().assertRaisesRegex(
                    ValueError, "input_representation_mismatch"
                ):
                    _onnx_linear.predict_onnx_linear(
                        node_archive,
                        probe,
                        **(options | {"input_representation": "already_scaled"}),
                    )
                assert js["representation_refusal"] == "input_representation_mismatch"
                observations.extend(
                    {
                        "host": host,
                        "operation": "predict",
                        "case": f"{case}-wrong-input-representation",
                        "outcome": "input_representation_mismatch",
                    }
                    for host in ("python", "node")
                )

            identity = {
                key: info[key]
                for key in ("container_sha256", "graph_sha256", "model_fingerprint")
            }
            observations.extend(
                [
                    {
                        "host": "sdk",
                        "operation": "export",
                        "case": case,
                        "outcome": "passed",
                        **identity,
                    },
                    {
                        "host": "node",
                        "operation": "write",
                        "case": case,
                        "outcome": "passed",
                        **identity,
                    },
                ]
            )
            for host, result, provider in (
                ("python", predicted, "CPUExecutionProvider"),
                ("node", js["prediction"], "wasm"),
            ):
                assert (
                    result["sample_ids"] == SAMPLE_IDS
                    and result["target_names"] == TARGET_NAMES
                )
                assert result["shape"] == [len(SAMPLE_IDS), len(TARGET_NAMES)]
                assert result["output_representation"] == axes["output_representation"]
                assert (
                    result["runtime"]["provider"] == provider
                    and result["runtime"]["version"]
                )
                assert all(result[key] == value for key, value in identity.items())
                actual = np.asarray(result["values"]).reshape(expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE)
                observations.append(
                    {
                        "host": host,
                        "operation": "predict",
                        "case": case,
                        "outcome": "passed",
                        **identity,
                        "runtime": result["runtime"],
                        "sample_ids": SAMPLE_IDS,
                        "target_names": TARGET_NAMES,
                        "max_abs_error": float(np.max(np.abs(actual - expected))),
                        "atol": TOLERANCE,
                    }
                )
                observations.append(
                    {
                        "host": host,
                        "operation": "predict",
                        "case": f"{case}-reordered-features",
                        "outcome": "invalid_feature_order",
                    }
                )
    return observations
