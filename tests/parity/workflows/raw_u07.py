"""One wire-shape matrix over the existing synthetic U07 N4MF export."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import MultimodalPredictor, dataset

HERE = Path(__file__).resolve().parent


def cases(record):
    yield "valid", record, record["target_names"][0]
    yield "unicode", {**record, "target_names": ["protéine"]}, "protéine"
    for name, value in [
        ("scalar", record["target_names"][0]),
        ("blank", ["  "]),
        ("empty", []),
        ("multiple", ["x", "y"]),
        ("null", None),
        ("null_item", [None]),
        ("nested_name", [["y"]]),
        ("number", [1]),
    ]:
        yield name, {**record, "target_names": value}, None
    yield "nested_state", {**record, "state": [record["state"]]}, None


def check_predictions(result, ids, label, reference, oracle):
    assert result["sample_ids"] == ids
    assert result["target_names"] == [label]
    values = np.asarray(result["values"])
    # Octave encodes a column vector as one JSON array.
    if values.ndim == 1:
        values = values[:, None]
    assert values.shape == (len(ids), 1)
    np.testing.assert_allclose(values, reference, atol=1e-8, rtol=0, equal_nan=False)
    np.testing.assert_allclose(values, oracle, atol=2e-7, rtol=2e-7, equal_nan=False)


def main():
    source = Path(os.environ["NIRS4ALL_MULTIMODAL_FIXTURE"]) / "predictor.json"
    data = json.loads((source.parent / "predict.json").read_text())
    ids = data["dataset"]["sample_ids"]
    original = json.loads((source.parent / "expected.json").read_text())
    oracle = json.loads((source.parent / "oracle-evidence.json").read_text())[
        "predictions"
    ]
    reference = original["values"]
    label = original["target_names"][0]
    check_predictions(original, ids, label, reference, oracle)
    for wrong in (reference[:-1], np.add(reference, 1).tolist()):
        with pytest.raises(AssertionError):
            check_predictions(
                {**original, "values": wrong}, ids, label, reference, oracle
            )
    observations = []
    inputs = {}

    def observe(host, name, status, result=None):
        target = expected[name]
        if target != status:
            raise AssertionError((host, name, status, target))
        row = {"host": host, "case": name, "input_sha256": inputs[name]}
        if target == "refused":
            row.update(operation="load", outcome="invalid_predictor")
        else:
            check_predictions(result, ids, status, reference, oracle)
            row.update(operation="predict", outcome="passed", predictions=result)
        observations.append(row)

    hosts = {
        "octave": [os.environ.get("OCTAVE", "octave-cli"), "-qf", HERE / "raw.m"],
        "js": ["node", HERE / "raw.mjs"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = {}
        for name, value, label in cases(json.loads(source.read_text())):
            path = root / f"{name}.json"
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            expected[name] = label or "refused"
            if name == "valid":
                assert [label] == original["target_names"]
            inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            try:
                model = MultimodalPredictor.load(path)
            except ValueError as exc:
                if "target name" not in str(exc) and "byte array" not in str(exc):
                    raise
                observe("python", name, "refused")
            else:
                with model:
                    observe(
                        "python",
                        name,
                        model.to_dict()["target_names"][0],
                        model.predict(dataset(data)),
                    )
        (root / "cases.txt").write_text("\n".join(expected) + "\n")
        for host, command in hosts.items():
            subprocess.run(command, cwd=root, check=True)
            observed = (root / f"{host}.txt").read_text(encoding="utf-8").splitlines()
            if len(observed) != len(expected):
                raise AssertionError(
                    f"{host} returned {len(observed)} of {len(expected)} observations"
                )
            for name, status in zip(expected, observed, strict=True):
                result = None
                if status != "refused":
                    result = json.loads((root / f"{host}-{name}.json").read_text())
                observe(host, name, status, result)
        print(
            f"U07 wire checks passed for {len(expected)} cases in Python, Octave and JS"
        )
    return observations


if __name__ == "__main__":
    main()
