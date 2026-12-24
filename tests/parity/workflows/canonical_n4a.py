"""Exchange a two-target .n4a between the installed Python and R SDKs, in both directions."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import nirs4all
import numpy as np
from nirs4all.api.native_n4a import CANONICAL_N4A_NATIVE_PROFILE, CanonicalN4aRunResult

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve()
fixture = here.parents[1] / "fixtures" / "canonical_n4a"
output = args.output.resolve()
output.mkdir()
runtime = {"engine": "native", "methods_library_path": os.environ["N4M_LIBRARY_PATH"]}


def record(name):
    return json.loads((fixture / f"{name}.json").read_text())


def matrix(dataset, field=None):
    array = dataset["sources"][0]["array"] if field is None else dataset[field]
    return np.array(array["values"], dtype=float)


def reference(query):
    """The recipe in NumPy: standardized columns, ridge, penalty with the lowest out-of-fold error."""
    train = record("train")
    x, y, folds = matrix(train["dataset"]), matrix(train["dataset"], "y"), np.array(train["fold_ids"])

    def predict(rows, new, alpha):
        mean, spread, centre = x[rows].mean(0), x[rows].std(0), y[rows].mean(0)
        z = (x[rows] - mean) / spread
        weights = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y[rows] - centre))
        return (new - mean) / spread @ weights + centre

    def error(alpha):
        return sum(((predict(folds != fold, x[folds == fold], alpha) - y[folds == fold]) ** 2).sum()
                   for fold in sorted(set(folds)))

    alphas = [candidate["alpha"] for candidate in json.loads((fixture / "recipe.json").read_text())["candidates"]]
    return predict(np.full(len(x), True), matrix(record(query)["dataset"]), min(alphas, key=error))


def replay(archive, sha):
    """Predict both queries with Python and compare them with the NumPy reference."""
    predictions = {}
    for name in ("future", "future-permuted"):
        expected_ids = record(name)["dataset"]["sample_ids"]
        p = nirs4all.predict(model=archive, data={"record": fixture / f"{name}.json", "partition": "predict"}, **runtime)
        assert p.sample_ids == expected_ids and p.y_pred.shape == (5, 2)
        assert p.metadata["archive_sha256"] == sha and p.metadata["training_performed"] is False
        np.testing.assert_allclose(p.y_pred, reference(name), rtol=0, atol=1e-10)
        predictions[name] = {"sample_ids": p.sample_ids, "values": p.y_pred.tolist()}
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == sha
    return predictions


archive = output / "python.n4a"
run = nirs4all.run(fixture / "recipe.json", fixture / "train.json", source_id="spectra",
                   native_profile=CANONICAL_N4A_NATIVE_PROFILE, verbose=0, **runtime)
assert isinstance(run, CanonicalN4aRunResult)
run.export(archive)
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
assert sha == run.native_archive_reference["archive_sha256"]
targets = record("train")["dataset"]["target_names"]
(output / "expected.json").write_text(json.dumps({
    "archive_sha256": sha,
    "target_names": targets,
    "predictions": replay(archive, sha),
}, indent=2) + "\n")

proof = subprocess.run(
    [os.environ.get("RSCRIPT", "Rscript"), "--vanilla", here.with_suffix(".R"), fixture, output],
    check=False,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
print(proof.stdout, end="")
if proof.returncode:
    raise SystemExit(proof.returncode)
if "Python export -> R inspect and CPU multi-target replay passed" not in proof.stdout.splitlines():
    raise SystemExit("Required installed R reader did not complete the cross-host assertions")

written = json.loads((output / "r-expected.json").read_text())
assert written["target_names"] == targets
delta = 0.0
for name, own in replay(output / "r.n4a", written["archive_sha256"]).items():
    assert own["sample_ids"] == written["predictions"][name]["sample_ids"]
    delta = max(delta, np.abs(np.subtract(own["values"], written["predictions"][name]["values"])).max())
assert delta < 1e-12, delta
print("R export -> Python CPU multi-target replay passed, max_abs_delta", delta)
