"""Produce a two-target .n4a with the installed Python SDK, then measure its replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import nirs4all
from nirs4all.api.native_n4a import CANONICAL_N4A_NATIVE_PROFILE, CanonicalN4aRunResult

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("r_reader", type=Path)
args = parser.parse_args()
fixture = Path(__file__).resolve().parents[1] / "fixtures" / "canonical_n4a"
output = args.output.resolve()
reader = args.r_reader.resolve(strict=True)
output.mkdir()
archive = output / "python.n4a"
runtime = {"engine": "native", "methods_library_path": os.environ["N4M_LIBRARY_PATH"]}
run = nirs4all.run(fixture / "recipe.json", fixture / "train.json", source_id="spectra",
                   native_profile=CANONICAL_N4A_NATIVE_PROFILE, verbose=0, **runtime)
assert isinstance(run, CanonicalN4aRunResult)
run.export(archive)
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
assert sha == run.native_archive_reference["archive_sha256"]
predictions = {}
for name in ("future", "future-permuted"):
    record = fixture / f"{name}.json"
    expected_ids = json.loads(record.read_text())["dataset"]["sample_ids"]
    p = nirs4all.predict(model=archive, data={"record": record, "partition": "predict"}, **runtime)
    assert p.sample_ids == expected_ids and p.y_pred.shape == (5, 2)
    assert p.metadata["archive_sha256"] == sha and p.metadata["training_performed"] is False
    predictions[name] = {"sample_ids": p.sample_ids, "values": p.y_pred.tolist()}
assert hashlib.sha256(archive.read_bytes()).hexdigest() == sha
(output / "expected.json").write_text(json.dumps({
    "archive_sha256": sha,
    "target_names": json.loads((fixture / "train.json").read_text())["dataset"]["target_names"],
    "predictions": predictions,
}, indent=2) + "\n")

proof = subprocess.run(
    [os.environ.get("RSCRIPT", "Rscript"), "--vanilla", str(reader)],
    env={**os.environ, "NIRS4ALL_N4A_FIXTURE_DIR": str(fixture), "NIRS4ALL_PYTHON_N4A_EXPORT_DIR": str(output)},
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
