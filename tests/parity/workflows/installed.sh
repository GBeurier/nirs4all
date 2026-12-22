#!/usr/bin/env bash
# Run from the Core root with installed clients and a fresh evidence directory.
set -euo pipefail

out=${1:?evidence directory}
py=${PYTHON:?absolute path to the installed Python interpreter}
modules=${NODE_CLIENT:?installed npm client directory}/node_modules
export NIRS4ALL_RAGGED_NODE="$modules/nirs4all/src/index.js"
export NIRS4ALL_ORT_JS="$modules/onnxruntime-web/dist/ort.node.min.mjs"
export NIRS4ALL_IO_JS="$modules/@nirs4all/io-wasm/public-dataset.mjs"
export NIRS4ALL_METHODS_JS="$modules/@nirs4all/methods/dist/index.js"
export NIRS4ALL_DAG_JS="$modules/dag-ml-wasm/dag_ml_wasm.js"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
export NIRS4ALL_MULTIMODAL_FIXTURE="$work/u07"
mkdir -p "$out"

# Require the selected installed clients even when a checkout is importable.
"$py" -I - <<'PY' > "$out/python.txt"
import importlib, importlib.metadata, os, sys
from pathlib import Path

print(sys.executable, sys.version)
for name, module, expected in (
    ("nirs4all-core", "nirs4all_core", "CORE_VERSION"),
    ("nirs4all", "nirs4all", "SDK_VERSION"),
    ("dag-ml", "dag_ml", "DAG_VERSION"),
    ("nirs4all-io", "nirs4all_io", "IO_VERSION"),
    ("nirs4all-methods", "n4m", "METHODS_VERSION"),
):
    path = Path(importlib.import_module(module).__file__).resolve()
    version = importlib.metadata.version(name)
    print(name, version, path)
    if version != os.environ[expected] or not path.is_relative_to(sys.prefix):
        raise SystemExit(f"Unexpected installation of {name}")

import n4m

if n4m.__version__ != os.environ["METHODS_VERSION"] or n4m.abi_version() != (2, 31, 0):
    raise SystemExit("Unexpected native Methods version or ABI")
PY
"${RSCRIPT:-Rscript}" --vanilla - <<'RS' > "$out/r.txt"
library(nirs4all)
stopifnot(as.character(packageVersion("nirs4all")) == Sys.getenv("R_VERSION"),
          as.character(packageVersion("n4m")) == Sys.getenv("METHODS_VERSION"),
          as.character(packageVersion("dagml")) == Sys.getenv("DAG_VERSION"),
          as.character(packageVersion("nirs4allio")) == Sys.getenv("IO_VERSION"),
          as.character(packageVersion("dagmldata")) == "0.3.2",
          as.character(packageVersion("nirs4allformats")) == "0.5.0",
          identical(as.integer(n4m::n4m_abi_version()), c(2L, 31L, 0L)),
          all(c("nirs4all_native_workspace", "nirs4all_native_workspace_capabilities",
                "nirs4all_open_workspace_experiment") %in% getNamespaceExports("nirs4all")))
packages <- c("nirs4all", "n4m", "dagml", "nirs4allio", "dagmldata", "nirs4allformats")
paths <- normalizePath(find.package(packages), mustWork = TRUE)
stopifnot(all(startsWith(paths, paste0(normalizePath(Sys.getenv("R_LIBS_USER")), "/"))))
print(setNames(paths, packages))
sessionInfo()
RS
{
    node --version
    go version
    "${OCTAVE:-octave-cli}" --version
} > "$out/runtimes.txt"
cp "$NODE_CLIENT/package-lock.json" "$out/"
sha256sum "$NIRS4ALL_CORE_CLI" "$N4M_LIBRARY_PATH" "$NIRS4ALL_MATLAB/+nirs4all/MultimodalPredictor.m" \
    "$NIRS4ALL_METHODS_MATLAB/+n4m/n4m_multimodal_pipeline_mex.mex" \
    "$NIRS4ALL_RAGGED_NODE" "$NIRS4ALL_IO_JS" "$NIRS4ALL_METHODS_JS" "$NIRS4ALL_DAG_JS" > "$out/clients.sha256"

# A missing installed adapter must fail at import, before the fixture is opened.
if NIRS4ALL_RAGGED_NODE="$work/missing.mjs" node tests/parity/workflows/raw.mjs >"$out/missing.log" 2>&1; then
    echo "Missing installed Node client was accepted" >&2
    exit 1
fi
grep -Fq 'ERR_MODULE_NOT_FOUND' "$out/missing.log"
grep -Fq "$work/missing.mjs" "$out/missing.log"

measure() {
    local phase=$1
    shift
    /usr/bin/time -a -o "$out/timings.txt" -f "$phase seconds=%e exit=%x" "$@"
}
fixtures=bindings/python/tests/qualification
measure fixture "$py" -I "$fixtures/make_multimodal_fixture.py" --sdk-source "$NIRS4ALL_SDK_SOURCE" --output "$NIRS4ALL_MULTIMODAL_FIXTURE"
measure oracle "$py" -I "$fixtures/check_multimodal_oracle.py" --sdk-source "$NIRS4ALL_SDK_SOURCE" --directory "$NIRS4ALL_MULTIMODAL_FIXTURE"
measure host-experiment env -u PYTHONPATH "$py" -s tests/parity/workflows/host_experiment.py > "$out/host-experiment.log"
measure native-snapshot env -u PYTHONPATH "$py" -I tests/parity/workflows/native_snapshot.py "$out/native-snapshot.json" > "$out/native-snapshot.log" 2>&1
measure canonical-n4a "$py" -I tests/parity/workflows/canonical_n4a.py "$out/canonical-n4a" \
    "${NIRS4ALL_R_SOURCE:-clients/r}/tests/n4a-python-regression.R" > "$out/canonical-n4a.log" 2>&1
export WORKFLOW_EVIDENCE="$out/workflows.json"
target=test-workflow-parity
export PYTEST_ADDOPTS="--junitxml=$out/$target.xml"
measure "$target" make "$target" PYTHON="$py"
"$py" -I - "$out/$target.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = ET.parse(sys.argv[1]).findall(".//testcase")
if not cases or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("Required installed tests are missing or skipped")
PY
