#!/usr/bin/env bash
# Run from the Core root with installed clients and a fresh evidence directory.
set -euo pipefail

out=${1:?evidence directory}
py=${PYTHON:?absolute path to the installed Python interpreter}
modules=${NODE_CLIENT:?installed npm client directory}/node_modules
export NIRS4ALL_IO_JS="$modules/@nirs4all/io-wasm/public-dataset.mjs"
export NIRS4ALL_METHODS_JS="$modules/@nirs4all/methods/dist/index.js"
export NIRS4ALL_DAG_JS="$modules/dag-ml-wasm/dag_ml_wasm.js"
export CORE_PYTHON_VERSION="${CORE_PYTHON_VERSION:-$CORE_VERSION}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2
mkdir -p "$out"

# Require the selected installed clients even when a checkout is importable.
"$py" -I - <<'PY' > "$out/python.txt"
import importlib, importlib.metadata, os, sys
from pathlib import Path

print(sys.executable, sys.version)
for name, module, expected in (
    ("nirs4all-core", "nirs4all_core", "CORE_PYTHON_VERSION"),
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

if n4m.__version__ != os.environ["METHODS_VERSION"] or n4m.abi_version() != (2, 32, 0):
    raise SystemExit("Unexpected native Methods version or ABI")
PY
"${RSCRIPT:-Rscript}" --vanilla - <<'RS' > "$out/r.txt"
library(nirs4all)
stopifnot(as.character(packageVersion("nirs4all")) == Sys.getenv("R_VERSION"),
          as.character(packageVersion("n4m")) == Sys.getenv("METHODS_VERSION"),
          as.character(packageVersion("nirs4allio")) == Sys.getenv("IO_VERSION"),
          as.character(packageVersion("nirs4allformats")) == "0.6.0",
          identical(as.integer(n4m::n4m_abi_version()), c(2L, 32L, 0L)),
          all(c("nirs4all_command", "nirs4all_workspace") %in% getNamespaceExports("nirs4all")))
packages <- c("nirs4all", "n4m", "nirs4allio", "nirs4allformats")
paths <- normalizePath(find.package(packages), mustWork = TRUE)
stopifnot(all(startsWith(paths, paste0(normalizePath(Sys.getenv("R_LIBS_USER")), "/"))))
print(setNames(paths, packages))
sessionInfo()
RS
{
    "${NODE:-node}" --version
    "${OCTAVE:-octave-cli}" --version
} > "$out/runtimes.txt"
cp "$NODE_CLIENT/package-lock.json" "$out/"
sha256sum "$NIRS4ALL_CORE_CLI" "$N4M_LIBRARY_PATH" "$NIRS4ALL_MATLAB/+nirs4all/run.m" \
    "$modules/nirs4all/src/index.js" "$NIRS4ALL_IO_JS" "$NIRS4ALL_METHODS_JS" "$NIRS4ALL_DAG_JS" > "$out/clients.sha256"

unset PYTHONPATH
export PYTHONNOUSERSITE=1
make -s test-workflow-parity PYTHON="$py" > "$out/exchange.json"
"$py" -I tests/parity/workflows/onnx_linear.py > "$out/onnx.json"
"$py" tests/parity/catalog/operations.py > "$out/operations.log"
"$py" tests/parity/catalog/guards.py > "$out/guards.log"
