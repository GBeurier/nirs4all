#!/usr/bin/env bash
# Run in a temporary directory. R-universe can redirect older tarballs to a newer
# patch, or lag a newly published tag. Use the same releases as the other hosts.
set -euo pipefail

[[ $DAG_VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ && $IO_VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
owner=https://github.com/GBeurier
curl -fsSLo dmd.tar.gz --retry 3 "$owner/dag-ml-data/archive/refs/tags/v0.4.0.tar.gz"
curl -fsSLo dag.tar.gz --retry 3 "$owner/dag-ml/archive/refs/tags/v$DAG_VERSION.tar.gz"
curl -fsSLO --retry 3 "$owner/nirs4all-formats/releases/download/v0.6.0/nirs4allformats_0.6.0.tar.gz"
curl -fsSLO --retry 3 "$owner/nirs4all-io/releases/download/v$IO_VERSION/nirs4allio_$IO_VERSION.tar.gz"
sha256sum dmd.tar.gz dag.tar.gz nirs4allformats_0.6.0.tar.gz "nirs4allio_$IO_VERSION.tar.gz" | tee -a "${1:-/dev/null}"
tar -xzf dmd.tar.gz
tar -xzf dag.tar.gz "dag-ml-$DAG_VERSION/bindings/r"
R CMD INSTALL -l "$R_LIBS_USER" dag-ml-data-0.4.0/crates/dag-ml-data-r nirs4allformats_0.6.0.tar.gz \
    "dag-ml-$DAG_VERSION/bindings/r" "nirs4allio_$IO_VERSION.tar.gz"
Rscript --vanilla - <<'RS'
expected <- c(dagmldata = "0.4.0", nirs4allformats = "0.6.0",
              dagml = Sys.getenv("DAG_VERSION"), nirs4allio = Sys.getenv("IO_VERSION"))
for (pkg in names(expected)) {
    actual <- packageVersion(pkg, lib.loc = Sys.getenv("R_LIBS_USER"))
    stopifnot(as.character(actual) == expected[[pkg]])
}
RS
