#!/usr/bin/env bash
# Run the shared nirs4all scenarios on the Rust crate.
#
#   run.sh [<output-dir>]
#
# NIRS4ALL_CONFORMANCE locates the scenario pack (default: the conformance/ folder of this checkout).
# The launcher is built with Cargo. RUST_LAUNCHER names one that is already built.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pack="${NIRS4ALL_CONFORMANCE:-$here/../../../../../conformance}"
if [ ! -f "$pack/run_host.sh" ]; then
    echo "SKIP: no shared scenario pack at $pack; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance"
    exit 0
fi
launcher=(cargo test --locked --quiet --manifest-path "$here/../../Cargo.toml" --test conformance --)
[ -z "${RUST_LAUNCHER:-}" ] || launcher=("$RUST_LAUNCHER")
exec bash "$pack/run_host.sh" rust "${1:-$(mktemp -d)}" "${launcher[@]}"
