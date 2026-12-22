#!/usr/bin/env bash
# Run the shared nirs4all scenarios on the Octave package.
#
#   run.sh [<output-dir>]
#
# NIRS4ALL_CONFORMANCE locates the scenario pack (default: the conformance/ folder of this checkout).
# OCTAVE selects the interpreter, NIRS4ALL_MATLAB the folder of +nirs4all (default: this binding).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pack="${NIRS4ALL_CONFORMANCE:-$here/../../../../conformance}"
if [ ! -f "$pack/run_host.sh" ]; then
    echo "SKIP: no shared scenario pack at $pack; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance"
    exit 0
fi
exec bash "$pack/run_host.sh" octave "${1:-$(mktemp -d)}" "${OCTAVE:-octave-cli}" -qf "$here/run_scenarios.m"
