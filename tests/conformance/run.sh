#!/usr/bin/env bash
# Run the shared nirs4all scenarios on the Python SDK.
#
#   run.sh [<output-dir>]
#
# NIRS4ALL_CONFORMANCE locates the scenario pack (default: the nirs4all-core checkout next to this one).
# PYTHON selects the interpreter that has nirs4all installed.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pack="${NIRS4ALL_CONFORMANCE:-$here/../../../nirs4all-core/conformance}"
if [ ! -f "$pack/run_host.sh" ]; then
    echo "SKIP: no shared scenario pack at $pack; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance"
    exit 0
fi
exec bash "$pack/run_host.sh" python "${1:-$(mktemp -d)}" "${PYTHON:-python3}" "$here/run_scenarios.py"
