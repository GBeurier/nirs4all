#!/usr/bin/env bash
# Run the shared nirs4all scenarios on the R SDK.
#
#   run.sh [<output-dir>]
#
# NIRS4ALL_CONFORMANCE locates the scenario pack (default: the nirs4all-core checkout next to this one).
# RSCRIPT selects Rscript. NIRS4ALL_HOST_PYTHON names the Python for recipes with scikit-learn operators.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pack="${NIRS4ALL_CONFORMANCE:-$here/../../../nirs4all-core/conformance}"
if [ ! -f "$pack/run_host.sh" ]; then
    echo "SKIP: no shared scenario pack at $pack; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance"
    exit 0
fi
exec bash "$pack/run_host.sh" r "${1:-$(mktemp -d)}" "${RSCRIPT:-Rscript}" "$here/run_scenarios.R"
