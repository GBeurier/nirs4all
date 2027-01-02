#!/usr/bin/env bash
# Run the shared nirs4all scenarios on the npm package.
#
#   run.sh [<output-dir>]
#
# NIRS4ALL_CONFORMANCE locates the scenario pack (default: the conformance/ folder of this checkout).
# NIRS4ALL_JS_ROUTE=browser runs the native recipes on the WebAssembly engine instead of the Core program.
# NODE selects Node 22, NODE_CLIENT the folder whose node_modules holds the packages.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pack="${NIRS4ALL_CONFORMANCE:-$here/../../../../conformance}"
if [ ! -f "$pack/run_host.sh" ]; then
    echo "SKIP: no shared scenario pack at $pack; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance"
    exit 0
fi
host=node
if [ "${NIRS4ALL_JS_ROUTE:-}" = browser ]; then
    host=browser   # the other routes are the same functions in both hosts
    export SCENARIOS="${SCENARIOS:-dataset.* host.dataset.operations native.cl* native.conformal.[cgptu]* native.conformal.re* native.merge.* native.models.* native.transfer.* native.tune.[gt]* native.[!cmt]* results.*}"
fi
exec bash "$pack/run_host.sh" "$host" "${1:-$(mktemp -d)}" "${NODE:-node}" "$here/run_scenarios.mjs"
