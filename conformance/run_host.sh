#!/usr/bin/env bash
# Run the shared scenarios on one host and judge the observations.
#
#   run_host.sh <host> <output-dir> <launcher command...>
#
# The launcher command receives <output-dir> as its last argument. It reads each
# <output-dir>/<id>/plan.json and writes <output-dir>/<id>/<host>.observation.json.
# SCENARIOS selects scenarios by a file name pattern (default: every scenario).
set -euo pipefail
pack="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
host="$1"; mkdir -p "$2"; out="$(cd -- "$2" && pwd)"; shift 2

verify="${N4T_VERIFY:-${CARGO_TARGET_DIR:-$pack/verifier/target}/release/n4t-verify}"
[ -n "${N4T_VERIFY:-}" ] || cargo build --release --locked --quiet --manifest-path "$pack/verifier/Cargo.toml"

ids=()
for scenario in "$pack"/scenarios/${SCENARIOS:-*}.yaml; do
    [ -e "$scenario" ] || { echo "no scenario matches ${SCENARIOS:-*}" >&2; exit 2; }
    id="$(basename "$scenario" .yaml)"
    ids+=("$id")
    mkdir -p "$out/$id"
    rm -rf "${out:?}/$id/$host".*
    "$verify" plan "$scenario" > "$out/$id/plan.json"
done

"$@" "$out"

failed=0
for id in "${ids[@]}"; do
    work="$out/$id"
    if [ ! -s "$work/$host.observation.json" ]; then
        echo "$host $id: no observation"; failed=$((failed + 1))
    elif ! "$verify" check "$pack/scenarios/$id.yaml" "$work/$host.observation.json" > "$work/$host.verdict.json"; then
        echo "$host $id: fail, see $work/$host.verdict.json"; failed=$((failed + 1))
    fi
done
pending="$(cd "$out" && cat "${ids[@]/%//$host.verdict.json}" 2>/dev/null | grep -c '"verdict":"pending"' || true)"
echo "$host: ${#ids[@]} scenarios, $((${#ids[@]} - failed - pending)) pass, $pending pending, $failed fail"
[ "$failed" -eq 0 ]
