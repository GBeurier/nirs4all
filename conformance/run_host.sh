#!/usr/bin/env bash
# Run the shared scenarios on one host and judge the observations.
#
#   run_host.sh <host> <output-dir> <launcher command...>
#
# The launcher command receives <output-dir> as its last argument. It reads each
# <output-dir>/<id>/plan.json and writes <output-dir>/<id>/<host>.observation.json.
# SCENARIOS selects scenarios by file name patterns separated by spaces (default: every scenario).
# The files of earlier releases in archives/ run with them, as archive.<version>.<case>;
# archives/check.py judges those. PYTHON3 selects the interpreter for that script.
set -euo pipefail
pack="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
host="$1"; mkdir -p "$2"; out="$(cd -- "$2" && pwd)"; shift 2

ids=()
read -ra patterns <<< "${SCENARIOS:-*}"
for pattern in "${patterns[@]}"; do
    for scenario in "$pack"/scenarios/$pattern.yaml; do
        [ -e "$scenario" ] || continue
        id="$(basename "$scenario" .yaml)"
        # A recipe that names a language needs its program, but on the host of this language.
        for language in python r; do
            program="NIRS4ALL_HOST_${language^^}"
            if [ "$host" != "$language" ] && [ -z "${!program:-}" ] && grep -q "\"$language:" "$scenario"; then
                echo "$host $id: SKIP, set $program"; continue 2
            fi
        done
        ids+=("$id")
    done
done
saved="$("${PYTHON3:-python3}" "$pack/archives/check.py" plan "$out")"
[ -n "${ids[*]}$saved" ] || { echo "no scenario matches ${SCENARIOS:-*}" >&2; exit 2; }
for id in "${ids[@]}" $saved; do
    mkdir -p "$out/$id"
    rm -rf "${out:?}/$id/$host".*
done

verify="${N4T_VERIFY:-${CARGO_TARGET_DIR:-$pack/verifier/target}/release/n4t-verify}"
[ -n "${N4T_VERIFY:-}" ] || [ "${#ids[@]}" -eq 0 ] || cargo build --release --locked --quiet --manifest-path "$pack/verifier/Cargo.toml"

for id in "${ids[@]}"; do
    "$verify" plan "$pack/scenarios/$id.yaml" > "$out/$id/plan.json"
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
if [ "${#ids[@]}" -gt 0 ]; then
    pending="$(cd "$out" && cat "${ids[@]/%//$host.verdict.json}" 2>/dev/null | grep -c '"verdict":"pending"' || true)"
    echo "$host: ${#ids[@]} scenarios, $((${#ids[@]} - failed - pending)) pass, $pending pending, $failed fail"
fi
if [ -n "$saved" ]; then
    "${PYTHON3:-python3}" "$pack/archives/check.py" judge "$out" "$host" || failed=$((failed + 1))
fi
[ "$failed" -eq 0 ]
