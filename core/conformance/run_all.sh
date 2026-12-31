#!/usr/bin/env bash
# Run the shared scenarios on every host, then compare the hosts.
#
#   run_all.sh <output-dir>
#
# HOSTS selects hosts (default: "python r octave node rust"). With HOSTS="" only the
# observations already in <output-dir> are compared. NIRS4ALL_SDK and
# NIRS4ALL_R locate the SDK checkouts (default: the repository root and its r/ directory).
set -euo pipefail
pack="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
core="$(dirname "$pack")"
mkdir -p "$1"; out="$(cd -- "$1" && pwd)"
export NIRS4ALL_CONFORMANCE="$pack"
declare -A launcher=(
    [python]="${NIRS4ALL_SDK:-$core/..}/tests/conformance/run.sh"
    [r]="${NIRS4ALL_R:-$core/../r}/tests/conformance/run.sh"
    [octave]="$core/bindings/matlab/tests/conformance/run.sh"
    [node]="$core/bindings/wasm/tests/conformance/run.sh"
    [rust]="$core/bindings/rust/nirs4all/tests/conformance/run.sh"
)

status=0
for host in ${HOSTS-python r octave node rust}; do
    bash "${launcher[$host]}" "$out" || status=1
done

verify="${N4T_VERIFY:-${CARGO_TARGET_DIR:-$pack/verifier/target}/release/n4t-verify}"
[ -n "${N4T_VERIFY:-}" ] || cargo build --release --locked --quiet --manifest-path "$pack/verifier/Cargo.toml"
compared=0
for plan in "$out"/*/plan.json; do
    work="$(dirname "$plan")"; id="$(basename "$work")"
    [ -e "$pack/scenarios/$id.yaml" ] || continue  # a saved file has its own expected values
    observations=("$work"/*.observation.json)
    [ "${#observations[@]}" -ge 2 ] || continue
    compared=$((compared + 1))
    "$verify" compare "$pack/scenarios/$id.yaml" "${observations[@]}" > "$work/compare.json" \
        || { echo "hosts differ: $id, see $work/compare.json"; status=1; }
done
echo "compared: $compared scenarios"
exit "$status"
