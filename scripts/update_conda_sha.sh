#!/usr/bin/env bash
# Keep the historical command and the release workflow on the same recipe updater.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
    exec python3 "$script_dir/sync_conda_recipe.py" --update
fi
exec python3 "$script_dir/sync_conda_recipe.py" --sha "$@"
