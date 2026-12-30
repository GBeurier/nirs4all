"""Regression tests for the shared output folder and the built verifier."""

import json
import os
import subprocess
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", PACK / "verifier/target"))
VERIFY = os.environ.get("N4T_VERIFY", TARGET / "release/n4t-verify")
SKLEARN = "host.sklearn.stack"


def test_launcher_gets_only_the_selected_plans(tmp_path):
    other = tmp_path / SKLEARN
    other.mkdir()
    (other / "plan.json").write_text("{}")
    env = dict(os.environ, NIRS4ALL_HOST_PYTHON="", SCENARIOS=f"{SKLEARN} host.residual.no_learner_refused")
    run = ["bash", PACK / "run_host.sh", "r", tmp_path, "false"]
    subprocess.run(run, check=True, env=env)
    env.update(SCENARIOS=f"{SKLEARN} host.dataset.records", N4T_VERIFY="true")
    launcher = '[[ "$#" == 2 && "$2" == host.dataset.records ]] && echo "{}" > "$1/$2/r.observation.json"'
    subprocess.run([*run[:-1], "bash", "-c", launcher, "launcher"], check=True, env=env)


def test_compare_ignores_skips_but_fails_unexpected_refusals(tmp_path):
    scenario = PACK / "scenarios" / f"{SKLEARN}.yaml"
    first, other = tmp_path / "python.json", tmp_path / "r.json"
    first.write_text(json.dumps({"host": "python", "status": "ok"}))
    for status in ("skipped", "refused"):
        other.write_text(json.dumps({"host": "r", "status": status}))
        result = subprocess.run([VERIFY, "compare", scenario, first, other], capture_output=True)
        assert (result.returncode == 0) == (status == "skipped")
        assert json.loads(result.stdout)["hosts"] == (1 if status == "skipped" else 2)


def test_optuna_refusal_runs_without_the_external_python_host(tmp_path):
    refusal = "native.option.optuna_refused"
    env = dict(os.environ, NIRS4ALL_HOST_PYTHON="external", SCENARIOS=f"{SKLEARN} {refusal}", N4T_VERIFY="true")
    launcher = """
        set -eu
        test "$#" = 2
        echo "${NIRS4ALL_HOST_PYTHON-unset}" > "$1/$2/r.observation.json"
    """
    subprocess.run(["bash", PACK / "run_host.sh", "r", tmp_path, "bash", "-c", launcher, "launcher"], check=True, env=env)
    assert (tmp_path / refusal / "r.observation.json").read_text().strip() == "unset"
    assert (tmp_path / SKLEARN / "r.observation.json").read_text().strip() == "external"
