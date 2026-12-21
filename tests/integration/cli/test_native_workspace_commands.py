"""Public CLI queries and robustness reports over a Core project."""

import json
import os
import sys
from importlib import import_module
from unittest.mock import Mock

import numpy as np
import pytest

import nirs4all
from nirs4all.cli.commands import workspace as workspace_cli
from nirs4all.cli.main import main

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")


@pytest.fixture
def native_project(tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    from nirs4all.workspace.store import WorkspaceStore

    workspace = tmp_path / "workspace"
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 4)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    with nirs4all.run(
        [KFold(3), Ridge()], (x, y, {"train": 24}), name="CLI Ridge", engine="dag-ml",
        workspace_path=workspace, refit=True, save_artifacts=False, save_charts=False, verbose=0,
    ):
        pass
    with WorkspaceStore.open_readonly(workspace) as store:
        (prediction,) = store.query_predictions(partition="test", fold_id="final").to_dicts()
    return workspace, prediction, y[24:].tolist()


@pytest.fixture
def cli(monkeypatch, capsys):
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)

    def invoke(workspace, *arguments, status=0):
        log.reset_mock()
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["nirs4all", "workspace", *arguments, "--workspace", str(workspace)])
        try:
            main()
        except SystemExit as exc:
            assert exc.code == status
        else:
            assert status == 0
        captured = capsys.readouterr()
        messages = "\n".join(str(call.args[0]) for call in log.info.call_args_list + log.error.call_args_list)
        return captured.out, messages + captured.err

    return invoke


def test_native_cli_queries_and_spectral_evidence_are_read_only(native_project, cli):
    workspace, prediction, _ = native_project
    catalog = workspace / "catalog.sqlite"
    before = catalog.read_bytes()
    assert "CLI Ridge" in cli(workspace, "list-runs")[1]
    result = cli(workspace, "query-best", "--evaluation-metric", "rmse", "-n", "1")[1]
    assert "Top 1 chains by selection_val_score" in result and "cv_val_score" in result and "Ridge" in result
    assert "No chains with validation evidence" in cli(workspace, "query-best", "--dataset", "absent", "--evaluation-metric", "rmse")[1]
    assert "Found 0 predictions" in cli(workspace, "filter", "--dataset", "absent", "--val-score", "0")[1]
    assert "Score statistics for val_score" in cli(workspace, "stats", "--metric", "val_score")[1]
    assert "Templates: 0" in cli(workspace, "list-library")[1]
    (evidence,) = json.loads(cli(workspace, "robustness", "evidence", "--id", prediction["prediction_id"], "--json")[0])["predictions"]
    assert evidence["prediction_id"] == prediction["prediction_id"]
    assert evidence["partition"] == "test" and evidence["ready"] is False
    assert catalog.read_bytes() == before
    assert not (workspace / "store.sqlite").exists() and not (workspace / "library").exists()


def test_query_best_selects_by_validation_and_keeps_each_chains_final_score(tmp_path, cli):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    from nirs4all.workspace.store import WorkspaceStore

    workspace = tmp_path / "workspace"
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5)).astype(np.float32)
    y = (10 + 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, len(x))).astype(np.float32)
    y[48:] = y[:48].mean()
    summaries = []
    for alpha in (1, 1_000_000):
        with nirs4all.run(
            [StandardScaler(), KFold(3, shuffle=True, random_state=42), Ridge(alpha=alpha)],
            (x, y, {"train": 48}), engine="dag-ml", refit=True, workspace_path=workspace,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            (metadata,) = result.per_dataset.values()
        with WorkspaceStore.open_readonly(workspace) as store:
            (row,) = store.query_chain_summaries(run_id=metadata["run_id"]).to_dicts()
        summaries.append(row)
    winner, other = summaries
    assert winner["cv_val_score"] < other["cv_val_score"]
    assert winner["final_test_score"] > other["final_test_score"]

    default = cli(workspace, "query-best", "-n", "1")[1]
    assert "Top 1 chains by selection_val_score" in default and "cv_val_score" in default and "final_test_score" in default
    (line,) = [line for line in default.splitlines() if winner["chain_id"] in line]
    assert other["chain_id"] not in default
    assert [float(value) for value in line.split()[-3:]] == pytest.approx(
        [winner["selection_val_score"], winner["cv_val_score"], winner["final_test_score"]], rel=1e-5,
    )
    explicit = cli(workspace, "query-best", "--metric", "val_score", "--partition", "val", "-n", "2")[1]
    assert explicit.index(winner["chain_id"]) < explicit.index(other["chain_id"])
    for options in (("--metric", "test_score"), ("--metric", "train_score"), ("--partition", "test"), ("--partition", "train")):
        error = cli(workspace, "query-best", *options, status=1)[1]
        assert "Chain ranking requires --metric val_score and --partition val" in error


def test_native_cli_robustness_saves_at_original_revision(native_project, cli, monkeypatch):
    from nirs4all.workspace.store import WorkspaceStore

    workspace, prediction, truth = native_project
    arguments = (
        "robustness", "from-prediction", "--prediction-id", prediction["prediction_id"],
        "--y-true-json", json.dumps(truth), "--save-to-workspace", "--format", "json",
    )
    output, _ = cli(workspace, *arguments, "--workspace-robustness-id", "cli-ok")
    persisted = nirs4all.load_workspace_robustness_report(workspace, "cli-ok")
    assert persisted.fingerprint == json.loads(output)["fingerprint"]
    owner = import_module("nirs4all.api.robustness")
    load_prediction = owner.load_workspace_predict_result

    def change_revision(*args, **kwargs):
        with WorkspaceStore(workspace) as store:
            store.begin_run("Concurrent writer", {}, [])
        return load_prediction(*args, **kwargs)

    monkeypatch.setattr(owner, "load_workspace_predict_result", change_revision)
    assert "revision_conflict" in cli(workspace, *arguments, "--workspace-robustness-id", "cli-stale", status=1)[1]
    with pytest.raises(KeyError, match="robustness report not found"):
        nirs4all.load_workspace_robustness_report(workspace, "cli-stale")


def test_native_cli_distinguishes_missing_projects_and_older_stores(tmp_path, cli):
    missing = tmp_path / "missing"
    assert "Use workspace init" in cli(missing, "list-runs", status=1)[1]
    assert not missing.exists()
    older = tmp_path / "older"
    older.mkdir()
    (older / "store.sqlite").write_bytes(b"historical workspace marker")
    assert "Use the original software" in cli(older, "list-runs", status=1)[1]
    assert list(older.iterdir()) == [older / "store.sqlite"]
