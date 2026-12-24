"""Regression coverage for audited workspace and dataset CLI contracts."""

import argparse
import json
from statistics import mean
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.cli.commands import dataset as dataset_cli
from nirs4all.cli.commands import workspace as workspace_cli
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


def _args(root, command, *options):
    parser = argparse.ArgumentParser()
    workspace_cli.add_workspace_commands(parser.add_subparsers())
    return parser.parse_args(["workspace", *command.split(), "--workspace", str(root), *options])


def _messages(log):
    return "\n".join(str(call.args[0]) for call in log.info.call_args_list)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    project = tmp_path_factory.mktemp("audit-project")
    x = np.random.default_rng(16).normal(size=(48, 4)).astype(np.float32)
    regression = (2 * x[:, 0] + np.sin(x[:, 1]) + x[:, 2] ** 2).astype(np.float32)
    classification = (x[:, 0] + .6 * x[:, 1] + x[:, 2] ** 2 > .5).astype(int)
    scores = {}
    for metric, truth, estimators, score in (
        ("rmse", regression, (Ridge(alpha=1), Ridge(alpha=100)), root_mean_squared_error),
        ("balanced_accuracy", classification, (LogisticRegression(C=1), LogisticRegression(C=.0001)), balanced_accuracy_score),
    ):
        scores[metric] = {}
        dataset = SpectroDataset(metric)
        dataset.add_samples(x[:36], {"partition": "train"})
        dataset.add_targets(truth[:36])
        dataset.add_samples(x[36:], {"partition": "test"})
        dataset.add_targets(truth[36:])
        for estimator in estimators:
            split = KFold(3, shuffle=True, random_state=21)
            # The command ranks on the mean of the fold scores.
            fold_scores = [
                score(truth[val], clone(estimator).fit(x[train], truth[train]).predict(x[val])) for train, val in split.split(x[:36])
            ]
            with nirs4all.run(
                [split, estimator], dataset, engine="dag-ml", workspace_path=project, refit=True,
                save_artifacts=False, save_charts=False, name=metric, verbose=0,
            ) as result:
                chain = result.best["chain_id"]
            scores[metric][chain] = mean(map(float, fold_scores))
        assert len(set(scores[metric].values())) == 2

        if metric == "rmse":
            # Use the same cohort as the competing CV runs. This candidate
            # has a held-out measurement but no selection-grade CV evidence.
            with pytest.warns(UserWarning, match="No splitter provided"), nirs4all.run(
                [Ridge()], dataset, engine="dag-ml", workspace_path=project, refit=True,
                save_artifacts=False, save_charts=False, name="held-out-only", verbose=0,
            ) as result:
                unrankable = result.best["chain_id"]

    # Real validation measurements with a missing held-out score exercise
    # null exclusion even when the threshold is exactly zero.
    train_only = SpectroDataset("train-only")
    train_only.add_samples(x[:36], {"partition": "train"})
    train_only.add_targets(regression[:36])
    with nirs4all.run(
        [KFold(3), Ridge()], train_only, engine="dag-ml", workspace_path=project, refit=False,
        save_artifacts=False, save_charts=False, name="train-only", verbose=0,
    ):
        pass
    with WorkspaceStore.open_readonly(project) as store:
        chains = store.query_chain_summaries().to_dicts()
    missing, = (chain for chain in chains if chain["chain_id"] == unrankable)
    assert missing["selection_val_score"] is None and np.isfinite(missing["final_test_score"])
    return project, scores, unrankable


@pytest.mark.parametrize("metric,ascending", [("balanced_accuracy", False), ("rmse", True)])
def test_query_best_uses_stored_metric_direction(workspace, monkeypatch, metric, ascending):
    project, scores, unrankable = workspace
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)
    args = _args(project, "query-best", "--dataset", metric)
    assert args.ascending is None
    args.func(args)
    expected_scores = scores[metric]
    first, second = sorted(expected_scores, key=expected_scores.__getitem__, reverse=not ascending)
    output = _messages(log)
    assert output.index(first) < output.index(second)
    assert unrankable not in output
    for chain_id in (first, second):
        line, = (line for line in output.splitlines() if chain_id in line)
        assert float(line.split()[-2]) == pytest.approx(expected_scores[chain_id], abs=1e-6)


def test_query_best_direction_partition_and_mixed_metric_selection(workspace, monkeypatch):
    project, scores, unrankable = workspace
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)
    first, second = sorted(scores["balanced_accuracy"], key=scores["balanced_accuracy"].__getitem__)
    for direction, order in (("--ascending", (first, second)), ("--descending", (second, first))):
        log.reset_mock()
        args = _args(project, "query-best", "--dataset", "balanced_accuracy", direction)
        assert args.ascending is (direction == "--ascending")
        args.func(args)
        messages = _messages(log)
        assert messages.index(order[0]) < messages.index(order[1])
    for options, message in (
        (("--partition", "test"), "Multiple evaluation metrics found; select one with --evaluation-metric"),
        ((), "A ranking has one metric, found balanced_accuracy, rmse. Give one: query_top_chains(metric='balanced_accuracy'), or --evaluation-metric"),
    ):
        log.reset_mock()
        args = _args(project, "query-best", *options)
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1
        assert message in str(log.error.call_args)
    log.reset_mock()
    args = _args(project, "query-best", "--evaluation-metric", "balanced_accuracy")
    args.func(args)
    output = _messages(log)
    assert output.index(second) < output.index(first)
    assert all(chain not in output for chain in [*scores["rmse"], unrankable])


@pytest.fixture(scope="module")
def prediction_rows(workspace):
    with WorkspaceStore.open_readonly(workspace[0]) as store:
        return store.query_predictions().to_dicts()


@pytest.mark.parametrize("thresholds", [
    {"test_score": .5}, {"train_score": .6}, {"val_score": .6}, {"test_score": 0.},
    {"test_score": 3.2, "train_score": 2.3},
])
def test_workspace_filters_apply_every_threshold(workspace, prediction_rows, monkeypatch, thresholds):
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)
    args = _args(workspace[0], "filter", *(arg for column, value in thresholds.items() for arg in ("--" + column.replace("_", "-"), str(value))))
    args.func(args)
    expected = {row["prediction_id"] for row in prediction_rows
                if all(row[column] is not None and row[column] >= value for column, value in thresholds.items())}
    output = _messages(log)
    assert f"Found {len(expected)} predictions matching criteria" in output
    assert {row["prediction_id"] for row in prediction_rows if row["prediction_id"] in output} == expected
    if len(thresholds) == 1:
        assert 0 < len(expected) < len(prediction_rows)
    else:
        # Either threshold alone has matches, but the conjunction has none.
        assert not expected
        assert all(any(row[column] is not None and row[column] >= value for row in prediction_rows)
                   for column, value in thresholds.items())


@pytest.mark.parametrize("column", ["train_score", "val_score", "test_score"])
def test_workspace_stats_use_selected_score_column(workspace, prediction_rows, monkeypatch, column):
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)
    args = _args(workspace[0], "stats", "--metric", column)
    args.func(args)
    output = _messages(log)
    assert f"Score statistics for {column}" in output
    for metric in ("rmse", "balanced_accuracy"):
        scores = [row[column] for row in prediction_rows if row["metric"] == metric and row[column] is not None]
        line, = (line for line in output.splitlines() if line.split() and line.split()[0] == metric)
        count, *stats = line.split()[1:]
        assert int(count) == len(scores)
        assert tuple(map(float, stats)) == pytest.approx((mean(scores), min(scores), max(scores)), abs=5.1e-7)


@pytest.mark.parametrize("command", ["list-runs", "query-best", "filter", "stats", "list-library",
                                    "tuning list", "conformal list", "robustness list"])
def test_inspection_rejects_existing_non_workspace_without_writes(tmp_path, command):
    marker = tmp_path / "notes.txt"
    marker.write_text("preserve")
    before = set(tmp_path.iterdir())
    args = _args(tmp_path, command)
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 1
    assert set(tmp_path.iterdir()) == before
    assert marker.read_text() == "preserve"


@pytest.mark.parametrize("command", ["list-runs", "query-best", "filter", "stats", "list-library",
                                    "tuning list", "conformal list", "robustness list"])
def test_inspection_opens_current_store_without_initialization(workspace, command):
    project = workspace[0]
    before = {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}
    options = ("--evaluation-metric", "balanced_accuracy") if command == "query-best" else ()
    args = _args(project, command, *options)
    args.func(args)
    after = {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}
    assert after == before
    assert not (project / "store.sqlite").exists() and not (project / "library").exists()


@pytest.mark.parametrize("format", ["json", "text"])
def test_dataset_warnings_preserve_code_message_and_field(tmp_path, capsys, format):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"train_x": "missing_train.csv", "train_y": "missing_targets.csv"}))
    parser = argparse.ArgumentParser()
    dataset_cli.add_dataset_commands(parser.add_subparsers())
    args = parser.parse_args(["dataset", "validate", str(config), "--format", format])
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "E204" not in output and "encoding issue" not in output
    assert "missing_train.csv" in output and "missing_targets.csv" in output
    if format == "json":
        report = json.loads(output)
        assert report["is_valid"] and report["warning_count"] == 2
        assert all(message["severity"] == "warning" for message in report["messages"])
        assert {message["context"]["field"] for message in report["messages"]} == {"train_x", "train_y"}
        assert all(message["code"] == "FILE_NOT_FOUND" for message in report["messages"])


@pytest.mark.parametrize("format", ["json", "yaml"])
def test_dataset_export_writes_a_configuration_that_loads_the_same_data(tmp_path, format):
    np.savetxt(tmp_path / "x.csv", np.arange(12.0).reshape(4, 3), delimiter=",", header="1100,1110,1120", comments="")
    np.savetxt(tmp_path / "y.csv", np.arange(4.0), header="protein", comments="")
    source, exported = tmp_path / "dataset.json", tmp_path / f"exported.{format}"
    source.write_text(json.dumps({"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "global_params": {"delimiter": ",", "header_unit": "nm"}}))
    parser = argparse.ArgumentParser()
    dataset_cli.add_dataset_commands(parser.add_subparsers())
    args = parser.parse_args(["dataset", "export", str(source), "-o", str(exported), "--format", format])
    args.func(args)
    expected, loaded = (DatasetConfigs(str(path)).get_dataset_at(0) for path in (source, exported))
    np.testing.assert_array_equal(loaded.x({}), expected.x({}))
    np.testing.assert_array_equal(loaded.y({}), expected.y({}))
    assert loaded.headers(0) == expected.headers(0) and loaded.header_unit(0) == expected.header_unit(0) == "nm"
