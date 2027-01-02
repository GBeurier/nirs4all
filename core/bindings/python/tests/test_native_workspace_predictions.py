"""The predictions of the runs of a workspace are those of the runs."""

import os

import numpy as np
import pytest
from nirs4all_core._native_pipeline import run_pipeline, run_pipelines
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._results import open_results
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import open_workspace
from reads import everything
from test_native_pipeline import saved_run
from test_run_result import data

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


@pytest.fixture
def two_runs(tmp_path):
    """A workspace with two runs, and the folder of each one."""
    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="predictions")
    folders = {name: saved_run(tmp_path / name, name)[0] for name in ("first", "second")}
    for folder in folders.values():
        native_workspace(root, "add", results=str(folder))
    return root, folders


def members(root, run):
    (entry,) = native_workspace(root, "find_runs", run=run)["result"]
    return entry["members"]


def test_the_predictions_of_several_runs_are_those_of_each_run(two_runs, monkeypatch):
    root, folders = two_runs
    expected = {name: everything(open_results(folder)) for name, folder in folders.items()}
    with open_workspace(root) as workspace:
        both, first = workspace.results(run=["second", "first"]), workspace.results(run="first")
    # Neither a model file nor the Methods library is needed to read predictions.
    for run in folders:
        for name in members(root, run):
            if name.endswith(".n4a"):
                (root / "objects" / members(root, run)[name]).unlink()
    monkeypatch.delenv("N4M_LIBRARY_PATH")
    np.testing.assert_equal(everything(both), expected["first"] | expected["second"])
    np.testing.assert_equal(everything(first), expected["first"])
    assert len(first.models) == 2

    # Each run has one row of `s10` for each of its two models.
    of_sample = both.models.predictions("cv").filter(sample_ids="s10").table()
    assert set(of_sample["sample_ids"]) == {"s10"}
    assert sorted(of_sample["model"]) == sorted(model.id for model in both.models)
    final = both.models.filter(refitted=True)
    assert {model.run for model in final} == {"first", "second"} and len(final) == 2
    for model in final:
        assert len(model.predictions("train").measured) == 12
    assert len(both.models.predictions("cv").filter(sample_ids="absent")) == 0


def test_a_question_reads_only_the_files_that_it_needs(two_runs):
    root, folders = two_runs
    with open_workspace(root) as workspace:
        results = workspace.results()
        (root / "objects" / members(root, "first")["predictions.parquet"]).write_bytes(b"damaged")
        kept = results.models.filter(run="second")
        np.testing.assert_equal(everything(kept), everything(open_results(folders["second"])))
        with pytest.raises(ValueError, match="predictions.parquet.*object_integrity"):
            results.models.filter(run="first").predictions("cv").table()


def test_refusals_of_questions_to_a_workspace(two_runs):
    root, _ = two_runs
    with open_workspace(root) as workspace:
        with pytest.raises(ValueError, match="unknown_entry"):
            workspace.results(run=["first", "missing"])
        with pytest.raises(ValueError, match="colour"):
            workspace.results().models.filter(colour="label").table()
        with pytest.raises(ValueError, match="colour"):
            workspace.results(run="first").best.predictions("cv").filter(colour="label").table()
        # No selection compared the models of these two runs.
        with pytest.raises(ValueError, match="2 runs did not choose a model together"):
            workspace.results().best  # noqa: B018
        native_workspace(root, "append_record", profile="note", record_id="one", fingerprint="v1", payload_json="{}")
        with pytest.raises(RuntimeError, match="revision_conflict"):
            workspace.results()


def test_the_predictions_of_a_scikit_learn_model_have_their_folds(tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    root = tmp_path / "workspace"
    record = data()
    record["fold_ids"] = [None] * 24
    train = [i for i, name in enumerate(record["dataset"]["partitions"]["values"]) if name == "train"]
    y = [record["dataset"]["y"]["values"][i] for i in train]
    steps = [StandardScaler(), KFold(3), Ridge()]
    live, _ = run_pipelines([{"dataset": record}], [steps], sdk=Sdk(SklearnHost()), options={"keep_predictions": "all"}, workspace=root)
    with open_workspace(root) as workspace:
        results = workspace.results()
    np.testing.assert_equal(everything(results), everything(live))

    def rmse(rows):
        return np.sqrt(np.mean((rows.predicted - rows.measured) ** 2))

    model = results.best
    for partition in ("train", "cv", "test"):
        of_folds = [rmse(model.predictions(partition, f"fold{i}")) for i in range(3)]
        assert model.score(f"{partition}_mean.rmse") == pytest.approx(np.mean(of_folds))
    assert model.score("test.rmse") == pytest.approx(rmse(model.predictions("test")))
    with pytest.raises(ValueError):
        model.predictions("cv", "refit").table()
    # Without the option, a run keeps no training rows of its folds, and the refusal names the option.
    usual = run_pipeline(record, steps, host=SklearnHost()).best
    with pytest.raises(ValueError, match='`keep_predictions="all"` keeps these too'):
        usual.predictions("train", "fold0").table()
    assert usual.score("train_mean.rmse") == pytest.approx(model.score("train_mean.rmse"))
    held = model.predictions("cv", "fold0")
    assert held.sample_ids.tolist() == [f"s{i}" for i in train[:7]]
    assert [target["name"] for target in held.targets] == ["protein"]
    assert held.measured.tolist() == y[:7]
    last = held.filter(sample_ids=f"s{train[6]}")
    assert last.predicted.tolist() == held.predicted[-1:].tolist()


@pytest.mark.parametrize("file, column", [("predictions.parquet", "predicted"), ("samples.parquet", "measured")])
def test_a_column_of_another_type_is_refused(tmp_path, file, column):
    parquet = pytest.importorskip("pyarrow.parquet")
    folder, _ = saved_run(tmp_path / "first", "first")
    path = folder / file
    table = parquet.read_table(path)
    parquet.write_table(table.set_column(table.column_names.index(column), column, table[column].cast("string")), path)
    with pytest.raises(ValueError, match=f"{file}.*{column}"):
        open_results(folder).best.predictions("cv").table()
