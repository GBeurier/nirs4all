"""The predictions of new samples stay apart from the measured results of a workspace."""

import os

import numpy as np
import pytest
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._workspace import open_workspace
from reads import everything
from test_run_result import data

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


def _ridge(alpha=1.0):
    return {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": alpha}}}


STACK = [{"branch": [[_ridge()], [_ridge(10.0)]]}, {"merge": "predictions"}, _ridge()]
SPLITS = {3: {"split": "kfold", "params": {"n_splits": 3}}, 1: {"split": "shuffle_split", "params": {"n_splits": 1, "test_size": 0.25}}}
NAMES = ["lot.Z", "Thé vert n° 8"]


def _run(root, steps, *, test_rows=True, splits=3, **options):
    """A run on 24 rows, 4 of them test rows unless there are none."""
    record = data()
    record["fold_ids"] = [None] * 24
    if not test_rows:
        record["dataset"]["partitions"]["values"] = ["train"] * 24
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"root_seed": 5, "pipeline": [SPLITS[splits], *steps]}, **options}
    return run_pipeline(record, recipe, workspace=root)


def _new(rows=2):
    return np.array(data()["dataset"]["sources"][0]["array"]["values"][:rows]) + 0.5


@pytest.mark.parametrize("steps", [[_ridge()], STACK], ids=["ridge", "stack"])
@pytest.mark.parametrize("case", [{}, {"test_rows": False}, {"test_rows": False, "splits": 1}], ids=["test-rows", "folds-only", "single-split"])
def test_predictions_without_measured_values_change_no_result(tmp_path, steps, case):
    root = tmp_path / "workspace"
    run = _run(root, steps, **case)
    measured = everything(run)
    made = run.best.predict(_new(), NAMES)
    with open_workspace(root) as workspace:
        workspace.save_predictions(made, "June", {"plot": "north"})
        revision = workspace.revision
        # The same predictions again are the same entry. Others need another name.
        workspace.save_predictions(made, "June", {"plot": "north"})
        assert workspace.revision == revision
        with pytest.raises(RuntimeError, match="identity_conflict"):
            workspace.save_predictions(run.best.predict(_new() + 1.0, NAMES), "June")
        with pytest.raises(RuntimeError, match="name"):
            workspace.save_predictions(made, " ")
        backup = workspace.backup(tmp_path / "backup")
    with open_workspace(backup) as workspace:
        saved = workspace.saved_predictions()
        assert (saved["predictions"].tolist(), saved["n_rows"].tolist()) == (["June"], [2])
        assert saved["metadata"].tolist() == [{"plot": "north"}]
        read, results = workspace.load_predictions("June"), workspace.results()
        with pytest.raises(ValueError, match="no predictions under the name `July`"):
            workspace.load_predictions("July")
    assert read.sample_ids.tolist() == NAMES
    np.testing.assert_array_equal(read.predicted, made.predicted)
    assert read.targets == made.targets
    assert read.measured is None or np.isnan(read.measured).all()
    assert len(read.intervals) == 0
    with pytest.warns(UserWarning, match="There is no score"):
        assert np.isnan(read.score("rmse"))
    np.testing.assert_equal(everything(results), measured)
    assert NAMES[0] not in results.models.predictions("cv").sample_ids.tolist()
    # The values that are measured later give their score: errors of 0.5 and 1.
    later = read.with_measured(dict(zip(NAMES, made.predicted - [0.5, 1.0], strict=True)))
    assert later.score("rmse") == pytest.approx(np.sqrt((0.25 + 1.0) / 2))


def test_a_run_without_a_refit_predicts_no_new_sample(tmp_path):
    run = _run(tmp_path / "workspace", [_ridge()], test_rows=False, refit=False)
    with pytest.raises(ValueError, match="cannot predict new samples"):
        run.best.predict(_new(), NAMES)
    assert native_workspace(tmp_path / "workspace", "saved_predictions")["result"] == []
