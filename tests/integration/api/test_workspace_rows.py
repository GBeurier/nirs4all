"""A result row names the same refit before and after a save."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import nirs4all as n4a


pytestmark = pytest.mark.sklearn


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("stored")
    x = pd.DataFrame([[0, 0], [1, 1], [2, 4], [3, 2], [4, 2], [5, 4]], columns=["a", "b"], dtype=float)
    y = np.array([1.1, 2.2, 4.3, 4.4, 5.5, 7.6])
    choices = [{"class": "n4m:models.regularized.ridge", "params": {"scale_x": False, "alpha": alpha}} for alpha in (0.1, 1000.0)]
    session = n4a.session([{"split": "kfold", "n_splits": 2}, {"model": {"_or_": choices}}], workspace_path=tmp_path / "ws", save_charts=False, verbose=0, random_state=7)
    run = session.run((x, y), refit={"top_k": 2})
    experiment = n4a.save_experiment(run, tmp_path / "run")
    with n4a.open_workspace(tmp_path / "ws") as workspace:
        yield x, y, session, workspace, experiment


def test_each_saved_row_uses_its_own_model(saved, tmp_path):
    x, y, session, workspace, experiment = saved
    rows = n4a.results(workspace, n=2)
    assert len(rows) == 2
    archive = n4a.export(session, tmp_path / "run.n4a")
    for row in rows[::-1]:
        expected = Ridge(row["params"]["alpha"]).fit(x, y).predict(x)
        for source in (workspace, session, experiment, experiment.path, archive, archive.read_bytes()):
            np.testing.assert_allclose(n4a.predict(n4a.model(source, row), x).y_pred, expected)
        np.testing.assert_allclose(n4a.predict(row, x).y_pred, expected)
        path = workspace.export_model(row, tmp_path / f'{row["params"]["alpha"]}.n4a')
        np.testing.assert_allclose(n4a.predict(path, x).y_pred, expected)


def test_query_and_best_rows_keep_their_run(saved):
    x, y, _, workspace, experiment = saved
    rows = workspace.predictions().filter_predictions(fold_id="final", partition="train", load_arrays=False)
    assert len(rows) == 2
    for row in [*rows, n4a.results(workspace, "best")["cv"], n4a.results(experiment, "best")["final"]]:
        expected = Ridge(row["params"]["alpha"]).fit(x, y).predict(x)
        np.testing.assert_allclose(n4a.predict(row, x).y_pred, expected)
    fold = workspace.predictions().top(1, score_scope="folds")[0]
    with pytest.raises(ValueError, match="single fold"):
        n4a.model(workspace, fold)


def test_experiment_folder_robustness(saved):
    x, y, session, _, experiment = saved
    cohort = (x + 1, y + 1)
    report = n4a.robustness(experiment.path, cohort)
    expected = n4a.predict(session, x + 1).y_pred
    assert report["reference"]["metrics"][0]["metrics"]["rmse"] == pytest.approx(np.mean((expected - y - 1) ** 2) ** 0.5)


def test_explain_binds_dataframe_names_once(saved):
    x, _, session, _, _ = saved
    ids = list("abcdef")
    frame = x.iloc[:, ::-1]
    expected = n4a.predict(session, frame, sample_ids=ids)
    why = n4a.explain(session, frame, sample_ids=ids, sample_indices=[0, 5], method="exact", verbose=0, plots_visible=False).to_explanation_v1()
    assert why["rows"]["sample_ids"] == ["a", "f"]
    np.testing.assert_allclose(np.ravel(why["prediction"]), expected.y_pred[[0, 5]])
