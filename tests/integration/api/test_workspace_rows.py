"""A model is the same refit before and after a save."""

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
    folder = run.save(tmp_path / "run")
    with n4a.open_workspace(tmp_path / "ws") as workspace:
        yield x, y, run, workspace, folder


def test_each_saved_model_is_its_own(saved, tmp_path):
    x, y, run, workspace, folder = saved
    ids = [model.id for model in workspace.results().models.top(2)]
    assert len(ids) == 2
    for name in ids[::-1]:
        alpha = run.models.get(name).params["alpha"]
        expected = Ridge(alpha).fit(x, y).predict(x)
        file = workspace.results().models.get(name).export(tmp_path / f"{alpha}.n4a")
        for model in (run.models.get(name), workspace.results().models.get(name), n4a.open_results(folder).models.get(name), file):
            np.testing.assert_allclose(n4a.predict(model, x).predicted, expected)


def test_the_best_models_keep_their_run(saved):
    x, y, run, workspace, folder = saved
    models = list(workspace.results().models.filter(refitted=True))
    assert len(models) == 2
    for model in [*models, workspace.results().best, n4a.open_results(folder).best]:
        assert model.run == run.best.run
        np.testing.assert_allclose(n4a.predict(model, x).predicted, Ridge(model.params["alpha"]).fit(x, y).predict(x))
    with pytest.raises(ValueError, match="fold0"):
        n4a.predict(models[0], x, predictor="fold0")


def test_robustness_of_a_folder_of_results(saved):
    x, y, run, _, folder = saved
    cohort = (x + 1, y + 1)
    report = n4a.robustness(folder, cohort)
    expected = n4a.predict(run, x + 1).predicted
    assert report["reference"]["metrics"][0]["metrics"]["rmse"] == pytest.approx(np.mean((expected - y - 1) ** 2) ** 0.5)


def test_explain_binds_dataframe_names_once(saved):
    x, _, run, _, _ = saved
    ids = list("abcdef")
    frame = x.iloc[:, ::-1]
    expected = n4a.predict(run, frame, sample_ids=ids)
    why = n4a.explain(run, frame, sample_ids=ids, sample_indices=[0, 5], method="exact", verbose=0, plots_visible=False).to_explanation_v1()
    assert why["rows"]["sample_ids"] == ["a", "f"]
    np.testing.assert_allclose(np.ravel(why["prediction"]), expected.predicted[[0, 5]])
