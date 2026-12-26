"""Public workspace results distinguish prediction fusion from independent source fits."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.workspace.store import WorkspaceStore


@pytest.fixture
def source_cohort():
    x = np.random.default_rng(42).standard_normal((44, 5)).astype(np.float32)
    y = (3 * x[:, 0] - 4 * x[:, 4] + x[:, 2] / 2).astype(np.float32)
    sources = [x[:, :2], x[:, 2:]]
    dataset = SpectroDataset("source-fusion")
    dataset.set_task_type("regression")
    dataset.add_samples([x[:36] for x in sources], {"partition": "train"})
    dataset.add_samples([x[36:] for x in sources], {"partition": "test"})
    dataset.add_targets(y)
    return dataset, sources, y


@pytest.mark.parametrize("by_source", [True, False], ids=["by_source", "shared"])
def test_the_mean_of_models_has_its_own_scores_and_predictions(tmp_path, source_cohort, by_source):
    dataset, sources, truth = source_cohort
    train, test = np.arange(36), np.arange(36, 44)
    concatenated = np.hstack(sources)
    if by_source:
        models = [(x, 1.7) for x in sources]
        branch = {"by_source": True, "steps": [Ridge(alpha=1.7)]}
    else:
        models = [(concatenated, 0.1), (concatenated, 125.0)]
        branch = [[Ridge(alpha=alpha)] for _, alpha in models]
        dataset = SpectroDataset("shared-fusion")
        dataset.set_task_type("regression")
        dataset.add_samples(concatenated[train], {"partition": "train"})
        dataset.add_samples(concatenated[test], {"partition": "test"})
        dataset.add_targets(truth)

    def mean_predictions(fit, evaluate):
        return np.mean([Ridge(alpha=alpha).fit(x[fit], truth[fit]).predict(x[evaluate]) for x, alpha in models], axis=0)

    splitter = KFold(3)
    oof = np.empty(len(train))
    for fit, validation in splitter.split(train):
        oof[validation] = mean_predictions(fit, validation)
    heldout = mean_predictions(train, test)
    joint = Ridge(alpha=1.7).fit(concatenated[train], truth[train]).predict(concatenated[test])
    assert np.max(np.abs(heldout - joint)) > 1

    recipe = [splitter, {"branch": branch}, {"merge": "mean"}]
    new = SpectroDataset("new")
    new.add_samples([x[test[::-1]] for x in sources] if by_source else concatenated[test[::-1]], {"partition": "test"})
    with nirs4all.run(recipe, dataset, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.square(oof - truth[train]))), abs=1e-5)
        assert result.best_rmse == pytest.approx(np.sqrt(np.mean(np.square(heldout - truth[test]))), abs=1e-5)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(result.final, new, verbose=0).y_pred), heldout[::-1], atol=1e-5, rtol=0)


def test_workspace_keeps_unsplit_source_models_separate_and_unranked(tmp_path, source_cohort):
    dataset, sources, truth = source_cohort
    train, test = np.arange(36), np.arange(36, 44)
    path = tmp_path / "workspace"
    alphas = {"source_0": 0.3, "source_1": 4.0}
    ids = [f"leaf.{index}" for index in test]
    request = {
        "sample_ids": ids,
        "sources": {name: {"sample_ids": ids[::-1], "values": features[test[::-1]]}
                    for name, features in zip(alphas, sources, strict=True)},
    }
    recipe = [
        {"branch": {"by_source": True, "steps": {
            name: [Ridge(alpha=alpha)] for name, alpha in alphas.items()
        }}},
        {"merge": "auto"},
    ]
    with pytest.warns(NoSplitEvaluationWarning, match="No splitter provided"), nirs4all.run(
        recipe, dataset, engine="dag-ml", workspace_path=path, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        assert np.isnan(result.cv_best_score)
        assert not result.final
        assert not result.best and np.isnan(result.best_rmse)
        assert not result.predictions.top(1, score_scope="refit")
        rows = [row for row in result.predictions.to_dicts() if row["partition"] == "test"]
        selected, = (row for row in rows if row["branch_name"] == "source_1")
        with patch("joblib.load", side_effect=AssertionError("live prediction loaded a model")):
            live = nirs4all.predict(selected, request, verbose=0)

    with pytest.raises(ValueError, match="trust_host_state"):
        nirs4all.predict({"chain_id": selected["chain_id"], "workspace_path": path}, request, verbose=0)

    with WorkspaceStore.open_readonly(path) as store:
        summaries = {row["branch_name"]: row for row in store.query_chain_summaries().to_dicts()}
        assert set(summaries) == set(alphas)
        for (name, alpha), features in zip(alphas.items(), sources, strict=True):
            chain = summaries[name]
            assert chain["selection_val_score"] is None
            (test_row,) = store.get_chain_predictions(chain["chain_id"], partition="test", fold_id="final").to_dicts()
            row = store.get_prediction(test_row["prediction_id"], load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], test)
            expected = Ridge(alpha=alpha).fit(features[train], truth[train]).predict(features[test])
            np.testing.assert_array_equal(row["y_true"], truth[test])
            np.testing.assert_allclose(row["y_pred"], expected, rtol=0, atol=1e-5)
            assert chain["output_binding_id"] == f"output:{name}"
            replay = nirs4all.predict(data=request, chain_id=chain["chain_id"], workspace_path=path,
                                      trust_host_state=True, verbose=0)
            np.testing.assert_allclose(replay.y_pred, expected, rtol=0, atol=1e-5)
            assert list(replay.sample_ids) == ids
            assert replay.metadata["execution_profile"] == "initial_full_refit_package_replay"
            assert replay.metadata["training_performed"] is False
            if name == "source_1":
                assert list(live.sample_ids) == ids
                np.testing.assert_array_equal(live.y_pred, replay.y_pred)
