"""Public workspace results distinguish prediction fusion from independent source fits."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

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
def test_workspace_retains_oof_and_heldout_mean_of_source_local_predictions(tmp_path, source_cohort, by_source):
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

    path = tmp_path / "workspace"
    recipe = [splitter, {"branch": branch}, {"merge": "mean"}]
    ids = [f"leaf.{index}" for index in test[::-1]]
    request = {"X": concatenated[test[::-1]], "sample_ids": ids}
    with nirs4all.run(recipe, dataset, engine="dag-ml", workspace_path=path, save_artifacts=True, save_charts=False, verbose=0) as result:
        expected_cv = np.sqrt(np.mean(np.square(oof - truth[train])))
        assert result.cv_best_score == pytest.approx(expected_cv, abs=1e-5)
        assert result.best_rmse == pytest.approx(np.sqrt(np.mean(np.square(heldout - truth[test]))), abs=1e-5)
        selected = result.best_final
        with patch("joblib.load", side_effect=AssertionError("live prediction loaded a model")):
            live = nirs4all.predict(selected, request, verbose=0)
        assert list(live.sample_ids) == ids
        np.testing.assert_allclose(np.ravel(live.y_pred), heldout[::-1], atol=1e-5, rtol=0)

    with pytest.raises(ValueError, match="trust_host_state"):
        nirs4all.predict({"chain_id": selected["chain_id"], "workspace_path": path}, request, verbose=0)
    cold = nirs4all.predict(selected, request, trust_host_state=True, verbose=0)
    assert list(cold.sample_ids) == ids
    assert cold.metadata["training_performed"] is False
    np.testing.assert_array_equal(live.y_pred, cold.y_pred)

    with open_workspace(path) as workspace:
        (run,) = workspace.runs()
        rows = workspace.query_predictions(run["run_id"])
    (final,) = (
        row for row in rows
        if row["partition"] == "test" and row["fold_id"] == "final"
        and row["score_links"]["test"]["report"]["producer_node"] == "merge:fusion"
    )
    assert final["sample_indices"] == test.tolist()
    assert len(set(final["sample_ids"])) == len(test)
    np.testing.assert_array_equal(final["y_true"], truth[test])
    np.testing.assert_allclose(final["y_pred"], heldout, rtol=0, atol=1e-5)
    (validation,) = (
        row for row in rows
        if row["partition"] == "val" and row["fold_id"] == "avg"
        and row["score_links"]["val"]["report"]["producer_node"] == "merge:fusion"
    )
    order = validation["sample_indices"]
    assert sorted(order) == train.tolist()
    assert len(set(validation["sample_ids"])) == len(train)
    np.testing.assert_array_equal(validation["y_true"], truth[order])
    np.testing.assert_allclose(validation["y_pred"], oof[order], rtol=0, atol=1e-5)


def test_fusion_without_test_uses_measured_training_points_and_validation_selection(tmp_path, source_cohort):
    _, sources, truth = source_cohort
    x = np.hstack(sources)
    alphas = [0.1, 125.0]
    recipe = [KFold(3), {"branch": [[Ridge(alpha=alpha)] for alpha in alphas]}, {"merge": "mean"}]
    fitted = np.mean([Ridge(alpha=alpha).fit(x, truth).predict(x) for alpha in alphas], axis=0)
    path = tmp_path / "train"
    with nirs4all.run(recipe, (x, truth), engine="dag-ml", workspace_path=path, save_charts=False, verbose=0) as result:
        assert result.best_final["partition"] == "train"
        assert result.best_final["val_score"] == pytest.approx(result.cv_best_score)
        assert result.best_final["train_score"] != pytest.approx(result.cv_best_score)
    with open_workspace(path) as workspace:
        (run,) = workspace.runs()
        rows = workspace.query_predictions(run["run_id"])
    assert not any(row["partition"] == "test" for row in rows)
    (final,) = (row for row in rows if row["fold_id"] == "final")
    assert final["score_links"]["train"]["report"]["producer_node"] == "merge:fusion"
    order = final["sample_indices"]
    assert sorted(order) == list(range(len(x)))
    np.testing.assert_array_equal(final["y_true"], truth[order])
    np.testing.assert_allclose(final["y_pred"], fitted[order], atol=1e-5, rtol=0)
    replay = nirs4all.predict(data=x, chain_id=run["run_id"], workspace_path=path, trust_host_state=True, verbose=0)
    np.testing.assert_allclose(np.ravel(replay.y_pred), fitted, atol=1e-5, rtol=0)


def test_typed_source_fusion_reorders_an_inference_cohort_by_sensor_and_sample_identity(tmp_path):
    from nirs4all_io import MultimodalDataset, TensorSource

    from tests.integration.api.test_attested_by_source_packages import _data

    cohort = _data("regression")
    recipe = [GroupKFold(3), {"branch": {"by_source": True, "steps": [Ridge(alpha=1.7)]}}, {"merge": "mean"}]
    path = tmp_path / "typed"
    with nirs4all.run(recipe, cohort, engine="dag-ml", workspace_path=path, save_charts=False, verbose=0) as result:
        selected = result.best_final
        assert selected["partition"] == "test"
    rows = [80, 74, 76]
    ids = [cohort.sample_ids[row] for row in rows]
    request = MultimodalDataset({
        name: TensorSource(source.values[rows[::-1]], ids[::-1], representation_id="tabular_numeric")
        for name, source in reversed(list(cohort.sources.items()))
    }, sample_ids=ids, partitions=["predict"] * len(ids))
    expected = np.mean([
        Ridge(alpha=1.7).fit(source.values[:72], cohort.y[:72]).predict(source.values[rows]).ravel()
        for source in cohort.sources.values()
    ], axis=0)
    replay = nirs4all.predict(selected, request, trust_host_state=True, verbose=0)
    assert list(replay.sample_ids) == ids
    assert replay.metadata["training_performed"] is False
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, atol=1e-13, rtol=0)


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
        assert not result.best_final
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
