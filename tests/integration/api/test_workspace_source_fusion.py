"""Public workspace results distinguish prediction fusion from independent source fits."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored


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
    request = {"X": [x[test[::-1]] for x in sources] if by_source else concatenated[test[::-1]], "sample_ids": ids}
    with nirs4all.run(recipe, dataset, workspace_path=path, save_artifacts=True, save_charts=False, verbose=0) as result:
        expected_cv = np.sqrt(np.mean(np.square(oof - truth[train])))
        assert result.cv_best_score == pytest.approx(expected_cv, abs=1e-5)
        assert result.best_rmse == pytest.approx(np.sqrt(np.mean(np.square(heldout - truth[test]))), abs=1e-5)
        selected = result.final
        with patch("joblib.load", side_effect=AssertionError("live prediction loaded a model")):
            live = nirs4all.predict(selected, request)
        assert list(live.sample_ids) == ids
        np.testing.assert_allclose(np.ravel(live.y_pred), heldout[::-1], atol=1e-5, rtol=0)

    cold = predict_stored(path, selected["run_id"], request)
    assert list(cold.sample_ids) == ids
    np.testing.assert_allclose(np.ravel(live.y_pred), np.ravel(cold.y_pred), rtol=1e-12)

    with open_workspace(path) as workspace:
        (run,) = workspace.runs()
        rows = workspace.query_predictions(run["run_id"])
    (final,) = (
        row for row in rows
        if row["partition"] == "test" and row["fold_id"] == "final"
        and row["model_name"].startswith("mean of 2")
    )
    assert final["sample_indices"] == test.tolist()
    assert len(set(final["sample_ids"])) == len(test)
    np.testing.assert_array_equal(final["y_true"], truth[test])
    np.testing.assert_allclose(final["y_pred"], heldout, rtol=0, atol=1e-5)
    (validation,) = (
        row for row in rows
        if row["partition"] == "val" and row["fold_id"] == "avg"
        and row["model_name"].startswith("mean of 2")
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
    with nirs4all.run(recipe, (x, truth), workspace_path=path, save_charts=False, verbose=0) as result:
        assert result.final["partition"] == "train"
        assert result.final["val_score"] == pytest.approx(result.cv_best_score)
        assert result.final["train_score"] != pytest.approx(result.cv_best_score)
    with open_workspace(path) as workspace:
        (run,) = workspace.runs()
        rows = workspace.query_predictions(run["run_id"])
    assert not any(row["partition"] == "test" for row in rows)
    (final,) = (row for row in rows if row["fold_id"] == "final" and row["model_name"].startswith("mean of 2"))
    order = final["sample_indices"]
    assert sorted(order) == list(range(len(x)))
    np.testing.assert_array_equal(final["y_true"], truth[order])
    np.testing.assert_allclose(final["y_pred"], fitted[order], atol=1e-5, rtol=0)
    replay = predict_stored(path, run["run_id"], x)
    np.testing.assert_allclose(np.ravel(replay.y_pred), fitted, atol=1e-5, rtol=0)


def test_typed_source_fusion_reorders_an_inference_cohort_by_sensor_and_sample_identity(tmp_path):
    from nirs4all_io import MultimodalDataset, TensorSource

    rng = np.random.default_rng(409)
    latent = rng.normal(size=(84, 3))
    names = [f"sample.{index}" for index in range(84)]
    cohort = MultimodalDataset(
        {f"sensor{index}": TensorSource(latent + index / 9 + rng.normal(scale=0.04, size=latent.shape), names, representation_id="tabular_numeric") for index in range(2)},
        sample_ids=names, y=latent @ [2, -0.7, 0.4], target_names=["y"], task_type="regression",
        groups=[f"group-{index // 6}" for index in range(84)], partitions=["train"] * 72 + ["test"] * 12, name="sensors",
    )
    recipe = [GroupKFold(3), {"branch": {"by_source": True, "steps": [Ridge(alpha=1.7)]}}, {"merge": "mean"}]
    path = tmp_path / "typed"
    with nirs4all.run(recipe, cohort, workspace_path=path, save_charts=False, verbose=0) as result:
        selected = result.final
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
    replay = nirs4all.predict(selected, request)
    assert list(replay.sample_ids) == ids
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, atol=1e-13, rtol=0)
