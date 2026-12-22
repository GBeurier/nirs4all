"""ResidualModel target axes and unsupported-model boundaries."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore

from ._datasets import dataset_path


def _text_labels() -> SpectroDataset:
    dataset = SpectroDataset("grades")
    dataset.add_samples(np.random.default_rng(7).normal(size=(24, 4)), {"partition": "train"})
    dataset.add_targets(np.array(["low", "medium", "high"])[np.arange(24) % 3])
    return dataset


@pytest.mark.parity
@pytest.mark.parametrize("dataset", [
    # Without a declared task, its integers 8 to 18 are measured values for a regressor, and the model runs.
    lambda: DatasetConfigs(dataset_path("classification"), task_type="multiclass_classification"),
    _text_labels,
], ids=["declared classes", "text labels"])
def test_residual_classification_is_refused_before_fit(tmp_path, monkeypatch, dataset):
    pipeline = [
        KFold(2),
        {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
    ]
    from nirs4all_core import native_workspace

    def forbid_fit(*args, **kwargs):
        pytest.fail("Residual classification reached fit")

    monkeypatch.setattr(Ridge, "fit", forbid_fit)
    workspace = tmp_path / "classification"
    native_workspace(workspace, "create", project_id="residual-classification")
    before = native_workspace(workspace, "list", read_only=True)
    with pytest.raises(RtError, match="ResidualModel requires a regression target") as error:
        nirs4all.run(
            pipeline, dataset(), engine="dag-ml", refit=False,
            workspace_path=workspace, save_artifacts=False, save_charts=False, verbose=0,
        )
    assert error.value.cause == "unsupported_shape"
    assert native_workspace(workspace, "list", read_only=True) == before


@pytest.mark.parity
def test_residual_multi_target_preserves_validation_axes_after_reopen(tmp_path):
    source = tmp_path / "multi_target"
    source.mkdir()
    rng = np.random.default_rng(7)
    expected_targets = {}
    for partition, count in (("train", 40), ("test", 10)):
        features = rng.normal(size=(count, 8))
        targets = np.column_stack((2 * features[:, 0] + features[:, 1], features[:, 2] - 3 * features[:, 3]))
        expected_targets[partition] = targets
        pd.DataFrame(features, columns=[f"x{index}" for index in range(8)]).to_csv(
            source / f"X{partition}.csv", index=False, sep=";",
        )
        pd.DataFrame(targets, columns=["y1", "y2"]).to_csv(
            source / f"Y{partition}.csv", index=False, sep=";",
        )
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
    ]
    workspace = tmp_path / "multi_target_workspace"
    with nirs4all.run(
        pipeline, source, engine="dag-ml", refit=False, workspace_path=workspace,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (run,) = result.per_dataset.values()
        rows = {(row["partition"], str(row["fold_id"])): row for row in result.predictions.to_dicts(load_arrays=True)}
    assert rows.keys() >= {("val", label) for label in ("0", "1", "avg", "w_avg")}
    assert ("test", "final") not in rows
    with WorkspaceStore.open_readonly(workspace) as reopened:
        reopened.check_identity(run["workspace_id"], run["workspace_revision"])
        records = {row["prediction_id"]: row for row in reopened.iter_prediction_records(run_id=run["run_id"])}
    splits = list(pipeline[0].split(expected_targets["train"]))
    # The spectral CSV adapter exposes positional target names in DAG.
    # Their columns must still preserve the source file's y1/y2 order.
    target_names = ["y0", "y1"]
    for label in ("0", "1", "avg", "w_avg"):
        row = rows["val", label]
        record = records[row["id"]]
        samples = row["sample_indices"]
        expected_indices = splits[int(label)][1] if label.isdigit() else range(40)
        assert sorted(samples) == sorted(expected_indices)
        assert record["sample_ids"] == row["metadata"]["physical_sample_id"]
        assert record["result_metadata"]["dagml_projection"]["target_names"] == target_names
        truth = expected_targets["train"][samples]
        np.testing.assert_array_equal(record["y_true"], truth)
        points = np.asarray(row["y_pred"])
        assert points.shape == truth.shape == (len(samples), 2)
        assert np.isfinite(points).all()
        np.testing.assert_array_equal(record["y_pred"], points)
        assert not np.array_equal(points[:, 0], points[:, 1])
        for column, target in enumerate(target_names):
            expected_rmse = root_mean_squared_error(truth[:, column], points[:, column])
            assert record["scores"]["val"][f"rmse:{target}"] == pytest.approx(expected_rmse, abs=1e-6)


@pytest.mark.parity
@pytest.mark.parametrize("retained", [False, True])
def test_nested_residual_refuses_without_fitting_or_publishing(tmp_path, monkeypatch, retained):
    """An unsupported composite must fail before fitting either Ridge."""
    from nirs4all_core import native_workspace

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")

    def forbid_fit(*args, **kwargs):
        pytest.fail("unsupported nested ResidualModel reached fit")

    monkeypatch.setattr(Ridge, "fit", forbid_fit)
    rng = np.random.default_rng(917)
    features = rng.normal(size=(28, 7))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=28)
    dataset = SpectroDataset("nested_residual_limit")
    dataset.add_samples(features[:24], {"partition": "train"}, headers=[str(index) for index in range(7)])
    dataset.add_samples(features[24:], {"partition": "test"})
    dataset.add_targets(targets.reshape(-1, 1))

    inner = ResidualModel(base=Ridge(alpha=1), learner=Ridge(alpha=1), gate=False)
    outer = ResidualModel(base=inner, learner=Ridge(alpha=1), gate=False)
    workspace = tmp_path / "nested_residual"
    native_workspace(workspace, "create", project_id="nested-residual")
    before = native_workspace(workspace, "list", read_only=True)
    with pytest.raises(RtError, match="Nested ResidualModel requires a separate residual graph") as error:
        nirs4all.run(
            [KFold(2, shuffle=True, random_state=1), {"model": outer}],
            dataset, engine="dag-ml", refit=True,
            workspace_path=workspace, save_artifacts=retained,
            save_charts=False, verbose=0,
        )
    assert error.value.cause == "unsupported_shape"
    assert native_workspace(workspace, "list", read_only=True) == before
