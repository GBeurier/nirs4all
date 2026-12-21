"""Measure built-in transfer selection and replay its retained preprocessing."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

import nirs4all
from nirs4all.analysis import TransferPreprocessingSelector
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline, installation


@pytest.mark.parametrize(
    "configuration",
    [
        pytest.param({"preprocessing_spec": {"class": "third_party.Preprocessing"}}, id="arbitrary-constructor"),
        pytest.param({"applicability_checks": {"snv": "third_party.check"}}, id="application-callback"),
        pytest.param({"metric_weights": {"centroid": {"class": "third_party.Score"}}}, id="nested-component"),
        pytest.param({"preset": "full", "source_partition": "test", "target_partition": "train"}, id="supervised-on-test"),
    ],
)
def test_measured_transfer_refuses_open_ended_or_leaking_configuration(configuration):
    with (
        patch("nirs4all.pipeline.config.component_serialization.deserialize_component", side_effect=AssertionError("admission deserialized a constructor")),
        pytest.raises(ValueError, match="measured AutoTransfer"),
    ):
        check_host_pipeline([{"auto_transfer_preproc": configuration}, PLSRegression(3)])


def test_measured_transfer_publishes_and_replays_its_fitted_recommendation(tmp_path: Path):
    rng = np.random.default_rng(1951)
    source, target = rng.normal(size=(24, 31)), rng.normal(loc=0.15, size=(12, 31))
    dataset = SpectroDataset("measured-transfer")
    dataset.add_samples(source, {"partition": "train"})
    dataset.add_samples(target, {"partition": "test"})
    dataset.add_targets(np.concatenate((source[:, 0], target[:, 0])).reshape(-1, 1))
    steps = [{"auto_transfer_preproc": {"preset": "fast", "top_k": 2, "use_augmentation": True, "verbose": 0}}, PLSRegression(3)]

    providers = check_host_pipeline(steps)
    files = {Path(component["path"]).name for component in installation(providers)["components"]}
    assert {"auto_transfer.py", "auto_transfer_preproc.py", "selector.py", "presets.py", "results.py", "transfer_utils.py", "transfer_metrics.py"} <= files

    workspace = tmp_path / "workspace"
    with nirs4all.run(
        steps, dataset, engine="dag-ml", workspace_path=workspace, save_artifacts=True, save_charts=False, verbose=0,
    ) as training:
        (receipt,) = training.per_dataset.values()
        (final,) = training.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        measured = dict(zip(final["sample_indices"], np.ravel(final["y_pred"]), strict=True))
    order = [8, 2, 10]
    with patch.object(TransferPreprocessingSelector, "fit", side_effect=AssertionError("cold replay repeated selection")):
        result = nirs4all.predict(
            chain_id=receipt["run_id"], workspace_path=workspace, data=target[order], engine="dag-ml", trust_host_state=True,
        )
    np.testing.assert_allclose(np.ravel(result.y_pred), [measured[len(source) + i] for i in order], rtol=1e-7)
