"""Public and controller AutoTransfer selection cannot receive held-out labels."""

from typing import Any

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.analysis import TransferPreprocessingSelector
from nirs4all.controllers.data.auto_transfer_preproc import AutoTransferPreprocessingController
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.dagml.auto_transfer import DagMLAutoTransferPreprocessor


@pytest.fixture
def transfer_data() -> tuple[SpectroDataset, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(16)
    x_train = rng.normal(size=(24, 16))
    x_test = rng.normal(loc=0.15, size=(10, 16))
    y_train = x_train[:, 0] + 0.25 * x_train[:, 1]
    dataset = SpectroDataset("transfer_train_scope")
    dataset.add_samples(x_train, {"partition": "train"})
    dataset.add_samples(x_test, {"partition": "test"})
    dataset.add_targets(np.concatenate([y_train, 500.0 + x_test[:, 0]]).reshape(-1, 1))
    return dataset, x_train, x_test, y_train


@pytest.mark.parametrize("stage", [
    {"preset": "full"},
    {"preset": "full", "run_stage4": False},  # The named preset takes precedence.
    {"preset": None, "run_stage4": True},
])
def test_supervised_transfer_refuses_test_source_without_workspace(transfer_data, stage, monkeypatch) -> None:
    dataset, *_ = transfer_data
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")

    def unexpected_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Supervised selection on retained test rows must refuse before selector fit")

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", unexpected_fit)
    config = {**stage, "source_partition": "test", "target_partition": "train", "verbose": 0}
    with pytest.raises(DagMlRuntimeError, match="cannot use test targets for supervised selection"):
        nirs4all.run(
            [KFold(2), {"auto_transfer_preproc": config}, Ridge()], dataset,
            engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        )


@pytest.mark.parametrize("path", ["controller", "dag"])
@pytest.mark.parametrize("source_partition", ["train", "test"])
def test_selector_receives_only_training_targets(transfer_data, path, source_partition, monkeypatch) -> None:
    dataset, x_train, x_test, y_train = transfer_data
    x_by_partition = {"train": x_train, "test": x_test}
    target_partition = "test" if source_partition == "train" else "train"
    config = {
        "preset": "fast", "run_stage4": True,  # Fast's effective selection is unsupervised.
        "source_partition": source_partition, "target_partition": target_partition,
        "apply_recommendation": False, "preprocessing_spec": {"_or_": ["snv"]}, "verbose": 0,
    }
    fit = TransferPreprocessingSelector.fit
    seen = []

    def observe(selector, x_source, x_target, y_source=None, y_target=None):
        assert not selector.run_stage4
        np.testing.assert_allclose(x_source, x_by_partition[source_partition], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(x_target, x_by_partition[target_partition], rtol=1e-6, atol=1e-7)
        for partition, labels in zip((source_partition, target_partition), (y_source, y_target), strict=True):
            if partition == "test":
                assert labels is None
            else:
                np.testing.assert_allclose(labels, y_train, rtol=1e-6, atol=1e-7)
        seen.append(True)
        return fit(selector, x_source, x_target, y_source, y_target)

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", observe)
    if path == "controller":
        controller = AutoTransferPreprocessingController()
        controller._execute_train_mode(controller._parse_config(config), dataset, ExecutionContext(), RuntimeContext())
    else:
        views = {
            partition: (x, dataset.y({"partition": partition}).ravel())
            for partition, x in x_by_partition.items()
        }
        DagMLAutoTransferPreprocessor(config).select_with_views(views)
    assert seen == [True]


def test_public_supervised_transfer_uses_only_fold_training_labels(transfer_data, monkeypatch) -> None:
    dataset, x_train, x_test, y_train = transfer_data
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    splitter = KFold(2)
    expected = [tuple(sorted(y_train[indices].astype(np.float32))) for indices, _ in splitter.split(x_train)]
    seen = []
    fit = TransferPreprocessingSelector.fit

    def observe(selector, x_source, x_target, y_source=None, y_target=None):
        assert selector.run_stage4
        assert y_target is None
        np.testing.assert_allclose(x_target, x_test, rtol=1e-6, atol=1e-7)
        seen.append(tuple(sorted(y_source)))
        return fit(selector, x_source, x_target, y_source, y_target)

    monkeypatch.setattr(TransferPreprocessingSelector, "fit", observe)
    config = {
        "preset": None, "run_stage4": True, "stage4_top_k": 1, "n_components": 2,
        "apply_recommendation": False, "preprocessing_spec": {"_or_": ["snv"]}, "verbose": 0,
    }
    with nirs4all.run(
        [splitter, {"auto_transfer_preproc": config}, Ridge()], dataset,
        engine="dag-ml", refit=False, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        assert np.isfinite(result.cv_best_score)
    assert sorted(seen) == sorted(expected)
