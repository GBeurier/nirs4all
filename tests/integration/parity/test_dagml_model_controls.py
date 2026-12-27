"""Public legacy/DAG-ML parity for neural model layout and TensorFlow controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

if TYPE_CHECKING:
    import nirs4all

pytest.importorskip("dag_ml")
try:
    import torch
except ImportError:
    pass
else:
    class FlatOnlyModule(torch.nn.Module):
        framework = "pytorch"

        def __init__(self) -> None:
            super().__init__()
            # A Conv1d child makes the default PyTorch layout 3D. The model's
            # actual forward contract intentionally requires the 2D override.
            self.conv = torch.nn.Conv1d(1, 1, 1)
            self.linear = torch.nn.Linear(16, 1)

        def forward(self, features):
            if features.ndim != 2:
                raise ValueError("this model requires force_layout='2d'")
            return self.linear(features)


@pytest.mark.torch
@pytest.mark.parity
def test_torch_force_layout_2d_reaches_fit_and_replays(tmp_path) -> None:
    pytest.importorskip("torch")
    import nirs4all

    rng = np.random.default_rng(23)
    x = rng.normal(size=(10, 16)).astype(np.float32)
    y = rng.normal(size=(10, 1)).astype(np.float32)
    pipeline = [KFold(2), {"model": FlatOnlyModule(), "force_layout": "2d", "train_params": {"epochs": 1, "batch_size": 4}}]

    # This profile exports an explicit host archive from the live run.
    result = nirs4all.run(pipeline, (x, y), save_artifacts=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    archive = result.export(tmp_path / "force_layout_2d.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x).y_pred), np.ravel(result.final["y_pred"]), rtol=1e-6, atol=1e-7)
    result.close()


@pytest.mark.tensorflow
@pytest.mark.parity
def test_tensorflow_custom_callbacks_refused_before_fit(tmp_path, monkeypatch) -> None:
    """The native path rejects undeclared Python callbacks before fitting."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    pytest.importorskip("tensorflow")
    from tensorflow.keras.callbacks import Callback

    import nirs4all
    from nirs4all.operators.models.tensorflow.nicon import customizable_decon

    class Probe(Callback):
        pass

    rng = np.random.default_rng(2401)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {
            "epochs": 1, "batch_size": 4, "custom_callbacks": [Probe()],
        }},
    ]
    with pytest.raises(ValueError, match="not JSON serializable"):
        nirs4all.run(pipeline, (x, y), workspace_path=tmp_path / "dagml", save_charts=False, verbose=0)


@pytest.mark.tensorflow
@pytest.mark.parity
def test_tensorflow_cyclic_lr_is_refused_before_fit(tmp_path, monkeypatch) -> None:
    """The native path rejects the legacy cyclic learning-rate declaration."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    tf = pytest.importorskip("tensorflow")
    if not isinstance(tf.keras.optimizers.Adam().learning_rate.dtype, str):
        pytest.skip("this Keras version does not have the Keras 3 learning-rate variable")
    import nirs4all
    from nirs4all.operators.models.tensorflow.nicon import customizable_decon

    rng = np.random.default_rng(2402)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {
            "epochs": 1, "batch_size": 2, "verbose": 0, "best_model_memory": False,
            "cyclic_lr": True, "cyclic_lr_params": {"base_lr": 0.0001, "max_lr": 0.001, "step_size": 1},
        }},
    ]
    with pytest.raises(ValueError, match="cyclic_lr"):
        nirs4all.run(pipeline, (x, y), workspace_path=tmp_path / "dagml", save_charts=False, verbose=0)


@pytest.mark.parity
def test_cv_without_refit_keeps_the_scores_and_no_final_model(tmp_path) -> None:
    import nirs4all

    rng = np.random.default_rng(25)
    x = rng.normal(size=(12, 8))
    y = 0.7 * x[:, 0] - 0.2 * x[:, 1] + 0.05
    pipeline = [KFold(2), Ridge(alpha=1.0)]
    legacy_best = 0.40695415506216076

    result = nirs4all.run(pipeline, (x, y), refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    np.testing.assert_allclose(result.cv_best_score, legacy_best, rtol=1e-6)
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val"}
    assert result.final is None
    with pytest.raises(RuntimeError, match="no fitted model"):
        result.export(tmp_path / "none.n4a")
    result.close()


def _sweep_reference(case: str) -> dict[str, Any]:
    """Read the scikit-learn results in float64 for the same sweep and data. In float32 they are the SDK 1.10.0 measurements."""
    fixture = Path(__file__).with_name("fixtures") / "historical-sweep-results.json"
    return json.loads(fixture.read_text(encoding="utf-8"))[case]


def _assert_sweep_rows(rows: list[dict[str, Any]], historical: dict[str, Any], partition: str, fold: str) -> None:
    """The variants have other names than in the reference, so they are paired by their score."""
    observed = sorted((row for row in rows if row["partition"] == partition and row["fold_id"] == fold), key=lambda row: row["val_score"])
    for row, expected in zip(observed, sorted(historical.values(), key=lambda row: row["val_score"]), strict=True):
        assert list(row["sample_indices"]) == expected["sample_indices"]
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected["y_pred"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(row["val_score"], expected["val_score"], rtol=1e-6)


def _assert_ranked_sweep(result: nirs4all.RunResult, historical: dict[str, Any]) -> None:
    rows = result.predictions.filter_predictions()
    _assert_sweep_rows(rows, historical["cv"], "val", "avg")
    _assert_sweep_rows(rows, historical["final"], "train", "final")


@pytest.mark.parity
def test_model_parameter_sweep_without_refit_keeps_all_cv_variants() -> None:
    import nirs4all

    rng = np.random.default_rng(29)
    x = rng.normal(size=(16, 8))
    y = rng.normal(size=16)
    pipeline = [KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 1000.0]}}]
    historical = _sweep_reference("parameter_cv")

    result = nirs4all.run(pipeline, (x, y), refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    historical_best = historical["best"]
    np.testing.assert_allclose(result.cv_best_score, historical_best, rtol=1e-6)
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val"}
    _assert_sweep_rows(result.predictions.filter_predictions(), historical["cv"], "val", "avg")
    result.close()


@pytest.mark.parity
def test_repetition_cv_without_refit_keeps_grouped_validation() -> None:
    import nirs4all
    from nirs4all.data.config import DatasetConfigs

    from ._datasets import PARSER_FIXTURES

    dataset = DatasetConfigs(str(PARSER_FIXTURES["aggregate_mean"]), repetition="sample_id")
    result = nirs4all.run([KFold(2), Ridge(alpha=1.0)], dataset, refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val", "test"}
    assert result.final is None
    folds = {row["fold_id"]: set(dataset.get_dataset_at(0).metadata()["sample_id"].iloc[row["sample_indices"]])
             for row in result.filter(partition="val") if row["fold_id"] in ("fold0", "fold1")}
    assert len(folds) == 2 and not folds["fold0"] & folds["fold1"], "a sample has all its scans in one fold"
    result.close()


@pytest.mark.parity
def test_operator_sweep_without_refit_keeps_all_cv_variants() -> None:
    import nirs4all

    rng = np.random.default_rng(31)
    x = rng.normal(size=(16, 8))
    y = 0.3 * x[:, 0] - 0.5 * x[:, 2] + rng.normal(size=16) * 0.1
    pipeline = [{"_or_": [StandardScaler(), MinMaxScaler()]}, KFold(2), Ridge(alpha=0.5)]
    historical = _sweep_reference("operator_cv")
    historical_best = historical["best"]

    result = nirs4all.run(pipeline, (x, y), refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val"}
    # Both engines must match the independent fold fits. Keep the global fit as a leakage witness.
    direct = np.empty_like(y)
    global_direct = np.empty_like(y)
    globally_scaled = StandardScaler().fit_transform(x)
    for train, val in KFold(2).split(x):
        direct[val] = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(x[train], y[train]).predict(x[val])
        global_direct[val] = Ridge(alpha=0.5).fit(globally_scaled[train], y[train]).predict(globally_scaled[val])
    np.testing.assert_allclose(result.cv_best_score, np.sqrt(np.mean((direct - y) ** 2)), rtol=1e-5)
    np.testing.assert_allclose(historical_best, np.sqrt(np.mean((direct - y) ** 2)), rtol=1e-5)
    assert not np.isclose(historical_best, np.sqrt(np.mean((global_direct - y) ** 2)), rtol=1e-5)
    _assert_sweep_rows(result.predictions.filter_predictions(), historical["cv"], "val", "avg")
    result.close()


@pytest.mark.parametrize("refit_option,enabled", [(None, False), ({}, False), ([], False), ({"top_k": 1}, True)])
@pytest.mark.parity
def test_legacy_equivalent_refit_spellings_use_native_on_off(refit_option, enabled: bool) -> None:
    import nirs4all

    rng = np.random.default_rng(33)
    x = rng.normal(size=(12, 6))
    y = 0.3 * x[:, 0] + rng.normal(size=12) * 0.01
    pipeline = [KFold(2), Ridge(alpha=0.5)]
    result = nirs4all.run(pipeline, (x, y), refit=refit_option, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    native_final = sum(row["fold_id"] == "final" for row in result.predictions.filter_predictions())
    assert bool(native_final) is enabled
    result.close()


@pytest.mark.parity
def test_top_two_parameter_variants_refit_natively(tmp_path) -> None:
    import nirs4all

    rng = np.random.default_rng(29)
    x = rng.normal(size=(16, 8))
    y = rng.normal(size=16)
    pipeline = [KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 1.0, 1000.0]}}]
    historical = _sweep_reference("parameter_top_two")

    result = nirs4all.run(pipeline, (x, y), refit={"top_k": 2}, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    np.testing.assert_allclose(result.cv_best_score, historical["best"], rtol=1e-6)
    _assert_ranked_sweep(result, historical)
    # The file holds the best of the two final models.
    best = Ridge(alpha=1000.0).fit(x, y).predict(x[:3])
    archive = result.export(tmp_path / "top_two.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[:3]).y_pred), best, rtol=1e-6)
    model = joblib.load(result.export_model(tmp_path / "top_two.joblib"))
    np.testing.assert_allclose(np.ravel(model.predict(x[:3])), best, rtol=1e-6)
    result.close()


@pytest.mark.parity
def test_top_two_operator_variants_refit_on_pruned_plans(tmp_path) -> None:
    import nirs4all

    rng = np.random.default_rng(37)
    x = rng.normal(size=(16, 8))
    y = 0.3 * x[:, 0] - 0.5 * x[:, 2]
    pipeline = [{"_or_": [StandardScaler(), MinMaxScaler(), RobustScaler()]}, KFold(2), Ridge(alpha=0.5)]
    historical = _sweep_reference("operator_top_two")

    result = nirs4all.run(pipeline, (x, y), refit={"top_k": 2}, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    _assert_ranked_sweep(result, historical)
    archive = result.export(tmp_path / "top_two_operators.n4a")
    best = min(historical["final"].values(), key=lambda row: row["val_score"])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x).y_pred), best["y_pred"], rtol=1e-6)
    result.close()


