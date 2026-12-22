"""Public legacy/DAG-ML parity for neural model layout and TensorFlow controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
            self.last_shape: tuple[int, ...] | None = None

        def forward(self, features):
            self.last_shape = tuple(features.shape[1:])
            if features.ndim != 2:
                raise ValueError("this model requires force_layout='2d'")
            return self.linear(features)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.torch
@pytest.mark.parity
def test_torch_force_layout_2d_reaches_fit_and_replays(tmp_path, monkeypatch, mechanism: str) -> None:
    pytest.importorskip("torch")
    import nirs4all

    rng = np.random.default_rng(23)
    x = rng.normal(size=(10, 16)).astype(np.float32)
    y = rng.normal(size=(10, 1)).astype(np.float32)
    pipeline = [KFold(2), {"model": FlatOnlyModule(), "force_layout": "2d", "train_params": {"epochs": 1, "batch_size": 4}}]

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    # This profile exports an explicit host archive from the live run.
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_artifacts=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - inspect refit layout
    assert fitted.model_.last_shape == (16,)
    expected = np.asarray(fitted.predict(x[:2])).reshape(-1)
    archive = result.export(tmp_path / "force_layout_2d.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:2]).y_pred).reshape(-1), expected)
    result.close()


@pytest.mark.parity
def test_cv_without_refit_cli_and_in_process_have_same_native_predictions(monkeypatch) -> None:
    from ._dagml_cli import dagml_cli_path

    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    import nirs4all

    rng = np.random.default_rng(26)
    x = rng.normal(size=(12, 8))
    y = 0.5 * x[:, 0] + 0.1 * x[:, 2]
    pipeline = [KFold(2), Ridge(alpha=0.5)]
    snapshots = []
    for mode in ("1", "0"):
        monkeypatch.setenv("N4A_DAGML_INPROCESS", mode)
        result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=False, save_charts=False)
        assert isinstance(result, nirs4all.RunResult)
        assert result._dagml_score_set is not None
        reports = {report["fold_id"]: report["metrics"]["rmse"] for report in result._dagml_score_set["reports"]}  # noqa: SLF001
        rows = {
            row["fold_id"]: (np.asarray(row["sample_indices"]), np.asarray(row["y_pred"]))
            for row in result.predictions.filter_predictions(load_arrays=True)
        }
        snapshots.append((reports, rows))
        result.close()
    in_process, subprocess = snapshots
    assert in_process[0] == subprocess[0]
    assert in_process[1].keys() == subprocess[1].keys() == {"0", "1", "avg", "w_avg"}
    for fold in in_process[1]:
        np.testing.assert_array_equal(in_process[1][fold][0], subprocess[1][fold][0])
        np.testing.assert_allclose(in_process[1][fold][1], subprocess[1][fold][1], rtol=1e-12)


@pytest.mark.tensorflow
@pytest.mark.parity
def test_tensorflow_nested_compile_fit_controls_reach_fit_and_replay(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    pytest.importorskip("tensorflow")
    import nirs4all
    from nirs4all.operators.models.tensorflow.nicon import customizable_decon

    rng = np.random.default_rng(24)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {"compile": {"loss": "mae"}, "fit": {"epochs": 1, "batch_size": 4, "verbose": 0}}},
    ]
    # This profile exports an explicit host archive from the live run.
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_artifacts=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - inspect refit model
    assert fitted.model_.loss == "mae"
    assert len(fitted.model_.history.epoch) == 1
    expected = np.asarray(fitted.predict(x[:2])).reshape(-1)
    archive = result.export(tmp_path / "tensorflow_nested_controls.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:2]).y_pred).reshape(-1), expected, rtol=1e-6, atol=1e-6)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.tensorflow
@pytest.mark.parity
def test_tensorflow_json_callback_controls_reach_fit_and_replay(tmp_path, monkeypatch, mechanism: str) -> None:
    """JSON callback policies reach the Keras fit in both DAG runtimes."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    tf = pytest.importorskip("tensorflow")
    import nirs4all
    from nirs4all.controllers.models.tensorflow.config import TensorFlowCallbackFactory
    from nirs4all.operators.models.tensorflow.nicon import customizable_decon

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    made: list[Any] = []
    original = TensorFlowCallbackFactory.create_callbacks

    def record(*args, **kwargs):
        callbacks = original(*args, **kwargs)
        made.extend(callbacks)
        return callbacks

    monkeypatch.setattr(TensorFlowCallbackFactory, "create_callbacks", staticmethod(record))
    rng = np.random.default_rng(241)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {
            "epochs": 2, "batch_size": 4, "verbose": 0,
            "early_stopping": {"monitor": "loss", "min_delta": 1e9, "patience": 0},
            "reduce_lr_on_plateau": True,
            "reduce_lr_on_plateau_params": {"monitor": "loss", "factor": 0.5, "min_delta": 1e9, "patience": 0},
            "best_model_memory": False,
        }},
    ]
    # This profile exports an explicit host archive from the live run.
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / f"dagml-{mechanism}", save_artifacts=False, save_charts=False, verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    if mechanism == "in_process":
        assert [type(callback) for callback in made] == [tf.keras.callbacks.EarlyStopping, tf.keras.callbacks.ReduceLROnPlateau] * 3
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - captured model control
    assert fitted.early_stopping == {"monitor": "loss", "min_delta": 1e9, "patience": 0}
    assert fitted.reduce_lr_on_plateau_params == {"monitor": "loss", "factor": 0.5, "min_delta": 1e9, "patience": 0}
    assert float(fitted.model_.optimizer.learning_rate.numpy()) == pytest.approx(0.0005)
    expected = np.asarray(fitted.predict(x[:2])).reshape(-1)
    archive = result.export(tmp_path / f"tf_callback_controls_{mechanism}.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:2]).y_pred).reshape(-1), expected, rtol=1e-6, atol=1e-6)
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
    from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator
    from nirs4all.pipeline.dagml.rt import RtError

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("an unsupported callback must not reach model fitting")

    monkeypatch.setattr(DagMLFrameworkEstimator, "fit", unexpected_fit)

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
    with pytest.raises(RtError, match="not JSON serializable"):
        nirs4all.run(pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "dagml", save_charts=False, verbose=0)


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
    from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator
    from nirs4all.pipeline.dagml.rt import RtError

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("an unsupported callback must not reach model fitting")

    monkeypatch.setattr(DagMLFrameworkEstimator, "fit", unexpected_fit)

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
    with pytest.raises(RtError, match="cyclic_lr"):
        nirs4all.run(pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "dagml", save_charts=False, verbose=0)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_cv_without_refit_uses_native_scores_and_no_refit_artifact(monkeypatch, mechanism: str) -> None:
    import nirs4all

    rng = np.random.default_rng(25)
    x = rng.normal(size=(12, 8))
    y = 0.7 * x[:, 0] - 0.2 * x[:, 1] + 0.05
    pipeline = [KFold(2), Ridge(alpha=1.0)]
    legacy_best = 0.40695415506216076

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert result.execution_engine == "dag-ml"
    assert result.per_dataset and all(metadata["refit_enabled"] is False for metadata in result.per_dataset.values())
    assert np.isfinite(result.cv_best_score)
    np.testing.assert_allclose(result.cv_best_score, legacy_best, rtol=1e-6)
    assert result._dagml_refit_artifacts == []  # noqa: SLF001 - no fitted REFIT identity
    assert {row["partition"] for row in result.predictions.filter_predictions(load_arrays=False)} == {"train", "val"}
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT" for frame in result._dagml_node_results)  # noqa: SLF001
    result.close()


def _sweep_reference(case: str) -> dict[str, Any]:
    """Read the plain SDK 1.10.0 measurements of the same sweep and data."""
    fixture = Path(__file__).with_name("fixtures") / "historical-sweep-results.json"
    return json.loads(fixture.read_text(encoding="utf-8"))[case]


def _assert_sweep_rows(rows: list[dict[str, Any]], historical: dict[str, Any], partition: str, fold: str) -> None:
    observed = [row for row in rows if row["partition"] == partition and row["fold_id"] == fold]
    assert len(observed) == len(historical)
    assert {row["config_name"] for row in observed} == historical.keys()
    for row in observed:
        expected = historical[row["config_name"]]
        assert list(row["sample_indices"]) == expected["sample_indices"]
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected["y_pred"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(row["val_score"], expected["val_score"], rtol=1e-6)



def _assert_ranked_sweep(result: nirs4all.RunResult, historical: dict[str, Any]) -> None:
    rows = result.predictions.filter_predictions(load_arrays=True)
    historical_final = historical["final"]
    _assert_sweep_rows(rows, historical["cv"], "val", "avg")
    _assert_sweep_rows(rows, historical_final, "train", "final")
    (metadata,) = result.per_dataset.values()
    selected_ids = metadata["selected_refit_variant_ids"]
    assert len(set(selected_ids)) == 2
    final_by_id = {
        row["result_metadata"]["dagml_projection"]["variant_id"]: row["config_name"]
        for row in rows if row["partition"] == "train" and row["fold_id"] == "final"
    }
    assert set(final_by_id) == set(selected_ids)
    assert [final_by_id[variant] for variant in selected_ids] == sorted(
        historical_final, key=lambda label: historical_final[label]["val_score"]
    )

@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_model_parameter_sweep_without_refit_keeps_all_cv_variants(monkeypatch, mechanism: str) -> None:
    import nirs4all

    rng = np.random.default_rng(29)
    x = rng.normal(size=(16, 8))
    y = rng.normal(size=16)
    pipeline = [KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 1000.0]}}]
    historical = _sweep_reference("parameter_cv")
    historical_cv = {name: row["val_score"] for name, row in historical["cv"].items()}

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert result._dagml_refit_artifacts == []  # noqa: SLF001
    historical_best = historical["best"]
    native_cv = {
        row["config_name"]: row["val_score"]
        for row in result.predictions.filter_predictions()
        if row["fold_id"] == "avg" and row["partition"] == "val"
    }
    assert len(native_cv) == 2
    assert native_cv.keys() == historical_cv.keys()
    for name, score in native_cv.items():
        np.testing.assert_allclose(score, historical_cv[name], rtol=1e-6)
    np.testing.assert_allclose(result.cv_best_score, historical_best, rtol=1e-6)
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val"}
    _assert_sweep_rows(result.predictions.filter_predictions(load_arrays=True), historical["cv"], "val", "avg")
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_repetition_cv_without_refit_keeps_grouped_validation(monkeypatch, mechanism: str) -> None:
    import nirs4all
    from nirs4all.data.config import DatasetConfigs

    from ._datasets import PARSER_FIXTURES

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    dataset = DatasetConfigs(str(PARSER_FIXTURES["aggregate_mean"]), repetition="sample_id")
    result = nirs4all.run([KFold(2), Ridge(alpha=1.0)], dataset, engine="dag-ml", refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert np.isfinite(result.cv_best_score)
    assert result._dagml_refit_artifacts == []  # noqa: SLF001
    assert {row["partition"] for row in result.predictions.filter_predictions()} == {"train", "val", "test"}
    assert result.per_dataset and all(metadata["refit_enabled"] is False for metadata in result.per_dataset.values())
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_operator_sweep_without_refit_keeps_all_cv_variants(monkeypatch, mechanism: str) -> None:
    import nirs4all

    rng = np.random.default_rng(31)
    x = rng.normal(size=(16, 8))
    y = 0.3 * x[:, 0] - 0.5 * x[:, 2] + rng.normal(size=16) * 0.1
    pipeline = [{"_or_": [StandardScaler(), MinMaxScaler()]}, KFold(2), Ridge(alpha=0.5)]
    historical = _sweep_reference("operator_cv")
    historical_best = historical["best"]

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=False, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    assert result._dagml_refit_artifacts == []  # noqa: SLF001
    assert {row["config_name"] for row in result.predictions.filter_predictions()} == historical["cv"].keys()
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
    _assert_sweep_rows(result.predictions.filter_predictions(load_arrays=True), historical["cv"], "val", "avg")
    result.close()


@pytest.mark.parametrize("refit_option,enabled", [(None, False), ({}, False), ([], False), ({"top_k": 1}, True), ([{"top_k": 1}], True)])
@pytest.mark.parity
def test_legacy_equivalent_refit_spellings_use_native_on_off(refit_option, enabled: bool) -> None:
    import nirs4all

    rng = np.random.default_rng(33)
    x = rng.normal(size=(12, 6))
    y = 0.3 * x[:, 0] + rng.normal(size=12) * 0.01
    pipeline = [KFold(2), Ridge(alpha=0.5)]
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=refit_option, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    native_final = sum(row["fold_id"] == "final" for row in result.predictions.filter_predictions())
    assert bool(native_final) is enabled
    assert bool(result._dagml_refit_artifacts) is enabled  # noqa: SLF001
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_top_two_parameter_variants_refit_natively(tmp_path, monkeypatch, mechanism: str) -> None:
    import nirs4all

    rng = np.random.default_rng(29)
    x = rng.normal(size=(16, 8))
    y = rng.normal(size=16)
    pipeline = [KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 1.0, 1000.0]}}]
    historical = _sweep_reference("parameter_top_two")
    historical_final = historical["final"]

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit={"top_k": 2}, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    native_final = {row["config_name"] for row in result.predictions.filter_predictions() if row["fold_id"] == "final"}
    assert len(native_final) == 2
    assert native_final == historical_final.keys()
    assert len(result._dagml_refit_artifacts) == 2  # noqa: SLF001
    np.testing.assert_allclose(result.cv_best_score, historical["best"], rtol=1e-6)
    selected_id = result.per_dataset[next(iter(result.per_dataset))]["selected_refit_variant_ids"][0]
    primary = next(
        artifact for artifact in result._dagml_refit_artifacts  # noqa: SLF001
        if artifact["artifact_id"].endswith(f":nirs4all:refit:{selected_id}")
    )
    _assert_ranked_sweep(result, historical)
    expected = primary["estimator"].predict(x[:3])
    primary_label = min(historical_final, key=lambda label: historical_final[label]["val_score"])
    np.testing.assert_allclose(np.ravel(expected), historical_final[primary_label]["y_pred"][:3], rtol=1e-6, atol=1e-7)
    archive = result.export(tmp_path / "top_two.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:3]).y_pred).reshape(-1), expected)
    model_path = result.export_model(tmp_path / "top_two.joblib")
    import joblib

    np.testing.assert_allclose(joblib.load(model_path).predict(x[:3]), expected)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_top_two_operator_variants_refit_on_pruned_plans(tmp_path, monkeypatch, mechanism: str) -> None:
    import nirs4all

    rng = np.random.default_rng(37)
    x = rng.normal(size=(16, 8))
    y = 0.3 * x[:, 0] - 0.5 * x[:, 2]
    pipeline = [{"_or_": [StandardScaler(), MinMaxScaler(), RobustScaler()]}, KFold(2), Ridge(alpha=0.5)]
    historical = _sweep_reference("operator_top_two")
    historical_final = historical["final"]

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit={"top_k": 2}, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    native_final = {row["config_name"] for row in result.predictions.filter_predictions() if row["fold_id"] == "final"}
    assert len(native_final) == 2
    assert native_final == historical_final.keys()
    assert len(result._dagml_refit_artifacts) == 2  # noqa: SLF001
    selected_id = result.per_dataset[next(iter(result.per_dataset))]["selected_refit_variant_ids"][0]
    primary = next(
        artifact for artifact in result._dagml_refit_artifacts  # noqa: SLF001
        if artifact["artifact_id"].endswith(f":nirs4all:refit:{selected_id}")
    )
    _assert_ranked_sweep(result, historical)
    expected = primary["estimator"].predict(x[:3])
    primary_label = min(historical_final, key=lambda label: historical_final[label]["val_score"])
    np.testing.assert_allclose(np.ravel(expected), historical_final[primary_label]["y_pred"][:3], rtol=1e-6, atol=1e-7)
    archive = result.export(tmp_path / "top_two_operators.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:3]).y_pred).reshape(-1), expected)
    result.close()


@pytest.mark.parametrize("refit", [
    {"top_k": 1.5}, {"top_k": True}, {"top_k": 0}, {"top_k": -1},
    {"metric": "r2"}, {"selection_level": "sample"}, {"ranking": "mean_val"},
    {"refit_mode": "refit_ensemble"}, {"reduction_plan": {}}, {"top_K": 3},
    [{"top_k": 1}, {"top_k": 2}], ["rmsecv"],
])
@pytest.mark.parity
def test_refit_selection_is_never_silently_substituted(refit, monkeypatch, tmp_path) -> None:
    import nirs4all
    from nirs4all.pipeline.dagml.rt import RtError

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("fit before checking refit options"))
    x = np.arange(60, dtype=float).reshape(12, 5)
    workspace = tmp_path / "project"
    with pytest.raises(RtError, match="refit selection"):
        nirs4all.run([KFold(2), Ridge()], (x, x[:, 1]), engine="dag-ml", refit=refit, workspace_path=workspace, verbose=0)
    assert not workspace.exists()
