"""Compare Core campaigns to the historical Python binding in a private oracle."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import FunctionTransformer

from tests._runner_guard import forbid_pipeline_runner

roles = pytest.importorskip("n4m.roles")
methods = pytest.importorskip("nirs4all_core.methods")
if not hasattr(methods, "run_cv_refit_methods_in_process"):
    pytest.skip("the installed nirs4all-core lacks the native Methods CV/REFIT lane", allow_module_level=True)

import nirs4all  # noqa: E402

pytestmark = pytest.mark.methods

# Both lanes call the same libn4m kernels on the same float64 rows; any
# difference beyond this bound is a lowering defect, not rounding.
TOLERANCE = 1e-12


class _NarrowHostTransform(FunctionTransformer):
    def __init__(self):
        super().__init__(np.asarray, kw_args={"dtype": "float32"})


@pytest.fixture(scope="module")
def spectra():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(60, 2))
    X = scores @ rng.normal(size=(2, 40)) + 1.0 + 0.05 * rng.normal(size=(60, 40))
    y = scores[:, 0] - 0.3 * scores[:, 1]
    classes = (scores[:, 0] > 0).astype(int) + (scores[:, 1] > 0.5).astype(int)
    return X, y, np.column_stack([y, scores[:, 1]]), classes


def run(pipeline, dataset, monkeypatch, *, native_lane: bool, **options):
    options.setdefault("save_artifacts", False)

    def execute():
        return nirs4all.run(pipeline=pipeline, dataset=dataset, verbose=0, save_charts=False, engine="dag-ml", **options)

    if native_lane:
        return execute()
    # Private oracle for the original callback implementation. No environment
    # switch or production selector exposes this path.
    from nirs4all.pipeline.dagml import methods_lane, operator_routing

    route = operator_routing.route_operator

    def direct(kind, ref, params=None, *, variant_overrides=None):
        if ref.startswith("n4m.roles."):
            cls = getattr(roles, ref.rsplit(".", 1)[-1])
            return cls(**{**(params or {}), **(variant_overrides or {})})
        return route(kind, ref, params, variant_overrides=variant_overrides)

    with monkeypatch.context() as oracle:
        oracle.setattr(methods_lane, "_role", lambda step: None)
        oracle.setattr(operator_routing, "route_operator", direct)
        return execute()


def rows(result) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {(row.get("partition"), str(row.get("fold_id")), row.get("config_name"), row.get("model_name")): row for row in result.predictions.filter_predictions(load_arrays=True)}


def assert_lanes_agree(native_result, callback_result, *, expected_lane="native_methods") -> None:
    assert native_result.execution_lane == expected_lane
    assert callback_result.execution_lane == "host_callback"
    assert math.isclose(native_result.cv_best_score, callback_result.cv_best_score, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
    # Selected variant and its refit row.
    for selected in ("cv_best", "best"):
        for field in ("config_name", "model_name", "partition", "fold_id"):
            assert getattr(native_result, selected).get(field) == getattr(callback_result, selected).get(field)
    native_rows, callback_rows = rows(native_result), rows(callback_result)
    assert set(native_rows) == set(callback_rows)
    for key, callback_row in callback_rows.items():
        native_row = native_rows[key]
        for field in ("y_pred", "y_true", "y_proba"):
            if callback_row.get(field) is None:
                assert native_row.get(field) is None, (key, field)
                continue
            np.testing.assert_allclose(np.asarray(native_row[field], dtype=float), np.asarray(callback_row[field], dtype=float), rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{key} {field}")
        for field in ("val_score", "test_score", "train_score"):
            expected = callback_row.get(field)
            if expected is None:
                assert native_row.get(field) is None, (key, field)
            else:
                assert math.isclose(native_row[field], expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE), (key, field)
    # The native ScoreSet carries the same measurements report for report.
    native_reports = {_report_key(report): report for report in native_result._dagml_score_set["reports"]}
    callback_reports = {_report_key(report): report for report in callback_result._dagml_score_set["reports"]}
    assert set(native_reports) == set(callback_reports)
    for key, report in callback_reports.items():
        for metric, value in report["metrics"].items():
            assert math.isclose(native_reports[key]["metrics"][metric], value, rel_tol=TOLERANCE, abs_tol=TOLERANCE), (key, metric)


def _report_key(report: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(report.get(field) for field in ("producer_node", "variant_id", "partition", "fold_id", "level"))


@pytest.mark.parametrize(
    ("pipeline", "target", "options"),
    [
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.CPPLS(n_components=3)}], "y", {}, id="snv-cppls"),
        pytest.param(
            lambda: [roles.SNV(), roles.VarianceFilter(top_k=20), ShuffleSplit(n_splits=3, test_size=0.25, random_state=1), {"model": roles.PLSRegression(n_components=4)}],
            "y",
            {},
            id="selector-shufflesplit",
        ),
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.PLSRegression(n_components=3)}], "multi", {}, id="multi-target"),
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.BaggingPLS(n_estimators=5)}], "y", {}, id="seeded-default"),
        pytest.param(lambda: [roles.MSC(), KFold(3), {"model": roles.CPPLS(), "n_components": {"_range_": [1, 6, 2]}}], "y", {}, id="param-sweep"),
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.CPPLS(), "n_components": {"_range_": [1, 6, 2]}}], "y", {"refit": {"top_k": 2}}, id="sweep-top-k"),
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.CPPLS(n_components=3)}], "y", {"refit": False}, id="cv-only"),
        pytest.param(lambda: [roles.SNV(), KFold(3), {"model": roles.PLSLogistic(n_components=2)}], "classes", {}, id="classifier-probabilities"),
        pytest.param(lambda: [KFold(4), {"model": roles.PLSLDA(n_components=3)}], "classes", {}, id="classifier"),
    ],
)
def test_native_lane_matches_host_callback_lane(spectra, monkeypatch, pipeline, target, options):
    X, y, multi, classes = spectra
    dataset = (X, {"y": y, "multi": multi, "classes": classes}[target])
    native_result = run(pipeline(), dataset, monkeypatch, native_lane=True, **options)
    callback_result = run(pipeline(), dataset, monkeypatch, native_lane=False, **options)
    assert_lanes_agree(native_result, callback_result)


def materialized_xy(x, y):
    """Match the SDK's storage precision before comparing the two bindings."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset
    from nirs4all.pipeline.dagml.folds import _pool_features, _pool_targets

    spectro = _materialize_dataset((x, y))
    ids = list(range(len(x)))
    return _pool_features(spectro, ids).astype(float), _pool_targets(spectro, ids).astype(float)


def test_learned_exclusion_retains_validation_and_fits_only_training_rows(spectra, monkeypatch):
    X, y, *_ = spectra

    def pipeline():
        return [{"exclude": roles.YOutlierFilter(threshold=1.0)}, roles.SNV(), KFold(3), {"model": roles.CPPLS(n_components=3)}]

    selected = run(pipeline(), (X, y), monkeypatch, native_lane=True)
    assert selected.execution_lane == "native_methods"
    X, y = materialized_xy(X, y)
    for fold, (train, validation) in enumerate(KFold(3).split(X)):
        row = next(r for r in rows(selected).values() if r["partition"] == "val" and str(r["fold_id"]) == str(fold))
        np.testing.assert_array_equal(row["sample_indices"], validation)
        keep = roles.YOutlierFilter(threshold=1.0).fit(X[train], y[train]).get_mask(X[train], y[train])
        from sklearn.pipeline import make_pipeline

        reference = make_pipeline(roles.SNV(), roles.CPPLS(n_components=3)).fit(X[train][keep], y[train][keep])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), reference.predict(X[validation]).ravel(), rtol=TOLERANCE, atol=TOLERANCE)


def test_native_lane_runs_no_python_operator(spectra, monkeypatch):
    from nirs4all.pipeline.dagml import in_process_runner

    def forbidden(*args, **kwargs):
        raise AssertionError("the native Methods lane must not enter the host callback runner")

    monkeypatch.setattr(in_process_runner, "run_node", forbidden)
    monkeypatch.setattr(in_process_runner, "run_cv_refit_bundle", forbidden)
    X, y, _multi, _classes = spectra
    result = run([roles.SNV(), KFold(3), {"model": roles.CPPLS(n_components=3)}], (X, y), monkeypatch, native_lane=True)
    assert result.execution_lane == "native_methods"
    assert "execution_lane_reason" not in result.per_dataset["array_dataset"]
    artifact = result._dagml_refit_artifacts[0]
    assert artifact["controller_id"] == "controller:n4m.regressor"
    assert [type(step).__name__ for _, step in artifact["estimator"].steps] == ["SNV", "CPPLS"]


@pytest.mark.parametrize("native_model", [False, True])
def test_mixed_edges_fit_and_replay_once_per_controller(spectra, monkeypatch, tmp_path, native_model):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml import in_process_runner

    callback = in_process_runner.run_node
    calls = []

    def count(task, *args, **kwargs):
        calls.append((task["phase"], task["node_plan"]["kind"]))
        return callback(task, *args, **kwargs)

    monkeypatch.setattr(in_process_runner, "run_node", count)
    forbid_pipeline_runner(monkeypatch)
    X, y, *_ = spectra

    def operations():
        return [roles.SNV(), StandardScaler(), roles.VarianceFilter(top_k=20), roles.CPPLS(n_components=3) if native_model else Ridge()]

    *transforms, model = operations()
    result = run([*transforms, KFold(3), {"model": model}], (X[:50], y[:50]), monkeypatch, native_lane=True, save_artifacts=True, workspace_path=tmp_path / "store")
    assert result.execution_lane == "mixed"
    for phase, count_expected in (("FIT_CV", 3), ("REFIT", 1)):
        assert calls.count((phase, "transform")) == count_expected
        assert calls.count((phase, "model")) == (0 if native_model else count_expected)
    assert len(calls) == (4 if native_model else 8)
    test_x = X[50:].astype(np.float32).astype(float)
    X, y = materialized_xy(X[:50], y[:50])
    for fold, (train, validation) in enumerate(KFold(3).split(X[:50])):
        row = next(r for r in rows(result).values() if r["partition"] == "val" and str(r["fold_id"]) == str(fold))
        reference = make_pipeline(*operations()).fit(X[train], y[train])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), reference.predict(X[validation]).ravel(), rtol=TOLERANCE, atol=TOLERANCE)
    archive = result.export(tmp_path / "mixed.n4a")
    reference = make_pipeline(*operations()).fit(X[:50], y[:50])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, test_x).y_pred), reference.predict(test_x).ravel(), rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("narrowing", [
    pytest.param("none", id="False"),
    pytest.param("custom", id="True"),
    "discretizer",
])
def test_mixed_cold_replay_preserves_feature_edge_precision(spectra, monkeypatch, tmp_path, narrowing):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler

    x, y, *_ = spectra
    x = x.astype(np.float32)
    if narrowing == "discretizer":
        # A measured transform that emits f32 must exercise the workspace path too.
        transforms = [KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="uniform", dtype=np.float32), MinMaxScaler()]
    elif narrowing == "custom":
        # A leading conversion alone cannot restore the native edge after this step.
        transforms = [_NarrowHostTransform(), MinMaxScaler()]
    else:
        transforms = [MinMaxScaler()]
    pipeline = [*transforms, roles.FirstDerivative(), KFold(3), {"model": Ridge()}]
    workspace = tmp_path / "workspace"
    if narrowing == "custom":
        # A caller-defined transform can run and be exported by the live host,
        # but cannot enter the measured native workspace serializer.
        def forbid_fit(*args, **kwargs):
            pytest.fail("The unmeasured transform reached model fit")

        with monkeypatch.context() as refusal:
            refusal.setattr(Ridge, "fit", forbid_fit)
            with pytest.raises(ValueError, match="native workspace host experiment requires transforms"):
                run(pipeline, (x, y, {"train": 45}), refusal,
                    native_lane=True, save_artifacts=True, workspace_path=workspace)
        from nirs4all_core import open_workspace

        if (workspace / "catalog.sqlite").exists():
            with open_workspace(workspace) as reopened:
                assert not reopened.runs()

    options = {} if narrowing == "custom" else {"save_artifacts": True, "workspace_path": workspace}
    result = run(
        pipeline, (x, y, {"train": 45}), monkeypatch,
        native_lane=True, **options,
    )
    assert result.execution_lane == "mixed"
    final = result.best_final
    np.testing.assert_array_equal(final["sample_indices"], np.arange(45, 60))
    archive = result.export(tmp_path / "mixed.n4a")
    probe = tmp_path / "holdout.npz"
    np.savez(probe, x=x[45:], expected=np.asarray(final["y_pred"]).ravel())
    subprocess.run(
        [sys.executable, "-c", """
import sys
import numpy as np
import nirs4all
from sklearn.linear_model import Ridge

def forbid_fit(*args, **kwargs):
    raise AssertionError("Cold replay attempted a new estimator fit")

Ridge.fit = forbid_fit
workspace, chain_id, archive, probe, tolerance = sys.argv[1:]
requests = [{"model": archive}]
if chain_id:
    requests.append({"chain_id": chain_id, "workspace_path": workspace, "trust_host_state": True})
with np.load(probe) as data:
    for model in requests:
        prediction = nirs4all.predict(data=data["x"], **model)
        assert prediction.metadata["training_performed"] is False
        assert prediction.metadata["artifact_integrity_verified"] is True
        np.testing.assert_allclose(prediction.flatten(), data["expected"], atol=float(tolerance), rtol=float(tolerance))
""", str(workspace), "" if narrowing == "custom" else final["chain_id"], str(archive), str(probe), str(TOLERANCE)],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )


def test_exported_native_model_replays_like_the_callback_export(spectra, monkeypatch, tmp_path):
    X, y, _multi, _classes = spectra
    predictions = {}
    for native_lane in (True, False):
        workspace = tmp_path / f"workspace_{native_lane}"
        result = run([roles.SNV(), KFold(3), {"model": roles.CPPLS(n_components=3)}], (X[:50], y[:50]), monkeypatch, native_lane=native_lane, save_artifacts=True, workspace_path=workspace)
        archive = result.export(tmp_path / f"model_{native_lane}.n4a")
        predictions[native_lane] = np.asarray(nirs4all.predict(archive, X[50:]).y_pred, dtype=float)
        from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

        with WorkspaceStore(workspace) as store:
            summary = store.get_run(result.per_dataset["array_dataset"]["run_id"])["summary"]
        assert summary["execution_lane"] == ("native_methods" if native_lane else "host_callback")
    np.testing.assert_allclose(predictions[True], predictions[False], rtol=TOLERANCE, atol=TOLERANCE)


def test_mixed_torch_model_receives_selected_columns(spectra, monkeypatch):
    torch = pytest.importorskip("torch")
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml import in_process_runner

    callback = in_process_runner.run_node
    calls = []

    def count(task, *args, **kwargs):
        calls.append(task["node_plan"]["kind"])
        return callback(task, *args, **kwargs)

    monkeypatch.setattr(in_process_runner, "run_node", count)
    forbid_pipeline_runner(monkeypatch)
    X, y, *_ = spectra
    model = torch.nn.Sequential(torch.nn.Linear(8, 1))
    result = run(
        [roles.SNV(), StandardScaler(), roles.VarianceFilter(top_k=8), KFold(2), {"model": model, "train_params": {"epochs": 1, "batch_size": 8, "device": "cpu"}}], (X, y), monkeypatch, native_lane=True, random_state=42
    )
    assert result.execution_lane == "mixed"
    assert sorted(calls) == ["model"] * 3 + ["transform"] * 3
    assert np.isfinite(result.cv_best_score)


def test_methods_metadata_projects_onto_each_fold(spectra, monkeypatch):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    from nirs4all.data.dataset import SpectroDataset

    X, y, *_ = spectra
    temperature = np.arange(len(X), dtype=float) ** 2 % 17
    dataset = SpectroDataset("temperatures")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(temperature[:, None], ["temperature"])
    result = run([{"preprocessing": roles.EPO(), "fit_inputs": {"external_parameter": "temperature"}}, KFold(3), {"model": Ridge()}], dataset, monkeypatch, native_lane=True)
    X, y = materialized_xy(X, y)
    for fold, (train, validation) in enumerate(KFold(3).split(X)):
        row = next(r for r in rows(result).values() if r["partition"] == "val" and str(r["fold_id"]) == str(fold))
        reference = make_pipeline(roles.EPO(), Ridge()).fit(X[train], y[train], epo__external_parameter=temperature[train])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), reference.predict(X[validation]).ravel(), rtol=TOLERANCE, atol=TOLERANCE)


def test_catalog_session_public_prediction_and_fresh_fit(spectra, monkeypatch):
    from nirs4all_io import Dataset, MultimodalDataset, TensorSource

    from nirs4all.pipeline.dagml import in_process_runner, node_runner

    def forbidden(*args, **kwargs):
        pytest.fail("pure Methods operation entered Python execution")

    forbid_pipeline_runner(monkeypatch)
    for module in (node_runner, in_process_runner):
        monkeypatch.setattr(module, "run_node", forbidden)
    x, y, *_ = spectra
    ids = [f"row-{i}" for i in range(len(x))]

    def package(values):
        source = TensorSource(x, ids, representation_id="signal_1d", axes=["sample", "wavelength"])
        return Dataset(MultimodalDataset({"spectra": source}, sample_ids=ids, y=values, task_type="regression", target_names=["y"], partitions=["train"] * len(ids))).to_dict()

    recipe = {"steps": [{"role": "regressor", "method_id": "models.pls.cppls", "params": {"n_components": 3}}], "candidates": [{}]}
    with nirs4all.session(pipeline=recipe) as session:
        parent = session.run(package(y))
        baseline = nirs4all.predict(session=session, data=x, sample_ids=ids)
        child = nirs4all.retrain(parent, package(-y))
        for fitted, target in ((parent, y), (child, -y)):
            replay = nirs4all.predict(fitted, x, sample_ids=ids)
            # The Core physical training view is sorted by identity. Prediction keeps caller order.
            order = np.argsort(ids)
            expected = roles.CPPLS(n_components=3).fit(x[order], target[order]).predict(x)
            assert replay.metadata["sample_ids"] == ids
            np.testing.assert_array_equal(replay.y_pred.ravel(), expected.ravel())
        np.testing.assert_array_equal(nirs4all.predict(parent, x, sample_ids=ids).y_pred, baseline.y_pred)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("concat", [False, True])
def test_feature_join_replays_declared_column_order(spectra, monkeypatch, tmp_path, mixed, concat):
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml import in_process_runner

    x, y, *_ = spectra
    calls = []
    callback = in_process_runner.run_node

    def counted(task, *args, **kwargs):
        calls.append(task["node_plan"]["kind"])
        return callback(task, *args, **kwargs)

    monkeypatch.setattr(in_process_runner, "run_node", counted)

    def second():
        return StandardScaler() if mixed else roles.MSC()

    branches = [[roles.SNV()], [second()]]
    join = [{"concat_transform": branches}] if concat else [{"branch": branches}, {"merge": "concat"}]
    pipeline = [*join, KFold(3), {"model": roles.CPPLS(n_components=3)}]
    result = run(pipeline, (x, y), monkeypatch, native_lane=True)
    assert result.execution_lane == ("mixed" if mixed else "native_methods")
    assert calls == ["transform"] * (4 if mixed else 0)
    x, y = materialized_xy(x, y)
    reference = make_pipeline(make_union(roles.SNV(), second()), roles.CPPLS(n_components=3)).fit(x, y)
    np.testing.assert_allclose(result._dagml_refit_artifacts[0]["estimator"].predict(x).ravel(), reference.predict(x).ravel(), rtol=TOLERANCE, atol=TOLERANCE)
    # Mixed execution widens the SpectroDataset rows to the Core feature-edge dtype.
    expected = reference.predict(x if mixed else x.astype(np.float32))
    archive = result.export(tmp_path / "joined.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x).y_pred), expected.ravel(), rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("host_model", [False, True])
def test_retained_population_never_enters_a_fit(spectra, monkeypatch, split, host_model):
    from sklearn.linear_model import Ridge

    x, y, *_ = spectra

    def train(shift):
        data = {"train_x": x[:45], "train_y": y[:45], "test_x": x[45:] + shift, "test_y": y[45:] - shift}
        model = Ridge() if host_model else roles.CPPLS(n_components=3)
        return run([roles.SNV(), *([KFold(3)] if split else []), {"model": model}], data, monkeypatch, native_lane=True)

    original, shifted = train(0.0), train(100.0)
    assert original.execution_lane == ("mixed" if host_model else "native_methods")
    assert original.best_rmse != shifted.best_rmse
    if split:
        assert original.cv_best_score == shifted.cv_best_score
    else:
        assert np.isnan(original.cv_best_score)
    probe = x[:9]
    np.testing.assert_array_equal(original._dagml_refit_artifacts[0]["estimator"].predict(probe), shifted._dagml_refit_artifacts[0]["estimator"].predict(probe))


def test_operator_candidates_share_the_native_schedule(spectra, monkeypatch):
    from sklearn.preprocessing import StandardScaler

    x, y, *_ = spectra
    candidates = [roles.SNV(), StandardScaler()]

    def train(op):
        return run([op, KFold(3), {"model": roles.CPPLS(n_components=3)}], (x, y), monkeypatch, native_lane=True)

    selected = train({"_or_": candidates})
    assert selected.execution_lane == "mixed"
    scores = [train(op).cv_best_score for op in candidates]
    assert selected.cv_best_score == pytest.approx(min(scores), abs=TOLERANCE)
    assert len({row.get("config_name") for row in rows(selected).values() if row["partition"] == "val"}) == 2


@pytest.mark.parametrize("channels", [True, False])
def test_mixed_target_scaling_and_channel_order(spectra, monkeypatch, channels):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    x, y, *_ = spectra
    step = {"feature_augmentation": [roles.FirstDerivative(), StandardScaler()]} if channels else roles.FirstDerivative()
    pipeline = [StandardScaler(), {"y_processing": StandardScaler()}, step, KFold(3), {"model": Ridge()}]
    native = run(pipeline, (x, y), monkeypatch, native_lane=True)
    assert native.execution_lane == "mixed"
    x, y = materialized_xy(x, y)
    for fold, (train, validation) in enumerate(KFold(3).split(x)):
        row = next(r for r in rows(native).values() if r["partition"] == "val" and str(r["fold_id"]) == str(fold))
        features = make_union(FunctionTransformer(), roles.FirstDerivative(), StandardScaler()) if channels else roles.FirstDerivative()
        model = TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler())
        reference = make_pipeline(StandardScaler(), features, model).fit(x[train], y[train])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), reference.predict(x[validation]).ravel(), rtol=TOLERANCE, atol=TOLERANCE)


def test_target_processing_is_never_dropped_from_a_methods_graph(spectra, monkeypatch):
    from sklearn.preprocessing import StandardScaler

    x, y, *_ = spectra
    pipeline = [roles.SNV(), {"y_processing": StandardScaler()}, KFold(3), {"model": roles.CPPLS(n_components=3)}]
    with pytest.raises(ValueError, match="target transformation"):
        run(pipeline, (x, y), monkeypatch, native_lane=True)


def test_host_tuning_after_fixed_row_transforms(spectra, monkeypatch):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    x, y, *_ = spectra
    tuning = {"sampler": "grid", "n_trials": 2, "seed": 42, "approach": "single", "model_params": {"alpha": [0.1, 0.3]}}
    model = {"model": Ridge(), "finetune_params": tuning}
    steps = [roles.SNV(), roles.FirstDerivative(), KFold(3), model]
    result = run(steps, (x, y), monkeypatch, native_lane=True)
    assert result.execution_lane == "mixed"
    assert np.isfinite(result.cv_best_score)
    with pytest.raises(ValueError, match="native nested training"):
        run([StandardScaler(), *steps[1:]], (x, y), monkeypatch, native_lane=True)


@pytest.mark.parametrize("host", [False, True])
def test_host_tuning_cannot_bypass_inner_methods_fits(spectra, monkeypatch, host):
    from sklearn.linear_model import Ridge

    x, y, *_ = spectra
    parameters = {"alpha": ("float", 0.1, 2.0)} if host else {"n_components": ("int", 1, 3)}
    tuning = {"sampler": "tpe", "n_trials": 2, "seed": 42, "approach": "single", "model_params": parameters}
    pipeline = [roles.MSC(), KFold(3), {"model": Ridge() if host else roles.CPPLS(), "finetune_params": tuning}]
    with pytest.raises(ValueError, match="native nested training"):
        run(pipeline, (x, y), monkeypatch, native_lane=True)


def test_methods_constructor_overrides_reach_the_controller(spectra, monkeypatch):
    x, y, *_ = spectra
    model = roles.CPPLS(n_components=1)
    result = run([KFold(3), {"model": model, "model_params": {"n_components": 3}}], (x, y), monkeypatch, native_lane=True)
    reference = run([KFold(3), {"model": roles.CPPLS(n_components=3)}], (x, y), monkeypatch, native_lane=True)
    assert result.cv_best_score == reference.cv_best_score
    assert model.n_components == 1


@pytest.mark.parametrize("host", [False, True])
def test_captured_pipeline_retrains_without_fitting_methods_in_python(spectra, monkeypatch, tmp_path, host):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    x, y, *_ = spectra
    model = Ridge() if host else roles.CPPLS(n_components=3)
    steps = [roles.SNV(), StandardScaler(), roles.VarianceFilter(top_k=8)]
    parent = run([*steps, KFold(3), {"model": model}], (x, y), monkeypatch, native_lane=True)
    archive = parent.export(tmp_path / "captured.n4a")

    def forbidden(*args, **kwargs):
        pytest.fail("captured Methods operator fitted in Python")

    forbid_pipeline_runner(monkeypatch)
    for cls in (roles.SNV, roles.CPPLS, roles.VarianceFilter):
        monkeypatch.setattr(cls, "fit", forbidden)
    refit = nirs4all.retrain(archive, (x, -y), engine="dag-ml", verbose=0, save_artifacts=False)
    assert refit.execution_lane == "mixed"
    fresh = run([*steps, {"model": model}], (x, -y), monkeypatch, native_lane=True)
    actual = refit._dagml_refit_artifacts[0]["estimator"].predict(x)
    expected = fresh._dagml_refit_artifacts[0]["estimator"].predict(x)
    np.testing.assert_array_equal(actual, expected)


def test_nested_oof_branch_preserves_core_derivative_and_host_fit(spectra, monkeypatch):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    x, y, *_ = spectra
    pipeline = [
        MinMaxScaler(), KFold(3),
        {"branch": {"derivative": [roles.FirstDerivative(), Ridge()], "level": [Ridge(alpha=2.0)]}},
        {"merge": "predictions"}, Ridge(alpha=0.1),
    ]
    result = run(pipeline, (x, y), monkeypatch, native_lane=True)
    assert result.execution_lane == "mixed"
    x, y = materialized_xy(x, y)
    branch = next(a["estimator"] for a in result._dagml_refit_artifacts if "branch:0." in a["artifact_id"])
    # The host feature store supplies float32 spectra to the first scaler.
    reference = make_pipeline(MinMaxScaler(), roles.FirstDerivative(), Ridge()).fit(x.astype(np.float32), y)
    np.testing.assert_allclose(branch.predict(x).ravel(), reference.predict(x).ravel(), rtol=TOLERANCE, atol=TOLERANCE)
    assert any("merge:stack" in a["artifact_id"] for a in result._dagml_refit_artifacts)


def test_source_channels_apply_methods_before_concatenation(spectra, monkeypatch, tmp_path):
    from sklearn.linear_model import Ridge

    from nirs4all.data import SpectroDataset

    x, y, *_ = spectra
    sources = [x[:, :16], x[:, 16:]]
    dataset = SpectroDataset("source_channels")
    dataset.add_samples([s[:48] for s in sources], {"partition": "train"})
    dataset.add_samples([s[48:] for s in sources], {"partition": "test"})
    dataset.add_targets(y)
    steps = [{"feature_augmentation": [roles.Gaussian(), roles.Haar()]}, KFold(3), Ridge()]
    result = run(steps, dataset, monkeypatch, native_lane=True)
    archive = result.export(tmp_path / "source_channels.n4a")
    replay = nirs4all.predict(archive, x[48:])

    def channels(source):
        source = source.astype(np.float32).astype(float)
        return np.hstack([source, roles.Gaussian().fit_transform(source), roles.Haar().fit_transform(source)])

    features = np.hstack([channels(source) for source in sources])
    expected = Ridge().fit(features[:48], y[:48]).predict(features[48:])
    np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), expected, atol=1e-6)
