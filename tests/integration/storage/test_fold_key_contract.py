"""Public fold measurements and retained REFIT replay keep separate identities."""

import numpy as np
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.pipeline.storage.chain_builder import ChainBuilder
from nirs4all.pipeline.trace.execution_trace import ExecutionStep, ExecutionTrace


def test_fold_key_roundtrip_trace_chain_store_replay(tmp_path, monkeypatch):
    """Preserve trace normalization and replay only the true retained REFIT."""
    trace = ExecutionTrace(trace_id="trace_fold", pipeline_uid="fold_contract")
    transform = ExecutionStep(step_index=0, operator_type="transform", operator_class="StandardScaler")
    transform.artifacts.add_artifact("scaler", is_primary=True)
    trace.add_step(transform)
    model = ExecutionStep(step_index=1, operator_type="model", operator_class="Ridge")
    model.artifacts.add_fold_artifact("0", "fold-model")
    model.artifacts.add_fold_artifact("final", "final-model")
    trace.add_step(model)
    trace.set_model_step(1)
    assert model.artifacts.fold_artifact_ids == {"fold_0": "fold-model", "fold_final": "final-model"}
    assert ChainBuilder(trace).build()["fold_artifacts"] == model.artifacts.fold_artifact_ids

    rng = np.random.default_rng(16)
    x = rng.normal(size=(36, 4)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1]) + x[:, 2] ** 2).astype(np.float32)
    splitter = KFold(3)
    requested = [32, 24, 34, 29]
    probe = x[requested]
    sample_ids = ["fourth", "first", "third", "second"]

    def fit(indices):
        return make_pipeline(StandardScaler(), Ridge(alpha=1.5)).fit(x[indices], y[indices])

    final = fit(np.arange(24)).predict(probe)
    folds = [fit(train).predict(probe) for train, _ in splitter.split(x[:24])]
    assert np.max(np.abs(final - np.mean(folds, axis=0))) > 0.02
    assert np.max(np.abs(final - folds[0])) > 0.02

    path = tmp_path / "workspace"
    with nirs4all.run(
        [StandardScaler(), splitter, Ridge(alpha=1.5)], (x, y, {"train": 24}),
        workspace_path=path, engine="dag-ml", refit=True, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        (run,) = result.per_dataset.values()
        chain_id = result.best_final["chain_id"]
        observed = {(row["partition"], str(row["fold_id"])): row["id"] for row in result.predictions.to_dicts()}

    with WorkspaceStore.open_readonly(path) as store, open_workspace(path) as workspace:
        (entry,) = workspace.runs()
        assert entry["run_id"] == run["run_id"]
        chain = store.get_chain(chain_id)
        assert chain["fold_artifacts"] == {"final": entry["host_refit"]["sha256"]}
        for fold in ("0", "final"):
            (row,) = store.get_chain_predictions(chain_id, partition="test", fold_id=fold).to_dicts()
            assert row["prediction_id"] == observed["test", fold]
            arrays = store.get_prediction(row["prediction_id"], load_arrays=True)
            indices = np.asarray(arrays["sample_indices"])
            np.testing.assert_array_equal(np.sort(indices), np.arange(24, 36))
            expected = fit(next(splitter.split(x[:24]))[0] if fold == "0" else np.arange(24)).predict(x[indices])
            np.testing.assert_allclose(np.ravel(arrays["y_pred"]), np.ravel(expected), atol=2e-6, rtol=0)
        assert observed["test", "0"] != observed["test", "final"]

    def no_fit(*args, **kwargs):
        raise AssertionError("Cold workspace replay attempted another fit")

    monkeypatch.setattr(Ridge, "fit", no_fit)
    replayed = nirs4all.predict(
        data={"X": probe, "sample_ids": sample_ids}, chain_id=chain_id,
        workspace_path=path, trust_host_state=True, verbose=0,
    )
    assert replayed.sample_ids == sample_ids
    np.testing.assert_allclose(np.ravel(replayed.y_pred), np.ravel(final), atol=2e-6, rtol=0)
