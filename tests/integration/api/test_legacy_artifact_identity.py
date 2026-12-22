"""Public native workspace retention binds each chain to its own fitted state."""

import hashlib
import json
from importlib.metadata import distribution
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore


def _run(recipe, data, workspace, **kwargs):
    return nirs4all.run(
        recipe, data, engine="dag-ml", workspace_path=workspace,
        save_artifacts=True, save_charts=False, verbose=0, **kwargs,
    )


def _held_out(result):
    row, = result.predictions.filter_predictions(fold_id="final", partition="test", load_arrays=True)
    return row


def _direct_replay(workspace, chain_id, features):
    return nirs4all.predict(
        chain_id=chain_id, workspace_path=workspace, data=features,
        engine="dag-ml", trust_host_state=True, verbose=0,
    ).y_pred


@pytest.mark.parametrize("second_features", [5, 9])
def test_repeated_named_runs_preserve_both_models_and_export_provenance(tmp_path, second_features):
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="repeated-models")
    rng = np.random.default_rng(909)
    fitted = []
    for index, features in enumerate((5, second_features)):
        X = rng.normal(size=(40, features)) + index * 12
        y = X[:, 0] * (index + 1) + rng.normal(scale=.05, size=40)
        expected = make_pipeline(StandardScaler(), Ridge()).fit(X[:32], y[:32]).predict(X[32:])
        with _run(
            [StandardScaler(), KFold(n_splits=2), Ridge()], (X, y, {"train": 32}), workspace, name="Repeated pipeline",
        ) as result:
            row = _held_out(result)
            np.testing.assert_array_equal(row["sample_indices"], np.arange(32, 40))
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected, atol=1e-5)
            archive = result.export(tmp_path / f"run-{index}.n4a")
            fitted.append((row["chain_id"], X[:32], X[32:], expected, archive))

    catalog = native_workspace(workspace, "list", read_only=True, verify_objects=True)
    by_id = {entry["run_id"]: entry for entry in catalog["result"]["runs"]}
    assert set(by_id) == {row[0] for row in fitted} and len(by_id) == 2
    observed_scalers = []
    transform = StandardScaler.transform

    def observe_scaler(scaler, values, *args, **kwargs):
        observed_scalers.append((scaler.n_samples_seen_, scaler.n_features_in_, scaler.mean_.copy()))
        return transform(scaler, values, *args, **kwargs)

    identities = []
    with WorkspaceStore.open_readonly(workspace) as store:
        history = store.list_runs().to_dicts()
        assert {row["run_id"] for row in history} == set(by_id)
        assert [row["name"] for row in history] == ["Repeated pipeline", "Repeated pipeline"]
        for index, (chain_id, train, X, expected, archive) in enumerate(fitted):
            chain = store.get_chain(chain_id)
            digest = by_id[chain_id]["members"]["host_state"]["sha256"]
            assert chain["fold_artifacts"] == {"final": digest}
            identities.append(digest)
            new_export = store.export_chain(chain_id, tmp_path / f"reopened-{index}.n4a")
            assert hashlib.sha256(new_export.read_bytes()).hexdigest() == digest
            with (
                patch.object(StandardScaler, "transform", observe_scaler),
                patch.object(StandardScaler, "fit", side_effect=AssertionError("Replay fitted a scaler")),
                patch.object(Ridge, "fit", side_effect=AssertionError("Replay fitted Ridge")),
            ):
                for model in (archive, new_export):
                    predicted = nirs4all.predict(model=model, data=X, engine="dag-ml", verbose=0).y_pred
                    np.testing.assert_allclose(np.asarray(predicted).ravel(), expected, atol=1e-5)
                predicted = _direct_replay(workspace, chain_id, X)
                np.testing.assert_allclose(np.asarray(predicted).ravel(), expected, atol=1e-5)
            assert len(observed_scalers) == 3
            for n_rows, n_features, mean in observed_scalers:
                assert n_rows == 32
                assert n_features == X.shape[1]
                np.testing.assert_allclose(mean, train.astype(np.float32).mean(axis=0, dtype=np.float64), rtol=0, atol=1e-12)
            observed_scalers.clear()
    assert len(set(identities)) == 2
    assert native_workspace(workspace, "list", read_only=True, verify_objects=True) == catalog


def test_existing_artifact_identity_refuses_changed_content(tmp_path):
    project = tmp_path / "core"
    native_workspace(project, "create", project_id="artifact-identity")
    X = np.arange(10.0).reshape(-1, 1)
    original, changed = tmp_path / "a.joblib", tmp_path / "b.joblib"
    joblib.dump(Ridge().fit(X, X.ravel()), original)
    joblib.dump(Ridge().fit(X, -X.ravel()), changed)

    def state(path):
        return {"artifact": str(path), "codec": "sklearn.joblib", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    installed = distribution("scikit-learn").read_text("RECORD")
    assert installed
    fields = {
        "artifact_id": "ridge.fit", "controller": "sklearn.Ridge",
        "requirements": [{"node": "fit", "runtime": "python", "lock_sha256": hashlib.sha256(installed.encode()).hexdigest()}],
    }
    assert state(original)["sha256"] != state(changed)["sha256"]
    first = native_workspace(project, "register", **fields, state=state(original))
    assert native_workspace(project, "register", **fields, state=state(original)) == first
    catalog = native_workspace(project, "list", read_only=True, verify_objects=True)
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(project, "register", **fields, state=state(changed))
    assert native_workspace(project, "list", read_only=True, verify_objects=True) == catalog
    exported = tmp_path / "verified.joblib"
    native_workspace(project, "export_state", artifact_id=fields["artifact_id"], destination=str(exported), read_only=True)
    assert exported.read_bytes() == original.read_bytes()


def test_store_export_replays_target_scaling(tmp_path):
    rng = np.random.default_rng(910)
    X = rng.normal(size=(40, 5))
    y = 100 + 30 * X[:, 0] + rng.normal(scale=.05, size=40)
    expected = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), Ridge()), transformer=StandardScaler(),
    ).fit(X[:32], y[:32]).predict(X[32:])
    workspace = tmp_path / "workspace"
    with _run(
        [StandardScaler(), {"y_processing": StandardScaler()}, KFold(n_splits=2), Ridge()],
        (X, y, {"train": 32}), workspace,
    ) as result:
        row = _held_out(result)
        np.testing.assert_array_equal(row["sample_indices"], np.arange(32, 40))
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[32:])
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected, rtol=1e-6, atol=1e-5)
        chain_id = row["chain_id"]
    with WorkspaceStore.open_readonly(workspace) as store:
        archive = store.export_chain(chain_id, tmp_path / "scaled.n4a")
    with (
        patch.object(Ridge, "fit", side_effect=AssertionError("Replay fitted Ridge")),
        patch.object(StandardScaler, "fit", side_effect=AssertionError("Replay fitted a scaler")),
    ):
        predicted = nirs4all.predict(model=archive, data=X[32:], engine="dag-ml", verbose=0).y_pred
        np.testing.assert_allclose(np.asarray(predicted).ravel(), expected, rtol=1e-6, atol=1e-5)
        predicted = _direct_replay(workspace, chain_id, X[32:])
        np.testing.assert_allclose(np.asarray(predicted).ravel(), expected, rtol=1e-6, atol=1e-5)


def test_train_only_sequential_models_have_independent_replayable_chains(tmp_path):
    """Model checkpoints share the same fitted feature prefix independently."""
    rng = np.random.default_rng(222)
    X = rng.normal(size=(30, 5))
    y = 2 * X[:, 0] - X[:, 1]
    models = [PLSRegression(n_components=2), Ridge(alpha=1)]
    expected = {
        type(model).__name__: make_pipeline(StandardScaler(), model).fit(X, y).predict(X).ravel()
        for model in models
    }
    assert not np.allclose(expected["PLSRegression"], expected["Ridge"])
    workspace = tmp_path / "train-only"

    with _run([StandardScaler(), *models], (X, y), workspace, plots_visible=False) as result:
        assert result.num_predictions > 0
        assert set(result.get_models()) == set(expected)
        assert result.best == {}
        rows = result.predictions.filter_predictions(partition="train", load_arrays=True)
        assert len(rows) == len({row["chain_id"] for row in rows}) == 2
        identities = [(row["model_name"], row["chain_id"]) for row in rows]
        for row in rows:
            np.testing.assert_array_equal(row["sample_indices"], np.arange(len(X)))
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected[row["model_name"]], atol=1e-6)

    with (
        WorkspaceStore.open_readonly(workspace) as store,
        patch.object(Ridge, "fit", side_effect=AssertionError("Replay fitted Ridge")),
        patch.object(PLSRegression, "fit", side_effect=AssertionError("Replay fitted PLS")),
    ):
        digests = set()
        for name, chain_id in identities:
            chain = store.get_chain(chain_id)
            assert chain["model_name"] == chain["model_class"].rsplit(".", 1)[-1] == name
            assert chain["cv_fold_count"] == 0
            assert chain["cv_scores"] is None
            assert chain["cv_val_score"] is None
            assert chain["selection_val_score"] is None
            assert chain["final_test_score"] is None
            metrics = json.loads(chain["final_scores"])
            assert set(metrics) == {"train"}
            metric = np.sqrt(np.mean(np.square(y - expected[name])))
            assert chain["final_train_score"] == pytest.approx(metric, abs=1e-6)
            assert metrics["train"]["rmse"] == pytest.approx(chain["final_train_score"], abs=1e-6)
            digests.add(chain["fold_artifacts"]["final"])
            predicted = _direct_replay(workspace, chain_id, X[:6])
            np.testing.assert_allclose(np.asarray(predicted).ravel(), expected[name][:6], atol=1e-6)
            archive = store.export_chain(chain_id, tmp_path / f"{name}.n4a")
            actual = nirs4all.predict(model=archive, data=X[:6], engine="dag-ml", verbose=0).y_pred
            np.testing.assert_allclose(np.asarray(actual).ravel(), expected[name][:6], atol=1e-6)
        assert len(digests) == 2
