"""Regression coverage for the second storage audit batch."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from nirs4all.cli.commands import artifacts as artifact_cli
from nirs4all.pipeline.storage.artifacts.artifact_registry import ArtifactRegistry
from nirs4all.pipeline.storage.artifacts.types import ArtifactType
from nirs4all.pipeline.storage.library import PipelineLibrary
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.pipeline.trace.recorder import TraceRecorder


def _register(registry, route, obj):
    if route == "chain":
        return registry.register_with_chain(obj, chain="s1.StandardScaler", step_index=1, artifact_type=ArtifactType.TRANSFORMER)
    return registry.register(obj, "pipeline:1:all", ArtifactType.TRANSFORMER)


@pytest.mark.parametrize("route", ["register", "chain", "deferred"])
@pytest.mark.parametrize("fresh_registry", [False, True])
def test_registration_repairs_truncated_content(tmp_path, route, fresh_registry):
    obj = StandardScaler().fit(np.arange(18).reshape(6, 3))
    registry = ArtifactRegistry(tmp_path, "A")
    record = _register(registry, "chain" if route == "chain" else "register", obj)
    path = registry.binaries_dir / record.path
    original = path.read_bytes()
    path.write_bytes(original[:len(original) // 2])
    if fresh_registry:
        registry = ArtifactRegistry(tmp_path, "A")
    if route == "deferred":
        registry.begin_deferred()
    repaired = _register(registry, "chain" if route == "chain" else "register", obj)
    if route == "deferred":
        registry.commit_deferred()
    assert repaired.path == record.path
    assert path.read_bytes() == original
    np.testing.assert_allclose(registry.load_artifact(repaired).transform(obj.mean_.reshape(1, -1)), 0)
    assert not list(path.parent.glob("*.tmp"))


def test_failed_atomic_artifact_write_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "artifact.pkl"
    path.write_bytes(b"previous complete content")
    monkeypatch.setattr("nirs4all.pipeline.storage.artifacts.artifact_registry.os.replace", Mock(side_effect=OSError("disk error")))
    with pytest.raises(OSError, match="disk error"):
        ArtifactRegistry._write_artifact(path, b"replacement content")
    assert path.read_bytes() == b"previous complete content"
    assert not list(tmp_path.glob("*.tmp"))


def test_cleanup_protects_all_dataset_manifests_and_store_rows(tmp_path):
    with WorkspaceStore(tmp_path) as store:
        aid = store.save_artifact(StandardScaler(), "StandardScaler", "transformer", "joblib")
        stored_path = store.get_artifact_path(aid)
        paths = []
        for index, extension in enumerate(("yaml", "json", "yml")):
            blob = tmp_path / "artifacts" / f"d{index}" / "shared.pkl"
            blob.parent.mkdir()
            blob.write_bytes(b"live fitted artifact")
            manifest = tmp_path / "runs" / f"dataset_{index}" / f"manifest.{extension}"
            manifest.parent.mkdir(parents=True)
            relative = blob.relative_to(tmp_path / "artifacts").as_posix()
            manifest.write_text(json.dumps({"artifacts": {"items": [{"path": relative}]}}))
            paths.append(blob)
        orphan = tmp_path / "artifacts" / "ee" / "orphan.pkl"
        orphan.parent.mkdir()
        orphan.write_bytes(b"unreferenced")
        registry = ArtifactRegistry(tmp_path, "unrelated_dataset")
        assert registry.find_orphaned_artifacts() == ["ee/orphan.pkl"]
        deleted, _ = registry.delete_orphaned_artifacts(dry_run=False)
        assert deleted == ["ee/orphan.pkl"]
        assert not orphan.exists()
        assert stored_path.exists()
        assert all(path.exists() for path in paths)


def test_store_gc_preserves_artifacts_referenced_by_other_dataset_manifest(tmp_path):
    with WorkspaceStore(tmp_path) as store:
        aid = store.save_artifact(StandardScaler(), "StandardScaler", "transformer", "joblib")
        store._ensure_open().execute("UPDATE artifacts SET ref_count = 0 WHERE artifact_id = ?", [aid])
        blob = store.get_artifact_path(aid)
        manifest = tmp_path / "runs" / "other_dataset" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"artifacts": [{"path": blob.relative_to(tmp_path / "artifacts").as_posix()}]}))
        assert store.gc_artifacts() == 0
        assert store.get_artifact_path(aid).exists()
        manifest.unlink()
        assert store.gc_artifacts() == 1
        assert not blob.exists()


def test_invalid_manifest_blocks_destructive_cleanup(tmp_path):
    registry = ArtifactRegistry(tmp_path, "A")
    registry.binaries_dir.mkdir()
    orphan = registry.binaries_dir / "orphan.pkl"
    orphan.write_bytes(b"preserve until references can be checked")
    (tmp_path / "manifest.json").write_text("{invalid")
    with pytest.raises(ValueError):
        registry.delete_orphaned_artifacts(dry_run=False)
    assert orphan.exists()


def test_purge_preserves_other_dataset_shared_and_unknown_blobs(tmp_path):
    registry = ArtifactRegistry(tmp_path, "A")
    record = registry.register(StandardScaler(), "A:1:all", ArtifactType.TRANSFORMER)
    shared = registry.binaries_dir / record.path
    manifest = tmp_path / "runs" / "B" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"artifacts": [{"path": record.path}]}))
    unknown = registry.binaries_dir / "stray.pkl"
    unknown.write_bytes(b"unknown ownership")
    assert registry.purge_dataset_artifacts(confirm=True) == (0, 0)
    artifact_cli.artifacts_purge(Namespace(workspace=str(tmp_path), dataset="A", force=True, yes=True))
    assert shared.exists() and unknown.exists()
    assert registry.resolve(record.artifact_id) is not None


def test_artifact_cli_stats_and_cleanup_use_shared_shards(tmp_path, monkeypatch):
    blob = tmp_path / "artifacts" / "aa" / "orphan.pkl"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"orphan")
    log = Mock()
    monkeypatch.setattr(artifact_cli, "logger", log)
    args = Namespace(workspace=str(tmp_path), dataset=None, force=False, verbose=True)
    artifact_cli.artifacts_stats(args)
    assert any("Files on disk: 1" in str(call) for call in log.info.call_args_list)
    artifact_cli.artifacts_cleanup(args)
    assert blob.exists()
    args.dataset = "A"
    args.force = True
    artifact_cli.artifacts_cleanup(args)
    assert blob.exists()
    args.dataset = None
    artifact_cli.artifacts_cleanup(args)
    assert not blob.exists()


@pytest.mark.parametrize("component", ["", ".", "..", "../outside", "/outside", "a\\b", "\0"])
@pytest.mark.parametrize("operation", ["save", "load", "delete", "import"])
def test_library_rejects_unsafe_names_and_categories(tmp_path, component, operation):
    library = PipelineLibrary(tmp_path)
    keep = library.save_template({"steps": []}, "Keep Model")
    other = library.save_template({}, "Other Model", category="other")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "metadata.json").write_text(json.dumps({"name": "imported"}))
    for name, category in ((component, "general"), ("keep_model", component)):
        with pytest.raises(ValueError):
            if operation == "save":
                library.save_template({}, name, category=category)
            elif operation == "import":
                (incoming / "metadata.json").write_text(json.dumps({"name": name}))
                library.import_template(incoming, category=category)
            elif operation == "load":
                library.load_template(name, category=category)
            else:
                library.delete_template(name, category=category)
    assert keep.is_dir() and other.is_dir()
    assert library.load_template("Keep Model") == {"steps": []}


@pytest.mark.parametrize("symlink_level", ["category", "template"])
def test_library_rejects_symlinks_outside_library(tmp_path, symlink_level):
    library = PipelineLibrary(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "metadata.json"
    marker.write_text(json.dumps({"name": "private"}))
    if symlink_level == "category":
        (library.library_path / "general").symlink_to(outside, target_is_directory=True)
    else:
        (library.library_path / "general").mkdir()
        (library.library_path / "general" / "private").symlink_to(outside, target_is_directory=True)
    for action in (lambda: library.delete_template("private", "general"),
                   lambda: library.save_template({}, "private", overwrite=True),
                   lambda: library.list_templates("general")):
        with pytest.raises(ValueError, match="escapes library"):
            action()
    assert marker.exists()


@pytest.mark.parametrize("uid,provided,expected", [("", "provided", "provided"), ("abc_run", "", "abc"),
                                                   ("abc_run", "provided", "provided"), ("", "", "")])
def test_trace_identity_survives_empty_uid(uid, provided, expected):
    recorder = TraceRecorder(pipeline_uid=uid, pipeline_id=provided)
    assert recorder.pipeline_id == expected
    assert recorder.current_chain().pipeline_id == expected


@pytest.mark.parametrize("shift_test_truth", [False, True])
def test_score_scopes_change_membership_aggregates_and_ranked_pagination(tmp_path, shift_test_truth):
    """Each scope counts its own stored rows and gives its own order."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    import nirs4all
    from nirs4all.data.dataset import SpectroDataset

    x = np.arange(-6, 6, dtype=np.float32).reshape(-1, 1)
    y = np.array([6, -12, -14, -4, -11, -6, 3, 10, 2, 3, 11, 7], dtype=np.float32)
    test_x = np.array([[-7.0], [1.5], [6.0]], dtype=np.float32)
    test_y = Ridge(alpha=0.2).fit(x, y).predict(test_x) + (0.25 if shift_test_truth else 0.1)
    dataset = SpectroDataset("score-scopes")
    dataset.set_task_type("regression")
    dataset.add_samples(x, indexes={"partition": "train"})
    dataset.add_samples(test_x, indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([y, test_y]))
    project = tmp_path / "project"
    splitter = KFold(3)
    expected = {}
    for alpha, refit in ((45.0, True), (0.2, True), (1000.0, False)):
        errors, test_rmse = [], []
        for fit, val in splitter.split(x):
            model = Ridge(alpha=alpha).fit(x[fit], y[fit])
            errors.append(np.square(model.predict(x[val]).astype(float) - y[val]))
            test_rmse.append(np.sqrt(np.mean(np.square(model.predict(test_x).astype(float) - test_y))))
        pooled = np.sqrt(np.mean(np.concatenate(errors)))
        final = Ridge(alpha=alpha).fit(x, y).predict(test_x).astype(float)
        final_rmse = np.sqrt(np.mean(np.square(final - test_y))) if refit else None
        with nirs4all.run(
            [splitter, Ridge(alpha=alpha)], dataset, workspace_path=project, engine="dag-ml",
            refit=refit, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            (run,) = result.per_dataset.values()
            ids = {(row["partition"], str(row["fold_id"])): row["id"] for row in result.predictions.to_dicts()}
            expected[run["run_id"]] = (pooled, np.mean(test_rmse), final_rmse, ids, np.mean([np.sqrt(np.mean(fold)) for fold in errors]))

    strong, light, cv_only = expected
    assert expected[strong][0] < expected[light][0]
    assert expected[strong][2] > expected[light][2]
    ranked_ids = sorted(expected, key=lambda run_id: expected[run_id][4])
    assert ranked_ids[0] == light

    with WorkspaceStore.open_readonly(project) as store:
        cv = {row["native_run_id"]: row for row in store.query_aggregated_predictions(score_scope="cv").to_dicts()}
        assert len(cv) == 3 and set(cv) == set(expected)
        by_final = set()
        for run_id, (pooled, test_mean, final_score, ids, fold_mean) in expected.items():
            aggregate = cv[run_id]
            chain = aggregate["chain_id"]
            assert aggregate["cv_fold_count"] == 3
            assert aggregate["selection_val_score"] == pytest.approx(pooled, abs=2e-6)
            assert aggregate["cv_val_score"] == pytest.approx(fold_mean, abs=2e-6)
            assert aggregate["cv_test_score"] == pytest.approx(test_mean, abs=2e-6)
            assert aggregate["prediction_id"] == ids["val", "avg"]
            assert (aggregate["point_prediction"]["partition"], aggregate["point_prediction"]["fold_id"]) == ("val", "avg")
            test_rows = store.get_chain_predictions(chain, partition="test").to_dicts()
            assert {row["prediction_id"] for row in test_rows if str(row["fold_id"]).isdigit()} == {ids["test", str(i)] for i in range(3)}
            assert aggregate["prediction_id"] not in {row["prediction_id"] for row in test_rows}
            if final_score is not None:
                by_final.add(run_id)
                (final,) = [row for row in test_rows if row["fold_id"] == "final"]
                assert final["prediction_id"] == ids["test", "final"]
                assert final["test_score"] == aggregate["final_test_score"] == pytest.approx(final_score, abs=2e-6)
            else:
                assert aggregate["final_test_score"] is None
                assert not any(row["fold_id"] == "final" for row in test_rows)
        assert by_final == {strong, light} and cv_only in cv
        for offset, run_id in enumerate(ranked_ids):
            (row,) = store.query_top_aggregated_predictions("rmse", n=1, offset=offset, score_scope="cv").to_dicts()
            assert (row["native_run_id"], row["prediction_id"]) == (run_id, expected[run_id][3]["val", "avg"])
        assert store.query_top_aggregated_predictions("rmse", n=1, offset=3).is_empty()
        final = {row["native_run_id"]: row for row in store.query_aggregated_predictions(score_scope="final").to_dicts()}
        all_rows = {row["native_run_id"]: row for row in store.query_aggregated_predictions(score_scope="all").to_dicts()}
        assert set(final) == by_final and set(all_rows) == set(expected)
        for scope, frame in (("cv", cv), ("final", final), ("all", all_rows)):
            for run_id, row in frame.items():
                _, test_mean, final_score, ids, _ = expected[run_id]
                # Every fold model measures train, val and test, the final model train and test.
                counts = {"cv": 9, "final": 2, "all": 9 if final_score is None else 11}
                average = {"cv": test_mean, "final": final_score,
                           "all": test_mean if final_score is None else (9 * test_mean + 2 * final_score) / 11}
                assert row["score_scope"] == scope
                assert row["avg_test_score"] == pytest.approx(average[scope], abs=2e-6)
                assert row["prediction_count"] == counts[scope] == len(json.loads(row["prediction_ids"]))
                assert row["fold_count"] == {"cv": 3, "final": 1, "all": 3 if final_score is None else 4}[scope]
                assert ids["val", "avg"] not in json.loads(row["prediction_ids"])
        assert store.query_top_aggregated_predictions("rmse", n=1, score_scope="cv")["native_run_id"][0] == light
        assert store.query_top_aggregated_predictions("rmse", n=1, score_scope="final")["native_run_id"][0] == light
        assert store.query_top_aggregated_predictions("rmse", n=1, offset=1, score_scope="final")["native_run_id"][0] == strong
        by_all = store.query_top_aggregated_predictions("rmse", score_scope="all")
        assert by_all["avg_val_score"].to_list() == sorted(row["avg_val_score"] for row in all_rows.values())
        for query in (store.query_aggregated_predictions, lambda **kw: store.query_top_aggregated_predictions("rmse", **kw)):
            with pytest.raises(ValueError, match="score_scope"):
                query(score_scope="typo")


def test_full_trained_jax_artifact_roundtrip(tmp_path, record_property):
    jax = pytest.importorskip("jax")
    pytest.importorskip("flax")
    pytest.importorskip("optax")
    from nirs4all.controllers.models.jax_model import JaxModelController
    from nirs4all.operators.models.jax.generic import JaxMLPRegressor

    x = np.arange(24, dtype=np.float32).reshape(8, 3) / 24
    y = (x[:, :1] * 2).astype(np.float32)
    trained = JaxModelController()._train_model(JaxMLPRegressor(features=(4,)), x, y, epochs=2, batch_size=4)
    expected = trained.predict(x)
    assert int(trained.state.step) == 4
    registry = ArtifactRegistry(tmp_path, "jax_dataset")
    record = registry.register(trained, "jax:1:all", ArtifactType.MODEL)
    assert record.format == "cloudpickle"
    restored = ArtifactRegistry(tmp_path, "jax_dataset").load_artifact(record)
    assert type(restored) is type(trained)
    assert restored is not trained and restored.state is not trained.state
    assert type(restored.model) is type(trained.model)
    assert int(restored.state.step) == int(trained.state.step)
    before = jax.tree.leaves((trained.state.params, trained.state.opt_state, trained.state.batch_stats))
    after = jax.tree.leaves((restored.state.params, restored.state.opt_state, restored.state.batch_stats))
    for left, right in zip(before, after, strict=True):
        np.testing.assert_array_equal(left, right)
    actual = restored.predict(x)
    record_property("serialization_format", record.format)
    record_property("artifact_bytes", (registry.binaries_dir / record.path).stat().st_size)
    record_property("training_steps", int(restored.state.step))
    record_property("max_prediction_absolute_error", float(np.max(np.abs(actual - expected))))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
