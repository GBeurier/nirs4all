"""Captured winners retrain on new data without replaying the source search."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.general_archive import load_general_archive
from nirs4all.pipeline.dagml.host_container import open_n4a_source
from nirs4all.pipeline.dagml.rt import RtError
from tests._runner_guard import forbid_pipeline_runner


def _source_snapshot(root: Path, bundle: Path):
    paths = [root / "catalog.sqlite", root / "objects", *root.joinpath("objects").rglob("*")]
    return {
        path.relative_to(root): (path.read_bytes() if path.is_file() else None, path.stat().st_mtime_ns, path.stat().st_ctime_ns)
        for path in paths
    }, bundle.read_bytes()


@pytest.mark.parametrize("source_kind,sweep", [("prediction", False), ("prediction", True), ("bundle", True)])
def test_selected_predictor_retrains_fresh_without_search_or_legacy(tmp_path, monkeypatch, source_kind, sweep):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    old_x = rng.normal(size=(36, 6))
    old_y = old_x[:, 0] * 2.2 - old_x[:, 1]
    new_x = rng.normal(size=(33, 6)) + 3
    new_y = (new_x[:, 0] * -1.8 + new_x[:, 2]).astype(np.float32)
    model = {"_or_": [Ridge(0.1), Ridge(1.0)]} if sweep else Ridge(0.1)
    with nirs4all.run([StandardScaler(), KFold(3), {"model": model}], (old_x, old_y), verbose=0, save_charts=False) as initial:
        bundle = initial.export(tmp_path / "selected.n4a")
        loaded = load_general_archive(bundle)
        fitted = loaded["artifact"]["estimator"].estimator
        expected = clone(fitted).fit(new_x, new_y).predict(new_x)
        old_prediction = nirs4all.predict(bundle, new_x, verbose=0).y_pred.copy()
        source = initial.best if source_kind == "prediction" else bundle
        project = Path(initial.best["workspace_path"])
        before = _source_snapshot(project, bundle)
        trust = {"trust_host_state": True} if source_kind == "prediction" else {}

        forbid_pipeline_runner(monkeypatch)
        # Native results are a new destination; library workspace writes are off.
        with nirs4all.retrain(source, (new_x, new_y), verbose=0, save_charts=False, results_path=tmp_path / "new-results", save_artifacts=False, **trust) as retrained:
            assert retrained.execution_engine == "dag-ml"
            assert len(retrained._dagml_refit_artifacts) == 1
            assert np.isnan(retrained.cv_best_score), "full winner retrain must not invent a new CV search"
            exported = retrained.export(tmp_path / "retrained.n4a")
            prediction = nirs4all.predict(exported, new_x, verbose=0).y_pred
            # The reference and DAG paths fit identical fresh sklearn graphs,
            # but platform BLAS/layout differences can move Ridge predictions
            # by a few float32 ULPs.  Keep that numerical envelope explicit.
            np.testing.assert_allclose(np.asarray(prediction).ravel(), expected, rtol=2e-6, atol=2e-6)
            assert not np.allclose(np.asarray(prediction).ravel(), np.asarray(old_prediction).ravel())
            lineage = retrained._retrain_lineage
            assert lineage["learned_state_reused"] is False
            assert lineage["parameter_search_repeated"] is False
            assert lineage["source_integrity_verified"] is True
            assert lineage["source_kind"] == ("workspace_chain" if source_kind == "prediction" else "n4a_bundle")
            with open_n4a_source(exported) as source_archive:
                assert source_archive.require_host().bundle_manifest["retrain_lineage"] == lineage
        assert before == _source_snapshot(project, bundle)
        np.testing.assert_array_equal(nirs4all.predict(bundle, new_x, verbose=0).y_pred, old_prediction)


def test_workspace_target_transform_is_refitted_with_selected_estimator(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(16)
    x = rng.normal(size=(30, 4))
    y = (x[:, 0] * 4 + 50).astype(np.float32)
    with nirs4all.run([StandardScaler(), {"y_processing": MinMaxScaler()}, KFold(3), {"model": Ridge(0.2)}], (x, y), verbose=0, save_charts=False) as initial:
        source = initial.best
        retained = initial.export(tmp_path / "target-source.n4a", chain_id=source["chain_id"])
        loaded = load_general_archive(retained)
        assert loaded["artifact_integrity_verified"] is True
        captured = loaded["artifact"]["estimator"]
        assert isinstance(captured.y_transform, MinMaxScaler)
        new_y = y + 300
        target = clone(captured.y_transform)
        transformed = target.fit_transform(new_y.reshape(-1, 1)).ravel()
        model = clone(captured.estimator).fit(x, transformed)
        expected = target.inverse_transform(model.predict(x).reshape(-1, 1)).ravel()
        with nirs4all.retrain(source, (x, new_y), verbose=0, save_charts=False, save_artifacts=False, results_path=tmp_path / "new",
                              trust_host_state=True) as retrained:
            exported = retrained.export(tmp_path / "target-retrained.n4a")
            actual = nirs4all.predict(exported, x, verbose=0).y_pred
            np.testing.assert_allclose(np.asarray(actual).ravel(), expected, rtol=1e-6, atol=1e-6)


def test_corrupt_workspace_artifact_fails_before_any_new_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(9).normal(size=(24, 4))
    with nirs4all.run([KFold(3), {"model": Ridge()}], (x, x[:, 0]), verbose=0, save_charts=False) as initial:
        source = initial.best
        root = Path(source["workspace_path"])
        locator = source["result_metadata"]["workspace_run"]
        native_workspace(root, "verify_objects", read_only=True)
        catalog = native_workspace(root, "list", read_only=True)["result"]
        entry, = [run for run in catalog["runs"] if run["run_id"] == locator["run_id"]]
        digest = entry["host_refit"]["sha256"]
        assert entry["members"]["host_state"]["sha256"] == digest
        artifact = root / "objects" / digest
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == digest
        original = artifact.read_bytes()
        artifact.write_bytes(original + b"corruption")
        before = hashlib.sha256(artifact.read_bytes()).hexdigest()

        def forbid_fit(*args, **kwargs):
            raise AssertionError("a corrupted source reached fit")

        monkeypatch.setattr(Ridge, "fit", forbid_fit)
        monkeypatch.setattr("joblib.load", lambda *args, **kwargs: pytest.fail("corrupted source reached hydration"))
        with pytest.raises(RuntimeError, match="object_integrity"):
            native_workspace(root, "verify_objects", read_only=True)
        with pytest.raises(RuntimeError, match="object_integrity"):
            nirs4all.retrain(source, (x, x[:, 0]), verbose=0, save_charts=False, trust_host_state=True)
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == before


def test_clone_retaining_source_estimator_is_refused_before_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(18).normal(size=(24, 4))
    with nirs4all.run([KFold(3), {"model": Ridge()}], (x, x[:, 0]), verbose=0, save_charts=False) as initial:
        source = initial.best
        monkeypatch.setattr("sklearn.base.clone", lambda estimator: estimator)

        def forbid_fit(*args, **kwargs):
            raise AssertionError("a retained source estimator reached fit")

        monkeypatch.setattr(Ridge, "fit", forbid_fit)
        with pytest.raises(RtError, match="cloning retained a captured estimator"):
            nirs4all.retrain(source, (x, x[:, 0]), verbose=0, save_charts=False, trust_host_state=True)
