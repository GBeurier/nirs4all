"""Public DAG host archive and Session replay never train or enter legacy."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from nirs4all.pipeline.dagml.host_container import open_n4a_source
from tests._runner_guard import forbid_pipeline_runner
from tests.unit.pipeline.dagml.host_container_helpers import reseal_host_member


@pytest.mark.parametrize("scale_y", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
def test_public_general_archive_and_session_roundtrip(tmp_path, monkeypatch, scale_y, multi_target):
    import nirs4all

    rng = np.random.default_rng(893)
    X = rng.normal(size=(30, 5))
    y = X[:, 0] * 3 + X[:, 2]
    if multi_target:
        y = np.column_stack([y, X[:, 3] * 6])
    pipeline = [StandardScaler(), KFold(n_splits=3)]
    if scale_y:
        pipeline.append({"y_processing": StandardScaler()})
    pipeline.append(Ridge())
    session = nirs4all.Session(pipeline=pipeline, workspace_path=tmp_path / "workspace")
    result = session.run((X, y))
    model = result._dagml_refit_artifacts[0]
    new_X = rng.normal(size=(17, 5)).astype(np.float32)
    expected = np.asarray(model["estimator"].predict(new_X), dtype=float).reshape(17, -1)
    if model["y_transform"] is not None:
        expected = model["y_transform"].inverse_transform(expected)
    if not multi_target:
        expected = expected.ravel()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("prediction or export retrained"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("prediction or export refitted transform"))
    forbid_pipeline_runner(monkeypatch)
    archive = session.save(tmp_path / "captured.n4a")
    loaded = nirs4all.load_session(archive)
    duplicate = loaded.save(tmp_path / "duplicate.n4a")
    assert duplicate.read_bytes() == archive.read_bytes()
    for order in (np.arange(len(new_X)), rng.permutation(len(new_X))):
        data = new_X[order]
        live = session.predict(data)
        public = nirs4all.predict(archive, data)
        replayed = loaded.predict(data)
        assert public.metadata["artifact_integrity_verified"] is True
        expected_ids = public.metadata["sample_ids"]
        assert len(set(expected_ids)) == len(data)
        for prediction in (live, public, replayed):
            # Bound last-bit BLAS differences while preserving fitted-model parity.
            np.testing.assert_allclose(prediction.y_pred, expected[order], rtol=2e-6, atol=2e-6)
            assert prediction.sample_ids == prediction.metadata["sample_ids"] == expected_ids
            assert prediction.metadata["phase"] == "PREDICT"
            assert prediction.metadata["scores"] is None
            assert prediction.metadata["training_performed"] is False
            assert prediction.metadata["portable"] is False
    assert loaded.execution_engine == "dag-ml"
    with pytest.raises(Exception, match="portable|host profile"):
        nirs4all.predict(archive, new_X, engine="native")
    session.close()
    loaded.close()


def test_general_archive_digest_checked_before_unpickling_and_session_binds_source(tmp_path, monkeypatch):
    import joblib

    import nirs4all

    X = np.arange(60, dtype=float).reshape(20, 3)
    result = nirs4all.run([KFold(n_splits=2), Ridge()], (X, X[:, 0]), workspace_path=tmp_path / "workspace")
    path = result.export(tmp_path / "model.n4a")
    loaded = nirs4all.load_session(path)
    with open_n4a_source(path) as source:
        container = source.require_host()
        model_member = next(iter(container.bundle_manifest["artifact_integrity"]))
        tampered = container.read(model_member) + b"tampered"
    # Reseal only the outer inventory; retain the SDK's original model digest.
    reseal_host_member(path, path, model_member, tampered)
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("tampered bytes reached pickle"))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        nirs4all.predict(path, X)
    with pytest.raises(ValueError, match="changed"):
        loaded.predict(X)


def test_explicit_export_after_memory_only_run_preserves_captured_model(tmp_path, monkeypatch):
    import nirs4all

    X = np.arange(60, dtype=float).reshape(20, 3)
    session = nirs4all.Session(pipeline=[KFold(n_splits=2), Ridge()], save_artifacts=False)
    result = session.run((X, X[:, 0]))
    assert result._dagml_results_dir is None
    assert result.artifacts_path is None
    # Integer-like numeric targets may be detected as classification, but Ridge
    # emits continuous numeric predictions and must not acquire a label decoder.
    assert result._dagml_refit_artifacts[0]["y_transform"] is None
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("export retrained"))
    live = session.predict(X).y_pred
    archive = session.save(tmp_path / "on-demand.n4a")
    native_directory = result._dagml_results_dir
    assert native_directory is not None and native_directory.is_dir()
    np.testing.assert_array_equal(nirs4all.predict(archive, X).y_pred, live)
    session.close()
    assert not native_directory.exists()


def test_batch_session_predicts_selected_child_not_last_executed_child(monkeypatch):
    import nirs4all

    X = np.arange(60, dtype=float).reshape(20, 3)
    session = nirs4all.Session(pipeline=[
        [KFold(n_splits=2), Ridge(alpha=0.01)],
        [KFold(n_splits=2), Ridge(alpha=1000)],
    ], save_artifacts=False)
    result = session.run((X, X[:, 0]))
    assert session._last_result is result
    selected = result._source_run(None)
    assert selected is not result.runs[-1]
    expected = selected._dagml_refit_artifacts[0]["estimator"].predict(X.astype(np.float32))
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("batch replay retrained"))
    # The selected estimator is unchanged, but platform BLAS may introduce
    # last-bit differences when replay receives a different contiguous layout.
    np.testing.assert_allclose(session.predict(X).y_pred, expected, rtol=2e-6, atol=2e-6)
    session.close()


def test_loaded_session_reuses_verified_model_and_preserves_source_binding(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    import joblib

    import nirs4all

    X = np.random.default_rng(12).normal(size=(30, 5))
    with nirs4all.run([KFold(3), Ridge()], (X, X[:, 0]), workspace_path=tmp_path / "workspace") as result:
        path = result.export(tmp_path / "model.n4a")
    with nirs4all.load_session(path) as session:
        expected = session.predict(X).y_pred
        monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("Session deserialized its model again"))
        monkeypatch.setattr(Path, "read_bytes", lambda *a, **k: pytest.fail("Session allocated its entire archive again"))
        for _ in range(3):
            np.testing.assert_array_equal(session.predict(X).y_pred, expected)
        # Metadata-only updates must not cause another model deserialization.
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000))
        np.testing.assert_array_equal(session.predict(X).y_pred, expected)
        # Same-size replacement with restored mtime is still detected by digest.
        stamp = path.stat()
        with path.open("rb") as stream:
            content = stream.read()
        path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with pytest.raises(ValueError, match="source archive changed"):
            session.predict(X)
    assert session._general_archive is None
