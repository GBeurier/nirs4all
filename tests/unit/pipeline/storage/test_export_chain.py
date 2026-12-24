"""Tests for store-based chain export via BundleGenerator.

Verifies that BundleGenerator.export_from_chain() correctly delegates
to WorkspaceStore.export_chain() for .n4a format export.
"""

import hashlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.bundle.generator import BundleGenerator
from nirs4all.pipeline.dagml.host_container import BUNDLE_MANIFEST_MEMBER, JOBLIB_CONTENT_TYPE, open_n4a_source
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


class TestExportFromChain:
    """Tests for BundleGenerator.export_from_chain()."""

    def test_requires_store(self, tmp_path):
        """export_from_chain should raise if no store is set."""
        gen = BundleGenerator(workspace_path=tmp_path)
        with pytest.raises(RuntimeError, match="store"):
            gen.export_from_chain("abc123", tmp_path / "out.n4a")

    def test_delegates_to_store_for_n4a(self, tmp_path):
        """export_from_chain should call store.export_chain for .n4a format."""
        store = MagicMock()
        expected_path = tmp_path / "model.n4a"
        store.export_chain.return_value = expected_path

        gen = BundleGenerator(workspace_path=tmp_path, store=store)
        result = gen.export_from_chain("chain_abc", expected_path, fmt="n4a")

        store.export_chain.assert_called_once_with("chain_abc", expected_path, format="n4a")
        assert result == expected_path

    def test_default_format_is_n4a(self, tmp_path):
        """export_from_chain should default to n4a format."""
        store = MagicMock()
        store.export_chain.return_value = tmp_path / "out.n4a"

        gen = BundleGenerator(workspace_path=tmp_path, store=store)
        gen.export_from_chain("chain_xyz", tmp_path / "out.n4a")

        store.export_chain.assert_called_once()


@pytest.fixture
def retained_project(tmp_path):
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="chain-export")
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)
    with nirs4all.run(
        [StandardScaler(), KFold(3), Ridge(alpha=2)], (x, y, {"train": 24}),
        workspace_path=project, engine="dag-ml", save_artifacts=True, save_charts=False, verbose=0,
    ) as fit:
        chain_id = fit.best["chain_id"]
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = [row for row in catalog["result"]["runs"] if row["run_id"] == chain_id]
    digest = entry["members"]["host_state"]["sha256"]
    return project, chain_id, project / "objects" / digest, catalog, x, y


class TestExportChainHostContainer:
    """Copy the exact Core-verified REFIT archive from a real project."""

    def test_declared_order_paths_and_bytes(self, tmp_path, retained_project):
        project, chain_id, retained, catalog, x, y = retained_project
        with patch("joblib.load", side_effect=AssertionError("export hydrated fitted state")):
            with WorkspaceStore.open_readonly(project) as store:
                chain = store.get_chain(chain_id)
                assert chain is not None
                assert chain["fold_artifacts"] == {"final": retained.name}
                out = store.export_chain(chain_id, tmp_path / "chain.n4a")

            assert out.read_bytes() == retained.read_bytes()
            assert hashlib.sha256(out.read_bytes()).hexdigest() == retained.name
            with open_n4a_source(retained) as original, open_n4a_source(out) as exported:
                source, container = original.require_host(), exported.require_host()
                model = "artifacts/step_1_foldfinal_Ridge.joblib"
                expected = [BUNDLE_MANIFEST_MEMBER, "pipeline.json", "train_pipeline.json", model]
                assert container.namelist() == source.namelist() == expected
                assert container.namelist() != sorted(expected)
                for name in expected:
                    assert container.read(name) == source.read(name)
                    assert container.digest(name) == source.digest(name)
                assert container.artifact(model)["content_type"] == {"id": JOBLIB_CONTENT_TYPE, "version": 1}
                provenance = container.bundle_manifest
                assert provenance["source_type"] == "dagml_native"
                assert provenance["fold_strategy"] == "single" and provenance["model_step_index"] == 1
                assert provenance["artifact_integrity"] == {model: container.digest(model)}
                assert container.read_json("pipeline.json") == {
                    "steps": [{"model": {"class": "Ridge"}}], "model_step_index": 1,
                }
                assert container.read_json("train_pipeline.json")["steps"] == [
                    f"{StandardScaler.__module__}.StandardScaler",
                    {"class": f"{KFold.__module__}.KFold", "params": {"n_splits": 3}},
                    {"class": f"{Ridge.__module__}.Ridge", "params": {"alpha": 2}},
                ]

        idx = [27, 24, 29, 25, 28, 26]
        ids = ["scan.10", "scan.2", "scan.90", "scan.1", "scan.8", "scan.3"]
        reference = make_pipeline(StandardScaler(), Ridge(alpha=2)).fit(x[:24], y[:24])
        with patch.object(Ridge, "fit", side_effect=AssertionError("archive replay refitted the model")):
            replay = nirs4all.predict(out, {"X": x[idx], "sample_ids": ids}, verbose=0)
        assert replay.sample_ids == ids
        np.testing.assert_allclose(np.ravel(replay.y_pred), reference.predict(x[idx]), rtol=0, atol=1e-6)
        assert native_workspace(project, "list", read_only=True) == catalog

    @needs_read_at_revision
    def test_a_stale_store_hash_is_refused_before_publication_and_keeps_the_destination(self, tmp_path, retained_project):
        project, chain_id, retained, catalog, *_ = retained_project
        destination = tmp_path / "chain.n4a"
        previous = retained.read_bytes()
        destination.write_bytes(previous)
        before = frozenset(path.name for path in tmp_path.iterdir())

        with patch("joblib.load", side_effect=AssertionError("an invalid export hydrated the model")):
            with WorkspaceStore.open_readonly(project) as stale:
                wrong = "0" * 64
                with pytest.raises(ValueError, match="retained experiment differs"):
                    stale.export_chain(chain_id, destination, expected_experiment_sha256=wrong)
                payload = "{}"
                native_workspace(
                    project, "append_record", profile="example.export-audit.v1", record_id="later",
                    payload_json=payload, fingerprint=hashlib.sha256(payload.encode()).hexdigest(),
                    expected_workspace_id=catalog["workspace_id"], expected_revision=catalog["revision"],
                )
                # Another commit does not change the archive of this chain.
                assert stale.export_chain(chain_id, tmp_path / "after-commit.n4a").read_bytes() == previous
                (tmp_path / "after-commit.n4a").unlink()
            with WorkspaceStore.open_readonly(project) as fresh:
                retained.write_bytes(previous[:-1] + bytes([previous[-1] ^ 1]))
                with pytest.raises(RuntimeError, match="object_integrity"):
                    fresh.export_chain(chain_id, destination)
        assert destination.read_bytes() == previous
        assert frozenset(path.name for path in tmp_path.iterdir()) == before

    def test_a_missing_artifact_file_is_refused_and_nothing_is_published(self, tmp_path, retained_project):
        project, chain_id, retained, _, *_ = retained_project
        destination = tmp_path / "chain.n4a"
        before = frozenset(path.name for path in tmp_path.iterdir())
        with WorkspaceStore.open_readonly(project) as store:
            retained.unlink()
            with patch("joblib.load", side_effect=AssertionError("missing artifacts reached hydration")):
                with pytest.raises(RuntimeError, match=r"os error 2\)|object_integrity"):
                    store.export_chain(chain_id, destination)
        assert not destination.exists()
        assert frozenset(path.name for path in tmp_path.iterdir()) == before
