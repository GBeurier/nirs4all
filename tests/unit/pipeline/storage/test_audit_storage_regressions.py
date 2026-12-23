"""Data-integrity regressions for STO-01/02/03/04/05/06/08/10/11/12/16."""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import nirs4all_core
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.bundle.generator import BundleGenerator, write_single_model_bundle
from nirs4all.pipeline.bundle.loader import BundleLoader
from nirs4all.pipeline.config.context import MapArtifactProvider
from nirs4all.pipeline.dagml.host_container import open_n4a_source
from nirs4all.pipeline.resolver import ResolvedPrediction
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


@pytest.fixture
def store(tmp_path):
    with WorkspaceStore(tmp_path / "workspace") as value:
        yield value


def test_native_sibling_run_replays_and_exports_after_retirement(tmp_path):
    project = tmp_path / "workspace"
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2).astype(np.float32)
    cold = X[[8, 2, 4, 1]]
    scaler = StandardScaler().fit(X)
    expected = LinearRegression().fit(scaler.transform(X), y).predict(scaler.transform(cold))
    ids = []
    for _ in range(2):
        with nirs4all.run(
            [StandardScaler(), KFold(3), LinearRegression()], (X, y), engine="dag-ml",
            workspace_path=project, refit=True, save_charts=False, verbose=0, random_state=17,
        ) as result:
            ids.append(result.best["chain_id"])
    retired, retained = ids
    assert retired != retained
    before = nirs4all_core.native_workspace(project, "list", read_only=True)
    records = {row["run_id"]: row for row in before["result"]["runs"]}
    assert set(records) == {retired, retained}
    shared = {entry["sha256"] for entry in records[retired]["members"].values()} & {entry["sha256"] for entry in records[retained]["members"].values()}
    assert shared

    after = nirs4all_core.native_workspace(
        project, "remove_run", workspace_id=before["workspace_id"], run_id=retired, expected_revision=before["revision"],
    )
    assert after["revision"] == before["revision"] + 1
    current = nirs4all_core.native_workspace(project, "list", read_only=True)
    assert current["result"]["runs"] == [records[retained]]
    assert all((project / "objects" / digest).is_file() for digest in shared)
    with WorkspaceStore.open_readonly(project) as workspace:
        assert workspace.get_chain(retired) is None
        archive = workspace.export_chain(retained, tmp_path / "survivor.n4a")
    selected = nirs4all.predict(chain_id=retained, data=cold, workspace_path=project, trust_host_state=True, verbose=0)
    exported = nirs4all.predict(archive, cold, verbose=0)
    np.testing.assert_allclose(selected.y_pred, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(exported.y_pred, selected.y_pred)

    after = nirs4all_core.native_workspace(
        project, "remove_run", workspace_id=before["workspace_id"], run_id=retained, expected_revision=current["revision"],
    )
    compact = tmp_path / "compact"
    nirs4all_core.native_workspace(project, "backup", destination=str(compact), expected_revision=after["revision"], read_only=True)
    with WorkspaceStore.open_readonly(compact) as workspace:
        assert workspace.get_chain(retired) is None and workspace.get_chain(retained) is None
    assert all(not (compact / "objects" / digest).exists() for digest in shared)


@pytest.fixture(scope="module")
def published_literal_datasets(tmp_path_factory):
    from nirs4all.data import SpectroDataset

    project = tmp_path_factory.mktemp("literal-datasets") / "project"
    nirs4all_core.native_workspace(project, "create", project_id="storage-literal-datasets")
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    expected = {}
    quoted = 'quote"name'
    with WorkspaceStore(project, create=False) as store:
        group = store.begin_run("One published child", config={}, datasets=[{"name": quoted}])
    for name in ("corn_2024", "wheat", quoted):
        data = SpectroDataset(name)
        data.set_task_type("regression")
        data.add_samples(x[:24], indexes={"partition": "train"})
        data.add_samples(x[24:], indexes={"partition": "test"})
        data.add_targets(y)
        with nirs4all.run(
            [KFold(3), LinearRegression()], data, engine="dag-ml", workspace_path=project, name=name,
            store_run_id=group if name == quoted else None, save_artifacts=True, save_charts=False, verbose=0,
        ) as trained:
            (result,) = trained.per_dataset.values()
            expected[name] = result["run_id"]
            if name == quoted:
                child = result["native_run_id"]
    assert expected[quoted] == group != child
    with WorkspaceStore(project, create=False) as store:
        store.complete_run(group, {})
    return project, expected, child


@pytest.mark.parametrize("query", ["corn", "co_n_2024", "%", "corn_2024", "quote\"name"])
def test_list_runs_matches_exact_dataset_name(published_literal_datasets, query):
    project, expected, child = published_literal_datasets
    with WorkspaceStore.open_readonly(project) as store:
        group = expected['quote"name']
        assert store.get_run(child)["parent_run_id"] == group
        assert store.list_pipelines(run_id=group, dataset_name='quote"name').height == 1
        rows = store.list_runs(dataset=query)
        assert [row["run_id"] for row in rows.to_dicts()] == ([expected[query]] if query in expected else [])


@pytest.mark.parametrize("route", ["single_model", "run_result"])
def test_zip_write_failure_preserves_previous_export(tmp_path, monkeypatch, route):
    X = np.random.default_rng(42).normal(size=(18, 3)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2).astype(np.float32)
    fitted = LinearRegression().fit(X, y)
    expected = fitted.predict(X[::-1])
    path = tmp_path / "model.n4a"
    with nirs4all.run(
        [KFold(3), LinearRegression()], (X, y), engine="dag-ml", workspace_path=tmp_path / "project",
        refit=True, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        def export():
            if route == "single_model":
                return write_single_model_bundle(fitted, path)
            return result.export(path)

        assert export() == path
        original = path.read_bytes()

        def fail_mid_write(staged, *args, **kwargs):
            Path(staged).write_bytes(b"partial container")
            raise OSError("injected disk failure")

        with monkeypatch.context() as scoped:
            scoped.setattr(nirs4all_core, "write_n4a_file", fail_mid_write)
            with pytest.raises(OSError, match="injected disk failure"):
                export()
        assert path.read_bytes() == original
        assert sorted(entry.name for entry in tmp_path.iterdir() if entry.name.startswith(".")) == []
    replay = BundleLoader(path).predict(X[::-1]) if route == "single_model" else nirs4all.predict(path, X[::-1], verbose=0).y_pred
    np.testing.assert_allclose(replay, expected, rtol=2e-6, atol=2e-6)


def test_duplicate_transformer_zip_members_remain_individually_loadable(store, tmp_path):
    X = np.arange(18).reshape(6, 3)
    first = StandardScaler().fit(X)
    second = StandardScaler().fit(X + 10)
    resolved = ResolvedPrediction(artifact_provider=MapArtifactProvider({1: [("pipeline$one:all", first), ("pipeline$two:all", second)]}))
    path = BundleGenerator(store.workspace_path)._export_n4a(resolved, tmp_path / "unique.n4a", True)
    with open_n4a_source(path) as source:
        archive = source.require_host()
        names = [name for name in archive.namelist() if name.startswith("artifacts/")]
        assert len(names) == len(set(names)) == 2
        loaded = [joblib.load(io.BytesIO(archive.read(name))) for name in names]
        np.testing.assert_allclose(loaded[0].mean_, first.mean_)
        np.testing.assert_allclose(loaded[1].mean_, second.mean_)
    assert len(BundleLoader(path)._artifact_index) == 2


class _UnserializableArtifact:
    def __reduce__(self):
        raise ValueError("injected serialization failure")


def test_single_model_serialization_failure_preserves_existing_archive(tmp_path):
    X = np.random.default_rng(42).normal(size=(18, 3)).astype(np.float32)
    model = LinearRegression().fit(X, X[:, 0] + X[:, 1] ** 2)
    path = write_single_model_bundle(model, tmp_path / "model.n4a")
    original = path.read_bytes()
    expected = model.predict(X[::-1])
    model.unserializable_test_artifact = _UnserializableArtifact()
    with pytest.raises(ValueError, match="injected serialization failure"):
        write_single_model_bundle(model, path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".*.tmp"))
    np.testing.assert_allclose(BundleLoader(path).predict(X[::-1]), expected, rtol=2e-6, atol=2e-6)


def test_export_chain_rejects_unknown_format_before_creating_file(tmp_path):
    X = np.random.default_rng(42).normal(size=(18, 3)).astype(np.float32)
    project = tmp_path / "project"
    with nirs4all.run(
        [KFold(3), LinearRegression()], (X, X[:, 0] + X[:, 1] ** 2), engine="dag-ml", workspace_path=project,
        refit=True, save_charts=False, verbose=0,
    ) as result:
        chain_id = result.best["chain_id"]
    path = tmp_path / "unexpected" / "model.n4a"
    with WorkspaceStore.open_readonly(project) as workspace:
        with pytest.raises(ValueError, match="Unsupported bundle format"):
            workspace.export_chain(chain_id, path, format="unknown")
    assert not path.parent.exists()
