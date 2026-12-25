"""Library child results cannot finish a Studio-owned parent run."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def test_existing_parent_run_retains_external_lifecycle(tmp_path):
    import nirs4all
    from nirs4all.pipeline.storage.workspace_read_contract import studio_run_detail_http_inputs_v1
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    with WorkspaceStore(tmp_path) as store:
        parent = store.begin_run(name="Studio multi-pipeline", config={"project_id": "project-A"}, datasets=[])
        assert store.get_run(parent)["project_id"] == "project-A"
        assert store.list_runs(project_id="project-A")["run_id"].to_list() == [parent]
        assert store.list_runs(project_id="project-B").is_empty()
    running = studio_run_detail_http_inputs_v1(tmp_path, parent)
    assert running["run_detail"]["status"] == "running"
    started = datetime.fromisoformat(running["run_detail"]["created_at"])
    assert started.tzinfo is None and abs(datetime.now(UTC).replace(tzinfo=None) - started) < timedelta(minutes=5)
    assert running["run_detail"]["completed_at"] is None
    assert running["pipeline_runtime"] == []
    assert set(running["runtime_column_provenance"].values()) == {"absent"}
    children = []
    X = np.arange(60, dtype=float).reshape(20, 3)
    for alpha in (0.5, 1.0):
        result = nirs4all.run(
            [KFold(n_splits=2), Ridge(alpha=alpha)], (X, X[:, 0]),
            workspace_path=tmp_path, store_run_id=parent, save_artifacts=False,
        )
        assert {item["run_id"] for item in result.per_dataset.values()} == {parent}
        children.append(next(iter(result.per_dataset.values()))["native_run_id"])
        with WorkspaceStore(tmp_path) as store:
            assert store.get_run(parent)["status"] == "running"
            child = store.get_run(children[-1])
            assert started <= child["created_at"] <= child["completed_at"]
            times = store.list_pipelines(run_id=children[-1]).select("created_at", "completed_at")
            assert times.height == 1
            begin, end = times.row(0)
            assert child["created_at"] <= begin <= end <= child["completed_at"]
    with WorkspaceStore(tmp_path) as store:
        assert store.query_predictions().height > result.num_predictions
        store.complete_run(parent, {"owner": "studio"})
        assert store.get_run(parent)["status"] == "completed"
        with pytest.raises(ValueError, match="is a group of runs") as refused:
            store.export_run_archive(parent, tmp_path / "group.n4a")
        assert all(child_id in str(refused.value) for child_id in children)
        with pytest.raises(KeyError, match="Run not found: absent"):
            store.export_run_archive("absent", tmp_path / "group.n4a")
        assert not (tmp_path / "group.n4a").exists()
    completed = studio_run_detail_http_inputs_v1(tmp_path, parent)
    assert json.loads(json.dumps(completed))["run_detail"]["created_at"] == started.isoformat()
    assert datetime.fromisoformat(completed["run_detail"]["completed_at"]) >= child["completed_at"]
    assert [row["pipeline_id"] for row in completed["pipeline_runtime"]] == [row["pipeline_id"] for row in completed["run_detail"]["pipelines"]]
    assert {row["native_result_refs"][0]["run_id"] for row in completed["pipeline_runtime"]} == set(children)
    assert completed["runtime_column_provenance"]["native_result_refs"] == "core"
    with WorkspaceStore.open_readonly(tmp_path) as store:
        assert store.list_runs(project_id="project-A")["run_id"].to_list() == [parent]
        assert store.list_runs(project_id="project-B").is_empty()
        assert all(store.get_run(key)["project_id"] == "project-A" for key in children)


def test_bad_parent_is_rejected_before_operator_fit(tmp_path, monkeypatch):
    import nirs4all

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("invalid parent reached training"))
    X = np.arange(60, dtype=float).reshape(20, 3)
    with pytest.raises(ValueError, match="existing running run"):
        nirs4all.run([KFold(n_splits=2), Ridge()], (X, X[:, 0]), workspace_path=tmp_path, store_run_id="absent")


def test_cancellation_stops_before_next_native_fit_and_preserves_parent(tmp_path, monkeypatch):
    import nirs4all
    from nirs4all.pipeline.dagml.cancellation import DagRunCancelled
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    with WorkspaceStore(tmp_path) as store:
        parent = store.begin_run(name="cancelled child", config={}, datasets=[])
    fitted = []
    original_fit = Ridge.fit

    def fit(model, *args, **kwargs):
        fitted.append(True)
        return original_fit(model, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", fit)
    X = np.arange(60, dtype=float).reshape(20, 3)
    with pytest.raises(DagRunCancelled, match="cancelled"):
        nirs4all.run(
            [KFold(n_splits=3), Ridge()], (X, X[:, 0]), workspace_path=tmp_path,
            store_run_id=parent, should_stop=lambda: bool(fitted),
        )
    assert len(fitted) == 1
    with WorkspaceStore(tmp_path) as store:
        assert store.get_run(parent)["status"] == "running"
        assert store.query_predictions().height == 0
    fitted.clear()
    nirs4all.run([KFold(n_splits=2), Ridge()], (X, X[:, 0]), save_artifacts=False)
    assert len(fitted) == 3  # cancellation context was reset after the failed invocation


@pytest.mark.parametrize("cancel", [True, False])
def test_native_callback_preserves_only_typed_cancellation(tmp_path, monkeypatch, cancel):
    from dag_ml import DagMlRuntimeError

    import nirs4all
    from nirs4all.pipeline.dagml.cancellation import DagRunCancelled

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    error = (DagRunCancelled if cancel else ValueError)("DAG run cancelled by caller")

    def fail_fit(*args, **kwargs):
        raise error

    monkeypatch.setattr(Ridge, "fit", fail_fit)
    X = np.arange(60, dtype=float).reshape(20, 3)
    with pytest.raises(DagRunCancelled if cancel else DagMlRuntimeError, match="cancelled") as raised:
        nirs4all.run([KFold(2), Ridge()], (X, X[:, 0]), workspace_path=tmp_path)
    if cancel:
        assert raised.value is error


def test_canonical_serialized_pipeline_preserves_splitter_and_scientific_output():
    import nirs4all
    from nirs4all.pipeline.config.component_serialization import serialize_component

    X = np.arange(60, dtype=float).reshape(20, 3)
    pipeline = [KFold(n_splits=2), {"model": Ridge()}]
    original = nirs4all.run(pipeline, (X, X[:, 0]), save_artifacts=False)
    canonical = nirs4all.run(serialize_component(pipeline), (X, X[:, 0]), save_artifacts=False)
    assert canonical.execution_engine == "dag-ml"
    assert canonical.cv_best_score == original.cv_best_score
    assert canonical.num_predictions == original.num_predictions
    assert any(frame["lineage"]["phase"] == "FIT_CV" for frame in canonical._dagml_node_results)
