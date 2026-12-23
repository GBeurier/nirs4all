"""Run groups, listings, refusals, tuning results and concurrent access of ``WorkspaceStore``."""

from __future__ import annotations

import gc
import json
import threading
import weakref
from datetime import datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
import pytest

from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

#: The documented columns of ``list_runs``.
RUN_COLUMNS = {
    **dict.fromkeys(("run_id", "name", "config", "datasets", "status"), pl.String),
    **dict.fromkeys(("created_at", "completed_at"), pl.Datetime("us", "UTC")),
    **dict.fromkeys(("summary", "error", "project_id"), pl.String),
}


def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")


def _make_tuning_result() -> TuningResult:
    """Create a small deterministic native tuning result for workspace tests."""
    tuning = parse_tuning_spec(
        {
            "engine": "optuna",
            "space": {"model.n_components": [2, 3]},
            "metric": "rmse",
            "direction": "minimize",
            "n_trials": 2,
            "sampler": "grid",
            "seed": 7,
        }
    )
    return TuningResult(
        tuning=tuning,
        best_params={"model.n_components": 2},
        best_value=0.12,
        trials=(
            TrialResult(number=0, params={"model.n_components": 3}, value=0.2, state="COMPLETE", diagnostics={"metric": "rmse"}),
            TrialResult(number=1, params={"model.n_components": 2}, value=0.12, state="COMPLETE", diagnostics={"metric": "rmse"}),
        ),
        optimizer="optuna",
    )


# =========================================================================
# test_run_lifecycle
# =========================================================================


class TestRunLifecycle:
    """begin -> complete -> query."""

    def test_run_lifecycle(self, tmp_path):
        """Full run lifecycle: begin, query, complete, verify."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("experiment_1", config={"k": 5}, datasets=[{"name": "wheat"}])
        assert isinstance(run_id, str)
        assert len(run_id) > 0

        # Query the run
        run = store.get_run(run_id)
        assert run is not None
        assert run["name"] == "experiment_1"
        assert run["status"] == "running"
        assert run["config"] == {"k": 5}
        assert run["datasets"] == [{"name": "wheat"}]

        # Complete
        store.complete_run(run_id, summary={"total": 5})
        run = store.get_run(run_id)
        assert run["status"] == "completed"
        assert run["summary"] == {"total": 5}
        assert run["completed_at"] is not None

        store.close()


# =========================================================================
# test_run_failure
# =========================================================================


class TestRunFailure:
    """begin -> fail -> verify no leaked data."""

    def test_run_failure(self, tmp_path):
        """Failed run records error and status."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("fail_run", config={}, datasets=[])
        store.fail_run(run_id, error="OOM error")

        run = store.get_run(run_id)
        assert run["status"] == "failed"
        assert run["error"] == "OOM error"
        assert run["completed_at"] is not None

        store.close()


# =========================================================================
# test_pipeline_crud
# =========================================================================


@pytest.fixture
def published_pipelines(tmp_path, monkeypatch):
    """Publish a sweep and a second dataset with identical output timestamps."""
    from itertools import count

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 1, 8, tzinfo=tz)

    identifiers = count(30, -1)
    monkeypatch.setattr("nirs4all.data.predictions.datetime", FixedClock)
    monkeypatch.setattr("nirs4all.pipeline.dagml.workspace_record.uuid4", lambda: UUID(int=next(identifiers)))
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    import nirs4all
    from nirs4all.data import SpectroDataset

    path = tmp_path / "workspace"
    x = np.random.default_rng(42).standard_normal((24, 4))
    y = x[:, 0] + x[:, 1] ** 2

    def publish(name, models):
        dataset = SpectroDataset(name)
        dataset.add_samples(x, {"partition": "train"})
        dataset.add_targets(y)
        pipeline = [KFold(2), {"model": {"_or_": [Ridge(alpha=alpha) for alpha in models]}}]
        with nirs4all.run(
            pipeline, dataset, engine="dag-ml", workspace_path=path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            rows = result.predictions.to_dicts()
            return {row["pipeline_uid"]: row["chain_id"] for row in rows}

    wheat = publish("wheat", [0.1, 1, 3])
    corn = publish("corn", [1])
    assert len(wheat) == 3 and len(corn) == 1 and not wheat.keys() & corn.keys()
    return path, wheat, corn


class TestPipelineCrud:
    """Create, query, complete, fail pipelines."""

    def test_list_pipelines(self, published_pipelines):
        """Order tied publications by pipeline ID, including filtered pages."""
        path, wheat, corn = published_pipelines
        with WorkspaceStore.open_readonly(path) as store:
            rows = store.list_pipelines()
            assert rows["created_at"].n_unique() == 1
            assert rows["pipeline_id"].to_list() == sorted(wheat.keys() | corn.keys())
            selected = store.list_pipelines(dataset_name="wheat")
            assert selected["pipeline_id"].to_list() == sorted(wheat)
            (run_id,) = set(selected["run_id"])
            assert store.list_pipelines(run_id=run_id)["pipeline_id"].to_list() == sorted(wheat)
            assert store.list_pipelines(dataset_name="corn")["pipeline_id"].to_list() == sorted(corn)


# =========================================================================
# test_chain_save_load
# =========================================================================


class TestChainSaveLoad:
    """Save chain with fold_artifacts, shared_artifacts; load by ID."""

    def test_get_chain_not_found(self, tmp_path):
        """get_chain returns None for unknown chain_id."""
        store = _make_store(tmp_path)
        assert store.get_chain("nonexistent") is None
        store.close()

    def test_get_chains_for_pipeline(self, published_pipelines):
        """Locate only the native output chain for each actual pipeline."""
        path, wheat, corn = published_pipelines
        with WorkspaceStore.open_readonly(path) as store:
            all_pipelines = store.list_pipelines()
            assert set(all_pipelines["pipeline_id"]) == wheat.keys() | corn.keys()
            wheat_pipelines = store.list_pipelines(dataset_name="wheat")
            assert set(wheat_pipelines["pipeline_id"]) == wheat.keys()
            (run_id,) = set(wheat_pipelines["run_id"])
            assert set(store.list_pipelines(run_id=run_id)["pipeline_id"]) == wheat.keys()
            assert store.list_pipelines(run_id=run_id, dataset_name="corn").is_empty()
            for pipeline_id, chain_id in (wheat | corn).items():
                frame = store.get_chains_for_pipeline(pipeline_id)
                assert isinstance(frame, pl.DataFrame)
                (chain,) = frame.to_dicts()
                assert chain["pipeline_id"] == pipeline_id and chain["chain_id"] == chain_id
            assert store.get_chains_for_pipeline("missing").is_empty()

# =========================================================================
# test_export_chain_n4a
# =========================================================================


class TestExportChainN4a:
    """Export chain -> valid .n4a ZIP with manifest + artifacts."""

    def test_export_chain_not_found(self, tmp_path):
        """Exporting a nonexistent chain raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_chain("nonexistent", tmp_path / "out.n4a")
        store.close()


# =========================================================================
# test_export_pipeline_config
# =========================================================================


class TestExportPipelineConfig:
    """Export pipeline config -> valid JSON."""

    def test_export_pipeline_config_not_found(self, tmp_path):
        """Exporting a nonexistent pipeline raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_pipeline_config("nonexistent", tmp_path / "out.json")
        store.close()


# =========================================================================
# test_export_run
# =========================================================================


class TestExportRun:
    """Export run -> valid YAML with all pipelines."""

    def test_export_run_not_found(self, tmp_path):
        """Exporting a nonexistent run raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_run("nonexistent", tmp_path / "out.yaml")
        store.close()


# =========================================================================
# test_concurrent_read_write
# =========================================================================


class TestConcurrentReadWrite:
    """Two threads: one writing, one reading -> no corruption."""

    def test_concurrent_read_write(self, tmp_path):
        """Concurrent read and write threads do not corrupt data."""
        workspace = tmp_path / "workspace"

        # SQLite WAL allows concurrent readers but serialises writes.
        # Test that a single store can be used safely from multiple
        # threads (the connection serialises access via RLock).
        store = WorkspaceStore(workspace)
        errors = []

        def writer():
            try:
                for i in range(20):
                    run_id = store.begin_run(f"run_{i}", config={}, datasets=[])
                    store.complete_run(run_id, summary={"i": i})
            except Exception as e:
                errors.append(("writer", e))

        def reader():
            try:
                for _ in range(20):
                    store.list_runs()
            except Exception as e:
                errors.append(("reader", e))

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)

        t1.start()
        t2.start()

        t1.join(timeout=30)
        t2.join(timeout=30)
        store.close()

        assert errors == [], f"Concurrent access errors: {errors}"


# =========================================================================
# test_empty_workspace
# =========================================================================


class TestEmptyWorkspace:
    """All queries return empty DataFrames on fresh store."""

    def test_empty_workspace(self, tmp_path):
        """Fresh store returns empty results for all queries."""
        store = _make_store(tmp_path)

        # Runs
        assert store.get_run("nonexistent") is None
        df = store.list_runs()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0
        assert df.schema == RUN_COLUMNS

        # Pipelines
        assert store.get_pipeline("nonexistent") is None
        df = store.list_pipelines()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Predictions
        assert store.get_prediction("nonexistent") is None
        df = store.query_predictions()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        df = store.top_predictions(10)
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Chains
        assert store.get_chain("nonexistent") is None
        df = store.get_chains_for_pipeline("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Logs
        df = store.get_pipeline_log("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        df = store.get_run_log_summary("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        store.close()


# =========================================================================
# test_export_predictions_parquet
# =========================================================================


class TestExportPredictionsParquet:
    """Export filtered predictions via Polars write_parquet."""

    def test_export_empty_predictions(self, tmp_path):
        """Exporting with no matching predictions produces an empty parquet."""
        store = _make_store(tmp_path)
        output = tmp_path / "empty.parquet"
        result_path = store.export_predictions_parquet(output)
        assert result_path.exists()
        df = pl.read_parquet(result_path)
        assert len(df) == 0
        store.close()


# =========================================================================
# test_close
# =========================================================================


class TestClose:
    """Verify close and post-close behavior."""

    def test_close_idempotent(self, tmp_path):
        """close() can be called multiple times."""
        store = _make_store(tmp_path)
        store.close()
        store.close()  # Should not raise

    def test_operations_after_close_raise(self, tmp_path):
        """Operations after close raise RuntimeError."""
        store = _make_store(tmp_path)
        store.close()
        with pytest.raises(RuntimeError):
            store.begin_run("test", config={}, datasets=[])

    def test_closed_store_is_not_retained_by_atexit(self, tmp_path):
        """Closing a store unregisters its atexit hook so notebooks do not leak stores."""
        store = _make_store(tmp_path)
        store_ref = weakref.ref(store)

        store.close()
        del store
        gc.collect()

        assert store_ref() is None

    def test_unclosed_store_is_not_retained_by_atexit(self, tmp_path):
        """The atexit hook keeps only a weak reference to the store."""
        store = _make_store(tmp_path)
        store_ref = weakref.ref(store)

        del store
        gc.collect()

        assert store_ref() is None


# =========================================================================
# test_tuning_results
# =========================================================================


class TestTuningResults:
    """Persist and reload native DAG-ML tuning results."""

    def test_list_tuning_results(self, tmp_path):
        """Persisted TuningResult rows are listable for CLI/workspace inspection."""
        store = _make_store(tmp_path)
        first = _make_tuning_result()
        second = TuningResult(
            tuning=first.tuning,
            best_params={"model.n_components": 3},
            best_value=0.2,
            trials=first.trials,
            optimizer="optuna",
        )

        store.save_tuning_result(first, tuning_id="tune-a", name="first tuning")
        store.save_tuning_result(second, tuning_id="tune-b", name="second tuning")

        rows = store.list_tuning_results(limit=10).to_dicts()

        assert {row["tuning_id"] for row in rows} == {"tune-a", "tune-b"}
        assert {row["result_fingerprint"] for row in rows} == {first.fingerprint, second.fingerprint}
        assert all(row["engine"] == "optuna" for row in rows)
        store.close()

    def test_save_tuning_result_metadata_is_strict_json_native(self, tmp_path):
        """Public tuning persistence preserves JSON values without stringification."""
        from nirs4all_core import native_workspace

        import nirs4all

        path = tmp_path / "workspace"
        result = _make_tuning_result()
        metadata = {"site": "north", "nested": {"ok": [1, True, None]}}
        tuning_id = nirs4all.save_workspace_tuning_result(path, result, tuning_id="tune-json", metadata=metadata)
        assert tuning_id == "tune-json"
        record = native_workspace(path, "read_record", read_only=True, profile="nirs4all.python.tuning-result.v1", record_id=tuning_id)
        assert json.loads(record["result"]["payload_json"])["metadata"] == metadata
        assert record["result"]["fingerprint"] == result.fingerprint

        for rejected, message in (
            ({" bad": 1}, "save_tuning_result.metadata keys must be canonical non-empty strings"),
            ({"bad": object()}, r"save_tuning_result.metadata\[bad\] must be JSON-native"),
            ({"bad": float("nan")}, r"save_tuning_result.metadata\[bad\] must be JSON-native and finite"),
            ({"bad": (1, 2)}, r"save_tuning_result.metadata\[bad\] must be JSON-native"),
        ):
            with pytest.raises(ValueError, match=message):
                nirs4all.save_workspace_tuning_result(path, result, metadata=rejected)
        assert native_workspace(path, "identity", read_only=True)["revision"] == record["revision"]

    def test_save_tuning_result_rejects_coercive_tuning_ids(self, tmp_path):
        """Tuning IDs retain their identity and invalid IDs cannot publish."""
        from nirs4all_core import native_workspace

        import nirs4all

        path = tmp_path / "workspace"
        result = _make_tuning_result()
        generated = nirs4all.save_workspace_tuning_result(path, result)
        assert isinstance(generated, str)
        assert generated
        assert nirs4all.load_workspace_tuning_result(path, generated).to_dict() == result.to_dict()

        before = native_workspace(path, "list", read_only=True)
        for tuning_id in ("", " tune-main ", "bad\x00id", 123):
            with pytest.raises(ValueError, match="save_tuning_result.tuning_id must be a canonical non-empty string"):
                nirs4all.save_workspace_tuning_result(path, result, tuning_id=tuning_id)  # type: ignore[arg-type]
        assert native_workspace(path, "list", read_only=True) == before

    def test_save_tuning_result_rejects_wrong_type(self, tmp_path):
        """The public save operation refuses an untyped payload before storage."""
        import nirs4all

        path = tmp_path / "workspace"
        with pytest.raises(TypeError, match="TuningResult"):
            nirs4all.save_workspace_tuning_result(path, {"not": "typed"})  # type: ignore[arg-type]
        assert not path.exists()


# =========================================================================
# test_list_runs
# =========================================================================


class TestListRuns:
    """Verify list_runs filtering."""

    def test_list_runs_by_status(self, tmp_path):
        """Filter runs by status."""
        store = _make_store(tmp_path)

        r1 = store.begin_run("run1", config={}, datasets=[])
        r2 = store.begin_run("run2", config={}, datasets=[])
        store.complete_run(r1, summary={})

        df = store.list_runs(status="completed")
        assert len(df) == 1
        assert df["run_id"][0] == r1

        df = store.list_runs(status="running")
        assert len(df) == 1
        assert df["run_id"][0] == r2

        store.close()

    def test_list_runs_pagination(self, tmp_path):
        """Pagination with limit and offset."""
        store = _make_store(tmp_path)

        for i in range(10):
            store.begin_run(f"run_{i}", config={}, datasets=[])

        df = store.list_runs(limit=3, offset=0)
        assert len(df) == 3

        df = store.list_runs(limit=3, offset=7)
        assert len(df) == 3

        df = store.list_runs(limit=100, offset=0)
        assert len(df) == 10

        store.close()

    def test_list_runs_by_dataset(self, tmp_path):
        """Filter runs by dataset name in datasets JSON."""
        store = _make_store(tmp_path)

        store.begin_run("run1", config={}, datasets=[{"name": "wheat"}])
        store.begin_run("run2", config={}, datasets=[{"name": "corn"}])
        store.begin_run("run3", config={}, datasets=[{"name": "wheat"}, {"name": "corn"}])

        df = store.list_runs(dataset="wheat")
        assert len(df) == 2  # run1 and run3

        store.close()

    def test_run_timestamps_are_datetimes(self, tmp_path):
        """SQLite reads preserve timestamp columns as datetime objects."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("run1", config={}, datasets=[])
        run = store.get_run(run_id)
        assert run is not None
        assert isinstance(run["created_at"], datetime)

        df = store.list_runs()
        assert len(df) == 1
        assert isinstance(df["created_at"][0], datetime)

        store.close()


# =========================================================================
# test_sql_injection_guard
# =========================================================================


class TestSQLInjectionGuard:
    """Verify that metric and group_by parameters are validated."""

    def test_invalid_metric_rejected(self, tmp_path):
        """top_predictions rejects invalid metric column names."""
        store = _make_store(tmp_path)
        with pytest.raises(ValueError, match="Invalid metric column"):
            store.top_predictions(5, metric="val_score; DROP TABLE runs--")
        store.close()

    def test_invalid_group_by_rejected(self, tmp_path):
        """top_predictions rejects invalid group_by column names."""
        store = _make_store(tmp_path)
        with pytest.raises(ValueError, match="Invalid group_by column"):
            store.top_predictions(5, group_by="1; DROP TABLE runs--")
        store.close()
