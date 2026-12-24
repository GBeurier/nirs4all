"""SQLite WAL concurrency tests.

Verify that SQLite WAL mode resolves the locking issues that motivated
the migration from DuckDB.  Tests exercise concurrent readers, writer-
does-not-block-reader behaviour, successive runs on the same workspace,
and reader-after-writer-closes patterns.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


def _make_store(tmp_path: Path) -> WorkspaceStore:
    return WorkspaceStore(tmp_path / "workspace")


def _seed_run(store: WorkspaceStore, suffix: str = "") -> str:
    """Insert a run and return its run_id."""
    run_id = store.begin_run(f"run{suffix}", config={}, datasets=[{"name": "ds"}])
    store.complete_run(run_id, summary={"score": 0.5})
    return run_id


class TestSQLiteConcurrency:
    """Verify that SQLite WAL resolves the locking issues that motivated the migration."""

    def test_concurrent_readers(self, tmp_path: Path) -> None:
        """Multiple WorkspaceStore instances can read simultaneously."""
        workspace = tmp_path / "workspace"
        store = WorkspaceStore(workspace)
        run_id = _seed_run(store)
        store.close()

        errors: list[str] = []

        def reader(idx: int) -> None:
            try:
                s = WorkspaceStore(workspace)
                run = s.get_run(run_id)
                if run is None:
                    errors.append(f"reader-{idx}: run not found")
                s.close()
            except Exception as exc:
                errors.append(f"reader-{idx}: {exc}")

        threads = [threading.Thread(target=reader, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == [], f"Concurrent reader errors: {errors}"

    @needs_read_at_revision
    def test_writer_does_not_block_readers(self, tmp_path: Path) -> None:
        """Read a committed catalog while a writer continues publishing groups."""
        from concurrent.futures import ThreadPoolExecutor

        from nirs4all_core import native_workspace

        workspace = tmp_path / "workspace"
        with WorkspaceStore(workspace) as writer:
            initial = _seed_run(writer)

        one_committed = threading.Event()
        reader_observed = threading.Event()

        def write() -> list[str]:
            with WorkspaceStore(workspace) as writer:
                ids = [_seed_run(writer, suffix="_w0")]
                one_committed.set()
                assert reader_observed.wait(timeout=60)
                ids.extend(_seed_run(writer, suffix=f"_w{i}") for i in range(1, 10))
                return ids

        with WorkspaceStore.open_readonly(workspace) as pinned, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(write)
            try:
                assert one_committed.wait(timeout=60)
                # The writer is still active. A one-shot Core catalog read selects one
                # committed revision. The earlier SDK reader still sees its own.
                view = native_workspace(workspace, "list", read_only=True)
                assert len(view["result"]["records"]) == 4  # start and completion for two runs
                assert pinned.list_runs()["run_id"].to_list() == [initial]
            finally:
                reader_observed.set()
            written = future.result(timeout=600)  # With NIRS4ALL_CORE_CLI each operation starts a program: a minute on Windows.
        with WorkspaceStore.open_readonly(workspace) as current:
            assert set(current.list_runs()["run_id"]) == {initial, *written}
            assert current.list_runs()["status"].to_list() == ["completed"] * 11

    def test_successive_runs_same_workspace(self, tmp_path: Path) -> None:
        """Two sequential WorkspaceStore open/close cycles on the same workspace succeed."""
        workspace = tmp_path / "workspace"

        # First open/close cycle
        store1 = WorkspaceStore(workspace)
        run_id1 = _seed_run(store1, suffix="_1")
        store1.close()

        # Second open/close cycle
        store2 = WorkspaceStore(workspace)
        run_id2 = _seed_run(store2, suffix="_2")

        # Both runs visible
        assert store2.get_run(run_id1) is not None
        assert store2.get_run(run_id2) is not None
        df = store2.list_runs()
        assert len(df) == 2
        store2.close()

    def test_reader_after_writer_closes(self, tmp_path: Path) -> None:
        """A reader can open the store immediately after a writer closes."""
        workspace = tmp_path / "workspace"

        store_w = WorkspaceStore(workspace)
        run_id = _seed_run(store_w)
        store_w.close()

        # Immediately open a new store and read
        store_r = WorkspaceStore(workspace)
        run = store_r.get_run(run_id)
        assert run is not None
        assert run["name"] == "run"
        store_r.close()

    def test_multiple_writers_sequential(self, tmp_path: Path) -> None:
        """Sequential writers on the same workspace do not conflict."""
        workspace = tmp_path / "workspace"
        run_ids = []

        for i in range(5):
            store = WorkspaceStore(workspace)
            rid = _seed_run(store, suffix=f"_{i}")
            run_ids.append(rid)
            store.close()

        # Final read
        store = WorkspaceStore(workspace)
        df = store.list_runs()
        assert len(df) == 5
        for rid in run_ids:
            assert store.get_run(rid) is not None
        store.close()
