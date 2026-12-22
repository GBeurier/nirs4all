"""Independent processes that train at the same time in one workspace."""

import multiprocessing
import os
import signal
import sqlite3
import time
from contextlib import closing

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

_WAIT = 300
_NEW_X = np.random.default_rng(99).normal(size=(6, 4))


def _data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(24, 4))
    return X, X @ rng.normal(size=4) + 0.1 * rng.normal(size=24)


def _train(workspace, output, seed, ready, go, publishing=None):
    """Train one model. Its first fit waits until the test lets every process continue."""
    import nirs4all_core

    fit, native_workspace = Ridge.fit, nirs4all_core.native_workspace

    def waiting_fit(self, *args, **kwargs):
        if not go.is_set():
            ready.release()
            assert go.wait(_WAIT)
        return fit(self, *args, **kwargs)

    def announced(path, operation, **kwargs):
        if operation == "import_host_experiment":
            publishing.set()
        return native_workspace(path, operation, **kwargs)

    Ridge.fit = waiting_fit
    if publishing is not None:
        os.setsid()
        nirs4all_core.native_workspace = announced
    with nirs4all.run([KFold(3), Ridge(alpha=0.1 * seed)], _data(seed), name=f"run {seed}", workspace_path=workspace,
                      save_charts=False, verbose=0) as result:
        rows = {row["id"]: row for row in result.predictions.to_dicts()}
        final = next(row for row in rows.values() if str(row["fold_id"]) == "final")
        arrays = {f"{key}/{field}": rows[key][field] for key in rows for field in ("y_true", "y_pred")}
        np.savez(output, chain=final["chain_id"], run=final["result_metadata"]["workspace_run"]["run_id"], **arrays)


@pytest.fixture
def processes(monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    context = multiprocessing.get_context("spawn")
    started = []

    def start(*args):
        process = context.Process(target=_train, args=args)
        process.start()
        started.append(process)
        return process

    yield context, start
    for process in started:
        process.kill()
        process.join()


def _check_stored_runs(workspace, outputs):
    """Compare each stored run and its fitted model with the result its own process returned."""
    live = {}
    for seed, path in outputs.items():
        with np.load(path) as saved:
            live[seed] = {key: saved[key] for key in saved.files}
    with WorkspaceStore.open_readonly(workspace) as store:
        runs = {row["run_id"]: row["name"] for row in store.list_runs().to_dicts()}
        assert runs == {str(values["run"]): f"run {seed}" for seed, values in live.items()}
        for seed, values in live.items():
            stored = {row["prediction_id"]: row for row in store.iter_prediction_records(run_id=str(values["run"]))}
            assert stored.keys() == {key.split("/")[0] for key in values if "/" in key}
            for key, row in stored.items():
                for field in ("y_true", "y_pred"):
                    np.testing.assert_array_equal(np.ravel(row[field]), np.ravel(values[f"{key}/{field}"]))
    for seed, values in live.items():
        actual = nirs4all.predict(chain_id=str(values["chain"]), data=_NEW_X, workspace_path=workspace, trust_host_state=True)
        expected = Ridge(alpha=0.1 * seed).fit(*_data(seed)).predict(_NEW_X)
        np.testing.assert_allclose(np.ravel(actual.y_pred), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("count", [3, 8])
def test_every_run_trained_at_the_same_time_is_stored(tmp_path, processes, count):
    context, start = processes
    workspace = tmp_path / "workspace"
    ready, go = context.Semaphore(0), context.Event()
    outputs = {seed: tmp_path / f"{seed}.npz" for seed in range(1, count + 1)}
    workers = [start(workspace, output, seed, ready, go) for seed, output in outputs.items()]
    for _ in workers:
        assert ready.acquire(timeout=_WAIT)
    go.set()
    for worker in workers:
        worker.join(_WAIT)
    assert [worker.exitcode for worker in workers] == [0] * count
    _check_stored_runs(workspace, outputs)


def test_a_run_killed_during_its_publication_leaves_the_others_intact(tmp_path, processes):
    context, start = processes
    workspace = tmp_path / "workspace"
    ready, go, victim_go, publishing = context.Semaphore(0), context.Event(), context.Event(), context.Event()
    outputs = {seed: tmp_path / f"{seed}.npz" for seed in (1, 2)}
    others = [start(workspace, output, seed, ready, go) for seed, output in outputs.items()]
    victim = start(workspace, tmp_path / "3.npz", 3, ready, victim_go, publishing)
    for _ in range(3):
        assert ready.acquire(timeout=_WAIT)
    with closing(sqlite3.connect(workspace / "catalog.sqlite")) as writer:
        # Core cannot commit while another connection holds the write lock.
        writer.execute("BEGIN IMMEDIATE")
        victim_go.set()
        assert publishing.wait(_WAIT)
        time.sleep(0.5)
        # Core may publish in a child process. Stop the whole group.
        os.killpg(victim.pid, signal.SIGKILL)
        victim.join()
        writer.rollback()
    go.set()
    for worker in others:
        worker.join(_WAIT)
    assert [worker.exitcode for worker in others] == [0, 0]
    assert not (tmp_path / "3.npz").exists()
    _check_stored_runs(workspace, outputs)
