"""A recipe with several models whose process is killed is listed as incomplete, and only that one."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score

import nirs4all
from nirs4all.data.predictions import Predictions
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.sklearn


class Killed(Ridge):
    """A model whose process dies without a Python exception, as after a loss of memory."""

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Killed:
        os.kill(os.getpid(), signal.SIGKILL)
        return self


def _values() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 4))
    return X, X[:, 0] + rng.normal(scale=0.3, size=24)


def _run(path: Path, *models: Ridge) -> None:
    recipe = [KFold(3), *({"model": model} for model in models)]
    nirs4all.run(recipe, _values(), workspace_path=path, name="wheat", save_charts=False, verbose=0).close()


def _status(path: Path) -> list[tuple[str, str]]:
    with WorkspaceStore.open_readonly(path) as store:
        return [(row["status"], row["error"] or "") for row in store.list_runs().to_dicts()]


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="no SIGKILL on this system")
def test_a_kill_in_the_second_model_leaves_an_incomplete_run(tmp_path: Path) -> None:
    child = subprocess.run([sys.executable, __file__, str(tmp_path / "ws")], capture_output=True, text=True, timeout=300, check=False)
    assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]
    (status, error), = _status(tmp_path / "ws")
    assert status == "incomplete" and "The last model of the same pipeline is not stored" in error
    # The model that was stored keeps its score, the mean of its folds.
    X, y = _values()
    expected = -cross_val_score(Ridge(1.0), X, y, cv=KFold(3), scoring="neg_root_mean_squared_error").mean()
    with WorkspaceStore.open_readonly(tmp_path / "ws") as store:
        assert store.query_top_chains(metric="rmse", n=1)["cv_val_score"][0] == pytest.approx(expected, rel=1e-5)
    Predictions.merge_stores([tmp_path / "ws"], tmp_path / "copy")
    assert [status for status, _ in _status(tmp_path / "copy")] == ["incomplete"]


def test_a_finished_recipe_stays_completed(tmp_path: Path) -> None:
    _run(tmp_path / "ws", Ridge(1.0), Ridge(5.0), Ridge(9.0))
    assert _status(tmp_path / "ws") == [("completed", "")] * 3
    # The user may remove any model of it, the last one too.
    with WorkspaceStore(tmp_path / "ws") as store:
        store.delete_run(max(store.list_runs().to_dicts(), key=lambda row: row["created_at"])["run_id"])
    assert _status(tmp_path / "ws") == [("completed", "")] * 2
    Predictions.merge_stores([tmp_path / "ws"], tmp_path / "copy")
    assert _status(tmp_path / "copy") == [("completed", "")] * 2


if __name__ == "__main__":
    _run(Path(sys.argv[1]), Ridge(1.0), Killed(5.0), Ridge(9.0))
