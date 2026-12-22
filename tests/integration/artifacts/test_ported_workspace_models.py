"""Models saved by several runs in one workspace stay separate, and every CV fold keeps its own model.

Replaces 1.10.0 tests which counted joblib files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dag_ml
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RepeatedKFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.sklearn

TRAIN = 80


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 20)).astype(np.float32)
    return x, x[:, :5].sum(axis=1) + rng.normal(scale=0.1, size=100)


def _run(steps: list[Any], cohort: Any, workspace: Path) -> Any:
    return nirs4all.run(steps, (*cohort, {"train": TRAIN}), engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0)


def test_runs_sharing_a_workspace_keep_their_own_models(cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    unseen = np.random.default_rng(7).normal(size=(9, 20)).astype(np.float32)
    selected = []
    for alpha in (0.1, 100.0, 0.1):  # The third run repeats the first one.
        with _run([ShuffleSplit(2, test_size=0.2, random_state=42), StandardScaler(), Ridge(alpha=alpha)], cohort, tmp_path) as result:
            selected.append((alpha, result.best, result.cv_best_score))
    replays = []
    for alpha, row, _ in selected:  # Replay after every run has been published.
        replays.append(np.ravel(nirs4all.predict(row, unseen, workspace_path=tmp_path, trust_host_state=True).y_pred))
        expected = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[:TRAIN], y[:TRAIN]).predict(unseen)
        np.testing.assert_allclose(replays[-1], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(replays[0], replays[2])
    assert selected[0][2] == selected[2][2] != selected[1][2]
    assert np.abs(replays[0] - replays[1]).max() > 0.1


@pytest.mark.parametrize("splitter", [KFold(3, shuffle=True, random_state=42), RepeatedKFold(n_splits=2, n_repeats=2, random_state=42)], ids=["three-folds", "two-by-two"])
def test_every_fold_is_predicted_by_the_model_fitted_on_its_training_rows(splitter: Any, cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    with _run([splitter, StandardScaler(), Ridge()], cohort, tmp_path) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
    observed = {str(row["fold_id"]): row for row in rows if str(row["fold_id"]).isdigit()}
    folds = list(splitter.split(x[:TRAIN]))
    assert set(observed) == {str(fold) for fold in range(len(folds))}
    for fold, (fit, validation) in enumerate(folds):
        row = observed[str(fold)]
        assert sorted(row["sample_indices"]) == sorted(validation)
        expected = make_pipeline(StandardScaler(), Ridge()).fit(x[fit], y[fit]).predict(x[row["sample_indices"]])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-5, atol=1e-5)


class FailsOnThirteenRows(Ridge):
    """Fits the first fold, then fails on the second one."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        if len(X) == 13:
            raise RuntimeError("deliberate failure on the second fold")
        return super().fit(X, y, sample_weight=sample_weight)


def _fail_after_a_completed_model(failing: Any, workspace: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    x = np.random.default_rng(832).normal(size=(25, 4)).astype(np.float32)
    y = 2 * x[:, 0] - x[:, 1]
    with pytest.raises(dag_ml.DagMlRuntimeError, match="n_components|deliberate failure"):
        nirs4all.run([StandardScaler(), KFold(2), Ridge(), failing], (x, y), engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0)
    with WorkspaceStore.open_readonly(workspace) as store:
        return x, y, store.list_runs().to_dicts(), store.query_predictions().to_dicts()


@pytest.mark.parametrize("failing", [PLSRegression(n_components=99), FailsOnThirteenRows()], ids=["at-once", "second-fold"])
def test_a_late_failure_keeps_only_the_completed_model(failing: Any, tmp_path: Path) -> None:
    x, y, runs, rows = _fail_after_a_completed_model(failing, tmp_path)
    assert {row["model_class"].rpartition(".")[2] for row in rows} == {"Ridge"}
    assert {str(row["fold_id"]) for row in rows} >= {"0", "1", "final"}
    run, = runs
    replay = nirs4all.predict(chain_id=run["run_id"], data=x, workspace_path=tmp_path, trust_host_state=True)
    np.testing.assert_allclose(np.ravel(replay.y_pred), make_pipeline(StandardScaler(), Ridge()).fit(x, y).predict(x), rtol=1e-5, atol=1e-5)


@pytest.mark.xfail(strict=True, reason="a run whose second model failed is listed as completed")
def test_a_run_with_a_failed_model_is_not_listed_as_completed(tmp_path: Path) -> None:
    _, _, runs, _ = _fail_after_a_completed_model(PLSRegression(n_components=99), tmp_path)
    assert "completed" not in {run["status"] for run in runs}
