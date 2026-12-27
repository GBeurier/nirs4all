"""``auto_transfer_preproc`` with operators of Python.

Core has the tests of the choice itself. Here: Core compares the operators of scikit-learn and of the user, and the
run is the one of the chosen steps, computed again with scikit-learn.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

import nirs4all
from tests._core_reads import predict_stored

pytestmark = pytest.mark.sklearn

TRAIN = 24


def two_instruments() -> tuple[np.ndarray, np.ndarray]:
    """The second instrument, of the test rows, multiplies each spectrum and adds a constant."""
    x = np.random.default_rng(8).normal(size=(36, 8)) + np.linspace(1, 4, 8)
    y = x[:, 1] - x[:, 5]
    x[TRAIN:] = 1.8 * x[TRAIN:] + 3
    return x, y


def run(steps: list[Any], x: np.ndarray, y: np.ndarray, folder: Path) -> Any:
    return nirs4all.run([*steps, KFold(3), Ridge(0.1)], (x, y, {"train": TRAIN}), workspace_path=folder, save_charts=False, verbose=0)


def test_the_run_is_the_one_of_the_chosen_steps(tmp_path: Path) -> None:
    x, y = two_instruments()
    search = {"auto_transfer_preproc": {"preprocessing_spec": [StandardScaler(), roles.SNV(), FunctionTransformer(np.negative)], "n_components": 3, "top_k": 1}}
    result = run([search], x, y, tmp_path / "search")
    snv = FunctionTransformer(lambda rows: (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True))
    model = make_pipeline(snv, Ridge(0.1)).fit(x[:TRAIN], y[:TRAIN])
    final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_allclose(np.ravel(final["y_pred"]), model.predict(x[TRAIN:]), atol=1e-9)
    assert result.best_score == pytest.approx(run([roles.SNV()], x, y, tmp_path / "alone").best_score, abs=1e-12)
    archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[:5]).y_pred), model.predict(x[:5]), atol=1e-9)


def test_a_choice_of_two_steps_predicts_from_the_workspace(tmp_path: Path) -> None:
    """Each pair of a generator is one candidate, with the columns of its steps side by side. The chosen one meets three other rows in another order."""
    x, y = two_instruments()
    pair = {"_or_": [StandardScaler(with_std=False), RobustScaler(quantile_range=(20.0, 80.0)), roles.SNV()], "pick": 2}
    result = run([{"auto_transfer_preproc": {"preprocessing_spec": pair, "n_components": 3, "top_k": 1}}], x, y, tmp_path / "search")
    snv = FunctionTransformer(lambda rows: (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True))
    pairs = [make_pipeline(make_union(*steps), Ridge(0.1)).fit(x[:TRAIN], y[:TRAIN]) for steps in combinations(
        (StandardScaler(with_std=False), RobustScaler(quantile_range=(20.0, 80.0)), snv), 2)]
    final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    chosen = [model for model in pairs if np.allclose(model.predict(x[TRAIN:]), np.ravel(final["y_pred"]), rtol=0, atol=1e-9)]
    assert len(chosen) == 1
    new = x[TRAIN:][[8, 2, 10]]
    replayed = predict_stored(tmp_path / "search", result.best["run_id"], new)
    np.testing.assert_allclose(np.ravel(replayed.y_pred), chosen[0].predict(new), atol=1e-9)


def test_the_folds_compare_the_best_chains(tmp_path: Path) -> None:
    """The test targets have no part in the choice, nor in the one of the folds."""
    x, y = two_instruments()
    search = {"auto_transfer_preproc": {"preprocessing_spec": [StandardScaler(), roles.SNV()], "n_components": 3}}
    result = run([search], x, y, tmp_path / "search")
    wrong = np.where(np.arange(len(y)) < TRAIN, y, -50.0)
    again = run([search], x, wrong, tmp_path / "wrong")
    scores = [run(steps, x, y, tmp_path / name).cv_best_score for name, steps in (("raw", []), ("scaled", [StandardScaler()]), ("snv", [roles.SNV()]))]
    assert result.cv_best_score == pytest.approx(min(scores), abs=1e-12)
    assert again.cv_best_score == result.cv_best_score


def test_a_candidate_that_learns_from_the_target_is_refused(tmp_path: Path) -> None:
    x, y = two_instruments()
    with pytest.raises(ValueError, match="target"):
        run([{"auto_transfer_preproc": {"preprocessing_spec": [roles.OSC()]}}], x, y, tmp_path)


class Center:
    """A transformer without ``get_params``."""

    def fit(self, x: np.ndarray, y: Any = None) -> Center:
        self.mean = x.mean(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x - self.mean


class Third:
    def fit(self, x: np.ndarray, y: Any = None) -> Third:
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x / 3


@pytest.mark.parametrize(("spec", "expected"), [({"_or_": [Center(), Third()]}, [["Center"], ["Third"]]), ([[Center(), Third()]], [["Center", "Third"]])])
def test_objects_of_the_user_are_candidates(tmp_path: Path, spec: Any, expected: list[list[str]]) -> None:
    x, y = two_instruments()
    before = x.copy()
    result = run([{"auto_transfer_preproc": {"preprocessing_spec": spec, "n_components": 3}}], x, y, tmp_path)
    np.testing.assert_array_equal(x, before)
    choice = result.predictions._results[0]["manifest"]["run"]["transfer_choice"]
    ranking = {tuple(step["class"].rsplit(".")[-1] for step in one["steps"]): one for one in choice["ranking"]}
    assert sorted(ranking) == sorted([(), *map(tuple, expected)])
    assert np.isfinite([one["score"] for one in ranking.values()]).all()
    # A center moves both sets by the same vector, and a third of all values is a third of the distance.
    distance = choice["raw"]["centroid_distance"]
    for steps, one in ranking.items():
        assert one["measures"]["centroid_distance"] == pytest.approx(distance / (3 if "Third" in steps else 1), rel=1e-9)
