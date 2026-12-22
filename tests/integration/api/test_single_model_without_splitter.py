"""One model without a splitter: nothing is chosen, so ``top`` and ``models`` show its scores."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 5)).astype(np.float32)
Y = X[:, 0] + RNG.normal(0, 0.3, 60)
MODEL = Ridge().fit(X[:45], Y[:45])


def _rmse(rows: slice, model=MODEL) -> float:
    return float(np.sqrt(np.mean((model.predict(X[rows]) - Y[rows]) ** 2)))


def _dataset(name: str, factor: float = 1.0) -> SpectroDataset:
    dataset = SpectroDataset(name)
    dataset.add_samples(X, {"partition": ["train"] * 45 + ["test"] * 15})
    dataset.add_targets(Y * factor)
    return dataset


def _run(path: Path, pipeline, data):
    return nirs4all.run(pipeline, data, workspace_path=path / "workspace", save_charts=False, verbose=0)


def test_a_single_model_is_listed_with_its_test_score(tmp_path: Path) -> None:
    with _run(tmp_path, [Ridge()], _dataset("a")) as result:
        row, = result.top(5)
        assert (row["partition"], row["fold_id"]) == ("test", "final")
        assert [row["rank_score"], result.best_score, result.models["Ridge"].final_score] == pytest.approx([_rmse(slice(45, 60))] * 3, abs=1e-6)
        assert result.top(1, rank_partition="train")[0]["rank_score"] == pytest.approx(_rmse(slice(45)), abs=1e-6)
        assert result.top(1, rank_metric="r2")[0]["rank_score"] == pytest.approx(r2_score(Y[45:], MODEL.predict(X[45:])), abs=1e-6)
        assert result.models["Ridge"].cv_score is None


def test_a_single_model_without_test_rows_is_listed_with_its_training_score(tmp_path: Path) -> None:
    with _run(tmp_path, [Ridge()], (X[:45], Y[:45])) as result:
        row, = result.top(5)
        assert (row["partition"], row["rank_score"]) == ("train", pytest.approx(_rmse(slice(45)), abs=1e-6))


def test_test_scores_do_not_rank_several_models(tmp_path: Path) -> None:
    with _run(tmp_path, [{"model": Ridge(), "_grid_": {"alpha": [1.0, 100.0]}}], _dataset("a")) as result:
        assert not result.top(5) and not result.best and not result.models
        assert len(result.top(5, rank_partition="test")) == 2


def test_two_datasets_have_one_row_each_and_no_common_winner(tmp_path: Path) -> None:
    with _run(tmp_path, [Ridge()], [_dataset("a"), _dataset("b", 2.0)]) as result:
        assert not result.top(5) and not result.best
        for name, factor in (("a", 1.0), ("b", 2.0)):
            row, = result.top(5, dataset_name=name)
            assert row["rank_score"] == pytest.approx(factor * _rmse(slice(45, 60)), abs=1e-5)
