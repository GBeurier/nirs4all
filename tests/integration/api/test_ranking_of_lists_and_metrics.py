"""Rankings use validation scores only: another metric, and a list where one pipeline has no splitter.

The computed values come from scikit-learn.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data.predictions import Predictions

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(60, 8)).astype("f4").astype(float)
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=60) * 0.4
TRAIN, TEST = slice(0, 48), slice(48, 60)
DATA = (X, Y, {"train": 48})


def _oof(alpha: float) -> np.ndarray:
    return cross_val_predict(Ridge(alpha=alpha), X[TRAIN], Y[TRAIN], cv=KFold(3))


def _rmse(predicted, truth) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - truth) ** 2)))


def _run(path: Path, pipeline, data=DATA, **options):
    return nirs4all.run(pipeline, data, workspace_path=path / "workspace", save_charts=False, verbose=0, **options)


@pytest.mark.parametrize("reopened", [False, True], ids=["live", "reopened"])
def test_another_metric_lists_the_final_rows_by_their_validation_value(tmp_path: Path, reopened: bool) -> None:
    alphas = (100.0, 1.0)
    with _run(tmp_path, [[KFold(3), Ridge(alpha=alpha)] for alpha in alphas]) as result:
        predictions = Predictions.from_workspace(tmp_path / "workspace") if reopened else result.predictions
        for metric, score, sign in (("r2", r2_score, -1), ("mae", mean_absolute_error, 1)):
            rows = predictions.top(50, rank_metric=metric)
            assert len(rows) == len(predictions.top(50))
            finals = [row for row in rows if row["fold_id"] == "final"]
            expected = sorted((score(Y[TRAIN], _oof(alpha)) for alpha in alphas), key=lambda value: sign * value)
            assert [row["rank_score"] for row in finals] == pytest.approx(expected, abs=1e-5)
            assert [sign * row["rank_score"] for row in rows] == sorted(sign * row["rank_score"] for row in rows)


@pytest.mark.parametrize(("folded", "single"), [(1.0, 100.0), (100.0, 1.0)], ids=["fold model better on test", "single model better on test"])
def test_the_pipeline_without_a_splitter_is_never_ranked(tmp_path: Path, folded: float, single: float) -> None:
    fitted = Ridge(alpha=folded).fit(X[TRAIN], Y[TRAIN])
    with pytest.warns(UserWarning, match=r"Not ranked, because they have no splitter: pipeline_1\S*\. "):
        result = _run(tmp_path, [[KFold(3), Ridge(alpha=folded)], [Ridge(alpha=single)]])
    with result:
        assert result.cv_best_score == pytest.approx(_rmse(_oof(folded), Y[TRAIN]), abs=1e-5)
        assert [result.best_score, result.final_score] == pytest.approx([_rmse(fitted.predict(X[TEST]), Y[TEST])] * 2, abs=1e-5)
        archive = result.export(tmp_path / "best.n4a")
        assert len(result.top(50, rank_partition="test", fold_id="final")) == 2
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), fitted.predict(X[TEST]), atol=1e-5)


def test_without_a_final_model_the_cross_validated_row_stays_the_best(tmp_path: Path) -> None:
    with _run(tmp_path, [[KFold(3), Ridge(alpha=100.0)], [Ridge(alpha=1.0)]], refit=False) as result:
        assert result.final_score is None
        assert result.best["fold_id"] == "avg"
        assert result.cv_best_score == pytest.approx(_rmse(_oof(100.0), Y[TRAIN]), abs=1e-5)


def test_several_datasets_without_a_splitter_explain_the_next_step(tmp_path: Path) -> None:
    with _run(tmp_path, [Ridge()], [{"X": X[TRAIN], "y": Y[TRAIN], "name": "a"}, {"X": X[TRAIN], "y": 2 * Y[TRAIN], "name": "b"}]) as result:
        names = list(result.per_dataset)
        with pytest.raises(ValueError, match=r"top\(dataset_name=.*rank_partition='train'\).*export\(path, source=row\)"):
            result.export(tmp_path / "none.n4a")
        for name, factor in zip(names, (1.0, 2.0), strict=True):
            row, = result.top(dataset_name=name, rank_partition="train")
            archive = result.export(tmp_path / f"{factor}.n4a", source=row)
            np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), factor * Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[TEST]), atol=1e-5)


def test_lists_that_all_have_a_splitter_give_no_warning(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Not ranked")
        _run(tmp_path, [[KFold(3), Ridge()], [KFold(4), Ridge(alpha=9.0)]]).close()
