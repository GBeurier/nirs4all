"""Folds attached with ``SpectroDataset.set_folds`` are the cross-validation of a recipe without a splitter."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.filterwarnings("ignore:No splitter")
RNG = np.random.default_rng(0)
X = (RNG.normal(size=(48, 3)) @ RNG.normal(size=(3, 12)) + 0.2 * RNG.normal(size=(48, 12))).astype(np.float32)
Y = X[:, 0] * 2 + RNG.normal(size=48) * 0.3
LABELS = np.repeat([0, 1, 2], [10, 10, 20])
FOLDS = [(np.flatnonzero(LABELS != fold).tolist(), np.flatnonzero(LABELS == fold).tolist()) for fold in range(3)]
QUIET = {"verbose": 0, "save_artifacts": False, "save_charts": False}


def dataset(folds=None, *, test: bool = True) -> SpectroDataset:
    data = SpectroDataset("measured")
    data.add_samples(X[:40], {"partition": "train"})
    data.add_targets(Y[:40])
    if test:
        data.add_samples(X[40:], {"partition": "test"})
        data.add_targets(Y[40:])
    if folds:
        data.set_folds(folds)
    return data


def rmsecv(model, folds) -> float:
    errors = [Y[val] - np.ravel(model.fit(X[train], Y[train]).predict(X[val])) for train, val in folds]
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def rmsep(model, train, rows) -> float:
    return float(np.sqrt(np.mean((Y[rows] - np.ravel(model.fit(X[train], Y[train]).predict(X[rows]))) ** 2)))


def test_attached_folds_give_the_error_of_a_direct_fit():
    result = nirs4all.run([StandardScaler(), {"model": PLSRegression(3)}], dataset(FOLDS), **QUIET)
    model = make_pipeline(StandardScaler(), PLSRegression(3))
    assert result.cv_best_score == pytest.approx(rmsecv(model, FOLDS), rel=1e-6)
    assert result.best_score == pytest.approx(rmsep(model, range(40), range(40, 48)), rel=1e-6)
    for fold, (_, validation) in enumerate(FOLDS):
        row, = result.predictions.filter_predictions(fold_id=str(fold), partition="val")
        assert list(row["sample_indices"]) == validation


def test_attached_folds_select_the_components():
    result = nirs4all.run([{"model": PLSRegression(), "n_components": {"_range_": [1, 4]}}], dataset(FOLDS), **QUIET)
    assert result.cv_best_score == pytest.approx(min(rmsecv(PLSRegression(count), FOLDS) for count in range(1, 5)), rel=1e-6)


def test_attached_folds_select_the_preprocessing():
    result = nirs4all.run([{"_or_": [StandardScaler(), MinMaxScaler()]}, {"model": Ridge()}], dataset(FOLDS), **QUIET)
    assert result.cv_best_score == pytest.approx(min(rmsecv(make_pipeline(scaler, Ridge()), FOLDS) for scaler in (StandardScaler(), MinMaxScaler())), rel=1e-5)


def test_one_attached_fold_is_a_holdout():
    train, validation = FOLDS[0]
    result = nirs4all.run([{"model": PLSRegression(3)}], dataset([FOLDS[0]], test=False), **QUIET)
    assert result.best_score == pytest.approx(rmsep(PLSRegression(3), train, validation), rel=1e-6)


def test_the_splitter_of_the_pipeline_wins_and_the_run_says_it():
    with pytest.warns(UserWarning, match="set_folds are not used: the splitter"):
        result = nirs4all.run([KFold(4), {"model": PLSRegression(3)}], dataset(FOLDS), **QUIET)
    assert result.cv_best_score == pytest.approx(rmsecv(PLSRegression(3), list(KFold(4).split(X[:40]))), rel=1e-6)


def test_unknown_sample_ids_are_refused():
    with pytest.raises(ValueError, match="set_folds contains 30 sample IDs not in dataset"):
        nirs4all.run([{"model": PLSRegression(3)}], dataset([(list(range(100, 130)), list(range(10)))]), **QUIET)


def test_folds_without_validation_rows_change_nothing():
    attached, plain = (nirs4all.run([{"model": PLSRegression(3)}], dataset(folds), **QUIET) for folds in ([(list(range(40)), [])], None))
    assert attached.best_score == plain.best_score
    assert np.isnan(attached.cv_best_score) and np.isnan(plain.cv_best_score)
