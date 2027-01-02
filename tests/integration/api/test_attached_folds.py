"""Folds attached with ``SpectroDataset.set_folds`` are the cross-validation of a recipe without a splitter."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines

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


def test_recipe_file_uses_the_folds_of_the_io_dataset(tmp_path):
    import nirs4all_io

    ids = [f"r{i}" for i in range(12)]
    folds = ["b"] * 3 + ["a"] * 3
    data = nirs4all_io.dataset({"spectra": X[:12]}, sample_ids=ids, y=Y[:12], fold_ids=folds * 2)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("steps:\n  - model: {class: 'n4m:models.regularized.ridge'}\n")
    result = nirs4all.run(recipe, data, **QUIET)
    folds = result.best.predictions("cv")
    held = [set(folds.sample_ids[folds.fold == name]) for name in dict.fromkeys(folds.fold)]
    assert sorted(map(sorted, held)) == [sorted(ids[:3] + ids[6:9]), sorted(ids[3:6] + ids[9:])]


def test_attached_folds_give_the_error_of_a_direct_fit():
    result = nirs4all.run([StandardScaler(), {"model": PLSRegression(3)}], dataset(FOLDS), **QUIET)
    model = make_pipeline(StandardScaler(), PLSRegression(3))
    assert result.best.score() == pytest.approx(rmsecv(model, FOLDS), rel=1e-6)
    assert result.best.score(partition="test") == pytest.approx(rmsep(model, range(40), range(40, 48)), rel=1e-6)
    for fold, (_, validation) in enumerate(FOLDS):
        row, = lines(result, fold=f"fold{fold}", partition="cv")
        assert list(row["positions"]) == validation


def test_attached_folds_select_the_components():
    result = nirs4all.run([{"model": PLSRegression(), "n_components": {"_range_": [1, 4]}}], dataset(FOLDS), **QUIET)
    assert result.best.score() == pytest.approx(min(rmsecv(PLSRegression(count), FOLDS) for count in range(1, 5)), rel=1e-6)


def test_attached_folds_select_the_preprocessing():
    result = nirs4all.run([{"_or_": [StandardScaler(), MinMaxScaler()]}, {"model": Ridge()}], dataset(FOLDS), **QUIET)
    assert result.best.score() == pytest.approx(min(rmsecv(make_pipeline(scaler, Ridge()), FOLDS) for scaler in (StandardScaler(), MinMaxScaler())), rel=1e-5)


def test_one_attached_fold_is_a_holdout():
    train, validation = FOLDS[0]
    result = nirs4all.run([{"model": PLSRegression(3)}], dataset([FOLDS[0]], test=False), **QUIET)
    assert result.best.score() == pytest.approx(rmsep(PLSRegression(3), train, validation), rel=1e-6)


def test_unknown_sample_ids_are_refused():
    with pytest.raises(ValueError, match="fold 0 .* 30 rows .* as 1[0-9][0-9]:"):
        nirs4all.run([{"model": PLSRegression(3)}], dataset([(list(range(100, 130)), list(range(10)))]), **QUIET)


