"""``predict`` with a result, a stored chain and an exported file. Each stack is computed again by hand."""

import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.svm import SVR

import nirs4all
from nirs4all.operators.models.meta import MetaModel

roles = pytest.importorskip("n4m.roles")

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 20)).cumsum(1).astype(np.float32)
OTHER = RNG.normal(size=(60, 7)).astype(np.float32)
Y = X[:, 5] * 0.4 + RNG.normal(size=60) * 0.2
CLASSES = (np.median(Y) < Y).astype(int)
TRAIN, NEW = slice(0, 48), slice(48, 60)
PLS, SVM, LOGISTIC, LDA = PLSRegression(2), SVR(C=5.0), LogisticRegression(), LinearDiscriminantAnalysis()


def _branches(*models):
    return {"branch": [[{"model": model}] for model in models]}


def _by_hand(bases, meta, target, *, sources=None, proba=False, original=False):
    """Fit the meta model on out-of-fold predictions, and each base model on all training rows."""

    def output(model, rows):
        return model.predict_proba(rows) if proba else np.reshape(model.predict(rows), (len(rows), -1))

    fitted, features = [], []
    for model, source in zip(bases, sources or [X] * len(bases), strict=True):
        train = source[TRAIN]
        folds = [(held, output(clone(model).fit(train[rows], target[TRAIN][rows]), train[held])) for rows, held in KFold(3).split(train)]
        out_of_fold = np.empty((48, folds[0][1].shape[1]))
        for held, values in folds:
            out_of_fold[held] = values
        fitted.append(out_of_fold)
        features.append(output(clone(model).fit(train, target[TRAIN]), source[NEW]))
    if original:
        fitted.append(X[TRAIN])
        features.append(X[NEW])
    return np.ravel(clone(meta).fit(np.hstack(fitted), target[TRAIN]).predict(np.hstack(features)))


BOTH_PROBA = {"merge": {"predictions": [{"branch": 0, "proba": True}, {"branch": 1, "proba": True}]}}
STACKS = {
    "sklearn": ([_branches(PLS, SVM), {"merge": "predictions"}, {"model": Ridge()}], Y, {}, [PLS, SVM], Ridge()),
    "n4m": ([_branches(roles.PLSRegression(n_components=2), roles.PLSRegression(n_components=4)), {"merge": "predictions"}, {"model": roles.Ridge()}], Y, {},
            [roles.PLSRegression(n_components=2), roles.PLSRegression(n_components=4)], roles.Ridge()),
    "mixed": ([_branches(roles.PLSRegression(n_components=2), SVM), {"merge": "predictions"}, {"model": Ridge()}], Y, {}, [roles.PLSRegression(n_components=2), SVM], Ridge()),
    "MetaModel": ([PLS, SVM, {"model": MetaModel(model=Ridge())}], Y, {}, [PLS, SVM], Ridge()),
    "original": ([_branches(PLS, SVM), {"merge": {"predictions": "all", "include_original": True}}, {"model": Ridge()}], Y, {"original": True}, [PLS, SVM], Ridge()),
    "classes": ([_branches(LOGISTIC, LDA), {"merge": "predictions"}, {"model": LOGISTIC}], CLASSES, {}, [LOGISTIC, LDA], LOGISTIC),
    "probabilities": ([_branches(LOGISTIC, LDA), BOTH_PROBA, {"model": LOGISTIC}], CLASSES, {"proba": True}, [LOGISTIC, LDA], LOGISTIC),
    "sources": ([{"branch": {"by_source": True, "steps": [{"model": PLS}]}}, {"merge": "predictions"}, {"model": Ridge()}], Y, {"sources": [X, OTHER]}, [PLS, PLS], Ridge()),
}


@pytest.mark.parametrize("name", STACKS)
def test_a_stack_predicts_from_every_place(tmp_path, name) -> None:
    steps, target, options, bases, meta = STACKS[name]
    data, new = ([X, OTHER], {"X": [X[NEW], OTHER[NEW]]}) if "sources" in options else (X, X[NEW])
    result = nirs4all.run([KFold(3), *steps], (data, target, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)

    predicted = np.ravel(nirs4all.predict(result, new).y_pred)
    np.testing.assert_allclose(predicted, _by_hand(bases, meta, target, **options), atol=1e-6)
    row = result.predictions.filter_predictions(partition="test", fold_id="final", model_name=result.best["model_name"], load_arrays=True)[-1]
    np.testing.assert_allclose(predicted, np.ravel(row["y_pred"]), atol=1e-12)
    np.testing.assert_array_equal(np.ravel(nirs4all.predict(result.export(tmp_path / "stack.n4a"), new).y_pred), predicted)
    chain = {"chain_id": result.best["chain_id"], "workspace_path": tmp_path / "workspace"}
    np.testing.assert_array_equal(np.ravel(nirs4all.predict(**chain, data=new, trust_host_state=True).y_pred), predicted)


def test_another_process_predicts_a_stored_stack(tmp_path) -> None:
    result = nirs4all.run([KFold(3), *STACKS["sklearn"][0]], (X, Y, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
    np.save(tmp_path / "new.npy", X[NEW])
    script = "import sys, numpy as np, nirs4all; folder, chain = sys.argv[1:]\n" \
             "found = nirs4all.predict(chain_id=chain, data=np.load(folder + '/new.npy'), workspace_path=folder + '/workspace', trust_host_state=True)\n" \
             "np.save(folder + '/found.npy', found.y_pred)"
    subprocess.run([sys.executable, "-c", script, str(tmp_path), result.best["chain_id"]], check=True, timeout=120)
    np.testing.assert_array_equal(np.load(tmp_path / "found.npy"), nirs4all.predict(result, X[NEW]).y_pred)


def test_a_result_is_its_best_model(tmp_path) -> None:
    result = nirs4all.run([[KFold(3), {"model": PLS}], [KFold(3), {"model": Ridge()}]], (X, Y, {"train": 48}), workspace_path=tmp_path, save_charts=False, verbose=0)
    predicted = nirs4all.predict(result, X[NEW])
    expected = nirs4all.predict(result.best, X[NEW])
    assert predicted.model_name == expected.model_name
    np.testing.assert_array_equal(predicted.y_pred, expected.y_pred)


def test_a_result_without_a_stored_model_is_refused(tmp_path) -> None:
    result = nirs4all.run([KFold(3), {"model": Ridge()}], (X, Y, {"train": 48}), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    with pytest.raises(ValueError, match="no retained workspace REFIT"):
        nirs4all.predict(result, X[NEW])


@pytest.mark.methods
def test_an_exported_native_stack_predicts(tmp_path) -> None:
    pytest.importorskip("nirs4all_core.methods")
    bases = [PLSRegression(2), PLSRegression(4)]
    data = {"X": X[TRAIN], "y": Y[TRAIN], "sample_ids": [f"s{index}" for index in range(48)]}
    new = {"X": X[NEW], "sample_ids": [f"n{index}" for index in range(12)]}
    result = nirs4all.run([KFold(3), _branches(*bases), {"merge": "predictions"}, {"model": Ridge()}], data, engine="native", save_charts=False, verbose=0)
    archive = result.export(tmp_path / "stack.n4a")

    predicted = nirs4all.predict(archive, new)
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _by_hand(bases, Ridge(), Y), atol=1e-10)
    np.testing.assert_array_equal(predicted.y_pred, nirs4all.predict(result, new).y_pred)
    assert predicted.metadata["sample_ids"] == new["sample_ids"]
    np.testing.assert_array_equal(nirs4all.load_session(archive).predict(new).y_pred, predicted.y_pred)
