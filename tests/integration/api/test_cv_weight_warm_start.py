"""The final model starts from the weights of a fold. scikit-learn alone, on the same rows, gives the expected numbers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, SGDClassifier, SGDRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import numbers

RNG = np.random.default_rng(41)
X = RNG.normal(scale=0.5, size=(30, 3))
Y = 3 * X[:, 0] - 2 * X[:, 1] + 0.7 * X[:, 2] + 0.25
NEW = RNG.normal(scale=0.5, size=(6, 3))
SPLIT = KFold(3, shuffle=True, random_state=31)
TRAIN = [train for train, _ in SPLIT.split(X)]


def _model(**params: Any) -> SGDRegressor:
    return SGDRegressor(**{"alpha": 0.01, "learning_rate": "constant", "eta0": 0.01, "random_state": 19, "shuffle": False, "max_iter": 2, "tol": None, **params})


def _start(fold: str = "fold1", **params: Any) -> dict[str, Any]:
    return {"warm_start": True, "warm_start_fold": fold, **params}


def _run(steps: list[Any], tmp_path: Path, y: np.ndarray = Y, **options: Any) -> Any:
    return nirs4all.run(steps, (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0, random_state=19, **options)


def _predicted(result: Any, tmp_path: Path) -> np.ndarray:
    return numbers(nirs4all.predict(result.export(tmp_path / "model.n4a"), NEW, verbose=0).predicted)


@pytest.mark.parametrize("schedule", ["constant", "invscaling"])
@pytest.mark.parametrize("fold", [0, 1, 2])
def test_the_final_fit_starts_from_the_weights_of_the_named_fold(tmp_path: Path, fold: int, schedule: str) -> None:
    model = _model(learning_rate=schedule)
    with _run([SPLIT, {"model": model, "refit_params": _start(f"fold{fold}", max_iter=3)}], tmp_path) as result:
        numbers, score = _predicted(result, tmp_path), result.best.score()
    source = clone(model).fit(X[TRAIN[fold]], Y[TRAIN[fold]])
    final = clone(model).set_params(max_iter=3)
    expected = clone(final).fit(X, Y, coef_init=source.coef_, intercept_init=source.intercept_).predict(NEW)
    np.testing.assert_allclose(numbers, expected, rtol=1e-12)
    assert not np.allclose(numbers, clone(final).fit(X, Y).predict(NEW), rtol=1e-3)
    # Every fold starts from nothing.
    errors = [clone(model).fit(X[train], Y[train]).predict(X[held]) - Y[held] for train, held in SPLIT.split(X)]
    assert score == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-9)


def test_the_steps_before_the_model_learn_from_every_row(tmp_path: Path) -> None:
    steps = [StandardScaler(), {"y_processing": StandardScaler()}, SPLIT, {"model": _model(), "refit_params": _start()}]
    with _run(steps, tmp_path) as result:
        numbers = _predicted(result, tmp_path)
    rows = TRAIN[1]
    x, y = StandardScaler().fit(X[rows]), StandardScaler().fit(Y[rows, None])
    source = _model().fit(x.transform(X[rows]), y.transform(Y[rows, None])[:, 0])
    x, y = StandardScaler().fit(X), StandardScaler().fit(Y[:, None])
    final = _model().fit(x.transform(X), y.transform(Y[:, None])[:, 0], coef_init=source.coef_, intercept_init=source.intercept_)
    np.testing.assert_allclose(numbers, y.inverse_transform(final.predict(x.transform(NEW))[:, None])[:, 0], rtol=1e-10)


def test_each_variant_starts_from_its_own_fold(tmp_path: Path) -> None:
    alphas = [0.01, 2.0]
    with _run([SPLIT, {"alpha": {"_or_": alphas}, "model": _model(), "refit_params": _start()}], tmp_path, refit={"top_k": 2}) as result:
        found = {model.params["alpha"]: model.predict(NEW).predicted for model in result.models.filter(refitted=True)}
        best = _predicted(result, tmp_path)
    expected = {}
    for alpha in alphas:
        source = _model(alpha=alpha).fit(X[TRAIN[1]], Y[TRAIN[1]])
        expected[alpha] = _model(alpha=alpha).fit(X, Y, coef_init=source.coef_, intercept_init=source.intercept_).predict(NEW)
    np.testing.assert_allclose(best, expected[0.01], rtol=1e-12)
    assert found.keys() == expected.keys()
    for alpha, values in found.items():
        np.testing.assert_allclose(values, expected[alpha], rtol=1e-12)


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
def test_a_perceptron_and_a_classifier_continue(tmp_path: Path) -> None:
    network = MLPRegressor(hidden_layer_sizes=(4,), solver="sgd", learning_rate_init=0.01, max_iter=20, random_state=3, batch_size=30, shuffle=False, tol=0.0)
    with _run([SPLIT, {"model": network, "refit_params": _start(max_iter=5)}], tmp_path / "a") as result:
        numbers = _predicted(result, tmp_path / "a")
    final = clone(network).set_params(warm_start=True).fit(X[TRAIN[1]], Y[TRAIN[1]]).set_params(max_iter=5).fit(X, Y)
    np.testing.assert_allclose(numbers, final.predict(NEW), rtol=1e-9)

    classes = np.where(Y > 0.25, 1, 0)
    model = SGDClassifier(loss="log_loss", random_state=19, shuffle=False, max_iter=2, tol=None)
    with _run([SPLIT, {"model": model, "refit_params": _start("fold2")}], tmp_path / "b", classes) as result:
        labels = _predicted(result, tmp_path / "b")
    source = clone(model).fit(X[TRAIN[2]], classes[TRAIN[2]])
    final = clone(model).fit(X, classes, coef_init=source.coef_, intercept_init=source.intercept_)
    np.testing.assert_array_equal(labels.astype(int), final.predict(NEW))


@pytest.mark.parametrize(("model", "params", "extra", "message"), [
    (_model(), {"warm_start": True}, {}, "name it, as in"),
    (_model(), _start("best"), {}, "there is no fold `best`; the folds are fold0, fold1, fold2"),
    (_model(), _start("last"), {}, "there is no fold `last`"),
    (_model(), _start("fold_1"), {}, "there is no fold `fold_1`"),
    (_model(), _start("fold3"), {}, "there is no fold `fold3`"),
    (_model(), {"warm_start_fold": "fold1"}, {}, "needs `\"warm_start\": true`"),
    (_model(), {"warm_start": 1, "warm_start_fold": "fold1"}, {}, "`warm_start` is true or false"),
    (_model(), {"warm_start": "true", "warm_start_fold": "fold1"}, {}, "`warm_start` is true or false"),
    (Ridge(), _start(), {}, "For this model, remove `warm_start`"),
    (PLSRegression(2), _start(), {}, "For this model, remove `warm_start`"),
    (_model(), _start(), {"finetune_params": {"n_trials": 2, "sampler": "grid", "model_params": {"alpha": [0.01, 0.2]}}}, "write `tuning`"),
], ids=["no-fold", "best", "last", "underscore", "too-high", "fold-alone", "number", "text", "ridge", "pls", "finetune"])
def test_a_request_without_a_sound_start_is_refused_before_any_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: Any, params: dict[str, Any], extra: dict[str, Any], message: str,
) -> None:
    for cls in (SGDRegressor, Ridge, PLSRegression):
        monkeypatch.setattr(cls, "fit", lambda *args, **kwargs: pytest.fail("a refused recipe reached a fit"))
    with pytest.raises(Exception) as refusal:
        _run([SPLIT, {"model": model, "refit_params": params, **extra}], tmp_path)
    assert message in str(refusal.value)


def test_an_option_warm_start_of_the_model_starts_no_fit_from_another(tmp_path: Path) -> None:
    step = {"model": _model(), "train_params": {"warm_start": True}, "refit_params": {"warm_start": False}}
    with _run([SPLIT, step], tmp_path) as result:
        numbers, score = _predicted(result, tmp_path), result.best.score()
        assert joblib.load(result.export_model(tmp_path / "model.joblib")).warm_start is True
    np.testing.assert_allclose(numbers, _model().fit(X, Y).predict(NEW), rtol=1e-12)
    errors = [_model().fit(X[train], Y[train]).predict(X[held]) - Y[held] for train, held in SPLIT.split(X)]
    assert score == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-9)


def test_a_model_that_a_stack_reads_has_no_start(tmp_path: Path) -> None:
    base = {"model": _model(), "refit_params": _start()}
    with pytest.raises(Exception, match="the weights of a fold have seen rows that it must predict"):
        _run([SPLIT, {"branch": [[base], [Ridge()]]}, {"merge": "predictions"}, Ridge()], tmp_path)


def test_the_archive_predicts_in_a_new_process_without_a_fit(tmp_path: Path) -> None:
    with _run([SPLIT, {"model": _model(), "refit_params": _start()}], tmp_path) as result:
        expected = _predicted(result, tmp_path)
    np.save(tmp_path / "new.npy", NEW)
    code = """
import sys
import numpy as np
import nirs4all
from sklearn.linear_model import SGDRegressor
SGDRegressor.fit = lambda *args, **kwargs: sys.exit("a prediction made a fit")
folder = sys.argv[1]
np.save(folder + "/out.npy", nirs4all.predict(folder + "/model.n4a", np.load(folder + "/new.npy"), verbose=0).predicted)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=100)
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
