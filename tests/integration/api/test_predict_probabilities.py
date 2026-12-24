"""Class probabilities of an exported classifier on new rows, against direct fits."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.sklearn import NIRSPipelineClassifier

FOLDS = StratifiedKFold(3)


@pytest.fixture(scope="module")
def spectra() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    codes = np.repeat([0, 1, 2], 20)
    x = (rng.normal(size=(60, 8)) + codes[:, None] * 0.8).astype(np.float32)
    new = (rng.normal(size=(9, 8)) + np.arange(9)[:, None] % 3 * 0.8).astype(np.float32)
    # The alphabetical order of the classes differs from their order in the data.
    return x, np.array(["wheat", "barley", "oat"])[codes], new


def exported(pipeline: list[Any], x: np.ndarray, y: np.ndarray, tmp_path: Path) -> Path:
    result = nirs4all.run(pipeline, (x, y), verbose=0, save_charts=False)
    path = tmp_path / "classifier.n4a"
    result.export(path)
    return path


def check(path: Path, new: np.ndarray, expected: np.ndarray, classes: np.ndarray, atol: float) -> None:
    result = nirs4all.predict(path, new, verbose=0)
    assert result.class_names == classes.tolist()
    np.testing.assert_allclose(result.y_proba, expected, rtol=0, atol=atol)
    np.testing.assert_array_equal(np.ravel(result.y_pred), classes[expected.argmax(axis=1)])

    wrapped = NIRSPipelineClassifier.from_bundle(path)
    np.testing.assert_array_equal(wrapped.classes_, classes)
    np.testing.assert_allclose(wrapped.predict_proba(new), expected, rtol=0, atol=atol)


@pytest.mark.parametrize("numeric", [False, True])
def test_scikit_learn_classifier(spectra: Any, tmp_path: Path, numeric: bool) -> None:
    x, y, new = spectra
    if numeric:
        y = np.unique(y, return_inverse=True)[1] * 10 + 7
    path = exported([StandardScaler(), FOLDS, {"model": LogisticRegression()}], x, y, tmp_path)
    direct = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
    check(path, new, direct.predict_proba(new), direct.classes_, 1e-6)


def test_methods_classifier(spectra: Any, tmp_path: Path) -> None:
    x, y, new = spectra
    classes, codes = np.unique(y, return_inverse=True)
    role = roles.method_class("models.classification.pls_logistic")
    path = exported([FOLDS, {"model": role(n_components=2)}], x, y, tmp_path)
    direct = role(n_components=2).fit(x.astype(float), codes)
    check(path, new, direct.predict_proba(new.astype(float)), classes, 1e-9)


@pytest.mark.parametrize("meta_input", ["labels", "probabilities"])
def test_stacked_classifier(spectra: Any, tmp_path: Path, meta_input: str) -> None:
    """The meta-model learns from out-of-fold base outputs, then reads refitted base models."""
    x, y, new = spectra
    classes, codes = np.unique(y, return_inverse=True)
    merge: Any = "predictions"
    if meta_input == "probabilities":
        merge = {"predictions": [{"branch": 0, "proba": True}, {"branch": 1, "proba": True}]}
    path = exported([
        FOLDS,
        {"branch": [[StandardScaler(), {"model": LogisticRegression()}], [{"model": LogisticRegression(C=0.1)}]]},
        {"merge": merge},
        {"model": LogisticRegression()},
    ], x, y, tmp_path)

    bases = [make_pipeline(StandardScaler(), LogisticRegression()), LogisticRegression(C=0.1)]
    method = "predict" if meta_input == "labels" else "predict_proba"
    folds = list(FOLDS.split(x, codes))
    oof = np.column_stack([cross_val_predict(base, x, codes, cv=folds, method=method) for base in bases])
    query = np.column_stack([getattr(base.fit(x, codes), method)(new) for base in bases])
    direct = LogisticRegression().fit(oof, codes)
    check(path, new, direct.predict_proba(query), classes, 1e-5)


def test_classifier_on_joined_sources(spectra: Any, tmp_path: Path) -> None:
    x, y, new = spectra
    dataset = SpectroDataset("sources")
    dataset.add_samples([x[:, :3], x[:, 3:]], {"partition": "train"})
    dataset.add_targets(y)
    result = nirs4all.run([
        FOLDS,
        {"branch": {"by_source": True, "steps": {"source_0": [StandardScaler()], "source_1": [MinMaxScaler()]}}},
        {"merge": "concat"},
        {"model": LogisticRegression()},
    ], dataset, verbose=0, save_charts=False)
    path = tmp_path / "classifier.n4a"
    result.export(path)

    direct = make_pipeline(
        ColumnTransformer([("first", StandardScaler(), slice(0, 3)), ("second", MinMaxScaler(), slice(3, None))]), LogisticRegression(),
    ).fit(x, y)
    check(path, new, direct.predict_proba(new), direct.classes_, 1e-5)


class _Scores(ClassifierMixin, BaseEstimator):
    """A logistic regression with a ``predict_proba`` that is not a distribution over ``classes_``."""

    def __init__(self, kind: str = "sum") -> None:
        self.kind = kind

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Scores":
        self.fitted_ = LogisticRegression().fit(X, y)
        if self.kind != "no classes_":
            self.classes_ = self.fitted_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.fitted_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        values = self.fitted_.predict_proba(X)
        return values[:, -1] if self.kind == "one column" else 3 * values


@pytest.mark.parametrize("last", [False, True], ids=["model", "last model of a stack"])
@pytest.mark.parametrize("kind", ["no classes_", "one column", "sum"])
def test_an_unusual_predict_proba_is_left_out(spectra: Any, tmp_path: Path, kind: str, last: bool) -> None:
    x, y, new = spectra
    folds = StratifiedKFold(3)
    steps: list[Any] = [folds, _Scores(kind)]
    if last:
        steps = [folds, {"branch": [[LogisticRegression()], [LogisticRegression(C=0.1)]]}, {"merge": "predictions"}, _Scores(kind)]
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        with nirs4all.run(steps, (x, y), verbose=0, save_charts=False, workspace_path=tmp_path / "run") as result:
            assert sum("probabilities of _Scores are left out" in str(item.message) for item in given) == 1
            score = result.cv_best_score
            predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), new)
    if not last:
        assert score == pytest.approx(balanced_accuracy_score(y, cross_val_predict(LogisticRegression(), x, y, cv=folds)))
        np.testing.assert_array_equal(np.ravel(predicted.y_pred), LogisticRegression().fit(x, y).predict(new))
    assert set(np.ravel(predicted.y_pred)) <= set(y)
    assert predicted.y_proba is None


@pytest.mark.parametrize("model", [LinearSVC(), Ridge()], ids=["no predict_proba", "regressor"])
def test_other_models_return_no_probabilities(spectra: Any, tmp_path: Path, model: Any) -> None:
    x, y, new = spectra
    target = y if isinstance(model, LinearSVC) else x[:, 0]
    result = nirs4all.predict(exported([KFold(3), {"model": model}], x, target, tmp_path), new, verbose=0)
    assert result.y_proba is None and result.class_names is None
    assert not [name for name in result.to_dataframe() if name.startswith("y_proba")]
