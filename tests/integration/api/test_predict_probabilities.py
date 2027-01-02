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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.sklearn import NIRSPipelineClassifier
from tests._core_reads import lines, numbers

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
    result = nirs4all.predict(path, new)
    assert result.classes == list(map(str, classes))
    np.testing.assert_allclose(result.probabilities, expected, rtol=0, atol=atol)
    np.testing.assert_array_equal(np.ravel(numbers(result.predicted)), classes[expected.argmax(axis=1)])

    wrapped = NIRSPipelineClassifier.from_bundle(path)
    np.testing.assert_array_equal(wrapped.classes_, classes)
    np.testing.assert_array_equal(wrapped.predict(new), classes[expected.argmax(axis=1)])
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


@pytest.mark.parametrize("meta_input", ["default", "named"])
def test_stacked_classifier(spectra: Any, tmp_path: Path, meta_input: str) -> None:
    """The meta-model learns from out-of-fold base outputs, then reads refitted base models."""
    x, y, new = spectra
    classes, codes = np.unique(y, return_inverse=True)
    merge: Any = "predictions"
    if meta_input == "named":
        merge = {"predictions": [{"branch": 0, "proba": True}, {"branch": 1, "proba": True}]}
    path = exported([
        FOLDS,
        {"branch": [[StandardScaler(), {"model": LogisticRegression()}], [{"model": LogisticRegression(C=0.1)}]]},
        {"merge": merge},
        {"model": LogisticRegression()},
    ], x, y, tmp_path)

    bases = [make_pipeline(StandardScaler(), LogisticRegression()), LogisticRegression(C=0.1)]
    folds = list(FOLDS.split(x, codes))
    oof = np.column_stack([cross_val_predict(base, x, codes, cv=folds, method="predict_proba") for base in bases])
    query = np.column_stack([base.fit(x, codes).predict_proba(new) for base in bases])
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
    predicted = nirs4all.predict(path, {"X": [new[:, :3], new[:, 3:]]})
    assert predicted.classes == list(map(str, direct.classes_))
    np.testing.assert_array_equal(predicted.predicted, direct.predict(new).astype(str))
    np.testing.assert_allclose(predicted.probabilities, direct.predict_proba(new), rtol=0, atol=1e-5)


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
            score = result.best.score()
            predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), new)
    if not last:
        assert score == pytest.approx(balanced_accuracy_score(y, cross_val_predict(LogisticRegression(), x, y, cv=folds)))
        np.testing.assert_array_equal(np.ravel(numbers(predicted.predicted)), LogisticRegression().fit(x, y).predict(new))
    assert set(np.ravel(numbers(predicted.predicted))) <= set(y)
    assert predicted.probabilities is None


class _Some(KNeighborsClassifier):
    """The rows of ``predict_proba`` sum to 3 after a fit on ``rows`` rows, or without the row that starts with ``absent``.

    With ``size``, only the predictions of ``size`` rows are not valid. ``bad`` is a number of neighbors.
    """

    def __init__(self, rows: int = 0, absent: float | None = None, bad: int = 0, size: int = 0, n_neighbors: int = 3) -> None:
        super().__init__(n_neighbors=n_neighbors)
        self.rows, self.absent, self.bad, self.size = rows, absent, bad, size

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Some":
        self.valid_ = len(X) != self.rows and (self.absent is None or bool(np.isclose(X[:, 0], self.absent, atol=1e-5).any())) and self.n_neighbors != self.bad
        return super().fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return super().predict_proba(X) * (1 if self.valid_ or self.size not in (0, len(X)) else 3)


@pytest.fixture(scope="module")
def two_classes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(100, 6))
    y = (x[:, 0] + 0.8 * rng.normal(size=100) > 0).astype(int)
    return x[:60], y[:60], x[60:], y[60:]


@pytest.mark.parametrize(("invalid", "place"), [("", ""), ("first fold", "in fold 0"), ("last fold", "in fold 2"), ("final", "in the final model")])
def test_probabilities_that_only_some_models_give(two_classes: Any, tmp_path: Path, invalid: str, place: str) -> None:
    """Every stored average has its probabilities beside it, or it counts votes."""
    x, y, new, truth = two_classes
    model = {"": _Some(), "final": _Some(rows=60), "first fold": _Some(absent=float(x[0, 0])), "last fold": _Some(absent=float(x[59, 0]))}[invalid]
    folds = [KNeighborsClassifier(3).fit(x[train], y[train]) for train, _ in KFold(3).split(x)]
    mean = np.mean([fold.predict_proba(new) for fold in folds], axis=0)
    votes = np.mean([fold.predict(new) for fold in folds], axis=0) > 0.5
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        result = nirs4all.run([KFold(3), model], {"train_x": x, "train_y": y, "test_x": new, "test_y": truth}, verbose=0, save_charts=False, workspace_path=tmp_path)
    texts = [str(item.message) for item in given if "probabilities of _Some are left out" in str(item.message)]
    assert len(texts) == bool(invalid) and all(place in text and "sum to one" in text for text in texts)
    rows = {(row["fold"], row["partition"]): row for row in lines(result)}
    average = rows["average", "test"]
    without = {key for key, row in rows.items() if row["probabilities"] is None or not np.size(row["probabilities"])}
    if invalid.endswith("fold"):
        # A fold that gives some keeps them. A mean with the fold that gives none counts votes.
        bad = f"fold{place[-1]}"
        assert without == {key for key in rows if key[0] not in {"fold0", "fold1", "fold2", "refit"} - {bad}}
        np.testing.assert_array_equal(np.ravel(average["predicted"]), votes)
        assert average["score"] == pytest.approx(0.6416, abs=5e-5)
    else:
        assert without == ({("refit", "train"), ("refit", "test")} if invalid else set())
        np.testing.assert_allclose(average["probabilities"], mean, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.ravel(average["predicted"]), mean.argmax(axis=1))
        assert average["score"] == pytest.approx(0.6917, abs=5e-5)
    assert result.best.score(partition="test") == pytest.approx(balanced_accuracy_score(truth, KNeighborsClassifier(3).fit(x, y).predict(new)))
    predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), new)
    assert (predicted.probabilities is None) == (invalid == "final")


def test_a_model_without_folds_keeps_no_part_of_its_probabilities(two_classes: Any, tmp_path: Path) -> None:
    x, y, new, truth = two_classes
    with pytest.warns(UserWarning, match="probabilities of _Some are left out: in the final model"):
        result = nirs4all.run([_Some(rows=60, size=40)], {"train_x": x, "train_y": y, "test_x": new, "test_y": truth}, verbose=0, save_charts=False, workspace_path=tmp_path)
    assert result.best.score(partition="test") == pytest.approx(balanced_accuracy_score(truth, KNeighborsClassifier(3).fit(x, y).predict(new)))
    assert not any(np.size(row["probabilities"]) for row in lines(result, fold="refit") if row["probabilities"] is not None)


def test_another_value_of_a_choice_does_not_remove_the_probabilities(two_classes: Any, tmp_path: Path) -> None:
    x, y, _, _ = two_classes
    steps = [KFold(3), {"model": _Some(bad=1), "_grid_": {"n_neighbors": [7, 1]}}]
    with pytest.warns(UserWarning, match="probabilities of _Some are left out: in fold 0") as given:
        result = nirs4all.run(steps, (x, y), verbose=0, save_charts=False, workspace_path=tmp_path)
    assert sum("are left out" in str(item.message) for item in given) == 1
    (final,) = lines(result, fold="refit", partition="train")
    np.testing.assert_allclose(final["probabilities"], KNeighborsClassifier(7).fit(x, y).predict_proba(x), rtol=0, atol=1e-12)


@pytest.mark.parametrize("model", [LinearSVC(), Ridge()], ids=["no predict_proba", "regressor"])
def test_other_models_return_no_probabilities(spectra: Any, tmp_path: Path, model: Any) -> None:
    x, y, new = spectra
    target = y if isinstance(model, LinearSVC) else x[:, 0]
    result = nirs4all.predict(exported([KFold(3), {"model": model}], x, target, tmp_path), new)
    assert result.probabilities is None and result.classes == (list(map(str, np.unique(y))) if isinstance(model, LinearSVC) else None)
    assert not [name for name in result.table() if name.startswith("probability")]
