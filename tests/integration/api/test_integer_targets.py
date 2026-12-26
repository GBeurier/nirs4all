"""The model decides the task: a regressor learns integer targets as measured.

A dataset reads integer targets with few values as class labels. The labels are
numbered 0, 1, 2... and these numbers must never reach a regression.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset
from nirs4all_io.multimodal import TensorSource
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.operators.models.residual import ResidualModel

pytestmark = [pytest.mark.sklearn, pytest.mark.filterwarnings("ignore::nirs4all.pipeline.dagml.full_train.NoSplitEvaluationWarning")]

RNG = np.random.default_rng(3)
X = RNG.normal(size=(60, 6))
MOISTURE = np.round(30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 60)).astype(int)
PROTEIN = 2 * np.round(20 + 3 * X[:, 2]).astype(int)
GRADE = 5 + 2 * np.digitize(MOISTURE, [27, 33])
SITE = np.array(["a", "b"])[np.arange(60) % 2]
TRAIN, TEST = np.arange(48), np.arange(48, 60)


def _dataset(task: str | None = None, y: Any = MOISTURE) -> SpectroDataset:
    dataset = SpectroDataset("integers")
    for partition, rows in (("train", TRAIN), ("test", TEST)):
        dataset.add_samples(X[rows], {"partition": partition})
        dataset.add_targets(y[rows])
    dataset.add_metadata(SITE[:, None], headers=["site"])
    if task is not None:
        dataset.set_task_type(task)
    return dataset


def _rows(pipeline: list[Any], data: Any, workspace: Path, **options: Any) -> dict[tuple[Any, ...], dict[str, Any]]:
    with nirs4all.run(pipeline, data, workspace_path=workspace, save_charts=False, verbose=0, random_state=0, **options) as result:
        return {(row["model_name"], row["partition"], str(row["fold_id"]), row.get("branch_id")): row
                for row in result.predictions.filter_predictions(load_arrays=True)}


def _pair(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(row["y_true"], dtype=float).squeeze(), np.asarray(row["y_pred"], dtype=float).squeeze()


class _OwnRegressor(BaseEstimator, RegressorMixin):
    """The bases in the usual order before scikit-learn 1.7, which hides the tag of the mixin."""

    model = Ridge

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any:
        self.fitted_ = self.model().fit(X, np.ravel(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.fitted_.predict(X)


class _OwnClassifier(BaseEstimator, ClassifierMixin):
    model = LogisticRegression
    fit, predict = _OwnRegressor.fit, _OwnRegressor.predict


REFERENCES = {
    "own regressor": (lambda: [_OwnRegressor()], lambda: Ridge(), MOISTURE),
    "ridge": (lambda: [Ridge()], lambda: Ridge(), MOISTURE),
    "scaled target": (lambda: [{"y_processing": MinMaxScaler()}, SVR()], None, MOISTURE),
    "class by path": (lambda: [{"model": "sklearn.svm.SVR"}], lambda: SVR(), MOISTURE),
    "preprocessing": (lambda: [StandardScaler(), Ridge()], lambda: make_pipeline(StandardScaler(), Ridge()), MOISTURE),
    "two targets": (lambda: [PLSRegression(2)], lambda: PLSRegression(2), np.column_stack([MOISTURE, PROTEIN])),
    "a column of 0 and 1 for each class": (lambda: [PLSRegression(2)], lambda: PLSRegression(2), np.eye(3, dtype=int)[np.digitize(MOISTURE, [28, 31])]),
    "two values": (lambda: [Ridge()], lambda: Ridge(), np.where(MOISTURE > 30, 7, 3)),
    "two decimals": (lambda: [Ridge()], lambda: Ridge(), np.where(MOISTURE > 30, 0.8, 0.2)),
}


@pytest.mark.parametrize("case", REFERENCES)
def test_folds_final_model_and_archive_match_direct_fits_on_the_measured_values(case: str, tmp_path: Path) -> None:
    steps, estimator, y = REFERENCES[case]

    def fit_predict(train: Any, rows: Any) -> np.ndarray:
        if estimator is None:
            low, high = y[train].min(), y[train].max()
            return SVR().fit(X[train], (y[train] - low) / (high - low)).predict(X[rows]) * (high - low) + low
        return np.asarray(estimator().fit(X[train], y[train]).predict(X[rows])).squeeze()

    with nirs4all.run([KFold(3), *steps()], _dataset(y=y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        validation = {str(row["fold_id"]): row for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}
        errors = []
        for fold, (train, held) in enumerate(KFold(3).split(TRAIN)):
            truth, predicted = _pair(validation[str(fold)])
            expected = fit_predict(train, held)
            np.testing.assert_array_equal(truth, y[held])
            np.testing.assert_allclose(predicted, expected, rtol=1e-4)
            errors.append(y[held] - expected)
            assert validation[str(fold)]["metric"] == "rmse"
        assert result.cv_best_score == pytest.approx(np.mean(np.sqrt(np.mean(np.square(np.concatenate(errors)), axis=0))), rel=1e-4)
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.squeeze(nirs4all.predict(archive, X[TEST]).y_pred), fit_predict(TRAIN, TEST), rtol=1e-4)


def _multimodal(task: str | None) -> MultimodalDataset:
    ids = [f"s{row}" for row in range(60)]
    # A test value without any training row would be an unknown class.
    known = set(MOISTURE[TRAIN])
    y = np.array([value if value in known else MOISTURE[0] for value in MOISTURE])
    return MultimodalDataset(
        {"nir": TensorSource(X[:, :3].astype(float), ids, representation_id="signal_1d", axis_units={"wavelength": "nm"}, axis_coordinates={"wavelength": np.arange(3.0)}),
         "lab": TensorSource(X[:, 3:].astype(float), ids, representation_id="tabular_numeric", feature_names=["p", "q", "r"])},
        sample_ids=ids, y=y, partitions=["train"] * 48 + ["test"] * 12, name="cohort", task_type=task,
    )


def _late_fusion() -> list[Any]:
    return [KFold(3), {"branch": {"by_source": True, "steps": [Ridge()]}}, {"merge": "predictions"}, Ridge()]


ROUTES: dict[str, tuple[Any, Any, dict[str, Any]]] = {
    "no splitter": (lambda: [Ridge()], _dataset, {}),
    "stratified folds": (lambda: [StratifiedKFold(3, shuffle=True, random_state=1), Ridge()], lambda task: _dataset(task, GRADE), {}),
    "tuned model": (lambda: [KFold(3), {"model": Ridge(), "finetune_params": {"n_trials": 3, "model_params": {"alpha": [0.1, 1.0, 50.0]}}}], _dataset, {}),
    "choice of regressors": (lambda: [KFold(3), {"model": {"_or_": [Ridge(), SVR()]}}], _dataset, {}),
    "stack": (lambda: [KFold(3), {"branch": [[Ridge()], [PLSRegression(2)]]}, {"merge": "predictions"}, Ridge()], _dataset, {}),
    "meta-model": (lambda: [KFold(3), Ridge(), PLSRegression(2), MetaModel(model=Ridge())], _dataset, {}),
    "residual model": (lambda: [KFold(3), ResidualModel(base=Ridge(), learner=RandomForestRegressor(5, random_state=0))], _dataset, {}),
    "metadata branches": (lambda: [KFold(3), {"branch": {"by_metadata": "site", "steps": [Ridge()]}}, {"merge": "concat"}], _dataset, {}),
    "outlier filter": (lambda: [{"exclude": roles.YOutlierFilter(method="iqr", threshold=0.7)}, KFold(3), Ridge()], _dataset, {}),
    "fused sources": (lambda: [KFold(3), {"model": MultimodalRegressor({"nir": StandardScaler(), "lab": StandardScaler()}, Ridge())}], _multimodal, {}),
    "late fusion": (_late_fusion, _multimodal, {}),
}


@pytest.mark.parametrize("route", ROUTES)
def test_every_route_gives_the_results_of_the_declared_regression(route: str, tmp_path: Path) -> None:
    steps, data, options = ROUTES[route]
    inferred = _rows(steps(), data(None), tmp_path / "inferred", **options)
    declared = _rows(steps(), data("regression"), tmp_path / "declared", **options)
    assert inferred.keys() == declared.keys()
    for key, row in inferred.items():
        truth, predicted = _pair(row)
        assert row["metric"] == "rmse"
        assert row["partition"] == "train" or truth.min() >= 5
        for actual, expected in zip((truth, predicted), _pair(declared[key]), strict=True):
            np.testing.assert_array_equal(actual, expected)


class _PLSDA(ClassifierMixin, PLSRegression):
    """The class of the largest response of a PLS on the indicator matrix."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any:
        self.classes_, codes = np.unique(y, return_inverse=True)
        return super().fit(X, np.eye(len(self.classes_))[codes])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(super().predict(X), axis=1)]


@pytest.mark.parametrize("labels", [["low", "mid", "high"], [5, 8, 11]], ids=["text", "numbers"])
def test_a_classifier_built_on_a_regressor_stays_a_classifier(labels: list[Any], tmp_path: Path) -> None:
    y = np.array(labels)[np.digitize(MOISTURE, [27, 33])]
    predicted = np.empty_like(y[TRAIN])
    for train, validation in KFold(3).split(X[TRAIN]):
        predicted[validation] = _PLSDA(3).fit(X[TRAIN][train], y[TRAIN][train]).predict(X[TRAIN][validation])
    with nirs4all.run([KFold(3), _PLSDA(3)], _dataset(y=y), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        row = next(row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] == "avg")
        assert row["val_score"] == pytest.approx(balanced_accuracy_score(y[TRAIN], predicted))


@pytest.mark.parametrize("labels", [["low", "mid", "high"], [5, 8, 11]], ids=["text", "numbers"])
def test_an_archive_of_an_own_classifier_predicts_the_labels(labels: list[Any], tmp_path: Path) -> None:
    y = np.array(labels)[np.digitize(MOISTURE, [27, 33])]
    with nirs4all.run([KFold(3), _OwnClassifier()], _dataset(y=y), workspace_path=tmp_path / "run", save_charts=False, verbose=0) as result:
        predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), X[TEST]).y_pred
    np.testing.assert_array_equal(np.ravel(predicted), LogisticRegression().fit(X[TRAIN], y[TRAIN]).predict(X[TEST]))


def test_durable_tuning_scores_the_measured_values(tmp_path: Path) -> None:
    def tune(task: str | None) -> Any:
        return nirs4all.run(
            [KFold(3), {"model": MultimodalRegressor({"nir": StandardScaler(), "lab": StandardScaler()}, Ridge())}], _multimodal(task),
            tuning={"engine": "n4m", "sampler": "random", "seed": 3, "n_trials": 3, "space": {"model__alpha": [0.1, 1.0, 50.0]},
                    "storage": (tmp_path / f"study-{task}").as_uri(), "study_name": "integers"},
            workspace_path=tmp_path / f"workspace-{task}", save_charts=False, verbose=0, random_state=0,
        )

    y = np.ravel(_multimodal(None).y)
    alphas = {}
    for alpha in (0.1, 1.0, 50.0):
        errors = [y[held] - make_pipeline(StandardScaler(), Ridge(alpha)).fit(X[train], y[train]).predict(X[held]) for train, held in KFold(3).split(TRAIN)]
        alphas[alpha] = np.mean([np.sqrt(np.mean(np.square(fold))) for fold in errors])
    with tune(None) as inferred, tune("regression") as declared:
        assert inferred.tuning_best_params == declared.tuning_best_params
        assert inferred.tuning_best_value == declared.tuning_best_value
        chosen, = inferred.tuning_best_params.values()
        assert alphas[chosen] == min(alphas.values())
        assert inferred.tuning_best_value == pytest.approx(alphas[chosen], rel=1e-3)


@pytest.mark.parametrize("mode", ["full", "transfer"])
def test_retraining_learns_the_measured_values(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "retrained"))
    with nirs4all.run([StandardScaler(), Ridge()], _dataset(), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    options = {"plugin": "nirs4all-python-library"} if mode == "transfer" else {}
    with nirs4all.retrain(archive, _dataset(y=PROTEIN), mode=mode, verbose=0, **options) as retrained:
        row, = retrained.predictions.filter_predictions(partition="test", load_arrays=True)
    truth, predicted = _pair(row)
    np.testing.assert_array_equal(truth, PROTEIN[TEST])
    np.testing.assert_allclose(predicted, make_pipeline(StandardScaler(), Ridge()).fit(X[TRAIN], PROTEIN[TRAIN]).predict(X[TEST]), rtol=1e-4)


def test_one_loaded_dataset_serves_a_regressor_and_then_a_classifier(tmp_path: Path) -> None:
    files = {}
    for name, rows in (("train", TRAIN), ("test", TEST)):
        files[f"{name}_x"], files[f"{name}_y"] = str(tmp_path / f"X{name}.csv"), str(tmp_path / f"Y{name}.csv")
        np.savetxt(files[f"{name}_x"], X[rows], delimiter=";", header=";".join(map(str, range(1000, 1006))), comments="")
        np.savetxt(files[f"{name}_y"], GRADE[rows], delimiter=";", header="grade", comments="", fmt="%d")
    configs = DatasetConfigs(files)
    regression = next(row for key, row in _rows([KFold(3), Ridge()], configs, tmp_path / "ridge").items() if key[1] == "test")
    np.testing.assert_array_equal(_pair(regression)[0], GRADE[TEST])
    with nirs4all.run([KFold(3), LogisticRegression()], configs, workspace_path=tmp_path / "logistic", save_charts=False, verbose=0) as result:
        assert {row["metric"] for row in result.predictions.filter_predictions()} == {"balanced_accuracy"}
        archive = result.export(tmp_path / "model.n4a")
    predicted = np.ravel(nirs4all.predict(archive, X[TEST]).y_pred)
    np.testing.assert_array_equal(predicted, LogisticRegression().fit(X[TRAIN], GRADE[TRAIN]).predict(X[TEST]))


def test_a_run_leaves_the_dataset_of_the_caller_as_it_was(tmp_path: Path) -> None:
    dataset = _dataset()
    task, targets = dataset.task_type, dataset.y({}).copy()
    _rows([KFold(3), Ridge()], dataset, tmp_path / "workspace")
    assert dataset.task_type == task
    np.testing.assert_array_equal(dataset.y({}), targets)


def test_missing_integer_targets_are_left_out_and_predicted(tmp_path: Path) -> None:
    y = MOISTURE.astype(float)
    y[[4, 17]] = np.nan
    measured = np.setdiff1d(TRAIN, [4, 17])
    with nirs4all.run([Ridge()], _dataset(y=y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), Ridge().fit(X[measured], y[measured]).predict(X[TEST]), rtol=1e-4)


@pytest.mark.parametrize("names", [[0, 1], [28, 40], ["no", "yes"]])
def test_a_choice_between_a_regressor_and_a_classifier_of_two_classes(names: list[Any], tmp_path: Path) -> None:
    """The regressor learns 0 and 1 and predicts the nearest class, also for an output below -0.5 or above 1.5."""
    codes = np.arange(120) % 2
    noise = np.random.default_rng(7)
    x = np.hstack([np.eye(2, 8)[codes] * 1.3 + noise.normal(size=(120, 8)), noise.normal(size=(120, 40))]).astype(np.float32)
    dataset = SpectroDataset("classes")
    for partition, rows in (("train", slice(0, 80)), ("test", slice(80, 120))):
        dataset.add_samples(x[rows], {"partition": partition})
        dataset.add_targets(np.array(names)[codes[rows]])
    models = {"PLSRegression": PLSRegression(3), "LogisticRegression": LogisticRegression(max_iter=1000)}
    splitter = StratifiedKFold(4, shuffle=True, random_state=1)

    def values(name: str, fit: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.ravel(models[name].fit(x[fit], codes[fit]).predict(x[rows]))

    held_out = {name: np.zeros(80) for name in models}
    for name in models:
        for fit, rows in splitter.split(x[:80], codes[:80]):
            held_out[name][rows] = values(name, fit, rows)
    assert np.rint(held_out["PLSRegression"]).min() < 0 or np.rint(held_out["PLSRegression"]).max() > 1
    expected = {name: balanced_accuracy_score(codes[:80], own > 0.5) for name, own in held_out.items()}

    with nirs4all.run([splitter, {"model": {"_or_": list(models.values())}}], dataset, workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0, random_state=0) as result:
        scores = {row["model_name"]: row["val_score"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=False)}
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        predicted = np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), x[80:]).y_pred)
    assert scores == pytest.approx(expected)
    assert expected[final["model_name"]] == max(expected.values())
    classes = (values(final["model_name"], np.arange(80), np.arange(80, 120)) > 0.5).astype(int)
    np.testing.assert_array_equal(_pair(final)[1], classes)
    np.testing.assert_array_equal(predicted, np.array(names)[classes])


@pytest.mark.parametrize("names", [[0, 1], ["no", "yes"]])
@pytest.mark.parametrize("scaler", [MinMaxScaler, StandardScaler])
def test_a_classifier_of_two_classes_behind_a_scaled_target(scaler: type, names: list[Any], tmp_path: Path) -> None:
    """The scaler turns 0 and 1 into two other numbers. The probabilities still belong to the two classes."""
    level = X[:, 0] + np.sin(4 * X[:, 1])
    codes = (level > np.median(level[TRAIN])).astype(int)  # As many of each class in every training fold, for whole scaled numbers.
    splitter, model = StratifiedKFold(3, shuffle=True, random_state=1), LogisticRegression()
    folds = [model.fit(X[fit], codes[fit]).predict_proba(X[TEST]) for fit, _ in splitter.split(X[TRAIN], codes[TRAIN])]
    final = model.fit(X[TRAIN], codes[TRAIN]).predict_proba(X[TEST])
    project = tmp_path / "workspace"
    with nirs4all.run([splitter, {"y_processing": scaler()}, model], _dataset(y=np.array(names)[codes]), workspace_path=project,
                      save_charts=False, verbose=0) as result:
        rows = {str(row["fold_id"]): row for row in result.predictions.filter_predictions(partition="test", load_arrays=True)}
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.reshape(rows["final"]["y_proba"], (-1, 2)), final, atol=1e-5)
    assert rows["avg"]["test_score"] == pytest.approx(balanced_accuracy_score(codes[TEST], np.mean(folds, axis=0).argmax(axis=1)))
    labels = np.array(names)[final.argmax(axis=1)]
    np.testing.assert_array_equal(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), labels)
    reopened = nirs4all.predict(chain_id=rows["final"]["chain_id"], data=X[TEST], workspace_path=project, trust_host_state=True)
    np.testing.assert_array_equal(np.ravel(reopened.y_pred), labels)


def test_a_choice_between_a_regressor_and_a_classifier_of_more_classes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(nirs4all.pipeline.dagml.rt.RtError, match="cannot mix classification and regression.*PLSDA of n4m.roles"):
        _rows([KFold(3), {"model": {"_or_": [Ridge(), LogisticRegression()]}}], _dataset(), tmp_path / "workspace")


def test_a_regressor_on_several_targets_that_are_already_0_1_2() -> None:
    """The dataset reads such columns as classes with the same numbers."""
    y = np.stack([np.digitize(X[:, 0], [-0.5, 0.5]), np.digitize(X[:, 1], [-0.5, 0.5])], axis=1)
    folds = [Ridge().fit(X[train], y[train]).predict(X[validation]) - y[validation] for train, validation in KFold(3).split(X)]
    expected = np.sqrt(np.mean(np.concatenate(folds) ** 2, axis=0)).mean()
    result = nirs4all.run([KFold(3), Ridge()], (X, y), verbose=0, save_artifacts=False, save_charts=False)
    assert result.cv_best_score == pytest.approx(expected, rel=1e-5)


def test_a_choice_written_in_the_params_of_a_model_learns_the_measured_values(tmp_path: Path) -> None:
    model = {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": {"_range_": [2, 4]}}}
    steps = [KFold(3), {"_chain_": [StandardScaler(), StandardScaler()]}, {"model": model}]
    errors = []
    for k in (2, 3, 4):
        folds = [np.ravel(make_pipeline(StandardScaler(), PLSRegression(k)).fit(X[train], MOISTURE[train]).predict(X[validation])) - MOISTURE[validation]
                 for train, validation in KFold(3).split(X)]
        errors.append(np.sqrt(np.mean(np.concatenate(folds) ** 2)))
    result = nirs4all.run(steps, (X, MOISTURE), verbose=0, save_charts=False, workspace_path=tmp_path / "w")
    assert result.cv_best_score == pytest.approx(min(errors), rel=1e-5)


@pytest.mark.parametrize("first", [pytest.param(MOISTURE, id="numbers and text"), pytest.param(np.where(SITE == "a", "dry", "wet"), id="two texts")])
def test_a_regressor_learns_whole_numbers_beside_a_text_target(tmp_path: Path, first: np.ndarray) -> None:
    """The text column has the numbers of its labels, and the measured column keeps its values."""
    grade = np.array(["low", "mid", "high"])[(GRADE - 5) // 2]
    data = DatasetConfigs({"train_x": X, "train_y": pd.DataFrame({"first": first, "grade": grade})})
    numbers = np.column_stack([column if column.dtype.kind == "i" else pd.factorize(column, sort=True)[0] for column in (first, grade)]).astype(float)
    expected = np.empty_like(numbers)
    for train, validation in KFold(3).split(X):
        expected[validation] = Ridge().fit(X[train], numbers[train]).predict(X[validation])
    rows = _rows([KFold(3), Ridge()], data, tmp_path)
    truth, predicted = _pair(next(row for (_, partition, fold, _), row in rows.items() if (partition, fold) == ("val", "avg")))
    np.testing.assert_allclose(truth, numbers)
    np.testing.assert_allclose(predicted, expected, atol=1e-4)


def test_a_classifier_keeps_whole_numbers_beside_a_text_target_as_classes(tmp_path: Path) -> None:
    grade = np.array(["low", "mid", "high"])[(GRADE - 5) // 2]
    data = DatasetConfigs({"train_x": X, "train_y": pd.DataFrame({"moisture": MOISTURE, "grade": grade})})
    columns, model = (MOISTURE, pd.factorize(grade, sort=True)[0]), MultiOutputClassifier(KNeighborsClassifier(3))
    y, held_out = np.column_stack(columns), np.empty((len(X), 2))
    for train, validation in KFold(3).split(X):
        held_out[validation] = clone(model).fit(X[train], y[train]).predict(X[validation])
    with nirs4all.run([KFold(3), model], data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.mean([balanced_accuracy_score(y[:, column], held_out[:, column]) for column in (0, 1)]))


@pytest.mark.parametrize("bounds", [[30], [27, 33]], ids=["two classes", "three classes"])
def test_a_row_of_a_classifier_gives_all_its_scores(bounds: list[int], tmp_path: Path) -> None:
    y = np.array(["low", "mid", "high"])[np.digitize(MOISTURE, bounds)]
    with nirs4all.run([KFold(3), LogisticRegression()], _dataset(y=y), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        row = result.top(1)[0]
        scores = row.eval_score()
    assert scores["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(np.ravel(row["y_true"]), np.ravel(row["y_pred"])))
    assert ("f1_macro" in scores) == (len(bounds) == 2)


@pytest.mark.parametrize(("model", "params", "metric"), [
    (PLSRegression(), {"n_components": [1, 2, 3]}, "rmse"),
    (RandomForestClassifier(5, random_state=0), {"max_depth": [1, 2, 3]}, "balanced_accuracy"),
])
def test_finetune_ranks_the_trials_by_the_task_of_the_model(model: Any, params: dict[str, Any], metric: str, tmp_path: Path) -> None:
    """The numbers 0 to 4 are measured values for a regressor, although they can be class numbers."""
    pipeline = [KFold(3), {"model": model, "finetune_params": {"n_trials": 3, "sampler": "grid", "model_params": params}}]
    trials = []
    for search in ({}, {"metric": metric}):
        pipeline[1]["finetune_params"].update(search)
        with nirs4all.run(pipeline, (X, PROTEIN // 6 - 4), workspace_path=tmp_path / str(len(search)), save_charts=False, verbose=0, random_state=0) as result:
            trials.append([trial.value for found in result.tuning_results for trial in found.trials])
    assert trials[0] == trials[1]
