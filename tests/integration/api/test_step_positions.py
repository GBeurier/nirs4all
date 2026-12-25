"""What a step reads depends on its place in the recipe: exclusions after a transform, and steps after the last model."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, PowerTransformer, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.filters.base import SampleFilter
from nirs4all.pipeline.dagml.steps import settle_steps

LIMIT = 1.9
N_TRAIN = 48


class _PeakFilter(SampleFilter):
    """Remove the rows whose highest value is above the limit."""

    def __init__(self, limit: float = LIMIT) -> None:
        super().__init__()
        self.limit = limit

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(X.max(axis=1) <= self.limit)


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 6)) * np.linspace(0.6, 1.8, 6)
    y = X @ np.arange(1.0, 7.0) + rng.normal(size=60)
    y[::7] += 12.0
    return X, y


def _quality() -> Any:
    return roles.SpectralQualityFilter(max_value=LIMIT)


def _run(tmp_path: Path, data: tuple[np.ndarray, np.ndarray], steps: list[Any], **options: Any) -> Any:
    settings = {"save_charts": False, "verbose": 0, **options}
    return nirs4all.run([KFold(3), *steps], (*data, {"train": N_TRAIN}), workspace_path=tmp_path, **settings)


def _predictions(result: Any) -> np.ndarray:
    """The out-of-fold predictions, then the test predictions, in the order of the rows."""
    values = np.full(60, np.nan)
    for row in result.predictions.to_dicts():
        if (row["partition"] == "val" and row["fold_id"] in ("0", "1", "2")) or (row["partition"] == "test" and row["fold_id"] == "final"):
            values[row["sample_indices"]] = np.ravel(row["y_pred"])
    return values


def _reference(X: np.ndarray, y: np.ndarray, judged: str | None, model: Any = Ridge) -> np.ndarray:
    """Scikit-learn alone, in each fold: rows leave after the scaler, or before it if the original spectra are judged."""

    def predict(train: np.ndarray, query: np.ndarray) -> np.ndarray:
        scaler = StandardScaler().fit(X[train])
        rows = {"scaled": scaler.transform(X[train]), "original": X[train], None: np.zeros((len(train), 1))}[judged]
        kept = train[rows.max(axis=1) <= LIMIT]
        assert judged is None or 0 < len(kept) < len(train)
        if judged == "original":
            scaler = StandardScaler().fit(X[kept])
        return np.ravel(model().fit(scaler.transform(X[kept]), y[kept]).predict(scaler.transform(X[query])))

    pool = np.arange(N_TRAIN)
    out_of_fold = np.empty(N_TRAIN)
    for train, validation in KFold(3).split(pool):
        out_of_fold[validation] = predict(train, validation)
    return np.concatenate([out_of_fold, predict(pool, np.arange(N_TRAIN, len(X)))])


@pytest.mark.parametrize("step", [
    lambda: {"exclude": _quality()}, lambda: {"exclude": [_quality()]}, lambda: {"exclude": [_quality()], "mode": "all"},
    lambda: {"exclude": _quality(), "mode": "any"}, lambda: {"exclude": _quality(), "cascade_to_augmented": True},
], ids=["bare", "list", "list-all", "bare-any", "cascade"])
@pytest.mark.parametrize("native_model", [False, True])
def test_one_filter_judges_the_transformed_spectra_in_every_form(tmp_path: Path, data: Any, step: Any, native_model: bool) -> None:
    X, y = data
    model = roles.PLSRegression(n_components=3) if native_model else Ridge()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="exclude after")
        result = _run(tmp_path, data, [StandardScaler(), step(), {"model": model}])
    with result:
        actual = _predictions(result)
        expected = _reference(X, y, "scaled", (lambda: PLSRegression(3)) if native_model else Ridge)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
        assert np.abs(expected - _reference(X, y, "original")).max() > 1e-2
        result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(tmp_path / "model.n4a", X[N_TRAIN:]).y_pred), actual[N_TRAIN:], rtol=0, atol=1e-9)


@pytest.mark.parametrize("step", [
    lambda: {"exclude": _PeakFilter()}, lambda: {"exclude": [_PeakFilter()]}, lambda: {"exclude": [_quality(), _PeakFilter()]},
], ids=["python", "python-list", "several"])
def test_other_filters_judge_the_original_spectra_with_a_warning(tmp_path: Path, data: Any, step: Any) -> None:
    X, y = data
    with pytest.warns(UserWarning, match="exclude after StandardScaler judges the spectra before StandardScaler.*one n4m filter per exclude step"):
        result = _run(tmp_path, data, [StandardScaler(), step(), {"model": Ridge()}])
    with result:
        np.testing.assert_allclose(_predictions(result), _reference(X, y, "original"), rtol=0, atol=1e-4)


# RMSE out of fold and on the test rows, from scikit-learn alone in float64. nirs4all 1.10.0 gave these values to 5e-6.
SAME_AS_1_10: dict[str, tuple[Any, float, float]] = {
    "feature_augmentation": (lambda step: [{"feature_augmentation": [StandardScaler(), MaxAbsScaler()]}, step, {"model": Ridge()}], 4.756443021, 3.872192357),
    "concat_transform": (lambda step: [{"concat_transform": [StandardScaler(), MaxAbsScaler()]}, step, {"model": Ridge()}], 4.682522629, 3.809151451),
    "combined transforms": (lambda step: [{"_cartesian_": [{"_or_": [StandardScaler(), MaxAbsScaler()]}, {"_or_": [PCA(3), PCA(4)]}]}, step, {"model": Ridge()}], 9.560928709, 9.214085272),
    "finetune_params": (lambda step: [StandardScaler(), step, {"model": Ridge(), "finetune_params": {"n_trials": 2, "sampler": "grid", "eval_mode": "best", "model_params": {"alpha": [1.0, 5.0]}}}], 4.678986998, 4.266807943),
    "several sources": (lambda step: [StandardScaler(), step, {"model": Ridge()}], 4.678986998, 3.803374783),
}


@pytest.mark.parametrize("step", [lambda: {"exclude": [_quality()]}, lambda: {"exclude": _quality(), "mode": "any"}], ids=["list", "mode"])
@pytest.mark.parametrize("kind", list(SAME_AS_1_10))
def test_a_recipe_that_cannot_judge_the_transformed_spectra_runs_as_in_1_10(tmp_path: Path, data: Any, kind: str, step: Any) -> None:
    X, y = data
    recipe, out_of_fold, test = SAME_AS_1_10[kind]
    dataset: Any = (X, y, {"train": N_TRAIN})
    if kind == "several sources":
        dataset = SpectroDataset("two")
        for rows, partition in ((slice(N_TRAIN), "train"), (slice(N_TRAIN, None), "test")):
            dataset.add_samples([X[rows, :3], X[rows, 3:]], {"partition": partition})
            dataset.add_targets(y[rows])
    with pytest.warns(UserWarning, match=f"No form of exclude judges the transformed spectra with {kind}: place this step before"):
        result = nirs4all.run([KFold(3), *recipe(step())], dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
    with result:
        np.testing.assert_allclose([result.cv_best_score, result.best_rmse], [out_of_fold, test], rtol=0, atol=1e-6)


def test_a_target_filter_and_a_first_filter_give_no_warning(tmp_path: Path, data: Any) -> None:
    X, y = data
    target = [roles.YOutlierFilter(threshold=0.5), roles.YOutlierFilter(threshold=0.7)]
    recipes = [[StandardScaler(), {"exclude": target}], [{"exclude": [_quality()]}, StandardScaler()], [StandardScaler()]]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="exclude after")
        for steps in recipes:
            _run(tmp_path, data, [*steps, {"model": Ridge()}]).close()
        with _run(tmp_path, data, [StandardScaler(), {"model": Ridge()}]) as result:
            np.testing.assert_allclose(_predictions(result), _reference(X, y, None), rtol=0, atol=1e-4)


@pytest.mark.parametrize("step", [{"y_processing": MinMaxScaler()}, {"y_processing": [MinMaxScaler()]}, {"exclude": _quality()}, {"exclude": [_quality()]}])
def test_a_target_step_or_an_exclusion_after_the_last_model_is_refused(tmp_path: Path, data: Any, step: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=f"{next(iter(step))} after the last model has no effect on that model. Place it before the model"):
        _run(tmp_path, data, [{"model": Ridge()}, step])


@pytest.mark.parametrize(("step", "name"), [
    (StandardScaler(), "StandardScaler"), (roles.SNV(), "SNV"), ("sklearn.preprocessing.StandardScaler", "StandardScaler"),
    ({"class": "n4m:preprocessing.scatter.snv"}, "SNV"), ({"tag": _quality()}, "tag"), ({"preprocessing": StandardScaler()}, "preprocessing"),
])
def test_a_transform_or_a_tag_after_the_last_model_warns(tmp_path: Path, data: Any, step: Any, name: str) -> None:
    with _run(tmp_path, data, [{"model": Ridge()}]) as plain:
        expected = _predictions(plain)
    with pytest.warns(UserWarning, match=f"{name} after the last model has no effect. Place it before the model"):
        result = _run(tmp_path, data, [{"model": Ridge()}, step])
    with result:
        np.testing.assert_array_equal(_predictions(result), expected)


class _CountedRidge(Ridge):
    built = 0

    def __init__(self, alpha: float = 1.0) -> None:
        type(self).built += 1
        super().__init__(alpha=alpha)


@pytest.mark.parametrize("step", [
    {"model": {"class": f"{__name__}._CountedRidge"}}, {"class": f"{__name__}._CountedRidge"}, f"{__name__}._CountedRidge", {"branch": [[f"{__name__}._CountedRidge"]]},
])
def test_finding_the_last_model_constructs_no_model(step: Any) -> None:
    """A network draws its weights when it is constructed, so one more construction would change a seeded run."""
    _CountedRidge.built = 0
    with pytest.raises(ValueError, match="exclude after the last model"):
        settle_steps([step, {"exclude": _quality()}])
    assert _CountedRidge.built == 0


def test_a_list_of_target_transforms_is_the_steps_in_order(tmp_path: Path, data: Any) -> None:
    predictions = []
    first, second = PowerTransformer(), MinMaxScaler()
    for steps in ([{"y_processing": [first, second]}], [{"y_processing": first}, {"y_processing": second}], []):
        with _run(tmp_path, data, [*steps, {"model": Ridge()}]) as result:
            predictions.append(_predictions(result))
    np.testing.assert_array_equal(predictions[0], predictions[1])
    assert np.abs(predictions[0] - predictions[2]).max() > 1e-2


def test_a_list_of_target_transforms_is_one_choice(tmp_path: Path, data: Any) -> None:
    lists = [{"y_processing": [PowerTransformer(), MinMaxScaler()]}, {"y_processing": MinMaxScaler()}]
    scores = []
    for steps in ([lists[0]], [lists[1]], [{"_or_": lists}]):
        with _run(tmp_path, data, [*steps, {"model": Ridge()}]) as result:
            scores.append({row["val_score"] for row in result.predictions.to_dicts() if row["fold_id"] == "avg"})
    assert len(scores[0] | scores[1]) == 2
    assert scores[2] == scores[0] | scores[1]


@pytest.mark.parametrize(("options", "message"), [
    ({"selection": "every"}, "'selection' must be 'random' or 'all', got 'every'"),
    ({"count": -1}, "'count' must be a whole number of at least 0, got -1"),
    ({"count": 1.5}, "'count' must be a whole number of at least 0, got 1.5"),
    ({"count": "2"}, "'count' must be a whole number of at least 0, got '2'"),
])
def test_unknown_augmentation_settings_are_refused(tmp_path: Path, data: Any, options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, data, [{"sample_augmentation": {"transformers": [roles.GaussianNoise()], **options}}, {"model": Ridge()}])


@pytest.mark.parametrize(("steps", "drawn"), [
    ([{"exclude": [_quality()]}, StandardScaler(), "chart_2d"], True),
    ([{"exclude": _quality()}, {"exclusion_chart": {}}], False),
    ([StandardScaler(), {"exclude": [_quality()]}, "chart_2d"], False),
], ids=["after a transform", "after a bare filter", "after a transformed filter"])
def test_a_chart_after_an_exclusion_changes_no_prediction(tmp_path: Path, data: Any, steps: list[Any], drawn: bool) -> None:
    with _run(tmp_path / "plain", data, [*steps[:-1], {"model": Ridge()}]) as plain:
        expected = _predictions(plain)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run(tmp_path / "chart", data, [*steps, {"model": Ridge()}], save_charts=True)
    with result:
        np.testing.assert_array_equal(_predictions(result), expected)
    assert bool(list((tmp_path / "chart").glob("charts/*/*.png"))) is drawn
    assert any("is not drawn" in str(item.message) for item in caught) is not drawn
