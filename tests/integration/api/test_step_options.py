"""A key of a step that has no effect gives a warning, and the recipe runs as without it."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

SITE = np.array(["north", "south"])[np.arange(40) % 2]
RNG = np.random.default_rng(17)
X = (RNG.normal(size=(40, 5)) * [1, 2, 3, 4, 5]).astype(np.float32)
Y = 3 * X[:, 0] + X[:, 1] + RNG.normal(size=40) / 5
TRAIN, TEST = np.arange(30), np.arange(30, 40)


def _dataset() -> SpectroDataset:
    data = SpectroDataset("sites")
    for partition, rows in (("train", TRAIN), ("test", TEST)):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(Y[rows])
    data.add_metadata(SITE[:, None], headers=["site"])
    return data


def _test_predictions(pipeline: list[Any], tmp_path: Path) -> np.ndarray:
    with nirs4all.run(pipeline, _dataset(), workspace_path=tmp_path / "workspace", verbose=0, save_charts=False) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        order = np.argsort(row["sample_indices"])
        return np.ravel(row["y_pred"])[order]


@pytest.mark.parametrize("model", [Ridge(), Ridge, "sklearn.linear_model.Ridge"], ids=["instance", "class", "path"])
@pytest.mark.parametrize("folds", [True, False])
@pytest.mark.filterwarnings("ignore::nirs4all.pipeline.dagml.full_train.NoSplitEvaluationWarning")
def test_model_params_beside_a_model_set_its_parameters(tmp_path: Path, model: Any, folds: bool) -> None:
    step = {"model": model, "model_params": {"alpha": 500.0}}
    actual = _test_predictions([StandardScaler(), *([KFold(3)] if folds else []), step], tmp_path)

    expected = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X[TRAIN], Y[TRAIN]).predict(X[TEST])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


NOISE = {"transformers": [roles.GaussianNoise(seed=1)], "count": 1}
FILTER = roles.YOutlierFilter(method="iqr", threshold=0.6)


def _branches(**options: Any) -> dict[str, Any]:
    return {"branch": [[StandardScaler()], [MinMaxScaler()]], **options}


UNUSED: dict[str, tuple[Any, dict[str, Any], str]] = {
    "y_processing": (lambda **key: [{"y_processing": StandardScaler(), **key}], {"params": {}}, r"beside 'y_processing': \['params'\]"),
    "exclude": (lambda **key: [{"exclude": FILTER, **key}], {"keep_oof": True}, r"beside 'exclude': \['keep_oof'\]. Accepted keys: .*'keep_in_oof'"),
    "tag": (lambda **key: [{"tag": FILTER, **key}], {"foo": 1}, r"beside 'tag': \['foo'\]"),
    "feature_augmentation": (lambda **key: [{"feature_augmentation": [PCA(2)], **key}], {"mode": "replace"},
                             r"beside 'feature_augmentation': \['mode'\]. Accepted keys: \['action'"),
    "concat_transform": (lambda **key: [{"concat_transform": [PCA(2)], **key}], {"foo": 1}, r"beside 'concat_transform': \['foo'\]"),
    "sample_augmentation": (lambda **key: [{"sample_augmentation": NOISE, **key}], {"count": 3}, r"beside 'sample_augmentation': \['count'\]"),
    "augmentation-mapping": (lambda **key: [{"sample_augmentation": {**NOISE, **key}}], {"seed": 3}, r"in 'sample_augmentation': \['seed'\]. Accepted keys: .*'random_state'"),
    "branch": (lambda **key: [_branches(**key), {"merge": "features"}], {"foo": 1}, r"beside 'branch': \['foo'\]"),
    "branch-parallel": (lambda **key: [_branches(**key), {"merge": "features"}], {"parallel": True}, "'parallel' and 'n_jobs' beside 'branch' have no effect"),
    "merge": (lambda **key: [_branches(), {"merge": "features", **key}], {"foo": 1}, r"beside 'merge': \['foo'\]"),
    "component": (lambda **key: [{"class": "sklearn.decomposition.PCA", "params": {"n_components": 3}, **key}], {"param": {"n_components": 2}},
                  r"beside 'class': \['param'\]. Accepted keys: \['class', 'params'\]"),
    "component-fit_inputs": (lambda **key: [{"class": "n4m.roles.EPO", **key}], {"fit_inputs": {"external_parameter": "site"}}, r"beside 'class': \['fit_inputs'\]"),
}
UNUSED_BY_A_MODEL: dict[str, tuple[dict[str, Any], str]] = {
    "params": ({"params": {"alpha": 500.0}}, r"beside 'model': \['params'\].*Write 'model_params'"),
    "steps": ({"steps": [PCA(2)]}, r"beside 'model': \['steps'\]"),
    "fit_on_all": ({"fit_on_all": True}, r"beside 'model': \['fit_on_all'\]"),
    "fill_value": ({"fill_value": 0.0}, "'fill_value' has no effect without 'na_policy'"),
}


@pytest.mark.parametrize("case", UNUSED)
def test_a_key_without_effect_warns_and_changes_nothing(tmp_path: Path, case: str) -> None:
    steps, key, message = UNUSED[case]
    expected = _test_predictions([*steps(), KFold(3), Ridge()], tmp_path / "without")
    with pytest.warns(UserWarning, match=message):
        actual = _test_predictions([*steps(**key), KFold(3), Ridge()], tmp_path / "with")
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_a_key_without_effect_beside_a_splitter_warns(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=r"beside 'split': \['groups'\]. Accepted keys: .*'group_by'"):
        actual = _test_predictions([{"split": KFold(3), "groups": "site"}, Ridge()], tmp_path)
    np.testing.assert_allclose(actual, Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[TEST]), rtol=1e-5)


@pytest.mark.parametrize("case", UNUSED_BY_A_MODEL)
def test_a_key_without_effect_beside_a_model_warns(tmp_path: Path, case: str) -> None:
    key, message = UNUSED_BY_A_MODEL[case]
    with pytest.warns(UserWarning, match=message):
        actual = _test_predictions([KFold(3), {"model": Ridge(), **key}], tmp_path)
    np.testing.assert_allclose(actual, Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[TEST]), rtol=1e-5)


def test_a_key_without_effect_inside_a_metadata_branch_warns(tmp_path: Path) -> None:
    branch = {"by_metadata": "site", "steps": [{"model": Ridge(), "params": {"alpha": 500.0}}]}
    with pytest.warns(UserWarning, match=r"beside 'model': \['params'\]"):
        actual = _test_predictions([KFold(3), {"branch": branch}, {"merge": "concat"}], tmp_path)
    expected = np.empty(len(TEST))
    for site in ("north", "south"):
        fit, query = TRAIN[SITE[TRAIN] == site], SITE[TEST] == site
        expected[query] = Ridge().fit(X[fit], Y[fit]).predict(X[TEST][query])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_a_step_with_two_keywords_warns_and_runs_one(tmp_path: Path) -> None:
    steps: list[Any] = [{"y_processing": PowerTransformer(), "exclude": FILTER}, KFold(3), Ridge()]
    with pytest.warns(UserWarning, match=r"several step keywords: \['y_processing', 'exclude'\]"):
        actual = _test_predictions(steps, tmp_path / "both")
    low, high = np.percentile(Y[TRAIN], [25, 75])
    kept = TRAIN[(Y[TRAIN] >= low - 0.6 * (high - low)) & (Y[TRAIN] <= high + 0.6 * (high - low))]
    assert len(kept) < len(TRAIN)
    np.testing.assert_allclose(actual, Ridge().fit(X[kept], Y[kept]).predict(X[TEST]), rtol=1e-4)


def test_an_unknown_parameter_of_a_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="alhpa"):
        nirs4all.run([KFold(3), {"model": Ridge(), "alhpa": 2.0}], _dataset(), workspace_path=tmp_path / "workspace", verbose=0)


@pytest.mark.parametrize("place", ["step", "branch", "alternative"])
def test_an_unknown_step_keyword_is_refused_before_any_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    wrong = {"preprocesing": StandardScaler()}
    steps: list[Any] = {
        "step": [wrong, Ridge()],
        "branch": [{"branch": {"a": [wrong, Ridge()], "b": [Ridge()]}}, {"merge": "predictions"}, Ridge()],
        "alternative": [{"_or_": [wrong, MinMaxScaler()]}, Ridge()],
    }[place]
    monkeypatch.setattr(Ridge, "fit", lambda *_: pytest.fail("a model was trained"))
    with pytest.raises(RtError, match=r"Unknown step keyword\(s\) \['preprocesing'\].*'preprocessing'"):
        nirs4all.run([KFold(3), *steps], _dataset(), workspace_path=tmp_path / "workspace", verbose=0)


def test_a_recipe_file_is_checked_too(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "pipeline:\n  - split: {class: sklearn.model_selection.KFold, params: {n_splits: 3}}\n    shufle: true\n"
        "  - model: {class: sklearn.linear_model.Ridge}\n", encoding="utf-8",
    )
    with pytest.warns(UserWarning, match=r"beside 'split': \['shufle'\]"):
        nirs4all.run(recipe, _dataset(), workspace_path=tmp_path / "workspace", verbose=0, save_charts=False).close()


def test_a_valid_recipe_gives_no_warning_about_its_keys(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    steps = [{"split": KFold(3), "name": "folds"}, _branches(name="views"), {"merge": "features"}, {"model": Ridge(), "name": "ridge", "model_params": {"alpha": 2.0}}]
    _test_predictions(steps, tmp_path)
    assert not [str(warning.message) for warning in recwarn if "effect" in str(warning.message) or "keyword" in str(warning.message)]


def test_component_paths_are_the_steps_of_one_pipeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 5))
    y = x[:, 0] + rng.normal(0, 0.1, 40)
    data = {"train_x": x[:30], "train_y": y[:30], "test_x": x[30:], "test_y": y[30:]}
    expected = make_pipeline(StandardScaler(), Ridge()).fit(x[:30], y[:30]).predict(x[30:])
    with nirs4all.run(
        ["sklearn.preprocessing.StandardScaler", "sklearn.linear_model.Ridge"], data,
        workspace_path=tmp_path / "workspace", save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[30:]).y_pred), expected, rtol=1e-5)
