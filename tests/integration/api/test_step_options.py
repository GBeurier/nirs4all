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
        row, = result.predictions.filter_predictions(partition="test", fold_id="final")
        order = np.argsort(row["sample_indices"])
        return np.ravel(row["y_pred"])[order]


@pytest.mark.parametrize("model", [Ridge(), Ridge, "sklearn.linear_model.Ridge"], ids=["instance", "class", "path"])
@pytest.mark.parametrize("folds", [True, False])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_model_params_beside_a_model_set_its_parameters(tmp_path: Path, model: Any, folds: bool) -> None:
    step = {"model": model, "model_params": {"alpha": 500.0}}
    actual = _test_predictions([StandardScaler(), *([KFold(3)] if folds else []), step], tmp_path)

    expected = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X[TRAIN], Y[TRAIN]).predict(X[TEST])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


NOISE = {"transformers": [roles.GaussianNoise(seed=1)], "count": 1}
FILTER = roles.YOutlierFilter(method="iqr", threshold=0.6)


def _branches(**options: Any) -> dict[str, Any]:
    return {"branch": [[StandardScaler()], [MinMaxScaler()]], **options}


UNREAD: dict[str, tuple[Any, dict[str, Any]]] = {
    "exclude": (lambda **key: [{"exclude": FILTER, **key}], {"keep_oof": True}),
    "tag": (lambda **key: [{"tag": FILTER, **key}], {"foo": 1}),
    "feature_augmentation": (lambda **key: [{"feature_augmentation": [PCA(2)], **key}], {"mode": "replace"}),
    "concat_transform": (lambda **key: [{"concat_transform": [PCA(2)], **key}], {"foo": 1}),
    "sample_augmentation": (lambda **key: [{"sample_augmentation": NOISE, **key}], {"count": 3}),
    "augmentation-mapping": (lambda **key: [{"sample_augmentation": {**NOISE, **key}}], {"seed": 3}),
    "branch": (lambda **key: [_branches(**key), {"merge": "features"}], {"foo": 1}),
    "branch-parallel": (lambda **key: [_branches(**key), {"merge": "features"}], {"parallel": True}),
    "merge": (lambda **key: [_branches(), {"merge": "features", **key}], {"foo": 1}),
    "component": (lambda **key: [{"class": "sklearn.decomposition.PCA", "params": {"n_components": 3}, **key}], {"param": {"n_components": 2}}),
}
UNREAD_BY_A_MODEL: dict[str, dict[str, Any]] = {
    "steps": {"steps": [PCA(2)]}, "fit_on_all": {"fit_on_all": True}, "fill_value": {"fill_value": 0.0},
}


def _refused(steps: list[Any], key: str, folder: Path) -> None:
    with pytest.raises(ValueError, match=key):
        nirs4all.run(steps, _dataset(), workspace_path=folder, verbose=0, save_charts=False)


@pytest.mark.parametrize("case", UNREAD)
def test_a_key_that_no_step_reads_is_refused(tmp_path: Path, case: str) -> None:
    steps, key = UNREAD[case]
    _refused([*steps(**key), KFold(3), Ridge()], next(iter(key)), tmp_path)


def test_a_key_that_a_splitter_does_not_read_is_refused(tmp_path: Path) -> None:
    _refused([{"split": KFold(3), "groups": "site"}, Ridge()], "groups", tmp_path)


@pytest.mark.parametrize("case", UNREAD_BY_A_MODEL)
def test_a_key_that_a_model_does_not_read_is_refused(tmp_path: Path, case: str) -> None:
    _refused([KFold(3), {"model": Ridge(), **UNREAD_BY_A_MODEL[case]}], case, tmp_path)


def test_the_params_of_a_model_change_the_model(tmp_path: Path) -> None:
    scores = []
    for step in ({"model": Ridge(), "params": {"alpha": 500.0}}, Ridge(alpha=500.0), Ridge()):
        with nirs4all.run([KFold(3), step], _dataset(), workspace_path=tmp_path, verbose=0, save_charts=False) as result:
            scores.append(result.cv_best_score)
    assert scores[0] == scores[1] != scores[2]


def test_a_step_with_two_keywords_is_refused(tmp_path: Path) -> None:
    _refused([{"y_processing": PowerTransformer(), "exclude": FILTER}, KFold(3), Ridge()], "exclude", tmp_path)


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
    with pytest.raises(ValueError, match="preprocesing"):
        nirs4all.run([KFold(3), *steps], _dataset(), workspace_path=tmp_path / "workspace", verbose=0)


def test_a_recipe_file_is_checked_too(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "pipeline:\n  - split: {class: sklearn.model_selection.KFold, params: {n_splits: 3}}\n    shufle: true\n"
        "  - model: {class: sklearn.linear_model.Ridge}\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shufle"):
        nirs4all.run(recipe, _dataset(), workspace_path=tmp_path / "workspace", verbose=0, save_charts=False)


def test_a_valid_recipe_gives_no_warning_about_its_keys(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    steps = [{"split": KFold(3)}, _branches(name="views"), {"merge": "features"}, {"model": Ridge(), "name": "ridge", "model_params": {"alpha": 2.0}}]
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
