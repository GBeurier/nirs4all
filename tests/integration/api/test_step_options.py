"""Parameters and names of scikit-learn steps."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import lines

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
        row, = lines(result, partition="test", fold="refit")
        order = np.argsort(row["positions"])
        return np.ravel(row["predicted"])[order]


@pytest.mark.parametrize("model", [Ridge(), Ridge, "sklearn.linear_model.Ridge"], ids=["instance", "class", "path"])
@pytest.mark.parametrize("folds", [True, False])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_model_params_beside_a_model_set_its_parameters(tmp_path: Path, model: Any, folds: bool) -> None:
    step = {"model": model, "model_params": {"alpha": 500.0}}
    actual = _test_predictions([StandardScaler(), *([KFold(3)] if folds else []), step], tmp_path)

    expected = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X[TRAIN], Y[TRAIN]).predict(X[TEST])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_a_key_that_a_splitter_does_not_read_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="groups"):
        nirs4all.run([{"split": KFold(3), "groups": "site"}, Ridge()], _dataset(), workspace_path=tmp_path, verbose=0, save_charts=False)


def test_the_params_of_a_model_change_the_model(tmp_path: Path) -> None:
    scores = []
    for step in ({"model": Ridge(), "params": {"alpha": 500.0}}, Ridge(alpha=500.0), Ridge()):
        with nirs4all.run([KFold(3), step], _dataset(), workspace_path=tmp_path, verbose=0, save_charts=False) as result:
            scores.append(result.best.score())
    assert scores[0] == scores[1] != scores[2]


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


def test_a_valid_recipe_gives_no_warning_about_its_keys(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    views = {"branch": [[StandardScaler()], [MinMaxScaler()]], "name": "views"}
    steps = [{"split": KFold(3)}, views, {"merge": "features"}, {"model": Ridge(), "name": "ridge", "model_params": {"alpha": 2.0}}]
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
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[30:]).predicted), expected, rtol=1e-5)
