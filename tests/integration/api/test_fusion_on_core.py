"""Spectra, images, series and tables with words, in one recipe of Core.

Every expected value comes from NumPy and scikit-learn only.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import DataProvider, MultimodalDataset, TensorSource
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import nirs4all
from nirs4all.api.core_run import RunResult, UnsupportedRecipe, run_on_core
from nirs4all.operators.models.multimodal import MultimodalRegressor, TensorPCA

ROWS, TRAIN = 32, 24
FOLDS = list(GroupKFold(3).split(np.zeros(TRAIN), groups=[f"plant-{row // 2}" for row in range(TRAIN)]))
FORMS = {"nir": "signal_1d", "image": "rgb_image", "series": "series_mv", "metadata": "tabular_mixed"}
AXES = {
    "nir": {"axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": np.linspace(900, 1700, 6)}},
    "series": {"axis_units": {"time": "s"}, "axis_coordinates": {"time": np.arange(5.0)}},
    "metadata": {"feature_names": ["age", "batch"]},
}


def _blocks(rows: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, 3))
    words = np.array(["a", "b", "c"])[rng.integers(0, 3, rows)]
    blocks = {
        "nir": latent[:, :1] + rng.normal(scale=0.2, size=(rows, 6)),
        "image": latent[:, 1, None, None, None] * np.arange(1.0, 13).reshape(2, 2, 3) + rng.normal(scale=0.1, size=(rows, 2, 2, 3)),
        "series": latent[:, 2, None, None] + rng.normal(scale=0.15, size=(rows, 5, 2)),
        "metadata": np.array([[float(age), word] for age, word in zip(rng.uniform(1, 9, rows), words, strict=True)], dtype=object),
    }
    return blocks, latent @ [1.0, -2.0, 0.5] + (words == "a") + rng.normal(scale=0.1, size=rows)


BLOCKS, Y = _blocks(ROWS, 5)
NEW, _ = _blocks(4, 6)
NEW["metadata"][1, 1] = "a word that the training rows do not have"


def _sources(blocks: dict[str, np.ndarray], ids: list[str], masks: dict[str, np.ndarray] | None = None) -> dict[str, TensorSource]:
    absent = {name: blocks[name].copy() for name in masks or {}}
    for name, values in absent.items():
        values[~masks[name]] = np.nan
    return {name: TensorSource({**blocks, **absent}[name], ids, representation_id=form, presence_mask=(masks or {}).get(name), **AXES.get(name, {})) for name, form in FORMS.items()}


def _cohort(masks: dict[str, np.ndarray] | None = None) -> MultimodalDataset:
    ids = [f"s{row:02d}" for row in range(ROWS)]
    return MultimodalDataset(
        _sources(BLOCKS, ids, masks), sample_ids=ids, y=Y, groups=[f"plant-{row // 2}" for row in range(ROWS)],
        partitions=["train"] * TRAIN + ["test"] * (ROWS - TRAIN), name="fusion", source_alignment="left" if masks else "strict",
    )


def _new() -> MultimodalDataset:
    ids = [f"new{row}" for row in range(4)]
    return MultimodalDataset(_sources(NEW, ids), sample_ids=ids, partitions=["predict"] * 4, name="new")


def _model(**options: Any) -> MultimodalRegressor:
    return MultimodalRegressor(
        {"nir": StandardScaler(), "image": TensorPCA(2, random_state=0), "series": TensorPCA(2, random_state=0), "metadata": ColumnTransformer([
            ("numbers", StandardScaler(), [0]), ("words", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1]),
        ])},
        model=Ridge(alpha=0.2), source_weights={"image": 0.7}, **options,
    )


def _words(train: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.array([[float(word == seen) for seen in sorted(set(train[:, 1]))] for word in rows[:, 1]])


def _by_hand(train: np.ndarray, blocks: dict[str, np.ndarray], *, alpha: float = 0.2, size: int = 2, weight: float = 0.7, masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """The predictions for all rows of `blocks`, by a model that learns from the rows `train` of the cohort."""

    def encoded(name: str, seen: np.ndarray, rows: np.ndarray) -> np.ndarray:
        if name == "nir":
            return np.asarray((rows - seen.mean(0)) / seen.std(0))
        if name == "metadata":
            age, first = rows[:, :1].astype(float), seen[:, :1].astype(float)
            return np.hstack([(age - first.mean()) / first.std(), _words(seen, rows)])
        return np.asarray(PCA(size if name == "image" else 2, random_state=0).fit(seen.reshape(len(seen), -1)).transform(rows.reshape(len(rows), -1)))

    def joined(rows: dict[str, np.ndarray], present: dict[str, np.ndarray] | None) -> np.ndarray:
        columns = []
        for name in FORMS:
            seen = train if masks is None or name not in masks else train[masks[name][train]]
            block = encoded(name, BLOCKS[name][seen], rows[name])
            if masks is not None:
                here = np.ones(len(block)) if present is None or name not in present else present[name].astype(float)
                block = np.hstack([block * here[:, None], here[:, None]])
            columns.append(block * (weight if name == "image" else 1.0))
        return np.hstack(columns)

    model = Ridge(alpha=alpha).fit(joined(BLOCKS, masks)[train], Y[train])
    return np.asarray(model.predict(joined(blocks, masks if blocks is BLOCKS else None)))


def _rmsecv(*, by_fold: bool = False, **options: Any) -> float:
    errors = np.empty(TRAIN)
    for train, rows in FOLDS:
        errors[rows] = (_by_hand(train, BLOCKS, **options)[rows] - Y[rows]) ** 2
    if by_fold:
        return float(np.mean([np.sqrt(errors[rows].mean()) for _, rows in FOLDS]))
    return float(np.sqrt(errors.mean()))


def _run(model: Any, data: Any, path: Path, **options: Any) -> Any:
    steps = model if isinstance(model, list) else [model if isinstance(model, dict) else {"model": model}]
    result = nirs4all.run([GroupKFold(3), *steps], data, workspace_path=path, random_state=0, verbose=0, save_charts=False, **options)
    assert isinstance(result, RunResult)
    return result


def _held(result: Any) -> np.ndarray:
    (entry,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    return np.ravel(entry["y_pred"])


def test_a_model_reads_each_source_in_its_form(tmp_path: Path) -> None:
    """In the folds, in the final model, and in its file, which another process reads."""
    result = _run(_model(), _cohort(), tmp_path / "workspace")
    assert result.cv_best_score == pytest.approx(_rmsecv(), rel=1e-9)
    train = np.arange(TRAIN)
    np.testing.assert_allclose(_held(result), _by_hand(train, BLOCKS)[TRAIN:], rtol=1e-9)
    expected = _by_hand(train, NEW)
    np.testing.assert_allclose(nirs4all.predict(result, _new()).y_pred, expected, rtol=1e-9)
    path = result.export(tmp_path / "model.n4a")
    code = f"import nirs4all, json; from tests.integration.api.test_fusion_on_core import _new; print(json.dumps(nirs4all.predict({str(path)!r}, _new()).y_pred.ravel().tolist()))"
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path(__file__).parents[3])
    np.testing.assert_allclose(json.loads(answer.stdout.strip().splitlines()[-1]), expected, rtol=1e-9)


@pytest.mark.parametrize("form", ["model", "steps"])
def test_a_sample_can_lack_an_image(form: str, tmp_path: Path) -> None:
    """The encoder learns from the images that exist. Without the setting, the run stops and counts the samples."""
    masks = {"image": np.arange(ROWS) % 5 != 1}
    with pytest.raises(Exception, match="image.*no row for 7 sample"):
        _run(_model(), _cohort(masks), tmp_path / "refused")
    model, weight = _model(missing_source_policy="zero_with_indicator"), 0.7
    steps = [{"model": model}]
    if form == "steps":
        lanes = {name: [encoder] for name, encoder in model.transformers.items()}
        steps, weight = [{"branch": {"by_source": True, "missing_source_policy": "zero_with_indicator", "steps": lanes}}, {"merge": "features"}, {"model": Ridge(alpha=0.2)}], 1.0
    with pytest.warns(UserWarning, match="image"):
        result = _run(steps, _cohort(masks), tmp_path / "workspace")
    assert result.cv_best_score == pytest.approx(_rmsecv(masks=masks, weight=weight), rel=1e-9)
    np.testing.assert_allclose(_held(result), _by_hand(np.arange(TRAIN), BLOCKS, masks=masks, weight=weight)[TRAIN:], rtol=1e-9)


@pytest.mark.parametrize("form", ["grid", "finetune", "tuning"])
def test_a_search_names_the_parameters_inside_the_fusion(form: str, tmp_path: Path) -> None:
    space = {"model__alpha": [0.01, 100.0], "transformers__image__n_components": [1, 2], "source_weights__image": [0.0, 2.0]}
    scores = {(alpha, size, weight): _rmsecv(by_fold=form == "tuning", alpha=alpha, size=size, weight=weight) for alpha in (0.01, 100.0) for size in (1, 2) for weight in (0.0, 2.0)}
    best = min(scores, key=scores.__getitem__)
    step: dict[str, Any] = {"model": _model()}
    options: dict[str, Any] = {}
    if form == "grid":
        step["_grid_"] = space
    elif form == "finetune":
        step["finetune_params"] = {"model_params": space, "sampler": "grid", "n_trials": 8, "approach": "grouped"}
    else:
        options["tuning"] = {"space": space, "sampler": "grid", "metric": "rmse"}
    result = _run(step, _cohort(), tmp_path / "workspace", **options)
    if form == "tuning":
        assert tuple(result.tuning_best_params[name] for name in space) == best
        assert result.tuning_best_value == pytest.approx(scores[best], rel=1e-9)  # The mean of the scores of the folds.
    np.testing.assert_allclose(_held(result), _by_hand(np.arange(TRAIN), BLOCKS, alpha=best[0], size=best[1], weight=best[2])[TRAIN:], rtol=1e-9)


def test_a_search_names_a_step_of_a_source(tmp_path: Path) -> None:
    lanes: dict[str, Any] = {name: [encoder] for name, encoder in _model().transformers.items()}
    lanes["image"] = [{"name": "pixels", "transform": TensorPCA(random_state=0)}]
    space = {"pixels__n_components": [1, 2], "alpha": [0.01, 100.0]}
    steps = [{"branch": {"by_source": True, "steps": lanes}}, {"merge": "features"}, {"model": Ridge()}]
    result = _run(steps, _cohort(), tmp_path / "workspace", tuning={"space": space, "sampler": "grid", "metric": "rmse"})
    scores = {(size, alpha): _rmsecv(by_fold=True, size=size, alpha=alpha, weight=1.0) for size in (1, 2) for alpha in (0.01, 100.0)}
    best = min(scores, key=scores.__getitem__)
    assert result.tuning_best_params == dict(zip(space, best, strict=True))
    assert result.tuning_best_value == pytest.approx(scores[best], rel=1e-9)


def test_the_rows_of_a_provider_train_as_the_same_dataset(tmp_path: Path) -> None:
    calls: list[int] = []

    def generate(**_: Any) -> dict[str, Any]:
        calls.append(1)
        cohort = _cohort()
        return {"sample_ids": list(cohort.sample_ids), "sources": {"nir": cohort.sources["nir"]}}

    provider = DataProvider(generate, provider_id="tests.fusion", base=_cohort(), replace_sources=["nir"])
    result = _run(_model(), provider, tmp_path / "workspace")
    assert calls == [1]
    assert result.cv_best_score == pytest.approx(_rmsecv(), rel=1e-9)


def test_a_step_of_methods_names_the_source_that_it_cannot_read() -> None:
    from n4m import roles

    with pytest.raises(Exception, match="image"):
        run_on_core([[GroupKFold(3), roles.SNV(), {"model": Ridge()}]], [_cohort()], {}, name="", random_state=0, refit=True)


def test_other_rows_in_each_fold_are_refused_by_core() -> None:
    cohort = _cohort()
    cohort._generated_view_store = object()  # type: ignore[attr-defined]
    with pytest.raises(UnsupportedRecipe, match="DataProvider"):
        run_on_core([[GroupKFold(3), {"model": _model()}]], [cohort], {}, name="", random_state=0, refit=True)
