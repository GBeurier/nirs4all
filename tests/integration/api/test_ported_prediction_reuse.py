"""A saved model predicts, retrains and exports exactly like a direct scikit-learn fit.

Replaces 1.10.0 tests which accepted any finite prediction, or a 5 % difference between model and bundle.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dag_ml
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, ShuffleSplit
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

TRAIN = 50
VIEWS = {"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay()]}
SCALED_TARGET = {"y_processing": MinMaxScaler()}


def _views() -> FeatureUnion:
    return FeatureUnion([("raw", FunctionTransformer()), ("snv", StandardNormalVariate()), ("savgol", SavitzkyGolay())])


# Name: SDK steps, equivalent feature transforms, scaled target.
RECIPES: dict[str, tuple[list[Any], list[Any], bool]] = {
    "plain": ([MinMaxScaler()], [MinMaxScaler()], False),
    "row-wise": ([MinMaxScaler(), StandardNormalVariate()], [MinMaxScaler(), StandardNormalVariate()], False),
    "scaled-target": ([MinMaxScaler(), SCALED_TARGET, SavitzkyGolay()], [MinMaxScaler(), SavitzkyGolay()], True),
    "augmented-features": ([MinMaxScaler(), VIEWS], [MinMaxScaler(), _views()], False),
    "scaled-target-and-augmented-features": ([MinMaxScaler(), SCALED_TARGET, VIEWS], [MinMaxScaler(), _views()], True),
}


@pytest.fixture(scope="module")
def cohort() -> dict[str, np.ndarray]:
    """Training, unseen and later data come from different distributions, so reused and refitted states differ."""
    rng = np.random.default_rng(19)
    x, unseen, later = [(rng.normal(size=(rows, 20)) * scale + shift).astype(np.float32) for rows, scale, shift in [(60, 1, 4), (17, 1.5, 5), (40, 2, 6)]]
    return {"x": x, "y": 2 * x[:, 0] + x[:, 1] ** 2 + rng.normal(scale=0.1, size=60), "unseen": unseen, "later_x": later, "later_y": (later[:, 2] - later[:, 0] + 30).astype(float)}


def _fit(name: str, x: np.ndarray, y: np.ndarray, model: Any = None) -> Any:
    _, transforms, scaled = RECIPES[name]
    pipeline = make_pipeline(*map(clone, transforms), PLSRegression(5) if model is None else clone(model))
    return (TransformedTargetRegressor(pipeline, transformer=MinMaxScaler()) if scaled else pipeline).fit(x, y)


def _same(observed: Any, expected: Any) -> None:
    np.testing.assert_allclose(np.ravel(observed.y_pred), np.ravel(expected), rtol=5e-6, atol=5e-6)


@pytest.fixture(scope="module", params=RECIPES)
def trained(request: pytest.FixtureRequest, cohort: dict[str, np.ndarray], tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    steps, _, _ = RECIPES[request.param]
    folder = tmp_path_factory.mktemp("trained")
    with nirs4all.run([*steps, ShuffleSplit(2, test_size=0.25, random_state=42), PLSRegression(5)], (cohort["x"], cohort["y"], {"train": TRAIN}),
                      engine="dag-ml", workspace_path=folder, save_charts=False, verbose=0) as result:
        row, archive = result.best, result.export(folder / "model.n4a")
    yield {"name": request.param, "row": row, "archive": archive, "workspace": folder, "model": _fit(request.param, cohort["x"][:TRAIN], cohort["y"][:TRAIN])}


def _data_forms(unseen: np.ndarray, folder: Path) -> dict[str, Any]:
    path = folder / "Xval.csv"
    np.savetxt(path, unseen, delimiter=";", header=";".join(str(column) for column in range(unseen.shape[1])), comments="", fmt="%.9g")
    return {"array": unseen, "X": {"X": unseen}, "test_x": {"test_x": unseen}, "file": {"test_x": str(path)}, "config": DatasetConfigs({"test_x": str(path)})}


def test_row_chain_and_bundle_predict_unseen_data_without_fitting(trained: dict[str, Any], cohort: dict[str, np.ndarray], tmp_path: Path) -> None:
    unseen = cohort["unseen"]
    expected = trained["model"].predict(unseen)
    host = {"workspace_path": trained["workspace"], "trust_host_state": True}
    with patch.object(PLSRegression, "fit", side_effect=AssertionError("replay fitted the model")), \
            patch.object(MinMaxScaler, "fit", side_effect=AssertionError("replay fitted a scaler")):
        for data in _data_forms(unseen, tmp_path).values():
            _same(nirs4all.predict(trained["row"], data, **host), expected)
            _same(nirs4all.predict(trained["archive"], data), expected)
        _same(nirs4all.predict(chain_id=trained["row"]["chain_id"], data=unseen, **host), expected)
        repeated = [np.asarray(nirs4all.predict(trained["row"], unseen, **host).y_pred) for _ in range(2)]
        np.testing.assert_array_equal(*repeated)


@pytest.mark.parametrize("source", ["archive", "row"])
def test_full_retraining_refits_every_step_on_the_new_data(
    source: str, trained: dict[str, Any], cohort: dict[str, np.ndarray], tmp_path: Path, request: pytest.FixtureRequest,
) -> None:
    if source == "row" and "augmented-features" in trained["name"]:
        request.applymarker(pytest.mark.xfail(raises=dag_ml.DagMlRuntimeError, strict=True, reason="full retraining from a workspace row loses the feature_augmentation operators"))
    options = {"trust_host_state": True} if source == "row" else {}
    later = cohort["later_x"], cohort["later_y"]
    with nirs4all.retrain(trained[source], later, mode="full", engine="dag-ml", verbose=0, save_charts=False, **options) as result:
        archive = result.export(tmp_path / "full.n4a")
    _same(nirs4all.predict(archive, cohort["unseen"]), _fit(trained["name"], *later).predict(cohort["unseen"]))


@pytest.mark.parametrize("source", ["archive", "row"])
@pytest.mark.parametrize("new_model", [None, RandomForestRegressor(n_estimators=10, random_state=42)], ids=["same-model", "new-model"])
def test_transfer_keeps_the_fitted_preprocessing_and_refits_only_the_model(
    source: str, new_model: Any, trained: dict[str, Any], cohort: dict[str, np.ndarray], tmp_path: Path,
) -> None:
    options: dict[str, Any] = {"trust_host_state": True} if source == "row" else {}
    if new_model is not None:
        options["new_model"] = clone(new_model)
    x, y = cohort["later_x"], cohort["later_y"]
    with nirs4all.retrain(trained[source], (x, y), mode="transfer", engine="dag-ml", verbose=0, save_charts=False, **options) as result:
        archive = result.export(tmp_path / "transfer.n4a")
    scaled = RECIPES[trained["name"]][2]
    fitted = trained["model"].regressor_ if scaled else trained["model"]
    features, target = fitted[:-1], trained["model"].transformer_ if scaled else FunctionTransformer().fit(y[:, None])
    model = clone(PLSRegression(5) if new_model is None else new_model).fit(features.transform(x), target.transform(y[:, None]).ravel())
    expected = target.inverse_transform(np.reshape(model.predict(features.transform(cohort["unseen"])), (-1, 1)))
    _same(nirs4all.predict(archive, cohort["unseen"]), expected)


@pytest.mark.parametrize("options, reason", [
    ({"mode": "finetune", "epochs": 5}, "cannot continue an existing artifact"), ({"mode": "full", "step_modes": []}, "step_modes"),
], ids=["continue-a-model-without-epochs", "per-step-modes"])
def test_unsupported_retraining_is_refused_before_any_fit(options: dict[str, Any], reason: str, trained: dict[str, Any], cohort: dict[str, np.ndarray]) -> None:
    with patch.object(PLSRegression, "fit", side_effect=AssertionError("a refused request fitted a model")), pytest.raises(RtError, match=reason):
        nirs4all.retrain(trained["archive"], (cohort["later_x"], cohort["later_y"]), engine="dag-ml", verbose=0, **options)


def test_only_the_refit_of_a_model_can_be_replayed(cohort: dict[str, np.ndarray], tmp_path: Path) -> None:
    """Every sequential model replays its own REFIT. Published 1.10.0 accepted a fold row but
    answered with the REFIT model, so its predictions did not match the row. A fold row is now refused."""
    folds = RepeatedKFold(n_splits=2, n_repeats=1, random_state=42)
    steps: list[Any] = [MinMaxScaler(), SCALED_TARGET, folds, *({"model": PLSRegression(count), "name": f"PLS_{count}"} for count in (5, 8))]
    with nirs4all.run(steps, (cohort["x"], cohort["y"], {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)

    def replay(row: dict[str, Any]) -> Any:
        return nirs4all.predict(row, cohort["unseen"], workspace_path=tmp_path, trust_host_state=True)

    final = {row["model_name"]: row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"}
    assert set(final) == {"PLS_5", "PLS_8"}
    for count in (5, 8):
        model = TransformedTargetRegressor(make_pipeline(MinMaxScaler(), PLSRegression(count)), transformer=MinMaxScaler())
        _same(replay(final[f"PLS_{count}"]), model.fit(cohort["x"][:TRAIN], cohort["y"][:TRAIN]).predict(cohort["unseen"]))
    for row in rows:
        if str(row["fold_id"]) in ("0", "1"):
            with pytest.raises(ValueError, match="no retained workspace REFIT"):
                replay(row)


@pytest.mark.xfail(raises=RtError, strict=True, reason="the portable Python script export has no native route")
def test_portable_script_predicts_like_the_model(cohort: dict[str, np.ndarray], tmp_path: Path) -> None:
    with nirs4all.run([MinMaxScaler(), PLSRegression(5)], (cohort["x"], cohort["y"], {"train": TRAIN}), engine="dag-ml",
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        script = result.export(tmp_path / "model.n4a.py", format="n4a.py")
    scope: dict[str, Any] = {"__name__": "portable_model"}
    exec(compile(Path(script).read_text(), str(script), "exec"), scope)
    np.testing.assert_allclose(np.ravel(scope["predict"](cohort["unseen"])), np.ravel(_fit("plain", cohort["x"][:TRAIN], cohort["y"][:TRAIN]).predict(cohort["unseen"])), rtol=5e-6)
