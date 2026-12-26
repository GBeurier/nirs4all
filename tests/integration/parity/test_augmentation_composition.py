"""Public augmentation compositions compared with reference results that scikit-learn computes in float64."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs

from ._datasets import dataset_path
from ._float32_targets import assert_float64_targets

pytestmark = pytest.mark.parity

# Scores and predictions of these recipes computed with scikit-learn and single n4m roles in float64. The same
# computation in float32 gives the SDK 1.10.0 measurements bit for bit, ordered sample indices included.
_HISTORICAL = json.loads((Path(__file__).parent / "fixtures" / "augmentation_composition_reference.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("with_splitter", [False, True])
def test_feature_branch_before_sample_augmentation_matches_legacy_and_replays(
    tmp_path, with_splitter: bool,
) -> None:
    """A branch feature merge remains replayable after train-only augmentation."""

    path = dataset_path("regression")
    pipeline = [
        {"branch": [[roles.SNV()], [StandardScaler()]]},
        {"merge": "features"},
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
    ]
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})

    historical = _HISTORICAL["branch"][str(with_splitter)]
    if with_splitter:
        native = nirs4all.run(pipeline, path,
                              workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    else:
        with pytest.warns(UserWarning):
            native = nirs4all.run(pipeline, path,
                                  workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert_float64_targets(native, path)
        assert native.best_rmse == pytest.approx(historical["best_rmse"], abs=1e-8)
        if with_splitter:
            assert native.cv_best_score == pytest.approx(historical["cv_best_score"], abs=1e-8)

        archive = tmp_path / "feature_branch_before_augmentation.n4a"
        native.export(archive)
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"}))
        replay = nirs4all.predict(archive, x_test)
        assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(native.best_rmse, abs=1e-8)
    finally:
        native.close()


def test_model_checkpoint_before_augmentation_keeps_both_legacy_models(
    tmp_path,
) -> None:
    """Each native producer keeps its own fit cohort, output and final score."""
    pipeline = [
        KFold(n_splits=2, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)},
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        {"model": Ridge()},
    ]
    path = dataset_path("regression")
    historical = _HISTORICAL["checkpoint"]
    native = nirs4all.run(pipeline, path,
                          workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert native.get_models() == ["PLSRegression", "Ridge"]
        for model_name in (native.best["model_name"],):  # Only the best model has a final model
            legacy_final = next(row for row in historical["rows"]
                                if row["model_name"] == model_name and row["fold_id"] == "final" and row["partition"] == "test")
            native_final = next(row for row in native.predictions.filter_predictions()
                                if row["model_name"] == model_name and row["fold_id"] == "final" and row["partition"] == "test")
            assert native_final["test_score"] == pytest.approx(legacy_final["test_score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["y_pred"]).ravel(), np.asarray(legacy_final["y_pred"]).ravel(), atol=1e-5)
        archive = tmp_path / "checkpoint_after_augmentation.n4a"
        native.export(archive)
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        replay = nirs4all.predict(archive, x_test)
        ridge_final = next(row for row in native.predictions.filter_predictions()
                           if row["model_name"] == "Ridge" and row["fold_id"] == "final" and row["partition"] == "test")
        np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), np.asarray(ridge_final["y_pred"]).ravel(), atol=1e-3)
    finally:
        native.close()


@pytest.mark.parametrize("before_count", [1, 2])
def test_multiple_model_checkpoints_across_augmentation_match_legacy(
    tmp_path, before_count: int,
) -> None:
    """Three and four sequential checkpoints retain their own fit views and results."""
    models_before = [PLSRegression(n_components=3), LinearRegression()][:before_count]
    models_after = [Ridge(), DummyRegressor()]
    pipeline = [
        KFold(n_splits=2, shuffle=True, random_state=42),
        *({"model": model} for model in models_before),
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        *({"model": model} for model in models_after),
    ]
    path = dataset_path("regression")
    historical = _HISTORICAL["multiple_cv"][str(before_count)]
    native = nirs4all.run(pipeline, path,
                          workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        expected_models = sorted(type(model).__name__ for model in [*models_before, *models_after])
        assert sorted(native.get_models()) == expected_models
        native_rows = native.predictions.filter_predictions()
        legacy_rows = historical["rows"]
        for model_name in (native.best["model_name"],):  # Only the best model has a final model
            legacy_final = next(row for row in legacy_rows
                                if row["model_name"] == model_name and row["fold_id"] == "final" and row["partition"] == "test")
            native_final = next(row for row in native_rows
                                if row["model_name"] == model_name and row["fold_id"] == "final" and row["partition"] == "test")
            assert native_final["test_score"] == pytest.approx(legacy_final["test_score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["y_pred"]).ravel(), np.asarray(legacy_final["y_pred"]).ravel(), atol=1e-4)
        archive = tmp_path / "multiple_checkpoints.n4a"
        native.export(archive)
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        replay = nirs4all.predict(archive, x_test)
        selected = native.final
        assert selected["partition"] == "test"
        np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), np.asarray(selected["y_pred"]).ravel(), atol=1e-3)
    finally:
        native.close()


@pytest.mark.parametrize("interleaving", [
    "x_transform", "x_after_augmentation", "exclude_before", "exclude_after", "two_augmentations", "contiguous_augmentations", "y_transform",
])
def test_interleaved_augmentation_checkpoints_match_legacy(
    tmp_path, interleaving: str,
) -> None:
    """Each checkpoint uses the data and validation FoldSet available at its step."""

    def augmentation(seed: int) -> dict:
        return {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": seed,
        }}

    exclusion = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}
    middle = {
        "x_transform": [StandardScaler(), augmentation(42)],
        "x_after_augmentation": [augmentation(42), StandardScaler()],
        "exclude_before": [exclusion, augmentation(42)],
        "exclude_after": [augmentation(42), exclusion],
        "two_augmentations": [augmentation(42), StandardScaler(), augmentation(43)],
        "contiguous_augmentations": [augmentation(42), augmentation(43)],
        "y_transform": [{"y_processing": StandardScaler()}, augmentation(42)],
    }[interleaving]
    pipeline = [
        KFold(n_splits=2, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)}, *middle, {"model": Ridge()},
    ]
    path = dataset_path("regression")
    historical = _HISTORICAL["interleaved_cv"][interleaving]
    native = nirs4all.run(pipeline, path,
                          workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert native.get_models() == ["PLSRegression", "Ridge"]
        native_rows = native.predictions.filter_predictions()
        legacy_rows = historical["rows"]
        validation_ids = []
        original_targets = None
        if interleaving.startswith("exclude"):
            dataset = DatasetConfigs(path).get_dataset_at(0)
            y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
            original_targets = dict(zip(dataset.index_column("sample", {"partition": "train"}), y_train, strict=True))
            for _, validation in KFold(n_splits=2, shuffle=True, random_state=42).split(y_train):
                validation_ids.append(set(np.asarray(list(original_targets))[validation]))
        for model_name in native.get_models():
            for partition, fold_id in [("val", "fold0"), ("val", "fold1"), *([("test", "final")] if model_name == native.best["model_name"] else [])]:
                legacy_row = next(row for row in legacy_rows if row["model_name"] == model_name
                                  and row["partition"] == partition and row["fold_id"] in (fold_id, fold_id.removeprefix("fold")))
                native_row = next(row for row in native_rows if row["model_name"] == model_name
                                  and row["partition"] == partition and row["fold_id"] == fold_id)
                legacy_ids = legacy_row["sample_indices"]
                if validation_ids and model_name == "Ridge" and partition == "val":
                    # Training exclusions preserve every original validation identity.
                    assert set(legacy_ids) == validation_ids[int(fold_id.removeprefix("fold"))]
                    assert original_targets is not None
                    np.testing.assert_allclose(np.asarray(legacy_row["y_true"]).ravel(), [original_targets[index] for index in legacy_ids])
                legacy_by_id = dict(zip(legacy_ids, np.asarray(legacy_row["y_pred"]).ravel(), strict=True))
                native_by_id = dict(zip(native_row["sample_indices"], np.asarray(native_row["y_pred"]).ravel(), strict=True))
                assert legacy_by_id.keys() == native_by_id.keys()
                np.testing.assert_allclose(
                    [native_by_id[sample_id] for sample_id in legacy_by_id],
                    list(legacy_by_id.values()), rtol=1e-4, atol=2e-3,
                    err_msg=f"{interleaving}: {model_name} {partition} fold={fold_id}",
                )
                score_key = "test_score" if partition == "test" else "val_score"
                assert native_row[score_key] == pytest.approx(legacy_row[score_key], abs=1e-3)
        archive = tmp_path / "interleaved_checkpoints.n4a"
        native.export(archive)
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        replay = nirs4all.predict(archive, x_test)
        selected = native.final
        assert selected["partition"] == "test"
        np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), np.asarray(selected["y_pred"]).ravel(), atol=1e-3)
    finally:
        native.close()


