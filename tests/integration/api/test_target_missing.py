"""Samples with a missing selected target are kept, never trained or scored, and predicted.

A run leaves them out of its folds and says it; the caller's dataset keeps every sample, and
``nirs4all.predict`` gives their values. Test rows without a target are predicted and not scored.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset

MISSING = [3, 10, 25, 40]
OBSERVED = [index for index in range(60) if index not in MISSING]


def _features() -> np.ndarray:
    return np.random.default_rng(7).normal(size=(60, 24))


def _regression_targets() -> np.ndarray:
    features = _features()
    targets = features[:, :3].sum(axis=1) + 0.05 * features[:, 5]
    targets[MISSING] = np.nan
    return targets


def _dataset(features: np.ndarray, targets: np.ndarray, test: tuple[np.ndarray, np.ndarray] | None = None) -> SpectroDataset:
    dataset = SpectroDataset("target-missing")
    dataset.add_samples(features, indexes={"partition": "train"})
    dataset.add_targets(targets)
    if test is not None:
        dataset.add_samples(test[0], indexes={"partition": "test"})
        dataset.add_targets(test[1])
    return dataset


def _run(pipeline: list[Any], dataset: Any, **options: Any) -> Any:
    return nirs4all.run(pipeline, dataset, verbose=0, save_artifacts=False, **options)


def test_a_class_named_none_in_a_csv_file_is_reported(tmp_path: Path) -> None:
    features = _features()
    labels = np.array(["None", "low", "high"])[np.arange(60) % 3]
    header = ",".join(f"f{index}" for index in range(features.shape[1]))
    np.savetxt(tmp_path / "Xcal.csv", features, delimiter=",", header=header, comments="")
    (tmp_path / "Ycal.csv").write_text("\n".join(["group", *labels]) + "\n")
    params = {"delimiter": ","}
    with pytest.warns(UserWarning, match="20 of 60 training rows take no part in the run: 20 without a target"):
        _run([KFold(3), RandomForestClassifier(n_estimators=5, random_state=0)], {"train_x": str(tmp_path / "Xcal.csv"), "train_y": str(tmp_path / "Ycal.csv"), "global_params": params})


@pytest.mark.parametrize("train", [0, 4])
@pytest.mark.parametrize("test", [0, 3, 12, None])
def test_the_number_of_rows_without_a_target_is_said_once(train: int, test: int | None) -> None:
    """A test partition without any target has 12 empty cells, or no target row (None)."""
    targets = np.arange(60.0)[:, None]
    targets[:train] = np.nan
    dataset = _dataset(_features(), targets)
    dataset.add_samples(np.random.default_rng(8).normal(size=(12, 24)), indexes={"partition": "test"})
    if test is not None:
        held = np.arange(12.0)[:, None]
        held[:test] = np.nan
        dataset.add_targets(held)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run([KFold(3), Ridge()], dataset)
    said = [str(item.message) for item in caught if "target" in str(item.message)]
    expected = [f"{train} of 60 training rows take no part"] if train else []
    expected += [f"{test or 12} of 12 test rows have a target without a value"] if test != 0 else []
    assert len(said) == len(expected) and all(any(text.startswith(start) for text in said) for start in expected)


def test_missing_test_targets_are_predicted_not_scored() -> None:
    features, targets = _features(), _regression_targets()
    test_features = np.random.default_rng(8).normal(size=(12, 24))
    test_targets = test_features[:, :3].sum(axis=1)
    observed_test = [index for index in range(12) if index not in (2, 7)]
    with_missing = test_targets.copy()
    with_missing[[2, 7]] = np.nan
    pipeline = [MinMaxScaler(), KFold(3), {"model": PLSRegression(3)}]

    result = _run(pipeline, _dataset(features, targets, (test_features, with_missing)))
    observed_only = _run(pipeline, _dataset(features[OBSERVED], targets[OBSERVED], (test_features[observed_test], test_targets[observed_test])))

    assert result.final_score == pytest.approx(observed_only.final_score)
    (row,) = result.predictions.filter_predictions(partition="test", fold_id="final")
    assert {62, 67} <= set(row["sample_indices"]) and np.isfinite(row["y_pred"]).all()


def test_a_training_partition_without_observed_targets_is_refused() -> None:
    dataset = SpectroDataset("unlabelled-train")
    dataset.add_samples(_features(), indexes={"partition": "train"})
    dataset.add_samples(_features()[:6], indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([np.full(60, np.nan), np.arange(6.0)]))
    with pytest.raises(ValueError, match="no training row can take part in the run: 60 without a target"):
        _run([KFold(3), {"model": PLSRegression(3)}], dataset)


def test_metadata_branches_and_augmentation_leave_out_the_rows_without_a_target() -> None:
    dataset = _dataset(_features(), _regression_targets())
    dataset.add_metadata(pd.DataFrame({"site": ["a", "b"] * 30}))

    for pipeline in (
        [KFold(3), {"branch": {"by_metadata": "site", "steps": [{"model": PLSRegression(3)}]}}, {"merge": "concat"}],
        [{"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1}}, KFold(3), {"model": PLSRegression(3)}],
    ):
        result = _run(pipeline, dataset, random_state=0)
        for row in result.predictions.filter_predictions():
            assert not set(row["sample_indices"]) & set(MISSING)
        new = {"X": _features()[MISSING], "metadata": {"site": ["b", "a", "b", "a"]}}
        assert np.isfinite(nirs4all.predict(result, new).y_pred).all()


def test_the_model_of_each_source_predicts_the_rows_without_a_target(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    first, second = rng.normal(size=(40, 10)), rng.normal(size=(40, 6))
    targets = first[:, 0] + second[:, 0]
    targets[[2, 9]] = np.nan
    dataset = SpectroDataset("sources")
    dataset.add_samples([first, second], indexes={"partition": "train"})
    dataset.add_targets(targets)
    names = ["source_0", "source_1"]
    pipeline = [KFold(2), {"branch": {"by_source": True, "steps": {name: [{"model": Ridge()}] for name in names}}}, {"merge": "auto"}]

    result = _run(pipeline, dataset)
    rows = {row["branch_name"]: row for row in result.predictions.filter_predictions(partition="train", fold_id="final")}

    observed = [index for index in range(40) if index not in (2, 9)]
    for name, features in zip(names, (first, second), strict=True):
        reference = Ridge().fit(features[observed], targets[observed]).predict(features[[2, 9]])
        archive = result.export(tmp_path / f"{name}.n4a", source=rows[name])
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, features[[2, 9]]).y_pred), reference, rtol=1e-6)


def test_fold_files_ignore_held_out_samples(tmp_path) -> None:
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([{"train": list(range(30)), "val": list(range(30, 60))},
                                     {"train": list(range(30, 60)), "val": list(range(30))}]))
    result = _run([{"split": str(fold_file)}, {"model": PLSRegression(3)}], _dataset(_features(), _regression_targets()))

    features, targets = _features(), _regression_targets()
    held_out = np.empty(60)
    for train, held in ((range(30), range(30, 60)), (range(30, 60), range(30))):
        fit = [row for row in train if row not in MISSING]
        held_out[held] = np.ravel(PLSRegression(3).fit(features[fit], targets[fit]).predict(features[held]))
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - targets)[OBSERVED] ** 2)), rel=1e-6)
    for row in result.predictions.filter_predictions():
        assert not set(row["sample_indices"]) & set(MISSING)
    final = PLSRegression(3).fit(features[OBSERVED], targets[OBSERVED])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, features[MISSING]).y_pred), np.ravel(final.predict(features[MISSING])), rtol=1e-6)


def test_joined_repetitions_take_the_target_of_the_first_one_or_none() -> None:
    dataset = _dataset(_features(), _regression_targets())
    dataset.add_metadata(pd.DataFrame({"rep": [f"{index // 2:02}" for index in range(60)]}))
    with pytest.warns(UserWarning, match="2 of 30 training rows take no part in the run: 2 without a target"):
        result = _run([{"rep_to_pp": "rep"}, KFold(3), {"model": Ridge()}], dataset)
    joined, first = np.hstack([_features()[::2], _features()[1::2]]), _regression_targets()[::2]
    known = ~np.isnan(first)
    held_out = cross_val_predict(Ridge(), joined[known], first[known], cv=KFold(3))
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - first[known]) ** 2)), rel=1e-6)


def test_successive_models_share_a_fold_file_with_held_out_samples(tmp_path) -> None:
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([{"train": list(range(30)), "val": list(range(30, 60))},
                                     {"train": list(range(30, 60)), "val": list(range(30))}]))
    result = _run([{"split": str(fold_file)}, {"model": PLSRegression(3)}, {"model": Ridge()}], _dataset(_features(), _regression_targets()))

    rows = result.predictions.filter_predictions(partition="val", fold_id="avg")
    assert [sorted(row["sample_indices"]) for row in rows] == [OBSERVED, OBSERVED]


def _new_samples(form: str, tmp_path: Path) -> Any:
    """Sixty labelled training samples and ten new samples without reference values."""
    train, new = _features(), np.random.default_rng(8).normal(size=(10, 24))
    targets = train[:, :3].sum(axis=1)
    if form == "arrays":
        return {"X_train": train, "y_train": targets, "X_test": new}
    if form == "files":
        paths = {}
        for name, block in {"train_x": train, "train_y": targets[:, None], "test_x": new}.items():
            paths[name] = str(tmp_path / f"{name}.csv")
            np.savetxt(paths[name], block, delimiter=";", comments="", header=";".join(f"{1000 + 10 * band}" for band in range(block.shape[1])))
        return DatasetConfigs(paths)
    dataset = _dataset(train, targets)
    for batch in np.split(new, [4] if form == "two batches" else []):
        dataset.add_samples(batch, indexes={"partition": "test"})
    if form == "empty cells":
        dataset.add_targets(np.full(10, np.nan))
    return dataset


@pytest.mark.parametrize("form", ["one batch", "two batches", "empty cells", "arrays", "files"])
def test_a_test_partition_without_targets_is_predicted_and_not_scored(tmp_path: Path, form: str) -> None:
    with pytest.warns(UserWarning) as caught:
        result = _run([KFold(3), StandardScaler(), Ridge()], _new_samples(form, tmp_path), workspace_path=tmp_path / "workspace")
    assert sum("test rows have a target without a value: they are predicted" in str(item.message) for item in caught) == 1
    train = _features().astype(np.float32)
    new = np.random.default_rng(8).normal(size=(10, 24)).astype(np.float32)
    model = make_pipeline(StandardScaler(), Ridge())
    targets = _features()[:, :3].sum(axis=1)
    (row,) = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_allclose(np.ravel(row["y_pred"]), model.fit(train, targets).predict(new), rtol=0, atol=1e-6)
    assert row["test_score"] is None or np.isnan(row["test_score"])
    held_out = cross_val_predict(model, train, targets, cv=KFold(3))
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - targets) ** 2)), abs=1e-6)


def test_targets_that_go_to_earlier_test_samples_are_refused() -> None:
    """The dataset pairs targets and samples by position, so the targets of the training samples go to the test samples."""
    features = np.random.default_rng(7).normal(size=(20, 24))
    dataset = SpectroDataset("test-first")
    dataset.add_samples(features[:10], indexes={"partition": "test"})
    dataset.add_samples(features[10:], indexes={"partition": "train"})
    dataset.add_targets(features[10:, 0])
    with pytest.raises(ValueError, match="no training row can take part in the run: 10 without a target"):
        _run([KFold(3), Ridge()], dataset)
