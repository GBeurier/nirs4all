"""Sample augmentation in DAG-ML's single full-training phase.

Reference scalars belong to the same fixtures, recipes and partitions. The exact
ones are computed with scikit-learn and single n4m roles in float64. The same
computation in float32 gives the scores that SDK 1.10.0 measured. The exclusion
interaction also compares row arrays.
"""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs
from tests._core_reads import score_set

from ._datasets import PARSER_FIXTURES, dataset_path
from ._float32_targets import assert_float64_targets, float32_target_copy

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("with_splitter", [False, True])
def test_public_preprocessing_fits_on_the_training_rows_and_replays(tmp_path, with_splitter: bool) -> None:
    """A step learns from the training rows only, and the archive keeps that fit."""
    path = dataset_path("regression")
    pipeline = [StandardScaler()]
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": Ridge(alpha=1.0)})

    historical_best_rmse = 11.603154866256691
    historical_cv_best_score = 17.793598087067547
    if with_splitter:
        native = nirs4all.run(pipeline, path, save_artifacts=False, verbose=0)
    else:
        with pytest.warns(UserWarning):
            native = nirs4all.run(pipeline, path, save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    scaler = StandardScaler().fit(x_train)
    direct = Ridge(alpha=1.0).fit(scaler.transform(x_train), y_train)
    expected = root_mean_squared_error(y_test, direct.predict(scaler.transform(x_test)))
    other_scaler = StandardScaler().fit(np.vstack([x_train, x_test]))
    other_model = Ridge(alpha=1.0).fit(other_scaler.transform(x_train), y_train)
    other_score = root_mean_squared_error(y_test, other_model.predict(other_scaler.transform(x_test)))
    assert abs(expected - other_score) > 0.01

    assert historical_best_rmse == pytest.approx(expected, abs=1e-5)
    assert native.best_rmse == pytest.approx(expected, abs=1e-5)
    if with_splitter:
        assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-5)

    archive = tmp_path / "fit_scope.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, x_test)
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


def test_public_cv_accepts_consecutive_augmentation_steps() -> None:
    """Two augmentation stages keep native CV scores on the original train rows."""
    path = dataset_path("regression")
    augmentation = {
        "sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1,
            "selection": "all",
            "random_state": 42,
        },
    }
    result = nirs4all.run(
        [augmentation, augmentation, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}],
        path, save_artifacts=False,
    )
    base_count = len(DatasetConfigs(path).get_dataset_at(0).index_column("sample", {"partition": "train"}))
    assert np.isfinite(result.cv_best_score)
    oof_reports = [report for report in score_set(result)["reports"] if report["partition"] == "validation" and report.get("fold_id") == "avg"]
    assert len(oof_reports) == 1
    assert oof_reports[0]["row_count"] == base_count


def test_public_feature_branch_cv_without_refit_matches_legacy() -> None:
    """Feature-merge branch runs fold-local preprocessing without terminal refit."""
    pipeline = [
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": [[roles.SNV()], [StandardScaler()]]},
        {"merge": "features"},
        {"model": PLSRegression(n_components=3)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, refit=False, save_artifacts=False, verbose=0)

    assert native.cv_best_score == pytest.approx(22.163764379113744, rel=1e-6)
    assert native.final is None
    assert {row["partition"] for row in native.predictions.filter_predictions()} == {"train", "val", "test"}


@pytest.mark.parametrize("with_splitter", [False, True])
@pytest.mark.parametrize("augmentation_count", [1, 2])
@pytest.mark.parametrize("dataset_key", ["regression", "multi_distinct"])
def test_pre_augmentation_transform_replays_after_export(tmp_path, with_splitter: bool, augmentation_count: int, dataset_key: str) -> None:
    """A prefix fitted before augmentation must survive .n4a export and prediction."""
    path = dataset_path(dataset_key)
    augmentation = {
        "sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1,
            "selection": "all",
            "random_state": 42,
        },
    }
    pipeline = [roles.SNV(), *([augmentation] * augmentation_count)]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "augmented.n4a"
    result.export(archive)

    dataset = DatasetConfigs(path).get_dataset_at(0)
    held_out = dataset.x({"partition": "test"}, layout="2d", concat_source=False)
    prediction = nirs4all.predict(archive, {"X": held_out} if isinstance(held_out, list) else held_out)
    replay_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred),
    )
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


def test_multisource_balanced_augmentation_is_fold_local_and_exportable(tmp_path) -> None:
    """Fold-local children preserve all source blocks and the exported prefix."""
    path = dataset_path("multi_distinct")
    standard = {
        "sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        },
    }
    balanced = {
        "sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.02)],
            "balance": "y", "max_factor": 1.1, "random_state": 42,
        },
    }
    result = nirs4all.run(
        [roles.SNV(), standard, balanced, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}],
        path, save_artifacts=False,
    )
    archive = tmp_path / "balanced.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, {"X": dataset.x({"partition": "test"}, layout="2d", concat_source=False)})
    replay_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred),
    )
    assert np.isfinite(result.cv_best_score)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_exclusion", [False, True])
def test_repetition_augmentation_keeps_groups_in_native_folds(with_exclusion: bool) -> None:
    """CV never splits replicate rows of one physical sample across fold sides."""
    configs = DatasetConfigs(str(PARSER_FIXTURES["aggregate_mean"]), repetition="sample_id")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = []
    if with_exclusion:
        pipeline.append({"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]})
    pipeline.extend([augmentation, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}])
    result = nirs4all.run(pipeline, configs, save_artifacts=False)
    assert np.isfinite(result.cv_best_score)
    for fold in ("fold0_agg", "fold1_agg", "fold2_agg"):
        (learned,), (judged,) = (result.filter(partition=part, fold_id=fold) for part in ("train", "val"))
        assert len(judged["sample_ids"]) and not set(learned["sample_ids"]) & set(judged["sample_ids"])


def test_repetition_exclusion_without_augmentation_matches_legacy() -> None:
    """Excluded repetition rows leave the grouped CV universe in both engines."""
    source = PARSER_FIXTURES["aggregate_mean"]
    configs = DatasetConfigs(str(source), repetition="sample_id")
    pipeline = [
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=2)},
    ]
    historical_best_rmse, historical_cv_best_score = (1.7542336737091981, 2.7963857007546644)
    native = nirs4all.run(pipeline, configs, save_artifacts=False, verbose=0)
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-9)
    dataset = configs.get_dataset_at(0)
    y, specimens, x_train, y_train, x_test, y_test = (
        np.asarray(values) for values in (
            dataset.y({}).ravel(), dataset.metadata_column("sample_id", {}),
            dataset.x({"partition": "train"}, layout="2d"), dataset.y({"partition": "train"}).ravel(),
            dataset.x({"partition": "test"}, layout="2d"), dataset.y({"partition": "test"}).ravel(),
        )
    )
    assert y.dtype == np.float64
    lower, upper = np.percentile(y_train, [25, 75])
    kept = (y_train >= 2 * lower - upper) & (y_train <= 2 * upper - lower)
    assert not kept.all()
    direct = PLSRegression(n_components=2).fit(x_train[kept], y_train[kept]).predict(x_test).ravel()
    assert native.best_rmse == pytest.approx(root_mean_squared_error(y_test, direct), abs=1e-9)
    # A row names its scans. An aggregated row has one value for each specimen, and names it.
    source_targets = {int(sample): value for sample, value in zip(dataset.index_column("sample", {}), y, strict=True)}
    rows = native.predictions.filter_predictions()
    for row in rows:
        truth = np.ravel(row["y_true"])
        if str(row["fold_id"]).endswith("_agg"):
            assert len(set(row["sample_ids"])) == len(truth)
            np.testing.assert_allclose(truth, [y[specimens == name].mean() for name in row["sample_ids"]], rtol=0, atol=1e-12)
        else:
            np.testing.assert_array_equal(truth, [source_targets[int(sample)] for sample in row["sample_indices"]])
    assert {str(row["fold_id"]).endswith("_agg") for row in rows} == {True, False}


@pytest.mark.parametrize("with_splitter", [False, True])
def test_interleaved_preprocessing_and_augmentation_replays_after_export(tmp_path, with_splitter: bool) -> None:
    """A fitted transform between two augmentation stages survives prediction replay."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation, roles.SNV(), augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "interleaved.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_augmentation_with_duplication_feature_branch_exports(tmp_path, with_splitter: bool) -> None:
    """Feature branch models still fit augmented rows and replay after export."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.extend([
        {"branch": [[roles.SNV()], [StandardScaler()]]},
        {"merge": "features"},
        {"model": PLSRegression(n_components=3)},
    ])
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "branch_augmentation.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_exclude_after_post_augmentation_transform_replays(tmp_path, with_splitter: bool) -> None:
    """An exclusion filter sees transformed spectra and export replays that transform."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation, roles.SNV(), {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "exclude_after_transform.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_augmentation_with_branch_model_mean_fusion(tmp_path, with_splitter: bool) -> None:
    """Each branch model learns every row and its copy, here without noise, and the mean of the models survives export."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.0)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.extend([
        {"branch": [[{"model": PLSRegression(n_components=3)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": "mean"},
    ])
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "fusion_augmentation.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    prediction = nirs4all.predict(archive, x_test)
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, rel=1e-6, abs=1e-6)

    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"}))
    branch_predictions = [model.fit(np.vstack([x_train] * 2), np.vstack([y_train.reshape(-1, 1)] * 2)).predict(x_test).reshape(-1, 1)
                          for model in (PLSRegression(n_components=3), Ridge(alpha=1.0))]
    direct_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.mean(branch_predictions, axis=0))
    assert result.best_rmse == pytest.approx(direct_rmse, rel=1e-6, abs=1e-6)


class NotedPLS(PLSRegression):
    """Note the rows of each fit and of each prediction."""

    fitted: list[tuple[np.ndarray, np.ndarray]] = []
    predicted: list[np.ndarray] = []

    def fit(self, X, y):
        self.fitted.append((np.array(X), np.array(y).ravel()))
        return super().fit(X, y)

    def predict(self, X, copy=True):
        self.predicted.append(np.array(X))
        return super().predict(X, copy)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_augmentation_with_by_metadata_separation_matches_group_oracle(tmp_path, with_splitter: bool, monkeypatch) -> None:
    """Each fanned model fits augmented children only from its metadata partition."""
    configs = DatasetConfigs(str(PARSER_FIXTURES["with_metadata"]))
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.extend([
        {"branch": {"by_metadata": "group", "steps": [{"model": NotedPLS(n_components=3)}]}},
        {"merge": "concat"},
    ])
    NotedPLS.fitted.clear()
    result = nirs4all.run(pipeline, configs, save_artifacts=False)
    dataset = configs.get_dataset_at(0)
    x_train, x_test = (np.asarray(dataset.x({"partition": part}, layout="2d"), dtype=float) for part in ("train", "test"))
    y_train, y_test = (np.ravel(dataset.y({"partition": part})) for part in ("train", "test"))
    groups, asked = (np.asarray(dataset.metadata_column("group", {"partition": part})) for part in ("train", "test"))
    predictions = np.empty(len(y_test))
    for group in np.unique(groups):
        own_x, own_y = x_train[groups == group], y_train[groups == group]
        # The final model of a group learns from its rows, then from one copy of each of them.
        size = len(own_y)
        rows, targets = next((rows, targets) for rows, targets in reversed(NotedPLS.fitted)
                             if len(rows) == 2 * size and np.array_equal(rows[:size], own_x))
        np.testing.assert_array_equal(targets, np.tile(own_y, 2))
        assert 0 < np.abs(rows[size:] - own_x).max() < 0.1
        model = PLSRegression(n_components=3).fit(rows, targets)
        predictions[asked == group] = np.ravel(model.predict(x_test[asked == group]))
    direct_rmse = root_mean_squared_error(y_test, predictions)
    assert np.isfinite(result.cv_best_score)
    assert result.best_rmse == pytest.approx(direct_rmse, abs=1e-9)

    archive = tmp_path / "metadata_augmentation.n4a"
    result.export(archive)
    order = np.arange(len(y_test) - 1, -1, -1)
    fits = len(NotedPLS.fitted)
    replayed = nirs4all.predict(archive, {"X": x_test[order], "metadata": {"group": asked[order]}})
    np.testing.assert_allclose(np.ravel(replayed.y_pred), predictions[order], rtol=0, atol=1e-9)
    assert len(NotedPLS.fitted) == fits, "a prediction fits nothing"
    with pytest.raises(ValueError, match="not-a-trained-group"):
        nirs4all.predict(archive, {"X": x_test, "metadata": {"group": np.full(len(asked), "not-a-trained-group")}})
    with pytest.raises(ValueError, match="metadata.*group"):
        nirs4all.predict(archive, x_test)
    with pytest.raises(ValueError, match="'group' has 11 values for the 12 rows"):
        nirs4all.predict(archive, {"X": x_test, "metadata": {"group": asked[:-1]}})
    with pytest.raises(ValueError, match="has 199 columns and the training data has 200"):
        nirs4all.predict(archive, {"X": x_test[:, :-1], "metadata": {"group": asked}})


@pytest.mark.parametrize("transform", [roles.SNV(), StandardScaler(), PCA(n_components=8)])
def test_fold_local_augmentation_interleaved_with_transform_replays(tmp_path, transform) -> None:
    """Each copy has the target of its row, and the exported model predicts from raw spectra.

    SDK 1.10.0 gave most copies of the first step the target of another row, so its scores were 5.672 (SNV),
    3.755 (StandardScaler) and 4.264 (PCA)."""
    path = str(PARSER_FIXTURES["with_metadata"])
    configs = DatasetConfigs(path)
    balanced = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "balance": "y", "max_factor": 2.0, "random_state": 42,
    }}
    standard = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.02)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [balanced, transform, standard,
                KFold(n_splits=3, shuffle=True, random_state=42),
                {"model": NotedPLS(n_components=3)}]
    NotedPLS.fitted.clear()
    NotedPLS.predicted.clear()
    result = nirs4all.run(pipeline, configs, save_artifacts=False)
    dataset = configs.get_dataset_at(0)
    measured, truth = (np.ravel(dataset.y({"partition": part})) for part in ("train", "test"))

    # The final fit has the measured rows first. The closest measured spectrum names the row of a copy.
    rows, targets = max(NotedPLS.fitted, key=lambda fit: len(fit[1]))
    np.testing.assert_array_equal(targets[:len(measured)], measured)
    origins = np.array([np.argmin(np.sum((rows[:len(measured)] - row) ** 2, axis=1)) for row in rows])
    np.testing.assert_array_equal(targets, measured[origins])
    assert set(np.bincount(origins)) == {2, 3}  # `balance` copies some rows, and `count` copies each one.

    direct = PLSRegression(n_components=3).fit(rows, measured[origins]).predict(NotedPLS.predicted[-1]).ravel()
    (final,) = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_allclose(np.sort(direct), np.sort(np.ravel(final["y_pred"])), rtol=0, atol=1e-9)
    assert result.best_rmse == pytest.approx(np.sqrt(np.mean((np.ravel(final["y_pred"]) - truth) ** 2)), abs=1e-9)

    archive = tmp_path / "fold_local_interleaved.n4a"
    result.export(archive)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    np.testing.assert_allclose(np.ravel(prediction.y_pred), np.ravel(final["y_pred"]), rtol=0, atol=1e-9)
    assert np.isfinite(result.cv_best_score)
    assert_float64_targets(result, path)


def test_multisource_fold_local_interleaved_prefix_replays(tmp_path) -> None:
    """Each source keeps its fold-local preprocessing and the refit export uses raw blocks."""
    path = dataset_path("multi_distinct")
    balanced = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "balance": "y", "max_factor": 1.2, "random_state": 42,
    }}
    standard = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.02)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [roles.SNV(), balanced, StandardScaler(), standard,
                KFold(n_splits=3, shuffle=True, random_state=42),
                {"model": PLSRegression(n_components=3)}]
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "multisource_interleaved.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, {"X": dataset.x({"partition": "test"}, layout="2d", concat_source=False)})
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert np.isfinite(result.cv_best_score)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("placement", ["between", "after_transform"])
def test_fold_local_exclusion_uses_each_fold_and_replays(tmp_path, placement: str) -> None:
    """`exclude` judges the measured rows, removes them with their copies, and keeps every prediction.

    SDK 1.10.0 gave copies the target of another row, so its scores were 19.357 (between) and 19.803 (after_transform)."""

    path = dataset_path("regression")
    balanced = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "balance": "y", "max_factor": 1.2, "random_state": 42,
    }}
    standard = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.02)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    exclusion = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}
    prefix = [balanced, exclusion, standard] if placement == "between" else [balanced, StandardScaler(), exclusion]
    pipeline = [*prefix, KFold(n_splits=3, shuffle=True, random_state=42), {"model": NotedPLS(n_components=3)}]
    NotedPLS.fitted.clear()
    NotedPLS.predicted.clear()
    result = nirs4all.run(pipeline, path, save_artifacts=False)
    archive = tmp_path / "excluded_fold_local.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    measured, truth = (np.ravel(dataset.y({"partition": part})) for part in ("train", "test"))
    low, high = np.percentile(measured, [25, 75])
    kept = measured[(measured >= 2 * low - high) & (measured <= 2 * high - low)]
    rows, targets = max(NotedPLS.fitted, key=lambda fit: len(fit[1]))
    np.testing.assert_array_equal(targets[:len(kept)], kept)
    assert len(targets) > len(kept) < len(measured) and set(targets) == set(kept)
    direct = PLSRegression(n_components=3).fit(rows, targets)
    scores = [root_mean_squared_error(truth, direct.predict(asked)) for asked in NotedPLS.predicted if len(asked) == len(truth)]
    assert any(score == pytest.approx(result.best_rmse, abs=1e-9) for score in scores)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert np.isfinite(result.cv_best_score)
    oof = [report for report in score_set(result)["reports"] if report["partition"] == "validation" and report.get("fold_id") == "avg"]
    assert len(oof) == 1
    assert oof[0]["row_count"] == len(dataset.index_column("sample", {"partition": "train"}))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)
    assert_float64_targets(result, path)


@pytest.mark.parametrize("step", [roles.MSC(), roles.SNV()])
def test_exported_step_before_augmentation_predicts_like_the_run(tmp_path, step) -> None:
    """The exported model gives the predictions of the run and stays affine to explain."""
    path = float32_target_copy(dataset_path("regression"), tmp_path)
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42,
    }}
    result = nirs4all.run([step, augmentation, KFold(3), {"model": PLSRegression(3)}], path, save_artifacts=False, verbose=0)
    held_out = DatasetConfigs(path).get_dataset_at(0).x({"partition": "test"}, layout="2d")
    replay = np.ravel(nirs4all.predict(result.export(tmp_path / "step.n4a"), held_out).y_pred)
    final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_allclose(replay, np.ravel(final["y_pred"]), rtol=0, atol=1e-9)

    linear = nirs4all.run([StandardScaler(), augmentation, KFold(3), {"model": PLSRegression(3)}], path, save_artifacts=False, verbose=0)
    assert nirs4all.explain(linear, held_out, plots_visible=False, verbose=0).kind == "linear_shap"
