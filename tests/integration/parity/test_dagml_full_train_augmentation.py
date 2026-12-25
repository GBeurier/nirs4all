"""Sample augmentation in DAG-ML's single full-training phase.

Reference scalars were measured with SDK 1.10.0 on the same fixtures, recipes
and partitions. The exclusion interaction still compares historical row arrays.
SDK 1.10.0 stored regression targets as float32: exact references are compared
with a run on float32-rounded target copies, and the run on the source files
must keep its float64 targets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.pipeline.dagml.run_paths import _apply_sample_augmentation
from tests._historical_snv import HistoricalSNV

from ._datasets import PARSER_FIXTURES, dataset_path
from ._float32_targets import assert_complete_oof_rows, assert_float64_targets, float32_target_copy

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("fit_on_all", [None, False, True])
@pytest.mark.parametrize("with_splitter", [False, True])
def test_public_preprocessing_fit_scope_matches_legacy_and_replays(tmp_path, fit_on_all: bool | None, with_splitter: bool) -> None:
    """Only the explicit opt-in fits on train and test, and the archive keeps that fit."""
    path = dataset_path("regression")
    preprocessing = StandardScaler() if fit_on_all is None else {"preprocessing": StandardScaler(), "fit_on_all": fit_on_all}
    pipeline = [preprocessing]
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": Ridge(alpha=1.0)})

    historical_best_rmse = 11.44329653747255 if fit_on_all else 11.599931493096468
    historical_cv_best_score = 17.791229933560754
    if with_splitter:
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    scaler = StandardScaler().fit(np.vstack([x_train, x_test]) if fit_on_all else x_train)
    direct = Ridge(alpha=1.0).fit(scaler.transform(x_train), y_train)
    expected = root_mean_squared_error(y_test, direct.predict(scaler.transform(x_test)))
    other_scaler = StandardScaler().fit(x_train if fit_on_all else np.vstack([x_train, x_test]))
    other_model = Ridge(alpha=1.0).fit(other_scaler.transform(x_train), y_train)
    other_score = root_mean_squared_error(y_test, other_model.predict(other_scaler.transform(x_test)))
    assert abs(expected - other_score) > 0.01

    assert native.execution_engine == "dag-ml"
    assert historical_best_rmse == pytest.approx(expected, abs=1e-5)
    assert native.best_rmse == pytest.approx(expected, abs=1e-5)
    if with_splitter:
        # Even an explicit full-data refit must leave validation rows out of CV.
        assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-5)
    node_results = [frame.get("result", frame) for frame in native._dagml_node_results]
    if fit_on_all is True and not with_splitter:
        assert any(
            "allow_fit_cv_all_observations_view" in frame["lineage"]["unsafe_flags"]
            for frame in node_results if "lineage" in frame
        )
    else:
        assert all(not frame["lineage"]["unsafe_flags"] for frame in node_results if "lineage" in frame)

    archive = tmp_path / f"fit_scope_{fit_on_all}_{with_splitter}.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, x_test)
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("all_first", [False, True])
def test_public_mixed_preprocessing_fit_scopes_preserve_each_node(tmp_path, all_first: bool) -> None:
    """Each transform consumes its predecessor's fitted output and keeps its own fit cohort."""
    path = dataset_path("regression")
    all_step = {"preprocessing": StandardScaler(), "fit_on_all": True}
    local_step = MinMaxScaler()
    pipeline = [all_step, local_step] if all_first else [local_step, all_step]
    pipeline += [KFold(n_splits=2, shuffle=True, random_state=42), {"model": Ridge(alpha=1.0)}]

    historical_best_rmse = {
        False: 11.442605135207343,
        True: 14.9619583936933,
    }[all_first]
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    if all_first:
        first = StandardScaler().fit(np.vstack([x_train, x_test]))
        second = MinMaxScaler().fit(first.transform(x_train))
    else:
        first = MinMaxScaler().fit(x_train)
        second = StandardScaler().fit(first.transform(np.vstack([x_train, x_test])))
    direct = Ridge(alpha=1.0).fit(second.transform(first.transform(x_train)), y_train)
    expected = root_mean_squared_error(y_test, direct.predict(second.transform(first.transform(x_test))))

    assert historical_best_rmse == pytest.approx(expected, abs=1e-5)
    assert native.best_rmse == pytest.approx(expected, abs=1e-5)
    native.export(tmp_path / "mixed_fit_scopes.n4a")
    replay = nirs4all.predict(tmp_path / "mixed_fit_scopes.n4a", x_test)
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("with_splitter", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_public_multisource_fit_on_all_fits_each_source_and_replays(tmp_path, with_splitter: bool, chained: bool) -> None:
    """A width-changing transform fits each source on all base observations."""
    path = dataset_path("multi")
    pipeline = [{"preprocessing": PCA(n_components=3), "fit_on_all": True}]
    if chained:
        pipeline.append(MinMaxScaler())
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": Ridge(alpha=1.0)})

    historical_best_rmse = {
        (False, False): 21.09509399653522,
        (False, True): 21.095094719868747,
        (True, False): 20.920919566029628,
        (True, True): 20.9209210247407,
    }[chained, with_splitter]
    if with_splitter:
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    train_blocks = [np.asarray(block).reshape(len(y_train), -1) for block in dataset.x({"partition": "train"}, "3d", concat_source=False)]
    test_blocks = [np.asarray(block).reshape(len(y_test), -1) for block in dataset.x({"partition": "test"}, "3d", concat_source=False)]
    transformers = [PCA(n_components=3).fit(np.vstack([train, test])) for train, test in zip(train_blocks, test_blocks, strict=True)]
    train_transformed = [transformer.transform(block) for transformer, block in zip(transformers, train_blocks, strict=True)]
    test_transformed = [transformer.transform(block) for transformer, block in zip(transformers, test_blocks, strict=True)]
    if chained:
        local_steps = [MinMaxScaler().fit(block) for block in train_transformed]
        train_transformed = [step.transform(block) for step, block in zip(local_steps, train_transformed, strict=True)]
        test_transformed = [step.transform(block) for step, block in zip(local_steps, test_transformed, strict=True)]
    x_train = np.hstack(train_transformed)
    x_test = np.hstack(test_transformed)
    direct = Ridge(alpha=1.0).fit(x_train, y_train)
    expected = root_mean_squared_error(y_test, direct.predict(x_test))

    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-5)
    assert native.best_rmse == pytest.approx(expected, abs=1e-5)
    archive = tmp_path / "multisource_fit_on_all.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("with_splitter", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_public_multisource_fit_on_all_fits_each_different_source_and_replays(tmp_path, with_splitter: bool, chained: bool) -> None:
    """A width-changing transform fits each source on all base observations."""
    path = dataset_path("multi_distinct")
    pipeline = [{"preprocessing": PCA(n_components=3), "fit_on_all": True}]
    if chained:
        pipeline.append(MinMaxScaler())
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": Ridge(alpha=1.0)})

    if with_splitter:
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    train_blocks = [np.asarray(block).reshape(len(y_train), -1) for block in dataset.x({"partition": "train"}, "3d", concat_source=False)]
    test_blocks = [np.asarray(block).reshape(len(y_test), -1) for block in dataset.x({"partition": "test"}, "3d", concat_source=False)]
    transformers = [PCA(n_components=3).fit(np.vstack([train, test])) for train, test in zip(train_blocks, test_blocks, strict=True)]
    train_transformed = [transformer.transform(block) for transformer, block in zip(transformers, train_blocks, strict=True)]
    test_transformed = [transformer.transform(block) for transformer, block in zip(transformers, test_blocks, strict=True)]
    if chained:
        local_steps = [MinMaxScaler().fit(block) for block in train_transformed]
        train_transformed = [step.transform(block) for step, block in zip(local_steps, train_transformed, strict=True)]
        test_transformed = [step.transform(block) for step, block in zip(local_steps, test_transformed, strict=True)]
    x_train = np.hstack(train_transformed)
    x_test = np.hstack(test_transformed)
    direct = Ridge(alpha=1.0).fit(x_train, y_train)
    expected = root_mean_squared_error(y_test, direct.predict(x_test))

    assert native.best_rmse == pytest.approx(expected, abs=1e-5)
    archive = tmp_path / "multisource_fit_on_all.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


def test_public_multiblock_fit_on_all_keeps_fitted_source_chains(tmp_path) -> None:
    """An intermediate-fusion model receives each source's global-fit scaler."""
    source = dataset_path("multi")
    path = float32_target_copy(source, tmp_path)
    pipeline = [
        {"preprocessing": StandardScaler(), "fit_on_all": True},
        KFold(n_splits=2, shuffle=True, random_state=42),
        {"model": roles.MBPLS(n_components=2, standardize=True)},
    ]
    historical_best_rmse, historical_cv_best_score = (20.344177813854234, 23.59114402726616)
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-8)
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-8)

    archive = tmp_path / "multiblock_fit_on_all.n4a"
    native.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(replay.y_pred))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-8)
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False, verbose=0), source)


def test_public_multiblock_fit_on_all_matches_direct_mbpls_on_different_sources(tmp_path) -> None:
    """An intermediate-fusion model receives each source's global-fit scaler."""
    source = dataset_path("multi_distinct")
    path = float32_target_copy(source, tmp_path)
    pipeline = [
        {"preprocessing": StandardScaler(), "fit_on_all": True},
        KFold(n_splits=2, shuffle=True, random_state=42),
        {"model": roles.MBPLS(n_components=2, standardize=True)},
    ]
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)

    dataset = DatasetConfigs(path).get_dataset_at(0)
    y_train, y_test = (np.asarray(dataset.y({"partition": part})).ravel() for part in ("train", "test"))
    train_blocks, test_blocks = (dataset.x({"partition": part}, "2d", concat_source=False) for part in ("train", "test"))
    scalers = [StandardScaler().fit(np.vstack(pair)) for pair in zip(train_blocks, test_blocks, strict=True)]
    x_train, x_test = (
        np.hstack([scaler.transform(block) for scaler, block in zip(scalers, blocks, strict=True)])
        for blocks in (train_blocks, test_blocks)
    )

    def direct(fit_rows, query):
        model = roles.MBPLS(n_components=2, standardize=True)
        model.fit(x_train[fit_rows], y_train[fit_rows], blocks=[block.shape[1] for block in train_blocks])
        return np.asarray(model.predict(query)).ravel()

    held_out = np.empty(len(y_train))
    for fit_rows, valid_rows in KFold(n_splits=2, shuffle=True, random_state=42).split(x_train):
        held_out[valid_rows] = direct(fit_rows, x_train[valid_rows])
    assert native.best_rmse == pytest.approx(root_mean_squared_error(y_test, direct(np.arange(len(y_train)), x_test)), abs=1e-5)
    assert native.cv_best_score == pytest.approx(root_mean_squared_error(y_train, held_out), abs=1e-5)

    archive = tmp_path / "multiblock_fit_on_all.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(replay.y_pred))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-8)
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False, verbose=0), source)


def test_public_fit_on_all_after_sample_augmentation_includes_children(tmp_path) -> None:
    """An all-observation transform sees test rows and earlier augmented train rows."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [
        augmentation,
        {"preprocessing": StandardScaler(), "fit_on_all": True},
        KFold(n_splits=2, shuffle=True, random_state=42),
        {"model": Ridge(alpha=1.0)},
    ]
    historical_best_rmse = 11.481386462767546
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)

    dataset = DatasetConfigs(path).get_dataset_at(0)
    _apply_sample_augmentation(augmentation, dataset)
    x_fit = np.asarray(dataset.x({}, layout="2d", include_augmented=True))
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d", include_augmented=True))
    y_train = np.asarray(dataset.y({"partition": "train"}, include_augmented=True))
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    scaler = StandardScaler().fit(x_fit)
    direct = Ridge(alpha=1.0).fit(scaler.transform(x_train), y_train)
    expected = root_mean_squared_error(y_test, direct.predict(scaler.transform(x_test)))
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-5)
    assert native.best_rmse == pytest.approx(expected, abs=1e-5)

    archive = tmp_path / "fit_on_all_after_augmentation.n4a"
    native.export(archive)
    replay = nirs4all.predict(archive, x_test)
    assert root_mean_squared_error(y_test, np.asarray(replay.y_pred)) == pytest.approx(expected, abs=1e-5)


def test_public_fit_on_all_after_fold_local_augmentation_refits_original_pool(tmp_path) -> None:
    """CV augmentation passes use a stable base, so refit does not inherit their children."""
    source = PARSER_FIXTURES["with_metadata"]
    path = float32_target_copy(source, tmp_path)
    balanced = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "balance": "y", "max_factor": 2.0, "random_state": 42,
    }}
    pipeline = [
        balanced,
        {"preprocessing": StandardScaler(), "fit_on_all": True},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)},
    ]
    historical_best_rmse = 5.274594256696754
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-8)
    assert np.isfinite(native.cv_best_score)

    archive = tmp_path / "fold_local_fit_on_all.n4a"
    native.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(replay.y_pred))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-8)
    assert_float64_targets(nirs4all.run(pipeline, str(source), engine="dag-ml", save_artifacts=False, verbose=0), source)


@pytest.mark.parametrize("augmentation_count", [1, 2])
@pytest.mark.parametrize("in_process", [True], ids=["in_process"])
def test_augmentation_without_splitter_trains_and_scores_augmented_children(
    augmentation_count: int, in_process: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real controller and native REFIT both score the augmented train cohort."""
    path = dataset_path("regression")
    if not in_process:
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if in_process else "0")
    augmentation = {
        "sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1,
            "selection": "all",
            "random_state": 42,
        },
    }
    augmentations = [augmentation] * augmentation_count
    with pytest.warns(NoSplitEvaluationWarning):
        result = nirs4all.run(
            [*augmentations, {"model": PLSRegression(n_components=3)}],
            path, engine="dag-ml", save_artifacts=False,
        )

    # Reproduce the controller's augmented fit pool with the same seed, then fit sklearn directly.
    dataset = DatasetConfigs(path).get_dataset_at(0)
    for step in augmentations:
        _apply_sample_augmentation(step, dataset)
    train_all = dataset.index_column("sample", {"partition": "train"})
    origins = dataset.index_column("origin", {"partition": "train"})
    base_train = [sample for sample, origin in zip(train_all, origins, strict=True) if sample == origin]
    assert len(train_all) > len(base_train)
    direct = PLSRegression(n_components=3).fit(
        np.asarray(dataset.x_rows(train_all, layout="2d")),
        np.asarray(dataset.y({"partition": "train"}, include_augmented=True)),
    )
    expected_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})),
        direct.predict(np.asarray(dataset.x({"partition": "test"}, layout="2d"))),
    )
    assert result.best_rmse == pytest.approx(expected_rmse, abs=1e-9)
    assert result.execution_engine == "dag-ml"
    assert np.isnan(result.cv_best_score)
    assert {frame["lineage"]["phase"] for frame in result._dagml_node_results} == {"REFIT"}
    train_reports = [report for report in result._dagml_score_set["reports"] if report["partition"] == "final"]
    assert len(train_reports) == 1
    assert train_reports[0]["row_count"] == len(train_all)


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
        path, engine="dag-ml", save_artifacts=False,
    )
    base_count = len(DatasetConfigs(path).get_dataset_at(0).index_column("sample", {"partition": "train"}))
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    oof_reports = [report for report in result._dagml_score_set["reports"] if report["partition"] == "validation" and report.get("fold_id") == "avg"]
    assert len(oof_reports) == 1
    assert oof_reports[0]["row_count"] == base_count


@pytest.mark.parametrize("with_splitter", [False, True])
@pytest.mark.parametrize("mechanism", ["in_process"])
def test_public_augmentation_operator_generator_matches_legacy_and_replays(
    tmp_path, monkeypatch: pytest.MonkeyPatch, with_splitter: bool, mechanism: str,
) -> None:
    """Generated refits export independently when no validation can rank them."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
    pipeline = [
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        # The measured score of 1.10 has the float32 rounding of its SNV. The next test runs roles.SNV with a splitter.
        {"_or_": [HistoricalSNV() if with_splitter else roles.SNV(), StandardScaler()]},
    ]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})

    if with_splitter:
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
        assert native.cv_best_score == pytest.approx(21.598570312679257, abs=1e-9)
        variants = {report["variant_id"] for report in native._dagml_score_set["reports"]
                    if report["partition"] == "validation" and report.get("variant_id")}
        assert len(variants) == 2
        assert native.best_rmse == pytest.approx(17.084351194267626, abs=1e-9)
        exportable = (native,)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
        assert native.best == {}
        assert np.isnan(native.cv_best_score) and np.isnan(native.best_rmse)
        with pytest.raises(ValueError, match="Cannot identify the source run"):
            native.export(tmp_path / "unranked.n4a")
        exportable = native.runs
        assert len(exportable) == 2
        assert all(np.isnan(run.cv_best_score) and np.isfinite(run.best_rmse) for run in exportable)
        assert {info["evaluation"]["test_used_for_selection"] for run in exportable for info in run.per_dataset.values()} == {False}
    assert native.execution_engine == "dag-ml"

    dataset = DatasetConfigs(path).get_dataset_at(0)
    held_out = dataset.x({"partition": "test"}, layout="2d")
    y_test = np.asarray(dataset.y({"partition": "test"}))
    for index, result in enumerate(exportable):
        archive = tmp_path / f"augmentation_generator_{index}.n4a"
        result.export(archive)
        prediction = nirs4all.predict(archive, held_out)
        replay_rmse = root_mean_squared_error(y_test, np.asarray(prediction.y_pred))
        assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)
    current = nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False, verbose=0)
    assert_float64_targets(current, source)
    if with_splitter:
        assert_complete_oof_rows(current, source, variants=2)


def test_a_choice_of_methods_and_sklearn_after_an_augmentation_matches_numpy(tmp_path) -> None:
    """The rows of the augmentation are read from the SDK. NumPy and scikit-learn compute the rest in float64."""
    path = float32_target_copy(dataset_path("regression"), tmp_path)
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42,
    }}
    folds = KFold(n_splits=3, shuffle=True, random_state=42)
    result = nirs4all.run([augmentation, {"_or_": [roles.SNV(), StandardScaler()]}, folds, {"model": PLSRegression(n_components=3)}],
                          path, engine="dag-ml", save_artifacts=False, verbose=0)

    dataset = DatasetConfigs(path).get_dataset_at(0)
    _apply_sample_augmentation(augmentation, dataset)
    samples, origins = (np.asarray(dataset.index_column(name, {"partition": "train"})) for name in ("sample", "origin"))
    x = np.asarray(dataset.x_rows(samples.tolist(), layout="2d"), dtype=float)
    y = np.asarray(dataset.y({"partition": "train"}, include_augmented=True), dtype=float).ravel()
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"), dtype=float)
    y_test = np.asarray(dataset.y({"partition": "test"}), dtype=float).ravel()

    def snv(rows: np.ndarray) -> np.ndarray:
        return (rows - rows.mean(axis=1, keepdims=True)) / rows.std(axis=1, keepdims=True)

    measured = np.flatnonzero(samples == origins)
    scores = {}
    for name, steps in {"snv": [], "scaler": [StandardScaler()]}.items():
        def predict(rows: np.ndarray, new: np.ndarray, name=name, steps=steps) -> np.ndarray:
            fit_x, new_x = (snv(x[rows]), snv(new)) if name == "snv" else (x[rows], new)
            return np.ravel(make_pipeline(*steps, PLSRegression(n_components=3)).fit(fit_x, y[rows]).predict(new_x))

        errors = [y[measured[held_out]] - predict(np.flatnonzero(np.isin(origins, samples[measured[train]])), x[measured[held_out]])
                  for train, held_out in folds.split(measured)]
        scores[name] = (np.sqrt(np.mean(np.concatenate(errors) ** 2)), root_mean_squared_error(y_test, predict(np.arange(len(x)), x_test)))
    assert scores["snv"][0] < scores["scaler"][0]
    assert result.execution_lane == "mixed"
    assert (result.cv_best_score, result.best_rmse) == pytest.approx(scores["snv"], abs=1e-9)
    result.export(tmp_path / "choice.n4a")
    replay = nirs4all.predict(tmp_path / "choice.n4a", x_test)
    assert root_mean_squared_error(y_test, np.ravel(replay.y_pred)) == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("placement", ["before", "between"])
@pytest.mark.parametrize("mechanism", ["in_process"])
def test_public_generator_before_augmentation_matches_legacy_and_replays(
    tmp_path, monkeypatch: pytest.MonkeyPatch, placement: str, mechanism: str,
) -> None:
    """Each pre-augmentation choice gets its own spectra, native score and replay chain."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    choice = {"_or_": [roles.SNV(), StandardScaler()]}
    prefix = [choice, augmentation] if placement == "before" else [augmentation, choice, augmentation]
    pipeline = [*prefix, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}]
    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
    historical_best_rmse, historical_cv_best_score = {
        'before': (17.073659254477846, 21.593614812701713),
        'between': (17.08118759892793, 21.61989487676581),
    }[placement]
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)

    assert native.execution_engine == "dag-ml"
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-9)
    variants = {report["variant_id"] for report in native._dagml_score_set["reports"]
                if report["partition"] == "validation" and report.get("variant_id")}
    assert len(variants) == 2

    archive = tmp_path / "pre_augmentation_generator.n4a"
    native.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred),
    )
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-9)
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False, verbose=0), source)


@pytest.mark.parametrize("generator_position", ["none", "before", "after"])
@pytest.mark.parametrize("mechanism", ["in_process"])
def test_public_augmented_cv_without_refit_matches_legacy(
    tmp_path, monkeypatch: pytest.MonkeyPatch, generator_position: str, mechanism: str,
) -> None:
    """Augmented CV retains every OOF choice and never fits a terminal model."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    choice = {"_or_": [roles.SNV(), StandardScaler()]}
    prefix = ([choice] if generator_position == "before" else []) + [augmentation]
    if generator_position == "after":
        prefix.append(choice)
    pipeline = [*prefix, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}]
    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
    historical_cv_best_score = {
        'after': 21.598570312679257,
        'before': 21.593614812701713,
        'none': 22.621029791207636,
    }[generator_position]
    native = nirs4all.run(pipeline, path, engine="dag-ml", refit=False, save_artifacts=False, verbose=0)

    assert native.execution_engine == "dag-ml"
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-9)
    assert native._dagml_refit_artifacts == []
    assert {row["partition"] for row in native.predictions.filter_predictions()} == {"train", "val", "test"}
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT"
               for frame in native._dagml_node_results)
    if generator_position != "none":
        variants = {report["variant_id"] for report in native._dagml_score_set["reports"]
                    if report["partition"] == "validation" and report.get("variant_id")}
        assert len(variants) == 2
    current = nirs4all.run(pipeline, source, engine="dag-ml", refit=False, save_artifacts=False, verbose=0)
    assert_float64_targets(current, source)
    assert_complete_oof_rows(current, source, variants=1 if generator_position == "none" else 2)


@pytest.mark.parametrize("with_augmentation", [False, True])
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_public_feature_branch_cv_without_refit_matches_legacy(
    monkeypatch: pytest.MonkeyPatch, with_augmentation: bool, mechanism: str,
) -> None:
    """Feature-merge branch runs fold-local preprocessing without terminal refit."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    pipeline: list[Any] = []
    if with_augmentation:
        pipeline.append({"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }})
    pipeline.extend([
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": [[roles.SNV()], [StandardScaler()]]},
        {"merge": "features"},
        {"model": PLSRegression(n_components=3)},
    ])
    path = dataset_path("regression")
    historical_cv_best_score = {
        False: 22.163764379113744,
        True: 22.181268876631865,
    }[with_augmentation]
    native = nirs4all.run(pipeline, path, engine="dag-ml", refit=False, save_artifacts=False, verbose=0)

    assert native.cv_best_score == pytest.approx(historical_cv_best_score, rel=1e-6)
    assert native._dagml_refit_artifacts == []
    assert {row["partition"] for row in native.predictions.filter_predictions()} == {"train", "val", "test"}
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT"
               for frame in native._dagml_node_results)


@pytest.mark.parametrize("prefix_kind", ["y_processing", "feature_augmentation", "tag"])
@pytest.mark.parametrize("with_splitter", [False, True])
def test_legacy_prefix_before_sample_augmentation_runs_and_replays(tmp_path, prefix_kind: str, with_splitter: bool) -> None:
    """A structured prefix keeps its legacy result and an exportable native refit."""
    path = str(PARSER_FIXTURES["with_metadata"])
    prefix = {
        "y_processing": {"y_processing": StandardScaler()},
        "feature_augmentation": {"feature_augmentation": [roles.SNV()]},
        "tag": {"tag": NativeRoleFilter(roles.YOutlierFilter(method="iqr", threshold=2.5), tag_name="out")},
    }[prefix_kind]
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [prefix, augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=2, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=2)})

    historical_best_rmse = {
        'feature_augmentation': 2.3327419937353175,
        'tag': 2.1537316737627736,
        'y_processing': 2.153731491348886,
    }[prefix_kind]
    if with_splitter:
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.execution_engine == "dag-ml"
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-5)

    archive = tmp_path / f"{prefix_kind}.n4a"
    native.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(replay.y_pred))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-9)


def test_splitter_before_sample_augmentation_matches_legacy_and_replays(tmp_path) -> None:
    """The splitter may be declared before the train-only sample augmentation."""
    source = PARSER_FIXTURES["with_metadata"]
    path = float32_target_copy(source, tmp_path)
    splitter = KFold(n_splits=2, shuffle=True, random_state=42)
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    model = {"model": PLSRegression(n_components=2)}
    pipeline = [splitter, augmentation, model]
    historical_best_rmse = 2.1537316737627736
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    canonical = nirs4all.run([augmentation, splitter, model], path, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.execution_engine == "dag-ml"
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert native.cv_best_score == pytest.approx(canonical.cv_best_score, abs=1e-9)

    archive = tmp_path / "splitter_before_augmentation.n4a"
    native.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(replay.y_pred))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-9)
    assert_float64_targets(nirs4all.run(pipeline, str(source), engine="dag-ml", save_artifacts=False, verbose=0), source)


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
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    archive = tmp_path / "augmented.n4a"
    result.export(archive)

    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred),
    )
    assert result.execution_engine == "dag-ml"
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
        path, engine="dag-ml", save_artifacts=False,
    )
    archive = tmp_path / "balanced.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred),
    )
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("exclude_first", [False, True])
@pytest.mark.parametrize("with_splitter", [False, True])
def test_public_exclusion_and_augmentation_compose(tmp_path, exclude_first: bool, with_splitter: bool) -> None:
    """Excluded physical rows leave the augmented fit pool without changing legacy predictions."""
    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    exclusion = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}
    pipeline = [exclusion, augmentation] if exclude_first else [augmentation, exclusion]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.append({"model": PLSRegression(n_components=3)})

    # Exact scores and arrays from the SDK 1.10.0 runs of the four frozen recipes.
    references = json.loads((Path(__file__).parent / "fixtures" / "exclusion_augmentation_reference.json").read_text(encoding="utf-8"))
    historical = references[f"{with_splitter}-{exclude_first}"]
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    assert result.execution_engine == "dag-ml"
    assert result.best_rmse == pytest.approx(historical["best_rmse"], abs=1e-8)
    if with_splitter:
        assert result.cv_best_score == pytest.approx(historical["cv_best_score"], abs=1e-8)
    augmented = DatasetConfigs(path).get_dataset_at(0)
    _apply_sample_augmentation(augmentation, augmented)
    full_augmented_count = len(augmented.index_column("sample", {"partition": "train"}))
    final_fit = next(report for report in result._dagml_score_set["reports"] if report["partition"] == "final")
    # The excluded cohort can still exceed the original base count after child
    # generation. Compare against the actual unfiltered augmented universe.
    assert 0 < final_fit["row_count"] < full_augmented_count
    native_rows = result.predictions.filter_predictions()
    legacy_rows = historical["rows"]
    for native in (row for row in native_rows if row["partition"] == "test"):
        matching = [row for row in legacy_rows if row["partition"] == "test"
                    and (not with_splitter or str(row["fold_id"]) == str(native["fold_id"]))]
        assert matching
        assert list(native["sample_indices"]) == list(matching[0]["sample_indices"])
        np.testing.assert_allclose(np.asarray(native["y_pred"]).ravel(),
                                   np.asarray(matching[0]["y_pred"]).ravel(), atol=1e-8)
    if with_splitter:
        original_targets = np.asarray(DatasetConfigs(path).get_dataset_at(0).y({})).ravel()
        for fold_id in range(3):
            native_val = next(row for row in native_rows if row["partition"] == "val"
                              and str(row["fold_id"]) == str(fold_id))
            legacy_val = next(row for row in legacy_rows if row["partition"] == "val"
                              and str(row["fold_id"]) == str(fold_id))
            # Legacy stores compacted row positions after exclusion. DAG keeps
            # physical dataset IDs, whose targets attest the actual fold cohort.
            np.testing.assert_allclose(np.asarray(native_val["y_true"]).ravel(),
                                       original_targets[np.asarray(native_val["sample_indices"], dtype=int)])
            np.testing.assert_allclose(np.asarray(native_val["y_true"]).ravel(),
                                       np.asarray(legacy_val["y_true"]).ravel())
            np.testing.assert_allclose(np.asarray(native_val["y_pred"]).ravel(),
                                       np.asarray(legacy_val["y_pred"]).ravel(), atol=1e-8)
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False), source)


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
    result = nirs4all.run(pipeline, configs, engine="dag-ml", save_artifacts=False)
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)


def test_repetition_exclusion_without_augmentation_matches_legacy(tmp_path) -> None:
    """Excluded repetition rows leave the grouped CV universe in both engines."""
    source = PARSER_FIXTURES["aggregate_mean"]
    configs = DatasetConfigs(float32_target_copy(source, tmp_path), repetition="sample_id")
    pipeline = [
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=2)},
    ]
    historical_best_rmse, historical_cv_best_score = (1.754233278063692, 2.7963861864420307)
    native = nirs4all.run(pipeline, configs, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.execution_engine == "dag-ml"
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-9)
    current_configs = DatasetConfigs(str(source), repetition="sample_id")
    current = nirs4all.run(pipeline, current_configs, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = current_configs.get_dataset_at(0)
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
    assert current.best_rmse == pytest.approx(root_mean_squared_error(y_test, direct), abs=1e-9)
    # A scan row names its physical scans. An aggregated row has one value per
    # specimen, so it has no physical scan identity.
    source_targets = {int(sample): value for sample, value in zip(dataset.index_column("sample", {}), y, strict=True)}
    specimen_means = {np.mean(y[specimens == name]) for name in set(specimens)}
    rows = current.predictions.filter_predictions(load_arrays=True)
    for row in rows:
        truth = np.ravel(row["y_true"])
        if str(row["fold_id"]).endswith("_agg"):
            assert len(row["sample_indices"]) == 0
            assert all(min(abs(value - mean) for mean in specimen_means) < 1e-12 for value in truth)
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
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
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
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    archive = tmp_path / "branch_augmentation.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_merged_methods_branches_learn_from_the_augmented_rows(tmp_path, with_splitter: bool) -> None:
    """Every branch and the model learn from the training rows and their noisy copies, and from no other row."""
    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.normal(size=(60, 30)), axis=1) / 5 + 2).astype(np.float32)
    y = x[:, 5] - 0.5 * x[:, 20] + rng.normal(scale=0.1, size=60)
    train, test = np.arange(48), np.arange(48, 60)
    noisy = roles.GaussianNoise(sigma=0.05, seed=7).augment(x[train].astype(np.float64)).astype(np.float32)

    def oracle(fit: np.ndarray, evaluate: np.ndarray) -> np.ndarray:
        rows, targets = np.vstack([x[fit], noisy[fit]]).astype(np.float64), np.tile(y[fit], 2)
        scaler = StandardScaler().fit(rows)
        model = PLSRegression(3).fit(np.hstack([roles.SNV().fit_transform(rows), scaler.transform(rows)]), targets)
        points = x[evaluate].astype(np.float64)
        return np.ravel(model.predict(np.hstack([roles.SNV().fit_transform(points), scaler.transform(points)])))

    folds = KFold(3, shuffle=True, random_state=42)
    pipeline = [{"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05, seed=7)], "count": 1, "selection": "all"}},
                *([folds] if with_splitter else []), {"branch": [[roles.SNV()], [StandardScaler()]]}, {"merge": "features"}, {"model": PLSRegression(3)}]
    with nirs4all.run(pipeline, (x, y, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = {(row["partition"], str(row["fold_id"])): row for row in result.predictions.to_dicts()}
        for fold, (fit, validation) in enumerate(folds.split(x[train]) if with_splitter else []):
            row = rows["val", str(fold)]
            expected = dict(zip(validation, oracle(fit, validation), strict=True))
            np.testing.assert_allclose(np.ravel(row["y_pred"]), [expected[index] for index in row["sample_indices"]], atol=1e-6)
        np.testing.assert_allclose(np.ravel(rows["test", "final"]["y_pred"]), oracle(train, test), atol=1e-6)
        archive = result.export(tmp_path / "branches.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[test]).y_pred), oracle(train, test), atol=1e-6)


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
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    archive = tmp_path / "exclude_after_transform.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("with_splitter", [False, True])
def test_augmentation_with_branch_model_mean_fusion(tmp_path, with_splitter: bool) -> None:
    """Branch-local models fit augmented rows and their mean survives export."""
    path = dataset_path("regression")
    augmentation = {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 1, "selection": "all", "random_state": 42,
    }}
    pipeline = [augmentation]
    if with_splitter:
        pipeline.append(KFold(n_splits=3, shuffle=True, random_state=42))
    pipeline.extend([
        {"branch": [[{"model": PLSRegression(n_components=3)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": "mean"},
    ])
    if with_splitter:
        result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    archive = tmp_path / "fusion_augmentation.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    prediction = nirs4all.predict(archive, x_test)
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert replay_rmse == pytest.approx(result.best_rmse, rel=1e-6, abs=1e-6)

    _apply_sample_augmentation(augmentation, dataset)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d", include_augmented=True))
    y_train = np.asarray(dataset.y({"partition": "train"}, include_augmented=True))
    branch_predictions = [model.fit(x_train, y_train).predict(x_test).reshape(-1, 1)
                          for model in (PLSRegression(n_components=3), Ridge(alpha=1.0))]
    direct_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.mean(branch_predictions, axis=0))
    assert result.best_rmse == pytest.approx(direct_rmse, rel=1e-6, abs=1e-6)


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
        {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=3)}]}},
        {"merge": "concat"},
    ])
    if with_splitter:
        result = nirs4all.run(pipeline, configs, engine="dag-ml", save_artifacts=False)
    else:
        with pytest.warns(NoSplitEvaluationWarning):
            result = nirs4all.run(pipeline, configs, engine="dag-ml", save_artifacts=False)

    dataset = configs.get_dataset_at(0)
    original_ids = [int(value) for value in dataset.index_column("sample", {})]
    original_groups = dict(zip(original_ids, dataset.metadata_column("group", {}, include_augmented=False), strict=True))
    _apply_sample_augmentation(augmentation, dataset)
    samples = [int(value) for value in dataset.index_column("sample", {})]
    origins = [int(value) for value in dataset.index_column("origin", {})]
    base = [sample for sample, origin in zip(samples, origins, strict=True) if sample == origin]
    assert base == original_ids, "augmentation must preserve the physical base sample IDs"
    base_group = dict(zip(base, dataset.metadata_column("group", {"sample": base}, include_augmented=False), strict=True))
    assert base_group == original_groups
    group_of = {sample: base_group[origin] for sample, origin in zip(samples, origins, strict=True)}
    assert len(samples) > len(base), "the group oracle must exercise synthetic children"
    np.testing.assert_array_equal(dataset.metadata_column("group", {}), [group_of[sample] for sample in samples])
    train = [int(value) for value in dataset.index_column("sample", {"partition": "train"})]
    test = [int(value) for value in dataset.index_column("sample", {"partition": "test"})]
    predictions: dict[int, float] = {}
    for group in sorted(set(group_of.values())):
        group_train = [sample for sample in train if group_of[sample] == group]
        group_test = [sample for sample in test if group_of[sample] == group]
        model = PLSRegression(n_components=3).fit(
            np.asarray(dataset.x_rows(group_train, layout="2d")),
            np.asarray(dataset.y({"sample": group_train}, include_augmented=True)),
        )
        for sample, value in zip(group_test, model.predict(np.asarray(dataset.x_rows(group_test, layout="2d"))).reshape(-1), strict=True):
            predictions[sample] = float(value)
    direct_rmse = root_mean_squared_error(
        np.asarray(dataset.y({"partition": "test"})), np.asarray([predictions[sample] for sample in test]),
    )
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score) if with_splitter else np.isnan(result.cv_best_score)
    assert result.best_rmse == pytest.approx(direct_rmse, abs=1e-9)
    replay_manifest = result.per_dataset[dataset.name]["separation_replay"]
    assert replay_manifest["kind"] == "by_metadata_concat"
    assert replay_manifest["metadata_key"] == "group"
    assert {member["value"] for member in replay_manifest["members"]} == set(base_group.values())

    archive = tmp_path / "metadata_augmentation.n4a"
    result.export(archive)
    test_features = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    test_groups = np.asarray([group_of[sample] for sample in test])
    from dag_ml import _dag_ml

    native_execute = _dag_ml.execute_phase_in_process
    executions = []

    def spy(*args, **kwargs):
        executions.append(args[4])
        return native_execute(*args, **kwargs)

    monkeypatch.setattr(_dag_ml, "execute_phase_in_process", spy)
    order = np.arange(len(test) - 1, -1, -1)
    replayed = nirs4all.predict(archive, {"X": test_features[order], "metadata": {"group": test_groups[order]}})
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"}))[order], np.asarray(replayed.y_pred))
    assert replay_rmse == pytest.approx(direct_rmse, rel=1e-6, abs=1e-6)
    np.testing.assert_allclose(replayed.y_pred, [predictions[test[index]] for index in order], rtol=1e-6, atol=1e-6)
    assert executions == ["PREDICT"]
    with pytest.raises(ValueError, match="unknown 'group' partition"):
        nirs4all.predict(
            archive,
            {"X": test_features, "metadata": {"group": np.full(len(test), "not-a-trained-group")}},
        )
    with pytest.raises(ValueError, match="metadata.*group"):
        nirs4all.predict(archive, test_features)
    with pytest.raises(ValueError, match="metadata columns must match X row count"):
        nirs4all.predict(archive, {"X": test_features, "metadata": {"group": test_groups[:-1]}})
    assert executions == ["PREDICT"]
    with pytest.raises(ValueError, match=r"^The model was trained on 200 columns, and these data have 199\."):
        nirs4all.predict(archive, {"X": test_features[:, :-1], "metadata": {"group": test_groups}})
    assert executions == ["PREDICT", "PREDICT"]


@pytest.mark.parametrize("transform", [roles.SNV(), StandardScaler(), PCA(n_components=8)])
def test_fold_local_augmentation_interleaved_with_transform_replays(tmp_path, transform) -> None:
    """Each fold fits its own ordered prefix and refit replay predicts from raw spectra."""
    source = PARSER_FIXTURES["with_metadata"]
    configs = DatasetConfigs(float32_target_copy(source, tmp_path))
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
                {"model": PLSRegression(n_components=3)}]
    result = nirs4all.run(pipeline, configs, engine="dag-ml", save_artifacts=False)
    historical_best_rmse = {
        'SNV': 5.672091769537753,
        'StandardScaler': 3.7545045262047325,
        'PCA': 4.263919486201984,
    }[type(transform).__name__]
    archive = tmp_path / "fold_local_interleaved.n4a"
    result.export(archive)
    dataset = configs.get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    # Refit sees the full train in both engines. CV intentionally differs: the legacy controller
    # balances before splitting, while DAG-ML fits balancing within each training fold.
    assert result.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)
    assert_float64_targets(nirs4all.run(pipeline, str(source), engine="dag-ml", save_artifacts=False), source)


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
    result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    archive = tmp_path / "multisource_interleaved.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert np.isfinite(result.cv_best_score)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)


@pytest.mark.parametrize("placement", ["between", "after_transform"])
@pytest.mark.parametrize("mechanism", ["in_process"])
def test_fold_local_exclusion_uses_each_fold_and_replays(tmp_path, monkeypatch, placement: str, mechanism: str) -> None:
    """Fold-local exclusion changes fit rows without removing validation or test predictions."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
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
    pipeline = [*prefix, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=3)}]
    result = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False)
    historical_best_rmse = {
        'after_transform': 19.802936439010878,
        'between': 19.35744956677293,
    }[placement]
    archive = tmp_path / "excluded_fold_local.n4a"
    result.export(archive)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    prediction = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    replay_rmse = root_mean_squared_error(np.asarray(dataset.y({"partition": "test"})), np.asarray(prediction.y_pred))
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    oof = [report for report in result._dagml_score_set["reports"] if report["partition"] == "validation" and report.get("fold_id") == "avg"]
    assert len(oof) == 1
    assert oof[0]["row_count"] == len(dataset.index_column("sample", {"partition": "train"}))
    assert result.best_rmse == pytest.approx(historical_best_rmse, abs=1e-9)
    assert replay_rmse == pytest.approx(result.best_rmse, abs=1e-9)
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False), source)


@pytest.mark.parametrize("step", [roles.MSC(), roles.SNV()])
def test_exported_step_before_augmentation_rounds_like_the_run(tmp_path, step) -> None:
    """The run stores that step as float32: the exported model gives the same predictions and stays affine to explain."""
    from nirs4all.api.general_explain import _is_affine_predictor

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
    assert _is_affine_predictor(linear._dagml_refit_artifacts[0]["estimator"])
