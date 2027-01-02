"""Held-out test predictions from fold estimators stay available without refitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tests._core_reads import lines

from ._datasets import dataset_path
from ._reference import reference_lines


@pytest.fixture(scope="module")
def cv_holdout_reference():
    """Measurements from the isolated SDK 1.10.0 held-out prediction runs."""
    path = Path(__file__).parent / "fixtures" / "cv_holdout_reference.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _reference_rows(reference):
    return {(row["fold"], row["partition"]): row for row in reference_lines(reference["rows"])}


@pytest.mark.parity
def test_single_fold_file_with_existing_test_keeps_validation_and_test(
    tmp_path, cv_holdout_reference,
) -> None:
    """A pre-existing test partition prevents one file fold becoming a holdout."""
    import nirs4all

    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 6))
    y = x[:, 0] - 0.2 * x[:, 1]
    fold_file = tmp_path / "one_fold.json"
    fold_file.write_text(json.dumps([{"train": list(range(12, 24)), "val": list(range(12))}]), encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, Ridge()]
    reference = cv_holdout_reference["single_fold"]
    native = nirs4all.run(pipeline, (x, y, {"train": 24}), refit=False,
                          workspace_path=tmp_path / "run", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)
        expected_partitions = {("fold0", "train"), ("fold0", "cv"), ("fold0", "test")}
        reference_rows = _reference_rows(reference)
        native_rows = {(row["fold"], row["partition"]): row for row in lines(native)}
        assert reference_rows.keys() == expected_partitions <= native_rows.keys()
        assert native_rows["fold0", "test"]["score"] == pytest.approx(reference["best_rmse"], abs=1e-5)
        for key in expected_partitions:
            assert list(native_rows[key]["positions"]) == reference_rows[key]["positions"]
            np.testing.assert_allclose(np.asarray(native_rows[key]["predicted"]).ravel(),
                                       np.asarray(reference_rows[key]["predicted"]).ravel(), atol=1e-5)
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("fold_format", ["json", "yaml", "csv", "txt"])
def test_fold_file_formats_keep_native_cv_and_test_rows(tmp_path, fold_format: str, cv_holdout_reference) -> None:
    """Every legacy fold-file format must produce the same native fold/test contract."""
    import nirs4all

    rng = np.random.default_rng(238)
    X = rng.normal(size=(30, 6))
    y = X[:, 0] - 0.4 * X[:, 1] + rng.normal(scale=0.02, size=30)
    first, second = list(range(12)), list(range(12, 24))
    fold_file = tmp_path / f"folds.{fold_format}"
    if fold_format == "json":
        contents = json.dumps([{"train": second, "val": first}, {"train": first, "val": second}])
    elif fold_format == "yaml":
        contents = f"- train: {second}\n  val: {first}\n- train: {first}\n  val: {second}\n"
    elif fold_format == "csv":
        contents = "sample_id,fold\n" + "".join(f"{sample},{sample // 12}\n" for sample in range(24))
    else:
        contents = "\n".join(",".join(map(str, rows)) for rows in (second, first, first, second)) + "\n"
    fold_file.write_text(contents, encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, Ridge(alpha=0.5)]
    reference = cv_holdout_reference["formats"]
    native = nirs4all.run(pipeline, (X, y, {"train": 24}),
                          refit=False, save_artifacts=False, save_charts=False, verbose=0,
                          workspace_path=tmp_path / "native")
    try:
        assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)
        reference_rows = _reference_rows(reference)
        native_rows = {(row["fold"], row["partition"]): row for row in lines(native)}
        for key in (("fold0", "cv"), ("fold1", "cv"), ("fold0", "test"), ("fold1", "test")):
            assert key in reference_rows and key in native_rows
            assert list(native_rows[key]["positions"]) == reference_rows[key]["positions"]
            np.testing.assert_allclose(np.asarray(native_rows[key]["predicted"]).ravel(),
                                       np.asarray(reference_rows[key]["predicted"]).ravel(), atol=1e-5)
    finally:
        native.close()


@pytest.mark.parity
def test_fold_file_filters_a_small_number_of_unknown_sample_ids(tmp_path, cv_holdout_reference) -> None:
    """A stale sample ID in a fold file does not change the valid folds."""
    import nirs4all

    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 6))
    y = x[:, 0] - x[:, 1]
    folds = [
        {"train": [*range(10, 20), 999], "val": list(range(10))},
        {"train": list(range(10)), "val": list(range(10, 20))},
    ]
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps(folds), encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, Ridge()]
    reference = cv_holdout_reference["unknown_id"]
    native = nirs4all.run(
        pipeline, (x, y), refit=False,
        workspace_path=tmp_path / "run", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)
        reference_rows = _reference_rows(reference)
        native_rows = {
            (row["fold"], row["partition"]): row
            for row in lines(native)
        }
        # A held-out row has one prediction, so weights of the folds change nothing there.
        del reference_rows["weighted_average", "cv"]
        assert reference_rows.keys() == native_rows.keys()
        for key, row in reference_rows.items():
            native_row = native_rows[key]
            native_order = np.argsort(np.asarray(native_row["positions"]).ravel())
            reference_order = np.argsort(np.asarray(row["positions"]).ravel())
            np.testing.assert_array_equal(
                np.asarray(native_row["positions"]).ravel()[native_order],
                np.asarray(row["positions"]).ravel()[reference_order],
            )
            np.testing.assert_allclose(
                np.asarray(native_row["predicted"]).ravel()[native_order],
                np.asarray(row["predicted"]).ravel()[reference_order], atol=1e-5,
            )
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("preprocessing", [False, True])
def test_single_fold_file_augments_only_its_training_partition(tmp_path, preprocessing: bool, cv_holdout_reference) -> None:
    """A file-defined holdout remains outside augmentation and model fitting."""
    import nirs4all

    rng = np.random.default_rng(20)
    X = rng.normal(size=(36, 8))
    X[:18] += 8.0  # Make leakage from the holdout visible in a fitted scaler.
    y = X[:, 0] + rng.normal(scale=0.1, size=36)
    fold_file = tmp_path / "holdout.json"
    fold_file.write_text(json.dumps([{"train": list(range(18, 36)), "val": list(range(18))}]), encoding="utf-8")
    pipeline = [
        *([StandardScaler()] if preprocessing else []),
        {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.0)],
                                  "count": 1, "selection": "all", "random_state": 42}},
        {"split": str(fold_file)}, Ridge(alpha=0.5),
    ]
    reference = cv_holdout_reference["augmentation"]
    native = nirs4all.run(pipeline, (X, y), refit=False,
                          save_artifacts=False, save_charts=False, verbose=0, workspace_path=tmp_path / "native")
    try:
        assert reference["test_folds"]
        test = lines(native, partition="cv", fold="fold0")
        assert len(test) == 1
        if preprocessing:
            scaler = StandardScaler().fit(X[18:])
            train_x, test_x = scaler.transform(X[18:]), scaler.transform(X[:18])
        else:
            train_x, test_x = X[18:], X[:18]
        expected = Ridge(alpha=0.5).fit(np.vstack([train_x, train_x]), np.concatenate([y[18:], y[18:]])).predict(test_x)
        np.testing.assert_allclose(np.asarray(test[0]["predicted"]).ravel(), expected, atol=1e-5)
        assert list(test[0]["positions"]) == list(range(18))
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("refit", [False, True])
def test_cv_test_fold_and_ensemble_parity(tmp_path, refit: bool, cv_holdout_reference) -> None:
    import nirs4all

    pipeline = [KFold(2, shuffle=True, random_state=0), Ridge(alpha=0.5)]
    source = dataset_path("regression")
    reference = cv_holdout_reference["ensemble"]
    native = nirs4all.run(pipeline, source, refit=refit, save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path / "native")
    assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)
    reference_rows = _reference_rows(reference)
    native_rows = {(row["fold"], row["partition"]): row for row in lines(native)}
    for key in (("fold0", "test"), ("fold1", "test"), ("average", "test"), ("weighted_average", "test")):
        assert key in native_rows and key in reference_rows
        assert list(native_rows[key]["positions"]) == list(range(*reference["held_out_range"]))
        assert native_rows[key]["score"] == pytest.approx(reference_rows[key]["score"], abs=1e-5)
        np.testing.assert_allclose(np.asarray(native_rows[key]["predicted"]).ravel(),
                                   np.asarray(reference_rows[key]["predicted"]).ravel(), atol=1e-5)
    assert native.best.score("test.rmse" if refit else "test_average.rmse") == pytest.approx(reference["best_rmse"]["refit" if refit else "cv"], abs=1e-5)
    if refit:
        assert ("refit", "test") in native_rows
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("preprocessing", [False, True])
def test_fold_file_with_existing_test_keeps_fold_estimator_test_scores(tmp_path, preprocessing: bool, cv_holdout_reference) -> None:
    import nirs4all
    from nirs4all.data import DatasetConfigs

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    ids = list(map(int, dataset.index_column("sample", {"partition": "train"})))
    midpoint = len(ids) // 2
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([
        {"train": ids[midpoint:], "val": ids[:midpoint]},
        {"train": ids[:midpoint], "val": ids[midpoint:]},
    ]), encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, *([StandardScaler()] if preprocessing else []), Ridge(alpha=0.5)]
    reference = cv_holdout_reference["file_scores_scaled" if preprocessing else "file_scores_raw"]
    native = nirs4all.run(pipeline, dataset, refit=False, save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path / "native")
    if not preprocessing:
        assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)
    rows = [{"fold": fold, "partition": "test"} for fold in reference["test_folds"]] if preprocessing else reference["rows"]
    reference_tests = _reference_rows({"rows": rows})
    native_tests = {(row["fold"], row["partition"]): row for row in lines(native)}
    for key in (("fold0", "test"), ("fold1", "test"), ("average", "test"), ("weighted_average", "test")):
        assert key in native_tests and key in reference_tests
        if not preprocessing:
            assert native_tests[key]["score"] == pytest.approx(reference_tests[key]["score"], abs=1e-5)
        else:
            assert np.isfinite(native_tests[key]["score"])
    if preprocessing:
        # Legacy applies StandardScaler to the whole train partition before CV,
        # leaking validation rows. Native correctly fits it per fold.
        x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
        y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        y_test = np.asarray(dataset.y({"partition": "test"})).ravel()
        for fold, (fit_rows, val_rows) in enumerate(((slice(midpoint, None), slice(None, midpoint)), (slice(None, midpoint), slice(midpoint, None)))):
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=0.5))
            estimator.fit(x_train[fit_rows], y_train[fit_rows])
            val_rmse = np.sqrt(np.mean((estimator.predict(x_train[val_rows]) - y_train[val_rows]) ** 2))
            test_rmse = np.sqrt(np.mean((estimator.predict(x_test) - y_test) ** 2))
            assert native_tests[(f"fold{fold}", "cv")]["score"] == pytest.approx(val_rmse, abs=1e-5)
            assert native_tests[(f"fold{fold}", "test")]["score"] == pytest.approx(test_rmse, abs=1e-5)
    native.close()
