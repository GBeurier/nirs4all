"""Samples with a missing selected target are kept, never trained or scored, and predicted.

A training run excludes them through DAG-ML's ``FoldSet.target_missing_sample_ids``; the caller's
dataset keeps every sample, and the refit model predicts the excluded ones in a ``prediction`` row.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, Predictions, SpectroDataset
from nirs4all.pipeline.dagml import in_process_runner
from nirs4all.pipeline.dagml.envelope import build_fold_set
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.target_missing import find_target_missing, isolate_target_missing, missing_target_rows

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


def _prediction_rows(result: Any) -> list[dict[str, Any]]:
    return result.predictions.filter_predictions(partition="prediction")


@pytest.fixture
def declared_fold_sets(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture the fold set of every native CV/REFIT campaign the run executes."""
    captured: list[dict[str, Any]] = []
    original = in_process_runner.run_cv_refit_bundle

    def spy(**kwargs: Any) -> Any:
        training_ids = kwargs.get("training_sample_ids")
        if training_ids is None:
            captured.append(kwargs["dsl"]["split_invocation"]["fold_set"])
        else:
            # A selected sweep winner is fitted without rerunning the splitter.
            assert "split_invocation" not in kwargs["dsl"]
            assert training_ids == captured[-1]["sample_ids"]
            assert set(training_ids).isdisjoint(captured[-1]["target_missing_sample_ids"])
        return original(**kwargs)

    monkeypatch.setattr(in_process_runner, "run_cv_refit_bundle", spy)
    return captured


def test_missing_target_rows_detects_numeric_label_and_multi_target_gaps() -> None:
    assert missing_target_rows(np.array([1.0, np.nan, 2.0])).tolist() == [False, True, False]
    assert missing_target_rows(np.array(["a", None, "b"], dtype=object)).tolist() == [False, True, False]
    assert missing_target_rows(np.array([[1.0, np.nan], [2.0, 3.0]])).tolist() == [True, False]


def test_regression_run_matches_the_observed_cohort_and_predicts_missing_targets(declared_fold_sets: list[dict[str, Any]]) -> None:
    features, targets = _features(), _regression_targets()
    dataset = _dataset(features, targets)
    pipeline = [KFold(3), {"model": PLSRegression(3)}]

    result = _run(pipeline, dataset)
    observed_only = _run(pipeline, _dataset(features[OBSERVED], targets[OBSERVED]))

    # Training and scoring see exactly the target-observed cohort.
    assert result.cv_best_score == pytest.approx(observed_only.cv_best_score)
    for row in result.predictions.filter_predictions(partition="val"):
        assert not set(row["sample_indices"]) & set(MISSING)
    final_train = result.predictions.filter_predictions(partition="train", fold_id="final")[0]
    assert sorted(final_train["sample_indices"]) == OBSERVED
    assert result.final["partition"] == "train"

    # The fold set declares the excluded samples outside the CV universe.
    identity = mint_identity(dataset)
    declared = declared_fold_sets[0]
    assert declared["target_missing_sample_ids"] == [identity.to_wire(sample) for sample in MISSING]
    assert not set(declared["sample_ids"]) & set(declared["target_missing_sample_ids"])

    # The refit model predicts them; the caller's dataset is unchanged.
    (prediction,) = _prediction_rows(result)
    assert list(prediction["sample_indices"]) == MISSING
    assert prediction["fold_id"] == "final" and prediction["val_score"] is None and prediction["test_score"] is None
    reference = PLSRegression(3).fit(features[OBSERVED], targets[OBSERVED]).predict(features[MISSING]).ravel()
    np.testing.assert_allclose(prediction["y_pred"], reference, rtol=1e-5, atol=1e-5)
    assert result.per_dataset[dataset.name]["target_missing"] == {
        "policy": "excluded_from_training_and_scoring", "train_sample_indices": MISSING, "test_sample_indices": [],
        "count": len(MISSING), "predicted": True,
    }
    assert dataset.index_column("partition", {}) == ["train"] * 60
    assert np.isnan(dataset.y({"partition": "train"})).sum() == len(MISSING)


def test_a_class_named_none_in_a_csv_file_is_reported(tmp_path: Path) -> None:
    features = _features()
    labels = np.array(["None", "low", "high"])[np.arange(60) % 3]
    header = ",".join(f"f{index}" for index in range(features.shape[1]))
    np.savetxt(tmp_path / "Xcal.csv", features, delimiter=",", header=header, comments="")
    (tmp_path / "Ycal.csv").write_text("\n".join(["group", *labels]) + "\n")
    params = {"delimiter": ","}
    with pytest.warns(UserWarning, match="Rows without a target: 20 training. .*NA, None or null"):
        _run([KFold(3), RandomForestClassifier(n_estimators=5, random_state=0)], {"train_x": str(tmp_path / "Xcal.csv"), "train_y": str(tmp_path / "Ycal.csv"), "global_params": params})


@pytest.mark.parametrize("train, test, expected", [(4, 3, "4 training and 3 test"), (0, 3, "3 test"), (4, 12, "4 training"), (0, 12, None), (4, None, "4 training"), (0, None, None)])
def test_the_number_of_rows_without_a_target_is_said_once(train: int, test: int | None, expected: str | None) -> None:
    """A test partition without any target (12 empty cells, or no target row: None) has its own warning."""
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
    said = [str(item.message) for item in caught if "without a target" in str(item.message)]
    assert [text.split(". ")[0] for text in said] == ([f"Rows without a target: {expected}"] if expected else [])
    assert sum("The test partition has no targets" in str(item.message) for item in caught) == (test in (12, None))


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
    (prediction,) = _prediction_rows(result)
    assert list(prediction["sample_indices"]) == [*MISSING, 62, 67]
    assert result.per_dataset["target-missing"]["target_missing"]["test_sample_indices"] == [62, 67]


@pytest.mark.parametrize("labels", [
    np.array([0.0, 1.0, 2.0] * 20),
    np.array(["low", "mid", "high"] * 20, dtype=object),
])
def test_classification_excludes_missing_labels_and_predicts_class_ids(
    labels: np.ndarray, declared_fold_sets: list[dict[str, Any]], tmp_path: Path,
) -> None:
    targets = labels.copy()
    targets[MISSING] = None if targets.dtype == object else np.nan
    project = tmp_path / "classification"
    result = _run([StandardScaler(), KFold(3), {"model": RandomForestClassifier(n_estimators=20, random_state=0)}],
                  _dataset(_features(), targets), workspace_path=project)

    assert len(declared_fold_sets[0]["target_missing_sample_ids"]) == len(MISSING)
    (prediction,) = _prediction_rows(result)
    final_train = result.predictions.filter_predictions(partition="train", fold_id="final")[0]
    # Prediction rows share the run's class-id space, not the user's raw labels.
    assert set(np.asarray(prediction["y_pred"], dtype=float)) <= set(np.unique(final_train["y_true"]))
    classes, codes = np.unique(labels[OBSERVED], return_inverse=True)
    X = _features()
    scaler = StandardScaler().fit(X[OBSERVED])
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(scaler.transform(X[OBSERVED]), codes)
    transformed = scaler.transform(X[MISSING])
    result.close()
    with Predictions.from_workspace(project, load_arrays=True) as restored:
        (reopened,) = restored.filter_predictions(partition="prediction")
        for row in (prediction, reopened):
            np.testing.assert_array_equal(row["sample_indices"], MISSING)
            np.testing.assert_array_equal(row["y_pred"], model.predict(transformed))
            np.testing.assert_array_equal(row["y_proba"], model.predict_proba(transformed))
            assert np.size(row["y_true"]) == 0 and not row["scores"]
        axis = reopened["result_metadata"]["dagml_projection"]["classification_axis"]
        assert axis["label_type"] == ("str" if labels.dtype == object else "int64")
        assert axis["label_names"] == [str(x) if labels.dtype == object else str(int(x)) for x in classes]
        assert reopened["result_metadata"]["class_labels"] == [0, 1, 2]


def test_sparse_multi_target_excludes_per_selected_targets() -> None:
    features = _features()
    targets = np.column_stack([features[:, :3].sum(axis=1), features[:, 3:6].sum(axis=1)])
    targets[[3, 10], 0] = np.nan
    targets[[25], 1] = np.nan

    both = find_target_missing(_dataset(features, targets))
    first_only = find_target_missing(_dataset(features, targets[:, 0]))

    assert both is not None and both.train == (3, 10, 25)
    assert first_only is not None and first_only.train == (3, 10)
    result = _run([KFold(3), {"model": PLSRegression(2)}], _dataset(features, targets))
    (prediction,) = _prediction_rows(result)
    assert np.asarray(prediction["y_pred"]).shape == (3, 2)


@pytest.mark.parametrize("pipeline", [
    pytest.param([KFold(3), {"model": PLSRegression(), "_range_": [1, 4, 1], "param": "n_components"}], id="native-sweep"),
    pytest.param([KFold(3), {"model": PLSRegression(), "finetune_params": {"n_trials": 3, "model_params": {"n_components": ("int", 1, 5)}}}], id="hpo"),
    pytest.param([KFold(3), {"branch": [[MinMaxScaler(), {"model": PLSRegression(3)}], [StandardScaler(), {"model": Ridge()}]]},
                  {"merge": "predictions"}, {"model": Ridge()}], id="nested-stacking"),
])
def test_sweeps_hpo_and_nested_stacking_declare_and_predict_missing_targets(pipeline: list[Any], declared_fold_sets: list[dict[str, Any]]) -> None:
    result = _run(pipeline, _dataset(_features(), _regression_targets()))

    assert declared_fold_sets
    assert all(len(fold_set["target_missing_sample_ids"]) == len(MISSING) for fold_set in declared_fold_sets)
    (prediction,) = _prediction_rows(result)
    assert list(prediction["sample_indices"]) == MISSING
    assert result.final is None or result.final["partition"] != "prediction"


def test_without_refit_the_exclusion_is_recorded_without_predictions() -> None:
    result = _run([KFold(3), {"model": PLSRegression(3)}], _dataset(_features(), _regression_targets()), refit=False)

    assert not _prediction_rows(result)
    record = result.per_dataset["target-missing"]["target_missing"]
    assert record["predicted"] is False and record["unpredicted_reason"] == "the run has no refit model"


def test_a_training_partition_without_observed_targets_is_refused() -> None:
    dataset = SpectroDataset("unlabelled-train")
    dataset.add_samples(_features(), indexes={"partition": "train"})
    dataset.add_samples(_features()[:6], indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([np.full(60, np.nan), np.arange(6.0)]))
    with pytest.raises(ValueError, match="every training sample has a missing target"):
        _run([KFold(3), {"model": PLSRegression(3)}], dataset)


def test_build_fold_set_declares_only_held_out_samples() -> None:
    dataset = _dataset(_features(), _regression_targets())
    folds = [(OBSERVED[20:], OBSERVED[:20]), (OBSERVED[:20], OBSERVED[20:])]

    assert "target_missing_sample_ids" not in build_fold_set(mint_identity(dataset), folds)
    missing = find_target_missing(dataset)
    with isolate_target_missing(dataset, missing):
        identity = mint_identity(dataset)
        assert dataset.index_column("sample", {"partition": "train"}) == OBSERVED
        fold_set = build_fold_set(identity, folds)
    assert fold_set["target_missing_sample_ids"] == [identity.to_wire(sample) for sample in MISSING]
    assert dataset.index_column("partition", {}) == ["train"] * 60
    assert not hasattr(dataset, "_dagml_target_missing")


def test_metadata_branches_and_augmentation_predict_from_the_original_rows() -> None:
    dataset = _dataset(_features(), _regression_targets())
    dataset.add_metadata(pl.DataFrame({"site": ["a", "b"] * 30}))

    for pipeline in (
        [KFold(3), {"branch": {"by_metadata": "site", "steps": [{"model": PLSRegression(3)}]}}, {"merge": "concat"}],
        [{"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1}}, KFold(3), {"model": PLSRegression(3)}],
    ):
        (prediction,) = _prediction_rows(_run(pipeline, dataset, random_state=0))
        assert list(prediction["sample_indices"]) == MISSING


def test_successive_models_share_folds_over_the_target_observed_samples(declared_fold_sets: list[dict[str, Any]]) -> None:
    features, targets = _features(), _regression_targets()
    pipeline = [MinMaxScaler(), KFold(3), {"model": PLSRegression(3)}, {"model": Ridge()}]

    result = _run(pipeline, _dataset(features, targets))
    reference = _run([MinMaxScaler(), KFold(3), {"model": PLSRegression(3)}], _dataset(features[OBSERVED], targets[OBSERVED]))

    # The shared FoldSet is KFold over the observed samples, not a filtered split of every sample.
    assert {len(fold["validation_sample_ids"]) for fold in declared_fold_sets[0]["folds"]} == {19, 18}
    pls = [row for row in result.predictions.filter_predictions(partition="val", fold_id="avg") if row["model_name"] == "PLSRegression"]
    assert pls[0]["val_score"] == pytest.approx(reference.cv_best_score)
    assert [list(row["sample_indices"]) for row in _prediction_rows(result)] == [MISSING, MISSING]


def test_independent_source_outputs_each_predict_missing_targets() -> None:
    rng = np.random.default_rng(11)
    first, second = rng.normal(size=(40, 10)), rng.normal(size=(40, 6))
    targets = first[:, 0] + second[:, 0]
    targets[[2, 9]] = np.nan
    dataset = SpectroDataset("sources")
    dataset.add_samples([first, second], indexes={"partition": "train"})
    dataset.add_targets(targets)
    names = ["source_0", "source_1"]
    pipeline = [KFold(2), {"branch": {"by_source": True, "steps": {name: [{"model": Ridge()}] for name in names}}}, {"merge": "auto"}]

    rows = {row["branch_name"]: row for row in _prediction_rows(_run(pipeline, dataset))}

    observed = [index for index in range(40) if index not in (2, 9)]
    for name, features in zip(names, (first, second), strict=True):
        reference = Ridge().fit(features[observed], targets[observed]).predict(features[[2, 9]])
        np.testing.assert_allclose(rows[name]["y_pred"], reference, rtol=1e-6, atol=1e-6)


def test_every_sample_of_an_unlabelled_test_partition_is_target_missing() -> None:
    dataset = SpectroDataset("unlabelled-test")
    dataset.add_samples(_features(), indexes={"partition": "train"})
    dataset.add_targets(_regression_targets())
    dataset.add_samples(_features()[:5], indexes={"partition": "test"})

    missing = find_target_missing(dataset)
    assert missing is not None and missing.train == tuple(MISSING) and missing.test == (60, 61, 62, 63, 64)


def test_fold_files_ignore_held_out_samples(tmp_path) -> None:
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([{"train": list(range(30)), "val": list(range(30, 60))},
                                     {"train": list(range(30, 60)), "val": list(range(30))}]))
    result = _run([{"split": str(fold_file)}, {"model": PLSRegression(3)}], _dataset(_features(), _regression_targets()))

    (prediction,) = _prediction_rows(result)
    assert list(prediction["sample_indices"]) == MISSING
    for row in result.predictions.filter_predictions(partition="val"):
        assert not set(row["sample_indices"]) & set(MISSING)


def test_repetition_reshaping_with_missing_targets_is_refused() -> None:
    dataset = _dataset(_features(), _regression_targets())
    dataset.add_metadata(pl.DataFrame({"rep": [str(index // 2) for index in range(60)]}))
    with pytest.raises(Exception, match="rep_to_sources/rep_to_pp do not yet support"):
        _run([{"rep_to_pp": "rep"}, KFold(3), {"model": PLSRegression(3)}], dataset)


def test_native_results_keep_prediction_only_target_width() -> None:
    from nirs4all.data.predictions import Predictions
    from nirs4all.pipeline.dagml.native_results import _projection_rows

    predictions = Predictions()
    predictions.add_prediction(dataset_name="d", fold_id="final", partition="prediction", sample_indices=[0, 1],
                               y_pred=np.array([[1.0, 2.0], [3.0, 4.0]]), n_samples=2)
    (row,) = _projection_rows(predictions)
    assert row["target_width"] == 2 and json.loads(row["target_names"]) == ["y0", "y1"]


def test_successive_models_share_a_fold_file_with_held_out_samples(tmp_path) -> None:
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([{"train": list(range(30)), "val": list(range(30, 60))},
                                     {"train": list(range(30, 60)), "val": list(range(30))}]))
    result = _run([{"split": str(fold_file)}, {"model": PLSRegression(3)}, {"model": Ridge()}], _dataset(_features(), _regression_targets()))

    assert [list(row["sample_indices"]) for row in _prediction_rows(result)] == [MISSING, MISSING]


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
    assert sum("The test partition has no targets: predictions without a score" in str(item.message) for item in caught) == 1
    train = _features().astype(np.float32)
    new = np.random.default_rng(8).normal(size=(10, 24)).astype(np.float32)
    model = make_pipeline(StandardScaler(), Ridge())
    targets = _features()[:, :3].sum(axis=1)
    (row,) = _prediction_rows(result)
    np.testing.assert_allclose(np.ravel(row["y_pred"]), model.fit(train, targets).predict(new), rtol=0, atol=1e-6)
    assert result.predictions.filter_predictions(partition="test") == []
    held_out = cross_val_predict(model, train, targets, cv=KFold(3))
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - targets) ** 2)), abs=1e-6)


def test_targets_that_go_to_earlier_test_samples_are_refused() -> None:
    """The dataset pairs targets and samples by position, so the targets of the training samples go to the test samples."""
    features = np.random.default_rng(7).normal(size=(20, 24))
    dataset = SpectroDataset("test-first")
    dataset.add_samples(features[:10], indexes={"partition": "test"})
    dataset.add_samples(features[10:], indexes={"partition": "train"})
    dataset.add_targets(features[10:, 0])
    with pytest.raises(ValueError, match="The train partition has 10 samples and no target rows.*add the training samples first"):
        _run([KFold(3), Ridge()], dataset)


@pytest.mark.parametrize("retain", [True, False])
def test_learned_target_bins_keep_their_protocol_with_prediction_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain: bool) -> None:
    import nirs4all_core
    from sklearn.linear_model import LogisticRegression

    from nirs4all.pipeline.dagml import target_missing
    from nirs4all.pipeline.dagml.target_domains import fold_local_domains_available

    if not fold_local_domains_available():
        pytest.skip("native fold-local target domains schema v1 unavailable")
    dataset = _dataset(_features(), _regression_targets())
    identity = mint_identity(dataset)
    sample_ids = [identity.to_wire(sample) for sample in MISSING]
    original = target_missing._archive_predictions
    expected: dict[str, int] = {}

    def replay(archive: Path, spectro: SpectroDataset) -> list[tuple[dict[str, Any] | None, Any]]:
        predictions = original(archive, spectro)
        ((_, prediction),) = predictions
        (block,) = [
            block for node in prediction.metadata["node_results"] for block in node["predictions"]
            if block["prediction_id"] == prediction.metadata["native_prediction_id"]
        ]
        expected.update({sample_id: point[0] for sample_id, point in zip(block["sample_ids"], block["values"], strict=True)})
        # Pair rows in the owner block while deliberately changing its transport order.
        block["sample_ids"].reverse()
        block["values"].reverse()
        return predictions

    monkeypatch.setattr(target_missing, "_archive_predictions", replay)
    publish = nirs4all_core.native_workspace
    refused = []

    def check_refit_domain(path, operation, **kwargs):
        if operation in {"import_experiment", "import_host_experiment"} and "unscored_prediction" in kwargs:
            declaration = kwargs["unscored_prediction"]
            refit = declaration["target_domain"]
            scores = json.loads((Path(kwargs["artifact"]) / "results" / "score_set.json").read_text(encoding="utf-8"))
            # The same bin edges can occur on a strictly smaller fold. The
            # state fingerprint alone cannot identify the fitted population.
            fold = next(report["target_domain"] for report in scores["reports"] if report["partition"] == "validation"
                        and report.get("target_domain", {}).get("state_json") == refit["state_json"])
            assert fold["state_fingerprint"] == refit["state_fingerprint"]
            assert set(fold["fit_sample_ids"]) < set(refit["fit_sample_ids"])
            before = publish(path, "list", read_only=True)
            for wrong_domain in (fold, None):
                invalid = {**declaration, "target_domain": wrong_domain}
                with pytest.raises(RuntimeError, match="unscored_prediction_domain_mismatch"):
                    publish(path, operation, **{**kwargs, "unscored_prediction": invalid})
                assert publish(path, "list", read_only=True) == before
                refused.append(operation)
        return publish(path, operation, **kwargs)

    monkeypatch.setattr(nirs4all_core, "native_workspace", check_refit_domain)
    result = nirs4all.run(
        [{"y_processing": roles.IntegerKBinsDiscretizer(n_bins=2, strategy="uniform", return_centers=True)}, KFold(3), LogisticRegression()],
        dataset,
        verbose=0,
        save_artifacts=retain,
        save_charts=False,
        workspace_path=tmp_path / "workspace",
    )

    assert result.cv_best["fold_id"] == "macro" and np.isfinite(result.cv_best_score)
    assert refused == ["import_host_experiment" if retain else "import_experiment"] * 2
    (prediction,) = _prediction_rows(result)
    assert set(np.asarray(prediction["y_pred"], dtype=float)) <= {0.0, 1.0}
    assert prediction["metadata"]["physical_sample_id"] == sample_ids
    np.testing.assert_array_equal(prediction["y_pred"], [expected[sample_id] for sample_id in sample_ids])
    assert np.size(prediction["y_true"]) == 0 and not prediction["scores"]
    final = result.predictions.filter_predictions(partition="train", fold_id="final")[0]
    origin = prediction["result_metadata"]["target_missing_prediction"]
    domain = final["result_metadata"]["dagml_projection"]["target_domains"]["train"]
    assert origin["target_domain"] == domain
    contexts = {row["result_metadata"]["dagml_projection"]["target_domain_context"] for row in result.predictions.filter_predictions()}
    assert len(contexts) == 1
    result.close()
    with Predictions.from_workspace(tmp_path / "workspace", load_arrays=True) as restored:
        (reopened,) = restored.filter_predictions(partition="prediction")
        assert reopened["result_metadata"]["target_missing_prediction"] == origin
        assert reopened["metadata"]["physical_sample_id"] == sample_ids
        np.testing.assert_array_equal(reopened["y_pred"], [expected[sample_id] for sample_id in sample_ids])
        assert np.size(reopened["y_true"]) == 0 and not reopened["scores"]
        assert np.size(reopened["y_proba"]) == 0
