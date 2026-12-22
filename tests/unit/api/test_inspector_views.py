"""Read-only Inspector diagnostics and portable exports from real stored predictions."""

from __future__ import annotations

import base64
import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest
from n4m.roles import SNV
from nirs4all_core import native_workspace
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.api.inspector_views import read_inspector_view
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays


@pytest.fixture
def populated(tmp_path):
    path = tmp_path / "workspace"
    with WorkspaceStore(path) as store:
        run = store.begin_run("Inspector", config={}, datasets=[{"name": "Coffee labels"}])
        pipeline = store.begin_pipeline(
            run_id=run, name="RF", expanded_config=[{"class": "sklearn.ensemble.RandomForestClassifier", "params": {"n_estimators": 5}}], generator_choices=[], dataset_name="Coffee labels", dataset_hash="hash"
        )
        chain = store.save_chain(
            pipeline_id=pipeline,
            steps=[{"step_idx": 0, "operator_class": "sklearn.ensemble.RandomForestClassifier", "params": {"n_estimators": 5}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class="RandomForestClassifier",
            preprocessings="SNV",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
            dataset_name="Coffee labels",
        )
        prediction_ids = []
        for index, partition in enumerate(("val", "val", "test")):
            prediction = store.save_prediction(
                pipeline_id=pipeline,
                chain_id=chain,
                dataset_name="Coffee labels",
                model_name="RF",
                model_class="RandomForestClassifier",
                fold_id=f"fold_{index}",
                partition=partition,
                val_score=0.8 + index * 0.05,
                test_score=0.85,
                train_score=0.9,
                metric="balanced_accuracy",
                task_type="multiclass_classification",
                n_samples=3,
                n_features=2,
                scores={partition: {"balanced_accuracy": 0.8}},
                best_params={"n_estimators": 5},
                branch_id=None,
                branch_name=None,
                exclusion_count=0,
                exclusion_rate=0,
            )
            prediction_ids.append(prediction)
            store.array_store.save_batch(
                [
                    {
                        "prediction_id": prediction,
                        "dataset_name": "Coffee labels",
                        "model_name": "RF",
                        "fold_id": f"fold_{index}",
                        "partition": partition,
                        "metric": "balanced_accuracy",
                        "val_score": 0.8,
                        "task_type": "multiclass_classification",
                        "y_true": np.array(["A", "B", "A"]),
                        "y_pred": np.array(["A", "A", "A"]),
                        "sample_indices": np.arange(3),
                    }
                ]
            )
        store.update_chain_summary(chain)
        store.complete_pipeline(pipeline, best_val=0.8, best_test=0.85, metric="balanced_accuracy", duration_ms=5)
        store.complete_run(run, summary={"total_pipelines": 1})
    return path, pipeline, chain, prediction_ids


@pytest.fixture(scope="module")
def native_classifier(tmp_path_factory):
    path = tmp_path_factory.mktemp("inspector") / "workspace"
    native_workspace(path, "create", project_id="inspector-coffee")
    x = np.random.default_rng(42).normal(size=(27, 8)).astype(np.float32)
    y = np.where(x[:, 0] > x[:, 1], "A", "B")
    y[-3:] = ["A", "B", "A"]
    dataset = SpectroDataset("Coffee labels")
    dataset.set_task_type("classification")
    dataset.add_samples(x[:-3], {"partition": "train"})
    dataset.add_samples(x[-3:], {"partition": "test"})
    dataset.add_targets(y)
    splitter = StratifiedKFold(2)
    with nirs4all.run(
        [SNV(), splitter, RandomForestClassifier(n_estimators=5, random_state=21)],
        dataset, engine="dag-ml", workspace_path=path, save_artifacts=False,
        save_charts=False, verbose=0,
    ) as result:
        public = result.predictions.to_dicts()
    (chain,) = {row["chain_id"] for row in public}
    (pipeline,) = {row["pipeline_uid"] for row in public}
    normalized = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    validation_scores = []
    for train, validation in splitter.split(x[:-3], y[:-3]):
        fitted = RandomForestClassifier(n_estimators=5, random_state=21).fit(normalized[train], y[train])
        validation_scores.append(balanced_accuracy_score(y[validation], fitted.predict(normalized[validation])))
    refit = RandomForestClassifier(n_estimators=5, random_state=21).fit(normalized[:-3], y[:-3])
    return path, pipeline, chain, public, y[-3:], refit.predict(normalized[-3:]), validation_scores


def test_chain_facets_and_text_label_confusion_are_readonly(native_classifier):
    path, _, chain, _, truth, points, _ = native_classifier
    before = {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}
    data = read_inspector_view("inspector.data", str(path), {})
    assert data["total"] == 1
    assert data["chains"][0]["chain_id"] == chain
    assert data["available_datasets"] == ["Coffee labels"]
    confusion = read_inspector_view("inspector.confusion", str(path), {"chain_ids": [chain], "partition": "test"})
    assert confusion["labels"] == ["A", "B"]
    assert sum(cell["count"] for cell in confusion["cells"]) == 3
    for cell in confusion["cells"]:
        assert cell["count"] == np.sum((truth == cell["true_label"]) & (points == cell["pred_label"]))
    assert not (path / "store.sqlite").exists()
    assert {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()} == before
    assert data["available_preprocessings"] == ["SNV"]



@pytest.mark.parametrize(
    "operation,view_request,key",
    [
        ("histogram", {}, "bins"),
        ("rankings", {}, "rankings"),
        ("heatmap", {"x_variable": "model_class", "y_variable": "preprocessings"}, "cells"),
        ("candlestick", {}, "categories"),
        ("branch-comparison", {}, "branches"),
        ("preprocessing-impact", {}, "entries"),
        ("hyperparameter", {"param_name": "n_estimators"}, "points"),
    ],
)
def test_summary_views_use_actual_scores(native_classifier, operation, view_request, key):
    path, _, chain, *_, validation_scores = native_classifier
    result = read_inspector_view(f"inspector.{operation}", str(path), view_request)
    expected = np.mean(validation_scores)
    if operation in {"preprocessing-impact", "hyperparameter"}:
        assert result[key] == []
        if operation == "hyperparameter":
            assert "enough variation" in result["reason"]
        else:
            assert result["total_chains"] == 1
    else:
        assert result[key]
    if operation == "rankings":
        (ranked,) = result[key]
        assert ranked["chain_id"] == chain
        assert ranked["cv_val_score"] == pytest.approx(expected, abs=1e-12)
        assert result["sort_ascending"] is False
    if operation == "heatmap":
        (cell,) = result[key]
        assert cell["chain_ids"] == [chain]
        assert cell["value"] == pytest.approx(expected, abs=1e-6)
    if operation == "candlestick":
        (category,) = result[key]
        assert category["chain_ids"] == [chain]
        assert category["median"] == pytest.approx(expected, abs=1e-6)
    if operation == "branch-comparison":
        (branch,) = result[key]
        assert branch["chain_ids"] == [chain]
        assert branch["mean"] == pytest.approx(expected, abs=1e-6)
    if operation == "histogram":
        assert result["total_chains"] == 1
        assert result["mean_score"] == pytest.approx(expected, abs=1e-6)
    json.dumps(result, allow_nan=False)



def test_fold_and_topology_views(native_classifier):
    path, pipeline, chain, *_, validation_scores = native_classifier
    folds = read_inspector_view("inspector.fold-stability", str(path), {"chain_ids": [chain]})
    assert len(folds["entries"]) == 2
    assert folds["fold_ids"] == ["0", "1"]
    assert [entry["score"] for entry in folds["entries"]] == pytest.approx(validation_scores, abs=1e-12)
    topology = read_inspector_view("inspector.branch-topology", str(path), {"pipeline_id": pipeline})
    assert topology["pipeline_id"] == pipeline
    assert topology["nodes"]



def test_export_safe_dataset_name_filters_and_roundtrips_labels(native_classifier, tmp_path):
    path, _, _, public, truth, points, _ = native_classifier
    (final,) = [row for row in public if row["partition"] == "test" and str(row["fold_id"]) == "final"]
    expected = [row["id"] for row in public if row["partition"] == "test"]
    exported = export_prediction_arrays(str(path), {"format": "parquet", "dataset_names": ["Coffee labels"], "partition": "test"})
    assert exported["filename"] == "Coffee_labels.parquet"
    payload = base64.b64decode(exported["content_base64"])
    frame = pl.read_parquet(io.BytesIO(payload))
    assert frame["prediction_id"].to_list() == expected
    zipped = export_prediction_arrays(str(path), {"format": "zip"})
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(zipped["content_base64"]))) as archive:
        assert archive.namelist() == ["Coffee_labels.parquet"]
        zip_rows = pl.read_parquet(io.BytesIO(archive.read("Coffee_labels.parquet")))
        assert zip_rows.height == len(public)
        assert set(zip_rows["prediction_id"].to_list()) == {row["id"] for row in public}
    final_frame = frame.filter(pl.col("prediction_id") == final["id"])
    assert all(final_frame["y_true_labels"].to_list())
    assert all(final_frame["y_pred_labels"].to_list())
    member = tmp_path / exported["filename"]
    member.write_bytes(payload)
    with Predictions.from_parquet(member) as loaded:
        restored = {row["id"]: row for row in loaded.to_dicts()}[final["id"]]
    axis = restored["result_metadata"]["dagml_projection"]["classification_axis"]
    assert axis["label_type"] == "str"
    assert axis["class_labels"] == [0, 1]
    assert axis["label_names"] == ["A", "B"]
    for key, expected_labels in (("y_true", truth), ("y_pred", points)):
        ids = np.ravel(restored[key])
        assert ids.dtype == np.int64
        np.testing.assert_array_equal(ids, np.ravel(final[key]))
        np.testing.assert_array_equal(np.asarray(axis["label_names"])[ids], expected_labels)
        np.testing.assert_array_equal(np.ravel(Predictions.classification_labels(restored, key)), expected_labels)
    assert restored["metadata"]["physical_sample_id"] == final["metadata"]["physical_sample_id"]



@pytest.mark.parametrize(
    "operation, view_request",
    [
        ("data", {"workspace_path": "/foreign"}),
        ("histogram", {"n_bins": 0}),
        ("rankings", {"limit": 501}),
        ("scatter", {"chain_ids": ["a"] * 257, "partition": "test"}),
        ("confusion", {"chain_ids": [], "target_index": -1}),
    ],
)
def test_invalid_requests_reject_before_read(tmp_path, operation, view_request):
    with pytest.raises(ValueError):
        read_inspector_view(f"inspector.{operation}", str(tmp_path), view_request)


def test_export_missing_dataset_is_explicit(native_classifier):
    path, *_ = native_classifier
    with pytest.raises(ValueError, match="not_found"):
        export_prediction_arrays(str(path), {"format": "parquet", "dataset_names": ["missing"]})



def test_export_omits_removed_metadata_arrays(populated):
    path, _, _, ids = populated
    with WorkspaceStore(path) as store:
        with store._conn as connection:
            connection.execute("DELETE FROM predictions WHERE prediction_id = ?", [ids[0]])
    exported = export_prediction_arrays(str(path), {"format": "parquet", "dataset_names": ["Coffee labels"]})
    frame = pl.read_parquet(io.BytesIO(base64.b64decode(exported["content_base64"])))
    assert ids[0] not in frame["prediction_id"].to_list()
    assert frame.height == 2


def test_structured_score_reference_selects_partition(tmp_path):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="inspector-score-reference")
    x = np.random.default_rng(16).normal(size=(32, 4)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)
    splitter = KFold(2)
    with nirs4all.run(
        [splitter, Ridge()], (x, y, {"train": 24}), engine="dag-ml", workspace_path=path,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as fit:
        public = fit.predictions.to_dicts()
    (chain,) = {row["chain_id"] for row in public}
    (pipeline,) = {row["pipeline_uid"] for row in public}
    expected = []
    for train, _ in splitter.split(x[:24]):
        prediction = Ridge().fit(x[train], y[train]).predict(x[24:])
        expected.append(float(np.sqrt(np.mean((prediction.astype(float) - y[24:]) ** 2))))
    result = read_inspector_view("inspector.fold-stability", str(path), {"chain_ids": [chain], "score_ref": {"protocol": "cross_validation", "partition": "test", "aggregation": "fold_mean"}})
    assert result["score_column"] == "cv_test_score"
    assert result["fold_ids"] == ["0", "1"]
    assert [entry["score"] for entry in result["entries"]] == pytest.approx(expected, abs=1e-6)
    topology = read_inspector_view("inspector.branch-topology", str(path), {"pipeline_id": pipeline, "score_ref": json.dumps({"protocol": "cross_validation", "partition": "validation", "aggregation": "fold_mean"})})
    assert topology["nodes"]



def test_selected_chain_without_numeric_arrays_explains_bias_variance(tmp_path):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="inspector-bias")
    x = np.random.default_rng(12).normal(size=(27, 4)).astype(np.float32)
    y = x[:, 0] + x[:, 1] ** 2
    with nirs4all.run(
        [KFold(2), Ridge()], (x, y, {"train": 24}), engine="dag-ml", workspace_path=path,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as fit:
        (chain,) = {row["chain_id"] for row in fit.predictions.to_dicts()}
    result = read_inspector_view("inspector.bias-variance", str(path), {"chain_ids": [chain]})
    assert result["entries"] == []
    assert "needs repeated validation predictions" in result["reason"]



def test_fold_diagnostics_ignore_aggregate_rows(native_classifier):
    path, _, chain, public, *_, validation_scores = native_classifier
    assert ("val", "avg") in {(row["partition"], str(row["fold_id"])) for row in public}
    result = read_inspector_view("inspector.fold-stability", str(path), {"chain_ids": [chain]})
    assert result["fold_ids"] == ["0", "1"]
    assert [entry["score"] for entry in result["entries"]] == pytest.approx(validation_scores, abs=1e-12)
    assert all(entry["model_class"].endswith(".RandomForestClassifier") for entry in result["entries"])
