"""Public legacy/DAG oracle for per-branch classifier probability aggregation."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import nirs4all
from nirs4all.pipeline.dagml.detect import _detect_proba_mean_stacking_branch
from nirs4all.pipeline.dagml.rt import RtError
from tests import _legacy_oracle


def _pipeline() -> list:
    return [
        StratifiedKFold(3, shuffle=True, random_state=17),
        {"branch": [
            [{"model": LogisticRegression(C=0.3, max_iter=300)},
             {"model": LogisticRegression(C=1.0, max_iter=300)}],
            [{"model": LogisticRegression(C=0.5, max_iter=300)},
             {"model": LogisticRegression(C=2.0, max_iter=300)}],
        ]},
        {"merge": {"predictions": [
            {"branch": 0, "aggregate": "proba_mean"},
            {"branch": 1, "aggregate": "proba_mean"},
        ]}},
        {"model": LogisticRegression(max_iter=300)},
    ]


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_legacy_and_dag_support_per_branch_probability_mean(tmp_path, monkeypatch, mechanism) -> None:
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    rng = np.random.default_rng(731)
    features = rng.normal(size=(60, 6))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0).astype(int)
    pipeline = _pipeline()
    detected = _detect_proba_mean_stacking_branch(pipeline)
    assert detected is not None
    assert [entry["branch"] for entry in detected[2]] == ["branch_0", "branch_1"]

    legacy = _legacy_oracle.run(
        pipeline, (features, labels), engine="legacy", refit=False,
        save_artifacts=False, save_charts=False, verbose=0,
    )
    assert legacy.cv_best_score == pytest.approx(0.9326599326599327)

    native = nirs4all.run(
        pipeline, (features, labels), engine="dag-ml", refit=True,
        workspace_path=tmp_path / "dag", save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        assert np.isfinite(native.cv_best_score)
        assert 0.0 <= native.cv_best_score <= 1.0
        probability_blocks = [
            block for frame in native._dagml_node_results
            for block in frame.get("result", frame).get("predictions", [])
            if str(block.get("producer_node", "")).startswith("branch:")
            and block.get("partition") == "validation"
            and block.get("producer_port") == "proba"
        ]
        assert probability_blocks
        assert all(len(row) == 2 and sum(row) == pytest.approx(1.0)
                   for block in probability_blocks for row in block["values"])
        # Native stacking uses nested fold-local OOF; legacy's CV scalar is not
        # its oracle. Check the exposed label measurements independently.
        rows = native.predictions.filter_predictions(partition="val")
        assert rows
        for row in rows:
            expected = balanced_accuracy_score(np.asarray(row["y_true"]).ravel(), np.asarray(row["y_pred"]).ravel())
            assert row["val_score"] == pytest.approx(expected)
    finally:
        native.close()
        legacy.close()


@pytest.mark.parametrize("labels", [[2.0, 5.0], [2.0, 5.0, 9.0]], ids=["binary", "multiclass"])
def test_probability_mean_archive_replays_every_delivered_class_column(tmp_path, monkeypatch, labels):
    """Cold replay feeds the fitted meta-model the columns delivered by its two branches."""
    from nirs4all.data import SpectroDataset
    from nirs4all.pipeline.dagml.native_results import read_native_results

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    n_train, n_test, n_classes = 60, 7, len(labels)
    width = 2 * n_classes
    classes = np.arange(n_train + n_test) % n_classes
    # Five raw features cannot be confused with the four or six meta features.
    features = np.random.default_rng(77).normal(size=(len(classes), 5)).astype(np.float32)
    features += classes[:, None] * np.array([1.0, -0.8, 0.4, 1.2, 0.0], dtype=np.float32)
    x_test = features[n_train:]
    dataset = SpectroDataset("per_branch_probability")
    dataset.add_samples(features[:n_train], {"partition": "train"})
    dataset.add_samples(x_test, {"partition": "test"})
    dataset.add_targets(np.asarray(labels)[classes])
    dataset.set_task_type("binary" if n_classes == 2 else "multiclass")

    meta_inputs: list[np.ndarray] = []
    predict = LogisticRegression.predict

    def record_predict(model, X):
        if np.shape(X) == (n_test, width):
            meta_inputs.append(np.array(X, dtype=float))
        return predict(model, X)

    with patch.object(LogisticRegression, "predict", record_predict):
        native = nirs4all.run(
            _pipeline(), dataset, engine="dag-ml", allow_fallback=False, refit=True, random_state=42,
            workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0,
        )
    try:
        assert native.execution_engine == "dag-ml"
        assert meta_inputs
        # REFIT runs after CV, so its held-out test matrix is the last one recorded.
        delivered = meta_inputs[-1]

        persisted = read_native_results(native._dagml_results_dir)
        replay_manifest = persisted["manifest"]["stacking_replay"]
        estimators = {artifact["artifact_id"]: artifact["estimator"] for artifact in persisted["artifacts"]}
        branch_probabilities = [
            [np.asarray(estimators[producer["artifact_id"]].predict_proba(x_test))
             for producer in replay_manifest["base_producers"]
             if producer["producer_node"].startswith(f"branch:{branch}.")]
            for branch in range(2)
        ]
        assert [len(models) for models in branch_probabilities] == [2, 2]
        expected = np.column_stack([np.mean(models, axis=0) for models in branch_probabilities])
        # Distinct branch blocks make a swapped producer order observable.
        assert not np.allclose(expected[:, :n_classes], expected[:, n_classes:], rtol=0, atol=1e-4)
        np.testing.assert_allclose(delivered, expected, rtol=0, atol=1e-6)
        meta = estimators[replay_manifest["meta_artifact_id"]]
        assert meta.n_features_in_ == width

        archive = native.export(tmp_path / "probability_mean.n4a")
        meta_inputs.clear()
        with patch.object(LogisticRegression, "predict", record_predict), \
                patch.object(LogisticRegression, "fit", side_effect=AssertionError("fit on replay")):
            prediction = nirs4all.predict(archive, x_test)
        assert meta_inputs
        for replayed in meta_inputs:
            np.testing.assert_allclose(replayed, delivered, rtol=0, atol=1e-6)
        public_labels = np.asarray(labels)[np.argmax(meta.predict_proba(delivered), axis=1)]
        np.testing.assert_array_equal(np.asarray(prediction.y_pred, dtype=float).ravel(), public_labels)
    finally:
        native.close()


def test_probability_stacking_cv_only_is_explicitly_unsupported(tmp_path):
    """A supported full-refit composition must not imply CV-only lowering."""
    rng = np.random.default_rng(731)
    features = rng.normal(size=(60, 6))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0).astype(int)
    with pytest.raises(RtError, match="refit=False with branch, source fusion, or stacking") as error:
        nirs4all.run(_pipeline(), (features, labels), engine="dag-ml", refit=False,
                     workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert error.value.cause == "unsupported_shape"


def test_score_selection_is_lowered_or_rejected_explicitly() -> None:
    pipeline = _pipeline()
    pipeline[2]["merge"]["predictions"][0]["select"] = "best"
    pipeline[2]["merge"]["predictions"][0]["metric"] = "accuracy"
    detected = _detect_proba_mean_stacking_branch(pipeline)
    assert detected is not None
    assert detected[2][0]["select"] == "best"
    assert detected[2][0]["metric"] == "accuracy"
    pipeline[2]["merge"]["predictions"][0]["metric"] = "f1"
    assert _detect_proba_mean_stacking_branch(pipeline)[2][0]["metric"] == "f1"
    for unavailable_legacy_score in ("auc", "log_loss"):
        pipeline[2]["merge"]["predictions"][0]["metric"] = unavailable_legacy_score
        assert _detect_proba_mean_stacking_branch(pipeline)[2][0]["metric"] == unavailable_legacy_score


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("metric", ["f1", "auc", "log_loss"])
def test_legacy_merge_selection_metrics_complete_native_stacking(tmp_path, monkeypatch, mechanism, metric):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    rng = np.random.default_rng(731)
    features = rng.normal(size=(60, 6))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0).astype(int)
    pipeline = _pipeline()
    pipeline[2]["merge"]["predictions"][0].update({"select": "best", "metric": metric})
    legacy = _legacy_oracle.run(pipeline, (features, labels), engine="legacy", refit=False,
                          save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(legacy.cv_best_score)
    native = nirs4all.run(pipeline, (features, labels), engine="dag-ml", refit=True,
                         allow_fallback=False, workspace_path=tmp_path / metric,
                         save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.cv_best_score)
        reports = native._dagml_score_set["reports"]
        base_reports = [report for report in reports if str(report["producer_node"]).startswith("branch:")
                        and report["partition"] == "validation"]
        assert base_reports
        if metric == "f1":
            assert all(np.isfinite(report["metrics"]["f1"]) for report in base_reports)
        else:
            # Legacy has no ranked validation evidence for these two names in
            # this pipeline; both engines retain first-model fallback.
            assert all(metric not in report["metrics"] for report in base_reports)
    finally:
        native.close()
        legacy.close()
