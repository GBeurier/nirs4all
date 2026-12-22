"""Reopen public Predictions from a linked SDK publication in Core."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import Predictions
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="public-predictions")
    return path


def _snapshot(project):
    return {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}


def _roundtrip(project, original, dataset, selection, selected_id, *, child_by_prediction=None):
    dataset_name = original[0]["dataset_name"]
    before = _snapshot(project)
    orig_by_id = {row["id"]: row for row in original}
    assert len(orig_by_id) == len(original)
    fields = ("chain_id", "pipeline_uid", "config_name", "dataset_name", "model_name", "model_classname", "preprocessings",
              "step_idx", "partition", "refit_context", "task_type", "metric", "val_score", "train_score", "test_score", "scores")
    with patch("joblib.load", side_effect=AssertionError("public predictions read hydrated fitted state")):
        for load_arrays in (True, False):
            with Predictions.from_workspace(project, dataset_name=dataset_name, load_arrays=load_arrays) as reopened:
                rows = reopened.to_dicts(load_arrays=load_arrays)
                assert len(rows) == len(original)
                assert {row["id"] for row in rows} == orig_by_id.keys()
                selected = reopened.get_best(**selection)
                if child_by_prediction is None:
                    assert selected is not None and selected["id"] == selected_id
                else:
                    # The child experiments have no common validation evidence.
                    assert selected is None and selected_id is None
                for row in rows:
                    source = orig_by_id[row["id"]]
                    assert row["chain_id"] and row["pipeline_uid"]
                    assert {key: row.get(key) for key in fields} == {key: source.get(key) for key in fields}
                    assert str(row["fold_id"]) == str(source["fold_id"])
                    assert row["result_metadata"]["workspace_run"] == source["result_metadata"]["workspace_run"]
                    expected_run = child_by_prediction[row["id"]] if child_by_prediction is not None else dataset["run_id"]
                    assert row["result_metadata"]["workspace_run"]["run_id"] == expected_run
                    projection = source["result_metadata"]["dagml_projection"]
                    for key in ("variant_id", "producer_node", "role", "target_domain_context", "target_domains"):
                        if key in projection:
                            assert row["result_metadata"]["dagml_projection"][key] == projection[key]
                    if load_arrays:
                        assert (row.get("metadata") or {}).get("physical_sample_id", []) == (
                            source.get("metadata") or {}
                        ).get("physical_sample_id", [])
                        for key in ("y_true", "y_pred", "y_proba", "sample_indices"):
                            np.testing.assert_array_equal([] if row.get(key) is None else row[key], [] if source.get(key) is None else source[key])
                    else:
                        assert not {"y_true", "y_pred", "y_proba", "X", "spectra"} & row.keys()
                for row in reopened.to_dicts(load_arrays=False):
                    assert not {"y_true", "y_pred", "y_proba", "X", "spectra"} & row.keys()
                if not load_arrays:
                    for row in reopened.to_dicts(load_arrays=True):
                        assert all(row.get(key) is None or np.asarray(row[key]).size == 0 for key in ("y_true", "y_pred", "y_proba"))

        with Predictions.from_workspace(project, dataset_name="absent-dataset") as absent:
            assert absent.to_dicts() == []
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()


def test_public_predictions_roundtrip_retained_ridge_cv_and_holdout(project):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5)).astype(np.float32)
    y = (10 + 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, len(x))).astype(np.float32)
    pipeline = [StandardScaler(), KFold(3, shuffle=True, random_state=42), Ridge()]
    selection = {"metric": "rmse", "score_scope": "refit"}
    with nirs4all.run(
        pipeline, (x, y, {"train": 48}), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        original = result.predictions.to_dicts()
        (dataset,) = result.per_dataset.values()
        selected = result.predictions.get_best(**selection)
        assert selected is not None
        assert selected["id"] == result.best["id"]
        assert selected["chain_id"] == dataset["run_id"]
        assert selected["partition"] == "test" and selected["fold_id"] == "final"
    _roundtrip(project, original, dataset, selection, selected["id"])


def test_public_predictions_roundtrip_score_only_macro_with_target_domains(project):
    x = np.random.default_rng(29).normal(size=(48, 6))
    y = 3 * x[:, 0] + 0.1 * x[:, 1]
    pipeline = [
        {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="quantile")},
        KFold(3, shuffle=True, random_state=7),
        LogisticRegression(),
    ]
    data = {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]}
    selection = {"metric": "balanced_accuracy", "score_scope": "folds", "fold_id": "macro"}
    with nirs4all.run(
        pipeline, data, engine="dag-ml", workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        original = result.predictions.to_dicts()
        (dataset,) = result.per_dataset.values()
        macro, = [row for row in original if row["fold_id"] == "macro"]
        assert macro["result_metadata"]["dagml_projection"]["target_domain_context"]
        assert not np.asarray(macro["y_pred"]).size
        selected = result.predictions.get_best(**selection)
        assert selected is not None and selected["id"] == macro["id"]
    _roundtrip(project, original, dataset, selection, selected["id"])


def test_public_predictions_roundtrip_full_train_variants(project):
    x = np.random.default_rng(814).normal(size=(32, 5))
    y = x[:, 0] - x[:, 1] ** 2
    pipeline = [StandardScaler(), {"model": {"_or_": [Ridge(0.1), Ridge(10)]}}]
    selection = {"metric": "rmse", "score_scope": "refit"}
    with pytest.warns(NoSplitEvaluationWarning, match="the test set is also used as validation"):
        trained = nirs4all.run(
            pipeline, (x, y, {"train": 24}), engine="dag-ml", workspace_path=project,
            save_artifacts=False, save_charts=False, verbose=0,
        )
    with trained as result:
        original = result.predictions.to_dicts()
        (dataset,) = result.per_dataset.values()
        assert len({row["chain_id"] for row in original}) == 2
        assert {row["fold_id"] for row in original} == {"final"}
        # A no-CV batch publishes independent project runs, one per child.
        child_by_prediction = {
            row["id"]: child.per_dataset[row["dataset_name"]]["run_id"]
            for child in result.runs for row in child.predictions.to_dicts()
        }
        assert set(child_by_prediction) == {row["id"] for row in original}
        assert len(set(child_by_prediction.values())) == 2
        assert set(child_by_prediction.values()) == {run["run_id"] for run in dataset["runs"]}
        assert result.predictions.get_best(**selection) is None
        assert not result.best and np.isnan(result.best_rmse)
        for alpha, child in zip((0.1, 10.0), result.runs, strict=True):
            reference = make_pipeline(StandardScaler(), Ridge(alpha)).fit(x[:24], y[:24])
            (row,) = child.predictions.filter_predictions(partition="test", fold_id="final")
            np.testing.assert_array_equal(row["sample_indices"], np.arange(24, 32))
            np.testing.assert_allclose(row["y_pred"], reference.predict(x[24:]), atol=1e-6, rtol=1e-6)
            assert row["test_score"] == pytest.approx(np.sqrt(np.mean((reference.predict(x[24:]) - y[24:]) ** 2)), abs=1e-6)
    _roundtrip(project, original, dataset, selection, None, child_by_prediction=child_by_prediction)
