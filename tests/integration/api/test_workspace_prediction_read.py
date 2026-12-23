"""Look up SDK prediction IDs and arrays in a pinned native Core project."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.workspace.store import WorkspaceStore


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="prediction-read")
    return path


def _snapshot(project):
    return {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}


def _run(project, pipeline, x, y):
    return nirs4all.run(
        pipeline, (x, y, {"train": 24}), engine="dag-ml", workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    )


def _assert_arrays(loaded, original):
    assert loaded["prediction_id"] == original["id"]
    assert loaded["partition"] == original["partition"]
    assert loaded["fold_id"] == str(original["fold_id"])
    assert loaded["n_samples"] == len(original["sample_indices"])
    assert loaded["sample_metadata"]["physical_sample_id"] == original["metadata"]["physical_sample_id"]
    np.testing.assert_array_equal(loaded["sample_indices"], original["sample_indices"])
    assert loaded["scores"] == original["scores"]
    for field in ("y_true", "y_pred", "y_proba"):
        if original[field] is None or np.asarray(original[field]).size == 0:
            assert loaded[field] is None
        else:
            assert isinstance(loaded[field], np.ndarray)
            np.testing.assert_array_equal(loaded[field], original[field])


def test_native_prediction_ids_restore_fold_and_final_arrays_at_the_pinned_revision(project):
    x = np.random.default_rng(42).normal(size=(32, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    with _run(project, [KFold(3, shuffle=True, random_state=5), LogisticRegression()], x, y) as result:
        public = result.predictions.to_dicts()
        (dataset,) = result.per_dataset.values()
    fold, = [r for r in public if (r["partition"], str(r["fold_id"])) == ("val", "0")]
    final, = [r for r in public if (r["partition"], str(r["fold_id"])) == ("test", "final")]
    before = _snapshot(project)

    with patch("joblib.load", side_effect=AssertionError("workspace prediction read hydrated fitted state")):
        with WorkspaceStore.open_readonly(project) as store:
            (chain,) = store.query_chain_summaries(run_id=dataset["run_id"]).to_dicts()
            chain_id = chain["chain_id"]
            for original in (fold, final):
                (descriptor,) = store.get_chain_predictions(chain_id, original["partition"], str(original["fold_id"])).to_dicts()
                prediction_id = descriptor["prediction_id"]
                assert prediction_id == original["id"]
                assert descriptor["chain_id"] == chain_id
                metadata = store.get_prediction(prediction_id)
                assert metadata is not None
                assert metadata["chain_id"] == chain_id
                assert not {"y_true", "y_pred", "y_proba", "sample_indices", "sample_metadata"} & metadata.keys()
                loaded = store.get_prediction(prediction_id, load_arrays=True)
                assert loaded is not None
                assert loaded["run_id"] == dataset["run_id"] and loaded["chain_id"] == chain_id
                _assert_arrays(loaded, original)

            assert store.get_prediction("missing-prediction", load_arrays=True) is None
            assert _snapshot(project) == before
            assert not (project / "store.sqlite").exists()

            with WorkspaceStore.open_readonly(project) as unread:
                native_workspace(
                    project, "remove_run", workspace_id=dataset["workspace_id"],
                    expected_revision=dataset["workspace_revision"], run_id=dataset["run_id"],
                )
                # The run that a store has read stays that of its revision. Another read is refused.
                kept = store.get_prediction(final["id"], load_arrays=True)
                assert kept is not None
                _assert_arrays(kept, final)
                with pytest.raises(RuntimeError, match="revision_conflict"):
                    unread.get_prediction(final["id"], load_arrays=True)
                with pytest.raises(RuntimeError, match="revision_conflict"):
                    unread.get_chain_predictions(chain_id)

        with WorkspaceStore.open_readonly(project) as reopened:
            assert reopened.get_prediction(final["id"], load_arrays=True) is None
    assert not (project / "store.sqlite").exists()


def test_native_prediction_lookup_restores_full_train_validation_alias_by_its_own_id(project):
    x = np.random.default_rng(18).normal(size=(32, 3)).astype(np.float32)
    y = (x[:, 0] + x[:, 2] ** 2).astype(np.float32)
    with pytest.warns(NoSplitEvaluationWarning, match="the test set is also used as validation"):
        result = _run(project, [Ridge()], x, y)
    with result:
        public = {row["partition"]: row for row in result.predictions.to_dicts()}
        (dataset,) = result.per_dataset.values()
    assert public.keys() == {"train", "val", "test"}
    assert public["val"]["id"] != public["test"]["id"]
    before = _snapshot(project)
    with patch("joblib.load", side_effect=AssertionError("display alias hydrated fitted state")):
        with open_workspace(project) as workspace:
            native_rows = workspace.query_predictions(dataset["run_id"])
            assert {row["partition"] for row in native_rows} == {"train", "test"}
        with WorkspaceStore.open_readonly(project) as store:
            (chain,) = store.query_chain_summaries(run_id=dataset["run_id"]).to_dicts()
            assert chain["cv_fold_count"] == 0
            assert chain["cv_val_score"] is None
            records = list(store.iter_prediction_records(run_id=dataset["run_id"]))
            assert len(records) == 2
            assert {row["partition"] for row in records} == {"train", "test"}
            for record in records:
                original = public[record["partition"]]
                assert record["prediction_id"] == original["id"]
                assert record["val_score"] is None and "val" not in record["scores"]
                assert record["sample_ids"] == record["sample_metadata"]["physical_sample_id"]
                assert record["result_metadata"]["workspace_run"]["run_id"] == dataset["run_id"]
                np.testing.assert_array_equal(record["y_pred"], original["y_pred"])
            assert list(store.iter_prediction_records(dataset_name="unknown")) == []
            assert all("y_pred" not in row for row in store.iter_prediction_records(load_arrays=False))
            for role in ("val", "test"):
                (descriptor,) = store.get_chain_predictions(chain["chain_id"], partition=role, fold_id="final").to_dicts()
                assert descriptor["native_partition"] == descriptor["validation_alias"] == "test"
                assert descriptor["val_score"] is None
                restored = store.get_prediction(descriptor["prediction_id"], load_arrays=True)
                assert restored is not None
                _assert_arrays(restored, public[role])
                assert restored["val_score"] == public["test"]["test_score"]
                assert restored["result_metadata"]["evaluation"]["test_used_for_selection"] is False
                assert "val" not in restored["result_metadata"]["dagml_projection"]["score_provenance"]
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()
