"""Public Methods campaigns published directly to existing Core projects."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dag_ml
import n4m
import numpy as np
import pytest
from nirs4all_core import native_workspace
from nirs4all_core.methods import multimodal

import nirs4all
from nirs4all.api.portable_archive import read_portable_predictor_archive_v2, write_portable_predictor_archive_v2
from nirs4all.pipeline.dagml import methods_multimodal
from nirs4all.pipeline.dagml.native_workspace_projection import NativeWorkspacePublicationError
from nirs4all.workspace.store import WorkspaceStore
from tests.integration.api.test_methods_multimodal_u07 import example


def test_native_methods_project_reopens_and_predicts_without_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    created = native_workspace(project, "create", project_id="trial")
    monkeypatch.setattr("nirs4all.workspace.get_active_workspace", lambda: project)
    outcomes = {}
    for revision in (1, 2):
        pipeline = example.make_pipeline(backend="methods")
        if revision == 1:
            pipeline[-1].pop("_grid_")
        options: dict[str, Any] = {"workspace_path": project} if revision == 1 else {}
        trained = nirs4all.run(pipeline, example.make_cohort(), engine="dag-ml", verbose=0, random_state=17, **options)
        assert isinstance(trained, methods_multimodal.MethodsMultimodalRunResult)
        result = trained
        outcome = result._methods_multimodal_outcome.to_dict()
        metadata, = result.per_dataset.values()
        assert metadata["run_id"] == outcome["run_id"]
        assert metadata["workspace_id"] == created["workspace_id"]
        assert metadata["workspace_revision"] == revision
        outcomes[metadata["run_id"]] = outcome
        result.close()
    assert len(outcomes) == 2
    assert len({o["training_request_fingerprint"] for o in outcomes.values()}) == 2
    assert not (project / "store.sqlite").exists()
    assert not (project / "native_results").exists()

    backup = tmp_path / "backup"
    native_workspace(project, "backup", destination=str(backup), read_only=True)
    shutil.rmtree(project)
    restored = backup.rename(tmp_path / "moved")
    catalog = native_workspace(restored, "list", read_only=True)
    assert catalog["revision"] == 2
    assert {row["run_id"] for row in catalog["result"]["runs"]} == outcomes.keys()
    installation: dict[str, Any] = {
        "runtime": "python", "executable": str(Path(sys.executable).resolve()),
        "components": [
            {"id": "controller", "path": multimodal.__file__},
            {"id": "n4m", "path": n4m.library_path()},
            {"id": "sdk-controller", "path": methods_multimodal.__file__},
            {"id": "dag-ml", "path": dag_ml._dag_ml.__file__},
        ],
    }
    for entry in catalog["result"]["runs"]:
        run_id = entry["run_id"]
        outcome = outcomes[run_id]
        inventory, = entry["inventories"]
        verified = native_workspace(restored, "verify_installations", read_only=True, run_id=run_id, installations=[installation])
        assert verified["result"]["installation_indices"] == dict.fromkeys(entry["predictor_node_ids"], 0)
        assert entry["requirements"] == [{"runtime": "python", "node": node, "lock_sha256": inventory["lock_sha256"]}
                                          for node in entry["predictor_node_ids"]]
        assert native_workspace(restored, "query", read_only=True, run_id=run_id)["result"]["score_set"] == outcome["score_set"]
        observed = native_workspace(restored, "query_observations", read_only=True, run_id=run_id)["result"]
        assert observed["blocks"] == outcome["oof_averages"] + outcome["ensemble_averages"]

    for component in ("sdk-controller", "dag-ml"):
        changed = [dict(item, path=__file__) if item["id"] == component else item for item in installation["components"]]
        with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
            native_workspace(restored, "verify_installations", read_only=True, run_id=run_id,
                             installations=[{**installation, "components": changed}])

    exported = tmp_path / "export"
    native_workspace(restored, "export_training", read_only=True, run_id=metadata["run_id"], destination=str(exported))
    assert json.loads((exported / "training_request.json").read_text()) == result.methods_multimodal_training_request
    archive = tmp_path / "winner.n4a"
    prediction = example.make_cohort(29, prediction=True)
    with patch.object(dag_ml, "execute_training", side_effect=AssertionError("unexpected training")), \
            patch.object(n4m.MultimodalPipeline, "fit", side_effect=AssertionError("unexpected fit")):
        write_portable_predictor_archive_v2(
            archive, archive_id="archive:restored",
            outcome=dag_ml.TrainingOutcome.from_path(str(exported / "outcome.json")),
            package=dag_ml.PortablePredictorPackage.from_path(str(exported / "package.json")),
        )
        expected = nirs4all.predict(result.export(tmp_path / "original.n4a"), prediction, verbose=0)
        np.testing.assert_array_equal(nirs4all.predict(archive, prediction, verbose=0).y_pred, expected.y_pred)


def test_native_project_accepts_measured_sklearn_projection(tmp_path: Path) -> None:
    project = tmp_path / "project"
    identity = native_workspace(project, "create", project_id="trial")
    cohort = example.make_cohort()
    with nirs4all.run(
        example.make_pipeline(backend="sklearn"), cohort,
        engine="dag-ml", verbose=0, random_state=17, workspace_path=project,
    ) as result:
        (run,) = result.per_dataset.values()
        assert run["execution_lane"] == "host_callback"
        assert np.isfinite(result.cv_best_score)
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        assert np.isfinite(final["y_pred"]).all()
        assert set(final["metadata"]["physical_sample_id"]) == {
            identity for identity, partition in zip(cohort.sample_ids, cohort.partitions, strict=True) if partition == "test"
        }
    assert run["workspace_id"] == identity["workspace_id"]
    assert run["workspace_revision"] == identity["revision"] + 1
    with patch("joblib.load", side_effect=AssertionError("workspace inspection loaded the fitted predictor")):
        with WorkspaceStore.open_readonly(project) as workspace:
            workspace.check_identity(run["workspace_id"], run["workspace_revision"])
            stored = workspace.get_prediction(final["id"], load_arrays=True)
    assert stored is not None
    assert stored["sample_ids"] == list(final["metadata"]["physical_sample_id"])
    np.testing.assert_array_equal(stored["y_pred"], final["y_pred"])
    assert not (project / "store.sqlite").exists()


def test_native_project_rejects_unsupported_projection_before_fit(tmp_path: Path) -> None:
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="trial")
    before = native_workspace(project, "list", read_only=True)
    pipeline, cohort = example.make_pipeline(backend="methods"), example.make_cohort()
    with patch("nirs4all.pipeline.dagml.run_backend._dispatch_run", side_effect=AssertionError("unexpected execution")):
        for options, message in (
            ({"save_artifacts": False}, "requires save_artifacts=True"),
            ({"project": "another"}, "cannot be attached to a Python run group"),
        ):
            with pytest.raises(ValueError, match=message):
                nirs4all.run(pipeline, cohort, engine="dag-ml", verbose=0, workspace_path=project, **options)
        with patch.object(n4m, "library_path", return_value=""), pytest.raises(ValueError, match="loaded Methods library"):
            nirs4all.run(pipeline, cohort, engine="dag-ml", verbose=0, workspace_path=project)
    assert native_workspace(project, "list", read_only=True) == before
    assert not (project / "store.sqlite").exists()
    assert not (project / "native_results").exists()


def test_a_commit_during_training_does_not_lose_the_result(tmp_path: Path) -> None:
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="trial")
    execute = dag_ml.execute_training

    def concurrent_write(*args: Any, **kwargs: Any) -> Any:
        native_workspace(project, "register", artifact_id="external", controller="external",
                         requirements=[{"runtime": "python", "node": "other", "lock_sha256": "1" * 64}])
        return execute(*args, **kwargs)

    pipeline = example.make_pipeline(backend="methods")
    pipeline[-1].pop("_grid_")
    with patch.object(dag_ml, "execute_training", side_effect=concurrent_write) as trained:
        result = nirs4all.run(pipeline, example.make_cohort(), engine="dag-ml", workspace_path=project, verbose=0)
    trained.assert_called_once()
    catalog = native_workspace(project, "list", read_only=True)
    assert catalog["revision"] == 2
    (dataset,) = result.per_dataset.values()
    assert [run["run_id"] for run in catalog["result"]["runs"]] == [dataset["run_id"]]


def test_a_file_replaced_during_the_training_is_named_and_the_run_is_stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The training used the loaded code, so the run keeps the inventory measured before it."""
    # Simulate updating just the measured SDK file, without altering the installed package.
    controller = tmp_path / "controller.py"
    shutil.copyfile(methods_multimodal.__file__, controller)
    monkeypatch.setattr(methods_multimodal, "__file__", str(controller))
    execute = dag_ml.execute_training

    def replace_after_fit(*args: Any, **kwargs: Any) -> Any:
        training = execute(*args, **kwargs)
        controller.write_text("# Updated SDK controller", encoding="utf-8")
        return training

    pipeline = example.make_pipeline(backend="methods")
    pipeline[-1].pop("_grid_")
    project = tmp_path / "project"
    with patch.object(dag_ml, "execute_training", side_effect=replace_after_fit), pytest.warns(UserWarning, match="changed during the training: .*controller.py"):
        result = nirs4all.run(pipeline, example.make_cohort(), engine="dag-ml", workspace_path=project, verbose=0)
    (dataset,) = result.per_dataset.values()
    assert [run["run_id"] for run in native_workspace(project, "list", read_only=True)["result"]["runs"]] == [dataset["run_id"]]


def test_publication_conflict_retains_the_completed_result(tmp_path: Path) -> None:
    project = tmp_path / "project"
    original = native_workspace(project, "create", project_id="trial")
    execute = dag_ml.execute_training

    def concurrent_write(*args: Any, **kwargs: Any) -> Any:
        training = execute(*args, **kwargs)
        project.rename(tmp_path / "original")
        replacement = native_workspace(project, "create", project_id="trial")
        assert original["workspace_id"] != replacement["workspace_id"]
        assert original["revision"] == replacement["revision"]
        return training

    pipeline = example.make_pipeline(backend="methods")
    pipeline[-1].pop("_grid_")
    with patch.object(dag_ml, "execute_training", side_effect=concurrent_write) as trained, pytest.raises(NativeWorkspacePublicationError, match="workspace_identity_mismatch") as error:
        nirs4all.run(pipeline, example.make_cohort(), engine="dag-ml", workspace_path=project, verbose=0)
    trained.assert_called_once()
    catalog = native_workspace(project, "list", read_only=True)
    assert catalog["revision"] == 0
    assert not catalog["result"]["runs"]
    with patch.object(dag_ml, "execute_training", side_effect=AssertionError("unexpected training")):
        result = error.value.result
        package = read_portable_predictor_archive_v2(result.export(tmp_path / "recovered.n4a"))
        assert package.to_dict()["package_fingerprint"] == result._methods_multimodal_package.to_dict()["package_fingerprint"]
