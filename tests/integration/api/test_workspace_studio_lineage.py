"""Studio associations stay attached to the exact Core runs across snapshots."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.studio_lineage import STUDIO_LINEAGE_PROFILE, record_studio_run_provenance
from nirs4all.api.studio_scientific import StudioScientificJobError
from nirs4all.data import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


@needs_read_at_revision
def test_studio_lineage_is_exact_atomic_and_snapshot_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="studio-lineage")
    x = np.random.default_rng(42).normal(size=(24, 4))
    data = SpectroDataset("grain")
    data.set_task_type("regression")
    data.add_samples(x, {"partition": "train"})
    data.add_targets(x[:, 0] + x[:, 1] ** 2)
    run_ids = []
    for name in ("first", "second"):
        with nirs4all.run(
            [KFold(3), Ridge()], data, name=name, engine="dag-ml", workspace_path=project,
            save_artifacts=True, save_charts=False, verbose=0,
        ) as trained:
            (dataset,) = trained.per_dataset.values()
            run_ids.append(dataset["run_id"])
    first, second = run_ids
    provenance = {"job_id": "job.1", "dataset_ids_by_hash": {data.content_hash(): "studio.grain"}}
    catalog = native_workspace(project, "list", read_only=True)
    by_id = {entry["run_id"]: entry["sha256"] for entry in catalog["result"]["runs"]}

    with patch("joblib.load", side_effect=AssertionError("Studio lineage inspection loaded a fitted model")):
        with open_workspace(project, snapshot=True) as pinned:
            assert pinned.records(STUDIO_LINEAGE_PROFILE) == []
            assert record_studio_run_provenance(project, [first], provenance) == {first: "studio.grain"}
            assert pinned.records(STUDIO_LINEAGE_PROFILE) == []

        linked = native_workspace(project, "list", read_only=True)
        with pytest.raises(StudioScientificJobError, match="already belongs"):
            record_studio_run_provenance(project, [second, first], {**provenance, "job_id": "job.2"})
        assert native_workspace(project, "list", read_only=True) == linked
        with WorkspaceStore.open_readonly(project) as store:
            assert "studio_provenance" not in store.get_run(second)["config"]

        assert record_studio_run_provenance(project, run_ids, provenance) == dict.fromkeys(run_ids, "studio.grain")
        updated = native_workspace(project, "list", read_only=True)
        assert updated["revision"] == linked["revision"] + 1
        assert record_studio_run_provenance(project, run_ids, provenance) == dict.fromkeys(run_ids, "studio.grain")
        assert native_workspace(project, "list", read_only=True) == updated

        backup = tmp_path / "backup"
        native_workspace(project, "backup", read_only=True, destination=str(backup), expected_revision=updated["revision"])
        project.rename(tmp_path / "offline-source")
        with open_workspace(backup) as reopened:
            records = reopened.records(STUDIO_LINEAGE_PROFILE)
            assert len(records) == 2
            assert {
                (ref["run_id"], ref["sha256"]) for record in records for ref in record["references"]
            } == set(by_id.items())
        with WorkspaceStore.open_readonly(backup) as store:
            for run_id in run_ids:
                run = store.get_run(run_id)
                assert run["config"]["studio_provenance"] == provenance
                assert run["datasets"][0]["linked_dataset_id"] == "studio.grain"
        assert not (backup / "store.sqlite").exists()
