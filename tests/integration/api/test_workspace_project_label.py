"""Public run labels and native workspace destinations are independent."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace.store import WorkspaceStore


def _cohort():
    x = np.arange(60, dtype=np.float64).reshape(15, 4)
    return x, np.sin(x[:, 0])


@pytest.mark.parametrize("from_session", [False, True], ids=["direct", "session-default"])
def test_run_rejects_path_as_project_label_before_fit_or_write(tmp_path, monkeypatch, from_session):
    label = tmp_path / "mistaken-directory"
    workspace = tmp_path / "actual-directory"
    recipe = [KFold(3), Ridge()]
    calls = []

    original_fit = Ridge.fit

    def observe_fit(self, *args, **kwargs):
        calls.append(True)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", observe_fit)
    run_options: dict[str, Any] = {"workspace_path": workspace, "save_artifacts": False, "save_charts": False, "verbose": 0}
    with nirs4all.session(**({"project": label} if from_session else {})) as session:
        if not from_session:
            run_options["project"] = label
        with pytest.raises(TypeError, match="project must be a string run label or None.*workspace_path"):
            nirs4all.run(recipe, _cohort(), session=session, **run_options)

    assert not calls
    assert not workspace.exists()
    assert not label.exists()


def test_run_preserves_project_label_separately_from_path_and_core_id(tmp_path):
    workspace = tmp_path / "storage"
    native_workspace(workspace, "create", project_id="physical-catalogue")
    label = "Trial / NIR café"
    recipe = [KFold(3), Ridge()]
    with nirs4all.session(project=Path("ignored-default")) as session, nirs4all.run(
        recipe, _cohort(), session=session, project=label, workspace_path=workspace,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        assert result.num_predictions > 0

    catalog = native_workspace(workspace, "list", read_only=True)
    assert catalog["project_id"] == "physical-catalogue"
    with WorkspaceStore.open_readonly(workspace) as store:
        assert store.list_runs(project_id=label)["project_id"].to_list() == [label]
        assert store.list_runs(project_id="physical-catalogue").is_empty()
