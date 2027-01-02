from __future__ import annotations

import subprocess
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace


def test_a_run_goes_to_the_folder_of_the_environment_or_of_the_call(tmp_path, monkeypatch):
    X = np.random.default_rng(0).normal(size=(12, 3))
    data = X, X @ [1.0, 2.0, 3.0]
    nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0, workspace_path=tmp_path / "new").close()
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "newer"))
    nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0).close()
    for name in ("new", "newer"):
        with open_workspace(tmp_path / name) as workspace:
            assert len(workspace.results().runs) == 1


def test_a_list_of_runs_does_not_load_the_training(tmp_path):
    X = np.random.default_rng(0).normal(size=(12, 3))
    nirs4all.run([KFold(2), Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "project").close()
    code = """
import sys
from nirs4all import open_workspace

with open_workspace(sys.argv[1]) as workspace:
    assert len(workspace.results().runs) == 1
assert not {"nirs4all.api", "sklearn"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "project")], check=True, timeout=120)
