from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import open_workspace


def test_a_run_in_the_folder_of_an_old_script_says_how_to_choose_another_one(tmp_path, monkeypatch):
    monkeypatch.delenv("NIRS4ALL_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    old = tmp_path / "workspace" / "store.sqlite"
    old.parent.mkdir()
    with closing(sqlite3.connect(old)) as connection, connection:
        connection.execute("CREATE TABLE runs (run_id TEXT)")
    content = old.read_bytes()
    X = np.random.default_rng(0).normal(size=(12, 3))
    data = X, X @ [1.0, 2.0, 3.0]

    for options in ({}, {"workspace_path": old.parent}):
        with pytest.raises(Exception, match=r"workspace.*nirs4all 1\.10 or an earlier version wrote it.*\.n4a.*give another one"):
            nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0, **options)
    assert [file.name for file in old.parent.iterdir()] == ["store.sqlite"]
    nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0, workspace_path=tmp_path / "new").close()
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "newer"))
    nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0).close()
    assert (tmp_path / "new" / "catalog.sqlite").exists() and (tmp_path / "newer" / "catalog.sqlite").exists()
    assert old.read_bytes() == content


def test_an_empty_file_with_the_old_name_does_not_block_a_workspace(tmp_path):
    X = np.random.default_rng(0).normal(size=(12, 3))
    data = X, X @ [1.0, 2.0, 3.0]
    for _ in range(2):
        nirs4all.run([KFold(2), Ridge()], data, save_charts=False, verbose=0, workspace_path=tmp_path).close()
        sqlite3.connect(tmp_path / "store.sqlite").close()  # As the pages of 1.10 do. It writes 0 bytes.
        assert (tmp_path / "store.sqlite").stat().st_size == 0
    with open_workspace(tmp_path) as workspace:
        assert len(workspace.runs()) == 2


def test_a_list_of_runs_does_not_load_the_training(tmp_path):
    X = np.random.default_rng(0).normal(size=(12, 3))
    nirs4all.run([KFold(2), Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "project").close()
    code = """
import sys
from nirs4all.workspace import open_workspace

with open_workspace(sys.argv[1]) as workspace:
    assert len(workspace.find_runs()) == 1
assert not {"nirs4all.api", "sklearn"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "project")], check=True, timeout=120)
