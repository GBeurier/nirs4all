"""Regression test of the workspace probe."""

import os
import sqlite3

from nirs4all.workspace.compat import _sqlite_has_prediction_arrays


def test_workspace_probe_encodes_special_uri_characters(tmp_path):
    path = tmp_path / ("store#1.sqlite" if os.name == "nt" else "store?#1.sqlite")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE prediction_arrays (id TEXT)")
    assert _sqlite_has_prediction_arrays(path)
    assert not (tmp_path / "store").exists()
