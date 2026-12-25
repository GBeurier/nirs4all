"""Observable regression witnesses for logging audit findings."""

import logging
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

from nirs4all.core.logging.formatters import FileFormatter, JsonFormatter
from nirs4all.core.logging.handlers import RotatingRunFileHandler
from nirs4all.workspace.compat import _sqlite_has_prediction_arrays


def test_log_size_rotation_finishes_and_retains_written_record(tmp_path):
    handler = RotatingRunFileHandler(tmp_path, "run", max_bytes=1, compress_rotated=False)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            record = logging.LogRecord("audit", logging.INFO, "audit", 1, "kept", (), None)
            executor.submit(handler.emit, record).result(timeout=2)
        assert "kept" in (tmp_path / "run.log").read_text()
    finally:
        handler.close()


def test_log_retention_preserves_current_log(tmp_path):
    (tmp_path / "old.log").write_text("old")
    handler = RotatingRunFileHandler(tmp_path, "current", max_runs=1, max_age_days=None)
    try:
        assert (tmp_path / "current.log").is_file()
        assert not (tmp_path / "old.log").exists()
    finally:
        handler.close()


def test_file_formatter_does_not_change_other_handlers_record():
    record = logging.LogRecord("audit", logging.INFO, "audit", 1, "value %s", (3,), None)
    record.branch_name = "branch_a"
    formatter = FileFormatter()
    first = formatter.format(record)
    assert formatter.format(record) == first
    assert record.msg == "value %s"
    assert record.getMessage() == "value 3"
    assert "value 3 [branch=" not in JsonFormatter().format(record)


def test_workspace_probe_encodes_special_uri_characters(tmp_path):
    path = tmp_path / ("store#1.sqlite" if os.name == "nt" else "store?#1.sqlite")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE prediction_arrays (id TEXT)")
    assert _sqlite_has_prediction_arrays(path)
    assert not (tmp_path / "store").exists()
