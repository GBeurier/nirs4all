"""Names outside the code page of the system, as Greek letters on a French Windows."""

import os
import subprocess
import sys


def _python(code, folder, **settings):
    return subprocess.run([sys.executable, "-c", code], cwd=folder, env={**os.environ, **settings}, capture_output=True, timeout=120)


def test_predictions_are_saved_as_utf8(tmp_path):
    code = """
from nirs4all.data._predictions.result import PredictionResult, PredictionResultsList
row = {"dataset_name": "wheat", "model_name": "PLS \\u03b2", "partition": "test", "y_true": [1.0], "y_pred": [1.5]}
PredictionResultsList([PredictionResult(row)]).save(".", "saved.csv")
"""
    # On Linux, these settings give text files a narrow encoding, as on Windows.
    done = _python(code, tmp_path, LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    assert done.returncode == 0, done.stderr
    assert "PLS β" in (tmp_path / "saved.csv").read_text(encoding="utf-8")
