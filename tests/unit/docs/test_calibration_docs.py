"""The code of the pages about prediction intervals and native tuning runs as it is written."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

import nirs4all
from nirs4all.api.run import run

PAGES = Path(__file__).resolve().parents[3] / "docs" / "source" / "user_guide" / "models"


@pytest.mark.parametrize("page", ["calibration_and_robustness.md", "native_tuning_conformal.md"])
def test_the_code_of_the_page_runs(page, tmp_path, monkeypatch):
    text = (PAGES / page).read_text(encoding="utf-8")
    script = tmp_path / "page.py"
    script.write_text("\n".join(re.findall(r"```python\n(.*?)```", text, re.S)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    seen = runpy.run_path(str(script))
    interval = (seen.get("intervals") or seen["result"].prediction).interval(0.9)
    assert (interval.lower < interval.upper).all()


@pytest.mark.parametrize("page", ["calibration_and_robustness.md", "native_tuning_conformal.md"])
def test_the_functions_that_the_page_names_exist(page):
    named = set(re.findall(r"nirs4all\.([A-Za-z]\w*)", (PAGES / page).read_text(encoding="utf-8")))
    assert named and not [name for name in named if not hasattr(nirs4all, name)]


def test_run_docstring_describes_current_native_tuning_subset() -> None:
    """The public run() docstring must not describe implemented tuning as rejected."""
    doc = run.__doc__ or ""
    assert "Typed native tuning specification" in doc
    assert "single estimator or linear sklearn-like" in doc
    assert "workspace persistence/resume" in doc
    assert "run(tuning=..., calibration=...)" in doc
    assert "TunedSingleEstimatorConformalResult" in doc
    assert "intentionally rejected until" not in doc
