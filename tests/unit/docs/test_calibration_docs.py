"""The code of the pages about prediction intervals runs as it is written."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

import nirs4all

PAGES = Path(__file__).resolve().parents[3] / "docs" / "source" / "user_guide" / "models"


@pytest.mark.parametrize("page", ["calibration_and_robustness.md"])
def test_the_code_of_the_page_runs(page, tmp_path, monkeypatch):
    text = (PAGES / page).read_text(encoding="utf-8")
    script = tmp_path / "page.py"
    script.write_text("\n".join(re.findall(r"```python\n(.*?)```", text, re.S)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    seen = runpy.run_path(str(script))
    found = [value.intervals for value in seen.values() if isinstance(value, nirs4all.Predictions)]
    limits = next(table for table in found if 0.9 in set(table["coverage"]))
    assert (limits["lower"] < limits["upper"]).all()


@pytest.mark.parametrize("page", ["calibration_and_robustness.md"])
def test_the_functions_that_the_page_names_exist(page):
    named = set(re.findall(r"nirs4all\.([A-Za-z]\w*)", (PAGES / page).read_text(encoding="utf-8")))
    assert named and not [name for name in named if not hasattr(nirs4all, name)]

