"""Facts that a guide repeats from the package or from Core."""

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all

ROOT = Path(__file__).resolve().parents[3]


def test_every_place_names_the_same_versions_of_methods() -> None:
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    needed, = {name.replace(" ", "") for name in dependencies if name.startswith("nirs4all-methods")}
    for place, times in ((".github/workflows/methods-installed.yml", 2), ("docs/source/guide/interfaces.md", 1)):
        assert re.findall(r"nirs4all-methods>=[\d.]+,<[\d.]+", (ROOT / place).read_text(encoding="utf-8")) == [needed] * times, place


def test_the_guide_lists_the_changes_of_spectra_that_core_makes() -> None:
    page = (ROOT / "docs/source/user_guide/models/calibration_and_robustness.md").read_text(encoding="utf-8")
    kinds = re.findall(r"^\| `(spectral_\w+)` \| \S", page, flags=re.M)
    x = np.random.default_rng(0).normal(size=(20, 5))
    y, model = x[:, 0], Ridge().fit(x, x[:, 0])
    with pytest.raises(ValueError, match="spectral_noise") as refused:
        nirs4all.robustness(model, (x, y), scenarios=[{"kind": "spectral_other", "severity": 0.1}])
    assert sorted(kinds) == sorted(set(re.findall(r"spectral_(?!other)\w+", str(refused.value))))
    report = nirs4all.robustness(model, (x, y), scenarios=[{"kind": kind, "severity": 0.1} for kind in kinds])
    changed = nirs4all.robustness_rows(report)["scenario"].tolist()
    assert len(changed) == len(set(changed)) == 6 and changed[0] == "unchanged"
