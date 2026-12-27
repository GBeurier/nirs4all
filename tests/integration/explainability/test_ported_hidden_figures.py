"""The figures of an explanation are shown, unless the call hides them.

Replaces the 1.10.0 test which checked the same rule through the private runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import MinMaxScaler

import nirs4all

pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize("options", [{}, {"plots_visible": True}, {"plots_visible": False}])
def test_explanation_figures_are_saved_and_shown_unless_the_call_hides_them(options: dict[str, bool], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    x = np.random.default_rng(7).normal(size=(30, 40))
    y = x[:, 3] - 2 * x[:, 20]
    with nirs4all.run([MinMaxScaler(), PLSRegression(3)], (x, y), workspace_path=tmp_path / "project", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    shown: list[Any] = []
    # Without a screen no figure is ever shown, which would hide a wrong call.
    monkeypatch.setattr("nirs4all.visualization.display.has_interactive_display", lambda: True)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown.append(args))
    explanation = nirs4all.explain(archive, x, visualizations=["spectral"], **options, output_dir=tmp_path / "figures", verbose=0)
    assert bool(shown) is options.get("plots_visible", True)
    assert Path(explanation.visualizations["spectral"]).read_bytes().startswith(b"\x89PNG")
