"""Exclusion chart presentation options follow the successful legacy chart."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from n4m import roles
from PIL import Image
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.data.dataset import SpectroDataset

from ._dagml_cli import dagml_cli_path


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_custom_exclusion_title_legend_and_all_partition_match_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mechanism: str,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))

    rng = np.random.default_rng(305)
    x = rng.normal(size=(30, 6))
    y = x[:, 0] - x[:, 1]
    y[0] = 20

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("custom_exclusion")
        samples.add_samples(x[:24], {"partition": "train"})
        samples.add_samples(x[24:], {"partition": "test"})
        samples.add_targets(y[:24])
        samples.add_targets(y[24:])
        return samples

    pipeline = [
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]},
        {"chart_exclusion": {
            "color_by": "reason", "n_components": 3, "partition": None,
            "title": "All observed exclusions", "show_legend": False,
        }},
        {"model": Ridge()},
    ]
    existing_figures = set(plt.get_fignums())
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", allow_fallback=False,
                          workspace_path=tmp_path / mechanism, save_charts=True, plots_visible=True,
                          save_artifacts=False, verbose=0)
    (number,) = set(plt.get_fignums()) - existing_figures
    figure = plt.figure(number)
    try:
        (axis,) = figure.axes
        assert (axis.get_title(), axis.get_legend() is None, axis.name) == ("All observed exclusions", True, "3d")
    finally:
        plt.close(figure)
    report = Path(next(path for item in native.per_dataset.values() for path in item["chart_reports"]))
    with Image.open(report.with_suffix(".png")) as image:
        assert image.format == "PNG"
        image.verify()
    with report.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {int(row["sample_index"]) for row in rows} == set(range(30))
    assert {int(row["sample_index"]) for row in rows if row["excluded"] == "True"} >= {0}
    assert "All observed exclusions" in report.read_text(encoding="utf-8")
    native.close()
