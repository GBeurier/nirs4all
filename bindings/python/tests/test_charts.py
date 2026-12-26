"""The Python entry of Core's charts."""
from xml.etree import ElementTree

import pytest

pytest.importorskip("nirs4all_core._native")

from nirs4all_core import chart, draw_chart


def _dataset():
    ids = ["a", "b", "c"]
    source = {
        "name": "nir", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
        "feature_names": None, "axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": [1000.0, 1100.0]},
        "array": {"dtype": "float64", "shape": [3, 2], "values": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]},
    }
    return {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": ["0", "1", "1"],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "demo", "sample_ids": ids,
            "sources": [source], "y": {"dtype": "float64", "shape": [3], "values": [0.3, 0.1, 0.2]}, "groups": None,
            "partitions": {"dtype": "<U5", "shape": [3], "values": ["train"] * 3},
            "target_names": ["y"], "task_type": "regression",
        },
    }


def test_chart_gives_the_description_and_the_drawing_of_core():
    spectra = chart("spectra", dataset=_dataset())
    assert spectra["schema"] == "nirs4all.chart.v1"
    panel = spectra["panels"][0]
    assert (panel["x"]["label"], panel["x"]["unit"]) == ("Wavelength", "nm")
    lines = panel["series"][0]
    # Rows follow the target: b (0.1), c (0.2), a (0.3).
    assert (lines["kind"], lines["names"]) == ("lines", ["b", "c", "a"])
    assert lines["y"] == [[3.0, 4.0], [5.0, 6.0], [1.0, 2.0]]
    assert lines["color"] == {"values": [0.1, 0.2, 0.3]}
    svg = draw_chart(spectra)
    assert ElementTree.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
    assert draw_chart(spectra) == svg
    png = draw_chart(spectra, "png")
    assert png.startswith(b"\x89PNG") and int.from_bytes(png[16:20], "big") == 2 * 820


def test_a_refusal_keeps_the_reason_of_core():
    with pytest.raises(ValueError, match="unknown chart `pie`"):
        chart("pie")
