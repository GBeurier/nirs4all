"""The Python entry of Core's charts."""
from xml.etree import ElementTree

import pytest

pytest.importorskip("nirs4all_core._native")

from nirs4all_core._charts import chart, compare_preprocessings, draw_chart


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


def test_datasets_are_compared_before_and_after_a_preprocessing():
    a = [[float((row * 7 + col * 3) % 11) for col in range(4)] for row in range(12)]
    b = [[cell + 1 for cell in row] for row in a]
    halves = {name: [[cell / 2 for cell in row] for row in rows] for name, rows in (("A", a), ("B", b))}
    found = compare_preprocessings({"A": a, "B": b}, {"half": halves}, components=4, neighbors=3)
    # Each of the 4 columns moves by 1, then by one half. All components are kept, so no move is lost.
    assert [row["centroid"] for row in found["distances"]] == pytest.approx([2.0, 1.0])
    assert [row["cka"] for row in found["measures"]] == pytest.approx([1.0, 1.0])
    assert [panel["title"] for panel in chart("preprocessing_planes", found)["panels"]] == ["raw", "half"]
    with pytest.raises(ValueError, match="draws the answer of `compare_preprocessings`"):
        chart("preprocessing_planes")


def draw(chart):
    return {"format": "svg", "content": f'<svg>{chart["panels"][0]["x"]["label"]}</svg>'}


def test_named_and_local_renderers_receive_the_description():
    for renderer in (f"python:{__name__}.draw", lambda chart: draw(chart)):
        description = chart("spectra", dataset=_dataset(), renderer=renderer)
        assert draw_chart(description) == b"<svg>Wavelength</svg>"


def test_a_renderer_needs_a_name_but_the_program_can_come_later(monkeypatch):
    with pytest.raises(ValueError, match="renderer"):
        chart("spectra", dataset=_dataset(), renderer="")
    monkeypatch.delenv("NIRS4ALL_HOST_OCTAVE", raising=False)
    description = chart("spectra", dataset=_dataset(), renderer="octave:lines")
    with pytest.raises(ValueError, match="octave:lines.*NIRS4ALL_HOST_OCTAVE"):
        draw_chart(description)
