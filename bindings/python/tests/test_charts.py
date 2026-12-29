"""The Python entry of Core's charts."""
import subprocess
import sys
from importlib.util import find_spec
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


@pytest.mark.skipif(find_spec("n4m") is None, reason="requires the installed Methods Python binding")
def test_comparison_finds_methods_before_any_run(monkeypatch):
    # A previous fit in the test process can already have configured the native runtime.
    for key in ("N4M_LIBRARY_PATH", "N4M_LIB_PATH", "NIRS4ALL_METHODS_LIB", "NIRS4ALL_CORE_CLI"):
        monkeypatch.delenv(key, raising=False)
    program = """
import sys
from nirs4all_core._charts import compare_preprocessings

assert "n4m" not in sys.modules
a = [[i, i % 3] for i in range(10)]
b = [[x + 1, y] for x, y in a]
result = compare_preprocessings({"A": a, "B": b}, {"aligned": {"A": a, "B": a}}, components=2, neighbors=2)
assert abs(result["distances"][0]["centroid"] - 1) < 1e-10
"""
    subprocess.run([sys.executable, "-c", program], check=True)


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


def test_declared_folds_keep_the_training_subset():
    item = {"dataset": _dataset(), "folds": [
        {"fold_id": "0", "train_sample_ids": ["b"], "validation_sample_ids": ["a"]},
        {"fold_id": "1", "train_sample_ids": ["a"], "validation_sample_ids": ["b", "c"]},
    ]}
    panel, = chart("folds", dataset=item)["panels"]
    assert panel["x"]["categories"] == ["T0 (1)", "V0 (1)", "T1 (1)", "V1 (2)"]
    assert panel["series"][0]["color"]["values"] == [0.1]
    first = chart("targets", dataset=item)["panels"][0]
    assert first["series"][0]["height"] == [1, 0, 0]
    run = {"training_outcome": {"effective_plan": {"fold_set": {"folds": item["folds"][1:]}}}}
    assert chart("folds", run, item) == chart("folds", run, item["dataset"])


@pytest.mark.parametrize("kind", ["spectral", "waterfall", "beeswarm"])
def test_explanation_charts(kind):
    record = {
        "kind": "linear", "output": {"index": 1}, "axis": {"kind": "wavenumber"},
        "feature_names": list("abcde"), "input_rows": [[5, 4, 3, 2, 1], [7, 6, 5, 4, 3]],
        "groups": [{"label": label, "feature_start": i, "feature_end": i + 1, "axis_start": 50 - i * 10, "axis_end": 50 - i * 10}
                   for i, label in enumerate("abcde")],
        "attributions": [[[0, v] for v in row] for row in ([2, -1, 3, -2, 5], [0, 1, 3, 2, 5])],
        "summary": {"mean_abs": [1, 1, 3, 2, 5], "base_value": [7, 8]},
    }
    description = chart(kind, record, bin_size=2, bin_stride=2)
    assert b"<svg" in draw_chart(description)
    panel = description["panels"][0]
    if kind == "spectral":
        assert panel["x"]["label"] == "Wavenumber (cm-1)"
        assert panel["series"][0]["y"] == [[2, 3, 4, 5, 6]]
        assert panel["series"][1]["bounds"] == [[10, 20], [30, 40]]
        assert panel["series"][1]["color"]["values"] == pytest.approx([1, 4/7])
        bars = description["panels"][1]["series"][0]
        assert bars["x"] == [15, 35, 50]
        assert bars["height"] == [7, 4, 1]
    elif kind == "beeswarm":
        assert sorted(panel["series"][0]["x"]) == [1, 1, 1, 5, 5, 5]
    else:
        assert panel["series"][0]["base"] == [7, 8, 9]
        assert panel["series"][0]["height"] == [1, 1, 5]


def test_targets_of_a_single_declared_split_omit_unused_samples():
    item = {"dataset": _dataset(), "folds": [
        {"fold_id": "0", "train_sample_ids": ["b"], "validation_sample_ids": ["a"]},
    ]}
    panel, = chart("targets", dataset=item)["panels"]
    assert panel["x"]["categories"] == ["0.1", "0.3"]
    assert [s["height"] for s in panel["series"]] == [[1, 0], [0, 1]]
