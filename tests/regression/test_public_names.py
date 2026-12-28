"""The public Python calls and their shared Core contract."""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

import nirs4all
from nirs4all.api.run import RunOptions
from nirs4all.data.dataset import SpectroDataset

ROOT = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "nirs4all-core/conformance"))
API = json.loads((ROOT / "api.yaml").read_text())["functions"]
LOCAL = {
    "ExplainResult", "NativeMultimodal", "PredictResult", "PredictionInterval", "Predictions", "RunResult", "Session",
    "SessionClosedError", "UnsupportedRecipe", "Workspace", "export_onnx_linear", "framework", "is_gpu_available", "is_tensorflow_available",
}


def test_the_public_names_load() -> None:
    assert set(nirs4all.__all__) == LOCAL | {name for name, spec in API.items() if "method" not in spec}
    for name in nirs4all.__all__:
        assert getattr(nirs4all, name) is not None


@pytest.mark.parametrize("name", API)
def test_signature(name: str) -> None:
    spec = API[name]
    function = getattr(SpectroDataset if "method" in spec else nirs4all, name)
    actual = []
    named = False
    for arg in inspect.signature(function).parameters.values():
        key = "data" if arg.name == "self" else arg.name
        if arg.kind == arg.KEYWORD_ONLY and not named:
            actual.append("*")
            named = True
        if arg.kind == arg.VAR_KEYWORD:
            key = "**" + key
        actual.append(key if arg.default is inspect.Parameter.empty else f"{key}={arg.default!r}")
    expected = spec.get("python", " ".join(arg.split(":")[0] for arg in spec["arguments"]))
    assert " ".join(actual) == expected


def test_fields_and_options() -> None:
    assert set(RunOptions.__annotations__) == set(API["run"]["options"])
    assert [field.name for field in fields(nirs4all.PredictResult)] == API["predict"]["python_fields"]
    assert [field.name for field in fields(nirs4all.ExplainResult)] == API["explain"]["python_fields"]
    data = nirs4all.dataset([[1, 2], [3, 4]])
    assert list(data.rows()) == API["rows"]["fields"]
    assert set(data.dataset_summary()) == set(API["dataset_summary"]["fields"])
    page = nirs4all.expand_recipe([{"model": "ridge", "alpha": {"_or_": [1, 2]}}], seed=0)
    assert set(page) == set(API["expand_recipe"]["fields"])
    columns = nirs4all.pipeline_columns([nirs4all.operator("n4m:preprocessing.scatter.snv")], 5)
    assert set(columns) == set(API["pipeline_columns"]["fields"])
    assert set(nirs4all.operator("n4m:preprocessing.scatter.snv")) == set(API["operator"]["fields"])


def test_dataset_arguments() -> None:
    data = nirs4all.dataset([[1, 2], [3, 4]], [5, 6], sample_ids=["a", "b"], partition=["train", "test"], wavelengths=np.arange(900, 902))
    assert list(data.rows({"partition": "train"})["sample"]) == ["a"]
    assert list(data.bands()) == [900, 901]
    assert list(nirs4all.training_columns(data, data)[0]) == [0, 1]


def test_calibration_fields() -> None:
    values = list(range(10))
    calibration = nirs4all.calibrate_predictions(values, values, list(map(str, values)), training_ids=["train"])
    assert set(calibration) == set(API["calibrate_predictions"]["fields"])
    applied = nirs4all.apply_calibration(calibration, [3], ["new"])
    assert set(applied) == set(API["apply_calibration"]["fields"])


def test_chart_file(tmp_path: Path) -> None:
    data = nirs4all.dataset([[1, 2], [3, 4]], [5, 6])
    path = tmp_path / "spectra.svg"
    nirs4all.chart("spectra", dataset=data, file=path)
    assert "<svg" in path.read_text()
