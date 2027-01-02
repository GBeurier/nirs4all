"""The public Python calls and their shared Core contract."""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import nirs4all
from nirs4all.api.run import RunOptions
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import interval

ROOT = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[2] / "core" / "conformance"))
if not (ROOT / "api.yaml").is_file():
    pytest.skip(f"no table of the functions in {ROOT}; NIRS4ALL_CONFORMANCE names core/conformance", allow_module_level=True)
CONTRACT = json.loads((ROOT / "api.yaml").read_text())
API, OBJECTS = CONTRACT["functions"], CONTRACT["objects"]
LOCAL = {
    *OBJECTS, "ExplainResult", "Session", "SessionClosedError", "UnsupportedRecipe", "export_onnx_linear", "export_onnx_neural", "framework", "is_gpu_available", "is_tensorflow_available", "register_controller", "trained",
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
    shared = {arg.split(":")[0] for arg in spec["arguments"]}
    keys = {arg.split("=")[0] for arg in actual}
    if name == "run":
        keys.update(RunOptions.__annotations__)
    assert shared <= keys


@pytest.mark.parametrize(("owner", "name"), [(owner, name) for owner, spec in OBJECTS.items() for name in spec["methods"]])
def test_method_of_an_object(owner: str, name: str) -> None:
    """The arguments of the contract, in its order. Options and conditions are keywords here."""
    actual = [
        "options" if arg.kind == arg.VAR_KEYWORD else arg.name if arg.default is inspect.Parameter.empty else f"{arg.name}={json.dumps(arg.default)}"
        for arg in list(inspect.signature(getattr(getattr(nirs4all, owner), name)).parameters.values())[1:]
    ]
    expected = []
    for arg in OBJECTS[owner]["methods"][name]["arguments"]:
        key, kind = arg.split(":")
        kind, _, default = kind.partition("=")
        expected.append("options" if kind == "Options" else f"{key}={json.dumps(json.loads(default))}" if default else key)
    assert actual == expected


@pytest.mark.parametrize("owner", OBJECTS)
def test_an_object_has_the_names_of_the_contract_alone(owner: str, tmp_path: Path) -> None:
    kind = getattr(nirs4all, owner)
    public = {name for name in dir(kind) if not name.startswith("_")}
    if owner == "Workspace":  # It reads its fields when it opens.
        with nirs4all.create_workspace(tmp_path / "workspace") as opened:
            public |= {name for name in vars(opened) if not name.startswith("_")}
    assert public == OBJECTS[owner].get("properties", {}).keys() | OBJECTS[owner]["methods"].keys()


def test_fields_and_options() -> None:
    assert set(RunOptions.__annotations__) == set(API["run"]["options"])
    assert [field.name for field in fields(nirs4all.ExplainResult)] == API["explain"]["python_fields"]
    data = nirs4all.dataset([[1, 2], [3, 4]])
    assert list(data.rows()) == API["rows"]["fields"]
    # A fold is a pair here, so its cross-validation is beside it.
    assert set(data.dataset_summary()) == {*API["dataset_summary"]["fields"], "fold_repetitions"}
    assert nirs4all.generate_variants({"_or_": [1, 2, 3]}, start=1, stop=2) == [2]
    page = nirs4all.expand_recipe([{"model": "ridge", "alpha": {"_or_": [1, 2]}}], random_state=0)
    assert set(page) == set(API["expand_recipe"]["fields"])
    columns = nirs4all.pipeline_columns([nirs4all.operator("n4m:preprocessing.scatter.snv")], 5)
    assert set(columns) == set(API["pipeline_columns"]["fields"])
    assert set(nirs4all.operator("n4m:preprocessing.scatter.snv")) == set(API["operator"]["fields"])
    raw = {"A": [[-1, 0], [1, 0], [0, -1], [0, 1]]}
    answer = nirs4all.compare_preprocessings(raw, {"same": raw}, components=2, neighbors=1)
    assert set(answer) == set(API["compare_preprocessings"]["fields"])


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


def test_dataset_columns_and_operands() -> None:
    from nirs4all.api.core_run import item_of

    data = nirs4all.dataset([[1], [2]], metadata={"site": ["a", "b"]}, operands={"metadata": {"weight": {"s0": 1.0, "s1": 2.0}}})
    assert item_of(data)["operands"] == data.operands
    assert list(data.metadata()["site"]) == ["a", "b"]
    other = nirs4all.dataset([[1], [2]])
    other.add_metadata({"site": ["a", "b"]})
    assert other.metadata().equals(data.metadata())


def test_old_positional_arguments() -> None:
    data = nirs4all.dataset([[1], [2]])
    with pytest.raises(TypeError, match="layout="):
        data.x({}, "2d")
    with pytest.raises(TypeError, match="columns="):
        data.metadata({}, ["site"])


def test_retrain_keeps_sample_scores() -> None:
    from sklearn.linear_model import Ridge

    data = nirs4all.dataset(np.arange(32).reshape(16, 2), np.repeat(np.arange(8.), 2),
                            metadata={"site": np.repeat(list("abcdefgh"), 2)}, repetition="site", aggregate="site")
    run = nirs4all.run([Ridge()], data, random_state=7, save_artifacts=False, verbose=0)
    again = nirs4all.retrain(run, data, random_state=7)
    for unit in ("scan", "sample"):
        first, second = (result.models.score_on(unit).scores() for result in (run, again))
        assert set(first["unit"]) == {unit}
        for name in ("partition", "basis", "metric", "value", "count"):
            np.testing.assert_array_equal(first[name], second[name])
    np.testing.assert_array_equal(run.best.predictions("train").predicted, again.best.predictions("train").predicted)


def test_result_shapes_and_explanation_options() -> None:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    X = np.arange(24.).reshape(12, 2)
    run = nirs4all.run([KFold(3), Ridge()], (X, X[:, 0]), save_artifacts=False, verbose=0)
    assert run.validate()["valid"] is True and isinstance(run.warnings, list) and isinstance(run.notices, list)
    assert run.best.classes is None
    assert len(run.models.top(1, each="dataset")[0].predictions("cv")) == 12
    assert list(run.models.summary(each="name", scores="rmse")["name"]) == ["Ridge"]
    explanation = nirs4all.explain(run, X, sample_indices=[1], background_indices=[0, 3], random_state=7, verbose=0)
    assert explanation.n_samples == 1


def test_report_reads_the_same_selector_as_rows() -> None:
    data = nirs4all.dataset([[1], [2], [3]], [1., 2., 3.], sample_ids=["a", "b", "c"], metadata={"site": ["x", "y", "x"]})
    reference = {"points": {"sample_ids": ["a", "b", "c"], "values": [[1.], [8.], [3.]]}}
    report = nirs4all.robustness_report(data, reference, [], selector={"site": "x"})
    assert report["reference"]["metrics"][0]["n_samples"] == len(data.rows({"site": "x"}))


def test_core_only_exports_product_functions() -> None:
    import nirs4all_core

    products = {
        "open_n4a_file", "write_n4a_container", "write_n4a_file",
        "inspect_onnx_neural", "predict_onnx_neural", "write_onnx_neural",
    }
    assert set(nirs4all_core.__all__) == products
    assert {name for name, value in vars(nirs4all_core).items() if not name.startswith("_") and callable(value)} == products


def test_binding_functions_have_one_implementation() -> None:
    from nirs4all_core import _charts, _generator, _models, _native_workspace, _results, _robustness

    assert nirs4all.compare_preprocessings is _charts.compare_preprocessings
    assert nirs4all.get_keyword_registry is _generator.get_keyword_registry
    assert nirs4all.workspace is _native_workspace.workspace
    assert nirs4all.robustness_rows is _robustness.robustness_rows
    assert (nirs4all.Results, nirs4all.Models, nirs4all.Model) == (_results.Results, _models.Models, _models.Model)


def test_the_columns_of_a_model_file(tmp_path: Path) -> None:
    from sklearn.linear_model import Ridge

    X, bands = np.arange(24.).reshape(8, 3) ** 2, [900, 950, 1000]
    data = nirs4all.dataset(X, X[:, 0], wavelengths=bands)
    with pytest.warns(UserWarning, match="outside nirs4all"):
        file = nirs4all.run([Ridge()], data, save_artifacts=False, verbose=0).export(tmp_path / "model.n4a")
    wider = nirs4all.dataset(np.ones((2, 4)), wavelengths=[900, 925, 950, 1000])
    with pytest.warns(UserWarning):
        assert list(nirs4all.training_columns(file, wider)[0]) == [0, 2, 3]


def test_read_a_model_member(tmp_path: Path) -> None:
    from hashlib import sha256

    from sklearn.linear_model import Ridge

    X = np.arange(24.).reshape(12, 2)
    result = nirs4all.run([Ridge()], (X, X[:, 0]), save_artifacts=False, verbose=0)
    archive = nirs4all.export(result, tmp_path / "model.n4a")
    member = nirs4all.inspect_n4a(archive)["readability"]["manifest"]["members"][0]
    directory = tmp_path / "parts"
    report = nirs4all.command("n4a-read", {"archive": archive, "directory": directory, "member": member["path"]})
    part, = report["members"]
    assert part["path"] == member["path"]
    assert sha256((directory / part["file"]).read_bytes()).hexdigest() == member["sha256"]


def test_target_tables() -> None:
    import pandas as pd

    case = json.loads((ROOT / "functions/target_tables.json").read_text())
    cal, position, config = (case[key] for key in ("calibration", "position", "configuration"))
    targets = pd.DataFrame(case["targets"])
    options = {"coverages": cal["coverage"], "training_ids": []}
    fitted = nirs4all.calibrate_predictions(pd.DataFrame(cal["truth"]), targets, case["sample_ids"], **options)
    new = pd.DataFrame(cal["new"])
    for prediction in (nirs4all.predictions(new, ["e", "f"]), nirs4all.predictions(new.values, ["e", "f"], targets=list(new))):
        found = nirs4all.predict_calibrated(fitted, prediction)
        np.testing.assert_equal(interval(found, cal["coverage"]).upper, cal["upper"])
        assert all(m["unit_coverage"] == 1 for m in nirs4all.conformal_metrics(found, pd.DataFrame(cal["new"])[["ash", "oil"]]))
    with pytest.warns(UserWarning, match=position["warning"]) as seen:
        nirs4all.calibrate_predictions(position["values"], targets, case["sample_ids"], **options)
    assert len(seen) == 1
    group = pd.DataFrame({"site": config["site"]})
    data = nirs4all.dataset({"train_x": case["X"], "train_y": targets, "train_group": group,
                                 "test_x": case["X"], "test_y": pd.DataFrame(config["test_y"]), "test_m": group})
    np.testing.assert_equal(data.y()[-4:], position["values"])
    assert list(data.metadata()["site"]) == config["site"] * 2


def _choices(result: nirs4all.Results) -> dict[str, Any]:
    """What the final model chose, by name. A cell holds a list as `[1, 2]` or `[snv, detrend]`."""
    table = result.choices
    assert len(set(table["method"])) == 1

    def read(text: str) -> Any:
        try:
            return json.loads(text)
        except ValueError:
            return text.strip("[]").split(", ")

    return {entry: read(value) for entry, value in zip(table["entry"], table["value"], strict=True)}


def test_final_choices(tmp_path: Path) -> None:
    from n4m import roles

    case = json.loads((ROOT / "functions/choices.json").read_text())
    x, y = np.array(case["X"]), np.array(case["y"])
    model = roles.AOMPLS(**case["model"]["params"])
    result = nirs4all.run([model], (x, y), save_artifacts=False, verbose=0)
    entries = _choices(result)
    direct = model.fit(x, y).fit_result_
    for name in ("operator_names", "selected_operator_index"):
        assert entries[name] == direct[name] == case[name]
    np.testing.assert_allclose(entries["operator_scores"], case["operator_scores"], rtol=1e-10)
    for name in ("operator_scores", "rmse_curves", "best_score", "selected_n_components"):
        np.testing.assert_allclose(entries[name], direct[name], rtol=1e-10)
    path = nirs4all.export(result, tmp_path / "model.n4a", contents="results")
    assert _choices(nirs4all.open_results(path)) == entries


def test_final_choices_keep_infinite_scores() -> None:
    from n4m import roles

    case = json.loads((ROOT / "functions/choices.json").read_text())
    x, y = np.array(case["X"]), np.array(case["y"])
    model = roles.POPPLS(max_components=2)
    result = nirs4all.run([model], (x, y), save_artifacts=False, verbose=0)
    direct = model.fit(x, y).fit_result_["component_scores"]
    assert np.isinf(direct).any()
    np.testing.assert_allclose(np.array(_choices(result)["component_scores"], dtype=float), direct, atol=1e-12)
