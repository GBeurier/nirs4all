"""Run the tests on Core: `NIRS4ALL_CORE_SWITCH=1 pytest ...` sends `nirs4all.run` to `run_pipeline_json`.

`export` of its result writes the `.n4a` of Core, and `nirs4all.predict` and `nirs4all.retrain` read this file.

Core gets the recipe as the user wrote it and calls `SklearnHost` for the operators of Python. A recipe that Core
refuses fails its test: there is no way back to the Python engine. The end of the session counts the tests that pass
through Core and orders the refusals. `NIRS4ALL_CORE_SWITCH_LOG` names a file that gets one JSON line for each run.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

CHART = re.compile(r"^(chart_|2d_|3d_|fold_|.*chart|y_chart|spectra_dist|augment_.*_chart)")
IDENTITY = {"schema": "nirs4all.dataset.v1", "schema_version": 1}


class Refused(Exception):
    """The switch does not give this call to Core yet."""


class Switch:
    def __init__(self) -> None:
        self.test = ""
        self.runs: dict[str, list[str]] = {}
        self.passed: set[str] = set()

    @contextmanager
    def _on_core(self) -> Iterator[None]:
        try:
            yield
        except Exception as error:
            self._note(f"{type(error).__name__}: {error}")
            pytest.fail(f"CORE {type(error).__name__}: {error}", pytrace=False)
        self._note("")

    def run(self, pipeline: Any = None, dataset: Any = None, **options: Any) -> Any:
        from nirs4all_core import NativePipeline, SklearnHost
        from nirs4all_core.methods import run_pipeline_json

        with self._on_core():
            host = SklearnHost()
            record, task = _record(pipeline, dataset, options, host)
            library, run_id = os.environ["N4M_LIBRARY_PATH"], f"pipeline:{uuid.uuid4().hex}"
            made = json.loads(run_pipeline_json(json.dumps(record), "spectra", library, run_id, [host]))
        return self._result(NativePipeline(made, None, library, host), task)

    def _result(self, model: Any, task: str) -> Any:
        from nirs4all.pipeline.dagml.result import _scores_to_run_result

        result = _scores_to_run_result(model.outcome["score_set"], "dataset", "model", task_type=task)

        def export(path: Any, format: str = "n4a", **options: Any) -> Any:
            with self._on_core():
                if format != "n4a" or options:
                    raise Refused(f"export options {[format, *options]}")
                return model.export(path)

        vars(result)["export"] = export
        return result

    def predict(self, model: Any = None, data: Any = None, **options: Any) -> Any:
        from nirs4all.api.result import PredictResult

        with self._on_core():
            answer = _open(model, options).predict(_rows(data))
        block = answer["outputs"][0]["predictions"][0]
        values = np.asarray(answer.get("labels") or block["values"])
        scores = (answer.get("classification_probabilities") or [None])[0]
        return PredictResult(
            y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values,
            y_proba=np.asarray(scores["values"]) if scores else None,
            # Core gives the names of text classes. The others are numbers.
            class_names=answer.get("class_labels") or [json.loads(label) for label in scores["class_labels"]] if scores else None,
        )

    def retrain(self, source: Any, data: Any, *, mode: str = "full", **options: Any) -> Any:
        with self._on_core():
            if mode != "full":
                raise Refused(f"retrain with mode={mode!r}")
            record, task = _record([], data, {}, None)
            made = _open(source, options).retrain(record["dataset"])
        return self._result(made, task)

    def _note(self, refusal: str) -> None:
        self.runs.setdefault(self.test, []).append(refusal)
        if path := os.environ.get("NIRS4ALL_CORE_SWITCH_LOG"):
            with open(path, "a", encoding="utf-8") as log:
                log.write(json.dumps({"test": self.test, "refusal": refusal}) + "\n")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        self.test = item.nodeid

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        ran = {test for test, runs in self.runs.items() if not any(runs)}
        refusals = Counter(re.sub(r"\d+", "#", next(filter(None, runs)))[:200] for runs in self.runs.values() if any(runs))
        write = terminalreporter.write_line
        write(f"Core switch: {len(self.runs)} tests call nirs4all.run, Core runs all calls of {len(ran)}, and {len(ran & self.passed)} pass")
        for refusal, tests in refusals.most_common(40):
            write(f"  {tests:4d}  {refusal}")


def _open(model: Any, options: dict[str, Any]) -> Any:
    from nirs4all_core import NativePipeline, SklearnHost

    if not isinstance(model, (str, os.PathLike)) or not str(model).endswith(".n4a"):
        raise Refused("a model that is not a `.n4a` file")
    if unknown := options.keys() - {"verbose", "save_charts", "save_artifacts", "plots_visible", "workspace_path", "name", "engine"}:
        raise Refused(f"options {sorted(unknown)} with a `.n4a` file")
    return NativePipeline.load(model, methods_library_path=os.environ["N4M_LIBRARY_PATH"], host=SklearnHost())


def _rows(data: Any) -> Any:
    if isinstance(data, dict) and data.keys() == {"X"}:
        data = data["X"]
    if isinstance(data, tuple) and len(data) == 1:
        data, = data
    if not isinstance(data, np.ndarray) or data.ndim != 2:
        raise Refused(f"rows given as {type(data).__name__}")
    return np.asarray(data, float)


def _steps(steps: Any, host: Any, splits: list[Any]) -> list[Any]:
    """The steps for Core. Charts draw and change no number. The folds come from the splitter of the user."""
    kept = []
    for step in steps:
        keys = [step] if isinstance(step, str) else list(step) if isinstance(step, dict) else []
        if step is None or any(CHART.match(key) for key in keys):
            continue
        if hasattr(step, "split") and hasattr(step, "get_n_splits") or "split" in keys and isinstance(step, dict):
            splits.append(step)
        else:
            kept.append(step)
    return list(host.recipe(kept))


def _array(values: Any) -> dict[str, Any]:
    kind = {"f": "float64", "i": "int64", "u": "int64"}.get(values.dtype.kind, "<U99")
    return {"dtype": kind, "shape": list(values.shape), "values": values.tolist()}


def _folds(split: Any, x: Any, y: Any, ids: list[str], columns: dict[str, list[Any]]) -> list[dict[str, Any]]:
    splitter, by = (split["split"], split.get("group_by") or split.get("group")) if isinstance(split, dict) else (split, None)
    if not hasattr(splitter, "split"):
        raise Refused("splitter given as text or file")
    by = [by] if isinstance(by, str) else by or []
    if any(name not in columns for name in by):
        raise Refused("groups from a column that the switch does not find")
    groups = np.asarray(["|".join(str(columns[name][row]) for name in by) for row in range(len(ids))]) if by else None
    return [
        {"fold_id": f"fold{fold}", "train_sample_ids": [ids[row] for row in train], "validation_sample_ids": [ids[row] for row in validation]}
        for fold, (train, validation) in enumerate(splitter.split(x, y, *([] if groups is None else [groups])))
    ]


def _record(pipeline: Any, dataset: Any, options: dict[str, Any], host: Any) -> tuple[dict[str, Any], str]:
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    for name in ("tuning", "calibration", "native_profile", "terminal_predict"):
        if options.get(name) is not None:
            raise Refused(f"option {name}")
    if options.get("engine") == "native":
        raise Refused("engine='native'")
    if isinstance(pipeline, (str, os.PathLike)):
        import yaml

        with open(pipeline, encoding="utf-8") as document:
            pipeline = yaml.safe_load(document)
    if isinstance(pipeline, dict):
        pipeline = pipeline.get("pipeline") or pipeline.get("steps")
    if not isinstance(pipeline, list):
        raise Refused(f"{type(pipeline).__name__} object")
    if pipeline and all(isinstance(steps, list) for steps in pipeline):
        raise Refused("several recipes in one call")
    if isinstance(dataset, list) and dataset and not np.isscalar(dataset[0]) and not isinstance(dataset[0], (list, float)):
        raise Refused("several datasets in one call")
    data = _materialize_dataset(dataset)
    if data.features_sources() > 1 or type(data).__name__ == "MultimodalSpectroDataset":
        raise Refused("several sources")
    x = np.asarray(data.x({"partition": "train"}, layout="2d", concat_source=True), float)
    y = data.y({"partition": "train"})
    if y is None or not len(x):
        raise Refused("no training rows with a target")
    y = np.asarray(y).reshape(len(x), -1)
    task = "classification" if "classif" in str(getattr(data, "task_type", "")) else "regression"
    if task == "classification":
        # The labels of the user, not their numbers: the model gives them back.
        y = np.asarray(data.y({"partition": "train", "y": "raw"})).reshape(len(x), -1)
        if all(isinstance(value, str) for value in y.flat):
            y = y.astype(str)
        elif (y == np.round(np.asarray(y, float))).all():
            y = y.astype(int)
    names = ["y"] if y.shape[1] == 1 else [f"y{column}" for column in range(y.shape[1])]
    y = y[:, 0] if y.shape[1] == 1 else y
    ids, split = [f"s{row:05d}" for row in range(len(x))], []
    dsl = _steps(pipeline, host, split)
    table = data.metadata({"partition": "train"})
    columns = {str(name): [value.item() if hasattr(value, "item") else value for value in table[name]] for name in getattr(table, "columns", ())}
    columns = {name: values for name, values in columns.items() if len(values) == len(x) and None not in values}
    source = {"name": "spectra", "sample_ids": ids, "representation_id": "tabular_numeric", "axes": ["sample", "feature"], "feature_names": None}
    source |= {"axis_units": {}, "axis_coordinates": {}, "array": _array(x)}
    train = {"dtype": "<U5", "shape": [len(x)], "values": ["train"] * len(x)}
    inner = {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "switch", "sample_ids": ids, "sources": [source]}
    inner |= {"y": _array(y), "groups": None, "partitions": train, "target_names": names, "task_type": task}
    inner |= {"metadata": columns} if columns else {}
    recipe: dict[str, Any] = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}
    if options.get("random_state") is not None:
        recipe["dsl"] = {"pipeline": dsl, "root_seed": options["random_state"]}
    recipe["generation"] = {"profile": "ordered-python-v1", "seed": options.get("random_state") or 0}
    if not options.get("refit", True):
        recipe["refit"] = False
    record = {"dataset": IDENTITY | {"origin_ids": ids, "fold_ids": [None] * len(x), "dataset": inner}, "pipeline": recipe}
    if split:
        record["folds"] = _folds(split[-1], x, y, ids, columns)
    return record, task


def install(config: pytest.Config) -> None:
    """Replace `nirs4all.run`, `predict` and `retrain` for this session."""
    import nirs4all
    import nirs4all.api

    switch = Switch()
    for module in (nirs4all, nirs4all.api, importlib.import_module("nirs4all.api.run")):
        vars(module)["run"] = switch.run
    for name in ("predict", "retrain"):
        for module in (nirs4all, nirs4all.api, importlib.import_module(f"nirs4all.api.{name}")):
            vars(module)[name] = getattr(switch, name)
    config.pluginmanager.register(switch, "core-switch")
