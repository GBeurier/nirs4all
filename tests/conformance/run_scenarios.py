"""Run the shared nirs4all scenarios through the public Python API.

    python run_scenarios.py <output-dir> <id>...

Reads each ``<output-dir>/<id>/plan.json`` and writes the observation next to
it, in the forms of ``core/conformance/README.md``. Nothing is judged here: the
verifier of the pack does that. Start it with ``run.sh``.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nirs4all_core
import nirs4all_io
import numpy as np
import pandas as pd
from nirs4all_core._native_pipeline import run_pipelines

import nirs4all
from nirs4all import Model, Predictions, Results
from nirs4all.api._sdk import PythonSdk
from nirs4all.api.core_run import item_of, record_of
from nirs4all.data import DatasetConfigs, SpectroDataset

HOST = "python"
QUIET: dict[str, Any] = {"save_artifacts": False, "save_charts": False, "verbose": 0}


def read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# The forms of an answer


def columns(table: pd.DataFrame) -> dict[str, list]:
    """A list for each column. A cell is null when it is missing, or a number that JSON cannot write."""
    def cell(value: Any) -> Any:
        return None if value is None or isinstance(value, float) and not np.isfinite(value) else value

    return {str(name): [cell(value) for value in cells.tolist()] for name, cells in table.items()}


def predictions(rows: Predictions) -> dict:
    return {"table": columns(rows.table()), "classes": rows.classes}


def results(found: Results, plan: dict) -> dict:
    """The fixed list of answers of some results. A call that refuses gives null."""
    scans = found.models.score_on(unit="scan")

    def transformed() -> list | None:
        def rows(block: Any) -> dict:
            return {"sample_ids": block.sample_ids, "values": block.values.tolist()}

        blocks = found.transformed
        return blocks and [rows(block) | ({} if block.held_out is None else {"held_out": rows(block.held_out)}) for block in blocks]

    calls: dict[str, Callable[[], Any]] = {
        "runs": lambda: columns(found.runs),
        "models": lambda: columns(found.models.table(columns=plan["columns"])),
        "ranking": lambda: columns(found.models.sort().table(columns=["id", "rank"])),
        "facts": lambda: [{name: getattr(model, name) for name in ("id", "steps", "params", "targets", "classes")} for model in found.models],
        "scores": lambda: columns(found.models.scores(each=["target", "fold"])),
        "folds": lambda: columns(found.models.folds()),
        "predictions": lambda: columns(scans.predictions(partition=["cv", "validation", "test", "train"]).table()),
        "average": lambda: columns(scans.predictions(partition=["cv", "validation"], predictor="average").table()),
        "fold_samples": lambda: columns(found.fold_samples),
        "searches": lambda: columns(found.searches),
        "failures": lambda: columns(found.failures),
        "provenance": lambda: columns(found.models.provenance()),
        "transformed": transformed,
        "warnings": lambda: found.warnings,
    }
    answers = {}
    for name, call in calls.items():
        try:
            answers[name] = call()
        except Exception:  # A run without folds has no `average`, for example. The verifier says which answer it needs.
            answers[name] = None
    return answers


# The inputs of a scenario


class ScenarioSdk(PythonSdk):
    """The package, for records of a dataset that have their folds and their operands beside them."""

    def __init__(self, beside: dict) -> None:
        super().__init__()
        self.beside = beside

    def training(self, data: Any) -> dict[str, Any]:
        return {"dataset": data, **self.beside}


def beside(plan: dict) -> dict:
    """The folds and the operands that a scenario declares for its dataset."""
    given = {"folds": plan["folds"] and read(plan["folds"])["folds"], "operands": plan["operands"] and read(plan["operands"])}
    return {name: value for name, value in given.items() if value is not None}


def train(plan: dict, data: Any, recipe: Any, workspace: Path | None = None) -> Results:
    """Run a recipe on one dataset. `nirs4all.dataset` gives folds and operands to arrays, and not to a record."""
    if given := beside(plan):
        item = {**(item_of(data) if isinstance(data, SpectroDataset) else {"dataset": data}), **given}
        return run_pipelines([item], [recipe], sdk=ScenarioSdk(given), workspace=workspace)[0]
    data = data if isinstance(data, SpectroDataset) else nirs4all_io.dataset(data)
    return nirs4all.run(recipe, data, **QUIET | {"save_artifacts": workspace is not None}, workspace_path=workspace)


def rows_of(path: str) -> dict:
    """New rows: a table of numbers with its names, or the record of a dataset."""
    rows = read(path)
    if "x" not in rows:
        return rows
    return {"X": np.array(rows["x"], dtype=float)} | {name: rows[name] for name in ("sample_ids", "metadata") if rows.get(name) is not None}


def arrays(path: str, folds: list | None = None) -> SpectroDataset:
    """The dataset of arrays, with its metadata columns, or with test rows after the first `train_rows`."""
    data = read(path)
    count = data.get("train_rows", len(data["y"]))
    return nirs4all.dataset(
        np.array(data["x"], dtype=float), np.array(data["y"], dtype=float), sample_ids=data["sample_ids"], metadata=data.get("metadata"),
        aggregate=data.get("aggregate"), partition=["train"] * count + ["test"] * (len(data["y"]) - count), folds=folds,
    )


def viewed(path: str, view: dict) -> SpectroDataset:
    """The same rows, made in two parts and then edited."""
    data, bands = read(path), view["bands"]
    x, ids = np.array(data["x"]), data["sample_ids"]
    dataset = SpectroDataset()
    dataset.add_samples(x[:-2], {"sample": ids[:-2]}, wavelengths=bands, unit="nm")
    dataset.add_targets(data["y"][:-2])
    dataset.add_samples(x[-2:, ::-1], {"sample": ids[-2:]}, wavelengths=bands[::-1], unit="nm")
    dataset.add_targets(data["y"][-2:])
    np.testing.assert_array_equal(dataset.x(), x)
    np.testing.assert_array_equal(dataset.y().ravel(), data["y"])
    np.testing.assert_array_equal(dataset.bands("nm"), bands)
    dataset.add_metadata(pd.DataFrame(data["metadata"]))
    dataset.set_repetition(view["column"])
    assert dataset.rows({view["column"]: view["value"]})["sample"].tolist() == view["samples"]
    return dataset


# The routes. Each one gives `fit`, and `replay` and `retrain` when the scenario has them.


def native(plan: dict, work: Path) -> dict:
    """A recipe of Core on the record of a dataset, then the operations of the scenario."""
    recipe, does = plan["recipe"], set(plan["operations"])
    if "stale" in does:
        folder = work / f"{HOST}.workspace"
        first = nirs4all.create_workspace(folder)
        nirs4all.open_workspace(folder).save_recipe("a", recipe)
        first.remove_recipe("a")
    data = nirs4all.dataset(plan["dataset_files"]) if plan["dataset_files"] else read(plan["data"])
    if "datasets" in recipe:
        return several(plan, work, data)
    answers: dict[str, Any] = {}
    if "preview" in does:
        answers["replay"] = nirs4all.chart("folds", dataset=data, pipeline=recipe).description
    workspace = work / f"{HOST}.workspace" if "workspace" in does else None
    found = train(plan, data, Path(plan["recipe_file"]) if plan["recipe_file"] else recipe, workspace)
    answers["fit"] = results(found, plan)
    model: Results | Model = found
    if "second_names" in does:
        nirs4all.transform(found, data, sample_ids=["extra"])
    if "replacement" in does:
        nirs4all.retrain(found, nirs4all_io.dataset(data), mode="full", new_model=recipe["dsl"][0])
    if "extra_field" in does:
        options = {"archive": found.export(work / f"{HOST}.n4a"), "destination": work / f"{HOST}.again", "methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:again"}
        nirs4all.command("retrain", options, {"dataset": data, "mode": "full", "extra": True})
    if "export" in does:
        model = nirs4all.load_model(found.export(work / f"{HOST}.n4a"))
    if "renamed" in does:
        model = nirs4all.load_model(found.export(work / f"{HOST}.model.n4a").rename(work / f"{HOST}.model.json"))
    if does & {"save", "changed_model"}:
        folder = found.save(work / f"{HOST}.results")
        if "changed_model" in does:
            for file in (folder / "models").iterdir():
                file.write_bytes(b"changed")
            nirs4all.open_results(folder).best.predict(data)
        model = nirs4all.open_results(folder)
    if workspace is not None:
        nirs4all.open_workspace(workspace).save_recipe("shared", recipe)
        answers["replay"] = {folder.stem: stored(folder, plan) for folder in work.glob("*.workspace")}
    if "retrain" in does:
        fitted = model._shortcut if isinstance(model, Results) else model
        again = Model(ScenarioSdk(beside(plan)), fitted=fitted._fitted).retrain(read(plan["retrain_data"]), **recipe.get("retrain", {}))
        answers["retrain"] = results(again, plan)
    if "predict" in does:
        answers["replay"] = predictions(nirs4all.predict(model, rows_of(plan["query_record"] or plan["query"])))
    return answers


def several(plan: dict, work: Path, data: dict) -> dict:
    """Several recipes or datasets in one call."""
    recipe = plan["recipe"]
    found = nirs4all.run(recipe["pipeline"], [nirs4all_io.dataset(data)] * recipe["datasets"], **QUIET, **recipe["run"])
    if "export_results" in plan["operations"]:
        found = nirs4all.open_results(found.export(work / f"{HOST}.n4a", contents="results"))
    answers = {"fit": results(found, plan)}
    if "diagram" in plan["operations"]:
        answers["replay"] = found.models.filter(dataset=recipe["chart_dataset"]).chart("pipeline_diagram").description
    return answers


def stored(folder: Path, plan: dict) -> dict:
    """What a workspace holds, whichever language wrote it."""
    with nirs4all.open_workspace(folder) as workspace:
        return {"results": results(workspace.results(), plan), "recipe": workspace.recipe("shared")}


def host(plan: dict, work: Path) -> dict:
    """A recipe of the user on arrays: ``{"pipeline": [...], "run": options, "retrain": options}``. Several retrains in a row have a list of options."""
    recipe = plan["recipe"]
    if view := recipe.get("dataset_view"):
        dataset = viewed(plan["data"], view)
    else:
        split = any(isinstance(step, dict) and "split" in step for step in recipe["pipeline"])
        dataset = arrays(plan["data"], None if split else [(fold["train_sample_ids"], fold["validation_sample_ids"]) for fold in read(plan["folds"])["folds"]])
    found = nirs4all.run(recipe["pipeline"], dataset, **QUIET, **recipe.get("run", {}))
    answers = {"fit": results(found, plan)}
    if "export" in plan["operations"]:
        archive = found.export(work / f"{HOST}.n4a")
    if "retrain" in plan["operations"]:
        turns = recipe["retrain"] if isinstance(recipe["retrain"], list) else [recipe["retrain"]]
        for place, options in enumerate(turns):
            again = nirs4all.retrain(archive, arrays(plan["retrain_data"]), **options)
            if isinstance(again, Results):
                answers["retrain"] = results(again, plan)
            archive = again.export(work / f"{HOST}.retrained.{place}.n4a")
    if "predict" in plan["operations"]:
        answers["replay"] = predictions(nirs4all.predict(archive, rows_of(plan["query"])))
    return answers


def fold_cv(plan: dict, work: Path) -> dict:
    """One model of Methods on a list of folds."""
    model = {"class": f"n4m:{plan['recipe']['method_id']}", "params": plan["recipe"]["params"]}
    return host({**plan, "recipe": {"pipeline": [{"model": model}]}}, work)


def calls(plan: dict, work: Path) -> dict:
    """Calls of functions, and of members of the objects that they give."""
    recipe = plan["recipe"]
    data = read(plan["data"])
    if "datasets" in recipe:
        found = nirs4all.run(recipe["pipeline"], [nirs4all_io.dataset(data)] * recipe["datasets"], **QUIET, **recipe.get("run", {}))
    elif recipe.get("run"):
        found = nirs4all.run(recipe["pipeline"], nirs4all_io.dataset(data), **QUIET, **recipe["run"])
    else:
        found = train(plan, data, recipe["pipeline"])
    kept: dict[str, Any] = {"results": found}

    def argument(value: Any) -> Any:
        if isinstance(value, dict) and len(value) == 1:
            ((kind, name),) = value.items()
            if kind in ("kept", "file", "input"):
                return kept[name] if kind == "kept" else work / f"{HOST}.{name}" if kind == "file" else rows_of(plan[name])
        return value

    def arguments(given: dict) -> dict:
        given = {name: argument(value) for name, value in given.items()}
        return {**given, **given.pop("conditions", {})}

    def follow(step: dict) -> Any:
        if "call" in step:
            return getattr(nirs4all, step["call"])(**arguments(step["args"]))
        value = kept[step["from"]]
        for link in step["chain"]:
            value = getattr(value, link["name"])
            if "args" in link:
                value = value(**arguments(link["args"]))
        return value

    answers = {}
    for step in recipe["steps"]:
        if step.get("refusal"):
            try:
                follow(step)
                answers[step["answer"]] = "accepted"
            except Exception as error:  # The message is the answer.
                answers[step["answer"]] = str(error)
            continue
        value = follow(step)
        if "keep" in step:
            kept[step["keep"]] = value
        if "answer" in step:
            forms = {Predictions: predictions, Results: lambda found: results(found, plan), pd.DataFrame: columns}
            answers[step["answer"]] = next((form(value) for kind, form in forms.items() if isinstance(value, kind)), value)
    return {"fit": answers}


def archive(plan: dict, work: Path) -> dict:
    """Open a file that another host wrote and predict with it; each operation answers or refuses. Its Python operators are trusted here."""
    file, kind = Path(plan["file"]), plan["kind"]

    def value(operation: str) -> Any:
        if operation == "predict":
            model = nirs4all.open_results(file).best if file.is_dir() else nirs4all.load_model(file)
            return predictions(model.predict(rows_of(plan["query"])))
        if kind == "host":
            return nirs4all.inspect_n4a(file)
        return stored(file, plan) if kind == "workspace" else results(nirs4all.open_results(file), plan)

    fit = {}
    for operation in plan["operations"]:
        try:
            fit[operation] = {"status": "ok", "value": value(operation)}
        except Exception as error:  # A refusal is an observation.
            fit[operation] = {"status": "refused", "message": str(error)}
    return {"fit": fit}


def user_table(plan: dict, work: Path) -> dict:
    """Read a file of a user as the dataset of a run. The recipe names its target."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows, matrices = DatasetConfigs({"train_x": plan["data"], "target_column": plan["recipe"]["target"]}).rows_at(0)
        record = nirs4all_io.dataset_item(rows, matrices)["dataset"]
    for source in record["dataset"]["sources"]:
        source["array"]["values"] = source["array"]["values"].tolist()
    return {"fit": {"dataset": record, "warnings": [str(warning.message) for warning in caught]}}


def dataset_calls(plan: dict, work: Path) -> dict:
    """Call functions on the same SpectroDataset. Edits change it in place."""
    recipe = plan["recipe"]
    data = nirs4all.dataset(**recipe["dataset"])
    answers = {}
    for step in recipe["steps"]:
        name, args = step["call"], step["args"]
        if "folds" in args:
            args["folds"] = [(fold["train_sample_ids"], fold["validation_sample_ids"]) for fold in args["folds"]]
        if name == "chart":
            args["dataset"] = data
        if step["first"] == "datasets":
            args["datasets"] = [data]
        value = getattr(data if step["first"] == "data" else nirs4all, name)(**args)
        if "answer" not in step:
            continue
        if name == "chart":
            value = value.description
        elif isinstance(value, pd.DataFrame):
            value = columns(value)
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, tuple):
            value = {"values": value[0].tolist(), "how": value[1]}
        elif step["result"] == "Datasets":
            value = value[0]["dataset"]["sources"][0]["array"]["values"]
        elif step["result"] == "Variants":
            value = [{key: choice["value"] for key, choice in variant["choices"].items()} for variant in value]
        if "fields" in step:
            value = {key: value[key] for key in step["fields"]}
        answers[step["answer"]] = value
    return {"fit": answers, "replay": nirs4all.run(recipe["pipeline"], data, **QUIET).best.score("cv.rmse")}


def dataset_records(plan: dict, work: Path) -> dict:
    """Build and edit each dataset of the recipe, and score models on it when the scenario runs them."""
    recipe = plan["recipe"]
    records, replay = {}, {}
    for name, case in recipe["cases"].items():
        options = case.get("options", {})
        if case.get("integer64"):
            options["sample_ids"] = np.array(options["sample_ids"], dtype=np.int64)
        x = pd.DataFrame(recipe["x"], columns=case["columns"]) if "columns" in case else np.array(recipe["x"])
        y = pd.DataFrame(case["targets"]) if "targets" in case else np.array(recipe["y"])
        try:
            data = nirs4all.dataset(plan["query"]) if case.get("files") else nirs4all.dataset(x, y, **options)
        except ValueError as error:
            records[name] = {"refusal": str(error)}
            continue
        if "metadata" in case:
            data.add_metadata(pd.DataFrame(case["metadata"]))
        if "declare" in case:
            data.declare(case["declare"])
        if case.get("append"):
            more = recipe["append"]
            data.add_samples(np.array(more["x"]), {"partition": "test"}, feature_names=more["feature_names"])
            data.add_targets(pd.DataFrame({"b": more["b"], "a": more["a"]}))
        records[name] = record_of(data)
        if "run" in plan["operations"]:
            rows = nirs4all.dataset(plan["data"]) if case.get("train_file") else nirs4all.dataset(np.array(recipe["train"]["x"]), recipe["train"]["y"])
            found = nirs4all.run(recipe["pipeline"], rows, test_data=data, **QUIET)
            tuning = dict(recipe["tuning"], score_data={"dataset": data, "selector": {}})
            search = nirs4all.run(recipe["pipeline"][1:], rows, tuning=tuning, **QUIET)
            calibration = nirs4all.calibrate(found, data, coverages=0.5)
            replay[name] = [found.best.score("test.rmse"), *search.searches["score"].tolist(), calibration["calibrators"][0]["[]"]["radii"][0]["value"],
                            nirs4all.robustness(found, data)["reference"]["metrics"][0]["metrics"]["rmse"]]
    return {"fit": records, "replay": replay or None}


def pipeline_columns(plan: dict, work: Path) -> dict:
    return {"fit": nirs4all.pipeline_columns(plan["recipe"]["pipeline"], plan["recipe"]["columns"])}


def importance(plan: dict, work: Path) -> dict:
    recipe = plan["recipe"]
    data = nirs4all.dataset(np.array(recipe["x"]), recipe["y"], sample_ids=recipe["sample_ids"])
    found = nirs4all.run(recipe["pipeline"], data, **QUIET)
    return {"fit": {name: nirs4all.explain(found, data, method=name, verbose=0, plots_visible=False).values.tolist() for name in recipe["methods"]}}


def workspace_rows(plan: dict, work: Path) -> dict:
    """Use each model of a workspace in every way, as the scenario names the six numbers."""
    recipe = plan["recipe"]
    folder, query = work / f"{HOST}.workspace", recipe["query"]
    rows = [nirs4all.dataset(np.array(recipe["x"]), y, name=name, sample_ids=recipe["sample_ids"]) for name, y in recipe["targets"].items()]
    data = nirs4all.dataset(np.array(query["x"]), query["y"], sample_ids=query["sample_ids"])
    nirs4all.run(recipe["pipeline"], rows, refit=recipe["refit"], workspace_path=folder, save_charts=False, verbose=0)

    def first(model: Any) -> float:
        return float(nirs4all.predict(model, data).predicted[0])

    fit = {}
    with nirs4all.open_workspace(folder) as workspace:
        for model in workspace.results().models:
            key = f"{model.dataset}{model.params['alpha']:g}"
            file = nirs4all.export(model, work / f"{HOST}.{key}.n4a")
            why = nirs4all.explain(model, data, method="exact", verbose=0, plots_visible=False).to_explanation_v1()
            calibration = nirs4all.calibrate(model, data, coverages=0.5)
            report = nirs4all.robustness(model, data)
            fit[key] = [first(model), first(file), float(np.ravel(why["prediction"])[0]), calibration["calibrators"][0]["[]"]["radii"][0]["value"],
                        report["reference"]["metrics"][0]["metrics"]["rmse"], first(nirs4all.retrain(model, data, mode="transfer"))]
    return {"fit": fit}


def workspace_record(plan: dict, work: Path) -> dict:
    folder = work / f"{HOST}.workspace"
    key = nirs4all.save_workspace_calibrated_result(folder, read(plan["data"]), **plan["recipe"])
    return {"fit": nirs4all.load_workspace_calibrated_result(folder, key)}


def native_robustness(plan: dict, work: Path) -> dict:
    options, does = dict(plan["recipe"]), plan["operations"]

    class Counter:
        """A predictor that gives the number of its call for each row."""

        calls = 0

        def predict(self, X: Any, sample_ids: list[str]) -> Any:
            self.calls += 1
            values = np.full(len(X), self.calls, dtype=float)
            return nirs4all.predictions(values, sample_ids[::-1]) if "reversed" in does else values

    pipeline = options.pop("pipeline", None)
    model = Counter() if "callback" in does else train(plan, read(plan["data"]), pipeline)
    if plan["calibration"]:
        options["calibration"] = {"data": read(plan["calibration"]), "coverages": options.pop("coverages")}
    return {"fit": nirs4all.robustness(model, read(plan["query_record"]), **options)}


def conformal_rows(plan: dict, work: Path) -> dict:
    data, options = read(plan["data"]), plan["recipe"]

    def arguments(rows: dict) -> dict:
        own = {name: rows[name] for name in ("sample_ids", "unit_ids", "origin_ids", "augmented", "groups") if name in rows}
        return {"y_pred": rows["predictions"], "y_true": rows.get("truth"), **own}

    calibration = nirs4all.calibrate_predictions(**arguments(data["calibration"]), **options)
    query = data["query"]
    if "conformal_metrics" not in plan["operations"]:
        return {"fit": calibration, "replay": nirs4all.apply_calibration(calibration, **arguments(query))}
    given = nirs4all.predictions(query["predictions"], query["sample_ids"], metadata={options["unit"]: query["unit_ids"], **query["groups"]})
    found = nirs4all.predict_calibrated(calibration, given)
    metrics = nirs4all.conformal_metrics(found, query["truth"])
    unbounded = (found.intervals["lower"] == -np.inf) & (found.intervals["upper"] == np.inf)
    return {"fit": calibration, "replay": {"unit_coverage": [one["unit_coverage"] for one in metrics], "unbounded": int(unbounded.sum())}}


def native_conformal(plan: dict, work: Path) -> dict:
    options = plan["recipe"]
    found = train(plan, read(plan["data"]), options["pipeline"])
    calibration = nirs4all.calibrate(found, read(plan["calibration"]), coverages=options["coverages"], small_sample_policy=options["small_sample_policy"])
    fit: dict[str, Any] = {"calibration": calibration}
    if "predict" in plan["operations"]:
        new = nirs4all.predict_calibrated(calibration, nirs4all.predict(found, read(plan["query_record"])))
        fit["prediction"] = columns(new.table())
    if "metrics" in plan["operations"]:
        query = read(plan["query"])
        fit["metrics"] = nirs4all.conformal_metrics(new, query["y"])
        try:
            nirs4all.apply_calibration(calibration, new.predicted, new.sample_ids, y_true=query["y"], given_ids=query["sample_ids"][::-1])
            fit["reversed_truth_refusal"] = "accepted"
        except Exception as error:  # The expected refusal is part of the observation.
            fit["reversed_truth_refusal"] = str(error)
    return {"fit": fit}


ROUTES: dict[str, Callable[[dict, Path], dict]] = {
    "archive": archive, "calls": calls, "columns": pipeline_columns, "conformal-rows": conformal_rows, "dataset": user_table, "dataset-calls": dataset_calls,
    "dataset-records": dataset_records, "fold-cv": fold_cv, "host": host, "importance": importance, "native": native, "native-conformal": native_conformal,
    "native-robustness": native_robustness, "workspace-record": workspace_record, "workspace-rows": workspace_rows,
}


def observe(plan: dict, work: Path) -> dict:
    """The answers of a scenario, or the refusal of a public function."""
    empty = {"fit": None, "replay": None, "retrain": None}
    try:
        answers = {"status": "ok", "message": "", **empty, **ROUTES[plan["route"]](plan, work)}
        if plan.get("dataset_files"):
            answers["dataset"] = record_of(nirs4all.dataset(plan["dataset_files"]))
        return answers
    except Exception as error:  # A refusal is a result, not a crash.
        return {"status": "refused", "message": str(error), **empty}


def main() -> int:
    output = Path(sys.argv[1]).resolve()
    for scenario in sys.argv[2:]:
        work = output / scenario
        plan = read(work / "plan.json")
        observation = {
            "schema": "nirs4all.test-observation.v1",
            "scenario": plan["id"],
            "host": HOST,
            "versions": {"nirs4all": nirs4all.__version__, "nirs4all_core": nirs4all_core.__version__},
            **observe(plan, work),
        }
        (work / f"{HOST}.observation.json").write_text(json.dumps(observation), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
