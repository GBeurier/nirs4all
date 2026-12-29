"""Run the shared nirs4all scenarios through the public Python API.

    python run_scenarios.py <output-dir>

Reads each ``<output-dir>/<id>/plan.json`` and writes the observation next to
it. The owner documents go into the observation unchanged. Nothing is judged
here: the verifier of the pack does that. Start it with ``run.sh``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import nirs4all_core
import nirs4all_io
import numpy as np
from nirs4all_core import _charts, _conformal, _dataset, _n4m_roles, _native_pipeline, _sklearn_host

import nirs4all
from nirs4all.api.core_run import record_of
from nirs4all.data import DatasetConfigs

HOST = "python"


def conformal_columns(rows):
    """Arguments of `calibrate_predictions` and `apply_calibration` for the rows of a scenario."""
    columns = {name: rows[name] for name in ("sample_ids", "unit_ids", "origin_ids", "augmented", "groups") if name in rows}
    return {"y_pred": rows["predictions"], "y_true": rows.get("truth"), **columns}


def host_run(plan: dict, work: Path) -> dict:
    """Give the recipe to `nirs4all.run`, then to `nirs4all.retrain` when the scenario asks for it.

    The recipe is ``{"pipeline": [...], "run": {...}, "retrain": {...}}``: the two mappings hold
    the options of the two calls, and "retrain" can be a list for several retrains in a row.
    A form that only this SDK has needs no other code here.
    """
    recipe = plan["recipe"]
    data = json.loads(Path(plan["data"]).read_text())
    pipeline, folds = recipe["pipeline"], json.loads(Path(plan["folds"]).read_text())["folds"]
    if not any(isinstance(step, dict) and "split" in step for step in pipeline):
        pipeline = [fold_step(folds, data["sample_ids"], work), *pipeline]
    quiet = {"verbose": 0, "save_charts": False, "plots_visible": False}
    dataset = arrays(data)
    if view := recipe.get("dataset_view"):
        import pandas as pd

        from nirs4all.data import SpectroDataset

        dataset = SpectroDataset()
        x, ids, bands = np.asarray(data["x"]), data["sample_ids"], view["bands"]
        dataset.add_samples(x[:-2], {"sample": ids[:-2]}, wavelengths=bands, unit="nm")
        dataset.add_targets(data["y"][:-2])
        dataset.add_samples(x[-2:, ::-1], {"sample": ids[-2:]}, wavelengths=bands[::-1], unit="nm")
        dataset.add_targets(data["y"][-2:])
        np.testing.assert_array_equal(dataset.x(), x)
        np.testing.assert_array_equal(dataset.y().ravel(), data["y"])
        np.testing.assert_array_equal(dataset.bands("nm"), bands)
        dataset.add_metadata(pd.DataFrame(data["metadata"]))
        dataset.set_repetition(view["column"])
        selected = dataset.rows({view["column"]: view["value"]})
        assert selected["sample"].tolist() == view["samples"]
    result = nirs4all.run(pipeline, dataset, workspace_path=work / f"{HOST}.workspace", **quiet, **recipe.get("run", {}))
    fit = cross_validation(result, folds, data["sample_ids"])
    replay = None
    if "export" in plan["operations"]:
        archive = work / f"{HOST}.n4a"
        result.export(str(archive))
        if "retrain" in plan["operations"]:
            new = json.loads(Path(plan["retrain_data"]).read_text())
            retrains = recipe["retrain"]
            for position, options in enumerate(retrains if isinstance(retrains, list) else [retrains]):
                result = nirs4all.retrain(str(archive), arrays(new), **quiet, **options)
                archive = work / f"{HOST}.retrained.{position}.n4a"
                result.export(str(archive))
        replay = predict(archive, plan)
    return {"status": "ok", "message": "", "fit": fit, "replay": replay}


def arrays(data: dict):
    """The public array form of the data: metadata columns, or test rows after the first `train_rows`."""
    x, y = np.asarray(data["x"], dtype=float), np.asarray(data["y"], dtype=float)
    if "metadata" in data:
        return {"X": x, "y": y, **{key: data[key] for key in ("metadata", "aggregate") if key in data}}
    return (x, y, {"train": data["train_rows"]}) if "train_rows" in data else (x, y)


def fold_step(folds: list, ids: list, work: Path) -> dict:
    """The public split step reads a file of row numbers."""
    rows = [
        {side: [ids.index(name) for name in fold[f"{key}_sample_ids"]] for side, key in (("train", "train"), ("val", "validation"))}
        for fold in folds
    ]
    split = work / f"{HOST}.folds.json"
    split.write_text(json.dumps(rows))
    return {"split": str(split)}


def cross_validation(result, folds: list, ids: list) -> dict:
    """The stored out-of-fold rows of the selected configuration."""
    selected = result.cv_best["variant_id"]
    scored = {
        row["fold_id"]: row
        for row in result.predictions.filter_predictions()
        if row["partition"] == "val" and row["variant_id"] == selected
    }

    def block(row: dict) -> dict:
        return {
            "sample_ids": [ids[int(index)] for index in row["sample_indices"]],
            "values": np.ravel(row["y_pred"]).tolist(),
        }

    return {
        "folds": [{"fold_id": fold["fold_id"], **block(scored[f"fold{index}"])} for index, fold in enumerate(folds)],
        "average": block(scored["avg"]),
        "rmse": float(scored["avg"]["val_score"]),
    }


def predict(archive: Path, plan: dict) -> dict:
    query = json.loads(Path(plan["query"]).read_text())
    predicted = nirs4all.predict(str(archive), np.asarray(query["x"], dtype=float))
    return {"sample_ids": query["sample_ids"], "values": np.ravel(predicted.y_pred).tolist()}


def fold_cv(plan: dict, work: Path) -> dict:
    """Cross-validate on the rows of a given fold set, refit, export and predict."""
    data = json.loads(Path(plan["data"]).read_text())
    folds = json.loads(Path(plan["folds"]).read_text())["folds"]
    recipe = plan["recipe"]
    result = nirs4all.run(
        [fold_step(folds, data["sample_ids"], work), {"model": {"class": f"n4m:{recipe['method_id']}", "params": recipe["params"]}}],
        arrays(data),
        verbose=0, save_artifacts=False, save_charts=False, plots_visible=False,
    )
    fit, replay = cross_validation(result, folds, data["sample_ids"]), None
    if "predict" in plan["operations"]:
        archive = work / f"{HOST}.n4a"
        result.export(str(archive))
        replay = predict(archive, plan)
    return {"status": "ok", "message": "", "fit": fit, "replay": replay}


def saved_file(plan: dict, work: Path) -> dict:
    """Open, predict and retrain a file of an earlier release; each operation answers or refuses."""
    if any(importlib.util.find_spec(name) is None for name in plan.get("needs", [])):
        return {"status": "skipped", "message": f"this host lacks {' '.join(plan['needs'])}"}
    file, kind, fit = Path(plan["file"]), plan["kind"], {}
    query, data = (Path(plan[key]) if key in plan else None for key in ("query", "data"))
    for name in plan["operations"]:
        try:
            value = open_saved(file, kind, plan) if name == "open" else {
                "canonical": saved_canonical, "recipe": saved_recipe, "roles": saved_roles, "pipeline": saved_native, "multimodal": saved_native,
                "host": saved_host, "workspace": saved_native, "experiment": saved_native,
            }[kind](file, query, data if name == "retrain" else None, work, plan)
            fit[name] = {"status": "ok", "value": value}
        except Exception as error:  # A public API refusal is an observation.
            fit[name] = {"status": "refused", "message": str(error)}
    return {"status": "ok", "message": "", "fit": fit}


def open_saved(file: Path, kind: str, plan: dict):
    if kind in ("pipeline", "multimodal"):
        return nirs4all.load_model(file).to_dict()
    if kind == "roles":
        return json.loads(_n4m_roles.N4mRolePipeline.from_json(file).to_json())
    if kind == "experiment":
        experiment = nirs4all.open_experiment(file)
        return {"summary": experiment.summary(), "scores": experiment.compare(), "predictions": experiment.predictions()}
    if kind == "workspace":
        return read_workspace(file)
    return nirs4all.command("inspect_n4a", {"archive": file})


def saved_canonical(file: Path, query: Path, data: Path | None, work: Path, plan: dict) -> dict:
    library = Path(os.environ["N4M_LIBRARY_PATH"]).resolve()
    methods = {"methods_library": library, "methods_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
               "expected_archive_sha256": plan["sha256"]}
    model = None
    if data is not None:
        destination = work / f"{HOST}.retrained.n4a"
        model = nirs4all.command("n4a-retrain", {**methods, "archive": file, "input": data, "destination": destination,
                                               "run_id": "run:retrain", "container_id": "retrain", "embed_training_record": "true"})
        methods["expected_archive_sha256"] = model["archive_sha256"]
        file = destination
    predicted = nirs4all.command("n4a-predict", {**methods, "archive": file, "input": query, "entrypoint": "predict-external",
                                                "source_id": "spectra", "partition": "test", "request_id": "request:predict", "run_id": "run:predict"})
    return {"model": model, "prediction": predicted}


def saved_recipe(file: Path, query: Path | None, data: Path, work: Path, plan: dict) -> dict:
    directory = work / f"{HOST}.recipe"
    report = nirs4all.command("n4a-read", {"archive": file, "directory": directory, "member": "recipe.json"})
    return nirs4all.command("portable-pipeline-run", {"methods_library": os.environ["N4M_LIBRARY_PATH"], "definition_yaml": directory / report["members"][0]["file"]},
                            {"schema_version": 1, "dataset": json.loads(data.read_bytes())})


def saved_native(file: Path, query: Path, data: Path | None, work: Path, plan: dict) -> dict:
    if plan["kind"] == "workspace":
        with nirs4all.open_workspace(file) as workspace:
            file = workspace.export_model(plan["run_id"], work / f"{HOST}.stored.n4a")
    model, rows = nirs4all.load_model(file), json.loads(query.read_text())
    if data is not None:
        model = model.retrain(json.loads(data.read_text()))
    if "x" in rows:
        predicted = model.predict(rows["x"], sample_ids=rows["sample_ids"])
    elif plan["kind"] == "multimodal":
        predicted = model.predict(rows)
    else:
        predicted = model.predict(dataset=rows)
    return {"model": model.to_dict() if data is not None else None, "prediction": predicted}


def saved_roles(file: Path, query: Path, data: Path | None, work: Path, plan: dict) -> dict:
    model, rows = _n4m_roles.N4mRolePipeline.from_json(file), json.loads(query.read_text())
    if data is not None:
        new = json.loads(data.read_text())
        model = model.retrain(np.asarray(new["x"]), new["y"])
    return {"sample_ids": rows["sample_ids"], "values": np.ravel(model.predict(np.asarray(rows["x"]))).tolist()}


def saved_host(file: Path, query: Path, data: Path | None, work: Path, plan: dict) -> dict:
    """Run the Python operators in a trusted file."""
    if data is not None:
        training = nirs4all_io.dataset(json.loads(data.read_text())).multimodal
        file = nirs4all.retrain(file, training).export(work / f"{HOST}.retrained.n4a")
    predicted = nirs4all.predict(file, nirs4all_io.dataset(json.loads(query.read_text())).multimodal)
    return {"sample_ids": predicted.sample_ids, "values": np.ravel(predicted.y_pred).tolist()}


def read_file(plan: dict) -> dict:
    """Read a file of a user as the dataset of a run. The recipe names its target."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows, matrices = DatasetConfigs({"train_x": plan["data"], "target_column": plan["recipe"]["target"]}).rows_at(0)
        record = nirs4all_io.dataset_item(rows, matrices)["dataset"]
    for source in record["dataset"]["sources"]:
        source["array"]["values"] = source["array"]["values"].tolist()
    fit = {"dataset": record, "warnings": [str(warning.message) for warning in caught]}
    return {"status": "ok", "message": "", "fit": fit, "replay": None}


def dataset_calls(recipe: dict) -> dict:
    """Call methods on the same SpectroDataset. Edits change it in place."""
    import pandas as pd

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
        if step["first"] == "prediction":
            run = nirs4all.run(recipe["pipeline"], data, save_artifacts=False, save_charts=False, verbose=0)
            args["prediction"] = nirs4all.predict(run, nirs4all.dataset(**args["prediction"]))
        value = getattr(data if step["first"] == "data" else nirs4all, name)(**args)
        if "answer" not in step:
            continue
        if name == "chart":
            value = value.description
        elif isinstance(value, pd.DataFrame):
            value = value.astype(object).where(value.notna(), None).to_dict(orient="list")
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, tuple):
            value = {"values": value[0].tolist(), "how": value[1]}
        elif step["result"] == "Datasets":
            value = value[0]["dataset"]["sources"][0]["array"]["values"]
        elif step["result"] == "Variants":
            value = [{key: choice["value"] for key, choice in plan["choices"].items()} for plan in value]
        if "fields" in step:
            value = {key: value[key] for key in step["fields"]}
        answers[step["answer"]] = value
    return {"status": "ok", "message": "", "fit": answers, "replay": run.cv_best_score}


def observe(plan: dict, work: Path) -> dict:
    route = plan["route"]
    if route == "dataset-calls":
        return dataset_calls(plan["recipe"])
    if route == "importance":
        recipe = plan["recipe"]
        data = nirs4all.dataset(np.array(recipe["x"]), recipe["y"], sample_ids=recipe["sample_ids"])
        model = nirs4all.run(recipe["pipeline"], data, save_artifacts=False, save_charts=False, verbose=0)
        fit = {name: nirs4all.explain(model, data, method=name, verbose=0).values.tolist() for name in recipe["methods"]}
        return {"status": "ok", "message": "", "fit": fit}
    if route == "workspace-rows":
        recipe = plan["recipe"]
        folder = work / f"{HOST}.workspace"
        train = [nirs4all.dataset(np.array(recipe["x"]), y, name=name, sample_ids=recipe["sample_ids"]) for name, y in recipe["targets"].items()]
        query = recipe["query"]
        data = nirs4all.dataset(np.array(query["x"]), query["y"], sample_ids=query["sample_ids"])
        nirs4all.run(recipe["pipeline"], train, refit=recipe["refit"], workspace_path=folder, save_charts=False, verbose=0)
        fit = {}
        with nirs4all.open_workspace(folder) as workspace:
            for row in nirs4all.results(workspace, group_by="dataset"):
                model = nirs4all.model(workspace, row)
                key = f'{row["dataset"]}{row["params"]["alpha"]:g}'
                file = nirs4all.export(model, work / f"{HOST}.{key}.n4a")
                why = nirs4all.explain(model, data, method="exact", verbose=0, plots_visible=False).to_explanation_v1()
                cal = nirs4all.calibrate(model, data, coverages=.5)
                report = nirs4all.robustness(model, data)
                again = nirs4all.retrain(model, data, mode="transfer")
                fit[key] = [nirs4all.predict(model, data).y_pred[0], nirs4all.predict(nirs4all.load_model(file), data).y_pred[0],
                            np.ravel(why["prediction"])[0], cal["calibrators"][0]["[]"]["radii"][0]["value"],
                            report["reference"]["metrics"][0]["metrics"]["rmse"], nirs4all.predict(again, data).y_pred[0]]
        return {"status": "ok", "message": "", "fit": fit, "replay": None}
    if route == "dataset-records":
        import pandas as pd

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
                train = nirs4all.dataset(plan["data"]) if case.get("train_file") else nirs4all.dataset(np.array(recipe["train"]["x"]), recipe["train"]["y"])
                quiet = {"save_artifacts": False, "save_charts": False, "verbose": 0}
                run = nirs4all.run(recipe["pipeline"], train, test_data=data, **quiet)
                tuning = dict(recipe["tuning"], score_data={"dataset": data, "selector": {}})
                search = nirs4all.run(recipe["pipeline"][1:], train, tuning=tuning, **quiet)
                cal = nirs4all.calibrate(run, data, coverages=.5)
                report = nirs4all.robustness(run, data)
                replay[name] = [run.best["scores"]["test"]["rmse"], search.tuning_best_value,
                                cal["calibrators"][0]["[]"]["radii"][0]["value"], report["reference"]["metrics"][0]["metrics"]["rmse"]]
        return {"status": "ok", "message": "", "fit": records, "replay": replay or None}
    if route == "dataset":
        return read_file(plan)
    if route == "columns":
        fit = nirs4all.pipeline_columns(plan["recipe"]["pipeline"], plan["recipe"]["columns"])
        return {"status": "ok", "message": "", "fit": fit, "replay": None}
    if route == "archive":
        return saved_file(plan, work)
    if route == "workspace-record":
        folder = work / f"{HOST}.workspace"
        saved = json.loads(Path(plan["data"]).read_text())
        key = nirs4all.save_workspace_calibrated_result(folder, saved, **plan["recipe"])
        found = nirs4all.load_workspace_calibrated_result(folder, key)
        return {"status": "ok", "message": "", "fit": found, "replay": None}
    if route == "fold-cv":
        return fold_cv(plan, work)
    if route == "host":
        return host_run(plan, work)
    files = plan.get("dataset_files")
    data_text = json.dumps(record_of(files)) if files else Path(plan["data"]).read_text()
    operands = json.loads(Path(plan["operands"]).read_text()) if plan.get("operands") else None
    observation = {"status": "ok", "message": "", "fit": None, "replay": None, **({"dataset": json.loads(data_text)} if files else {})}
    query = json.loads(Path(plan["query"]).read_text()) if plan.get("query") else None
    if route == "portable":
        request = {"schema_version": 1, "dataset": json.loads(data_text)}
        options = {"methods_library": os.environ["N4M_LIBRARY_PATH"]}
        if plan.get("recipe_file"):
            options["definition_yaml"] = plan["recipe_file"]
        else:
            request["definition"] = plan["recipe"]
        observation["fit"] = nirs4all.command("portable-pipeline-run", options, request)
        return observation
    if route == "native-robustness":
        options = dict(plan["recipe"])
        if "callback" in plan["operations"]:
            class Counter:
                calls = 0

                def predict(self, X, sample_ids):
                    self.calls += 1
                    values = np.full(len(X), self.calls, dtype=float)
                    if "reversed" in plan["operations"]:
                        return nirs4all.PredictResult(values, sample_ids=sample_ids[::-1])
                    return values

            model = Counter()
        else:
            model = _native_pipeline.run_pipeline(data_text, options.pop("pipeline"))
        if plan.get("calibration"):
            options["calibration"] = {"data": json.loads(Path(plan["calibration"]).read_text()), "coverages": options.pop("coverages")}
        observation["fit"] = nirs4all.robustness(model, json.loads(Path(plan["query_record"]).read_text()), **options)
        return observation
    if route == "conformal-rows":
        data = json.loads(data_text)
        calibration = nirs4all.calibrate_predictions(**conformal_columns(data["calibration"]), **plan["recipe"])
        observation["fit"] = calibration
        query = conformal_columns(data["query"])
        if "conformal_metrics" in plan["operations"]:
            truth = query.pop("y_true")
            found = nirs4all.predict_calibrated(calibration, query.pop("y_pred"), **query)
            metrics = nirs4all.conformal_metrics(found, truth)
            count = sum(np.sum(np.isneginf(band.lower) & np.isposinf(band.upper)) for band in found.intervals.values())
            observation["replay"] = {"unit_coverage": [m["unit_coverage"] for m in metrics], "unbounded": int(count)}
        else:
            observation["replay"] = nirs4all.apply_calibration(calibration, **query)
        return observation
    if route == "native-conformal":
        options = plan["recipe"]
        model = _native_pipeline.run_pipeline(data_text, options["pipeline"]).export(work / f"{HOST}.n4a")
        archive = work / f"{HOST}.calibrated.n4a"
        calibration = _conformal.calibrate_pipeline(
            model, Path(plan["calibration"]).read_text(), coverages=options["coverages"],
            small_sample_policy=options["small_sample_policy"], archive=archive,
        )
        fit = {"calibration": calibration}
        if "predict" in plan["operations"]:
            fit["prediction"] = nirs4all.command("calibrate", {"archive": archive, "methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:predict"},
                                                 {"dataset": json.loads(Path(plan["query_record"]).read_bytes())})
        if "metrics" in plan["operations"]:
            prediction = fit["prediction"]

            def measure(ids):
                return nirs4all.apply_calibration(archive, prediction["predictions"], prediction["sample_ids"], y_true=query["y"], given_ids=ids)

            fit["metrics"] = measure(query["sample_ids"])
            try:
                measure(query["sample_ids"][::-1])
                fit["reversed_truth_refusal"] = "accepted"
            except Exception as error:  # The expected refusal is part of the observation.
                fit["reversed_truth_refusal"] = str(error)
        observation["fit"] = fit
        return observation
    if route == "native-multimodal":
        options = plan["recipe"]
        model = nirs4all.run_multimodal(json.loads(data_text), options["pipeline"], options["source_policies"])
        observation["fit"] = model.to_dict()
        if "export" in plan["operations"]:
            model = nirs4all.load_model(model.export(work / f"{HOST}.model.json"))
        if "retrain" in plan["operations"]:
            observation["retrain"] = model.retrain(json.loads(Path(plan["retrain_data"]).read_text()), **options.get("retrain", {})).to_dict()
        if "predict" in plan["operations"]:
            observation["replay"] = model.predict(json.loads(Path(plan["query_record"]).read_text()))
        return observation
    if route == "native":
        folds = json.loads(Path(plan["folds"]).read_text())["folds"] if plan.get("folds") else None
        host = _sklearn_host.SklearnHost() if plan["id"].startswith("host.sklearn.") else None
        workspace = work / f"{HOST}.workspace" if "workspace" in plan["operations"] else None
        recipe = plan["recipe"]
        if "preview" in plan["operations"]:
            observation["replay"] = nirs4all.chart("folds", dataset=json.loads(data_text), pipeline=recipe).description
        if plan["id"] == "native.stack.choice":
            from n4m.roles import Ridge

            from nirs4all.hosts import PythonHost
            from nirs4all.operators.models import MetaModel

            branch, choice = recipe["dsl"]
            stacks = [MetaModel(Ridge(**model["model"]["params"]), name=model["name"]) for _, model in choice["_or_"]]
            recipe["dsl"] = PythonHost().recipe([branch, {"merge": "predictions"}, {"model": {"_or_": stacks}}])
        if "stale" in plan["operations"]:
            root = work / f"{HOST}.workspace"
            opened = nirs4all.create_workspace(root)
            nirs4all.open_workspace(root).save_recipe("a", recipe)
            nirs4all.workspace(opened, "remove_recipe", recipe_id="a")
        if plan.get("recipe_file"):
            result = nirs4all.run(
                Path(plan["recipe_file"]), nirs4all_io.dataset(json.loads(data_text)).multimodal,
                workspace_path=workspace, save_artifacts=workspace is not None, save_charts=False, verbose=0,
            )
            model = result.pipeline
        elif "datasets" in recipe:
            data = _dataset.dataset(json.loads(data_text))
            if "models" in plan["operations"]:
                batches = [{"dataset": data.to_dict()}] * recipe["datasets"]
                result = nirs4all.RunResult(_native_pipeline.run_pipelines(batches, recipe["pipeline"], options=recipe["run"]))
                observation["replay"] = {"keys": list(result.models), "test_missing": bool(np.isnan(result.best_score)),
                                         "cv": result.cv_best_score, "diagram": _charts.chart("pipeline_diagram", result, recipe["chart_dataset"])}
            else:
                result = nirs4all.run(recipe["pipeline"], [data.multimodal] * recipe["datasets"], save_artifacts=False, **recipe["run"])
            if "winner" in plan["operations"]:
                saved = nirs4all.export(result, work / "python.winner.json")
                return {**observation, "fit": {"runs": [nirs4all.load_model(saved).to_dict()]}}
            return {**observation, "fit": {"runs": [run.to_dict() for run in getattr(result, "pipelines", result)]}}
        else:
            model = _native_pipeline.run_pipeline(data_text, recipe, operands=operands, folds=folds, host=host, workspace=workspace)
        if "second_names" in plan["operations"]:
            nirs4all.transform(model, json.loads(data_text), sample_ids=["extra"])
        if "replacement" in plan["operations"]:
            nirs4all.retrain(model, _dataset.dataset(json.loads(data_text)).multimodal, new_model=recipe["dsl"][0])
        if "experiment" in plan["operations"]:
            directory = work / f"{HOST}.experiment"
            nirs4all.RunResult(model).save(directory)
            model = nirs4all.load_model(directory)
        if "renamed" in plan["operations"]:
            file = model.export(work / "python.model.n4a")
            model = nirs4all.load_model(file.rename(work / "python.model.json"))
        if "extra_field" in plan["operations"]:
            request = {"model": model.to_dict(), "dataset": json.loads(data_text), "extra": True}
            nirs4all.command("retrain", {"methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:again"}, request)
        if "changed_model" in plan["operations"]:
            directory = work / f"{HOST}.experiment"
            nirs4all.RunResult(model).save(directory)
            (directory / "model.n4a").write_bytes(b"changed")
            nirs4all.open_experiment(directory)
        if workspace is not None:
            nirs4all.workspace(workspace, "save_recipe", recipe_id="shared", pipeline=plan["recipe"])
            return {**observation, "fit": model.outcome, "replay": {folder.stem: read_workspace(folder) for folder in work.glob("*.workspace")}}
    elif route == "native-stack":
        model = _native_pipeline.run_pipeline(data_text, stack=plan["recipe"])
    else:
        raise ValueError(f"unknown route {route}")
    observation["fit"] = model.outcome
    if "write" in plan["operations"]:
        model.export(work / f"{HOST}.n4a")
    if "export" in plan["operations"]:
        archive = work / f"{HOST}.model.json"
        model.export(archive)
        model = _native_pipeline.NativePipeline.load(archive)
    if "retrain" in plan["operations"]:
        retrain_data = json.loads(Path(plan["retrain_data"]).read_text())
        options = {"operands": operands} if operands is not None else {}
        if plan.get("folds"):
            options["folds"] = folds
        observation["retrain"] = model.retrain(retrain_data, **options).outcome
    if "predict" in plan["operations"] and plan.get("query_record"):
        observation["replay"] = model.predict(dataset=Path(plan["query_record"]).read_text())
    elif "predict" in plan["operations"]:
        observation["replay"] = model.predict(query["x"], sample_ids=query["sample_ids"], metadata=query.get("metadata"))
    return observation


def read_workspace(folder: Path) -> dict:
    """What a workspace holds, whichever language wrote it: its catalog, its run and its recipe."""

    def ask(operation: str, **fields):
        return nirs4all.workspace(folder, operation, read_only=True, **fields)

    catalog = ask("list")
    results = ask("query", run_id=catalog["runs"][0]["run_id"])
    return {"catalog": catalog, "results": results, "recipe": ask("read_recipe", recipe_id="shared")}


def main() -> int:
    output = Path(sys.argv[1]).resolve()
    for path in sorted(output.glob("*/plan.json")):
        plan, work = json.loads(path.read_text()), path.parent
        try:
            observation = observe(plan, work)
        except Exception as error:  # A public API refusal is an observation.
            observation = {"status": "refused", "message": str(error), "fit": None, "replay": None}
        observation = {
            "schema": "nirs4all.test-observation.v0",
            "scenario": plan["id"],
            "host": HOST,
            "versions": {"nirs4all": nirs4all.__version__, "nirs4all_core": nirs4all_core.__version__},
            **observation,
        }
        (work / f"{HOST}.observation.json").write_text(json.dumps(observation))
    return 0


if __name__ == "__main__":
    sys.exit(main())
