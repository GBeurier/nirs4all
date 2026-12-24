"""Write the saved files of the installed release, once, with what they must give.

    python generate.py <output-dir> [<Python launcher>]

Run it with the published packages of a release, `N4M_LIBRARY_PATH` and
`NIRS4ALL_CORE_CLI` set, and commit `<output-dir>` as `archives/<version>/`.
Never rewrite that folder: later versions read it as it is. Each kind of content
appears once. The recipes and the data come from `../scenarios` and
`../batteries`. The recorded values are the answers of the release itself: the
Python launcher (default: `tests/conformance/run_scenarios.py` of the nirs4all
checkout next to nirs4all-core) reads the files back, and the answers must agree
with the fitted models. A Python-host archive and the workspace keep the date
and the run identifier that the SDK gives them; everything else is fixed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import check
import nirs4all_core as core
import numpy as np
import yaml

import nirs4all
from nirs4all.pipeline.config.component_serialization import deserialize_component
from nirs4all.workspace.store import WorkspaceStore

PACK = Path(__file__).resolve().parents[1]
LAUNCHER = PACK.parents[1] / "nirs4all" / "tests" / "conformance" / "run_scenarios.py"
QUIET = {"verbose": 0, "save_charts": False, "plots_visible": False}
SEED = 17
ATOL = 1e-10  # the replay tolerance of the native scenarios
HOST_ATOL = 1e-4  # float32 values up to about 150: the relative 1e-6 of the archive tests of the Python SDK


def scenario(name: str) -> tuple[dict, dict]:
    """The recipe and the training data of a shared scenario."""
    document = yaml.safe_load((PACK / "scenarios" / f"{name}.yaml").read_text())
    return document["recipe"], load(document["data"])


def load(name: str) -> dict:
    folder = "batteries/fixtures" if name.startswith(("classification", "regression")) else "scenarios"
    return json.loads((PACK / folder / name).read_text())


def squared(record: dict) -> dict:
    """The same record with squared labels, so that a retrained model differs from the saved one."""
    def square(value):
        return [square(item) for item in value] if isinstance(value, list) else None if value is None else value * value

    dataset = record["dataset"]
    return record | {"dataset": dataset | {"y": dataset["y"] | {"values": square(dataset["y"]["values"])}}}


class Writer:
    def __init__(self, folder: Path):
        self.folder, self.cases = folder, []
        folder.mkdir(parents=True)

    def path(self, name: str) -> Path:
        return self.folder / name

    def case(self, name: str, kind: str, file: str, covers: list[str], *, fitted=None, query=None, data=None, atol=ATOL, retrain_atol=None, **more):
        """Declare one case; `fitted` holds predictions of the model before it was saved."""
        case = {"name": name, "kind": kind, "covers": covers, "file": file}
        for key, value in (("query", query), ("data", data)):
            if isinstance(value, dict):
                case[key] = f"{name}.{key}.json"
                self.path(case[key]).write_text(json.dumps(value))
            elif value:
                case[key] = value
        case |= more | {"open": {"atol": atol}}
        if query is not None:
            case["predict"] = {"atol": atol}
        if data is not None:
            case["retrain"] = {"atol": retrain_atol or atol}
        self.cases.append((case, fitted))


def native(out: Writer) -> None:
    """Files that the native owners write and every language reads."""
    recipe, data = scenario("portable.core.snv_pls")
    text = json.dumps(recipe).encode()
    digest = hashlib.sha256(text).hexdigest()
    artifact = {
        "id": "recipe", "kind": "recipe", "owner": "nirs4all", "requirements": None,
        "content_type": {"id": "nirs4all.pipeline-steps", "version": 1},
        "identity": {"owner": "nirs4all", "schema": "nirs4all.pipeline-steps", "schema_version": 1, "fingerprint_profile": "sha256.raw.v1", "fingerprint": digest},
        "storage": {"kind": "embedded", "root_member": "recipe.json", "member_paths": ["recipe.json"]},
    }
    manifest = {
        "schema": "nirs4all.n4a.container.v1", "schema_version": 1, "minimum_reader_version": 1, "container_id": "survival:recipe",
        "required_features": [], "physical_profile": "zip-stored.v1", "links": [], "entrypoints": [], "artifacts": [artifact],
        "members": [{"path": "recipe.json", "byte_length": len(text), "sha256": digest}],
    }
    out.path("recipe.n4a").write_bytes(core.write_n4a_container(json.dumps(manifest), [("recipe.json", text)]))
    out.case("recipe", "recipe", "recipe.n4a", ["recipe only"], data=data)

    recipe, _ = scenario("native.registry.snv_pls")
    recipe["candidates"] = [{"n_components": 2}, {"n_components": 3}]
    record = load("data/native_spectra_grouped.json")
    library = Path(os.environ["N4M_LIBRARY_PATH"]).resolve()
    produced = core.produce_n4a_native(
        json.dumps(record).encode(), "spectra", json.dumps(recipe), methods_library_path=str(library),
        methods_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        run_id="run:survival:pls", container_id="survival:pls", embed_training_record=False,
    )
    out.path("pls.n4a").write_bytes(produced["archive_bytes"])
    # The rows to predict are the test rows of the same record.
    out.case("pls", "canonical", "pls.n4a", ["preprocessing and PLS", "declared folds", "groups", "search with several variants"],
             query="pls.data.json", data=squared(record))

    recipe, data = scenario("native.stack.moment_ridge")
    query = load("data/native_dense_14x3.query.json")
    model = core.run_pipeline(data, stack=recipe, run_id="run:survival:stack")
    model.export(out.path("stack.json"))
    out.case("stack", "pipeline", "stack.json", ["stack"], query=query, data=squared(data),
             fitted=model.predict(query["x"], sample_ids=query["sample_ids"]))

    recipe, data = scenario("native.multimodal.ragged")
    query = load("data/ragged_12.query_record.json")
    model = core.run_multimodal(data, recipe["pipeline"], recipe["source_policies"], run_id="run:survival:multimodal")
    model.export(out.path("multimodal.json"))
    out.case("multimodal", "multimodal", "multimodal.json", ["several sources", "several targets", "missing values"],
             query=query, data=squared(data), fitted=model.predict(query))

    classes = load("classification_multiclass.json")
    names = ["dry", "medium", "wet"]
    x, labels = np.asarray(classes["x"]), [names[int(value)] for value in np.unique(classes["labels"], return_inverse=True)[1]]
    rows = {"sample_ids": classes["sample_ids"][:6], "x": classes["x"][:6]}
    steps = ["n4m:preprocessing.scatter.snv", {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 2}}]
    roles = core.N4mRolePipeline.fit_recipe({"pipeline": steps}, x, labels)
    out.path("roles.json").write_text(roles.to_json())
    turned = [names[(names.index(label) + 1) % 3] for label in labels]
    out.case("roles", "roles", "roles.json", ["role envelope with Methods states", "class names"], query=rows,
             data={"sample_ids": classes["sample_ids"], "x": classes["x"], "y": turned}, fitted=rows | {"values": list(roles.predict(np.asarray(rows["x"])))})

    data = load("data/workflow_dense_12x7.json")
    with tempfile.TemporaryDirectory() as folder:
        workflow = core.run(data, components=(1, 2), archive=Path(folder, "model.n4a"), run_id="run:survival:experiment")
        winner = workflow.outcome["training_outcome"]["selected_variant_id"]
        core.save_experiment(Path(folder, "model.n4a.results"), out.path("experiment"), run_id="run:survival:experiment", winner_variant_id=winner)
    out.case("experiment", "experiment", "experiment", ["experiment with its predictions"])


def python(out: Writer) -> None:
    """Models that only the Python SDK runs; the other hosts list them and refuse to run them."""
    import torch

    from nirs4all.operators.models.pytorch.mlp import structural_mlp

    def sk(name: str, **params) -> dict:
        return {"class": f"sklearn.{name}", "params": params}

    def host(name: str, pipeline: list, data: dict, new_y: list, covers: list[str], **more) -> None:
        """Train, export and declare one model; the first rows of the data are the query."""
        parts = {"sources": [np.asarray(part) for part in data["sources"]]} if "sources" in data else {"x": np.asarray(data["x"])}
        x = parts.get("sources", parts.get("x"))
        inputs = {"X": x, "y": np.asarray(data["y"])} | ({"metadata": data["metadata"]} if "metadata" in data else {})
        workspace = out.path("workspace") if name == "workspace" else Path(scratch, name)
        result = nirs4all.run(deserialize_component(pipeline), inputs, workspace_path=workspace, name=name, random_state=SEED, **QUIET)
        final = next(row for row in result.predictions.filter_predictions() if row["id"] == result.best["id"])  # the model that export saves
        positions = [list(final["sample_indices"]).index(i) for i in range(4)]
        ids = [f"row{i}" for i in range(4)]
        query = {"sample_ids": ids} | {key: [part[:4].tolist() for part in value] if key == "sources" else value[:4].tolist() for key, value in parts.items()}
        values = np.ravel(final["y_pred"])[positions].tolist()  # class codes for a classifier
        fitted = {"sample_ids": ids, "values": [names[int(value)] for value in values] if isinstance(new_y[0], str) else values}
        if name == "workspace":
            more["run_id"] = next(iter(result.per_dataset.values()))["run_id"]
        else:
            result.export(out.path(f"{name}.n4a"))
        out.case(name, "workspace" if name == "workspace" else "host", workspace.name if name == "workspace" else f"{name}.n4a", covers,
                 query=query, data=data | {"y": new_y}, fitted=fitted, atol=HOST_ATOL, **more)

    folds, ridge = sk("model_selection.KFold", n_splits=3), sk("linear_model.Ridge")
    multiclass, sources = load("classification_multiclass.json"), load("regression_sources.json")
    names = ["dry", "medium", "wet"]
    ranks = np.unique(multiclass["labels"], return_inverse=True)[1]
    rows = slice(0, 24)
    x, y = np.asarray(sources["x"])[rows], np.ravel(sources["y"])[rows]
    dense, new_y = {"x": x.tolist(), "y": y.tolist()}, (y * y).tolist()
    with tempfile.TemporaryDirectory() as scratch:
        host("python_classes",
             [sk("preprocessing.StandardScaler"), {"split": sk("model_selection.GroupKFold", n_splits=3), "group": "plot"}, sk("linear_model.LogisticRegression", max_iter=500)],
             {"x": multiclass["x"], "y": [names[i] for i in ranks], "metadata": {"plot": multiclass["groups"]}},
             [names[(i + 1) % 3] for i in ranks], ["scikit-learn classifier", "class names", "groups"])
        host("python_sources",
             [folds, {"branch": {"by_source": True, "steps": [sk("preprocessing.StandardScaler"), ridge]}}, {"merge": "mean"}],
             {"sources": [x[:, :6].tolist(), x[:, 6:].tolist()], "y": dense["y"]}, new_y, ["late fusion", "several sources"])
        torch.manual_seed(SEED)
        host("python_torch", [folds, {"model": structural_mlp((x.shape[1],), 4), "train_params": {"epochs": 60, "lr": 0.05}}], dense, new_y,
             ["PyTorch model"], needs=["torch"], retrain_atol=0.05)
    with WorkspaceStore(out.path("workspace")) as store:  # A run whose process died stays "running".
        interrupted = store.begin_run("interrupted", {}, [{"name": "dense"}])
    host("workspace", [folds, {"_or_": [sk("linear_model.Ridge", alpha=alpha) for alpha in (0.1, 10.0)]}], dense, new_y,
         ["workspace with a complete run of two variants and an interrupted run"], interrupted_run_id=interrupted)


def recorded(case: dict, name: str, value: dict) -> dict:
    """What the release answered, in the form that `check.py` compares."""
    expected = case[name]
    if name == "open":
        expected["inventory"] = [item for item in (container(value), models(value), runs(case, value)) if item]
    elif case["kind"] == "recipe":
        expected["inventory"] = [{"variants": [{key: row[key] for key in ("n_components", "rmse", "predictions")} for row in value["variants"]]}]
    if name == "open":
        readers = (check.stored, check.scores) if case["kind"] in ("experiment", "workspace") else (check.scores,)
    else:
        readers = (check.predictions, check.scores)
        value = {"model": value.get("model"), "prediction": value.get("prediction", value)}
    for reader in readers:
        table = reader(value["prediction"] if reader is check.predictions else value)
        if table and case["kind"] != "recipe":
            expected[reader.__name__] = table
    return expected


def container(value: dict) -> dict | None:
    manifest = next((item for item in check.walk(value) if "members" in item and "artifacts" in item), None)
    if manifest is None:
        return None
    keep = {"members": ("path", "byte_length", "sha256"), "artifacts": ("id", "kind", "owner")}
    return {name: [{key: item[key] for key in keys} for item in manifest[name]] for name, keys in keep.items()}


def models(value: dict) -> dict | None:
    """The recipe of a native model, as its file declares it."""
    return {key: value[key] for key in ("schema", "schema_version", "config", "recipe", "n_features") if key in value} if "schema" in value else None


def runs(case: dict, value: dict) -> dict | None:
    return {"name": "interrupted", "run_id": case["interrupted_run_id"], "status": "running", "completed_at": None} if "interrupted" in value else None


def main(output: str, launcher: str = str(LAUNCHER)) -> None:
    out = Writer(Path(output).resolve())
    native(out)
    python(out)
    with tempfile.TemporaryDirectory() as folder:
        for case, _ in out.cases:
            work = Path(folder, case["name"])
            work.mkdir()
            check.plan(out.folder, case | {"id": case["name"]}, work)
        subprocess.run([sys.executable, launcher, folder], check=True)
        for case, fitted in out.cases:
            observation = json.loads(Path(folder, case["name"], "python.observation.json").read_text())
            for name in check.OPERATIONS:
                if name in case:
                    answer = observation["fit"][name]
                    if answer["status"] != "ok":
                        raise SystemExit(f"{case['name']}: {name} refused: {answer['message']}")
                    case[name] = recorded(case, name, answer["value"])
            if fitted is not None:
                lines = check.differences(check.predictions(fitted), case["predict"]["predictions"], case["predict"]["atol"])
                if lines:
                    raise SystemExit(f"{case['name']}: the file and the fitted model differ: {lines[:3]}")
                if not check.differences(case["predict"]["predictions"], case["retrain"]["predictions"], case["retrain"]["atol"]):
                    raise SystemExit(f"{case['name']}: the retrained model predicts like the saved one")
    versions = {name: version(name) for name in ("nirs4all", "nirs4all-core", "nirs4all-methods", "dag-ml", "scikit-learn", "torch")}
    document = {"schema": "nirs4all.saved-files.v1", "written_by": versions, "cases": [case for case, _ in out.cases]}
    (out.folder / "expected.json").write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
    size = sum(path.stat().st_size for path in out.folder.rglob("*") if path.is_file())
    print(f"{len(out.cases)} cases, {size / 1000:.0f} kB in {out.folder}")


if __name__ == "__main__":
    main(*sys.argv[1:])
