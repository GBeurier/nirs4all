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
import nirs4all_io
from nirs4all_core import _n4m_roles, _native_pipeline
import numpy as np
import yaml

import nirs4all
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

PACK = Path(__file__).resolve().parents[1]
LAUNCHER = Path(os.getenv("NIRS4ALL_SDK_SOURCE", PACK.parents[1] / "nirs4all")) / "tests" / "conformance" / "run_scenarios.py"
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
    model = _native_pipeline.run_pipeline(data, stack=recipe, run_id="run:survival:stack")
    model.export(out.path("stack.json"))
    out.case("stack", "pipeline", "stack.json", ["stack"], query=query, data=squared(data),
             fitted=model.predict(query["x"], sample_ids=query["sample_ids"]))

    recipe, data = scenario("native.multimodal.ragged")
    query = load("data/ragged_12.query_record.json")
    model = nirs4all.run_multimodal(data, recipe["pipeline"], recipe["source_policies"], run_id="run:survival:multimodal")
    model.export(out.path("multimodal.json"))
    out.case("multimodal", "multimodal", "multimodal.json", ["several sources", "several targets", "missing values"],
             query=query, data=squared(data), fitted=model.predict(query))

    classes = load("classification_multiclass.json")
    names = ["dry", "medium", "wet"]
    x, labels = np.asarray(classes["x"]), [names[int(value)] for value in np.unique(classes["labels"], return_inverse=True)[1]]
    rows = {"sample_ids": classes["sample_ids"][:6], "x": classes["x"][:6]}
    steps = ["n4m:preprocessing.scatter.snv", {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 2}}]
    roles = _n4m_roles.N4mRolePipeline.fit_recipe({"pipeline": steps}, x, labels)
    out.path("roles.json").write_text(roles.to_json())
    turned = [names[(names.index(label) + 1) % 3] for label in labels]
    out.case("roles", "roles", "roles.json", ["role envelope with Methods states", "class names"], query=rows,
             data={"sample_ids": classes["sample_ids"], "x": classes["x"], "y": turned}, fitted=rows | {"values": list(roles.predict(np.asarray(rows["x"])))})

    recipe, data = scenario("native.conformal.split_ordered")
    model = _native_pipeline.run_pipeline(data, recipe["pipeline"], run_id="run:survival:experiment")
    nirs4all.RunResult(model).save(out.path("experiment"))
    out.case("experiment", "experiment", "experiment", ["experiment with its predictions"])


def host(out, name, pipeline, data, new_y, covers, **more):
    """Keep predictions made before export, with the same rows the reader will see."""
    if "sources" in data:
        sources = {f"source_{i}": np.asarray(x) for i, x in enumerate(data["sources"])}
    else:
        sources = {"spectra": np.asarray(data["x"])}
    ids = [f"row{i}" for i in range(len(data["y"]))]
    task = "classification" if isinstance(new_y[0], str) else "regression"
    options = dict(sample_ids=ids, task_type=task, metadata=data.get("metadata"))
    train = nirs4all_io.dataset(sources, y=np.asarray(data["y"]), **options)
    query = nirs4all_io.dataset({key: x[:4] for key, x in sources.items()}, sample_ids=ids[:4])
    result = nirs4all.run(pipeline, train.multimodal, save_artifacts=False, random_state=SEED, **QUIET)
    predicted = nirs4all.predict(result, query.multimodal)
    fitted = {"sample_ids": predicted.sample_ids, "values": np.ravel(predicted.y_pred).tolist()}
    result.export(out.path(f"{name}.n4a"))
    out.case(name, "host", f"{name}.n4a", covers, query=query.to_dict(),
             data=nirs4all_io.dataset(sources, y=np.asarray(new_y), **options).to_dict(), fitted=fitted, atol=HOST_ATOL, **more)


def classifier(out: Writer) -> None:
    data = load("classification_multiclass.json")
    names = ["dry", "medium", "wet"]
    ranks = np.unique(data["labels"], return_inverse=True)[1]
    host(out, "python_classes",
         [StandardScaler(), {"split": GroupKFold(3), "group": "plot"}, LogisticRegression(max_iter=500)],
         {"x": data["x"], "y": [names[i] for i in ranks], "metadata": {"plot": data["groups"]}},
         [names[(i + 1) % 3] for i in ranks], ["scikit-learn classifier", "class names", "groups"])


def python(out: Writer) -> None:
    import torch

    classifier(out)
    sources = load("regression_sources.json")
    x, y = np.asarray(sources["x"])[:24], np.ravel(sources["y"])[:24]
    dense, new_y = {"x": x.tolist(), "y": y.tolist()}, (y * y).tolist()
    host(out, "python_sources",
         [KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler(), Ridge()]}}, {"merge": "mean"}],
         {"sources": [x[:, :6].tolist(), x[:, 6:].tolist()], "y": dense["y"]}, new_y, ["late fusion", "several sources"])
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    host(out, "python_torch", [KFold(3), {"model": model, "train_params": {"epochs": 60, "lr": 0.05}}], dense, new_y,
         ["PyTorch model"], needs=["torch"], retrain_atol=0.05)
    recipe, data = scenario("native.workspace.shared")
    folder = out.path("workspace")
    model = _native_pipeline.run_pipeline(data, recipe, workspace=folder)
    nirs4all.workspace(folder, "save_recipe", recipe_id="shared", pipeline=recipe)
    query = load("data/native_spectra_40x28.query.json")
    out.case("workspace", "workspace", "workspace", ["workspace with two variants and a saved recipe"],
             run_id=model.outcome["run_id"], query=query, fitted=model.predict(query["x"], sample_ids=query["sample_ids"]))


def recorded(case: dict, name: str, value: dict) -> dict:
    """What the release answered, in the form that `check.py` compares."""
    expected = case[name]
    if name == "open":
        expected["inventory"] = [item for item in (container(value), models(value)) if item]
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


def main(output: str, launcher: str = str(LAUNCHER)) -> None:
    out = Writer(Path(output).resolve())
    native(out)
    python(out)
    with tempfile.TemporaryDirectory() as folder:
        for case, _ in out.cases:
            work = Path(folder, case["name"])
            work.mkdir()
            check.plan(out.folder, case | {"id": case["name"]}, work)
        ids = [case["name"] for case, _ in out.cases]
        subprocess.run([sys.executable, launcher, folder, *ids], check=True)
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
                if "retrain" in case and not check.differences(case["predict"]["predictions"], case["retrain"]["predictions"], case["retrain"]["atol"]):
                    raise SystemExit(f"{case['name']}: the retrained model predicts like the saved one")
    versions = {name: version(name) for name in ("nirs4all", "nirs4all-core", "nirs4all-methods", "dag-ml", "scikit-learn", "torch")}
    document = {"schema": "nirs4all.saved-files.v1", "written_by": versions, "cases": [case for case, _ in out.cases]}
    (out.folder / "expected.json").write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
    size = sum(path.stat().st_size for path in out.folder.rglob("*") if path.is_file())
    print(f"{len(out.cases)} cases, {size / 1000:.0f} kB in {out.folder}")


if __name__ == "__main__":
    main(*sys.argv[1:])
