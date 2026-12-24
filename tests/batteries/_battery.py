"""Read the shared node declaration, and run one case directly and in a pipeline.

The declaration (``pack/``) is a byte copy of the ecosystem node battery pack.
Its README defines the rule, the pipelines and the reference composition.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import PredefinedSplit

PACK = Path(os.environ.get("NIRS4ALL_NODE_BATTERY", Path(__file__).parent / "pack"))


@cache
def declaration() -> dict[str, Any]:
    return json.loads((PACK / "nodes.v0.json").read_text(encoding="utf-8"))


@cache
def host() -> dict[str, Any]:
    return json.loads((PACK / "hosts" / "python.json").read_text(encoding="utf-8"))


@cache
def nodes() -> dict[str, dict[str, Any]]:
    return {node["id"]: node for node in declaration()["nodes"]}


def cases(role: str) -> list[dict[str, Any]]:
    return [{**case, "node": node["id"]} for node in declaration()["nodes"] for case in node["cases"] if case["role"] == role]


@dataclass
class Fixture:
    """Arrays of one shared fixture. Rows are the 60 fixture rows in file order."""

    raw: dict[str, Any]
    x: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)
    train: np.ndarray = field(init=False)
    test: np.ndarray = field(init=False)
    fold: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        partition = np.asarray(self.raw["partition"])
        self.x = np.asarray(self.raw["x"], dtype=np.float64)
        self.y = np.asarray(self.raw["labels"] if "labels" in self.raw else self.raw["y"])
        self.train = np.flatnonzero(partition == "train")
        self.test = np.flatnonzero(partition == "test")
        self.fold = np.asarray([self.raw["fold"][i] for i in self.train])

    @property
    def ids(self) -> list[str]:
        return self.raw["sample_ids"]

    def folds(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(training rows, validation rows) of each declared fold."""
        return [(self.train[self.fold != k], self.train[self.fold == k]) for k in range(int(self.fold.max()) + 1)]


@cache
def fixture(name: str) -> Fixture:
    return Fixture(json.loads((PACK / "fixtures" / f"{name}.json").read_text(encoding="utf-8")))


# Direct calls -------------------------------------------------------------


def explicit_parameters(node_id: str, given: dict[str, Any]) -> dict[str, Any]:
    """Every declared default, passed explicitly, plus the values of the case.

    A preset chooses the other values itself, so nothing is added to it.
    """
    if "preset" in given:
        return dict(given)
    declared = {p["name"]: p for p in nodes()[node_id]["parameters"]}
    values = {name: p["default"] for name, p in declared.items() if p["default"] is not None} | given
    return {
        name: value
        for name, value in values.items()
        if (condition := declared[name].get("active_when")) is None or values.get(condition["parameter"]) in condition["values"]
    }


def methods_node(node_id: str, given: dict[str, Any]) -> Any:
    """The Methods binding object with all its defaults explicit."""
    from n4m import roles

    return roles.method_class(node_id)(**explicit_parameters(node_id, given))


def fit_inputs(case: dict[str, Any], data: Fixture, rows: np.ndarray) -> dict[str, Any]:
    """The declared Methods fit inputs of the case for these rows, without the target."""
    values: dict[str, Any] = {}
    for name in case["inputs"]:
        if name in ("sample_weight", "groups"):
            values[name] = np.asarray(data.raw[name])[rows]
        elif name == "blocks":
            values[name] = data.raw["blocks"]
        elif name == "feature_groups":
            values[name] = feature_groups(data)
        elif name == "axis":
            values[name] = data.raw["axis"]["values"]
        elif name == "target_domain":
            values["X_target"] = np.asarray(data.raw["x_target"])[rows]
    return values


def feature_groups(data: Fixture) -> list[int]:
    return np.repeat(np.arange(len(data.raw["blocks"])), data.raw["blocks"]).tolist()


def downstream() -> Any:
    model = declaration()["downstream"]["regression"]
    return methods_node(model["method_id"], model["parameters"])


def draws_per_row(case: dict[str, Any]) -> bool:
    """Whether the SDK gives such an augmenter one row at a time.

    Methods varies the draw between rows itself when the node has a
    ``variation_scope``. Otherwise the SDK calls it once per row: row ``i``
    with seed ``i``. The step value ``"batch"`` asks for one call instead.
    Mixing methods (input ``y``) combine rows, so they need them together.
    """
    parameters = {p["name"] for p in nodes()[case["node"]]["parameters"]}
    return "variation_scope" not in parameters and "y" not in case["inputs"] and case.get("scope") != "batch"


def draws_in_folds(case: dict[str, Any]) -> bool:
    """Whether the children come from the training rows of each fold: in one call this node uses the range of all its rows."""
    return case["node"] == "augmentation.splines.spline_y_perturbations" and case.get("scope") == "batch"


def augmented_rows(case: dict[str, Any], data: Fixture, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One augmented child for each of ``rows``.

    The SDK stores spectra as float32, so a child has that precision.
    """
    x, y, operands = data.x[rows], data.y[rows], fit_inputs(case, data, rows)
    if draws_per_row(case):
        children = np.vstack([methods_node(case["node"], {**case["parameters"], "seed": i}).augment(x[i : i + 1], **operands) for i in range(len(x))])
    elif "y" in case["inputs"]:
        children, y = methods_node(case["node"], case["parameters"]).augment(x, y, **operands)
    else:
        children = methods_node(case["node"], case["parameters"]).augment(x, **operands)
    return children.astype(np.float32).astype(np.float64), y


def direct_predict(case: dict[str, Any], data: Fixture, fit: np.ndarray, query: np.ndarray, *, output: str = "predict", node: Any = None) -> np.ndarray:
    """Fit on ``fit`` rows only with direct calls, then predict ``query`` rows."""
    x, y = data.x, data.y
    if case["role"] == "splitter":
        return downstream().fit(x[fit], y[fit]).predict(x[query])
    if case["role"] == "augmenter":
        drawn = fit if draws_in_folds(case) else data.train  # drawn once before the folds, except draws_in_folds
        new_x, new_y = augmented_rows(case, data, drawn)
        children = np.searchsorted(drawn, fit)
        return downstream().fit(np.vstack([x[fit], new_x[children]]), np.concatenate([y[fit], new_y[children]])).predict(x[query])
    node = methods_node(case["node"], case["parameters"]) if node is None else node
    given = y[fit] if {"y", "labels"} & set(case["inputs"]) else None
    node.fit(x[fit], given, **fit_inputs(case, data, fit))
    if case["role"] == "filter":
        keep = fit[node.get_mask(x[fit], given)]
        return downstream().fit(x[keep], y[keep]).predict(x[query])
    if "transform" in case["compare"]:
        return downstream().fit(node.transform(x[fit]), y[fit]).predict(node.transform(x[query]))
    return getattr(node, output)(x[query])


def direct_folds(case: dict[str, Any], data: Fixture) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds as rows of the fixture: declared, or drawn by the splitter node."""
    if case["role"] != "splitter":
        return data.folds()
    rows = data.train
    given = data.y[rows] if "y" in case["inputs"] else None
    split = methods_node(case["node"], case["parameters"]).split(data.x[rows], given, **fit_inputs(case, data, rows))
    return [(rows[train], rows[validation]) for train, validation in split]


@dataclass
class Outcome:
    """Predictions by sample ID: one mapping per fold, then the refit."""

    folds: list[dict[str, Any]]
    held_out: dict[str, Any]


def by_id(data: Fixture, rows: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values)
    assert len(values) == len(rows)
    return {data.ids[row]: value.tolist() if value.size > 1 else value.reshape(-1)[0].item() for row, value in zip(rows, values, strict=True)}


def direct_outcome(case: dict[str, Any], data: Fixture, output: str = "predict") -> Outcome:
    return Outcome(
        folds=[by_id(data, validation, direct_predict(case, data, train, validation, output=output)) for train, validation in direct_folds(case, data)],
        held_out=by_id(data, data.test, direct_predict(case, data, data.train, data.test, output=output)),
    )


# Pipeline -------------------------------------------------------------------


def dataset(case: dict[str, Any], data: Fixture, *, sources: bool = True) -> Any:
    """The fixture as a SpectroDataset: training rows first, as in the file.

    Blocks are separate sources, or one table when ``sources`` is false.
    """
    from nirs4all.data.dataset import SpectroDataset

    stored = SpectroDataset("battery")
    axis = [str(v) for v in data.raw["axis"]["values"]]
    if "blocks" in case["inputs"] and sources:
        edges = np.cumsum([0, *data.raw["blocks"]])
        parts = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        tables = [(data.x[:, s], axis[s]) for s in parts]
    elif "target_domain" in case["inputs"]:
        tables = [(data.x, axis), (np.asarray(data.raw["x_target"]), axis)]
    else:
        tables = [(data.x, axis)]
    for partition, rows in (("train", data.train), ("test", data.test)):
        if len(tables) == 1:
            stored.add_samples(tables[0][0][rows], {"partition": partition}, headers=axis, header_unit="nm")
        else:
            stored.add_samples([x[rows] for x, _ in tables], {"partition": partition}, headers=[h for _, h in tables], header_unit=["nm"] * len(tables))
    stored.add_targets(data.y)
    columns = [name for name in ("groups", "sample_weight") if name in data.raw]
    if columns:
        stored.add_metadata(np.column_stack([np.asarray(data.raw[name]) for name in columns]), columns)
    return stored


def node_token(case: dict[str, Any]) -> dict[str, Any]:
    """The node as a recipe names it. Only the values of the case are given."""
    return {"class": f"n4m:{case['node']}", "params": dict(case["parameters"])}


def pipeline(case: dict[str, Any], data: Fixture, *, sources: bool = True) -> list[Any]:
    model = declaration()["downstream"]["regression"]
    final = {"model": {"class": f"n4m:{model['method_id']}", "params": dict(model["parameters"])}}
    declared = PredefinedSplit(data.fold)
    token = node_token(case)
    operands: dict[str, Any] = {}
    for name in case["inputs"]:
        if name in ("sample_weight", "groups"):
            operands[name] = name
        elif name == "feature_groups":
            operands[name] = feature_groups(data)
        elif name == "target_domain":
            operands["target_source"] = 1
        elif name == "blocks" and not sources:
            operands[name] = data.raw["blocks"]
    extra = {"fit_inputs": operands} if operands else {}
    role = case["role"]
    if role == "splitter":
        return [{"split": token, "group_by": "groups"} if "groups" in case["inputs"] else {"split": token}, final]
    if role == "filter":
        return [{"exclude": token}, declared, final]
    if role == "augmenter":
        step: dict[str, Any] = {"transformers": [token], "count": 1}
        if "scope" in case:
            step["variation_scope"] = case["scope"]
        return [{"sample_augmentation": step}, declared, final]
    if "transform" in case["compare"]:
        return [{"preprocessing": token, **extra}, declared, final]
    if "retains_training_rows" in nodes()[case["node"]]["capabilities"]:
        extra["allow_training_rows_in_artifact"] = True
    return [declared, {"model": token, **extra}]


def survival_recipe(case: dict[str, Any]) -> dict[str, Any]:
    """One survival model as a Core recipe."""
    return {"steps": [{"method_id": case["node"], "role": case["role"], "params": case["parameters"]}], "candidates": [{}]}


def survival_record(data: Fixture) -> dict[str, Any]:
    """The training rows of a (time, event) fixture as a Core dataset record."""
    ids, x, y = [data.ids[row] for row in data.train], data.x[data.train], data.y[data.train]
    source = {
        "name": "spectra", "sample_ids": ids, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
        "feature_names": [f"x{j}" for j in range(x.shape[1])], "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()},
    }
    dataset = {
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "battery", "task_type": "regression",
        "sample_ids": ids, "sources": [source], "target_names": ["time", "event"],
        "y": {"dtype": "float64", "shape": list(y.shape), "values": y.tolist()}, "groups": None,
        "partitions": {"dtype": "<U7", "shape": [len(ids)], "values": ["train"] * len(ids)},
    }
    folds = [f"fold.{data.fold[row]}" for row in range(len(ids))]
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": folds, "dataset": dataset}


def run(steps: list[Any], stored: Any) -> Any:
    """Train in memory: only the exported archive can carry the predictor."""
    import nirs4all

    return nirs4all.run(steps, stored, engine="dag-ml", verbose=0, save_charts=False, save_artifacts=False)


def pipeline_outcome(result: Any, data: Fixture, output: str = "predict") -> Outcome:
    """Validation and held-out predictions, joined by stored sample identity."""
    rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row["fold_id"] not in ("avg", "w_avg")]
    stored = np.concatenate([data.train, data.test])

    def values(row: dict[str, Any]) -> dict[str, Any]:
        indices = np.asarray(row["sample_indices"])
        assert len(set(indices.tolist())) == len(indices), "a sample is predicted twice"
        rows = stored[indices]
        if output == "predict_proba":
            return by_id(data, rows, row["y_proba"])
        if "labels" in data.raw:
            # Stored predictions are class positions in sorted label order.
            classes = np.unique(data.y)
            np.testing.assert_array_equal(classes[np.asarray(row["y_true"], dtype=int)], data.y[rows])
            return by_id(data, rows, classes[np.asarray(row["y_pred"], dtype=int)])
        return by_id(data, rows, row["y_pred"])

    folds = {int(row["fold_id"]): values(row) for row in rows if row["partition"] == "val"}
    (final,) = [row for row in rows if row["fold_id"] == "final" and row["partition"] == "test"]
    return Outcome(folds=[folds[k] for k in sorted(folds)], held_out=values(final))


# Replay ---------------------------------------------------------------------


class ReplayProcess:
    """One process that only loads archives. It never sees training data."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("_replay_process.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=directory,
        )

    def predict(self, archive: Path, x: np.ndarray) -> dict[str, np.ndarray]:
        """``predict``, and for a classifier with probabilities ``predict_proba`` and ``classes``."""
        assert self.process.stdin is not None and self.process.stdout is not None
        inputs, output = self.directory / "inputs.npz", self.directory / "output.npz"
        output.unlink(missing_ok=True)
        np.savez(inputs, x=x)
        self.process.stdin.write(json.dumps({"archive": str(archive), "inputs": str(inputs), "output": str(output)}) + "\n")
        self.process.stdin.flush()
        answer = json.loads(self.process.stdout.readline())
        if answer["status"] != "ok":
            raise RuntimeError(answer["message"])
        with np.load(output, allow_pickle=False) as arrays:
            return dict(arrays)

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        self.process.wait(timeout=60)


def replay_differences(replayed: dict[str, np.ndarray], observed: dict[str, Outcome], data: Fixture) -> list[str]:
    """Differences between a replayed archive and the held-out predictions of its run."""
    messages = [] if replayed.keys() - {"classes"} == observed.keys() else [f"replay returned {sorted(replayed)}"]
    if "classes" in replayed and replayed["classes"].tolist() != np.unique(data.y).tolist():
        messages.append(f"class names {replayed['classes'].tolist()}")
    for output in replayed.keys() & observed.keys():
        messages += [f"{output}: {text}" for text in differences(by_id(data, data.test, replayed[output]), observed[output].held_out)]
    return messages


# Comparison -----------------------------------------------------------------


def outcome_differences(actual: Outcome, expected: Outcome, tolerance: dict[str, Any] | None = None) -> list[str]:
    """Differences of every fold and of the refit."""
    messages = [] if len(actual.folds) == len(expected.folds) else [f"{len(actual.folds)} folds, expected {len(expected.folds)}"]
    for k, (ours, theirs) in enumerate(zip(actual.folds, expected.folds, strict=False)):
        messages += [f"fold {k}: {text}" for text in differences(ours, theirs, tolerance)]
    return messages + [f"refit: {text}" for text in differences(actual.held_out, expected.held_out, tolerance)]


def differences(actual: dict[str, Any], expected: dict[str, Any], tolerance: dict[str, Any] | None = None) -> list[str]:
    """Messages for each sample ID that is missing, extra or not equal."""
    messages = [f"missing {key}" for key in expected.keys() - actual.keys()] + [f"unexpected {key}" for key in actual.keys() - expected.keys()]
    for key in expected.keys() & actual.keys():
        if tolerance is None or isinstance(expected[key], str):
            same = actual[key] == expected[key]
        else:
            same = np.allclose(actual[key], expected[key], rtol=tolerance["rtol"], atol=tolerance["atol"])
        if not same:
            messages.append(f"{key}: {actual[key]!r} != {expected[key]!r}")
    return sorted(messages)
