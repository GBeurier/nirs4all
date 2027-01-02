"""What the tests read of results, as lists and dictionaries by the names of the rows."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import numpy as np
from nirs4all_core._recipe import as_read


def folds(result: Any) -> list[tuple[list[str], list[str]]]:
    """The names of the rows that each fold learns and predicts."""
    sides: dict[str, tuple[list[str], list[str]]] = {}
    table = result.fold_samples
    names = table["scan_ids"].where(table["scan_ids"].notna(), table["sample_ids"]) if "scan_ids" in table else table["sample_ids"]
    for fold, name, role in zip(table["fold"], names, table["role"], strict=True):
        sides.setdefault(fold, ([], []))[role == "predicted"].append(name)
    return list(sides.values())


def by_name(rows: Any) -> dict[str, Any]:
    """The prediction of each row, by its name. Several targets have a list."""
    names = rows.sample_ids if rows.scan_ids is None else rows.scan_ids
    return dict(zip(names.tolist(), rows.predicted.tolist(), strict=True))


def held_out(model: Any) -> dict[str, Any]:
    """The mean prediction of each row by the folds that do not learn it."""
    return by_name(model.score_on(unit="scan").predictions("cv", "average"))


def everything(result: Any) -> dict[str, Any]:
    """The predictions and the scores of every model of results or of `Models`, the base models of a stack included."""
    found = {}
    for model in getattr(result, "models", result).filter(role=["candidate", "input"]):
        rows = model.score_on(unit="scan").predictions(["cv", "train", "test"])
        found[model.id] = [table.to_dict("list") for table in (rows.table(), model.scores(each="fold"))]
    return found


def fits(result: Any) -> list[dict[str, Any]]:
    """The seed that each fit of an operator of Python received."""
    seeds: list[dict[str, Any]] = result._facts["runs"][0]["random_state"]["fits"]
    return seeds


def _written(text: str) -> Any:
    """The value that a table writes as ``[1, 2]``, ``{a=1, b=[x]}`` or a word."""
    if text[:1] not in ("{", "[") or text[-1:] not in ("}", "]"):
        for read in (int, float) if text[-1:].isdigit() else ():  # `inf` stays a word, which `as_read` reads in its record.
            with suppress(ValueError):
                return read(text)
        return {"true": True, "false": False, "null": None}.get(text, text)
    parts, depth = [""], 0
    for letter in text[1:-1]:
        depth += (letter in "[{") - (letter in "]}")
        if letter == "," and depth == 0:
            parts.append("")
        else:
            parts[-1] += letter
    items = [part.strip() for part in parts if part.strip()]
    if text[0] == "[":
        return [_written(item) for item in items]
    return {name: _written(value) for name, _, value in (item.partition("=") for item in items)}


def trial_params(table: Any, line: dict[str, Any]) -> dict[str, Any]:
    """The parameters of a trial as a model takes them: the table writes lists as texts, and whole numbers beside an empty cell as decimals."""
    found = {}
    for name in table:
        value = line[name]
        if not name.startswith("params.") or value is None or value != value:
            continue
        if isinstance(value, str) and value[:1] in ("{", "["):
            value = as_read(_written(value))
        elif isinstance(value, float) and value.is_integer() and table[name].isna().any():
            value = int(value)
        found[name.removeprefix("params.")] = value
    return found


def searches(result: Any) -> list[dict[str, Any]]:
    """Each search: one for each fold, then that of the final model, or one for the whole run. ``params`` and ``score`` are its best ones."""
    table = result.searches
    found: dict[Any, dict[str, Any]] = {}
    for line in table.to_dict("records"):
        params = trial_params(table, line)
        own = found.setdefault(line["fold"], {**{name: line[name] for name in ("engine", "sampler", "seed", "metric")}, "params": {}, "score": None, "trials": []})
        own["trials"].append({"params": params, **{name: line[name] for name in ("score", "state", "error", "seconds", "model", "steps")}})
        if line["best"]:
            own.update(params=params, score=line["score"])
    return list(found.values())


def numbers(values: Any) -> np.ndarray:
    """Classes that are numbers, as numbers."""
    return np.asarray(values).astype(float)
