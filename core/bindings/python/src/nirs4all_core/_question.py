"""One question to the results of runs. Core selects, scores, averages and ranks."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from ._frame import Answer, read_frame, shown

if TYPE_CHECKING:
    from ._native import ResultsHandle
    from ._sdk import Sdk


def given(**fields: Any) -> dict[str, Any]:
    """The fields that the user gave: Core has the value of the others."""
    return {name: value for name, value in fields.items() if value is not None}


@dataclass(frozen=True)
class Question:
    """Results, the operations that select models there, and the rows to read when the question is about predictions."""

    handle: ResultsHandle
    sdk: Sdk
    select: tuple[Mapping[str, Any], ...] = ()
    predictions: Mapping[str, Any] | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self  # The results behind the handle never change.

    def then(self, op: str, **fields: Any) -> Self:
        """The same question after one more operation."""
        return replace(self, select=(*self.select, {"op": op, **fields}))

    def ask(self, what: str, **fields: Any) -> Answer:
        """The answer of Core. A refusal is a `ValueError` with its text."""
        question: dict[str, Any] = {"select": self.select, "ask": {"what": what, **given(**fields)}}
        if self.predictions is not None:
            question["predictions"] = self.predictions
        return read_frame(self.sdk.question(self.handle.ask, question))

    def table(self, what: str, **fields: Any) -> Any:
        """The table of the answer."""
        return shown(self.ask(what, **fields).tables[0])

    def score(self, score: Any, partition: str | None = None) -> float:
        """One score by its name, or by a metric of the user, whose error is raised. NaN with a warning when there is no score."""
        named = score is None or isinstance(score, str)
        metric = score if named or isinstance(score, Mapping) else self.sdk.reference(score, "metric")
        record = self.ask("score", **({"score": score} if named else {"metric": metric}), partition=partition).record
        if record["value"] is None:
            warnings.warn(f"There is no score `{record['score']}`: {record['reason']}", UserWarning, stacklevel=3)
            return math.nan
        return float(record["value"])

    def chart(self, name: str, file: str | Path | None, options: dict[str, Any]) -> Any:
        """A chart, which is also written in `file`."""
        if callable(renderer := options.get("renderer")):
            options = {**options, "renderer": self.sdk.reference(renderer, "chart_renderer")}
        answer = self.ask("chart", name=name, options=options)
        if answer.text:
            warnings.warn(answer.text, UserWarning, stacklevel=3)
        return self.sdk.drawn(answer.record, file)

    def save(self, path: str | Path, content: Mapping[str, Any], **fields: Any) -> Path:
        """Write the table of another question in the format of the suffix."""
        path = Path(path)
        path.write_bytes(self.ask("save", content=content, format=path.suffix[1:].lower(), **fields).files[0])
        return path

    def text(self) -> str:
        """What a person reads first."""
        return self.ask("text").text or ""
