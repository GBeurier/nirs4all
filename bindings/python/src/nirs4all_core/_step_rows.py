"""New rows after the fitted steps of a model. Core gives the values, the names and the wavelengths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StepRows:
    """The rows that one step gives, or that one model reads.

    ``values`` has one row for each of ``sample_ids``. ``sources`` describes its columns, which stand side by side:
    each one has its ``name``, its number of ``columns``, their ``feature_names``, and the ``unit`` and the
    ``coordinates`` of a spectrum. A step that makes other columns, such as the scores of a PCA, has none of these.
    """

    node: str
    #: The name of the step or of the model.
    name: str | None
    branch: str | None
    sample_ids: list[str]
    values: Any
    sources: list[dict[str, Any]]

    def source(self, name: str) -> Any:
        """The columns of one source."""
        start = 0
        for source in self.sources:
            if source["name"] == name:
                return self.values[:, start : start + source["columns"]]
            start += source["columns"]
        raise KeyError(f"these rows have no source `{name}`: they have {', '.join(str(source['name']) for source in self.sources)}")

    def to_dataframe(self) -> Any:
        """A pandas table with one line for each sample. A column has its name, else its wavelength, else its place."""
        import pandas as pd

        labels: list[Any] = []
        for source in self.sources:
            names = source["feature_names"] or [None] * source["columns"]
            places = source["coordinates"] or [None] * source["columns"]
            own = [name if name is not None else place if place is not None else at for at, (name, place) in enumerate(zip(names, places, strict=True))]
            labels += own if len(self.sources) == 1 else [f"{source['name']}:{label}" for label in own]
        return pd.DataFrame(self.values, index=self.sample_ids, columns=labels)


def step_rows(answer: Mapping[str, Any]) -> list[StepRows]:
    """The tables of an answer of `pipeline-transform`."""
    import numpy as np

    fields = ("node", "name", "branch", "sample_ids", "sources")
    return [StepRows(values=np.asarray(table["values"], dtype=float), **{name: table[name] for name in fields}) for table in answer["tables"]]
