"""What the results of nirs4all need of this package: its hosts, its library of Methods, and how it reads data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nirs4all_core._charts import described
from nirs4all_core._frame import NewRows
from nirs4all_core._sdk import Sdk

if TYPE_CHECKING:
    from nirs4all_core._models import Model

    from .hosts import PythonHost


class _LateHost:
    """The operators of Python. Their libraries load at the first use: the list of the runs of a workspace needs none."""

    language = "python"

    @cached_property
    def _host(self) -> PythonHost:
        from .hosts import PythonHost

        return PythonHost()

    def recipe(self, value: Any) -> Any:
        return self._host.recipe(value)

    def reference(self, operator: Any, role: str | None = None) -> str | dict[str, Any]:
        return self._host.reference(operator, role)

    def worker(self) -> Any:
        return self._host.worker()

    def __call__(self, fields: str, x: Any, y: Any, state: bytes | None) -> tuple[str, bytes | None]:
        return self._host(fields, x, y, state)


class PythonSdk(Sdk):
    """The operators of every Python library that nirs4all runs, and all its kinds of datasets."""

    def __init__(self) -> None:
        super().__init__(_LateHost())

    def rows(self, data: Any, sample_ids: Any = None) -> dict[str, Any]:
        """New rows, as the fields of a request."""
        import numpy as np
        import pandas as pd

        from .api.core_run import dataset_of
        from .data.dataset import real_array

        if sample_ids is not None:
            sample_ids = [str(name) for name in sample_ids]
            if isinstance(data, tuple) and len(data) == 2:
                data = {"X": data[0], "y": data[1]}
            elif isinstance(data, (np.ndarray, pd.DataFrame, list, tuple)):
                data = {"X": data}
            if isinstance(data, Mapping) and "X" in data and data.get("sample_ids") is None:
                data, sample_ids = {**data, "sample_ids": sample_ids}, None
        if isinstance(data, np.ndarray):
            return {"x": NewRows(np.atleast_2d(real_array(data)))}
        rows = {"dataset": dataset_of(data)}
        return rows if sample_ids is None else {**rows, "sample_ids": sample_ids}

    def training(self, data: Any) -> dict[str, Any]:
        """A dataset to train with, and the operands that the user gave with it."""
        from .api.core_run import item_of

        return item_of(data)

    def drawn(self, description: dict[str, Any], file: str | Path | None) -> Any:
        """A `Chart`, which is also saved in `file`."""
        from nirs4all.visualization.core_charts import Chart

        chart = Chart(described(description, self.hosts))
        if file is not None:
            chart.save(file)
        return chart

    def explain(self, model: Model, data: Any, **options: Any) -> Any:
        """What `nirs4all.explain` gives."""
        from .api.explain import explain

        return explain(model, data, **options)

    def calibrate(self, model: Model, data: Any, **options: Any) -> dict[str, Any]:
        """What `nirs4all.calibrate` gives."""
        from .api.calibrate import calibrate

        return calibrate(model, data, **options)

    def robustness(self, model: Model, data: Any, scenarios: Sequence[Mapping[str, Any]], **options: Any) -> dict[str, Any]:
        """What `nirs4all.robustness` gives."""
        from .api.robustness import robustness

        return robustness(model, data, scenarios, **options)
