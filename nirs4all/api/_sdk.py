"""What the results of nirs4all need of this package: its hosts, its library of Methods, and how it reads data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core._charts import described
from nirs4all_core._models import Model
from nirs4all_core._sdk import Sdk

from nirs4all.data.dataset import real_array
from nirs4all.hosts import PythonHost

from .core_run import item_of, methods_library


class PythonSdk(Sdk):
    """The operators of every Python library that nirs4all runs, and all its kinds of datasets."""

    def __init__(self) -> None:
        super().__init__(PythonHost(), methods_library())

    def rows(self, data: Any, sample_ids: Any = None) -> dict[str, Any]:
        """New rows, as the fields of a request."""
        if sample_ids is not None:
            sample_ids = [str(name) for name in sample_ids]
            if isinstance(data, tuple) and len(data) == 2:
                data = {"X": data[0], "y": data[1]}
            elif isinstance(data, (np.ndarray, pd.DataFrame, list, tuple)):
                data = {"X": data}
            if isinstance(data, Mapping) and "X" in data and data.get("sample_ids") is None:
                data, sample_ids = {**data, "sample_ids": sample_ids}, None
        if isinstance(data, np.ndarray):
            return {"x": np.atleast_2d(real_array(data))}
        record = dict(data) if isinstance(data, Mapping) and "schema" in data else item_of(data)["dataset"]
        return {"dataset": record} if sample_ids is None else {"dataset": record, "sample_ids": sample_ids}

    def training(self, data: Any) -> dict[str, Any]:
        """A dataset to train with, and the folds and the aggregation that it declares."""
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
        from .explain import explain

        return explain(model, data, **options)

    def calibrate(self, model: Model, data: Any, **options: Any) -> dict[str, Any]:
        """What `nirs4all.calibrate` gives."""
        from .calibrate import calibrate

        return calibrate(model, data, **options)

    def robustness(self, model: Model, data: Any, scenarios: Sequence[Mapping[str, Any]], **options: Any) -> dict[str, Any]:
        """What `nirs4all.robustness` gives."""
        from .robustness import robustness

        return robustness(model, data, scenarios, **options)
