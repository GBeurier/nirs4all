"""Charts described and drawn by Core. A host renderer reads the description."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._run_result import RunResult


def _record(value: Any) -> Any:
    if isinstance(value, RunResult):
        return _record(value.pipeline)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return getattr(value, "view", value)


def chart(name: str, result: Any = None, dataset: Any = None, *,
          methods_library_path: str | Path | None = None, **options: Any) -> dict[str, Any]:
    """Describe a chart of a pipeline result, an experiment or a dataset (`nirs4all.chart.v1`).

    Names: observed_predicted, residuals, top_models, confusion_matrix, score_heatmap,
    score_distribution, spectra, folds and targets. ``options`` are those of Core's
    ``ChartOptions``. Core computes every number; bins, means and quantiles use Methods.
    """
    from ._native import chart_json

    request = {"chart": name, "options": options, "result": _record(result), "dataset": _record(dataset)}
    library = methods_library_path or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    return json.loads(chart_json(json.dumps(request), "description", library and str(library)))


def draw_chart(description: Mapping[str, Any]) -> str:
    """Draw a description as SVG text."""
    from ._native import chart_json

    return chart_json(json.dumps(description), "svg")
