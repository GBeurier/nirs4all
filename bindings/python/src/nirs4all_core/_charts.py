"""Charts described and drawn by Core. A host renderer reads the description."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def _record(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return getattr(value, "view", value)


def chart(name: str, result: Any = None, dataset: Any = None, **options: Any) -> dict[str, Any]:
    """Describe a chart of a pipeline result, an experiment or a dataset (`nirs4all.chart.v1`).

    Names: spectra and folds. ``options`` are those of Core's ``ChartOptions``.
    """
    from ._native import chart_json

    request = {"chart": name, "options": options, "result": _record(result), "dataset": _record(dataset)}
    return json.loads(chart_json(json.dumps(request), "description"))


def draw_chart(description: Mapping[str, Any]) -> str:
    """Draw a description as SVG text."""
    from ._native import chart_json

    return chart_json(json.dumps(description), "svg")
