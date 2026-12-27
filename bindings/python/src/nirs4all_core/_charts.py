"""Charts described and drawn by Core. A host renderer reads the description."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._native_pipeline import NativePipeline
from ._run_result import RunResult


def _record(value: Any) -> Any:
    if isinstance(value, RunResult):
        best = value.pipeline
        others = [run for run in value.pipelines if run is not best]
        return [_record(run) for run in (best, *others)] if others else _record(best)
    if isinstance(value, NativePipeline) and "results" in value._record:
        # A chart reads no fitted state.
        return {key: value._record[key] for key in ("config", "training_outcome", "results")}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return getattr(value, "view", value)


def chart(name: str, result: Any = None, dataset: Any = None, *,
          methods_library_path: str | Path | None = None, **options: Any) -> dict[str, Any]:
    """Describe a chart of a pipeline result, an experiment or a dataset (`nirs4all.chart.v1`).

    Names: observed_predicted, residuals, top_models, confusion_matrix, score_heatmap,
    score_distribution, candlestick, branch_summary, pipeline_diagram, spectra,
    spectral_distribution, folds, targets and exclusion_chart, and those of
    ``compare_preprocessings``. ``options`` are those of Core's
    ``ChartOptions``. Core computes every number; bins, means and quantiles use Methods.
    A ``result`` of several recipes or datasets shows the models of all its runs, and ``pipeline_diagram`` its
    best run. With a ``result``, ``dataset`` can be the name of the dataset to show.
    """
    from ._native import chart_json

    if isinstance(dataset, str):
        options["dataset"], dataset = dataset, None
    request = {"chart": name, "options": options, "result": _record(result), "dataset": _record(dataset)}
    library = methods_library_path or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    return json.loads(chart_json(json.dumps(request), "description", library and str(library)))


def compare_preprocessings(raw: Mapping[str, Any], preprocessed: Mapping[str, Mapping[str, Any]], *,
                           components: int = 10, neighbors: int = 10,
                           methods_library_path: str | Path | None = None) -> dict[str, Any]:
    """What each preprocessing changes in the principal components of some datasets.

    ``raw`` has the rows of each dataset, and ``preprocessed`` those of each dataset after each
    preprocessing, in the same order. The answer has ``measures`` (each dataset before and after),
    ``distances`` (between the datasets) and ``planes`` (the samples on two common components). It
    is the ``result`` of the charts ``preprocessing_planes``, ``preprocessing_measures`` and
    ``dataset_distances``. A dataset needs more than twice as many rows as ``neighbors``.
    """
    from ._native import compare_preprocessings_json

    def rows(datasets: Mapping[str, Any]) -> list[Any]:
        return [(name, getattr(x, "tolist", lambda x=x: x)()) for name, x in datasets.items()]

    sets = {"raw": rows(raw), "preprocessed": [(name, rows(datasets)) for name, datasets in preprocessed.items()],
            "components": components, "neighbors": neighbors}
    library = methods_library_path or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    return json.loads(compare_preprocessings_json(json.dumps(sets, allow_nan=False), library and str(library)))


def draw_chart(description: Mapping[str, Any], format: str = "svg") -> bytes:
    """Draw a description as the content of an ``svg`` or ``png`` file."""
    from ._native import chart_json

    return chart_json(json.dumps(description), format)
