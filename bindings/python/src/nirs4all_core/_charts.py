"""Charts described and drawn by Core. A host renderer reads the description."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any, overload

from ._native_pipeline import NativePipeline, _hosts
from ._run_result import RunResult
from ._sklearn_host import SklearnHost


def _methods_library(path: str | Path | None) -> str | None:
    """Use the installed Methods library when the caller supplied no path."""
    path = path or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    if path:
        return str(path)
    if find_spec("n4m") is None:
        return None  # Core can draw charts without the optional Python binding.
    from n4m import library_path

    return library_path()


def _record(value: Any) -> Any:
    if isinstance(value, RunResult):
        return [_record(run) for run in value.pipelines]
    if isinstance(value, NativePipeline) and "results" in value._record:
        # A chart reads no fitted state.
        return {key: value._record[key] for key in ("config", "training_outcome", "results")}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return getattr(value, "view", value)


class _Description(dict[str, Any]):
    """Keep the caller of a local function beside its JSON description."""

    host: SklearnHost


def chart(name: str, result: Any = None, dataset: Any = None, *,
          renderer: Any = None, host: Any = None, methods_library_path: str | Path | None = None, **options: Any) -> dict[str, Any]:
    """Describe a chart of a pipeline result, an experiment or a dataset (`nirs4all.chart.v1`).

    Names: observed_predicted, residuals, top_models, confusion_matrix, score_heatmap,
    score_distribution, candlestick, branch_summary, pipeline_diagram, spectra,
    spectral_distribution, folds, targets and exclusion_chart, and those of
    ``compare_preprocessings``. ``options`` are those of Core's
    ``ChartOptions``. Core computes every number; bins, means and quantiles use Methods.
    Give ``folds`` a ``pipeline`` to read the training and validation sample IDs of each fold before training.
    A ``result`` of several recipes or datasets shows the models of all its runs, and ``pipeline_diagram`` its
    best run. With a ``result``, ``dataset`` can be the name of the dataset to show.
    ``renderer`` is a host reference or a callable taking this description. Only ``draw_chart`` calls it.
    """
    from ._native import chart_json

    if options.get("pipeline") is not None or callable(renderer):
        host = host or SklearnHost()
    if options.get("pipeline") is not None:
        options["pipeline"] = host.recipe(options["pipeline"])
    if renderer is not None:
        options["renderer"] = host.reference(renderer, "chart_renderer") if callable(renderer) else renderer
    request = {"chart": name, "options": options, "result": _record(result), "dataset": _record(dataset)}
    _, text = chart_json(json.dumps(request), "description", _methods_library(methods_library_path), hosts=_hosts(host))
    if not callable(renderer):
        return json.loads(text)
    description = _Description(json.loads(text))
    description.host = host
    return description


def compare_preprocessings(raw: Mapping[str, Any], preprocessed: Mapping[str, Mapping[str, Any]], *,
                           components: int = 10, neighbors: int = 10, metric: str = "centroid_improvement",
                           methods_library_path: str | Path | None = None) -> dict[str, Any]:
    """What each preprocessing changes in the principal components of some datasets.

    ``raw`` has the rows of each dataset, and ``preprocessed`` those of each dataset after each
    preprocessing, in the same order. The answer has ``measures`` (each dataset before and after),
    ``distances`` (between datasets), ``planes`` (two common components), ``pairs`` (distances side by
    side) and ``summary`` (means and sample deviations). Rank by mean ``centroid_improvement`` or
    ``spread_improvement``, the fraction of the raw distance removed. A zero raw distance has no
    improvement. Pass the answer as the ``result`` of the charts ``preprocessing_planes``, ``preprocessing_measures`` and
    ``dataset_distances``. A dataset needs more than twice as many rows as ``neighbors``.
    """
    import numpy as np

    from ._native_pipeline import command

    def rows(datasets: Mapping[str, Any]) -> list[Any]:
        return [(name, np.asarray(x, dtype=float).tolist()) for name, x in datasets.items()]

    sets = {"raw": rows(raw), "preprocessed": [(name, rows(datasets)) for name, datasets in preprocessed.items()],
            "components": components, "neighbors": neighbors, "metric": metric}
    return command("compare_preprocessings", {"methods_library": _methods_library(methods_library_path)}, sets)


@overload
def draw_chart(description: Mapping[str, Any], format: str = "svg", *, host: Any = None) -> bytes: ...


@overload
def draw_chart(description: Mapping[str, Any], format: None, *, host: Any = None) -> tuple[str, bytes]: ...


def draw_chart(description: Mapping[str, Any], format: str | None = "svg", *, host: Any = None) -> bytes | tuple[str, bytes]:
    """Draw a chart as bytes. With format=None return the renderer's (format, bytes)."""
    from ._native import chart_json

    if host is None and "renderer" in description:
        host = description.host if isinstance(description, _Description) else SklearnHost()
    picture = chart_json(json.dumps(description), "auto" if format is None else format, hosts=_hosts(host))
    return picture if format is None else picture[1]
