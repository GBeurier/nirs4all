"""Charts described and drawn by Core. A host renderer reads the description."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from ._native_pipeline import _hosts, _methods_library, _record, in_frames, lent
from ._sklearn_host import SklearnHost

if TYPE_CHECKING:
    from ._results import Results


class _Description(dict[str, Any]):
    """Keep the caller of a local function beside its JSON description."""

    host: Any


def described(description: dict[str, Any], hosts: list[Any]) -> dict[str, Any]:
    """A description with the hosts that draw it, when it names a renderer."""
    if "renderer" not in description:
        return description
    made = _Description(description)
    made.host = hosts
    return made


def chart(name: str, explanation: Any = None, dataset: Any = None, *, results: Results | None = None,
          renderer: Any = None, host: Any = None, methods_library_path: str | Path | None = None, **options: Any) -> dict[str, Any]:
    """Describe a chart of a dataset, of a recipe or of an explanation (`nirs4all.chart.v1`).

    Names of a ``dataset``: spectra, spectral_distribution, folds, targets and exclusion_chart, which shows the rows that the run of
    ``results`` left out. Those of an ``explanation``: spectral,
    beeswarm and waterfall, and those of ``compare_preprocessings``. `Results`, `Models`, `Model` and `Predictions` have their own
    charts in their method ``chart``. ``options`` are those of Core's
    ``ChartOptions``. Core computes every number; bins, means and quantiles use Methods.
    Give ``folds`` a ``pipeline`` to read the training and validation sample IDs of each fold before training.
    ``renderer`` is a host reference or a callable taking this description. Only ``draw_chart`` calls it.
    """
    from ._native import chart_json

    if options.get("pipeline") is not None or callable(renderer):
        host = host or SklearnHost()
    if options.get("pipeline") is not None:
        options["pipeline"] = host.recipe(options["pipeline"])
    if renderer is not None:
        options["renderer"] = host.reference(renderer, "chart_renderer") if callable(renderer) else renderer
    request = {"chart": name, "options": options, "result": explanation, "dataset": None if dataset is None else _record(dataset)}
    asked, datasets = in_frames(request)
    _, text = chart_json(asked, "description", _methods_library(methods_library_path), hosts=_hosts(host), datasets=lent(datasets),
                         results=None if results is None else results._question.handle)
    return described(json.loads(text), _hosts(host))


def compare_preprocessings(raw: Mapping[str, Any], preprocessed: Mapping[str, Mapping[str, Any]], *,
                           components: int = 10, neighbors: int = 10, metric: str = "centroid_improvement",
                           methods_library_path: str | Path | None = None) -> dict[str, Any]:
    """What each preprocessing changes in the principal components of some datasets.

    ``raw`` has the rows of each dataset, and ``preprocessed`` those of each dataset after each
    preprocessing, in the same order. The answer has ``measures`` (each dataset before and after),
    ``distances`` (between datasets), ``planes`` (two common components), ``pairs`` (distances side by
    side) and ``summary`` (means and sample deviations). Rank by mean ``centroid_improvement`` or
    ``spread_improvement``, the fraction of the raw distance removed. A zero raw distance has no
    improvement. Pass the answer as the ``explanation`` of the charts ``preprocessing_planes``, ``preprocessing_measures`` and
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
        host = (description.host if isinstance(description, _Description) else None) or SklearnHost()
    picture = chart_json(json.dumps(description), "auto" if format is None else format, hosts=_hosts(host))
    return picture if format is None else picture[1]
