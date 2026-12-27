"""The number of columns after each step of a recipe, before a fit."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._native_pipeline import _hosts, _library, _recipe, _record
from ._workflow import _invoke


def pipeline_columns(
    data: Any,
    pipeline: Mapping[str, Any] | Sequence[Any],
    *,
    source_id: str | None = None,
    methods_library_path: str | Path | None = None,
    host: Any = None,
) -> dict[str, Any]:
    """Give the number of columns that each step of a recipe receives and gives. Nothing is fitted.

    ``data`` is a dataset, a number of columns, or the number of columns of each source, as
    ``{"nir": 200, "raman": 900}``. ``pipeline``, ``source_id`` and ``host`` are those of `run_pipeline`.

    Each item of ``steps`` has ``step``, from 1, and its ``operators``. ``reads`` and ``gives`` have the ``form``
    ``exact``, ``at_most`` or ``unknown``, and the number ``columns``. A step that has other numbers in other
    places has one item for each: ``sources``, ``branch`` and ``variants``, the positions in the list ``variants`` of
    the answer, name the place. ``refusal`` of the answer says why no pipeline of the recipe can be fitted, or is None.

    A step without a declaration is ``unknown``, and the result of a run has its number. A class of yours
    declares it for `SklearnHost` in its attribute or property ``columns``: ``{"form": "exact"}`` for as many as it
    receives, ``{"form": "exact", "columns": 5}``, or ``{"form": "at_most", "columns": 5}``. ``exact`` is a promise for every
    fit: a recipe that needs more columns is refused before the first one.
    """
    hosts = _hosts(host)
    counted = isinstance(data, (int, float)) or (isinstance(data, Mapping) and "schema" not in data)
    given = {"columns": data} if counted else {"dataset": _record(data)}
    request = {**given, "pipeline": _recipe(pipeline, hosts)}
    return _invoke(None, "pipeline-columns", request, hosts=hosts, source_id=source_id or "", methods_library=_library(methods_library_path))
