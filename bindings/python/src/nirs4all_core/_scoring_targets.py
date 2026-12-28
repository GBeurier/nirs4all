"""The classes of new measured values, for the score of a model that cuts its target."""
from __future__ import annotations

from typing import Any

import numpy as np

from ._native_pipeline import _invoke


def _cells(values: Any) -> Any:
    """The values as nested lists, with None for a masked or a missing one."""
    cells = np.asarray(np.ma.getdata(values), dtype=object)
    missing = np.ma.getmaskarray(np.ma.asarray(values)) | np.not_equal(cells, cells).astype(bool)
    return np.where(missing, None, cells).tolist()


def scoring_targets(values: Any, cut_points: list[list[float]] | dict[str, list[float]], validity_mask: Any = None, predicted: Any = None) -> dict[str, Any]:
    """Cut measured `values` at the points of a training, `cut_points` of a prediction.

    False in `validity_mask` leaves a value out, as a missing or a masked value is. The answer has `values`, the class
    numbers with NaN for a value left out, `validity_mask` and `task_type`. With `predicted`, the predictions that these
    values score, both need the same rows and targets.
    """
    measured = np.ma.asarray(values, dtype=float)
    request = {"prediction": {"cut_points": cut_points}, "values": _cells(np.ma.masked_invalid(measured))}
    if isinstance(cut_points, dict):
        request["prediction"] = {"cut_points": list(cut_points.values()), "cut_targets": list(cut_points)}
        if hasattr(values, "columns"):
            from nirs4all_io import column_names

            if names := column_names(values):
                request["target_names"] = names
    if predicted is not None:
        request["prediction"]["outputs"] = [{"predictions": [{"values": _cells(predicted)}]}]
    if validity_mask is not None:
        request["validity_mask"] = _cells(validity_mask)
    try:
        scoring = _invoke(None, "scoring_targets", request)["scoring"]
    except RuntimeError as refusal:
        raise ValueError(str(refusal)) from None
    return {**scoring, "values": np.array(scoring["values"], dtype=float), "validity_mask": np.array(scoring["validity_mask"], dtype=bool)}
