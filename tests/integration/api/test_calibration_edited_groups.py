"""A grouped calibration that was edited by hand loads when every group keeps its own radius."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import nirs4all
from nirs4all.pipeline.dagml.conformal_contracts import ConformalCalibrationArtifact, apply_conformal_artifact_to_predictions

TRUTH = np.array([8.0, 2.0, 3.0, 1.0, 7.0])
GROUPS = np.array(["zulu", "alpha", "zulu", "alpha", "zulu"])
COVERAGE = 0.5


def _half_widths(edit: Callable[[list[dict[str, Any]]], None]) -> dict[str, float]:
    """Calibrate against predictions of zero, edit the stored groups, load them and give one interval of each group."""
    calibrated = nirs4all.calibrate(
        y_true=TRUTH, y_pred_calibration=np.zeros(5), y_pred=[0.0, 0.0], coverage=COVERAGE, group_by="group",
        calibration_sample_ids=[f"cal_{row}" for row in range(5)], calibration_groups=GROUPS.tolist(),
        prediction_sample_ids=["new_0", "new_1"], prediction_groups=["zulu", "alpha"],
    )
    payload = json.loads(calibrated.artifact.to_json())
    payload.pop("fingerprint")
    edit(payload["group_calibrators"])
    artifact = ConformalCalibrationArtifact.from_dict(payload)
    block = apply_conformal_artifact_to_predictions(artifact, [10.0, 20.0], group_keys=['["zulu"]', '["alpha"]'])
    interval = block.interval(COVERAGE)
    return dict(zip(("zulu", "alpha"), ((np.asarray(interval.upper) - np.asarray(interval.lower)) / 2).tolist(), strict=True))


def _expected() -> dict[str, float]:
    """Order statistic of rank ceil((n + 1) * coverage) of the absolute errors of each group."""
    errors = {group: np.sort(np.abs(TRUTH[group == GROUPS])) for group in ("zulu", "alpha")}
    return {group: float(values[int(np.ceil((len(values) + 1) * COVERAGE)) - 1]) for group, values in errors.items()}


def _sort_scores(groups: list[dict[str, Any]]) -> None:
    for group in groups:
        group["scores"].sort()


def _exchange_keys(groups: list[dict[str, Any]]) -> None:
    groups[0]["group_key"], groups[1]["group_key"] = groups[1]["group_key"], groups[0]["group_key"]


@pytest.mark.parametrize("edit", [lambda groups: None, lambda groups: groups.reverse(), _sort_scores], ids=["unchanged", "group order", "score order"])
def test_an_edit_that_keeps_the_radius_of_each_group_loads(edit: Callable[[list[dict[str, Any]]], None]) -> None:
    assert _expected() == {"zulu": 7.0, "alpha": 2.0}
    assert _half_widths(edit) == _expected()


def test_the_scores_of_another_group_are_refused() -> None:
    with pytest.raises(ValueError, match="group_calibrators radii"):
        _half_widths(_exchange_keys)
