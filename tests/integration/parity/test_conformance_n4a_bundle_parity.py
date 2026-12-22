"""Native bundle fidelity against an isolated SDK 1.10.0 export witness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import nirs4all
from nirs4all.pipeline.bundle import BundleLoader

from . import _conformance_helpers as H
from ._archive_reference import historical_points, holdout_test_x
from ._registry import PipelineCase, get

pytestmark = [pytest.mark.parity, pytest.mark.slow]

# Original same-reader and cross-engine bands for these recipes.
_BUNDLE_IO_EXACT_TOL = 1e-6
_CROSS_ENGINE_YPRED_TOL = 1e-3

_ROUND_TRIP_CASES = (
    "round_trip_baseline_export_predict",
    "round_trip_with_y_processing_inverse",
)


def _max_abs_delta(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> float:
    """Max per-sample ``|a - b|`` over the shared sample ids (asserts the id sets agree)."""
    a_ids, b_ids = set(a), set(b)
    assert a_ids == b_ids, f"sample-id sets diverge: a-only={sorted(a_ids - b_ids)[:5]} b-only={sorted(b_ids - a_ids)[:5]}"
    return float(max(np.max(np.abs(a[s].ravel() - b[s].ravel())) for s in a_ids))


@pytest.mark.parametrize("case_name", _ROUND_TRIP_CASES)
def test_n4a_bundle_roundtrip_cross_engine_parity(case_name: str, tmp_path: Path) -> None:
    """Compare native scores, both current readers, and historical archived points."""
    case: PipelineCase = get(case_name)
    dagml = nirs4all.run(
        pipeline=case.pipeline,
        dataset=H.make_dataset(case),
        verbose=0,
        engine="dag-ml",
        results_path=str(tmp_path / f"dagml_results_{case_name}"),
        workspace_path=tmp_path / "workspace",
    )
    try:
        assert dagml.execution_engine == "dag-ml"
        assert dagml._dagml_results_dir is not None  # noqa: SLF001

        ids, x_test = holdout_test_x(case.dataset_key)
        historical = historical_points(case_name, ids, x_test)
        bundle = Path(dagml.export(tmp_path / "dagml.n4a"))
        assert bundle.is_file()
        loader_points = np.asarray(BundleLoader(bundle).predict(x_test), dtype=float).reshape(len(ids), -1)
        public_points = np.asarray(nirs4all.predict(bundle, x_test, engine="dag-ml").y_pred).reshape(len(ids), -1)
        assert loader_points.shape == public_points.shape == (len(ids), 1)
        assert historical.shape == (len(ids),)
        np.testing.assert_allclose(loader_points, public_points, atol=_BUNDLE_IO_EXACT_TOL, rtol=0)
        points_by_id = dict(zip(ids, loader_points, strict=True))
        native_by_id = H._final_test_pred_by_sample(dagml)  # noqa: SLF001
        assert native_by_id
        assert _max_abs_delta(points_by_id, native_by_id) <= _CROSS_ENGINE_YPRED_TOL
        historical_by_id = dict(zip(ids, historical[:, None], strict=True))
        assert _max_abs_delta(historical_by_id, points_by_id) <= _CROSS_ENGINE_YPRED_TOL
    finally:
        dagml.close()
