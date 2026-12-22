"""Public detached replay against an independently exported SDK 1.10.0 bundle."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

import nirs4all

from . import _conformance_helpers as H
from ._archive_reference import historical_points, holdout_test_x
from ._registry import PipelineCase, get

pytestmark = [pytest.mark.parity, pytest.mark.slow]


# Band cross_impl_ypred (compatibility.json): cross-implementation per-sample
# prediction tolerance. 1e-3 sits above the measured ~6e-4 PLS+inverse noise.
_CROSS_IMPL_YPRED_TOL = H._DEFAULT_YPRED_TOL  # noqa: SLF001

# Representative native single-model REGRESSION shapes: a no-preprocessing PLS,
# an n_components sweep, and a y_processing-inverse pipeline (the ~6e-4 noise
# case). Classification / RF shapes are intentionally excluded — their
# cross-engine row-order divergence is a separate (label) band.
_CROSS_ENGINE_CASES = (
    "baseline_vertical_slice",
    "generator_range_n_components",
    "round_trip_with_y_processing_inverse",
)


@pytest.mark.parametrize("case_name", _CROSS_ENGINE_CASES)
def test_n4a_bundle_cross_engine_round_trip(case_name: str, tmp_path: Path) -> None:
    """A detached host archive preserves the measured native and historical points."""
    case: PipelineCase = get(case_name)
    dagml = nirs4all.run(
        pipeline=case.pipeline, dataset=H.make_dataset(case), verbose=0, engine="dag-ml",
        results_path=str(tmp_path / "res"),
        workspace_path=tmp_path / "workspace",
    )
    try:
        assert dagml.execution_engine == "dag-ml"
        assert len(dagml._dagml_refit_artifacts) == 1  # noqa: SLF001
        archive = Path(dagml.export(tmp_path / "dagml.n4a"))
        assert archive.is_file()
        native_by_sample = H._final_test_pred_by_sample(dagml)  # noqa: SLF001
    finally:
        dagml.close()

    shutil.rmtree(tmp_path / "workspace")
    shutil.rmtree(tmp_path / "res")
    ids, x_test = holdout_test_x(case.dataset_key)
    y_legacy_bundle = historical_points(case_name, ids, x_test)
    y_dagml_bundle = np.asarray(nirs4all.predict(archive, x_test, engine="dag-ml").y_pred, dtype=float).ravel()
    assert y_legacy_bundle.shape == y_dagml_bundle.shape == (len(ids),), (
        f"{case_name}: bundle y_pred shape mismatch — legacy={y_legacy_bundle.shape} "
        f"dag-ml={y_dagml_bundle.shape} n_test={len(ids)}"
    )

    # INTERCHANGE leg: the two engines' bundles predict alike on the same X.
    interchange_delta = float(np.max(np.abs(y_legacy_bundle - y_dagml_bundle)))
    assert interchange_delta <= _CROSS_IMPL_YPRED_TOL, (
        f"{case_name}: legacy vs dag-ml .n4a bundle predictions diverge; "
        f"max |Δ| = {interchange_delta:.3e} > band cross_impl_ypred {_CROSS_IMPL_YPRED_TOL:.3e}"
    )

    # CROSS-ENGINE round-trip leg: a portable bundle reproduces what the dag-ml
    # NATIVE (Rust) engine actually scored — mapped by sample id, not row order.
    rows = [(i, ids[i]) for i in range(len(ids)) if ids[i] in native_by_sample]
    assert rows, f"{case_name}: no common dag-ml-native final-(test) samples to compare"
    expected = np.array([native_by_sample[sid].ravel()[0] for _, sid in rows])
    actual = np.array([y_dagml_bundle.reshape(len(ids), -1)[i][0] for i, _ in rows])
    native_delta = float(np.max(np.abs(expected - actual)))
    assert native_delta <= _CROSS_IMPL_YPRED_TOL, (
        f"{case_name}: dag-ml .n4a bundle predict != dag-ml NATIVE final-(test) y_pred; "
        f"max |Δ| = {native_delta:.3e} > band cross_impl_ypred {_CROSS_IMPL_YPRED_TOL:.3e}"
    )
