"""The native Methods lane rule (``nirs4all.pipeline.dagml.methods_lane``).

``native_methods_refusal`` decides, before execution, which DAG campaigns run
through DAG-ML's callback-free Methods estimator controllers. Every clause of
the documented rule is exercised here; lane parity lives in
``tests/integration/api/test_dagml_native_methods_lane.py``.
"""

from __future__ import annotations

import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

roles = pytest.importorskip("n4m.roles")
methods = pytest.importorskip("nirs4all_core.methods")
if not hasattr(methods, "run_cv_refit_methods_in_process"):
    pytest.skip("the installed nirs4all-core lacks the native Methods CV/REFIT lane", allow_module_level=True)

from nirs4all.pipeline.dagml.methods_lane import (  # noqa: E402
    HOST_CALLBACK_LANE,
    MIXED_LANES,
    NATIVE_METHODS_LANE,
    lane_record,
    merge_lane_records,
    native_params,
)

pytestmark = pytest.mark.methods


def test_controller_ownership_is_local_to_each_node(monkeypatch):
    from nirs4all.pipeline.dagml.methods_lane import _role

    for value in ("0", "1"):
        monkeypatch.setenv("N4A_DAGML_NATIVE_METHODS", value)
        for operator in (roles.SNV(), roles.VarianceFilter(top_k=2), roles.CPPLS(), roles.PLSLDA()):
            assert _role(operator) is operator
        assert _role(StandardScaler()) is None
        assert _role({"model": PLSRegression()}) is None
        model = roles.CPPLS()
        assert _role({"model": model}) is model


def test_native_params_follow_the_binding_types():
    assert native_params(roles.CPPLS(n_components=3.0)) == {"n_components": 3, "gamma": 0.5, "preset": "none"}
    assert native_params(roles.YOutlierFilter(threshold=2)) == {"method": "iqr", "threshold": 2.0, "lower_percentile": 1.0, "upper_percentile": 99.0, "diagnostics": False, "preset": "none"}
    # None keeps the native default, exactly as the n4m Python binding does.
    assert "seed" not in native_params(roles.BaggingPLS(seed=None))
    with pytest.raises(ValueError, match="no exact native double"):
        native_params(roles.Ridge(alpha=float("nan")))


def test_lane_records_merge():
    native_record = lane_record(NATIVE_METHODS_LANE)
    callback = lane_record(HOST_CALLBACK_LANE, "why")
    assert merge_lane_records([native_record, native_record]) == native_record
    assert merge_lane_records([callback, callback]) == callback
    assert merge_lane_records([native_record, callback]) == lane_record(MIXED_LANES)
