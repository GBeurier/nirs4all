"""Check package settings on the pre-migration binary64 fixture."""

import numpy as np
import pytest
from n4m import roles

from nirs4all.operators.transforms import PyBaselineCorrection


@pytest.mark.parametrize("role,method,kwargs,atol", [
    (roles.AirPLS(edge_fraction=0.0, edge_weight=0.0), "airpls", {'lam': 1000000.0, 'max_iter': 50, 'tol': 0.001}, 5e-9),
    (roles.ArPLS(lam=1000000.0), "arpls", {'lam': 1000000.0, 'max_iter': 50, 'tol': 0.001}, 5e-9),
    (roles.AsLS(), "asls", {'lam': 1000000.0, 'p': 0.01, 'max_iter': 50, 'tol': 0.001}, 5e-9),
    (roles.BEADS(lam_0=1.0, lam_1=1.0, lam_2=1.0, tol=0.01), "beads", {'lam_0': 1.0, 'lam_1': 1.0, 'lam_2': 1.0, 'tol': 0.01, 'max_iter': 50}, 5e-9),
    (roles.IAsLS(), "iasls", {'lam': 1000000.0, 'p': 0.01, 'lam_1': 0.0001, 'max_iter': 50, 'tol': 0.001}, 1e-7),
    (roles.IModPoly(polyorder=5, deviation_points='all', tol=0.001), "imodpoly", {'poly_order': 5, 'max_iter': 250, 'tol': 0.001}, 1e-12),
    (roles.ModPoly(polyorder=5, reference_spectrum='previous', stop_rule='baseline_change'), "modpoly", {'poly_order': 5, 'max_iter': 250, 'tol': 0.001}, 1e-12),
    (roles.RollingBall(half_window=50, smooth_half_window=50, edge_mode='linear_extrapolate'), "rolling_ball", {'half_window': 50}, 1e-12),
])
def test_pybaselines_profile(role, method, kwargs, atol):
    pytest.importorskip("pybaselines")
    axis = np.linspace(950, 2450, 128)
    x = 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * np.random.default_rng(42).normal(size=(20, 128))
    reference = PyBaselineCorrection(method=method, **kwargs).fit_transform(x)
    np.testing.assert_allclose(role.fit_transform(x), reference, atol=atol, rtol=0)
