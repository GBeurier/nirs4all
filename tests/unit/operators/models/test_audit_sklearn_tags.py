"""Estimator tags must survive supported sklearn >= 1.6 dispatch."""

import importlib

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone, is_classifier, is_regressor


@pytest.mark.parametrize("module,name", [
    ("simpls", "SIMPLS"), ("plsda", "PLSDA"), ("oplsda", "OPLSDA"), ("opls", "OPLS"),
    ("mbpls", "MBPLS"), ("dipls", "DiPLS"), ("sparsepls", "SparsePLS"), ("lwpls", "LWPLS"),
    ("ipls", "IntervalPLS"), ("robust_pls", "RobustPLS"), ("recursive_pls", "RecursivePLS"),
    ("kopls", "KOPLS"), ("nlpls", "KernelPLS"), ("oklmpls", "OKLMPLS"), ("fckpls", "FCKPLS"),
    ("tabpfn_nirs", "TabPFNNIRSRegressor"),
])
def test_estimator_dispatch_and_clone_preserve_kind(module, name):
    cls = getattr(importlib.import_module(f"nirs4all.operators.models.sklearn.{module}"), name)
    model = cls()
    classifier = name in {"PLSDA", "OPLSDA"}
    for estimator in (model, clone(model)):
        assert is_classifier(estimator) is classifier
        assert is_regressor(estimator) is not classifier


def test_pcr_owner_default_and_center_only_profile():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    axis = np.linspace(950, 2450, 128)
    x = 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * np.random.default_rng(42).normal(size=(20, 128))
    y = x[:, 0].copy()
    y[0] = 10
    for model in (roles.PCR(), roles.PCR(n_components=10, scale_x=False)):
        reference = make_pipeline(StandardScaler(with_std=model.scale_x), PCA(n_components=model.n_components), LinearRegression())
        expected = reference.fit(x[:16], y[:16]).predict(x[16:])
        assert is_regressor(clone(model))
        actual = model.fit(x[:16], y[:16]).predict(x[16:]).ravel()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
