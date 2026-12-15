"""Estimator tags must survive supported sklearn >= 1.6 dispatch."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone, is_classifier, is_regressor

from nirs4all.operators.models.sklearn.fckpls import FCKPLS
from nirs4all.operators.models.sklearn.oklmpls import OKLMPLS
from nirs4all.operators.models.sklearn.tabpfn_nirs import TabPFNNIRSRegressor


@pytest.mark.parametrize("model", [
    roles.PLSRegression(solver="simpls"), roles.PLSDA(), roles.OPLSDA(), roles.OPLS(),
    roles.MBPLS(), roles.PLSRegression(solver="nipals", sparse_alpha=0.1), roles.LWPLS(n_neighbors=5),
    roles.RobustPLS(), roles.ExponentialPLS(), roles.KOPLS(), roles.KernelPLS(),
    roles.PLSRegression(solver="kernel_algorithm", kernel_variant="ikpls1"),
    OKLMPLS(), FCKPLS(), TabPFNNIRSRegressor(),
])
def test_estimator_dispatch_and_clone_preserve_kind(model):
    classifier = isinstance(model, (roles.PLSDA, roles.OPLSDA))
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
