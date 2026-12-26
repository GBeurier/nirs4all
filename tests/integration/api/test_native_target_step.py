"""An n4m step on the target gives the predictions of the scikit-learn step with the same formula."""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 12))
    return X, np.c_[X[:, :3].sum(axis=1) * 4 + 50, X[:, 3] * 2 - 7] + rng.normal(size=(60, 2)) * 0.2


@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("model", [Ridge(), roles.PLSRegression(n_components=3)])
@pytest.mark.parametrize("after", [[], [MinMaxScaler()]])
def test_n4m_scaler_on_the_target_equals_scikit_learn(tmp_path, targets, model, after):
    X, Y = _data()
    y = Y[:, 0] if targets == 1 else Y
    results = []
    for scaler in (StandardScaler(), roles.StandardScale()):
        result = nirs4all.run(pipeline=[KFold(4), {"y_processing": [scaler, *after] if after else scaler}, model],
                              dataset=(X, y, {"train": 48}), verbose=0)
        archive = tmp_path / f"{type(scaler).__name__}.n4a"
        result.export(archive)
        results.append((result.cv_best_score, result.best_score, nirs4all.predict(archive, X[48:]).y_pred))
    (cv, test, predicted), (native_cv, native_test, native_predicted) = results
    assert native_cv == pytest.approx(cv, rel=1e-10)
    assert native_test == pytest.approx(test, rel=1e-10)
    np.testing.assert_allclose(native_predicted, predicted, rtol=1e-10)


def test_n4m_step_without_an_inverse_is_refused_on_the_target():
    X, Y = _data()
    with pytest.raises(Exception, match="snv.*has no inverse"):
        nirs4all.run(pipeline=[KFold(4), {"y_processing": roles.SNV()}, Ridge()], dataset=(X, Y[:, 0], {"train": 48}), verbose=0)
