"""A session loaded from a file can train its recipe again and then uses the new model."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 8))
y = X[:, 0] * 2 + X[:, 3] + rng.normal(size=60) * 0.3 + 0.123


@pytest.mark.parametrize("mode", ["full", "transfer"])
def test_a_loaded_session_retrains_and_uses_the_new_model(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    with nirs4all.session([StandardScaler(), KFold(3), PLSRegression(3)], verbose=0) as trained:
        trained.run((X, y))
        path = trained.save("first.n4a")
    before = path.read_bytes()

    with nirs4all.load_session(path) as session:
        old = session.predict(X).y_pred.ravel()
        result = session.retrain((X, -5 * y), mode=mode, verbose=0)
        new = session.predict(X).y_pred.ravel()
        saved = session.save("second.n4a")
        assert session.history[-1]["dataset"] == "in-memory"
        assert session.status == "trained"

    assert np.corrcoef(old, new)[0, 1] < -0.9
    np.testing.assert_allclose(new, nirs4all.predict(result.best, X).y_pred.ravel())
    np.testing.assert_allclose(new, nirs4all.predict(saved, X).y_pred.ravel())
    assert path.read_bytes() == before
