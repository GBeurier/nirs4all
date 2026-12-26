"""`nirs4all.run` with models of R beside the objects of Python."""

import os

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all

RNG = np.random.default_rng(0)
X = RNG.normal(size=(30, 6))
Y = X[:, 0] - X[:, 1] + RNG.normal(size=30, scale=0.1)


def run(model):
    return nirs4all.run([MinMaxScaler(), KFold(3), {"model": model}], (X, Y), random_state=1, verbose=0, save_artifacts=False)


@pytest.mark.skipif(not os.environ.get("NIRS4ALL_HOST_R"), reason="needs NIRS4ALL_HOST_R, an Rscript with nirs4all and mixOmics")
def test_a_model_of_r_runs_with_the_objects_of_python(tmp_path):
    known, found = run(PLSRegression(2)), run({"class": "r:mixOmics::pls", "params": {"ncomp": 2}})
    assert found.cv_best_score == pytest.approx(known.cv_best_score, abs=1e-9)
    ran = {step["operator"]: step for step in found.operators.values()}
    assert ran["r:mixOmics::pls"]["library"].startswith("mixOmics ")
    assert ran["r:mixOmics::pls"]["program"] == os.environ["NIRS4ALL_HOST_R"]
    assert ran["python:sklearn.preprocessing.MinMaxScaler"]["library"].startswith("scikit-learn ")
    path = found.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(path, X[:4]).y_pred), np.ravel(PLSRegression(2).fit(X, Y).predict(X[:4])), atol=1e-9)


def test_a_language_without_a_program_says_how_to_give_it(monkeypatch):
    monkeypatch.delenv("NIRS4ALL_HOST_R", raising=False)
    with pytest.raises(ValueError, match="set `NIRS4ALL_HOST_R` to the path of the `Rscript`"):
        run("r:mixOmics::pls")
