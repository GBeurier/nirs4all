"""Composite sklearn models retain their actual constructor graph through DAG."""

import json
from dataclasses import dataclass

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingRegressor
from sklearn.feature_selection import SelectFdr, f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tests._core_reads import predict_stored, score_set


@pytest.mark.parametrize("model", [
    StackingRegressor([("first", Ridge(1)), ("second", Ridge(2))], final_estimator=Ridge(0.2), cv=3),
    StackingRegressor([("first", Ridge()), ("second", LinearRegression())]),
    StackingClassifier([("first", LogisticRegression(C=1)), ("second", LogisticRegression(C=2))], final_estimator=LogisticRegression(), cv=3),
], ids=["regressor", "defaults", "classifier"])
def test_a_stacking_estimator_predicts_like_scikit_learn(model, monkeypatch, tmp_path):
    import nirs4all

    X = np.random.default_rng(314159).normal(size=(48, 30))
    y = X[:, 0] * 2 - X[:, 1]
    if isinstance(model, StackingClassifier):
        y = (y > np.median(y)).astype(int)
    result = nirs4all.run([StandardScaler(), KFold(3, shuffle=True, random_state=42), model], (X, y),
                          workspace_path=tmp_path, verbose=0, save_charts=False, random_state=42)
    archive = result.export(tmp_path / "stacking.n4a")
    fresh = X[[12, 3, 21, 4]]
    scaler = StandardScaler().fit(X)
    expected = clone(model).fit(scaler.transform(X), y).predict(scaler.transform(fresh))
    for cls in (type(model), *(type(member) for _, member in model.estimators), StandardScaler):
        monkeypatch.setattr(cls, "fit", lambda *args, **kwargs: pytest.fail("a stored model was fitted"))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, fresh).y_pred), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("model, message", [
    (StackingRegressor([("base", Ridge())], final_estimator=Ridge(), cv="prefit"), "This Ridge instance is not fitted yet"),
    (StackingRegressor([("base", LogisticRegression())], final_estimator=Ridge(), cv=3), "The estimator LogisticRegression should be a regressor"),
], ids=["prefit without fitted models", "classifier in a regressor"])
def test_an_invalid_stacking_estimator_gives_the_error_of_scikit_learn(model, message, tmp_path):
    """As in 1.10.0, the fit starts and scikit-learn itself refuses the estimator."""
    import nirs4all

    X = np.random.default_rng(42).normal(size=(24, 4))
    with pytest.raises(Exception, match=message):
        clone(model).fit(X, X[:, 0])
    with pytest.raises(ValueError, match=message):
        nirs4all.run([KFold(3), model], (X, X[:, 0]), workspace_path=tmp_path, verbose=0)
