"""Choices in a ``PipelineConfigs`` recipe that holds an n4m step."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline


@pytest.mark.parametrize("params, windows", [
    ({"window_length": {"_or_": [5, 11]}, "polyorder": 2}, (5, 11)),
    ({"window_length": {"_range_": [5, 11, 6]}, "polyorder": 2}, (5, 11)),
])
def test_choice_in_the_parameters_of_an_n4m_step(params, windows):
    """Each candidate has the score of scikit-learn, and the recipe gives the same result as a list."""
    from n4m import roles

    import nirs4all
    from nirs4all.pipeline import PipelineConfigs

    rng = np.random.default_rng(3)
    X = np.cumsum(rng.normal(size=(40, 60)), axis=1).astype(np.float32)
    y = X[:, 20] - X[:, 35] + rng.normal(scale=0.3, size=40)
    recipe = [
        {"class": "n4m.roles.SavitzkyGolay", "params": params},
        {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 4}},
        {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 3}}},
    ]
    configs = PipelineConfigs(recipe)
    with nirs4all.run(configs, (X, y), random_state=0, save_artifacts=False, save_charts=False, verbose=0) as result:
        rows = {row["config_name"]: row["val_score"] for row in result.predictions.filter_predictions(fold_id="avg", partition="val")}
    with nirs4all.run(recipe, (X, y), random_state=0, save_artifacts=False, save_charts=False, verbose=0) as listed:
        assert result.cv_best_score == listed.cv_best_score

    expected = {}
    for name, window in zip(configs.names, windows, strict=True):
        model = make_pipeline(roles.SavitzkyGolay(window_length=window, polyorder=2), PLSRegression(n_components=3))
        expected[name] = np.sqrt(np.mean((y - cross_val_predict(model, X.astype(np.float64), y, cv=KFold(4)).ravel()) ** 2))
    assert rows == pytest.approx(expected, rel=1e-10)
