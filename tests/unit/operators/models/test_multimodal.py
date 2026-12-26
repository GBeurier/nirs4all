"""The models of several sources."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA


def test_a_model_of_several_sources_is_a_branch_a_merge_and_a_model():
    scaler, ridge = StandardScaler(), Ridge()
    steps = MultimodalRegressor({"nir": scaler, "vis": "passthrough", "table": None}, ridge).recipe_steps(["before"], {"finetune_params": {"n_trials": 3}})
    assert steps == [
        "before", {"branch": {"by_source": True, "steps": {"nir": [scaler], "vis": [], "table": []}}}, {"merge": "concat"},
        {"finetune_params": {"n_trials": 3}, "name": "Ridge", "model": ridge},
    ]
    named = MultimodalClassifier({"nir": scaler}, LogisticRegression(), name="fusion")
    assert clone(named).recipe_steps([], {})[-1]["name"] == "fusion"
    assert named.recipe_steps([], {"name": "of the step"})[-1]["name"] == "of the step"


def test_the_components_of_images_are_those_of_their_flat_rows():
    images = np.random.default_rng(4).normal(size=(20, 3, 4, 2))
    model = TensorPCA(3, whiten=True).fit(images[:15])
    expected = PCA(3, whiten=True).fit(images[:15].reshape(15, -1)).transform(images[15:].reshape(5, -1))
    np.testing.assert_allclose(model.transform(images[15:]), expected)
    with pytest.raises(ValueError, match=r"arrays of shape \(3, 4, 2\)"):
        model.transform(images[:, :2])
