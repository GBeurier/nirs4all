"""The models of several sources."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA

X = {name: np.random.default_rng(seed).normal(size=(30, 4)) for seed, name in enumerate(("nir", "vis"))}
Y = X["nir"][:, 0] - X["vis"][:, 1]


def test_the_model_learns_from_the_columns_of_all_sources():
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": "passthrough"}, Ridge(), source_weights={"vis": 0.5}).fit(X, Y)
    columns = np.hstack([StandardScaler().fit_transform(X["nir"]), 0.5 * X["vis"]])
    np.testing.assert_allclose(model.predict(X), Ridge().fit(columns, Y).predict(columns))
    classes = np.where(Y > 0, "high", "low")
    classifier = MultimodalClassifier({"nir": StandardScaler(), "vis": None}, LogisticRegression()).fit(X, classes)
    assert list(classifier.classes_) == ["high", "low"]
    np.testing.assert_array_equal(classifier.classes_[classifier.predict_proba(X).argmax(axis=1)], classifier.predict(X))


def test_a_transform_with_a_sparse_result_gives_its_values():
    rows = {"nir": X["nir"], "site": np.resize(["north", "south", "west"], (30, 1))}
    predictions = [MultimodalRegressor({"nir": None, "site": OneHotEncoder(sparse_output=sparse)}, Ridge()).fit(rows, Y).predict(rows) for sparse in (True, False)]
    np.testing.assert_array_equal(*predictions)


def test_a_search_sets_the_parameters_of_a_source():
    model = MultimodalRegressor({"nir": PCA(3), "vis": None}, Ridge())
    changed = clone(model).set_params(transformers__nir__n_components=2, source_weights__vis=0.0, model__alpha=2.0)
    assert changed.fit(X, Y).model_.coef_.shape == (6,) and changed.model_.alpha == 2.0
    assert not changed.model_.coef_[2:].any() and model.transformers["nir"].n_components == 3
    with pytest.raises(ValueError, match="there is no source `mir`"):
        model.set_params(transformers__mir=None)


def test_a_sample_without_a_source_has_zeros_and_an_indicator():
    masks = {"nir": np.arange(30) >= 5, "vis": np.ones(30, dtype=bool)}
    transformers = {"nir": StandardScaler(), "vis": None}
    with pytest.raises(ValueError, match="5 samples lack the source `nir`"):
        MultimodalRegressor(transformers, Ridge()).fit(X, Y, source_masks=masks)
    model = MultimodalRegressor(transformers, Ridge(), missing_source_policy="zero_with_indicator").fit(X, Y, source_masks=masks)
    nir = np.zeros((30, 5))
    nir[5:] = np.column_stack([StandardScaler().fit_transform(X["nir"][5:]), np.ones(25)])
    columns = np.hstack([nir, X["vis"], np.ones((30, 1))])
    np.testing.assert_allclose(model.predict(X, source_masks=masks), Ridge().fit(columns, Y).predict(columns))


def test_the_components_of_images_are_those_of_their_flat_rows():
    images = np.random.default_rng(4).normal(size=(20, 3, 4, 2))
    model = TensorPCA(3, whiten=True).fit(images[:15])
    expected = PCA(3, whiten=True).fit(images[:15].reshape(15, -1)).transform(images[15:].reshape(5, -1))
    np.testing.assert_allclose(model.transform(images[15:]), expected)
    with pytest.raises(ValueError, match=r"arrays of shape \(3, 4, 2\)"):
        model.transform(images[:, :2])


def test_a_list_has_the_sources_in_the_order_of_the_transforms():
    blocks, words = [X["vis"], np.resize(["A" * 32 + "x", "A" * 32 + "y", "b"], (30, 1))], {"vis": StandardScaler(), "site": OneHotEncoder(handle_unknown="ignore")}
    columns = np.hstack([StandardScaler().fit_transform(blocks[0]), OneHotEncoder().fit_transform(blocks[1]).toarray()])
    model = MultimodalRegressor(words, Ridge()).fit(blocks, Y)
    np.testing.assert_allclose(model.predict(blocks), Ridge().fit(columns, Y).predict(columns))
    columns[:, 4:] = 0  # Longer names that the training did not have.
    np.testing.assert_allclose(model.predict([blocks[0], np.full((30, 1), "A" * 40)]), model.model_.predict(columns))
    np.testing.assert_allclose(MultimodalRegressor({"vis": None}, Ridge()).fit([X["vis"]], Y).predict(X["vis"]), Ridge().fit(X["vis"], Y).predict(X["vis"]))
    classes = np.resize([0, 1, 2], 30)
    classifier = MultimodalClassifier({"nir": None, "vis": None}, LogisticRegression()).fit([X["nir"], X["vis"]], classes)
    both = np.hstack([X["nir"], X["vis"]])
    np.testing.assert_allclose(classifier.decision_function(X), LogisticRegression().fit(both, classes).decision_function(both))
    assert not hasattr(MultimodalClassifier({"nir": None}, GaussianNB()), "decision_function")


def test_a_second_fit_replaces_the_model_only_when_it_ends():
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": StandardScaler()}, Ridge()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError, match="NaN"):  # The transform of `nir` learned its two columns.
        model.fit({"nir": X["nir"][:, :2], "vis": X["vis"]}, np.where(Y > 0, Y, np.nan))
    np.testing.assert_array_equal(model.predict(X), before)
    narrow = {"nir": X["nir"][:, :2], "vis": np.hstack([X["vis"], X["nir"]])}
    fresh = clone(model).fit(narrow, Y).predict(narrow)
    np.testing.assert_array_equal(model.fit(narrow, Y).predict(narrow), fresh)
