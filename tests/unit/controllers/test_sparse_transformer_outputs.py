"""Sparse sklearn transformer outputs enter dense storage only within a budget."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from sklearn.base import clone
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsTransformer, RadiusNeighborsTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.random_projection import SparseRandomProjection

import nirs4all
from nirs4all.utils.transform_output import normalize_transform_output


@pytest.mark.parametrize("operator", [
    OneHotEncoder(handle_unknown="ignore"), KNeighborsTransformer(n_neighbors=3),
    RadiusNeighborsTransformer(radius=2), RandomTreesEmbedding(n_estimators=5, max_depth=3, random_state=4),
    SparseRandomProjection(n_components=3, random_state=4), TfidfTransformer(),
])
def test_real_sparse_transformer_pipeline_preserves_numeric_features(tmp_path, operator):

    rng = np.random.default_rng(45)
    X = rng.integers(1, 5, size=(32, 4)).astype(np.float32)
    y = X[:, 0] - X[:, 1] + X[:, 2] * .1
    test = rng.integers(1, 5, size=(5, 4)).astype(np.float32)
    test_truth = np.arange(5, dtype=np.float32) + 100
    with nirs4all.run(
        [operator, Ridge()], (np.vstack([X, test]), np.r_[y, test_truth], {"train": len(X)}),
        engine="dag-ml", workspace_path=tmp_path, verbose=0, save_charts=False,
    ) as result:
        transform = clone(operator).fit(X, y)
        features = transform.transform(X)
        oracle = Ridge().fit(features.toarray() if issparse(features) else features, y)
        for partition, inputs, truth, ids in (
            ("train", X, y, np.arange(len(X))), ("test", test, test_truth, np.arange(len(X), len(X) + len(test))),
        ):
            row, = result.predictions.filter_predictions(partition=partition, fold_id="final", load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], ids)
            np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), truth)
            assert np.asarray(row["y_pred"]).size == len(inputs)
            assert np.isfinite(np.asarray(row["y_pred"])).all()
            transformed = transform.transform(inputs)
            dense = transformed.toarray() if issparse(transformed) else transformed
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), oracle.predict(dense), rtol=0, atol=1e-5)


def test_sparse_conversion_matches_values_and_preserves_dense_identity():
    dense = np.array([[0., 1.], [2., 0.]], dtype=np.float32)
    converted = normalize_transform_output(csr_matrix(dense), "test")
    np.testing.assert_array_equal(converted, dense)
    assert converted.dtype == dense.dtype
    assert normalize_transform_output(dense, "test") is dense


def test_large_sparse_output_is_rejected_before_allocation(monkeypatch):
    sparse = csr_matrix((100_000, 100_000), dtype=np.float64)
    monkeypatch.setattr(sparse, "toarray", lambda: pytest.fail("oversized conversion must not allocate"))
    with pytest.raises(ValueError, match="80000000000 bytes.*sparse conversion limit"):
        normalize_transform_output(sparse, "OneHotEncoder")


def test_sparse_training_and_replay_share_the_same_dense_boundary(tmp_path):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.storage import WorkspaceStore

    X = np.random.default_rng(46).integers(1, 5, size=(32, 4)).astype(np.float32)
    y = X[:, 0] - X[:, 1] + np.linspace(0, .1, len(X), dtype=np.float32)
    with nirs4all.run([OneHotEncoder(), StandardScaler(), Ridge()], (X, y), engine="dag-ml",
                      workspace_path=tmp_path, verbose=0, save_charts=False) as result:
        refit, = result._dagml_refit_artifacts
        pipeline = refit["estimator"]
        assert pipeline.n_features_in_ == X.shape[1]
        np.testing.assert_array_equal(pipeline[:-1].get_feature_names_out(), OneHotEncoder().fit(X).get_feature_names_out())
        row, = result.predictions.filter_predictions(partition="train", fold_id="final", load_arrays=True)
        chain_id = row["chain_id"]
        np.testing.assert_array_equal(row["sample_indices"], np.arange(len(X)))
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y)
    expected = make_pipeline(OneHotEncoder(sparse_output=False), StandardScaler(), Ridge()).fit(X, y).predict(X)
    with WorkspaceStore.open_readonly(tmp_path) as store:
        archive = store.export_chain(chain_id, tmp_path / "sparse.n4a")
    order = np.random.default_rng(60).permutation(len(X))
    data = {"X": X[order], "sample_ids": [str(i) for i in order]}
    actual = nirs4all.predict(chain_id=chain_id, workspace_path=tmp_path, data=data, trust_host_state=True, verbose=0)
    np.testing.assert_array_equal(actual.sample_ids, data["sample_ids"])
    np.testing.assert_allclose(np.asarray(actual.y_pred).ravel(), expected[order], rtol=0, atol=1e-5)
    predicted = nirs4all.predict(model=archive, data=data, engine="dag-ml", verbose=0)
    np.testing.assert_array_equal(predicted.sample_ids, data["sample_ids"])
    np.testing.assert_allclose(np.asarray(predicted.y_pred).ravel(), expected[order], rtol=0, atol=1e-5)
