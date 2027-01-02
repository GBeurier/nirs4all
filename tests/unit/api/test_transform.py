"""The rows after the fitted steps of a model, against the same steps of scikit-learn fitted here."""

import numpy as np
import pytest
from n4m.roles import SNV
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.sklearn import NIRSPipeline


def _data():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(24, 9)).cumsum(axis=1) + 4
    return X, X[:, 2] - X[:, 6] + rng.normal(size=24) / 20, rng.normal(size=(3, 9)).cumsum(axis=1) + 4


def _snv(X):
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def result():
    X, y, _ = _data()
    return nirs4all.run([{"y_processing": MinMaxScaler()}, SNV(), StandardScaler(), KFold(3), Ridge()], (X, y), verbose=0)


def test_a_run_its_file_and_a_transfer_give_the_same_rows(result, tmp_path):
    X, y, new = _data()
    expected = StandardScaler().fit(_snv(X)).transform(_snv(new))
    moved = nirs4all.retrain(result, (X[:12], y[:12]), mode="transfer")
    for model in (result, result.best, result.export(tmp_path / "model.n4a"), moved):
        [read] = nirs4all.transform(model, new, sample_ids=["c", "a", "b"])
        np.testing.assert_allclose(read.values, expected, atol=1e-10)
        assert read.sample_ids == ["c", "a", "b"]
    [spectra] = nirs4all.transform(result, new, "snv")
    np.testing.assert_allclose(spectra.values, _snv(new), atol=1e-10)
    assert spectra.to_dataframe().shape == (3, 9)
    with pytest.raises(ValueError, match="no step `msc`.*`snv`"):
        nirs4all.transform(result, new, "msc")


def test_transform_does_not_replace_the_names_of_a_dataset(result):
    _, _, new = _data()
    with pytest.raises(ValueError, match="not in both"):
        nirs4all.transform(result, {"X": new, "sample_ids": list("abc")}, sample_ids=list("xyz"))


def test_the_estimator_of_scikit_learn_has_its_steps(result):
    X, _, new = _data()
    model = NIRSPipeline.from_result(result)
    np.testing.assert_allclose(model.transform(new), StandardScaler().fit(_snv(X)).transform(_snv(new)), atol=1e-10)
    target, snv, scaler = model.get_transformers()
    assert (target["kind"], snv["name"], scaler["name"]) == ("y_transform", "snv", "StandardScaler")
    np.testing.assert_allclose(snv["fitted"].transform(new), _snv(new), atol=1e-10)
    np.testing.assert_allclose(scaler["fitted"].mean_, _snv(X).mean(axis=0), atol=1e-10)
    assert isinstance(target["fitted"], MinMaxScaler)


def test_several_tables_are_not_one_matrix():
    X, y, new = _data()
    recipe = [KFold(3), {"branch": {"raw": [Ridge()], "flat": [SNV(), Ridge()]}}, {"merge": "predictions"}, Ridge()]
    result = nirs4all.run(recipe, (X, y), verbose=0)
    raw, flat, last = nirs4all.transform(result, new)
    np.testing.assert_allclose(raw.values, new)
    np.testing.assert_allclose(flat.values, _snv(new), atol=1e-10)
    assert (raw.branch, flat.branch, last.values.shape) == ("raw", "flat", (3, 2))
    with pytest.raises(ValueError, match="nirs4all.transform"):
        NIRSPipeline.from_result(result).transform(new)
