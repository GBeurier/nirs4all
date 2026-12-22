import json

import numpy as np
import pytest
from sklearn.decomposition import SparseCoder
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.bool_])
def test_numeric_array_roundtrip_retains_shape_and_dtype(dtype):
    original = np.array([[0, 1], [1, 0]], dtype=dtype)
    payload = json.loads(json.dumps(serialize_component(original)))
    restored = deserialize_component(payload, strict_imports=True)
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == original.dtype
    np.testing.assert_array_equal(restored, original)


def test_old_list_configs_still_deserialize_with_array_type_hint():
    restored = deserialize_component([[1., 0.], [0., 1.]], infer_type=np.ndarray)
    assert isinstance(restored, np.ndarray)
    np.testing.assert_array_equal(restored, np.eye(2))


def test_sparse_coder_instance_survives_pipeline_serialization_and_replay(tmp_path, monkeypatch):
    x = np.random.default_rng(90).normal(size=(32, 4))
    y = x[:, 0] + x[:, 1] * .2
    coder = SparseCoder(dictionary=np.eye(4), transform_n_nonzero_coefs=2)
    restored = deserialize_component(json.loads(json.dumps(serialize_component(coder))), strict_imports=True)
    assert isinstance(restored.dictionary, np.ndarray) and restored.dictionary.dtype == coder.dictionary.dtype
    np.testing.assert_array_equal(restored.dictionary, coder.dictionary)
    expected = coder.transform(x)
    np.testing.assert_allclose(restored.transform(x), expected)
    model = Ridge().fit(expected, y)
    pipeline = deserialize_component(json.loads(json.dumps(serialize_component([coder, Ridge()]))), strict_imports=True)
    with nirs4all.run(
        pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "project",
        verbose=0, save_charts=False, save_artifacts=True,
    ) as result:
        (row,) = result.predictions.filter_predictions(partition="train", fold_id="final", load_arrays=True)
        indices = np.asarray(row["sample_indices"])
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(x)))
        np.testing.assert_allclose(np.ravel(row["y_pred"]), model.predict(expected)[indices], atol=1e-5)
        chain_id = row["chain_id"]

    def no_fit(*args, **kwargs):
        raise AssertionError("Cold SparseCoder replay attempted to fit")

    monkeypatch.setattr(Ridge, "fit", no_fit)
    order = np.arange(len(x))[::-1]
    ids = [f"probe.{index}" for index in order]
    cold = nirs4all.predict(
        data={"X": x[order], "sample_ids": ids}, chain_id=chain_id, workspace_path=tmp_path / "project",
        trust_host_state=True, verbose=0,
    )
    assert cold.sample_ids == ids
    np.testing.assert_allclose(np.ravel(cold.y_pred), model.predict(expected)[order], atol=1e-5)
