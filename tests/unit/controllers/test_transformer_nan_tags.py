"""Missing-value aware operators receive the original NaNs under modern sklearn."""
import numpy as np
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.controllers.transforms.transformer import TransformerMixinController


def test_modern_nan_tags_are_respected():
    assert TransformerMixinController._allows_nan(MissingIndicator())
    assert TransformerMixinController._allows_nan(SimpleImputer())
    assert TransformerMixinController._allows_nan(StandardScaler())
    assert not TransformerMixinController._allows_nan(Ridge())

    class LegacyOperator:
        def _more_tags(self):
            return {"allow_nan": True}

    assert TransformerMixinController._allows_nan(LegacyOperator())


def test_missing_indicator_sees_actual_nan_values_and_replays(tmp_path):
    X = np.arange(80, dtype=np.float32).reshape(20, 4)
    X[::2, 0] = np.nan
    X[::3, 2] = np.nan
    y = np.isnan(X[:, 0]).astype(float) + 2 * np.isnan(X[:, 2]) + np.linspace(0, .1, 20)
    data = {"train_x": X, "train_y": y, "na_policy": "ignore"}
    workspace = tmp_path / "workspace"
    with nirs4all.run([MissingIndicator(), Ridge()], data, workspace_path=workspace,
                      engine="dag-ml", verbose=0, save_charts=False) as result:
        row, = result.predictions.filter_predictions(partition="train", fold_id="final", load_arrays=True)
        chain_id = row["chain_id"]
        np.testing.assert_array_equal(row["sample_indices"], np.arange(len(X)))
        # The IO-backed SpectroDataset materializes target storage as float32.
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y.astype(np.float32))
    indicator = MissingIndicator().fit(X)
    expected = Ridge().fit(indicator.transform(X), y).predict(indicator.transform(X))
    order = np.random.default_rng(54).permutation(len(X))
    ids = [f"specimen-{i}" for i in order]
    actual = nirs4all.predict(chain_id=chain_id, workspace_path=workspace, data={"X": X[order], "sample_ids": ids},
                              trust_host_state=True, verbose=0)
    np.testing.assert_array_equal(actual.sample_ids, ids)
    np.testing.assert_allclose(np.asarray(actual.y_pred).ravel(), expected[order], rtol=0, atol=1e-6)
