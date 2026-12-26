"""Channel-local transforms retain numerical meaning before 2D materialization."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


@pytest.mark.parametrize("with_cv", [False, True])
def test_public_export_replay_matches_channel_local_oracle(tmp_path, with_cv):
    import nirs4all
    from nirs4all.data import SpectroDataset

    rng = np.random.default_rng(314159)
    X = rng.normal(size=(42, 8)) * np.arange(1, 9)
    y = X @ rng.normal(size=8)
    new_X = rng.normal(size=(7, 8))
    dataset = SpectroDataset("channels")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    # Compare identical public storage precision, not float64 inputs against
    # the dataset's default float32 spectral materialization.
    X = dataset.x({"partition": "train"}, layout="2d")
    y = np.asarray(dataset.y({"partition": "train"}), dtype=float).ravel()
    new_X = new_X.astype(X.dtype)
    base = MinMaxScaler().fit(X)
    raw = base.transform(X)
    raw_new = base.transform(new_X)
    chains = [PCA(n_components=2), make_pipeline(StandardScaler(), PCA(n_components=2))]
    fitted = [chain.fit(raw, y) for chain in chains]
    expected_model = Ridge().fit(np.hstack([chain.transform(raw) for chain in fitted]), y)
    expected = expected_model.predict(np.hstack([chain.transform(raw_new) for chain in fitted]))
    pipeline = [MinMaxScaler(), {"feature_augmentation": [StandardScaler()]}, PCA(n_components=2)]
    if with_cv:
        pipeline.append(KFold(n_splits=3))
    result = nirs4all.run(
        [*pipeline, Ridge()],
        dataset, workspace_path=tmp_path / "workspace", verbose=0, save_charts=False,
    )
    try:
        assert bool(np.isfinite(result.cv_best_score)) is with_cv
        archive = result.export(tmp_path / "channels.n4a")
        prediction = nirs4all.predict(archive, new_X)
        np.testing.assert_allclose(np.asarray(prediction.y_pred).ravel(), expected, rtol=5e-6, atol=1e-4)
    finally:
        result.close()
