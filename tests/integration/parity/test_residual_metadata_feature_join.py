"""A metadata feature join feeds both stages of the native residual graph."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel

from ._datasets import dataset_path


@pytest.mark.parity
def test_residual_after_metadata_feature_join_refits_and_replays(tmp_path) -> None:
    source = dataset_path("with_metadata")
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"branch": {"by_metadata": "group", "steps": [StandardScaler()]}},
        {"merge": "concat"},
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=False)},
    ]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert np.isfinite(native.best_rmse)
    archive = native.export(tmp_path / "residual_metadata_concat.n4a")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    train_groups = np.asarray(dataset.metadata_column("group", {"partition": "train"})).astype(str)
    features = dataset.x({"partition": "test"}, layout="2d")
    metadata = dataset.metadata_column("group", {"partition": "test"})
    replay = nirs4all.predict(archive, {"X": features, "metadata": {"group": metadata}})
    targets = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay_rmse = np.sqrt(np.mean((targets - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    with pytest.raises((ValueError, RuntimeError), match="metadata|group"):
        nirs4all.predict(archive, features)
    native.close()
