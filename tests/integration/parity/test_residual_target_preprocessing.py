"""Target preprocessing before ResidualModel remains scoped to its base model."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel

from ._datasets import dataset_path


@pytest.mark.parity
@pytest.mark.parametrize("target_chain", [False, True])
def test_residual_target_preprocessing_refit_and_replay(tmp_path, target_chain: bool) -> None:
    """DAG applies the target preprocessing prefix once to the base target."""
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"y_processing": StandardScaler()},
        *([{"y_processing": MinMaxScaler()}] if target_chain else []),
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=False)},
    ]
    source = dataset_path("regression")
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    assert np.isfinite(native.best.score("test.rmse"))
    archive = native.export(tmp_path / "residual_y_preprocessing.n4a")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    expected = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    assert np.sqrt(np.mean((expected - np.asarray(replay.predicted).ravel()) ** 2)) == pytest.approx(native.best.score("test.rmse"), abs=1e-5)
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("merge_mode", ["features", "all", "selected"])
def test_residual_after_duplication_feature_merge_refit_and_replay(tmp_path, merge_mode: str) -> None:
    """Reuse the fold-local feature-merge transformer before both residual stages."""
    branches = (
        [[StandardScaler(), {"model": Ridge(alpha=0.1)}], [MinMaxScaler(), {"model": Ridge(alpha=1.0)}]]
        if merge_mode == "all" else [[StandardScaler()], [MinMaxScaler()]]
    )
    merge = {"features": [0]} if merge_mode == "selected" else merge_mode
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"branch": branches},
        {"merge": merge},
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=False)},
    ]
    source = dataset_path("regression")
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native-branch", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    assert np.isfinite(native.best.score("test.rmse"))
    archive = native.export(tmp_path / "residual_branch_features.n4a")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    expected = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    assert np.sqrt(np.mean((expected - np.asarray(replay.predicted).ravel()) ** 2)) == pytest.approx(native.best.score("test.rmse"), abs=1e-5)
    native.close()
