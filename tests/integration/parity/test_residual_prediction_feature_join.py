"""Branch model predictions become native OOF features for ResidualModel."""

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
@pytest.mark.parametrize("gate", [False, "auto"])
def test_residual_after_prediction_feature_join_is_oof_safe_and_replays(tmp_path, gate) -> None:
    source = dataset_path("regression")
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"branch": [
            [StandardScaler(), {"model": Ridge(alpha=0.5)}],
            [MinMaxScaler(), {"model": Ridge(alpha=1.0)}],
        ]},
        {"merge": "predictions"},
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=gate,
                                rli_threshold=1.0 if gate == "auto" else 0.0)},
    ]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert np.isfinite(native.best_rmse)
    if gate == "auto":  # The threshold closes the gate: the base model answers alone.
        (base,) = native.filter(model_name="PLSRegression", partition="test", fold_id="final")
        np.testing.assert_array_equal(np.ravel(native.final["y_pred"]), np.ravel(base["y_pred"]))
    archive = native.export(tmp_path / "residual_prediction_features.n4a")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    targets = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay = nirs4all.predict(archive, features)
    replay_rmse = np.sqrt(np.mean((targets - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    native.close()


@pytest.mark.parity
def test_residual_prediction_feature_join_without_splitter_uses_training_only_oof(tmp_path) -> None:
    source = dataset_path("regression")
    pipeline = [
        {"branch": [
            [StandardScaler(), {"model": Ridge(alpha=0.5)}],
            [MinMaxScaler(), {"model": Ridge(alpha=1.0)}],
        ]},
        {"merge": "predictions"},
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=False)},
    ]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False,
        save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert np.isfinite(native.best_rmse)
    dataset = DatasetConfigs(source).get_dataset_at(0)
    val_rows = [row for row in native.predictions.filter_predictions(partition="val") if row["model_id"] == native.best["model_id"]]
    fold_rows = [row for row in val_rows if str(row["fold_id"]).removeprefix("fold").isdigit()]
    assert len(fold_rows) == 2
    left, right = (set(row["sample_indices"]) for row in fold_rows)
    train = set(dataset.index_column("sample", {"partition": "train"}))
    assert left and right and left.isdisjoint(right) and left | right == train
    for row in fold_rows:
        points = np.asarray(row["y_pred"])
        assert points.size == len(row["sample_indices"]) and np.isfinite(points).all()
    features = dataset.x({"partition": "test"}, layout="2d")
    targets = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay = nirs4all.predict(native.export(tmp_path / "unsplit_prediction_features.n4a"), features)
    replay_rmse = np.sqrt(np.mean((targets - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    native.close()
