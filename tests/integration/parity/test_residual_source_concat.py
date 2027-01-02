"""ResidualModel after a shared by-source preprocessing and concat merge."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel

from ._datasets import dataset_path


def _assert_replay_matches_training(native, replayed: np.ndarray, targets: np.ndarray) -> None:
    """The archive replays the refit model's own test predictions, at float32 accuracy.

    These residual models predict the 6453 float32 features of three concatenated sources
    through large cancelling partial sums. Replayed and training-time predictions of the same
    refit model differ by float32 ulps of those sums: multiples of 2**-13, at most 2**-11
    (4.9e-4), with 1 and with 4 BLAS threads on the reference machine. The RMSE difference
    that follows is 0.3e-5 to 1.8e-5 depending on the thread count and the CPU, so an
    absolute 1e-5 (7e-7 relative) held on some machines only. Compare the predictions within
    2**-10 and the RMSE at 1e-5 relative.
    """
    stored = np.asarray(native.best.predictions("test").predicted).ravel()
    assert replayed.shape == stored.shape == targets.shape
    np.testing.assert_allclose(replayed, stored, rtol=0, atol=2.0**-10)
    assert np.sqrt(np.mean((targets - replayed) ** 2)) == pytest.approx(native.best.score("test.rmse"), rel=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("source_style", ["shared", "distinct"])
def test_residual_after_by_source_concat_refit_and_replay(tmp_path, source_style: str) -> None:
    """Both residual stages apply source-local X transforms within each fold."""
    source = dataset_path("multi_distinct")
    source_steps = (
        [roles.SNV()]
        if source_style == "shared" else {
            "source_0": [roles.SNV()],
            "source_1": [StandardScaler()],
            "source_2": [MinMaxScaler()],
        }
    )
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"branch": {"by_source": True, "steps": source_steps}},
        {"merge": "concat"},
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate=False)},
    ]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    assert np.isfinite(native.best.score("test.rmse"))
    archive = native.export(tmp_path / "residual_by_source.n4a")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = {"X": dataset.x({"partition": "test"}, layout="2d", concat_source=False)}
    targets = np.asarray(dataset.y({"partition": "test"})).ravel()
    replay = nirs4all.predict(archive, features)
    _assert_replay_matches_training(native, np.asarray(replay.predicted).ravel(), targets)
    native.close()


