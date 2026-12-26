"""Names of exported models, and the messages for two common mistakes."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

RNG = np.random.default_rng(0)
X = RNG.normal(size=(40, 12))
Y = X[:, 0] + 0.1 * RNG.normal(size=40)


def _run(*steps, **options):
    return nirs4all.run([*steps, KFold(3), {"model": PLSRegression(2)}], (X, Y), verbose=0, save_charts=False, **options)


@pytest.mark.parametrize("stored", [True, False])
def test_two_versions_of_a_model_keep_two_files(tmp_path, stored):
    options = {"workspace_path": tmp_path / "workspace"} if stored else {"save_artifacts": False}
    with _run(**options) as result:
        for name, written in [("model_v1.2", "model_v1.2.n4a"), ("model_v1.3", "model_v1.3.n4a"), ("model", "model.n4a"), ("other.n4a", "other.n4a")]:
            path = result.export(tmp_path / name)
            assert path == tmp_path / written
            np.testing.assert_allclose(nirs4all.predict(path, X).y_pred.ravel(), PLSRegression(2).fit(X, Y).predict(X).ravel(), rtol=1e-6)
        for name in ("model.pkl", "model.joblib", "model.n4a.py"):
            with pytest.raises(RuntimeError, match="'model.n4a'"):
                result.export(tmp_path / name)
    assert {path.name for path in tmp_path.glob("*.*")} == {"model_v1.2.n4a", "model_v1.3.n4a", "model.n4a", "other.n4a"}


def test_calibration_without_samples_names_the_partitions():
    dataset = SpectroDataset("small")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(Y)
    with pytest.raises(ValueError, match="No sample matches .*'calibration'.* are: train"):
        nirs4all.calibrate(PLSRegression(2).fit(X, Y), dataset, selector={"partition": "calibration"})


def test_an_augmentation_list_shows_the_dictionary_to_write():
    with pytest.raises(ValueError, match="needs at least one augmenter in `transformers`"):
        _run({"sample_augmentation": [StandardScaler()]})
