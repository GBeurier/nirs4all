"""PyTorch models run every declared epoch, and a declared patience says that it has no effect."""

import warnings

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all

torch = pytest.importorskip("torch")
from nirs4all.utils.backend import framework  # noqa: E402

pytestmark = pytest.mark.torch
TRAINING_ROWS: list[int] = []


class _Small(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(width, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))

    def forward(self, x):
        if self.training:
            TRAINING_ROWS.append(len(x))
        return self.net(x)


@framework("pytorch")
def small_network(input_shape, params=None):
    return _Small(int(np.prod(input_shape)))


def _train(tmp_path, controls):
    rng = np.random.default_rng(9)
    X, new = rng.normal(size=(30, 5)), rng.normal(size=(6, 5))
    y = X[:, 1] + rng.normal(size=30)
    TRAINING_ROWS.clear()
    pipeline = [KFold(3), {"model": small_network, "train_params": {"epochs": 20, "batch_size": 10, "lr": 0.05, **controls}}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with nirs4all.run(pipeline, (X, y), verbose=0, save_charts=False, random_state=0, gpu_devices=[], workspace_path=tmp_path / "run") as result:
            predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=new).y_pred
    return np.ravel(predicted), sum(TRAINING_ROWS), [str(item.message) for item in caught if "patience" in str(item.message)]


def test_patience_of_a_torch_model_warns_that_every_epoch_runs(tmp_path):
    plain, plain_rows, silent = _train(tmp_path / "plain", {})
    patient, patient_rows, messages = _train(tmp_path / "patience", {"patience": 1})
    # Three folds of 20 training rows and the final fit on 30, for 20 epochs.
    assert plain_rows == patient_rows == 20 * (3 * 20 + 30)
    np.testing.assert_array_equal(patient, plain)
    assert silent == []
    assert len(messages) == 1 and "has no effect" in messages[0]
