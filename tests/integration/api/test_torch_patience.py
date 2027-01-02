"""PyTorch models start from the weights that they are given, and run every declared epoch unless `patience` stops them."""

import copy
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

torch = pytest.importorskip("torch")
  # noqa: E402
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
        with nirs4all.run(pipeline, (X, y), verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "run") as result:
            predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=new).predicted
    return np.ravel(predicted), sum(TRAINING_ROWS), [str(item.message) for item in caught if "patience" in str(item.message).replace(__name__, "")]


def test_patience_stops_the_training_of_a_torch_model(tmp_path):
    _, plain_rows, silent = _train(tmp_path / "plain", {})
    _, patient_rows, messages = _train(tmp_path / "patience", {"patience": 1})
    # Three folds of 20 training rows and the final fit on 30, for 20 epochs.
    assert 0 < patient_rows < plain_rows == 20 * (3 * 20 + 30)
    assert silent == messages == []


def test_a_trained_network_gives_a_warning_and_given_initial_weights_do_not(tmp_path):
    """Every fold starts from the weights of the network, and these saw the validation rows of the fold."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=60)).astype(np.float32)

    def run(network, *splitter):
        name = f"run{len(list(tmp_path.iterdir()))}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = nirs4all.run([*splitter, {"model": network, "train_params": {"epochs": 60 if splitter else 300, "lr": 0.01}}], (X, y),
                                  verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / name)
        score = result.best.score()
        result.close()
        return score, [str(item.message) for item in caught if "trained before this run" in str(item.message)]

    network = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.BatchNorm1d(64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    with torch.no_grad():
        network[0].weight.mul_(0.5)  # Initial weights that the user chose.
    fresh, silent = run(network, KFold(3))
    assert silent == run(network)[1] == []  # The first run did not train the object of the user.

    fitted = copy.deepcopy(network)
    optimizer = torch.optim.Adam(fitted.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(fitted(torch.from_numpy(X)).ravel(), torch.from_numpy(y)).backward()
        optimizer.step()
    seen, messages = run(fitted, KFold(3))
    assert len(messages) == 1 and "Sequential" in messages[0]
    assert seen < 0.7 * fresh  # The score that the warning is about.

    stepped, normalized = copy.deepcopy(network), copy.deepcopy(network)
    stepped.eval()(torch.from_numpy(X)).sum().backward()
    normalized(torch.from_numpy(X))
    for trained in (stepped, normalized):
        assert len(run(trained, KFold(3))[1]) == 1


def test_choices_before_a_network_keep_its_layers_and_weights(tmp_path):
    """With a learning rate of zero, each choice gives the output of the given network on its own scaled rows."""
    rng = np.random.default_rng(1)
    X = (3 * rng.normal(size=(40, 5)) + 2).astype(np.float32)
    y = X[:, 0] / 3 + 1
    line = LinearRegression().fit(StandardScaler().fit_transform(X[:30]), y[:30])
    network = torch.nn.Sequential(torch.nn.Linear(5, 1))
    with torch.no_grad():  # A network that is right for standardized rows, so that choice wins.
        network[0].weight.copy_(torch.tensor(line.coef_[None], dtype=torch.float32))
        network[0].bias.fill_(float(line.intercept_))
    model = {"model": network, "train_params": {"epochs": 1, "lr": 0.0}}

    def run(steps, name):
        return nirs4all.run([KFold(3), *steps], (X, y, {"train": 30}), verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / name)

    final = run([{"_or_": [MinMaxScaler(), StandardScaler()]}, model], "scalers").best
    expected = line.predict(StandardScaler().fit(X[:30]).transform(X[final.predictions("test").positions]))
    np.testing.assert_allclose(np.ravel(final.predictions("test").predicted), expected, atol=1e-5)
