"""The array that a network receives, for each way to put columns side by side in a recipe."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.hosts.networks import Network
from nirs4all.utils.backend import framework

torch = pytest.importorskip("torch")
from nirs4all.hosts.pytorch import TorchNetwork  # noqa: E402

_RNG = np.random.default_rng(6)
X = _RNG.normal(2, 1, size=(24, 10))
Z = _RNG.normal(-1, 2, size=(24, 4))
Y = X[:, 3] - X[:, 7]
NEW = slice(0, 5)
SEEN: list[np.ndarray] = []
SHAPES: list[tuple[int, ...]] = []
S, M = StandardScaler, MinMaxScaler


class Seen(torch.nn.Module):
    """Keeps the rows that it reads."""

    def __init__(self, count):
        super().__init__()
        self.layer = torch.nn.Linear(count, 1)

    def forward(self, x):
        SEEN.append(x.detach().numpy().copy())
        return self.layer(x.reshape(len(x), -1))


@framework("pytorch")
def seen(input_shape, params):
    SHAPES.append(tuple(input_shape))
    return Seen(int(np.prod(input_shape)))


def views(*operators, action="extend"):
    return {"feature_augmentation": list(operators), "action": action}


def scaled(scaler, x=X):
    return scaler().fit(x).transform(x[NEW])


def recipe(*steps, model=seen, **options):
    return [*steps, KFold(2), {"model": model, "train_params": {"epochs": 1}, **options}]


def network(result, x=X):
    """What the final network of a run reads for the first rows."""
    SEEN.clear()
    nirs4all.predict(result, {"test_x": [part[NEW] for part in x]} if isinstance(x, list) else x[NEW])
    return SEEN[-1]


def side(*blocks):
    return np.hstack(blocks)[:, None]


RAW = X[NEW]
TWO = [X, Z]
STACKED = np.stack([RAW, scaled(S), scaled(M)], axis=1)
CASES = {
    "views": (X, [views(S(), M())], STACKED),
    "views without the first one": (X, [views(S(), M(), action="replace")], STACKED[:, 1:]),
    "a step on each view": (X, [views(S(), M()), S()], np.stack([scaled(S), scaled(S), scaled(S)], axis=1)),
    "views of two sources": (TWO, [views(S(), M())], np.concatenate([STACKED, np.stack([Z[NEW], scaled(S, Z), scaled(M, Z)], axis=1)], axis=2)),
    "stacked sources": ([X, X**2], [{"merge": {"sources": "stack"}}], np.stack([RAW, RAW**2], axis=1)),
    "two sources": ([X, X**2], [], side(RAW, RAW**2)),
    "joined sources": ([X, X**2], [{"merge": {"sources": "concat"}}], side(RAW, RAW**2)),
    "concat_transform": (X, [{"concat_transform": [S(), M()]}], side(scaled(S), scaled(M))),
    "merged branches": (X, [{"branch": [[S()], [M()]]}, {"merge": "features"}], side(scaled(S), scaled(M))),
}


@pytest.mark.parametrize("name", CASES)
def test_the_views_are_channels_and_joined_columns_are_one_line(name):
    """The table of the page on preprocessing."""
    x, steps, expected = CASES[name]
    SEEN.clear()
    SHAPES.clear()
    result = nirs4all.run(recipe(*steps), (x, Y))
    assert {rows.shape[1:] for rows in SEEN} == set(SHAPES) == {expected.shape[1:]}
    np.testing.assert_allclose(network(result, x), expected, atol=1e-5)
    assert not [text for text in result.warnings if "channel" in text]


def test_views_of_several_widths_are_one_line_and_the_run_says_it():
    result = nirs4all.run(recipe(views(S(), PCA(3))), (X, Y))
    assert network(result).shape == (5, 1, 23)
    said, = [text for text in result.warnings if "channel" in text]
    assert "views of one width, and theirs are 10, 10, 3" in said


def test_a_saved_network_predicts_and_learns_again_on_the_same_channels(tmp_path):
    result = nirs4all.run(recipe(views(S(), M())), (X, Y))
    file = result.export(tmp_path / "channels.n4a")
    SEEN.clear()
    found = nirs4all.predict(file, X[NEW])
    np.testing.assert_allclose(SEEN[-1], STACKED, atol=1e-5)
    np.testing.assert_array_equal(np.ravel(found.predicted), np.ravel(nirs4all.predict(result, X[NEW]).predicted))
    SEEN.clear()
    nirs4all.retrain(file, (X[:20], Y[:20]))
    assert {rows.shape[1:] for rows in SEEN} == {(3, 10)}


@framework("pytorch")
def first_channels(input_shape, params):
    """A network of a search, which takes the number of channels from the recipe."""
    SHAPES.append(tuple(input_shape))
    return torch.nn.Sequential(torch.nn.Conv1d(input_shape[0], params["filters"], 3), torch.nn.Flatten(), torch.nn.Linear(params["filters"] * (input_shape[1] - 2), 1))


@pytest.mark.parametrize("layout, shape", [(None, (3, 10)), ("3d", (3, 10))])
def test_a_search_builds_its_networks_for_these_channels(layout, shape):
    SHAPES.clear()
    options = {"finetune_params": {"sampler": "grid", "model_params": {"filters": [2, 4]}}, **({"force_layout": layout} if layout else {})}
    nirs4all.run(recipe(views(S(), M()), model=first_channels, **options), (X, Y))
    assert set(SHAPES) == {shape}


LAYOUTS = {
    "2d": STACKED.reshape(5, 30),
    "2d_interleaved": np.swapaxes(STACKED, 1, 2).reshape(5, 30),
    "3d": STACKED,
    "3d_transpose": np.swapaxes(STACKED, 1, 2),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_force_layout_gives_the_array_of_its_name(layout):
    SHAPES.clear()
    result = nirs4all.run(recipe(views(S(), M()), force_layout=layout), (X, Y))
    np.testing.assert_allclose(network(result), LAYOUTS[layout], atol=1e-5)
    assert set(SHAPES) == {LAYOUTS[layout].shape[1:]}


def test_an_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="`force_layout` is 2d, 2d_interleaved, 3d or 3d_transpose, and not '4d'"):
        nirs4all.run(recipe(force_layout="4d"), (X, Y))


# A network alone: the rows with three views, as Core sends them.

FLAT = np.hstack([X, 2 * X, 3 * X])
CHANNELS = np.stack([X, 2 * X, 3 * X], axis=1).astype(np.float32)
VIEWS = [[10, 10, 10]]


@pytest.mark.parametrize("layers, expected, says", [
    (lambda: (torch.nn.Conv1d(3, 2, 3), torch.nn.Flatten(), torch.nn.Linear(16, 1)), CHANNELS, False),
    (lambda: (torch.nn.LazyConv1d(2, 3), torch.nn.Flatten(), torch.nn.Linear(16, 1)), CHANNELS, False),
    (lambda: (torch.nn.Conv1d(1, 2, 3), torch.nn.Flatten(), torch.nn.Linear(56, 1)), FLAT[:, None], True),
    (lambda: (torch.nn.Linear(30, 1),), FLAT, False),
], ids=["three channels", "lazy", "one channel", "table"])
def test_the_layers_of_a_torch_object_say_what_it_reads(layers, expected, says):
    _check_object(TorchNetwork, torch.nn.Sequential(*layers()), expected, says)


def _check_object(library: type[Network], model, expected, says):
    """Fit the object, store it and predict, and compare the rows that reach it."""
    import base64
    import pickle

    import cloudpickle

    made = library("net", {"template": base64.b64encode(cloudpickle.dumps(model)).decode(), "epochs": 1})
    read = []
    train = made._train
    made._train = lambda network, rows, watch: read.append(rows[0]) or train(network, rows, watch)
    made.fit(FLAT, Y, views=VIEWS)
    del made._train
    np.testing.assert_allclose(read[0], expected, rtol=1e-6)
    assert (made._run_note is not None) is says
    again = pickle.loads(pickle.dumps(made))
    np.testing.assert_allclose(again._layout(FLAT), expected, rtol=1e-6)
    np.testing.assert_allclose(again.predict(FLAT), made.predict(FLAT), rtol=1e-5)


def test_a_trained_network_reads_the_views_as_channels():
    import pickle

    from nirs4all.hosts.trained import TrainedNetwork

    model = torch.nn.Sequential(torch.nn.Conv1d(3, 2, 3), torch.nn.Flatten(), torch.nn.Linear(16, 1)).eval()
    with torch.no_grad():
        expected = model(torch.from_numpy(CHANNELS)).numpy()
    made = TrainedNetwork(TorchNetwork, model).on_views(FLAT, VIEWS)
    for network_read in (made, pickle.loads(pickle.dumps(made))):
        np.testing.assert_allclose(network_read.transform(FLAT), expected, rtol=1e-6)
    assert made.note is None


@pytest.mark.parametrize("shape, expected, says", [
    ((10, 3), np.swapaxes(CHANNELS, 1, 2), False), ((30, 1), FLAT[..., None], True), ((30,), FLAT, False), (None, np.swapaxes(CHANNELS, 1, 2), False),
], ids=["three channels", "one channel", "table", "no input"])
def test_the_input_of_a_keras_object_says_what_it_reads(shape, expected, says):
    keras = pytest.importorskip("tensorflow").keras
    from nirs4all.hosts.tensorflow import TensorFlowNetwork

    given = [] if shape is None else [keras.layers.Input(shape)]
    layers = [keras.layers.Dense(1)] if shape == (30,) else [keras.layers.Conv1D(2, 3), keras.layers.Flatten(), keras.layers.Dense(1)]
    _check_object(TensorFlowNetwork, keras.Sequential([*given, *layers]), expected, says)


@pytest.mark.parametrize("layout", [None, *LAYOUTS])
@pytest.mark.parametrize("library", ["tensorflow", "jax"])
def test_keras_and_flax_factories_read_the_channels_last(library, layout, monkeypatch):
    pytest.importorskip(library)
    if library == "jax":
        pytest.importorskip("flax")
        from nirs4all.hosts.jax import JaxNetwork as Chosen
    else:
        from nirs4all.hosts.tensorflow import TensorFlowNetwork as Chosen
    expected = {"2d": FLAT, "2d_interleaved": np.swapaxes(CHANNELS, 1, 2).reshape(len(X), 30), "3d": CHANNELS}.get(layout, np.swapaxes(CHANNELS, 1, 2))
    read = []
    monkeypatch.setattr(Chosen, "_new", lambda self: read.append(self.shape))
    monkeypatch.setattr(Chosen, "_train", lambda self, network, rows, watch: read.append(rows[0]))
    Chosen("net", {"force_layout": layout}).fit(FLAT, Y, views=VIEWS)
    assert read[0] == expected.shape[1:]
    np.testing.assert_allclose(read[1], expected, rtol=1e-6)
