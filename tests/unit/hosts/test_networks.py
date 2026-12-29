"""Networks in a run of Core. Each test trains the same network by hand on the rows of each fold, and compares."""

from __future__ import annotations

import importlib
import io
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from nirs4all_core._dataset import dataset as io_dataset
from nirs4all_core._native_pipeline import NativePipeline, run_pipeline
from nirs4all_core._sklearn_host import SklearnHost

import nirs4all
from nirs4all.hosts import PythonHost
from nirs4all.utils.backend import framework

torch = pytest.importorskip("torch")
from sklearn.feature_selection import SelectKBest, f_regression  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from nirs4all.hosts import pytorch  # noqa: E402
from nirs4all.hosts.networks import Network, NetworkHost  # noqa: E402
from nirs4all.hosts.pytorch import TorchHost  # noqa: E402
from nirs4all.operators.models.residual import ResidualModel  # noqa: E402

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

ROWS = 24
_RNG = np.random.default_rng(3)
X = _RNG.normal(size=(ROWS, 6))
Y = X @ _RNG.normal(size=6) + 2
CLASSES = np.where(X[:, 0] + X[:, 1] > 0, 7, 3)
FOLDS = [([i for i in range(ROWS) if i % 3 != k], [i for i in range(ROWS) if i % 3 == k]) for k in range(3)]
SEEN: list[np.ndarray] = []


@framework("pytorch")
def line(input_shape, params):
    """A line with weights of 0, so that a training on all rows at once has one result."""
    layer = torch.nn.Linear(int(np.prod(input_shape)), params.get("outputs", 1))
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    return torch.nn.Sequential(torch.nn.Flatten(), layer)


@framework("pytorch")
class Watched(torch.nn.Module):
    """Keeps the rows that it reads, and learns with a dropout."""

    def __init__(self, input_shape, width=8):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(int(np.prod(input_shape)), width), torch.nn.Tanh(), torch.nn.Dropout(0.2), torch.nn.Linear(width, 1))

    def forward(self, x):
        SEEN.append(x.detach().reshape(len(x), -1).numpy().copy())
        return self.layers(x)


def data(y=Y):
    task = "classification" if y.dtype.kind in "iU" else "regression"
    return io_dataset({"spectra": X}, y=y, task_type=task, representations={"spectra": "tabular_numeric"}, sample_ids=[f"r{row}" for row in range(ROWS)],
                      fold_ids=[f"f{row % 3}" for row in range(ROWS)])


def run(steps, y=Y):
    return run_pipeline(data(y), steps, host=PythonHost((TorchHost(), SklearnHost())))


def held_out(result):
    block = next(block["predictions"] for block in result.outcome["oof_averages"] if block["predictions"]["fold_id"] == "avg")
    rows = {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}
    return np.array([rows[f"r{row}"] for row in range(ROWS)])


def predicted(result, x=X):
    return np.array(result.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def descent(x, y, epochs, rate, start=None):
    """Gradient descent on the mean squared error, from weights of 0 or from those of `start`, in the precision of the network."""
    x, y = np.column_stack([x, np.ones(len(x))]).astype(np.float32), y.astype(np.float32)
    weights = np.zeros(x.shape[1], dtype=np.float32) if start is None else start.weights.copy()
    for _ in range(epochs):
        weights -= np.float32(rate) * 2 / len(y) * x.T @ (x @ weights - y)

    def predict(new):
        return np.column_stack([new, np.ones(len(new))]) @ weights

    predict.weights = weights
    return predict


OPTIONS = {"epochs": 30, "verbose": 1, "batch_size": 64, "optimizer": "SGD", "lr": 0.05}


@pytest.mark.parametrize("network", ["factory", "object"])
def test_a_network_learns_the_rows_of_each_fold(network):
    model = line if network == "factory" else line((1, 6), {})
    result = run([StandardScaler(), {"model": model, "params": OPTIONS}])
    expected = np.empty(ROWS)
    for train, held in FOLDS:
        scaler = StandardScaler().fit(X[train])
        expected[held] = descent(scaler.transform(X[train]), Y[train], 30, 0.05)(scaler.transform(X[held]))
    np.testing.assert_allclose(held_out(result), expected, atol=2e-5)
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(predicted(result), descent(scaler.transform(X), Y, 30, 0.05)(scaler.transform(X)), atol=2e-5)


@pytest.mark.parametrize("network", ["factory", "object"])
def test_the_final_network_starts_from_the_weights_of_the_named_fold(network):
    model = line if network == "factory" else line((1, 6), {})
    step = {"model": model, "params": OPTIONS, "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "epochs": 3}}
    result, cold = run([step]), run([{**step, "refit_params": {"epochs": 3}}])
    train = FOLDS[1][0]
    fold = descent(X[train], Y[train], 30, 0.05)
    np.testing.assert_allclose(predicted(result), descent(X, Y, 3, 0.05, start=fold)(X), atol=2e-5)
    np.testing.assert_allclose(predicted(cold), descent(X, Y, 3, 0.05)(X), atol=2e-5)
    np.testing.assert_array_equal(held_out(result), held_out(cold))  # Every fold starts from nothing.


def test_a_fold_without_a_class_gives_no_start():
    labels = np.where(np.arange(ROWS) % 3 == 0, 2, np.arange(ROWS) % 2)  # The class 2 is in the first fold only.
    step = {"model": line, "params": {"epochs": 1, "outputs": 3}, "refit_params": {"warm_start": True, "warm_start_fold": "fold0"}}
    with pytest.raises(ValueError, match="Choose a fold with every class"):
        run([step], labels)


def test_the_seed_of_each_fit_orders_its_batches():
    """The first weights and the batches of a training by hand with this seed give the same held-out numbers."""
    seeds = {}

    class Spy(PythonHost):
        def __call__(self, fields, x, y, state):
            call = json.loads(fields)
            if call["action"] == "fit":
                seeds[call["task"]["fold_id"]] = call["task"]["seed"]
            return super().__call__(fields, x, y, state)

    result = run_pipeline(data(), [{"model": Watched, "params": {"epochs": 4, "batch_size": 5, "lr": 0.01}}], host=Spy((TorchHost(), SklearnHost())))
    assert len(set(seeds.values())) == 4
    expected = np.empty(ROWS)
    for fold, (train, held) in enumerate(FOLDS):
        torch.manual_seed(seeds[f"fold:declared:{fold}"])
        network = Watched((1, 6))
        adam = torch.optim.Adam(network.parameters(), lr=0.01)
        rows = torch.utils.data.TensorDataset(torch.tensor(X[train][:, None], dtype=torch.float32), torch.tensor(Y[train][:, None], dtype=torch.float32))
        batches = torch.utils.data.DataLoader(rows, batch_size=5, shuffle=True)
        for _ in range(4):
            for x, y in batches:
                adam.zero_grad()
                torch.nn.functional.mse_loss(network(x), y).backward()
                adam.step()
        expected[held] = network.eval()(torch.tensor(X[held][:, None], dtype=torch.float32)).detach().numpy()[:, 0]
    np.testing.assert_allclose(held_out(result), expected, atol=1e-6)


def test_the_seed_of_core_repeats_a_run_and_leaves_the_generators_alone():
    steps = [{"model": Watched, "params": {"epochs": 3, "batch_size": 5}}]
    state = torch.get_rng_state()
    first, second = run(steps), run(steps)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(held_out(first), held_out(second))
    np.testing.assert_array_equal(predicted(first), predicted(second))
    other = run({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": steps, "root_seed": 5}})
    assert not np.array_equal(held_out(first), held_out(other))


@pytest.mark.parametrize("options", [{}, {"patience": 2}, {"validation_split": 0.25}])
def test_no_scored_row_reaches_a_fit(options):
    """The rows that stop a training early are rows of this training, and the held-out fold is not one of them."""
    host, fits = TorchHost(), []

    class Spy(TorchHost):
        def __call__(self, fields, x, y, state):
            call = json.loads(fields)
            SEEN.clear()
            answer = host(fields, x, y, state)
            if call["action"] == "fit":
                fits.append((call["task"]["fold_id"], np.concatenate(SEEN)))
            return answer

    run_pipeline(data(), [{"model": Watched, "params": {"epochs": 6, "batch_size": 5, **options}}], host=PythonHost((Spy(), SklearnHost())))
    assert len(fits) == 4
    for fold, read in fits:
        read = {tuple(row) for row in read}
        train = FOLDS[int(fold.rsplit(":", 1)[1])][0] if fold else range(ROWS)
        # Every row of the fit is read, to train or to watch, and no other row.
        assert read == {tuple(row) for row in X[list(train)].astype(np.float32)}


def test_the_rows_that_watch_stop_the_training():
    """Core draws them from the rows of the fit. The network stops with the weights that suit them best."""
    from nirs4all.hosts.pytorch import TorchNetwork

    def largest(watch):
        network = TorchNetwork(f"{__name__}.line", {**OPTIONS, "epochs": 200, "lr": 0.5, "patience": 3})
        network.seed = 1
        network.fit(X, Y, *([] if watch is None else [watch]))
        return np.abs(network.predict(X)).max()

    # The step is too long: the errors grow at each epoch, unless the best weights come back.
    assert largest(np.arange(5)) < 100
    assert not largest(None) < 100
    with pytest.raises(ValueError, match="`patience` needs rows"):
        run([{"model": line, "params": {"epochs": 2, "patience": 3, "validation_split": 0}}])


@pytest.mark.parametrize("labels", [CLASSES, np.where(CLASSES == 7, "ripe", "green")], ids=["numbers", "text"])
@pytest.mark.parametrize("outputs", [1, 2])
def test_a_classifier_gives_the_classes_of_the_user(labels, outputs):
    result = run([{"model": line, "params": {"epochs": 200, "batch_size": 64, "lr": 0.05, "outputs": outputs}}], labels)
    answer = result.predict(X)
    found = np.array(answer.get("labels") or answer["outputs"][0]["predictions"][0]["values"]).reshape(-1)
    assert np.mean(found == labels) > 0.9
    block, = answer["classification_probabilities"]
    shares = np.array(block["values"])
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    names = np.array(answer.get("class_labels") or [int(name) for name in block["class_labels"]])
    np.testing.assert_array_equal(names[shares.argmax(axis=1)], found)


class FirstBands(torch.nn.Module):
    """A line on the first bands."""

    def __init__(self, bands):
        super().__init__()
        self.bands, self.layer = bands, line((bands,), {})

    def forward(self, x):
        return self.layer(x.reshape(len(x), -1)[:, :self.bands])


@framework("pytorch")
def first_bands(input_shape, params):
    return FirstBands(params["bands"])


def test_a_search_changes_the_layers_and_the_training():
    """The score of each trial is that of its own network, trained by hand with its own rate."""
    space = {"sampler": "grid", "model_params": {"bands": [2, 6]}, "train_params": {"lr": [0.01, 0.05]}}
    result = run([{"model": first_bands, "params": OPTIONS, "finetune_params": space}])
    search = result._record["results"]["manifest"]["run"]["searches"][-1]
    expected = {}
    for bands, rate in itertools.product((2, 6), (0.01, 0.05)):
        errors = [descent(X[train, :bands], Y[train], 30, rate)(X[held, :bands]) - Y[held] for train, held in FOLDS]
        expected[bands, rate] = np.mean([np.sqrt(np.mean(error**2)) for error in errors])
    found = {(trial["params"]["bands"], trial["params"]["lr"]): trial["score"] for trial in search["trials"]}
    assert found == pytest.approx(expected, abs=1e-5)
    assert (search["params"]["bands"], search["params"]["lr"]) == min(expected, key=expected.get)


BATCHES: list[int] = []


class Counted(torch.nn.BatchNorm1d):
    """Keeps the number of rows of each batch that it learned from."""

    def forward(self, x):
        answer = super().forward(x)
        if self.training:
            BATCHES.append(len(x))
        return answer


@framework("pytorch")
def normalized(input_shape, params):
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(int(np.prod(input_shape)), 3), Counted(3), torch.nn.Linear(3, 1))


@pytest.mark.parametrize(("size", "batches"), [(15, [16]), (5, [5, 5, 6]), (7, [7, 7, 2])])
def test_a_last_batch_of_one_row_joins_the_batch_before_it(size, batches):
    """Batch normalization of PyTorch refuses a batch of one row. Each fold has 16 training rows."""
    BATCHES.clear()
    assert np.isfinite(predicted(run([{"model": normalized, "params": {"epochs": 1, "batch_size": size}}]))).all()
    assert BATCHES[: len(batches)] == batches
    with pytest.raises(ValueError, match="Set 'batch_size' in train_params to 2 or more"):
        run([{"model": normalized, "params": {"epochs": 1, "batch_size": 1}}])


def counted_network():
    return torch.nn.Sequential(torch.nn.Linear(6, 3), Counted(3), torch.nn.Linear(3, 1))


def test_the_training_options_of_the_step_make_the_final_network():
    """The trials change the size of the batches. The step gives its own, which the fits of the folds and the last one use."""
    BATCHES.clear()
    step = {"model": counted_network(), "train_params": {"batch_size": 8, "epochs": 1, "verbose": 0}, "finetune_params": {"sampler": "grid", "train_params": {"batch_size": [2, 4], "epochs": 1}}}
    nirs4all.run([KFold(2), step], (X, Y), save_artifacts=False)
    assert {2, 4} <= set(BATCHES)  # Those of the trials.
    assert BATCHES[-3:] == [8, 8, 8]  # The last fit reads the 24 rows.


def test_the_learner_of_a_residual_reads_its_training_options(tmp_path):
    BATCHES.clear()
    model = ResidualModel(base=Ridge(10.0), learner=counted_network(), gate=1.0, train_params={"epochs": 2, "batch_size": 6})
    result = nirs4all.run([KFold(2), model], (X, Y))
    assert set(BATCHES) == {6}
    assert BATCHES[-8:] == [6] * 8  # Two passes over the 24 rows.
    final, = result.filter(fold_id="final", partition="train", model_name="Residual_Ridge+Sequential")
    np.testing.assert_allclose(nirs4all.predict(result.export(tmp_path / "residual.n4a"), X).y_pred.ravel()[final["sample_indices"]], np.ravel(final["y_pred"]), atol=1e-6)
    base = Ridge(10.0).fit(X, Y).predict(X)
    assert np.abs(np.ravel(final["y_pred"]) - base[final["sample_indices"]]).max() > 1e-3


@pytest.mark.parametrize("targets", [2, 3])
def test_a_network_gives_one_column_for_each_target_in_their_order(tmp_path, targets):
    y = np.column_stack([Y, 100 - 3 * Y + X[:, 5], X[:, 1]])[:, :targets]
    network = torch.nn.Sequential(torch.nn.Linear(6, targets))
    torch.nn.init.zeros_(network[0].weight)
    torch.nn.init.zeros_(network[0].bias)
    new = np.random.default_rng(8).normal(size=(3, 6))
    result = nirs4all.run([KFold(3), {"model": network, "train_params": {**OPTIONS, "verbose": 0}}], (X, y))
    archive = result.export(tmp_path / "network.n4a")
    # The loss is the mean over the targets, so each of them learns with a part of the rate.
    expected = np.column_stack([descent(X, column, 30, 0.05 / targets)(new) for column in y.T])
    np.testing.assert_allclose(nirs4all.predict(archive, new).y_pred, expected, atol=1e-4)
    for number, (train, held) in enumerate(KFold(3).split(X)):
        fold, = result.filter(fold_id=f"fold{number}", partition="val")
        told = np.column_stack([descent(X[train], column[train], 30, 0.05 / targets)(X[held]) for column in y.T])
        np.testing.assert_allclose(np.asarray(fold["y_pred"])[np.argsort(fold["sample_indices"])], told, atol=1e-4)
        assert fold["scores"]["val"]["r2"] == pytest.approx(r2_score(y[held], told), abs=1e-4)


class OneChannel(torch.nn.Module):
    """A network of the user with a convolution, which reads rows x channels x columns."""

    def __init__(self):
        super().__init__()
        self.convolution, self.head = torch.nn.Conv1d(1, 2, 3), torch.nn.Linear(8, 1)

    def forward(self, x):
        SEEN.append(np.array(x.shape[1:]))
        return self.head(self.convolution(x).flatten(1))


def test_a_convolution_of_the_user_reads_one_channel(tmp_path):
    SEEN.clear()
    result = nirs4all.run([KFold(2), {"model": OneChannel(), "train_params": {"epochs": 1}}], (X, Y))
    final, = result.filter(fold_id="final", partition="train")
    archive = result.export(tmp_path / "network.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X).y_pred.ravel()[final["sample_indices"]], np.ravel(final["y_pred"]), atol=1e-6)
    assert {tuple(shape) for shape in SEEN} == {(1, 6)}


@framework("columns_last")
def total(input_shape, params):
    SEEN.append(tuple(input_shape))


class TotalNetwork(Network):
    """A library whose networks read rows x columns x channels, as TensorFlow and JAX. The network adds its columns."""

    framework, framework_module, library, training = "columns_last", "numpy", "numpy", frozenset()
    is_model = staticmethod(lambda cls: False)

    def _train(self, network, rows, watch):
        return lambda x: x.sum(axis=(1, 2))

    def _values(self, x):
        SEEN.append(x.shape[1:])
        return self.model(x).reshape(-1, 1)

    def _weights(self):
        return {}

    def _with_weights(self, network, weights):
        return self._train(network, None, None)


class TotalHost(NetworkHost):
    network = TotalNetwork


def test_a_network_reads_the_columns_chosen_in_its_fold():
    SEEN.clear()
    result = run_pipeline(data(), [SelectKBest(f_regression, k=3), {"model": total}], host=PythonHost((TotalHost(), SklearnHost())))
    expected, chosen = np.empty(ROWS), set()
    for train, held in FOLDS:
        selector = SelectKBest(f_regression, k=3).fit(X[train], Y[train])
        chosen.add(tuple(selector.get_support(indices=True)))
        expected[held] = selector.transform(X[held]).sum(axis=1)
    assert len(chosen) > 1  # The folds do not choose the same columns.
    np.testing.assert_allclose(held_out(result), expected, atol=1e-6)
    np.testing.assert_allclose(predicted(result), SelectKBest(f_regression, k=3).fit(X, Y).transform(X).sum(axis=1), atol=1e-6)
    assert set(SEEN) == {(3, 1)}


def test_a_saved_network_predicts_and_retrains_in_another_process(tmp_path):
    for name, model in {"factory": line, "object": torch.nn.Sequential(torch.nn.Linear(6, 3), torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 1))}.items():
        result = run([StandardScaler(), {"model": model, "params": {"epochs": 4}}])
        result.export(tmp_path / f"{name}.n4a")
        np.save(tmp_path / f"{name}.npy", predicted(result))
    np.save(tmp_path / "x.npy", X)
    code = """
import sys, numpy as np
from nirs4all_core._native_pipeline import NativePipeline
import nirs4all
from nirs4all.hosts import PythonHost
from tests.unit.hosts.test_networks import data, predicted
for name in ("factory", "object"):
    model = NativePipeline.load(f"{sys.argv[1]}/{name}.n4a", host=PythonHost())
    expected = np.load(f"{sys.argv[1]}/{name}.npy")
    np.testing.assert_allclose(predicted(model), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(predicted(model.retrain(data())), expected, rtol=0, atol=1e-12)
"""
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=os.getcwd(), check=False)
    assert done.returncode == 0, done.stderr[-3000:]


def test_a_saved_network_without_the_module_of_its_factory_names_it(tmp_path, monkeypatch):
    source = tmp_path / "n4a_user_network.py"
    source.write_text("from tests.unit.hosts.test_networks import framework, line\n\n\n@framework('pytorch')\ndef mine(input_shape, params):\n    return line(input_shape, params)\n")
    monkeypatch.syspath_prepend(tmp_path)
    result = run([{"model": importlib.import_module("n4a_user_network").mine, "params": {"epochs": 2}}])
    result.export(tmp_path / "mine.n4a")
    expected = predicted(result)
    np.testing.assert_array_equal(predicted(NativePipeline.load(tmp_path / "mine.n4a", host=PythonHost())), expected)
    source.unlink()
    monkeypatch.delitem(sys.modules, "n4a_user_network")
    importlib.invalidate_caches()
    monkeypatch.setattr(TorchHost.network, "_with_weights", lambda *_: pytest.fail("the weights were loaded"))
    with pytest.raises(ValueError, match="n4a_user_network"):
        predicted(NativePipeline.load(tmp_path / "mine.n4a", host=PythonHost()))


def test_the_state_of_a_network_is_its_recipe_and_its_weights():
    host = TorchHost()
    network = host._make(f"{__name__}.line", {**OPTIONS})
    network.fit(X, Y)
    state = network.__getstate__()
    assert state["model"] is None and state["name"] == f"{__name__}.line"
    assert state["weights"].keys() == {"state_dict", "notes"}
    assert set(torch.load(io.BytesIO(state["weights"]["state_dict"]), weights_only=True)) == {"1.weight", "1.bias"}


def test_a_refusal_says_what_to_change():
    @framework("pytorch")
    def hidden(input_shape, params):
        return line(input_shape, params)

    with pytest.raises(ValueError, match="top level of a module"):
        TorchHost().reference(hidden)
    with pytest.raises(ValueError, match="`width` changes nothing"):
        run([{"model": torch.nn.Linear(6, 1), "params": {"width": 3}}])
    with pytest.raises(ValueError, match="widht"):
        run([{"model": Watched, "params": {"widht": 3}}])
    with pytest.raises(ValueError, match="does not have it"):
        run([f"{__name__}.absent"])


def test_a_trained_network_gives_a_warning():
    network = line((1, 6), {})
    TorchHost().reference(network)
    network(torch.ones(1, 6)).sum().backward()
    with pytest.warns(UserWarning, match="was trained before this run"):
        TorchHost().reference(network)


def test_the_archive_names_the_library(tmp_path):
    result = run([{"model": line, "params": {"epochs": 1}}])
    path = tmp_path / "line.n4a"
    result.export(path)
    with pytest.raises(ValueError, match=r"line` of torch .*needs a `python` host"):
        NativePipeline.load(path, host=SklearnHost()).predict(X)


@framework("pytorch")
def by_source(input_shape, params):
    assert tuple(input_shape) == (2, 3)
    layer = torch.nn.Conv1d(2, 1, 3)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    with torch.no_grad():
        layer.weight[0, 1, 2] = 1.0  # The last column of the second source.
    return torch.nn.Sequential(layer, torch.nn.Flatten())


def test_a_stack_of_sources_gives_one_channel_to_each():
    from nirs4all.data.dataset import SpectroDataset

    x = np.random.default_rng(4).normal(size=(20, 6)).astype(np.float32)
    data = SpectroDataset("two")
    data.add_samples([x[:, :3], x[:, 3:]], {"partition": "train"})
    data.add_targets(x[:, 5])
    recipe = [{"merge": {"sources": "stack"}}, KFold(2), {"model": by_source, "train_params": {"epochs": 1, "lr": 0.0}}]
    result = nirs4all.run(recipe, data, save_artifacts=False)
    assert result.cv_best_score == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("device, asked", [("cpu", 0), (None, 1)])
def test_a_named_device_asks_for_no_gpu(monkeypatch, device, asked):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(calls.append(1)))
    network = pytorch.train(torch.nn.Linear(6, 1), (X.astype(np.float32), Y.astype(np.float32)[:, None]), None, classes=None, lr=0.01, epochs=1, device=device)
    assert next(network.parameters()).device.type == "cpu"
    assert len(calls) == asked
