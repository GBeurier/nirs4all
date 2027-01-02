"""A PyTorch classifier learns with a loss for classes and predicts the labels of the user.

The expected values come from a softmax or a logistic regression that is written here with NumPy: gradient
descent on all rows, from the same initial weights.
"""

import json
import subprocess
import sys
import warnings

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import nirs4all
from tests._core_reads import numbers

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch
TRAIN, EPOCHS, RATE = 60, 40, 0.2
NEW_PROCESS = """
import json, sys
import numpy as np, nirs4all
result = nirs4all.predict(sys.argv[1], np.load(sys.argv[2]))
answer = {"labels": result.predicted.tolist(), "names": result.classes, "probabilities": result.probabilities.tolist()}
print("ANSWER" + json.dumps(answer))
"""


def _rows(classes):
    rng = np.random.default_rng(5)
    X, new = (rng.normal(size=(count, 6)).astype(np.float32).astype(float) for count in (TRAIN + 21, 9))
    signal = X @ [1.0, -1.0, 0.5, 0.0, 0.0, 1.0] + 0.4 * rng.normal(size=len(X))
    return X, np.digitize(signal, np.quantile(signal, [0.4, 0.75] if classes == 3 else [0.55])), new


def _network(outputs, *last):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, outputs), *last)


def _own_probabilities(network, X, codes, rows):
    """Probabilities after gradient descent on the cross-entropy, one column per class."""
    weight, bias = (value.detach().numpy().astype(float) for value in network[1].parameters())
    one_output = len(bias) == 1

    def probabilities(values):
        scores = values @ weight.T + bias
        scores = np.hstack([np.zeros_like(scores), scores]) if one_output else scores
        powers = np.exp(scores - scores.max(axis=1, keepdims=True))
        return powers / powers.sum(axis=1, keepdims=True)

    X, truth = X[:TRAIN], np.eye(max(len(bias), 2))[codes[:TRAIN]]
    for _ in range(EPOCHS):
        error = (probabilities(X) - truth)[:, int(one_output):] / TRAIN
        weight, bias = weight - RATE * error.T @ X, bias - RATE * error.sum(axis=0)
    return probabilities(rows)


def _run(tmp_path, network, X, y, **controls):
    step = {"model": network, "train_params": {"epochs": EPOCHS, "batch_size": 256, "optimizer": "SGD", "lr": RATE, **controls}}
    return nirs4all.run([StratifiedKFold(3, shuffle=True, random_state=0), step], (X, y, {"train": TRAIN}), verbose=0, save_charts=False,
                        workspace_path=tmp_path / "workspace")


@pytest.mark.parametrize("labels", [[1, 3, 5], ["pear", "apple", "fig"]], ids=["numbers", "text"])
def test_a_network_predicts_the_labels_of_the_user_in_a_new_process(tmp_path, labels):
    X, codes, new = _rows(3)
    y = np.array(labels)[codes]
    names = np.unique(y)
    own = _own_probabilities(_network(3), X, np.searchsorted(names, y), new)
    result = _run(tmp_path, _network(3), X, y, loss="CrossEntropyLoss")
    archive = result.export(tmp_path / "model.n4a")
    result.close()
    np.save(tmp_path / "new.npy", new)
    child = subprocess.run([sys.executable, "-c", NEW_PROCESS, str(archive), str(tmp_path / "new.npy")],
                           cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stderr
    answer = json.loads(child.stdout.split("ANSWER")[1])
    texts = names.astype(str)  # A class is a name in the results.
    assert answer["labels"] == texts[own.argmax(axis=1)].tolist()
    assert answer["names"] == texts.tolist()
    np.testing.assert_allclose(answer["probabilities"], own, atol=1e-5)


@pytest.mark.parametrize(("outputs", "last"), [(3, []), (3, [torch.nn.Softmax(dim=1)]), (1, []), (1, [torch.nn.Sigmoid()])],
                         ids=["scores", "softmax", "one score", "one sigmoid"])
def test_a_classifier_without_a_loss_learns_with_the_cross_entropy(tmp_path, outputs, last):
    classes = max(outputs, 2)
    X, codes, _ = _rows(classes)
    own = _own_probabilities(_network(outputs), X, codes, X[TRAIN:])
    with _run(tmp_path, _network(outputs, *last), X, np.array([1, 3, 5])[codes]) as result:
        final = result.best
        np.testing.assert_allclose(final.predictions("test").probabilities, own, atol=1e-5)
        assert final.score(partition="test") == pytest.approx(balanced_accuracy_score(codes[TRAIN:], own.argmax(axis=1)))


def test_more_outputs_than_classes_predict_the_known_classes_with_a_warning(tmp_path):
    X, codes, _ = _rows(3)
    own = _own_probabilities(_network(5), X, codes, X[TRAIN:])[:, :3]
    with pytest.warns(UserWarning, match="5 outputs and the training rows have 3 classes"), _run(tmp_path, _network(5), X, codes, loss="CrossEntropyLoss") as result:
        final = result.best
        np.testing.assert_allclose(final.predictions("test").probabilities, own / own.sum(axis=1, keepdims=True), atol=1e-5)
        assert final.score(partition="test") == pytest.approx(balanced_accuracy_score(codes[TRAIN:], own.argmax(axis=1)))


@pytest.mark.parametrize("loss", [{}, {"loss": "MSELoss"}], ids=["no loss", "MSELoss"])
def test_one_output_for_three_classes_fits_the_class_number_with_a_warning(tmp_path, loss):
    X, codes, _ = _rows(3)
    weight, bias = (value.detach().numpy().astype(float) for value in _network(1)[1].parameters())
    for _ in range(EPOCHS):
        error = X[:TRAIN] @ weight.T + bias - codes[:TRAIN, None]
        weight, bias = weight - RATE * 2 * error.T @ X[:TRAIN] / TRAIN, bias - RATE * 2 * error.mean(axis=0)
    own = np.clip(np.rint(X[TRAIN:] @ weight.T + bias), 0, 2).ravel()
    with pytest.warns(UserWarning, match="MSELoss fits every output"), _run(tmp_path, _network(1), X, np.array([1, 3, 5])[codes], **loss) as result:
        assert result.best.score(partition="test") == pytest.approx(balanced_accuracy_score(codes[TRAIN:], own))
        assert set(result.best.predictions("test").predicted) <= {"1", "3", "5"}
        assert numbers(nirs4all.predict(result.export(tmp_path / "model.n4a"), X[TRAIN:]).predicted).tolist() == np.array([1, 3, 5])[own.astype(int)].tolist()


def test_a_loss_for_measured_values_warns_and_fewer_outputs_than_classes_are_refused(tmp_path):
    X, codes, _ = _rows(3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(tmp_path, _network(3), X, codes, loss="MSELoss").close()
    assert any("MSELoss fits every output" in str(item.message) and "'CrossEntropyLoss'" in str(item.message) for item in caught)
    with pytest.raises(ValueError, match=r"The network gives outputs of shape \(40, 2\) .* the training rows have 3 classes. Give it one output per class, with the loss 'CrossEntropyLoss'"):
        _run(tmp_path, _network(2), X, codes)


@pytest.mark.parametrize(("classes", "advice"), [(3, "$"), (2, ", or keep one output with the loss BCEWithLogitsLoss$")])
@pytest.mark.parametrize("splitter", [True, False])
def test_one_output_with_the_cross_entropy_is_refused_in_one_sentence(tmp_path, classes, advice, splitter):
    X, codes, _ = _rows(classes)
    steps = [StratifiedKFold(3)] * splitter + [{"model": _network(1), "train_params": {"epochs": 1, "loss": "CrossEntropyLoss"}}]
    with pytest.raises(ValueError, match=rf"CrossEntropyLoss needs one output per class\. .* have {classes} classes\. Give it one output per class{advice}"):
        nirs4all.run(steps, (X, codes), verbose=0, save_charts=False, workspace_path=tmp_path)
