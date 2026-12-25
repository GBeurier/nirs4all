"""Training when the last batch has one row, which batch normalization of PyTorch refuses."""

import numpy as np
import pytest

from nirs4all.core.task_type import TaskType


def _sizes_of_batches(torch, rows: int, batch_size: int, *layers) -> tuple[list[int], object]:
    """Train zero weights for one epoch with a step of 0.5, on targets equal to the single feature 0, 1, 2..."""
    from nirs4all.controllers.models.torch_model import PyTorchModelController

    model = torch.nn.Sequential(*layers, torch.nn.Linear(1, 1))
    torch.nn.init.zeros_(model[-1].weight)
    torch.nn.init.zeros_(model[-1].bias)
    sizes: list[int] = []
    model[-1].register_forward_hook(lambda module, inputs, output: sizes.append(len(output)))
    x = torch.arange(rows, dtype=torch.float32).reshape(-1, 1)
    before = torch.get_rng_state()
    PyTorchModelController()._train_model(model, x, x.clone(), epochs=1, batch_size=batch_size, optimizer={"type": "SGD", "lr": 0.5}, device="cpu")
    assert not torch.equal(before, torch.get_rng_state())  # The rows were shuffled.
    return sizes, model


@pytest.mark.torch
def test_the_single_last_row_joins_the_batch_before_it() -> None:
    torch = pytest.importorskip("torch")
    sizes, model = _sizes_of_batches(torch, 5, 4, torch.nn.BatchNorm1d(1, affine=False))

    # One step on 0, 1, 2, 3, 4: mean 2, variance 2. The slope is mean(y * (x - 2)) / sqrt(2) = 2 / sqrt(2), the intercept mean(y) = 2.
    # SGD multiplies the gradient, twice these values, by 0.5.
    assert sizes[-1] == 5
    assert model[-1].weight.item() == pytest.approx(2 / np.sqrt(2), abs=1e-4)
    assert model[-1].bias.item() == pytest.approx(2.0, abs=1e-6)


@pytest.mark.torch
def test_other_batches_stay_as_they_are() -> None:
    torch = pytest.importorskip("torch")

    assert _sizes_of_batches(torch, 6, 4, torch.nn.BatchNorm1d(1))[0] == [4, 2]
    # Without batch normalization, one row is a valid batch. The first size is the trial, on a copy of the network.
    assert _sizes_of_batches(torch, 5, 4)[0][-2:] == [4, 1]
    with pytest.raises(ValueError, match="batch_size=1 and 5 training rows"):
        _sizes_of_batches(torch, 5, 1, torch.nn.BatchNorm1d(1))


@pytest.mark.jax
def test_jax_classifier_learns_from_a_last_batch_of_one_row() -> None:
    pytest.importorskip("flax")
    from nirs4all.controllers.models.jax_model import JaxModelController
    from nirs4all.operators.models.jax.generic import JaxMLPClassifier

    X = np.eye(5, dtype=np.float32)
    y = np.array([[0], [1], [2], [0], [1]], dtype=np.float32)
    fitted = JaxModelController()._train_model(JaxMLPClassifier(features=[4], num_classes=3), X, y, epochs=1, batch_size=4, task_type=TaskType.MULTICLASS_CLASSIFICATION)
    assert JaxModelController()._predict_model(fitted, X).shape == (5, 1)
