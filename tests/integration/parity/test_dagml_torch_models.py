"""Public CPU Torch training, controls and archive replay."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import KFold

pytest.importorskip("dag_ml")
torch = pytest.importorskip("torch")


@pytest.mark.torch
@pytest.mark.parity
def test_torch_optimizer_mapping_is_stable_across_cv_and_refit(tmp_path, monkeypatch) -> None:
    """The actual SGD optimizer receives stable configuration on CV and REFIT."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    original_sgd = torch.optim.SGD
    optimizer_calls = []

    def tracked_sgd(parameters, **kwargs):
        optimizer_calls.append(kwargs.copy())
        return original_sgd(parameters, **kwargs)

    monkeypatch.setattr(torch.optim, "SGD", tracked_sgd)
    rng = np.random.default_rng(23)
    x = rng.uniform(0, 1, (10, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (10, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {
            "epochs": 1, "batch_size": 5,
            "optimizer": {"type": "SGD", "lr": 0.001, "momentum": 0.2},
        }},
    ]

    result = nirs4all.run(
        pipeline, (x, y), workspace_path=tmp_path / "sgd",
        save_charts=False, save_artifacts=False, verbose=0,
    )
    assert np.isfinite(result.cv_best_score)
    validation_folds = {row["fold_id"] for row in result.predictions.filter_predictions(partition="val")}
    assert {"fold0", "fold1"} <= validation_folds
    assert len(optimizer_calls) == 3
    assert all(call == {"lr": 0.001, "momentum": 0.2} for call in optimizer_calls)
    result.close()


@pytest.mark.torch
@pytest.mark.parity
def test_builtin_factory_deterministic_finetune_replay(tmp_path) -> None:
    """A legacy model-local grid sets factory parameters on each candidate."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    rng = np.random.default_rng(9)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(n_splits=2),
        {
            "model": customizable_decon,
            "train_params": {"epochs": 1, "batch_size": 4},
            "finetune_params": {
                "approach": "grouped",
                "eval_mode": "mean",
                "model_params": {"filters1": [4, 8]},
            },
        },
    ]

    result = nirs4all.run(pipeline, (x, y), save_charts=False)
    assert np.isfinite(result.cv_best_score)
    assert result.num_predictions >= 4  # both candidate architectures emit fold scores

    assert result.searches[-1]["params"]["filters1"] in {4, 8}
    archive = result.export(tmp_path / "decon_finetuned.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x).y_pred), np.ravel(result.final["y_pred"]), rtol=1e-6, atol=1e-7)
    result.close()


