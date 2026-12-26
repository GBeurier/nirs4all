"""Real per-source nested OOF stacking, not the historical spectral concat."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nirs4all.data import SpectroDataset
from tests._core_reads import score_set


def _data(poison=False):
    rng = np.random.default_rng(883)
    first = rng.normal(size=(48, 2))
    second = rng.normal(size=(48, 3)) * 3 + 8
    y = first[:, 0] * 2 + second[:, 0] * 0.7 + rng.normal(scale=0.1, size=48)
    if poison:
        y[:12] += 10000
    dataset = SpectroDataset("two-source-stacking")
    dataset.add_samples([first[:36], second[:36]], {"partition": "train"})
    dataset.add_targets(y[:36])
    dataset.add_samples([first[36:], second[36:]], {"partition": "test"})
    dataset.add_targets(y[36:])
    return dataset


def _run(dataset, tmp_path, *, hpo=False, meta_hpo=False):
    import nirs4all

    model = {"model": Ridge(0.3), "train_params": {"tol": 0.003}, "refit_params": {"alpha": 0.7}}
    if hpo:
        model["finetune_params"] = {"approach": hpo if isinstance(hpo, str) else "single", "n_trials": 2, "sampler": "grid", "seed": 42,
                                    "model_params": {"alpha": [0.1, 1.0]}}
    meta = {"model": Ridge(0.1), "refit_params": {"alpha": 0.2}}
    if meta_hpo:
        meta["finetune_params"] = {"approach": "single", "n_trials": 2, "sampler": "grid", "model_params": {"alpha": [0.1, 1.0]}}
    return nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler(), model]}},
                        {"merge": "predictions"}, meta],
                       dataset, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)


def test_meta_hpo_is_not_silently_ignored_or_fitted_on_precomputed_oof(tmp_path, monkeypatch):
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("meta HPO was rejected after preprocessing fit"))
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("meta HPO was rejected after model fit"))
    with pytest.raises(Exception, match="the model reads the predictions of other models"):
        _run(_data(), tmp_path, meta_hpo=True)


def test_classification_uses_real_source_predictions_and_native_selection(tmp_path):
    import nirs4all

    rng = np.random.default_rng(893)
    y = np.tile([0, 1], 24)
    first = rng.normal(size=(48, 2)) + y[:, None] * 2
    second = rng.normal(size=(48, 3)) + y[:, None] * 1.5
    dataset = SpectroDataset("source-classification")
    dataset.add_samples([first[:36], second[:36]], {"partition": "train"})
    dataset.add_targets(y[:36])
    dataset.add_samples([first[36:], second[36:]], {"partition": "test"})
    dataset.add_targets(y[36:])

    result = nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler(), {
        "model": LogisticRegression(), "train_params": {"C": 0.3}, "refit_params": {"C": 0.7},
    }]}}, {"merge": "predictions"}, {"model": LogisticRegression(C=2)}],
        dataset, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert result.cv_best["metric"] == "balanced_accuracy"
    assert 0 <= result.cv_best_score <= 1
    result.close()
