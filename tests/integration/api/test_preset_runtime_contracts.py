"""Studio preset estimators run on the DAG-ML engine: fold-aware AOM-DA, PLS-DA probabilities, non-finite parameters."""

from __future__ import annotations

import json

import numpy as np
import pytest
from n4m import roles
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset


def _dataset(targets: np.ndarray) -> SpectroDataset:
    features = np.random.default_rng(3).normal(size=(len(targets), 30))
    dataset = SpectroDataset("presets")
    dataset.add_samples(features + targets.reshape(-1, 1) * 0.5, indexes={"partition": "train"})
    dataset.add_targets(targets)
    return dataset


def _run(pipeline: list, dataset: SpectroDataset):
    return nirs4all.run(pipeline, dataset, verbose=0, save_artifacts=False)


@pytest.mark.parametrize("model", [roles.PLSDA(n_components=3), roles.OPLSDA()], ids=["plsda", "oplsda"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_pls_da_predicts_labels_without_synthetic_probabilities(model, n_classes):
    rng = np.random.default_rng(5)
    labels = np.arange(60) % n_classes
    features = rng.normal(size=(60, 12)) + labels.reshape(-1, 1) * 3.0
    model.fit(features, labels)
    probe = np.vstack([features, rng.normal(scale=40.0, size=(20, 12))])  # far outside the training responses

    predictions = model.predict(probe)
    assert predictions.shape == (80,)
    assert np.isin(predictions, np.unique(labels)).all()
    assert not hasattr(model, "predict_proba")


def test_pls_da_classification_runs_natively():
    result = _run([KFold(3), {"model": roles.PLSDA(n_components=4)}], _dataset(np.array([0, 1, 2] * 20)))
    assert np.isfinite(result.cv_best_score)
