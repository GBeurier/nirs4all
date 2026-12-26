"""Unit tests for the public ``nirs4all.predict`` helper."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import PredictResult
from nirs4all.data import SpectroDataset


def test_predict_names_a_model_file_that_does_not_exist(tmp_path):
    missing = tmp_path / "missing.n4a"
    for model in (missing, str(missing)):
        with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
            nirs4all.predict(model, np.zeros((2, 3)))


def test_explain_names_a_model_file_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
        nirs4all.explain(tmp_path / "missing.n4a", np.zeros((2, 3)), plots_visible=False)


def test_a_model_on_several_sources_predicts_a_dataset():
    rng = np.random.default_rng(3)
    spectra, markers = rng.normal(size=(40, 12)), rng.normal(size=(40, 3))
    target = spectra[:, 0] + markers[:, 1]

    def dataset(rows, partition):
        made = SpectroDataset("two_sources")
        made.add_samples([spectra[rows], markers[rows]], {"partition": partition})
        return made

    training = dataset(slice(0, 30), "train")
    training.add_targets(target[:30].reshape(-1, 1))
    recipe = [KFold(3), {"branch": {"by_source": True, "steps": {"source_0": [StandardScaler()], "source_1": [StandardScaler()]}}}, {"merge": "concat"}, Ridge()]
    with nirs4all.run(recipe, training, save_artifacts=False, verbose=0) as result:
        predicted = nirs4all.predict(result, dataset(slice(30, 40), "test")).y_pred

    joined = np.hstack([spectra, markers])
    expected = make_pipeline(StandardScaler(), Ridge()).fit(joined[:30], target[:30]).predict(joined[30:])
    np.testing.assert_allclose(predicted, expected)
