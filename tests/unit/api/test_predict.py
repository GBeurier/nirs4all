"""Unit tests for the public ``nirs4all.predict`` helper."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

import nirs4all
from nirs4all import PredictResult


def test_predict_names_a_model_file_that_does_not_exist(tmp_path):
    missing = tmp_path / "missing.n4a"
    for model in (missing, str(missing)):
        with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
            nirs4all.predict(model, np.zeros((2, 3)))


def test_explain_names_a_model_file_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
        nirs4all.explain(tmp_path / "missing.n4a", np.zeros((2, 3)), plots_visible=False)
