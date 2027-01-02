"""AutoGluon in a run of Core, with a small double of its predictor: the tests need no AutoGluon."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import numpy as np
import pytest
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sdk import Sdk

from nirs4all.hosts import PythonHost
from tests._core_reads import numbers

from .test_networks import CLASSES, FOLDS, ROWS, X, Y, data, held_out, predicted


class TabularPredictor:
    """A line by least squares, with its files in a folder as AutoGluon."""

    fits: list = []

    def __init__(self, label, path, problem_type, verbosity, **options):
        self.label, self.path, self.kind = label, path, problem_type

    def fit(self, rows, **options):
        self.fits.append((len(rows), self.kind, options))
        x, y = rows.drop(columns=self.label).to_numpy(), rows[self.label].to_numpy()
        self.labels = np.unique(y) if self.kind != "regression" else None
        self.weights = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
        (Path(self.path) / "models").mkdir()
        (Path(self.path) / "models" / "line.pkl").write_bytes(pickle.dumps((self.kind, self.labels, self.weights)))

    def predict(self, rows):
        line = np.column_stack([rows, np.ones(len(rows))]) @ self.weights
        return line if self.labels is None else np.where(line > self.labels.mean(), self.labels[1], self.labels[0])

    def predict_proba(self, rows):
        import pandas as pd

        found = self.predict(rows)
        return pd.DataFrame({label: np.where(found == label, 0.75, 0.25) for label in self.labels[::-1]})

    @classmethod
    def load(cls, path):
        made = cls.__new__(cls)
        made.kind, made.labels, made.weights = pickle.loads((Path(path) / "models" / "line.pkl").read_bytes())
        return made


@pytest.fixture(autouse=True)
def double(monkeypatch):
    package, tabular = ModuleType("autogluon"), ModuleType("autogluon.tabular")
    package.__spec__ = __import__("importlib.machinery").machinery.ModuleSpec("autogluon", None)
    tabular.TabularPredictor = TabularPredictor
    monkeypatch.setitem(sys.modules, "autogluon", package)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)
    TabularPredictor.fits.clear()


def test_a_run_names_the_library_without_its_version(tmp_path):
    """The double has no version, as AutoGluon from its source code."""
    result = run_pipeline(data(), [{"framework": "autogluon"}], host=PythonHost())
    with ZipFile(result.export(tmp_path / "model.n4a")) as archive:
        record = json.loads(archive.read("dagml/model.json"))
    libraries = [step["library"] for step in _steps(record) if "library" in step]
    assert "autogluon.tabular" in libraries


def _steps(value):
    """Every mapping inside a record."""
    if isinstance(value, dict):
        yield value
    for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        yield from _steps(item)


@pytest.mark.parametrize("step", [
    {"framework": "autogluon", "params": {"time_limit": 3, "random_state": 9}},
    {"model": {"framework": "autogluon"}, "params": {"time_limit": 3, "random_state": 9}},
    {"model": {"framework": "autogluon", "params": {"time_limit": 3, "random_state": 9}}},
])
def test_each_fit_makes_one_predictor(step, tmp_path):
    result = run_pipeline(data(), [step], host=PythonHost())
    assert [rows for rows, _, _ in TabularPredictor.fits] == [16, 16, 16, ROWS]
    assert TabularPredictor.fits[0][1:] == ("regression", {"presets": "medium_quality", "time_limit": 3, "ag_args_fit": {"random_seed": 9}})
    expected = np.empty(ROWS)
    for train, held in FOLDS:
        weights = np.linalg.lstsq(np.column_stack([X[train], np.ones(len(train))]), Y[train], rcond=None)[0]
        expected[held] = np.column_stack([X[held], np.ones(len(held))]) @ weights
    np.testing.assert_allclose(held_out(result), expected, atol=1e-9)
    result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(predicted(load_model(tmp_path / "model.n4a", Sdk(PythonHost()))), predicted(result), rtol=0, atol=1e-12)


def test_the_probabilities_follow_the_classes():
    answer = run_pipeline(data(CLASSES), [{"framework": "autogluon"}], host=PythonHost()).predict(X)
    assert TabularPredictor.fits[0][1] == "binary"
    found, shares = numbers(answer.predicted), answer.probabilities
    np.testing.assert_array_equal(np.array([3, 7])[shares.argmax(axis=1)], found)
