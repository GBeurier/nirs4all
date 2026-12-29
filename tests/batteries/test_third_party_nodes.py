"""Third-party controllers: direct library call = pipeline = replayed archive.

The reference is the library itself. The scikit-learn nodes are all the
estimators of ``sklearn.utils.all_estimators`` and all the splitters of
``sklearn.model_selection``: a class that is neither run nor listed in
``third_party.json`` with a reason fails the battery.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn.model_selection
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import PredefinedSplit
from sklearn.utils import all_estimators

from . import _battery as battery

DECLARED: dict[str, Any] = json.loads(Path(__file__).with_name("third_party.json").read_text(encoding="utf-8"))
ROLES = {"transformer": "transform", "regressor": "regressor", "classifier": "classifier"}


def _sklearn_classes(kind: str) -> dict[str, type]:
    if kind != "splitter":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return dict(all_estimators(type_filter=kind))
    # Not splitters: two import-guarded searches and two base classes.
    public = {name: getattr(sklearn.model_selection, name) for name in sklearn.model_selection.__all__ if not name.startswith(("Halving", "Base"))}
    return {name: cls for name, cls in public.items() if inspect.isclass(cls) and hasattr(cls, "split")}


def _cases(kind: str) -> list[Any]:
    section = DECLARED["scikit-learn"][kind]
    return [pytest.param(name, cls, id=name) for name, cls in _sklearn_classes(kind).items() if name not in section["not_applicable"]]


def _value(value: Any) -> Any:
    """``{"class": ..., "params": ...}`` builds an estimator, ``{"function": ...}`` names one."""
    if isinstance(value, list):
        return [_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    module, _, name = value.get("class", value.get("function")).rpartition(".")
    target = getattr(importlib.import_module(module), name)
    return target(**value.get("params", {})) if "class" in value else target


def _build(cls: type, parameters: dict[str, Any]) -> Any:
    """The estimator with its declared parameters. Every random state is fixed."""
    values = {name: _value(value) for name, value in parameters.items()}
    signature = inspect.signature(cls).parameters
    shuffles = values.get("shuffle", signature["shuffle"].default if "shuffle" in signature else True)
    if "random_state" in signature and shuffles:
        values["random_state"] = 0
    return cls(**values)


def _quietly(call: Any) -> Any:
    """Small fixtures raise convergence warnings in both routes: they are not the subject."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def _downstream(data: battery.Fixture) -> Any:
    return LogisticRegression() if "labels" in data.raw else Ridge(alpha=0.01)


def _dense(values: Any) -> np.ndarray:
    """Features of the next step. PLS also returns target scores: they are not features.

    A pipeline gives each step its rows one after the other. A selection such as `X[:, mask]` comes in column order,
    in which the sums of a ridge differ in the last digit.
    """
    values = values[0] if isinstance(values, tuple) else values
    return np.ascontiguousarray(values.toarray() if issparse(values) else values)


def _reference(node: Any, role: str, data: battery.Fixture, folds: list[tuple[np.ndarray, np.ndarray]], output: str = "predict") -> battery.Outcome:
    """The library alone, on the same spectra."""
    x = data.x

    def predict(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        if role == "splitter":
            return getattr(_downstream(data).fit(x[fit], data.y[fit]), output)(x[query])
        fitted = clone(node)
        if role == "transform":
            # As sklearn.pipeline.Pipeline: fit_transform on the training rows.
            return getattr(_downstream(data).fit(_dense(fitted.fit_transform(x[fit], data.y[fit])), data.y[fit]), output)(_dense(fitted.transform(x[query])))
        return getattr(fitted.fit(x[fit], data.y[fit]), output)(x[query])

    return battery.Outcome(
        folds=[battery.by_id(data, validation, predict(train, validation)) for train, validation in folds],
        held_out=battery.by_id(data, data.test, predict(data.train, data.test)),
    )


def _check(node: Any, role: str, data: battery.Fixture, declared: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess, *, step: dict[str, Any] | None = None) -> None:
    stored = battery.dataset({"inputs": []}, data)
    declared_folds = PredefinedSplit(data.fold)
    folds = data.folds()
    if role == "splitter":
        rows, grouped = data.train, declared.get("group", False)
        groups = np.asarray(data.raw["groups"])[rows] if grouped else None
        folds = [(rows[train], rows[test]) for train, test in node.split(data.x[rows], data.y[rows], groups)]
        steps = [{"split": node, "group_by": "groups"} if grouped else {"split": node}, {"model": _downstream(data)}]
    elif role == "transform":
        steps = [{"preprocessing": node}, declared_folds, {"model": _downstream(data)}]
    else:
        steps = [declared_folds, step or {"model": node}]

    refusal = declared.get("refusal")
    if refusal:
        with pytest.raises(Exception) as error:
            _quietly(lambda: battery.run(steps, stored))
        assert refusal["message"] in str(error.value)
        if refusal["kind"] == "defect":
            pytest.xfail(refusal["reason"])
        return

    outputs = ["predict"]
    if role == "classifier":
        # Some meta-estimators know this only once fitted.
        fitted = _quietly(lambda: clone(node).fit(data.x[data.train], data.y[data.train]))
        outputs += ["predict_proba"] if hasattr(fitted, "predict_proba") else []
    elif "labels" in data.raw:
        outputs.append("predict_proba")  # of the downstream LogisticRegression
    reference = {output: _quietly(lambda output=output: _reference(node, role, data, folds, output)) for output in outputs}
    with _quietly(lambda: battery.run(steps, stored)) as result:
        observed = {output: battery.pipeline_outcome(result, data, output) for output in outputs}
        archive = Path(result.export(tmp_path / "node.n4a"))
    for output in outputs:
        assert battery.outcome_differences(observed[output], reference[output], declared.get("tolerance")) == []
    assert battery.replay_differences(replay.predict(archive, data.x[data.test]), observed, data) == []


def _sklearn_check(kind: str, name: str, cls: type, tmp_path: Path, replay: battery.ReplayProcess, fixture: str) -> None:
    declared = DECLARED["scikit-learn"][kind]["nodes"].get(name, {})
    if fixture not in declared.get("labels", [fixture]):
        pytest.skip(f"declared for {declared['labels']}")
    _check(_build(cls, declared.get("parameters", {})), ROLES.get(kind, kind), battery.fixture(declared.get("fixture", fixture)), declared, tmp_path, replay)


@pytest.mark.sklearn
@pytest.mark.parametrize(("name", "cls"), _cases("transformer"))
def test_sklearn_transformer(name: str, cls: type, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _sklearn_check("transformer", name, cls, tmp_path, replay, "regression")


@pytest.mark.sklearn
@pytest.mark.parametrize(("name", "cls"), _cases("regressor"))
def test_sklearn_regressor(name: str, cls: type, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _sklearn_check("regressor", name, cls, tmp_path, replay, "regression")


@pytest.mark.sklearn
@pytest.mark.parametrize("labels", ["classification_binary", "classification_multiclass"])
@pytest.mark.parametrize(("name", "cls"), _cases("classifier"))
def test_sklearn_classifier(name: str, cls: type, labels: str, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _sklearn_check("classifier", name, cls, tmp_path, replay, labels)


@pytest.mark.sklearn
@pytest.mark.parametrize(("name", "cls"), _cases("splitter"))
def test_sklearn_splitter(name: str, cls: type, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _sklearn_check("splitter", name, cls, tmp_path, replay, "regression_groups")


def test_sklearn_declarations_are_current() -> None:
    """Every declared name exists, and every exclusion has a reason."""
    for kind, section in DECLARED["scikit-learn"].items():
        classes = _sklearn_classes(kind)
        assert section["nodes"].keys() | section["not_applicable"].keys() <= classes.keys()
        assert not section["nodes"].keys() & section["not_applicable"].keys()
        assert all(section["not_applicable"].values())


class _ClassCodes(BaseEstimator):
    """A classifier that accepts only the classes 0 to n - 1, given and read through codes."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def fit(self, x: np.ndarray, y: np.ndarray) -> _ClassCodes:
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.model.fit(x, codes)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.model.predict(x)]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)


@pytest.mark.parametrize("name", list(DECLARED["libraries"]))
def test_library(name: str, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    """XGBoost, LightGBM, CatBoost and TabPFN, when installed."""
    declared = DECLARED["libraries"][name]
    if declared["module"] == "tabpfn" and os.environ.get("GITHUB_ACTIONS") == "true":
        pytest.skip("GitHub Actions runners do not have the TabPFN model weights")
    module = pytest.importorskip(declared["module"])
    node: BaseEstimator = getattr(module, declared["class"])(**declared["parameters"])
    reference = _ClassCodes(node) if "class_codes" in declared else node
    _check(reference, declared["role"], battery.fixture(declared["fixture"]), declared, tmp_path, replay, step={"model": node})


class _AutoGluon(BaseEstimator):
    """AutoGluon alone, with the call of its documentation."""

    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options

    def fit(self, x: np.ndarray, y: np.ndarray) -> _AutoGluon:
        from autogluon.tabular import TabularPredictor

        self.predictor_ = TabularPredictor(label="target", path=tempfile.mkdtemp(), verbosity=0)
        self.predictor_.fit(pd.DataFrame(x).assign(target=y), **self.options)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.predictor_.predict(pd.DataFrame(x)).tolist())

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.predictor_.predict_proba(pd.DataFrame(x)).to_numpy()


@pytest.mark.parametrize(("role", "fixture"), [("regressor", "regression"), ("classifier", "classification_binary"), ("classifier", "classification_multiclass")])
def test_autogluon(role: str, fixture: str, tmp_path: Path, replay: battery.ReplayProcess, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("autogluon.tabular")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    options = {"hyperparameters": {"GBM": {"num_boost_round": 10}}, "presets": "medium_quality", "num_cpus": 1, "num_gpus": 0}
    step = {"model": {"framework": "autogluon"}, "train_params": options}
    _check(_AutoGluon(options), role, battery.fixture(fixture), {}, tmp_path, replay, step=step)


@pytest.mark.torch
def test_torch_module(tmp_path: Path, replay: battery.ReplayProcess) -> None:
    """A PyTorch module with given initial weights against a plain PyTorch loop."""
    torch = pytest.importorskip("torch")
    data = battery.fixture("regression")
    x, y = torch.from_numpy(data.x.astype(np.float32)), torch.from_numpy(data.y.astype(np.float32)).reshape(-1, 1)
    epochs, rate = 20, 0.05

    def module() -> Any:
        model = torch.nn.Sequential(torch.nn.Linear(12, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
        with torch.no_grad():
            for k, weights in enumerate(model.parameters()):
                weights.copy_(torch.linspace(-0.5, 0.5, weights.numel()).reshape(weights.shape) + 0.1 * k)
        return model

    def predict(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        model = module()
        optimizer = torch.optim.SGD(model.parameters(), lr=rate)
        for _ in range(epochs):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(model(x[fit]), y[fit]).backward()
            optimizer.step()
        with torch.no_grad():
            return model(x[query]).numpy()

    # One batch holds every training row, so the shuffling of batches has no effect.
    controls = {"epochs": epochs, "batch_size": 64, "optimizer": {"type": "SGD", "lr": rate}}
    with battery.run([PredefinedSplit(data.fold), {"model": module(), "train_params": controls}], battery.dataset({"inputs": []}, data)) as result:
        observed = battery.pipeline_outcome(result, data)
        archive = Path(result.export(tmp_path / "node.n4a"))
    reference = battery.Outcome(
        folds=[battery.by_id(data, validation, predict(train, validation)) for train, validation in data.folds()],
        held_out=battery.by_id(data, data.test, predict(data.train, data.test)),
    )
    # float32 sums over a shuffled batch.
    assert battery.outcome_differences(observed, reference, {"rtol": 1e-5, "atol": 0}) == []
    assert np.ptp(list(observed.held_out.values())) > 0.1
    assert battery.replay_differences(replay.predict(archive, data.x[data.test]), {"predict": observed}, data) == []
