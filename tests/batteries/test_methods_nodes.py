"""Every Methods node: direct call = pipeline = replayed archive.

One generic test per role. The nodes, their parameters and fixtures come from
``pack/nodes.v0.json``; the refusals of this SDK from ``pack/hosts/python.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit

from . import _battery as battery

pytest.importorskip("n4m.roles")
pytestmark = pytest.mark.methods


def _cases(role: str) -> list[Any]:
    return [pytest.param(case, id=case["id"]) for case in battery.cases(role)]


def _check(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess, *, sources: bool = True, key: str | None = None) -> None:
    data = battery.fixture(case["fixture"])
    key = key or case["id"]
    refusal = battery.host()["refusals"].get(key)
    tolerance = battery.host()["tolerances"].get(key) or battery.host()["tolerances"].get(f"role:{case['role']}")
    steps, stored = battery.pipeline(case, data, sources=sources), battery.dataset(case, data, sources=sources)

    if case["direct"]["outcome"] == "refused":
        # Methods refuses this input. The pipeline must refuse it too, not work around it.
        with pytest.raises(Exception, match=case["direct"]["status"]):
            battery.direct_predict(case, data, data.train, data.test)
        with pytest.raises(Exception) as error:
            battery.run(steps, stored)
        expected = refusal["message"] if refusal else case["direct"]["detail"]
        assert expected and expected in str(error.value)
        return

    outputs = ["predict", *(["predict_proba"] if "predict_proba" in case["compare"] else [])]
    direct = {output: battery.direct_outcome(case, data, output) for output in outputs}
    if refusal is not None:
        assert refusal["stage"] == "pipeline"
        with pytest.raises(Exception) as error:
            battery.run(steps, stored)
        assert refusal["message"] in str(error.value)
        if refusal["kind"] == "defect":
            pytest.xfail(refusal["reason"])
        return

    with battery.run(steps, stored) as result:
        observed = {output: battery.pipeline_outcome(result, data, output) for output in outputs}
        archive = Path(result.export(tmp_path / "node.n4a"))
    for output in outputs:
        assert battery.outcome_differences(observed[output], direct[output], tolerance) == []
    replayed = battery.by_id(data, data.test, replay.predict(archive, data.x[data.test]))
    assert battery.differences(replayed, observed["predict"].held_out) == []


@pytest.mark.parametrize("case", _cases("transform"))
def test_transform(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("filter"))
def test_filter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("augmenter"))
def test_augmenter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("splitter"))
def test_splitter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("regressor"))
def test_regressor(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("classifier"))
def test_classifier(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("form", ["sources", "blocks"])
@pytest.mark.parametrize("case", _cases("multi_source"))
def test_multi_source(case: dict[str, Any], form: str, tmp_path: Path, replay: battery.ReplayProcess) -> None:
    """Three dataset sources, and one table with declared block widths."""
    _check(case, tmp_path, replay, sources=form == "sources", key=f"{case['id']}@{form}")


# The declaration ------------------------------------------------------------


def test_declaration_covers_the_installed_methods() -> None:
    """A node that Methods admits is declared with the same roles and defaults."""
    from n4m import roles

    declared = battery.declaration()
    excluded = {entry["id"] for entry in declared["excluded"]}
    installed = {method["method_id"]: method for method in roles.manifest()["methods"]}
    assert installed.keys() == battery.nodes().keys() | excluded
    for node_id, node in battery.nodes().items():
        method = installed[node_id]
        assert node["roles"] == method["roles"]
        assert node["cases"]
        assert {p["name"]: p["default"] for p in node["parameters"]} == {p["name"]: p["default"] for p in method["params"]}
        assert {case["role"] for case in node["cases"]}


def test_host_entries_name_declared_cases() -> None:
    names = {case["id"] for node in battery.declaration()["nodes"] for case in node["cases"]}
    roles = {f"role:{case['role']}" for node in battery.declaration()["nodes"] for case in node["cases"]}
    for key, entry in battery.host()["refusals"].items():
        assert key.partition("@")[0] in names
        assert entry["kind"] in ("scope", "defect") and entry["reason"] and entry["message"]
    for key, entry in battery.host()["tolerances"].items():
        assert key.partition("@")[0] in names | roles
        assert entry["reason"]


@pytest.mark.parametrize("node", [pytest.param(node, id=node["id"]) for node in battery.declaration()["nodes"] if node["refusals"]])
def test_missing_operands_are_refused(node: dict[str, Any]) -> None:
    """Each required input and parameter has its declared Methods refusal."""
    from n4m import N4MError, roles

    case = {**node["cases"][0], "node": node["id"]}
    data = battery.fixture(case["fixture"])
    rows = data.train
    for refusal in node["refusals"]:
        without = refusal.get("without_input")
        given = {name: value for name, value in case["parameters"].items() if name != refusal.get("without_parameter")}
        reduced = {**case, "inputs": [name for name in case["inputs"] if name != without]}
        inputs = battery.fit_inputs(reduced, data, rows)
        target = data.y[rows] if {"y", "labels"} & set(reduced["inputs"]) else None
        estimator = roles.method_class(node["id"])(**given)
        with pytest.raises(N4MError) as error:
            if case["role"] == "splitter":
                list(estimator.split(data.x[rows], target, **inputs))
            elif case["role"] == "augmenter":
                estimator.augment(data.x[rows], target, **inputs)
            else:
                estimator.fit(data.x[rows], target, **inputs)
        assert str(error.value).startswith(refusal["status"])
        assert refusal["detail"] in str(error.value)


@pytest.mark.parametrize("case", _cases("augmenter"))
def test_augmented_rows_do_not_depend_on_other_rows(case: dict[str, Any]) -> None:
    """Children are drawn once, before the folds, so a draw must not mix rows.

    Otherwise the validation rows of a fold change the rows it is fitted on.
    """
    if case["id"] in battery.host()["refusals"]:
        pytest.skip("the pipeline refuses this node")
    data = battery.fixture(case["fixture"])
    rows, half = data.train, len(data.train) // 2
    node = battery.methods_node(case["node"], case["parameters"])
    changed = data.x[rows].copy()
    changed[half:] *= 1.25
    first, second = (node.augment(x, **battery.fit_inputs(case, data, rows)) for x in (data.x[rows], changed))
    same = np.array_equal(first[:half], second[:half])
    if case["id"] in battery.host()["defects"]:
        assert not same, "the defect is fixed: remove its entry"
        pytest.xfail(battery.host()["defects"][case["id"]])
    assert same


class _RecordingRidge(Ridge):
    """Keeps the rows of each fit, to look at the augmented training population."""

    fits: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> _RecordingRidge:
        type(self).fits.append(np.array(X))
        super().fit(X, y, sample_weight)
        return self


def test_unseeded_augmentation_varies_between_samples() -> None:
    """``sample_augmentation`` draws one variation per sample by default."""
    import nirs4all

    case = next(c for c in battery.cases("augmenter") if c["id"] == "augmentation.drift.linear_drift#augmenter")
    data = battery.fixture(case["fixture"])
    _RecordingRidge.fits.clear()
    steps = [{"sample_augmentation": {"transformers": [battery.node_token(case)], "count": 1}}, PredefinedSplit(data.fold), {"model": _RecordingRidge()}]
    with nirs4all.run(steps, battery.dataset(case, data), engine="dag-ml", verbose=0, save_charts=False, save_artifacts=False):
        (refit,) = [x for x in _RecordingRidge.fits if len(x) == 2 * len(data.train)]
    # Each child is its parent plus a straight line: its own offset and slope.
    drifts = [min((child - parent for parent in data.x[data.train]), key=lambda d: np.abs(np.diff(d, 2)).max()) for child in refit if not (child == data.x[data.train]).all(axis=1).any()]
    assert len(drifts) == len(data.train)
    if np.ptp([drift[0] for drift in drifts]) < 0.01:
        pytest.xfail("defect: without a seed, one call per row uses seed 0 each time, so all rows get the same draw")
