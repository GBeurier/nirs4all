"""Every Methods node: direct call = pipeline = replayed archive.

One generic test per role. The nodes, their parameters and fixtures come from
``pack/nodes.v0.json``; the refusals of this SDK from ``pack/hosts/python.json``.
"""

from __future__ import annotations

import json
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
    assert battery.replay_differences(replay.predict(archive, data.x[data.test]), observed, data) == []


@pytest.mark.parametrize("case", _cases("transform"))
def test_transform(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("filter"))
def test_filter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("augmenter"))
def test_augmenter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", [case for case in _cases("augmenter") if battery.draws_per_row(case.values[0])])
def test_augmenter_batch(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    """The same nodes with one call for all rows."""
    _check({**case, "scope": "batch"}, tmp_path, replay, key=f"{case['id']}@batch")


@pytest.mark.parametrize("case", _cases("splitter"))
def test_splitter(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


@pytest.mark.parametrize("case", _cases("regressor"))
def test_regressor(case: dict[str, Any], tmp_path: Path, replay: battery.ReplayProcess) -> None:
    _check(case, tmp_path, replay)


def test_survival_catalog_recipe() -> None:
    """A survival model as a Core recipe: a named risk per fold and after the refit, no score.

    The dag-ml engine needs a score, so its refusal stays in ``hosts/python.json``.
    """
    from nirs4all_core import N4mRolePipeline

    import nirs4all

    (case,) = [case for case in battery.cases("regressor") if case["node"] == "models.heads.pls_cox"]
    data = battery.fixture(case["fixture"])
    result = nirs4all.run(battery.survival_recipe(case), battery.survival_record(data), engine="native", prediction_names=["risk"])
    *folds, refit = result.record["blocks"]
    assert {tuple(block["prediction_names"]) for block in (*folds, refit)} == {("risk",)}
    saved = json.dumps(refit["fitted"])
    held_out = N4mRolePipeline.from_json(saved).predict(data.x[data.test])
    observed = battery.Outcome(
        folds=[{key: row[0] for key, row in zip(block["sample_ids"], block["values"], strict=True)} for block in folds],
        held_out=battery.by_id(data, data.test, held_out),
    )
    assert battery.outcome_differences(observed, battery.direct_outcome(case, data)) == []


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


class _RecordingRidge(Ridge):
    """Keeps the rows of each fit, to look at the augmented training population."""

    fits: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> _RecordingRidge:
        type(self).fits.append(np.array(X))
        super().fit(X, y, sample_weight)
        return self


def _augmented_fits(case: dict[str, Any], data: battery.Fixture) -> tuple[list[np.ndarray], Any]:
    """Training rows of every model fit of an augmented run, and the seeds it reports."""
    _RecordingRidge.fits.clear()
    steps = [*battery.pipeline(case, data)[:-1], {"model": _RecordingRidge()}]
    with battery.run(steps, battery.dataset(case, data)) as result:
        (metadata,) = result.per_dataset.values()
        return list(_RecordingRidge.fits), metadata["augmentation_seeds"]


@pytest.mark.parametrize("scope", ["sample", "batch"])
@pytest.mark.parametrize("case", _cases("augmenter"))
def test_fold_training_rows_ignore_validation_rows(case: dict[str, Any], scope: str) -> None:
    """Changing the validation rows of a fold leaves its training rows as they are."""
    if case["id"] in battery.host()["refusals"]:
        pytest.skip("the pipeline refuses this node")
    case = {**case, "scope": scope}
    data = battery.fixture(case["fixture"])
    train, validation = data.folds()[0]
    changed = battery.Fixture(data.raw)
    changed.x = data.x.copy()
    changed.x[validation] = changed.x[validation] * 1.25 + 3.0
    parents = {row.tobytes() for row in data.x[train].astype(np.float32)}
    folds = []
    for source in (data, changed):
        fits, _ = _augmented_fits(case, source)
        # The fit of fold 0 holds its training rows, one child of each, and no validation row.
        (rows,) = [x for x in fits if len(x) == 2 * len(train) and {row.tobytes() for row in x.astype(np.float32)} >= parents]
        folds.append(rows)
    np.testing.assert_array_equal(folds[0], folds[1])


def test_unseeded_augmentation_varies_between_samples() -> None:
    """``sample_augmentation`` draws one variation per sample, and the run reports the seed."""
    case = next(c for c in battery.cases("augmenter") if c["id"] == "augmentation.drift.linear_drift#augmenter")
    data = battery.fixture(case["fixture"])
    fits, seeds = _augmented_fits(case, data)
    assert seeds == [[{"operator": "LinearDrift", "seed": 0}]]
    (refit,) = [x for x in fits if len(x) == 2 * len(data.train)]
    # Each child is its parent plus a straight line: its own offset and slope.
    drifts = [min((child - parent for parent in data.x[data.train]), key=lambda d: np.abs(np.diff(d, 2)).max()) for child in refit if not (child == data.x[data.train]).all(axis=1).any()]
    assert len(drifts) == len(data.train)
    assert np.ptp([drift[0] for drift in drifts]) > 0.01
