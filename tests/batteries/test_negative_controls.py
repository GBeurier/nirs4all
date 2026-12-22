"""The battery fails when an SDK makes one of four mistakes.

Each control runs the real pipeline on an input that reproduces the mistake,
then applies the comparison of the battery.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from . import _battery as battery

pytest.importorskip("n4m.roles")
pytestmark = pytest.mark.methods


def _case(case_id: str) -> dict[str, Any]:
    node, _, rest = case_id.partition("#")
    return next({**case, "node": node} for case in battery.nodes()[node]["cases"] if case["id"] == f"{node}#{rest}")


def _observe(case: dict[str, Any], data: battery.Fixture, steps: list[Any] | None = None, stored: Any = None) -> battery.Outcome:
    with battery.run(steps or battery.pipeline(case, data), stored or battery.dataset(case, data)) as result:
        return battery.pipeline_outcome(result, data)


def test_a_transform_fitted_on_validation_rows_is_detected() -> None:
    case = _case("preprocessing.scatter.msc#transform")
    data = battery.fixture(case["fixture"])
    node = battery.methods_node(case["node"], case["parameters"]).fit(data.x[data.train])
    leaked = copy.copy(data)
    # MSC learns a reference spectrum: here from all training rows, before the folds.
    leaked.x = node.transform(data.x)
    observed = _observe(case, data, battery.pipeline(case, data)[1:], battery.dataset(case, leaked))
    expected = battery.direct_outcome(case, data)
    for ours, theirs in zip(observed.folds, expected.folds, strict=True):
        assert battery.differences(ours, theirs)
    # The refit uses all training rows in both, so only the folds reveal the leak.
    np.testing.assert_allclose(list(observed.held_out.values()), list(expected.held_out.values()), rtol=1e-4)


def test_a_model_fitted_on_a_validation_row_is_detected() -> None:
    case = _case("models.pls.pls_regression#regressor")
    data = battery.fixture(case["fixture"])
    expected = battery.direct_outcome(case, data)
    train, validation = data.folds()[0]
    leaking = battery.by_id(data, validation, battery.direct_predict(case, data, np.sort(np.append(train, validation[0])), validation))
    assert len(battery.differences(leaking, expected.folds[0])) == len(validation)


def test_shuffled_identities_are_detected() -> None:
    case = _case("models.pls.pls_regression#regressor")
    data = battery.fixture(case["fixture"])
    expected = battery.direct_outcome(case, data)
    shuffled = copy.copy(data)
    shuffled.raw = {**data.raw, "sample_ids": [*np.roll(data.ids[:48], 1).tolist(), *np.roll(data.ids[48:], 1).tolist()]}
    with battery.run(battery.pipeline(case, data), battery.dataset(case, data)) as result:
        assert battery.outcome_differences(battery.pipeline_outcome(result, data), expected) == []
        found = battery.outcome_differences(battery.pipeline_outcome(result, shuffled), expected)
    assert any("missing" in text for text in found)
    assert any("refit: s" in text for text in found)


def test_shuffled_operands_are_detected() -> None:
    """Weights attached to the wrong rows change every fit."""
    case = _case("models.regularized.weighted_pls#regressor.weights")
    data = battery.fixture(case["fixture"])
    shuffled = battery.Fixture({**data.raw, "sample_weight": np.roll(data.raw["sample_weight"], 1).tolist()})
    observed = _observe(case, data, stored=battery.dataset(case, shuffled))
    assert len(battery.outcome_differences(observed, battery.direct_outcome(case, data))) == 60


@pytest.mark.parametrize(
    ("case_id", "wrong"),
    [
        ("models.pls.pls_regression#regressor", {"n_components": 3}),
        ("preprocessing.derivatives.savitzky_golay#transform", {"polyorder": 3}),
        ("filters.y_outlier#filter", {"threshold": 100.0}),
        ("splitters.kennard_stone#splitter", {"test_size": 0.5}),
    ],
)
def test_a_wrong_default_is_detected(case_id: str, wrong: dict[str, Any]) -> None:
    """An SDK whose own default differs from the declared one."""
    case = _case(case_id)
    data = battery.fixture(case["fixture"])
    (name, value), = wrong.items()
    declared = {p["name"]: p["default"] for p in battery.nodes()[case["node"]]["parameters"]}
    assert declared[name] != value and name not in case["parameters"]
    observed = _observe(case, data, battery.pipeline({**case, "parameters": {**case["parameters"], **wrong}}, data))
    assert battery.outcome_differences(observed, battery.direct_outcome(case, data))


def test_an_archive_with_another_state_is_detected(tmp_path: Path, replay: battery.ReplayProcess) -> None:
    """The replayed archive holds the same recipe, fitted with one changed target."""
    case = _case("models.pls.pls_regression#regressor")
    data = battery.fixture(case["fixture"])
    expected = battery.direct_outcome(case, data).held_out
    other = copy.copy(data)
    other.y = data.y.copy()
    other.y[data.train[0]] += 1.0
    replayed = {}
    for name, source in (("same", data), ("other", other)):
        with battery.run(battery.pipeline(case, source), battery.dataset(case, source)) as result:
            archive = Path(result.export(tmp_path / f"{name}.n4a"))
        replayed[name] = battery.by_id(data, data.test, replay.predict(archive, data.x[data.test])["predict"])
    assert battery.differences(replayed["same"], expected) == []
    assert len(battery.differences(replayed["other"], expected)) == len(data.test)
