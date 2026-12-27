"""One model per source: shared steps, no merge, and the choices that each source keeps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 64, 80
SPLITTER = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)
CONCAT = {"merge": {"sources": "concat"}}
FIXED = [StandardScaler(), PLSRegression(5)]


@pytest.fixture(scope="module")
def blocks() -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(42)
    sources = [(rng.normal(size=(TOTAL, width)) * np.geomspace(1, 5, width) + 4).astype(np.float32) for width in (14, 9)]
    return sources, sources[0][:, :5].sum(axis=1) + 0.5 * sources[1][:, 0] + rng.normal(scale=0.1, size=TOTAL)


def _dataset(sources: list[np.ndarray], y: np.ndarray) -> SpectroDataset:
    dataset = SpectroDataset("two_sources")
    for partition, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, TOTAL))):
        dataset.add_samples([block[rows] for block in sources], {"partition": partition})
        dataset.add_targets(y[rows])
    return dataset


def _by_source(steps: Any) -> dict[str, Any]:
    return {"branch": {"by_source": True, "steps": steps}}


def _components(*values: int) -> dict[str, Any]:
    return {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": {"_or_": list(values)}}}}


def _validation_error(model: Any, block: np.ndarray, y: np.ndarray) -> float:
    """RMSE of the predictions averaged by sample over the validation folds."""
    collected: dict[int, list[float]] = {}
    for fit, validation in SPLITTER.split(np.arange(TRAIN)):
        for row, value in zip(validation, np.ravel(model.fit(block[fit], y[fit]).predict(block[validation])), strict=True):
            collected.setdefault(int(row), []).append(float(value))
    rows = sorted(collected)
    return float(np.sqrt(np.mean((np.array([np.mean(collected[row]) for row in rows]) - y[rows]) ** 2)))


@pytest.mark.parametrize("merge", [[], [CONCAT]], ids=["alone", "merged"])
def test_every_source_fits_the_shared_steps_on_its_own_block(merge, blocks, tmp_path) -> None:
    sources, y = blocks
    with nirs4all.run([SPLITTER, _by_source(FIXED), *merge], _dataset(sources, y),
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final")
    assert sorted(row["branch_name"] for row in finals) == ["source_0", "source_1"]
    for row in finals:
        block = sources[int(row["branch_name"][-1])]
        expected = make_pipeline(StandardScaler(), PLSRegression(5)).fit(block[:TRAIN], y[:TRAIN]).predict(block[TRAIN:])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(expected), rtol=2e-6, atol=2e-6)


def test_the_first_source_keeps_the_parameter_with_the_lowest_validation_error(blocks, tmp_path) -> None:
    sources, y = blocks
    steps = {"source_0": [StandardScaler(), _components(3, 5, 7)], "source_1": FIXED}
    with nirs4all.run([SPLITTER, _by_source(steps)], _dataset(sources, y), workspace_path=tmp_path,
                      save_artifacts=False, save_charts=False, verbose=0) as result:
        final, = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final")
                  if row["branch_name"] == "source_0"]
    best = min((3, 5, 7), key=lambda count: _validation_error(make_pipeline(StandardScaler(), PLSRegression(count)), sources[0], y))
    expected = make_pipeline(StandardScaler(), PLSRegression(best)).fit(sources[0][:TRAIN], y[:TRAIN]).predict(sources[0][TRAIN:])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(expected), rtol=2e-6, atol=2e-6)


SCALED = [make_pipeline(StandardScaler(), PLSRegression(5)), make_pipeline(Normalizer(), PLSRegression(5))]
COUNTS = [make_pipeline(StandardScaler(), PLSRegression(count)) for count in (2, 5)]
STANDARD_FIRST, NORMALIZER_FIRST = ([{"_or_": scalers}, PLSRegression(5)] for scalers in ([StandardScaler(), Normalizer()], [Normalizer(), StandardScaler()]))


@pytest.mark.parametrize("steps, candidates", [
    (STANDARD_FIRST, (SCALED, SCALED)),
    (NORMALIZER_FIRST, (SCALED, SCALED)),
    ({"source_0": STANDARD_FIRST, "source_1": NORMALIZER_FIRST}, (SCALED, SCALED)),
    ({"source_0": FIXED, "source_1": [StandardScaler(), _components(2, 5)]}, (SCALED[:1], COUNTS)),
    ({"source_0": NORMALIZER_FIRST, "source_1": [StandardScaler(), _components(5, 2)]}, (SCALED, COUNTS)),
], ids=["shared", "shared-reversed", "opposite-orders", "second-source", "scaler-and-components"])
def test_every_source_keeps_the_choice_with_its_own_lowest_validation_error(steps, candidates, blocks, tmp_path) -> None:
    """The order of the options and the choices of the other source do not change the model of a source."""
    sources, y = blocks
    with nirs4all.run([SPLITTER, _by_source(steps), CONCAT], _dataset(sources, y),
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final")
        archives = [result.export(tmp_path / f"{row['branch_name']}.n4a", source=row) for row in finals]
    assert sorted(row["branch_name"] for row in finals) == ["source_0", "source_1"]
    for row, archive in zip(finals, archives, strict=True):
        index = int(row["branch_name"][-1])
        errors = [_validation_error(model, sources[index], y) for model in candidates[index]]
        best = candidates[index][int(np.argmin(errors))]
        expected = np.ravel(best.fit(sources[index][:TRAIN], y[:TRAIN]).predict(sources[index][TRAIN:]))
        assert row["val_score"] == pytest.approx(min(errors), abs=2e-6)
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=2e-6, atol=2e-6)
        replay = nirs4all.predict(archive, {"X": [block[TRAIN:] for block in sources]})
        np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=2e-6, atol=2e-6)
