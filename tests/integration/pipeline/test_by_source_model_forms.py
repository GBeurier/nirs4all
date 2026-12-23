"""One model per source: shared steps, no merge, and the choices that each source keeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.bundle import BundleLoader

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
    with nirs4all.run([SPLITTER, _by_source(FIXED), *merge], _dataset(sources, y), engine="dag-ml",
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    assert sorted(row["branch_name"] for row in finals) == ["source_0", "source_1"]
    for row in finals:
        block = sources[int(row["branch_name"][-1])]
        expected = make_pipeline(StandardScaler(), PLSRegression(5)).fit(block[:TRAIN], y[:TRAIN]).predict(block[TRAIN:])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(expected), rtol=2e-6, atol=2e-6)


def test_the_first_source_keeps_the_parameter_with_the_lowest_validation_error(blocks, tmp_path) -> None:
    sources, y = blocks
    steps = {"source_0": [StandardScaler(), _components(3, 5, 7)], "source_1": FIXED}
    with nirs4all.run([SPLITTER, _by_source(steps)], _dataset(sources, y), engine="dag-ml", workspace_path=tmp_path,
                      save_artifacts=False, save_charts=False, verbose=0) as result:
        final, = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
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
    with nirs4all.run([SPLITTER, _by_source(steps), CONCAT], _dataset(sources, y), engine="dag-ml",
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        archive = result.export(tmp_path / "sources.n4a")
    outputs = BundleLoader(archive).predict_outputs(np.concatenate([block[TRAIN:] for block in sources], axis=1))
    assert sorted(row["branch_name"] for row in finals) == ["source_0", "source_1"]
    for row in finals:
        index = int(row["branch_name"][-1])
        errors = [_validation_error(model, sources[index], y) for model in candidates[index]]
        best = candidates[index][int(np.argmin(errors))]
        expected = np.ravel(best.fit(sources[index][:TRAIN], y[:TRAIN]).predict(sources[index][TRAIN:]))
        assert row["val_score"] == pytest.approx(min(errors), abs=2e-6)
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(np.ravel(outputs[f"output:source_{index}"]), expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("in_process", [True, False], ids=["in-process", "subprocess"])
def test_ranked_refits_follow_the_own_order_of_every_source(in_process, blocks, tmp_path, monkeypatch) -> None:
    """With top_k, the second model of a source is its own second choice."""
    if not in_process:
        from tests.integration.parity._dagml_cli import dagml_cli_path

        if not dagml_cli_path().exists():
            pytest.skip("the dag-ml-cli program is not built")
        monkeypatch.setenv("N4A_DAGML_CLI", str(dagml_cli_path()))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if in_process else "0")
    sources, y = blocks
    steps = {"source_0": NORMALIZER_FIRST, "source_1": [StandardScaler(), _components(1, 2, 5)]}
    counts = [make_pipeline(StandardScaler(), PLSRegression(count)) for count in (1, 2, 5)]
    with nirs4all.run([SPLITTER, _by_source(steps), CONCAT], _dataset(sources, y), engine="dag-ml", refit={"top_k": 2},
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "ranked.n4a")
    outputs = BundleLoader(archive).predict_outputs(np.concatenate([block[TRAIN:] for block in sources], axis=1))
    for index, candidates in enumerate((SCALED, counts)):
        ordered = sorted(candidates, key=lambda model: _validation_error(model, sources[index], y))
        for name, model in zip((f"output:source_{index}", f"output:source_{index}:rank:2"), ordered, strict=False):
            expected = model.fit(sources[index][:TRAIN], y[:TRAIN]).predict(sources[index][TRAIN:])
            np.testing.assert_allclose(np.ravel(outputs[name]), np.ravel(expected), rtol=2e-6, atol=2e-6)
    # The reopened workspace gives the same four models.
    finals = Predictions.from_workspace(tmp_path / "workspace", load_arrays=True).filter_predictions(partition="test", fold_id="final", load_arrays=True)
    assert len({row["chain_id"] for row in finals}) == 4
    replayed = [np.ravel(nirs4all.predict(chain_id=row["chain_id"], data=np.concatenate([block[TRAIN:] for block in sources], axis=1),
                                          workspace_path=tmp_path / "workspace", trust_host_state=True).y_pred) for row in finals]
    for row, values in zip(finals, replayed, strict=True):
        np.testing.assert_allclose(values, np.ravel(row["y_pred"]), rtol=2e-6, atol=2e-6)
    for own in outputs.values():
        assert sum(np.allclose(values, np.ravel(own), rtol=2e-6, atol=2e-6) for values in replayed) == 1


def _shifted(blocks: tuple[list[np.ndarray], np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Move the test rows away: a step fitted on them would change every prediction."""
    sources = [block.copy() for block in blocks[0]]
    for block in sources:
        block[TRAIN:] += 50
    return sources, blocks[1]


def _forbid_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    for model in (Ridge, PCA, StandardScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **kwargs: pytest.fail("a replay must not fit"))


def test_a_stack_of_sources_with_their_own_steps_replays_like_scikit_learn(blocks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each source keeps its own steps and columns, in the run, in its archive and in the reopened workspace."""
    sources, y = _shifted(blocks)
    cv, project = KFold(3, shuffle=True, random_state=42), tmp_path / "workspace"
    steps = {"source_0": [StandardScaler(), {"model": Ridge(alpha=0.5), "name": "A"}], "source_1": [PCA(3), {"model": Ridge(alpha=0.8), "name": "B"}]}
    with nirs4all.run([StandardScaler(), cv, _by_source(steps), {"merge": "predictions"}, {"model": Ridge(alpha=0.1), "name": "Last"}], _dataset(sources, y),
                      workspace_path=project, save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "stack.n4a")

    models = [make_pipeline(StandardScaler(), StandardScaler(), Ridge(alpha=0.5)), make_pipeline(StandardScaler(), PCA(3), Ridge(alpha=0.8))]
    columns = np.column_stack([cross_val_predict(model, block[:TRAIN], y[:TRAIN], cv=cv) for model, block in zip(models, sources, strict=True)])
    future = np.column_stack([model.fit(block[:TRAIN], y[:TRAIN]).predict(block[TRAIN:]) for model, block in zip(models, sources, strict=True)])
    expected = {"A": future[:, 0], "B": future[:, 1], "Last": Ridge(alpha=0.1).fit(columns, y[:TRAIN]).predict(future)}

    rows = {row["model_name"]: row for row in Predictions.from_workspace(project).filter_predictions(partition="test", fold_id="final", load_arrays=True)}
    assert {name: (row["branch_name"], row["n_features"]) for name, row in rows.items()} == {"A": ("source_0", 14), "B": ("source_1", 3), "Last": ("", 2)}
    for name, row in rows.items():
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[name][np.asarray(row["sample_indices"]) - TRAIN], rtol=2e-5, atol=2e-5)
    _forbid_fits(monkeypatch)
    spectra = np.hstack(sources)[TRAIN:][::-1]
    reopened = nirs4all.predict(data=spectra, chain_id=rows["Last"]["chain_id"], workspace_path=project, trust_host_state=True, verbose=0)
    for replay in (reopened, nirs4all.predict(archive, spectra, verbose=0)):
        np.testing.assert_allclose(np.ravel(replay.y_pred), expected["Last"][::-1], rtol=2e-5, atol=2e-5)


def test_the_folds_of_every_source_come_back_from_the_workspace(blocks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each fold model of a source fits its scaler on its own rows; the average and the final model belong to that source only."""
    sources, y = _shifted(blocks)
    cv, project = KFold(2), tmp_path / "workspace"
    with nirs4all.run([cv, _by_source([StandardScaler(), {"model": Ridge(alpha=0.5)}]), {"merge": "auto"}], _dataset(sources, y),
                      workspace_path=project, save_charts=False, verbose=0) as result:
        finals = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=False)
        archives = {row["branch_name"]: result.export(tmp_path / f"{row['branch_name']}.n4a", source=row) for row in finals}
    stored = Predictions.from_workspace(project)
    models = {}
    for name, block in zip(("source_0", "source_1"), sources, strict=True):
        folds = {str(fold): make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(block[fit], y[fit]) for fold, (fit, _) in enumerate(cv.split(block[:TRAIN]))}
        models[name] = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(block[:TRAIN], y[:TRAIN])
        for fold, (_, held_out) in enumerate(cv.split(block[:TRAIN])):
            (row,) = stored.filter_predictions(partition="val", fold_id=str(fold), branch_name=name, load_arrays=True)
            np.testing.assert_array_equal(np.sort(row["sample_indices"]), held_out)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), folds[str(fold)].predict(block[row["sample_indices"]]), rtol=2e-5, atol=2e-5)
        points = {fold: model.predict(block) for fold, model in folds.items()}
        for fold, values in {**points, "avg": np.mean(list(points.values()), axis=0), "final": models[name].predict(block)}.items():
            (row,) = stored.filter_predictions(partition="test", fold_id=fold, branch_name=name, load_arrays=True)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), values[row["sample_indices"]], rtol=2e-5, atol=2e-5)
    expected = {name: model.predict(block[TRAIN:]) for (name, model), block in zip(models.items(), sources, strict=True)}
    _forbid_fits(monkeypatch)
    for (name, archive), block in zip(sorted(archives.items()), sources, strict=True):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, block[TRAIN:], verbose=0).y_pred), expected[name], rtol=2e-5, atol=2e-5)
