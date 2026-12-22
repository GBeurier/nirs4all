"""Native bundle fidelity against an isolated SDK 1.10.0 export witness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import nirs4all
from nirs4all.pipeline.bundle import BundleLoader

from . import _conformance_helpers as H
from ._archive_reference import historical_points, holdout_test_x
from ._registry import PipelineCase, get

pytestmark = [pytest.mark.parity, pytest.mark.slow]

# Original same-reader and cross-engine bands for these recipes.
_BUNDLE_IO_EXACT_TOL = 1e-6
_CROSS_ENGINE_YPRED_TOL = 1e-3

_ROUND_TRIP_CASES = (
    "round_trip_baseline_export_predict",
    "round_trip_with_y_processing_inverse",
)


def _max_abs_delta(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> float:
    """Max per-sample ``|a - b|`` over the shared sample ids (asserts the id sets agree)."""
    a_ids, b_ids = set(a), set(b)
    assert a_ids == b_ids, f"sample-id sets diverge: a-only={sorted(a_ids - b_ids)[:5]} b-only={sorted(b_ids - a_ids)[:5]}"
    return float(max(np.max(np.abs(a[s].ravel() - b[s].ravel())) for s in a_ids))


@pytest.mark.parametrize("case_name", _ROUND_TRIP_CASES)
def test_n4a_bundle_roundtrip_cross_engine_parity(case_name: str, tmp_path: Path) -> None:
    """Compare native scores, both current readers, and historical archived points."""
    case: PipelineCase = get(case_name)
    dagml = nirs4all.run(
        pipeline=case.pipeline,
        dataset=H.make_dataset(case),
        verbose=0,
        engine="dag-ml",
        results_path=str(tmp_path / f"dagml_results_{case_name}"),
        workspace_path=tmp_path / "workspace",
    )
    try:
        assert dagml.execution_engine == "dag-ml"
        assert dagml._dagml_results_dir is not None  # noqa: SLF001

        ids, x_test = holdout_test_x(case.dataset_key)
        historical = historical_points(case_name, ids, x_test)
        bundle = Path(dagml.export(tmp_path / "dagml.n4a"))
        assert bundle.is_file()
        loader_points = np.asarray(BundleLoader(bundle).predict(x_test), dtype=float).reshape(len(ids), -1)
        # The rows are evaluated in the order of their IDs. These IDs keep the order of the loader, so both round alike.
        rows = {"X": x_test, "sample_ids": [f"row-{position:03d}" for position in range(len(ids))]}
        public_points = np.asarray(nirs4all.predict(bundle, rows, engine="dag-ml").y_pred).reshape(len(ids), -1)
        assert loader_points.shape == public_points.shape == (len(ids), 1)
        assert historical.shape == (len(ids),)
        np.testing.assert_allclose(loader_points, public_points, atol=_BUNDLE_IO_EXACT_TOL, rtol=0)
        points_by_id = dict(zip(ids, loader_points, strict=True))
        native_by_id = H._final_test_pred_by_sample(dagml)  # noqa: SLF001
        assert native_by_id
        assert _max_abs_delta(points_by_id, native_by_id) <= _CROSS_ENGINE_YPRED_TOL
        historical_by_id = dict(zip(ids, historical[:, None], strict=True))
        assert _max_abs_delta(historical_by_id, points_by_id) <= _CROSS_ENGINE_YPRED_TOL
    finally:
        dagml.close()


def test_retrained_bundle_preserves_historical_test_points(tmp_path, monkeypatch) -> None:
    """Compare a fresh fit to both sklearn and the original measured retrain."""
    import hashlib
    import json

    from sklearn.cross_decomposition import PLSRegression

    from nirs4all.data.config import DatasetConfigs
    from tests._runner_guard import forbid_pipeline_runner

    from ._datasets import dataset_path
    from ._float32_targets import assert_float64_targets, float32_target_copy

    case = get("retrain_path_baseline")
    reference = json.loads((Path(__file__).parent / "fixtures/historical_retrain_points.json").read_text(encoding="utf-8"))
    root = Path(dataset_path(case.dataset_key))
    for name, digest in reference["input_files_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    dataset = H.make_dataset(case)
    cohort = dataset.get_dataset_at(0)
    train, test = {"partition": "train"}, {"partition": "test"}
    x_train = cohort.x(train, layout="2d")
    y_train = cohort.y(train).ravel()
    ids, x_test = holdout_test_x(case.dataset_key)
    y_test = cohort.y(test).ravel()
    historical = dict(reference["points"])
    assert len(reference["points"]) == len(historical) == len(ids) == 59
    assert set(historical) == set(ids)
    old = np.asarray([historical[i] for i in ids])
    # SDK 1.10.0 scored float32-rounded targets; the retrained run below keeps float64 y_test exactly.
    historical_y_test = DatasetConfigs(float32_target_copy(root, tmp_path), **case.dataset_kwargs).get_dataset_at(0).y(test).ravel()
    np.testing.assert_allclose(np.sqrt(np.mean((old - historical_y_test) ** 2)), reference["metrics"]["rmse"], rtol=0, atol=1e-12)

    def snv(x):
        return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)

    expected = PLSRegression(n_components=10).fit(snv(x_train), y_train).predict(snv(x_test)).ravel()
    monkeypatch.chdir(tmp_path)
    with nirs4all.run(case.pipeline, dataset, engine="dag-ml", verbose=0, save_charts=False) as initial:
        bundle = initial.export(tmp_path / "source.n4a")
    source_bytes = bundle.read_bytes()

    splits = list(case.pipeline[1].split(x_train))
    fit_populations = [indices for indices, _ in splits] + [np.arange(len(x_train))]
    fits = []
    fit = PLSRegression.fit

    def train_only(self, x, y, *args, **kwargs):
        assert self.n_components == 10
        population = fit_populations[len(fits)]
        expected_x = snv(x_train[population])
        assert x.shape == expected_x.shape
        actual_order = np.argsort(x[:, 0])
        expected_order = np.argsort(expected_x[:, 0])
        np.testing.assert_allclose(x[actual_order], expected_x[expected_order], rtol=0, atol=_BUNDLE_IO_EXACT_TOL)
        np.testing.assert_array_equal(np.asarray(y).ravel()[actual_order], y_train[population][expected_order])
        fits.append(len(population))
        return fit(self, x, y, *args, **kwargs)

    forbid_pipeline_runner(monkeypatch)
    monkeypatch.setattr(PLSRegression, "fit", train_only)
    with nirs4all.retrain(
        bundle,
        dataset,
        engine="dag-ml",
        verbose=0,
        save_charts=False,
        save_artifacts=False,
        results_path=tmp_path / "retrained-results",
    ) as retrained:
        assert retrained.execution_engine == "dag-ml"
        assert np.isfinite(retrained.cv_best_score)
        for fold, (_, validation) in enumerate(splits):
            (assessed,) = retrained.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            assert sorted(assessed["sample_indices"]) == sorted(validation)
        (heldout,) = retrained.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        lineage = retrained._retrain_lineage  # noqa: SLF001 - retrain evidence in exported host bundle.
        assert lineage["learned_state_reused"] is False
        assert lineage["new_artifact_count"] == 1
        assert list(heldout["sample_indices"]) == ids
        np.testing.assert_array_equal(np.asarray(heldout["y_true"]).ravel(), y_test)
        assert_float64_targets(retrained, root, **case.dataset_kwargs)
        actual = np.asarray(heldout["y_pred"]).ravel()
        assert actual.shape == old.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=0, atol=_CROSS_ENGINE_YPRED_TOL)
        np.testing.assert_allclose(actual, old, rtol=0, atol=_CROSS_ENGINE_YPRED_TOL)
        np.testing.assert_allclose(retrained.best_rmse, reference["metrics"]["rmse"], rtol=0, atol=_CROSS_ENGINE_YPRED_TOL)
        retrained_bundle = retrained.export(tmp_path / "retrained.n4a")
    identity = [f"sample-{i}" for i in ids]
    cold = nirs4all.predict(retrained_bundle, x_test, sample_ids=identity, verbose=0)
    assert list(cold.sample_ids) == identity
    np.testing.assert_allclose(np.asarray(cold.y_pred).ravel(), actual, atol=_BUNDLE_IO_EXACT_TOL, rtol=0)
    assert fits == [117, 117, 117, 130]
    assert bundle.read_bytes() == source_bytes
