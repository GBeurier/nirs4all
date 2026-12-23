"""Synthetic rows added before a run train with their origin and are never evaluated."""

import base64

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 30, 36
RNG = np.random.default_rng(17)
X = RNG.normal(size=(TOTAL, 5)).astype(np.float32)
Y = 3 * X[:, 0] + 5 + RNG.normal(size=TOTAL) / 5
NOISY = (X[:TRAIN, None] + RNG.normal(size=(TRAIN, 2, 5)) * 0.3).astype(np.float32)


def _dataset(count: int = 2, *, selector: dict | None = None, processing: str = "raw", validation: bool = False) -> SpectroDataset:
    data = SpectroDataset("synthetic")
    cuts = [("train", 0, 24), ("val", 24, TRAIN)] if validation else [("train", 0, TRAIN)]
    for partition, start, stop in [*cuts, ("test", TRAIN, TOTAL)]:
        data.add_samples(X[start:stop], {"partition": partition})
        data.add_targets(Y[start:stop])
    selector = {"partition": "train"} if selector is None else selector
    rows = len(data.index_column("sample", selector))
    source = np.concatenate([NOISY, NOISY[:TOTAL - TRAIN]])[:rows, :count]
    data.augment_samples(source.reshape(-1, 5), [processing], "noise", selector, count)
    return data


def _direct(fit: np.ndarray, query: np.ndarray, count: int, alpha: float = 1.0) -> np.ndarray:
    rows = np.concatenate([X[fit], NOISY[fit, :count].reshape(-1, 5)])
    targets = np.concatenate([Y[fit], np.repeat(Y[fit], count)])
    return np.ravel(make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(rows, targets).predict(X[query]))


def _final(result, model: str | None = None) -> np.ndarray:
    rows = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True) if model is None or row["model_name"] == model]
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0]["sample_indices"], np.arange(TRAIN, TOTAL))
    return np.ravel(rows[0]["y_pred"])


@pytest.mark.parametrize("processings", [["raw"], "raw"])
def test_augmented_data_is_stored_under_an_existing_processing(processings) -> None:
    data = SpectroDataset("stored")
    data.add_samples(X[:3])
    data.augment_samples(NOISY[[0, 2], 0], processings, "noise", count=[1, 0, 1])
    np.testing.assert_array_equal(data.x_rows([0, 1, 2]), X[:3])
    np.testing.assert_array_equal(data.x_rows([3, 4]), NOISY[[0, 2], 0])


@pytest.mark.parametrize("count", [1, 2])
def test_synthetic_rows_stay_in_the_training_side_of_their_origin(tmp_path, count: int) -> None:
    recipe = [KFold(3), StandardScaler(), {"model": Ridge()}]
    with nirs4all.run(recipe, _dataset(count), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        oof = np.empty(TRAIN)
        for fold, (fit, validation) in enumerate(KFold(3).split(X[:TRAIN])):
            oof[validation] = _direct(fit, validation, count)
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[validation], rtol=0, atol=2e-6)
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((oof - Y[:TRAIN]) ** 2)), abs=2e-6)
        np.testing.assert_allclose(_final(result), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), count), rtol=0, atol=2e-6)


def test_synthetic_rows_train_without_a_splitter(tmp_path) -> None:
    with nirs4all.run([StandardScaler(), {"model": Ridge()}], _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        np.testing.assert_allclose(_final(result), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), 2), rtol=0, atol=2e-6)


def test_declared_validation_rows_beside_synthetic_rows_are_left_out_with_a_warning(tmp_path) -> None:
    """The validation rows neither train nor choose. SDK 1.10.0 stopped with an error of the engine."""
    recipe = [StandardScaler(), {"model": Ridge()}]
    with (
        pytest.warns(UserWarning, match="The 6 rows of the declared validation set are not used"),
        nirs4all.run(recipe, _dataset(validation=True), workspace_path=tmp_path, save_charts=False, verbose=0) as result,
    ):
        expected = _direct(np.arange(24), np.arange(TRAIN, TOTAL), 2)
        np.testing.assert_allclose(_final(result), expected, rtol=0, atol=2e-6)
        assert result.best_rmse == pytest.approx(np.sqrt(np.mean((expected - Y[TRAIN:]) ** 2)), abs=2e-6)
        assert not any(set(range(24, TRAIN)) & set(row["sample_indices"]) for row in result.predictions.filter_predictions(load_arrays=False))


def test_successive_models_share_folds_of_observed_rows(tmp_path) -> None:
    recipe = [KFold(3), StandardScaler(), {"model": Ridge(), "name": "weak"}, {"model": Ridge(20.0), "name": "strong"}]
    with nirs4all.run(recipe, _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        for name, alpha in [("weak", 1.0), ("strong", 20.0)]:
            np.testing.assert_allclose(_final(result, name), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), 2, alpha), rtol=0, atol=2e-6)
        for row in result.predictions.filter_predictions(partition="val", load_arrays=False):
            assert max(row["sample_indices"]) < TOTAL


@pytest.mark.parametrize("dataset, recipe, message", [
    ({"selector": {}}, [KFold(3)], "can only train a model"),
    ({"processing": "noise"}, [KFold(3)], "values for the synthetic rows only"),
    ({}, [{"sample_augmentation": {"transformers": [StandardScaler()], "count": 1}}, KFold(3)], "already holds synthetic rows"),
], ids=["other-partitions", "new-processing", "fitted-augmenter"])
def test_unsupported_synthetic_rows_are_refused_before_training(tmp_path, monkeypatch, dataset, recipe, message) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    with pytest.raises(RtError, match=message):
        nirs4all.run([*recipe, {"model": Ridge()}], _dataset(**dataset), workspace_path=tmp_path, save_charts=False, verbose=0)


@pytest.mark.parametrize("splitter", [[KFold(3)], []], ids=["cv", "no-splitter"])
@pytest.mark.filterwarnings("ignore::nirs4all.pipeline.dagml.full_train.NoSplitEvaluationWarning")
def test_the_prediction_of_a_synthetic_row_keeps_its_own_id_and_the_target_of_its_origin(tmp_path, splitter) -> None:
    spectra = np.concatenate([X, NOISY.reshape(-1, 5)])
    origins = np.concatenate([np.arange(TOTAL), np.repeat(np.arange(TRAIN), 2)])
    folds = [fit for fit, _ in KFold(3).split(X[:TRAIN])] if splitter else [np.arange(TRAIN)]
    with nirs4all.run([*splitter, {"model": Ridge()}], _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        for fold, fit in enumerate(folds):
            row, = result.predictions.filter_predictions(partition="train", fold_id=str(fold) if splitter else "final", load_arrays=True)
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(np.isin(origins, fit)))
            assert len(set(row["metadata"]["physical_sample_id"])) == len(ids)
            names = dict(zip(ids.tolist(), row["metadata"]["physical_sample_id"], strict=True))
            assert row["metadata"]["origin_sample_id"] == [names[origin] for origin in origins[ids]]
            np.testing.assert_allclose(np.ravel(row["y_true"]), Y[origins[ids]], rtol=1e-6)
            expected = Ridge().fit(spectra[ids], Y[origins[ids]]).predict(spectra[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=0, atol=2e-6)


def test_the_workspace_keeps_the_origin_of_each_augmented_row(tmp_path) -> None:
    augment = {"sample_augmentation": {"transformers": [FunctionTransformer(np.negative)], "count": 1, "selection": "all"}}
    workspace, exported = tmp_path / "workspace", tmp_path / "train.parquet"
    with nirs4all.run([augment, KFold(3), {"model": Ridge()}], (X, Y), workspace_path=workspace, save_charts=False, verbose=0) as result:
        measured = {row["id"]: row for row in result.predictions.filter_predictions(load_arrays=True)}
    for row in measured.values():
        names, made = row["metadata"]["physical_sample_id"], np.asarray(row["sample_indices"]) >= TOTAL
        assert ("origin_sample_id" in row["metadata"]) == made.any() == (row["partition"] == "train" and row["fold_id"] in {"0", "1", "2"})
        if made.any():
            values = [int(np.argmin(np.abs(Y - value))) for value in np.ravel(row["y_true"])]  # Every target is unique.
            position = {index: name for index, name in zip(row["sample_indices"], names, strict=True) if index < TOTAL}
            assert row["metadata"]["origin_sample_id"] == [position[index] for index in values]
    with WorkspaceStore.open_readonly(workspace) as store:
        assert {row["prediction_id"]: row["sample_metadata"] for row in store.iter_prediction_records()} == {key: row["metadata"] for key, row in measured.items()}
    exported.write_bytes(base64.b64decode(export_prediction_arrays(str(workspace), {"format": "parquet", "partition": "train"})["content_base64"]))
    for opened in (Predictions.from_workspace(workspace), Predictions.from_parquet(exported)):
        with opened as predictions:
            rows = predictions.filter_predictions(partition="train", load_arrays=True)
            assert len(rows) == 6
            for row in rows:
                assert row["metadata"] == measured[row["id"]]["metadata"]
