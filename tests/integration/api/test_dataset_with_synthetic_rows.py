"""Synthetic rows added before a run train with their origin and are never evaluated."""


import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 30, 36
RNG = np.random.default_rng(17)
X = RNG.normal(size=(TOTAL, 5))
Y = 3 * X[:, 0] + 5 + RNG.normal(size=TOTAL) / 5
NOISY = X[:TRAIN, None] + RNG.normal(size=(TRAIN, 2, 5)) * 0.3


def _dataset(count: int = 2, *, selector: dict | None = None, processing: str = "raw", validation: bool = False) -> SpectroDataset:
    data = SpectroDataset("synthetic")
    cuts = [("train", 0, 24), ("val", 24, TRAIN)] if validation else [("train", 0, TRAIN)]
    for partition, start, stop in [*cuts, ("test", TRAIN, TOTAL)]:
        data.add_samples(X[start:stop], {"partition": partition})
        data.add_targets(Y[start:stop])
    selector = {"partition": "train"} if selector is None else selector
    rows = len(data.index_column("sample", selector))
    source = np.concatenate([NOISY, NOISY[:TOTAL - TRAIN]])[:rows, :count]
    data.augment_samples(source.reshape(-1, 5), "noise", selector, count, processings=[processing])
    return data


def _direct(fit: np.ndarray, query: np.ndarray, count: int, alpha: float = 1.0) -> np.ndarray:
    rows = np.concatenate([X[fit], NOISY[fit, :count].reshape(-1, 5)])
    targets = np.concatenate([Y[fit], np.repeat(Y[fit], count)])
    return np.ravel(make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(rows, targets).predict(X[query]))


def _final(result, model: str | None = None) -> np.ndarray:
    rows = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final") if model is None or row["model_name"] == model]
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0]["sample_indices"], np.arange(TRAIN, TOTAL))
    return np.ravel(rows[0]["y_pred"])


@pytest.mark.parametrize("processings", [["raw"], "raw"])
def test_augmented_data_is_stored_under_an_existing_processing(processings) -> None:
    data = SpectroDataset("stored")
    data.add_samples(X[:3])
    data.augment_samples(NOISY[[0, 2], 0], "noise", count=[1, 0, 1], processings=processings)
    np.testing.assert_array_equal(data.x_rows([0, 1, 2]), X[:3])
    np.testing.assert_array_equal(data.x_rows([3, 4]), NOISY[[0, 2], 0])


@pytest.mark.parametrize("count", [1, 2])
def test_synthetic_rows_stay_in_the_training_side_of_their_origin(tmp_path, count: int) -> None:
    recipe = [KFold(3), StandardScaler(), {"model": Ridge()}]
    with nirs4all.run(recipe, _dataset(count), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        oof = np.empty(TRAIN)
        for fold, (fit, validation) in enumerate(KFold(3).split(X[:TRAIN])):
            oof[validation] = _direct(fit, validation, count)
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=f"fold{fold}")
            np.testing.assert_array_equal(row["sample_indices"], validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[validation], rtol=0, atol=2e-6)
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((oof - Y[:TRAIN]) ** 2)), abs=2e-6)
        np.testing.assert_allclose(_final(result), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), count), rtol=0, atol=2e-6)


def test_synthetic_rows_train_without_a_splitter(tmp_path) -> None:
    with nirs4all.run([StandardScaler(), {"model": Ridge()}], _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        np.testing.assert_allclose(_final(result), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), 2), rtol=0, atol=2e-6)


class NotedRidge(Ridge):
    """Note the targets of each fit."""

    learned: list[set[float]] = []

    def fit(self, X, y, **options):
        self.learned.append(set(np.ravel(y)))
        return super().fit(X, y, **options)


def test_declared_validation_rows_beside_synthetic_rows_choose_the_model_and_never_train(tmp_path) -> None:
    """SDK 1.10.0 stopped with an error of the engine."""
    NotedRidge.learned.clear()
    held, tested = np.arange(24, TRAIN), np.arange(TRAIN, TOTAL)
    recipe = [StandardScaler(), {"model": NotedRidge(), "alpha": {"_or_": [0.01, 200.0]}}]
    with nirs4all.run(recipe, _dataset(validation=True), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        errors = {alpha: np.sqrt(np.mean((_direct(np.arange(24), held, 2, alpha) - Y[held]) ** 2)) for alpha in (0.01, 200.0)}
        chosen = min(errors, key=errors.get)
        assert result.cv_best_score == pytest.approx(errors[chosen], abs=2e-6)
        expected = _direct(np.arange(24), tested, 2, chosen)
        np.testing.assert_allclose(_final(result), expected, rtol=0, atol=2e-6)
        assert result.best_rmse == pytest.approx(np.sqrt(np.mean((expected - Y[TRAIN:]) ** 2)), abs=2e-6)
        for row in result.predictions.filter_predictions():
            assert (row["partition"] == "val") == (set(row["sample_indices"]) == set(held))
    assert NotedRidge.learned and not any(learned & set(Y[held]) for learned in NotedRidge.learned)


def test_a_splitter_leaves_the_declared_validation_rows_out_with_a_warning(tmp_path) -> None:
    """The results number the rows of the dataset, with those that the run leaves out."""
    with (
        pytest.warns(UserWarning, match="The 6 rows that the dataset keeps for the validation .* are not used"),
        nirs4all.run([KFold(3), StandardScaler(), {"model": Ridge()}], _dataset(validation=True), workspace_path=tmp_path, save_charts=False, verbose=0) as result,
    ):
        np.testing.assert_allclose(_final(result), _direct(np.arange(24), np.arange(TRAIN, TOTAL), 2), rtol=0, atol=2e-6)
        for row in result.predictions.filter_predictions():
            assert not set(range(24, TRAIN)) & set(row["sample_indices"])
            np.testing.assert_allclose(np.ravel(row["y_true"]), Y[row["sample_indices"]])


def test_successive_models_share_folds_of_observed_rows(tmp_path) -> None:
    recipe = [KFold(3), StandardScaler(), {"model": Ridge(), "name": "weak"}, {"model": Ridge(20.0), "name": "strong"}]
    with nirs4all.run(recipe, _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        for name, alpha in [("weak", 1.0), ("strong", 20.0)]:
            np.testing.assert_allclose(_final(result, name), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), 2, alpha), rtol=0, atol=2e-6)
        for row in result.predictions.filter_predictions(partition="val"):
            assert max(row["sample_indices"]) < TOTAL


def test_a_copy_of_a_row_that_does_not_train_is_refused_before_training(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    with pytest.raises(ValueError, match="can only train a model"):
        nirs4all.run([KFold(3), {"model": Ridge()}], _dataset(selector={}), workspace_path=tmp_path, save_charts=False, verbose=0)


def test_a_dataset_has_one_matrix_whatever_the_name_of_the_processing(tmp_path) -> None:
    """In SDK 1.10.0 a new name was a second matrix, with zeros for the measured rows, and the run refused it."""
    with nirs4all.run([KFold(3), StandardScaler(), {"model": Ridge()}], _dataset(processing="noise"), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        np.testing.assert_allclose(_final(result), _direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL), 2), rtol=0, atol=2e-6)


def test_an_augmentation_step_copies_the_measured_rows_beside_the_synthetic_ones(tmp_path) -> None:
    """The augmenter learns from the measured rows of each fit. SDK 1.10.0 refused an augmenter that learns."""
    recipe = [{"sample_augmentation": {"transformers": [StandardScaler()], "count": 1}}, KFold(3), {"model": Ridge()}]

    def direct(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        rows = np.concatenate([X[fit], NOISY[fit].reshape(-1, 5), StandardScaler().fit_transform(X[fit])])
        return Ridge().fit(rows, np.concatenate([Y[fit], np.repeat(Y[fit], 2), Y[fit]])).predict(X[query])

    with nirs4all.run(recipe, _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        for fold, (fit, held) in enumerate(KFold(3).split(X[:TRAIN])):
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=f"fold{fold}")
            np.testing.assert_allclose(np.ravel(row["y_pred"]), direct(fit, held), rtol=0, atol=2e-6)
        np.testing.assert_allclose(_final(result), direct(np.arange(TRAIN), np.arange(TRAIN, TOTAL)), rtol=0, atol=2e-6)


@pytest.mark.parametrize("splitter", [[KFold(3)], []], ids=["cv", "no-splitter"])
def test_the_training_predictions_are_those_of_the_measured_rows(tmp_path, splitter) -> None:
    """A synthetic row trains and has no prediction. SDK 1.10.0 counted the synthetic rows in the training scores."""
    folds = [fit for fit, _ in KFold(3).split(X[:TRAIN])] if splitter else [np.arange(TRAIN)]
    with nirs4all.run([*splitter, StandardScaler(), {"model": Ridge()}], _dataset(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        for fold, fit in enumerate(folds):
            (row,) = result.predictions.filter_predictions(partition="train", fold_id=f"fold{fold}" if splitter else "final")
            np.testing.assert_array_equal(row["sample_indices"], fit)
            np.testing.assert_allclose(np.ravel(row["y_true"]), Y[fit])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), _direct(fit, fit, 2), rtol=0, atol=2e-6)


def test_the_groups_of_the_measured_rows_make_the_folds(tmp_path) -> None:
    """Some rows only have copies, and a copy has no group of its own to give."""
    plots = np.random.default_rng(5).permutation(np.repeat(np.arange(10), 3))
    data = SpectroDataset("synthetic")
    data.add_samples(X[:TRAIN], {"partition": "train"})
    data.add_targets(Y[:TRAIN])
    data.add_metadata(plots.reshape(-1, 1), headers=["plot"])
    copied = np.arange(TRAIN) % 3 == 0
    data.augment_samples(NOISY[copied, 0], "noise", count=copied.astype(int).tolist())
    with nirs4all.run([{"split": GroupKFold(3), "group_by": "plot"}, Ridge()], data, workspace_path=tmp_path) as result:
        for fold, (fit, validation) in enumerate(GroupKFold(3).split(X[:TRAIN], groups=plots)):
            row, = result.filter(partition="val", fold_id=f"fold{fold}")
            assert sorted(row["sample_indices"]) == sorted(validation)
            parents = fit[copied[fit]]
            model = Ridge().fit(np.concatenate([X[fit], NOISY[parents, 0]]), np.concatenate([Y[fit], Y[parents]]))
            np.testing.assert_allclose(np.ravel(row["y_pred"]), model.predict(X[row["sample_indices"]]), rtol=0, atol=1e-9)
