"""Real per-source nested OOF stacking, not the historical spectral concat."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nirs4all.data import SpectroDataset
from tests._core_reads import lines


def _data(poison=False):
    rng = np.random.default_rng(883)
    first = rng.normal(size=(48, 2))
    second = rng.normal(size=(48, 3)) * 3 + 8
    y = first[:, 0] * 2 + second[:, 0] * 0.7 + rng.normal(scale=0.1, size=48)
    if poison:
        y[:12] += 10000
    dataset = SpectroDataset("two-source-stacking")
    dataset.add_samples([first[:36], second[:36]], {"partition": "train"})
    dataset.add_targets(y[:36])
    dataset.add_samples([first[36:], second[36:]], {"partition": "test"})
    dataset.add_targets(y[36:])
    return dataset


def _run(dataset, tmp_path, *, hpo=False, meta_hpo=False):
    import nirs4all

    model = {"model": Ridge(0.3), "train_params": {"tol": 0.003}, "refit_params": {"alpha": 0.7}}
    if hpo:
        model["finetune_params"] = {"approach": hpo if isinstance(hpo, str) else "single", "n_trials": 2, "sampler": "grid", "seed": 42,
                                    "model_params": {"alpha": [0.1, 1.0]}}
    meta = {"model": Ridge(0.1), "refit_params": {"alpha": 0.2}}
    if meta_hpo:
        meta["finetune_params"] = {"approach": "single", "n_trials": 2, "sampler": "grid", "model_params": {"alpha": [0.1, 1.0]}}
    return nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler(), model]}},
                        {"merge": "predictions"}, meta],
                       dataset, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)


def test_the_search_of_the_last_model_chooses_as_its_parameters_written_one_by_one(tmp_path):
    """Two trials on a grid, which each fold and the final fit repeat on their own table."""
    result = _run(_data(), tmp_path / "search", meta_hpo=True)
    again = _run(_data(), tmp_path / "again", meta_hpo=True)
    poisoned = _run(_data(poison=True), tmp_path / "poisoned", meta_hpo=True)
    plain = _run(_data(), tmp_path / "plain")
    assert result.best.score() == again.best.score()
    # The rows of the first fold are its validation rows: its models and its search never read them.
    first = [lines(run, partition="cv", fold="fold0", name=run.best.name)[0]["predicted"] for run in (result, poisoned)]
    np.testing.assert_allclose(*map(np.ravel, first), rtol=1e-9)
    # The best of the two values is as good as the one that the plain recipe writes, which is one of them.
    assert result.best.score() == pytest.approx(plain.best.score(), rel=0.05)


def test_classification_uses_real_source_predictions_and_native_selection(tmp_path, monkeypatch):
    import nirs4all

    fit, learned = LogisticRegression.fit, []

    def noted(model, X, y, *args, **kwargs):
        learned.append((X.shape[1], np.unique(y, return_counts=True)[1].tolist()))
        return fit(model, X, y, *args, **kwargs)

    rng = np.random.default_rng(893)
    y = np.tile([0, 1], 24)
    first = rng.normal(size=(48, 2)) + y[:, None] * 2
    second = rng.normal(size=(48, 3)) + y[:, None] * 1.5
    dataset = SpectroDataset("source-classification")
    dataset.add_samples([first[:36], second[:36]], {"partition": "train"})
    dataset.add_targets(y[:36])
    dataset.add_samples([first[36:], second[36:]], {"partition": "test"})
    dataset.add_targets(y[36:])

    monkeypatch.setattr(LogisticRegression, "fit", noted)
    result = nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler(), {
        "model": LogisticRegression(), "train_params": {"C": 0.3}, "refit_params": {"C": 0.7},
    }]}}, {"merge": "predictions"}, {"model": LogisticRegression(C=2)}],
        dataset, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    monkeypatch.undo()
    assert result.best.score() == result.best.score("cv.balanced_accuracy")
    assert 0 <= result.best.score() <= 1
    # The inner folds are stratified: consecutive rows would give folds of one class.
    inner = [(width, counts) for width, counts in learned if sum(counts) == 12]
    assert sorted(inner) == [(2, [6, 6])] * 6 + [(3, [6, 6])] * 6
    # The final model reads the probabilities of the sources, held out by the three folds.
    held_out, new = np.empty((36, 2)), np.empty((12, 2))
    for column, block in enumerate((first, second)):
        for train, validation in KFold(3).split(block[:36]):
            base = make_pipeline(StandardScaler(), LogisticRegression(C=0.3)).fit(block[train], y[train])
            held_out[validation, column] = base.predict_proba(block[validation])[:, 1]
        new[:, column] = make_pipeline(StandardScaler(), LogisticRegression(C=0.7)).fit(block[:36], y[:36]).predict_proba(block[36:])[:, 1]
    expected = LogisticRegression(C=2).fit(held_out, y[:36]).predict_proba(new)
    archive = result.export(tmp_path / "classification.n4a")
    np.testing.assert_allclose(result.best.predictions("test").probabilities, expected, atol=1e-6)
    np.testing.assert_allclose(nirs4all.predict(archive, {"X": [first[36:], second[36:]]}).probabilities, expected, atol=1e-6)
    result.close()
