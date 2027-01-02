"""Resampled outer CV and independently partitioned final OOF remain distinct."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tests._core_reads import lines


def _run(X, y, named=True):
    import nirs4all

    branches = {"low": [Ridge(.1)], "high": [Ridge(100)]}
    result = nirs4all.run([
        StandardScaler(), ShuffleSplit(n_splits=3, test_size=.25, random_state=42),
        {"branch": branches if named else list(branches.values())}, {"merge": "predictions"}, Ridge(),
    ], (X, y), save_artifacts=False)
    assert np.isfinite(result.best.score())
    return result


def _independent_nested_prediction(X, y, training, predicted):
    """Fit sklearn independently under the native identity-sorted inner partition."""
    outer_training = list(training)
    training = sorted(training, key=lambda index: f"s{index}")
    inner_features, external_features = [], []
    for alpha in (.1, 100):
        oof = {}
        for fold in range(2):
            fit_ids, val_ids = training[1 - fold::2], training[fold::2]
            model = make_pipeline(StandardScaler(), Ridge(alpha)).fit(X[fit_ids], y[fit_ids])
            oof.update(zip(val_ids, model.predict(X[val_ids]), strict=True))
        inner_features.append([oof[sample] for sample in training])
        # Outer model fitting preserves the explicit splitter order (ShuffleSplit
        # is deliberately shuffled); only the native inner KFold sorts IDs.
        full = make_pipeline(StandardScaler(), Ridge(alpha)).fit(X[outer_training], y[outer_training])
        external_features.append(full.predict(X[predicted]))
    meta = Ridge().fit(np.column_stack(inner_features).astype(float), y[training])
    return meta.predict(np.column_stack(external_features).astype(float))


@pytest.mark.parametrize("named", [True, False])
def test_resampled_stacking_refit_coverage_is_separate_and_exportable(tmp_path, monkeypatch, named):
    import nirs4all

    rng = np.random.default_rng(641)
    X = rng.normal(size=(36, 5))
    y = X @ np.arange(1., 6.)
    result = _run(X, y, named)
    meta = result.best.name
    outer = lines(result, name=meta, partition="cv")
    assert {row["fold"] for row in outer} == {"fold0", "fold1", "fold2", "folds", "average"}
    assert len(result.best.inputs) == 2
    occurrences = {}
    for fold, (training, validation) in enumerate(ShuffleSplit(n_splits=3, test_size=.25, random_state=42).split(X)):
        expected = _independent_nested_prediction(X, y, training, validation)
        actual, = [row for row in lines(result, name=meta, fold=f"fold{fold}", partition="cv") if not row["branch"]]
        by_id = dict(zip(validation, expected, strict=True))
        np.testing.assert_allclose(actual["predicted"], [by_id[index] for index in actual["positions"]], rtol=1e-6, atol=1e-6)
        for index, value in by_id.items():
            occurrences.setdefault(index, []).append(value)
    average, = [row for row in outer if row["fold"] == "average" and not row["branch"]]
    assert sorted(average["positions"]) == sorted(occurrences) and len(occurrences) < 36
    expected_rmse = np.sqrt(np.mean([(np.mean(values) - y[index]) ** 2 for index, values in occurrences.items()]))
    assert average["score"] == pytest.approx(expected_rmse, rel=1e-6, abs=1e-6)
    # The score that chooses counts each prediction of a fold once.
    together, = [row for row in outer if row["fold"] == "folds" and not row["branch"]]
    assert sorted(together["positions"]) == sorted(index for index, values in occurrences.items() for _ in values)
    pooled = np.sqrt(np.mean([(value - y[index]) ** 2 for index, values in occurrences.items() for value in values]))
    assert result.best.score() == together["score"] == pytest.approx(pooled, rel=1e-6, abs=1e-6)
    expected_final = _independent_nested_prediction(X, y, list(range(36)), list(range(36)))
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("export or predict fitted"))
    archive = result.export(tmp_path / "resampled.n4a")
    predicted = nirs4all.predict(archive, X).predicted
    assert predicted.shape == (36,)
    assert np.isfinite(predicted).all()
    np.testing.assert_allclose(predicted, expected_final, rtol=1e-6, atol=1e-6)
    result.close()


def test_resampled_stacking_outer_target_poison_does_not_enter_its_model():
    rng = np.random.default_rng(642)
    X = rng.normal(size=(36, 5))
    y = X @ np.arange(1., 6.)
    first_validation = next(ShuffleSplit(n_splits=3, test_size=.25, random_state=42).split(X))[1]
    before = _run(X, y)
    poisoned = y.copy()
    poisoned[first_validation] += 10000
    after = _run(X, poisoned)
    left, right = (lines(result, fold="fold0", partition="cv") for result in (before, after))
    assert {row["branch"] for row in left} == {"low", "high", None}
    for clean, other in zip(left, right, strict=True):
        assert clean["branch"] == other["branch"]
        assert set(clean["positions"]) == set(first_validation)
        np.testing.assert_array_equal(clean["predicted"], other["predicted"])
    before.close()
    after.close()


def test_a_stack_and_a_model_are_compared_when_validation_rows_repeat(tmp_path):
    """A stack lists the rows of a fold in the order of the dataset, a plain model in the shuffled order of the splitter."""
    import nirs4all

    rng = np.random.default_rng(0)
    X = rng.normal(size=(45, 20))
    y = X[:, :5].sum(axis=1) + rng.normal(size=45)
    splitter = ShuffleSplit(4, test_size=0.3, random_state=1)
    stack = [{"branch": [[Ridge(1.0)], [Ridge(100.0)]]}, {"merge": "predictions"}, {"model": Ridge(), "name": "stack"}]

    def run(steps, name):
        return nirs4all.run([splitter, *steps], (X, y), workspace_path=tmp_path / name, save_charts=False, verbose=0)

    with run(stack, "alone") as alone, run([{"branch": {"a": stack, "b": [{"model": Ridge(5.0), "name": "plain"}]}}], "both") as result:
        # A row that several folds hold out counts once for each of its predictions.
        plain = np.sqrt(np.mean(np.concatenate([(Ridge(5.0).fit(X[train], y[train]).predict(X[held_out]) - y[held_out]) ** 2 for train, held_out in splitter.split(X)])))
        scores = {row["name"]: row["score"] for row in lines(result, partition="cv", fold="folds")}
        assert scores["plain"] == pytest.approx(plain) and scores["stack"] == pytest.approx(alone.best.score())
        assert result.best.score() == min(scores.values()) and result.best.name == min(scores, key=scores.get)
        archive = result.export(tmp_path / "model.n4a")
        reference = alone.export(tmp_path / "alone.n4a")
    if min(scores, key=scores.get) == "stack":
        np.testing.assert_allclose(nirs4all.predict(archive, X).predicted, nirs4all.predict(reference, X).predicted)
