"""A search with ``finetune_params`` goes on after a trial that fails."""

import warnings

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.core.exceptions import FailedVariantWarning
from tests.fixtures.failing_operators import FailingModel

X = np.random.default_rng(0).normal(size=(24, 8))
Y = X[:, 0] + 0.1 * X[:, 1] ** 2
FOLDS = KFold(3)


def _run(recipe):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FailedVariantWarning)
        result = nirs4all.run(recipe, (X, Y), save_artifacts=False, save_charts=False, verbose=0)
    return result, [str(item.message) for item in caught if issubclass(item.category, FailedVariantWarning)]


def _search(model, values, **options):
    return {"model": model, "finetune_params": {"n_trials": 9, "sampler": "grid", "model_params": values, **options}}


@pytest.mark.parametrize("engine", [{}, {"engine": "n4m", "sampler": "random"}, {"n_jobs": 2}], ids=["optuna", "n4m", "two jobs"])
@pytest.mark.parametrize("how, error", [("fit", "ValueError: no fit today."), ("nan", "non-finite")])
def test_a_failed_trial_is_marked_and_the_search_goes_on(engine, how, error):
    values = {"alpha": [0.1, 10.0], "how": ["ok", how]}
    result, (text,) = _run([FOLDS, _search(FailingModel("ok"), values, **engine)])
    assert len(result.tuning_results) == 4  # One for each fold and one for the final model.
    trials = [trial for search in result.tuning_results for trial in search.trials]
    for trial in trials:
        assert trial.state == ("COMPLETE" if trial.params["how"] == "ok" else "FAIL")
        assert (trial.value is None) == (trial.state == "FAIL")
        assert error in trial.diagnostics["error"] if trial.state == "FAIL" else "error" not in trial.diagnostics
    failed = sum(trial.state == "FAIL" for trial in trials)
    assert failed
    assert text.startswith(f"{failed} of {len(trials)} trials ")
    assert result.failed_variants == []
    clean, texts = _run([FOLDS, _search(FailingModel("ok"), {"alpha": [0.1, 10.0], "how": ["ok"]}, **engine)])
    assert not texts
    for found, expected in zip(result.tuning_results, clean.tuning_results, strict=True):
        assert (dict(found.best_params), found.best_value) == (dict(expected.best_params), expected.best_value)
    np.testing.assert_array_equal(clean.final["y_pred"], result.final["y_pred"])


@pytest.mark.parametrize("model", [PLSRegression, roles.PLSRegression], ids=["scikit-learn", "n4m"])
def test_a_search_with_too_many_components(model):
    result, (text,) = _run([FOLDS, _search(model(), {"n_components": [2, 3, 35]})])
    for search in result.tuning_results:
        (trial,) = (trial for trial in search.trials if trial.state == "FAIL")
        assert dict(trial.params) == {"n_components": 35}
        assert "upper bound is 8" in trial.diagnostics["error"]
    assert text.count("n_components=35 (") == 1  # Once for all folds.


def test_the_first_error_stops_a_search_without_a_trial_that_works():
    with pytest.raises(Exception, match="no fit today"):
        _run([FOLDS, _search(FailingModel(), {"alpha": [1.0, 2.0]})])


def test_an_error_that_no_operator_caused_stops_the_search():
    with pytest.raises(Exception, match="a_package_that_is_not_installed"):
        _run([FOLDS, _search(FailingModel("ok"), {"how": ["ok", "import"]})])


def test_a_search_without_a_trial_that_works_leaves_its_variant_out():
    dead = _search(FailingModel(), {"alpha": [1.0, 2.0]}, approach="individual")
    result, _ = _run([FOLDS, {"_or_": [dead, {"model": Ridge(1.0)}, {"model": Ridge(2.0)}]}])
    (row,) = result.failed_variants
    assert "no fit today" in row["error"]
    assert result.best["model_name"] == "Ridge"
