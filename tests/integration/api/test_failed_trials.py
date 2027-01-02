"""A search with ``finetune_params`` goes on after a trial that fails."""

import warnings

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from tests._core_reads import searches
from tests.fixtures.failing_operators import FailingModel

X = np.random.default_rng(0).normal(size=(24, 8))
Y = X[:, 0] + 0.1 * X[:, 1] ** 2
FOLDS = KFold(3)


def _run(recipe):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        result = nirs4all.run(recipe, (X, Y), save_artifacts=False, save_charts=False, verbose=0)
    return result, [str(item.message) for item in caught if "trials" in str(item.message)]


def _search(model, values, **options):
    return {"model": model, "finetune_params": {"n_trials": 9, "sampler": "grid", "model_params": values, **options}}


@pytest.mark.parametrize("engine", [{}, {"sampler": "random"}], ids=["n4m", "random"])
@pytest.mark.parametrize("how, error", [("fit", "ValueError: no fit today"), ("runtime", "RuntimeError: no fit today"), ("nan", "non-finite")])
def test_a_failed_trial_is_marked_and_the_search_goes_on(engine, how, error):
    values = {"alpha": [0.1, 10.0], "how": ["ok", how]}
    result, texts = _run([FOLDS, _search(FailingModel("ok"), values, **engine)])
    assert len(searches(result)) == 4  # One for each fold and one for the final model.
    messages = iter(texts)
    for search in searches(result):
        failed = [trial for trial in search["trials"] if trial["state"] == "failed"]
        assert [trial["params"]["how"] for trial in failed] == [how] * len(failed)
        assert {trial["params"]["how"] for trial in search["trials"] if trial["state"] == "completed"} == {"ok"}
        assert all(np.isnan(trial["score"]) for trial in failed)
        if failed:  # Each search with a failed trial says so once.
            text = next(messages)
            assert f"{len(failed)} of {len(search['trials'])} trials failed" in text
            assert error in text
    assert texts and not list(messages)
    clean, texts = _run([FOLDS, _search(FailingModel("ok"), {"alpha": [0.1, 10.0], "how": ["ok"]}, **engine)])
    assert not texts
    for found, expected in zip(searches(result), searches(clean), strict=True):
        assert (found["params"], found["score"]) == (expected["params"], expected["score"])
    np.testing.assert_array_equal(clean.best.predictions("train").predicted, result.best.predictions("train").predicted)


@pytest.mark.parametrize("model", [PLSRegression, roles.PLSRegression], ids=["scikit-learn", "n4m"])
def test_a_search_with_too_many_components(model):
    result, texts = _run([FOLDS, _search(model(), {"n_components": [2, 3, 35]})])
    for search, text in zip(searches(result), texts, strict=True):
        (trial,) = (trial for trial in search["trials"] if trial["state"] == "failed")
        assert dict(trial["params"]) == {"n_components": 35}
        assert '"n_components":35' in text and "upper bound is 8" in text


def test_the_first_error_stops_a_search_without_a_trial_that_works():
    with pytest.raises(Exception, match="no fit today"):
        _run([FOLDS, _search(FailingModel(), {"alpha": [1.0, 2.0]})])


def test_an_error_that_no_operator_caused_stops_the_search():
    with pytest.raises(Exception, match="a_package_that_is_not_installed"):
        _run([FOLDS, _search(FailingModel("ok"), {"how": ["ok", "import"]})])


def test_a_search_without_a_trial_that_works_leaves_its_variant_out():
    dead = _search(FailingModel(), {"alpha": [1.0, 2.0]})
    result, _ = _run([FOLDS, {"_or_": [dead, {"model": Ridge(1.0)}, {"model": Ridge(2.0)}]}])
    (text,) = result.warnings
    assert text.startswith("1 of 3 variants failed") and "no fit today" in text
    assert result.best.name == "Ridge"
