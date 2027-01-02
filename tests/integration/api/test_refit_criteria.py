"""What `refit` trains on all the rows, and what stays of a campaign when something fails."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from tests._core_reads import numbers

rng = np.random.default_rng(3)
X = rng.normal(size=(43, 8))
Y = X[:, 0] + rng.normal(size=43) * np.linspace(0.1, 2, 43)
ALPHAS = (0.1, 5.0, 20.0, 60.0, 200.0)


def scores(ranking, metric):
    """The errors of each alpha, as scikit-learn gives them."""
    found = []
    for alpha in ALPHAS:
        folds = [(Ridge(alpha).fit(X[train], Y[train]).predict(X[held]), Y[held]) for train, held in KFold(4).split(X)]
        if ranking == "rmsecv":
            folds = [tuple(np.concatenate(part) for part in zip(*folds, strict=True))]
        error = {"mae": lambda p, y: np.abs(p - y).mean(), "rmse": lambda p, y: np.sqrt(((p - y) ** 2).mean()), "r2": lambda p, y: ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()}[metric]
        found.append(np.mean([error(*fold) for fold in folds]))
    return found


def refitted(refit):
    """The penalties of the final models, the best one first."""
    result = nirs4all.run([KFold(4), {"model": {"_or_": [Ridge(alpha) for alpha in ALPHAS]}}], (X, Y), verbose=0, save_artifacts=False, refit=refit)
    best = result.best
    return [model.params["alpha"] for model in (best, *(one for one in result.models.filter(refitted=True) if one.id != best.id))]


@pytest.mark.parametrize("ranking", ["rmsecv", "mean_val"])
@pytest.mark.parametrize("metric", ["rmse", "mae", "r2"])
def test_a_criterion_chooses_the_final_models(ranking, metric):
    best = [ALPHAS[place] for place in np.argsort(scores(ranking, metric), kind="stable")[:2]]
    found = refitted({"top_k": 2, "ranking": ranking, "metric": metric})
    assert found[0] == best[0] and set(found) == set(best)


def test_each_criterion_of_a_list_has_its_final_models():
    first, second = scores("mean_val", "r2"), scores("rmsecv", "mae")
    found = refitted([{"top_k": 1, "ranking": "mean_val", "metric": "r2"}, {"top_k": 2, "ranking": "rmsecv", "metric": "mae"}])
    assert found[0] == ALPHAS[int(np.argmin(first))]
    assert set(found) == {found[0], *(ALPHAS[place] for place in np.argsort(second, kind="stable")[:2])}


@pytest.mark.parametrize("refit, text", [({"ranking": "best"}, "`refit.ranking` is `rmsecv`"), ({"metric": "zz"}, "unknown metric `zz`"), ({"metric": "accuracy"}, "accuracy")])
def test_a_wrong_criterion_is_refused(refit, text):
    with pytest.raises(ValueError, match=text):
        refitted(refit)


class FailsOnAllRows(Ridge):
    def fit(self, X, y):
        if len(X) == 43:
            raise ValueError("too many rows")
        return super().fit(X, y)


def test_a_failed_final_model_keeps_the_campaign():
    recipe = [KFold(4), {"model": {"_or_": [FailsOnAllRows(5.0), Ridge(1e6)]}}]
    with pytest.warns(UserWarning, match="has no final model.*too many rows"):
        result = nirs4all.run(recipe, (X, Y), verbose=0, save_artifacts=False)
    assert result.best.score() == pytest.approx(scores("rmsecv", "rmse")[1], abs=1e-9)
    with pytest.raises(ValueError, match="its refit on all the training rows failed.*too many rows"):
        result.predict(X)


@pytest.mark.parametrize("recipe,refit", [
    ([KFold(4), {"branch": [[Ridge(1e6)], [FailsOnAllRows(20.0)], [Ridge(300.0)]]}], True),
    ([KFold(4), {"_or_": [{"model": Ridge(1e6)}, {"model": FailsOnAllRows(20.0)}, {"model": Ridge(300.0)}]}], {"top_k": 3}),
], ids=["branches", "top_k"])
def test_the_next_final_model_predicts_when_the_best_one_failed(tmp_path, recipe, refit):
    with pytest.warns(UserWarning, match="use `Ridge`, number 2 of the cross-validation"):
        result = nirs4all.run(recipe, (X, Y), refit=refit, verbose=0, save_artifacts=False)
    assert len(result.models) and len(result.models.filter(refitted=True)) == 2
    expected = Ridge(300.0).fit(X, Y).predict(X)
    np.testing.assert_allclose(numbers(result.predict(X).predicted), expected, rtol=1e-8)
    file = result.export(tmp_path / "next.n4a")
    np.testing.assert_allclose(numbers(nirs4all.predict(file, X).predicted), expected, rtol=1e-8)

def test_a_dataset_that_cannot_be_split_does_not_stop_the_others():
    with pytest.warns(UserWarning, match="1 of 2 recipes failed"):
        result = nirs4all.run([KFold(4), Ridge()], [(X, Y), (X[:2], Y[:2])], verbose=0, save_artifacts=False)
    assert result.runs["status"].tolist() == ["finished", "failed"] and len(result.failures) == len(result.models) == 1
