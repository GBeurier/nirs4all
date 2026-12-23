"""Merged branch features are one feature step: other steps may stand before and after it. The mean of the branch models may follow such steps too.

Published 1.10.0 refused these recipes. scikit-learn builds the same matrix with a FeatureUnion, and the same mean with a VotingRegressor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, QuantileTransformer, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.rt import UnsupportedShapeError

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 48, 60
QUANTILE = QuantileTransformer(n_quantiles=15)
BRANCHES = {"branch": [[StandardScaler()], [PCA(3)]]}
UNION = make_union(StandardScaler(), PCA(3))
WITH_ORIGINAL = {"merge": {"features": "all", "include_original": True}}
MODELS = {"branch": [[{"model": Ridge()}], [PCA(3), {"model": Lasso(0.05)}]]}
BOTH = VotingRegressor([("a", Ridge()), ("b", make_pipeline(PCA(3), Lasso(0.05)))])


def _on_transformed_target(*steps: Any) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(make_pipeline(*steps), transformer=QUANTILE)


CASES: dict[str, tuple[list[Any], Any]] = {
    "scaler-before": ([MinMaxScaler(), BRANCHES, {"merge": "features"}, Lasso(0.05)], make_pipeline(MinMaxScaler(), UNION, Lasso(0.05))),
    "target-transform-before": ([{"y_processing": QUANTILE}, BRANCHES, {"merge": "features"}, Lasso(0.05)], _on_transformed_target(UNION, Lasso(0.05))),
    "step-after": ([BRANCHES, {"merge": "features"}, PCA(4), Ridge()], make_pipeline(UNION, PCA(4), Ridge())),
    "original-after-a-scaler": ([MinMaxScaler(), {"branch": {"scores": [PCA(3)]}}, WITH_ORIGINAL, Lasso(0.05)],
                                make_pipeline(MinMaxScaler(), make_union(FunctionTransformer(), PCA(3)), Lasso(0.05))),
    "steps-before-a-mean": ([MinMaxScaler(), {"y_processing": StandardScaler()}, MODELS, {"merge": "mean"}],
                            TransformedTargetRegressor(make_pipeline(MinMaxScaler(), BOTH), transformer=StandardScaler())),
    "added-features-before-a-mean": ([{"feature_augmentation": [StandardScaler, MinMaxScaler], "action": "add"}, MODELS, {"merge": "mean"}],
                                     make_pipeline(make_union(FunctionTransformer(), StandardScaler(), MinMaxScaler()), BOTH)),
}


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOTAL, 12)).cumsum(axis=1).astype(np.float32)
    return x, 5 * (x[:, 2] - x[:, 7]) + rng.normal(size=TOTAL) + 30


def _check(steps: list[Any], oracle: Any, cohort: tuple[np.ndarray, np.ndarray], tmp_path: Path) -> None:
    x, y = cohort
    splitter = KFold(3, shuffle=True, random_state=1)
    with nirs4all.run([splitter, *steps], (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = {(row["partition"], str(row["fold_id"])): row for row in result.predictions.to_dicts()}
        archive = result.export(tmp_path / "merged.n4a")
    train = np.arange(TRAIN)
    scopes = [("val", str(fold), fit, held_out) for fold, (fit, held_out) in enumerate(splitter.split(train))]
    for partition, fold, fit, query in [*scopes, ("test", "final", train, np.arange(TRAIN, TOTAL))]:
        row = rows[partition, fold]
        ids = np.asarray(row["sample_indices"])
        assert sorted(ids) == sorted(query)
        expected = np.ravel(clone(oracle).fit(x[fit], y[fit]).predict(x[ids]))
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=5e-6)
        assert row[f"{partition}_score"] == pytest.approx(root_mean_squared_error(y[ids], expected), rel=1e-5)
    unseen = x[TRAIN:][::-1] + 0.25
    replayed = nirs4all.predict(archive, unseen, verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(replayed), np.ravel(clone(oracle).fit(x[:TRAIN], y[:TRAIN]).predict(unseen)), rtol=5e-6)


@pytest.mark.parametrize("name", CASES)
def test_steps_around_a_feature_merge_match_a_feature_union(name: str, cohort: Any, tmp_path: Path) -> None:
    _check(*CASES[name], cohort, tmp_path)


@pytest.mark.parametrize("model", [
    {"model": Ridge(), "alpha": {"_or_": [500.0, 0.1, 5.0]}},
    {"model": Ridge(), "finetune_params": {"n_trials": 3, "sampler": "grid", "model_params": {"alpha": [500.0]}}},
], ids=["sweep", "tuned"])
def test_model_choices_after_a_feature_merge_are_applied(model: dict[str, Any], cohort: Any, tmp_path: Path) -> None:
    """The sweep keeps the choice with the lowest cross-validated error, on the merged features."""
    x, y = cohort
    errors = {}
    for alpha in [500.0, 0.1, 5.0] if "alpha" in model else [500.0]:
        pooled = np.empty(TRAIN)
        for fit, held_out in KFold(3, shuffle=True, random_state=1).split(pooled):
            pooled[held_out] = make_pipeline(clone(UNION), Ridge(alpha)).fit(x[fit], y[fit]).predict(x[held_out])
        errors[alpha] = root_mean_squared_error(y[:TRAIN], pooled)
    best = min(errors, key=errors.__getitem__)
    with nirs4all.run([KFold(3, shuffle=True, random_state=1), BRANCHES, {"merge": "features"}, model], (x, y, {"train": TRAIN}), engine="dag-ml",
                      workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        final = result.best_final
    expected = make_pipeline(clone(UNION), Ridge(best)).fit(x[:TRAIN], y[:TRAIN]).predict(x[final["sample_indices"]])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=5e-6)


@pytest.mark.parametrize(("steps", "message"), [
    ([{"branch": [[{"_or_": [PCA(1), PCA(4)]}, {"model": Ridge()}], [{"model": Lasso()}]]}, {"merge": "mean"}], "`_or_` does not run in a branch before this merge. Give one recipe"),
    ([{"_or_": [PCA(1), PCA(4)]}, MODELS, {"merge": "mean"}], "This branch does not run with these steps. .* or choices, these recipes run"),
    ([MODELS, {"merge": "predictions"}, StandardScaler(), {"model": Ridge()}], "these recipes run.* comes directly after it"),
])
def test_a_refused_merge_says_what_to_write(steps: list[Any], message: str, cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    with pytest.raises(UnsupportedShapeError, match=message):
        nirs4all.run([KFold(3), *steps], (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0)
    with pytest.raises(UnsupportedShapeError, match="After a splitter"):
        nirs4all.run([MODELS, {"merge": "mean"}], (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0)
