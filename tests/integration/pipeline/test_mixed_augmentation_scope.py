"""Fit-only synthetic observations must never replace a mixed OOF row."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml import in_process_runner
from nirs4all.pipeline.dagml.dataset import _materialize_dataset
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.rt import RtError

from ._cold_replay import run_cold_replay


def _pipeline() -> list[Any]:
    return [
        KFold(3, shuffle=True, random_state=42),
        {"sample_augmentation": {
            "transformers": [{"class": "n4m:augmentation.noise.gaussian_noise", "params": {"sigma": 0.03}}],
            "count": 2, "selection": "random", "random_state": 42,
        }},
        {"branch": {"base": [Ridge(alpha=1), Ridge(alpha=2)], "spectra": [StandardScaler()]}},
        {"merge": {"predictions": [{"branch": "base", "select": "all", "metric": "rmse"}], "features": ["spectra"]}},
        Ridge(alpha=0.5),
    ]


def test_mixed_augmentation_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(42).standard_normal((21, 11)).astype(np.float32)
    y = x[:, 3] + 2 * x[:, 4] - x[:, 10]
    folds = list(_pipeline()[0].split(x[:18]))
    # Unique responses identify training rows independently of the SDK resolver.
    by_target = {float(target): sample for sample, target in enumerate(y)}
    fits: dict[tuple[float, frozenset[int]], np.ndarray] = {}
    terminals = []
    identities = set()
    fit, run_node = Ridge.fit, in_process_runner.run_node

    def track(model, features, targets, **options):
        trained = fit(model, features, targets, **options)
        ids = [by_target[float(target)] for target in targets.ravel()]
        if model.alpha == 0.5:
            assert len(set(ids)) == len(ids)
            terminals.append((ids, features[:, :2].copy()))
        else:
            assert Counter(ids) == dict.fromkeys(ids, 3)
            assert max(ids) < 18
            fits[model.alpha, frozenset(ids)] = trained.predict(x[:18]).ravel()
        return trained

    def observe(task, resolver, *args, **kwargs):
        identity = resolver._identity
        if identity.fingerprint not in identities:
            identities.add(identity.fingerprint)
            assert len({row.observation_id for row in identity.identities}) == 21 + 36
            children = [row for row in identity.identities if row.sample_int != row.origin_int]
            assert Counter(row.origin_int for row in children) == dict.fromkeys(range(18), 2)
            assert all(row.sample_id == identity.to_wire(row.origin_int) for row in children)
        return run_node(task, resolver, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", track)
    monkeypatch.setattr(in_process_runner, "run_node", observe)

    def evaluate(name: str) -> np.ndarray:
        data = _materialize_dataset((x, y, {"train": 18}))
        original = mint_identity(data)
        result = nirs4all.run(_pipeline(), data, workspace_path=tmp_path / name, save_charts=False, verbose=0, random_state=42)
        assert isinstance(result, nirs4all.RunResult)
        with result as run:
            assert original == mint_identity(data)
            (metadata,) = run.per_dataset.values()
            assert metadata["augmentation_seeds"] == [[{"operator": "GaussianNoise", "seed": 42}]]
            rows = run.predictions.filter_predictions(load_arrays=True)
            validation = [r for r in rows if r["partition"] == "val" and r["fold_id"] not in {"avg", "w_avg"}]
            for row, (_, expected) in zip(validation, folds, strict=True):
                np.testing.assert_array_equal(row["sample_indices"], expected)
            test, = [r for r in rows if r["partition"] == "test" and r["fold_id"] == "final"]
            np.testing.assert_array_equal(test["sample_indices"], [18, 19, 20])
            np.testing.assert_allclose(np.ravel(test["y_true"]), y[18:])
            if name == "base":
                run.export(tmp_path / "model.n4a")
            return np.ravel(test["y_pred"])

    base = evaluate("base")
    if in_process_runner.in_process_enabled():
        by_scope = {frozenset(ids): (ids, matrix) for ids, matrix in terminals}
        assert len(terminals) == len(by_scope) == 4
        for train in [*(train for train, _ in folds), np.arange(18)]:
            ids, matrix = by_scope[frozenset(train)]
            # Inner KFold alternates in wire-ID order. REFIT uses outer validation predictions.
            ordered = sorted(train, key=lambda i: f"s{i}")
            splits = folds if len(train) == 18 else [(ordered[1::2], ordered[::2]), (ordered[::2], ordered[1::2])]
            for producers, held_out in splits:
                positions = [ids.index(i) for i in held_out]
                for column, alpha in enumerate((1, 2)):
                    expected = fits[alpha, frozenset(producers)][held_out]
                    np.testing.assert_allclose(matrix[positions, column], expected, atol=1e-5)
    y[18:] += 1e4
    np.testing.assert_allclose(evaluate("perturbed"), base, atol=1e-6)
    if in_process_runner.in_process_enabled():
        assert len(identities) == 1

    np.save(tmp_path / "external.npy", x[18:][::-1])
    replay = run_cold_replay("""
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import numpy as np
def reject(*args, **kwargs):
    raise AssertionError("unexpected fit during prediction")
Ridge.fit = StandardScaler.fit = reject
np.save('pred.npy', nirs4all.predict('model.n4a', np.load('external.npy')).y_pred)
""", [], tmp_path)
    assert replay.returncode == 0, replay.stderr
    np.testing.assert_allclose(np.load(tmp_path / "pred.npy").ravel(), base[::-1], atol=1e-5, rtol=1e-6)


@pytest.mark.parametrize(("case", "reason"), [
    ("prefix", "raw X"), ("balance", "independent"), ("stateful", "independent"), ("tuned", "HPO"), ("grid", "HPO"),
])
def test_mixed_augmentation_requires_independent_views(tmp_path: Path, case: str, reason: str) -> None:
    pipeline = _pipeline()
    if case == "prefix":
        pipeline.insert(0, StandardScaler())
    elif case == "balance":
        pipeline[1]["sample_augmentation"]["balance"] = {}
    elif case == "stateful":
        pipeline[1]["sample_augmentation"]["transformers"] = [StandardScaler()]
    elif case == "grid":
        pipeline[-1] = {"model": Ridge(), "finetune_params": {"model_params": {"alpha": [0.5, 2.0]}}}
    else:
        tuning = {"n_trials": 2, "model_params": {"alpha": {"type": "float", "low": 0.5, "high": 2.0}}}
        pipeline[2]["branch"]["base"][0] = {"model": Ridge(), "finetune_params": tuning}
    x = np.random.default_rng(42).normal(size=(18, 11))
    with pytest.raises(RtError, match=reason) as error:
        nirs4all.run(pipeline, (x, x[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0)
    assert error.value.cause == "unsupported_shape"


class _HalfwayToMean(TransformerMixin, BaseEstimator):
    """An augmenter that learns from data: each child is halfway to the fitted mean."""

    def fit(self, X: np.ndarray, y: Any = None) -> "_HalfwayToMean":
        self.mean_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X) + self.mean_) / 2


def test_fitted_augmenter_never_learns_from_its_own_children(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(3).standard_normal((20, 6)).astype(np.float32)
    original = {row.tobytes() for row in x}
    fits = []
    fit = Ridge.fit

    def track(model: Ridge, features: np.ndarray, targets: np.ndarray, **options: Any) -> Ridge:
        fits.append(np.asarray(features, dtype=np.float32))
        return fit(model, features, targets, **options)

    monkeypatch.setattr(Ridge, "fit", track)
    pipeline = [KFold(2), {"sample_augmentation": {"transformers": [_HalfwayToMean()], "count": 1}}, Ridge()]
    nirs4all.run(pipeline, (x, x[:, 0]), engine="dag-ml", verbose=0, save_artifacts=False, save_charts=False)
    assert sorted(map(len, fits)) == [20, 20, 40]
    for rows in fits:
        known = np.array([row.tobytes() in original for row in rows])
        parents, children = rows[known], rows[~known]
        expected = (parents + parents.mean(axis=0)) / 2
        np.testing.assert_allclose(children[np.lexsort(children.T)], expected[np.lexsort(expected.T)], atol=1e-6)


class _Shift(TransformerMixin, BaseEstimator):
    """An augmenter without randomness: scikit-learn can fit on the same rows."""

    def fit(self, X: np.ndarray, y: Any = None) -> "_Shift":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X) * 1.1 + 0.3


@pytest.mark.parametrize("step", [
    {"model": {"class": "sklearn.neighbors.KNeighborsRegressor", "params": {"n_neighbors": {"_or_": [2, 5]}}}},
    {"_grid_": {"n_neighbors": [2, 5]}, "model": KNeighborsRegressor},
    {"_or_": [{"model": KNeighborsRegressor(2)}, {"model": KNeighborsRegressor(5)}]},
], ids=["parameter", "grid", "models"])
def test_choices_after_an_augmentation_are_compared_on_the_measured_rows(step: dict[str, Any], tmp_path: Path) -> None:
    """Each choice learns from the training rows and their children. The one with the lowest validation error is kept."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(48, 4)).astype(np.float32)
    y = x[:, 0] - x[:, 1] + rng.normal(scale=2, size=48)
    splitter = KFold(3, shuffle=True, random_state=1)

    def predict(neighbors: int, fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        rows = np.concatenate([x[fit], _Shift().transform(x[fit])])
        return np.asarray(KNeighborsRegressor(neighbors).fit(rows, np.tile(y[fit], 2)).predict(x[query]))

    errors = {}
    for neighbors in (2, 5):
        pooled = np.empty(36)
        for fit, held_out in splitter.split(pooled):
            pooled[held_out] = predict(neighbors, fit, held_out)
        errors[neighbors] = root_mean_squared_error(y[:36], pooled)
    best = min(errors, key=errors.__getitem__)
    assert best == 5  # The last choice: a run that reads the first one only is wrong.
    pipeline = [splitter, {"sample_augmentation": {"transformers": [_Shift()], "count": 1, "selection": "all"}}, step]
    with nirs4all.run(pipeline, (x, y, {"train": 36}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        final = result.best_final
        assert result.cv_best_score == pytest.approx(errors[best], rel=1e-6)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), predict(best, np.arange(36), np.asarray(final["sample_indices"])), rtol=1e-6)


@pytest.mark.parametrize("kind", ["regression", "text_classes"])
@pytest.mark.parametrize("first_before_the_augmentation", [False, True])
def test_models_around_an_augmentation_keep_every_row_of_their_own_run(kind: str, first_before_the_augmentation: bool, tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 8))
    score = X[:, 0] + 0.4 * rng.normal(size=90)
    y, cv, first, second = (
        (score, KFold(3), Ridge(), KNeighborsRegressor(3)) if kind == "regression"
        else (np.where(score > np.median(score), "wheat", "barley"), StratifiedKFold(3), LogisticRegression(), RidgeClassifier())
    )
    noise = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "count": 1, "selection": "all", "random_state": 42}}

    def rows(name: str, steps: list[Any]) -> dict[Any, Any]:
        result = nirs4all.run([cv, *steps], (X, y, {"train": 60}), workspace_path=tmp_path / name, save_charts=False, verbose=0)
        return {(row["model_name"], row["partition"], row["fold_id"]): row for row in result.predictions.filter_predictions(load_arrays=True)}

    first_alone = [{"model": first}] if first_before_the_augmentation else [noise, {"model": first}]
    alone = {**rows("first", first_alone), **rows("second", [noise, {"model": second}])}
    both = rows("both", [*first_alone, *([noise] if first_before_the_augmentation else []), {"model": second}])

    assert both.keys() == alone.keys()
    for key, row in both.items():
        assert len(row["y_pred"]) > 0, key
        for field in ("sample_indices", "y_true", "y_pred", "y_proba", "val_score", "test_score"):
            np.testing.assert_array_equal(row[field], alone[key][field], err_msg=f"{key} {field}")
