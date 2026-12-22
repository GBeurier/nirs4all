"""Named MetaModel chains and per-branch probability stacks recomputed with scikit-learn.

The frozen parity tests compared a private engine's score with a finite DAG-ML score, and
replayed the archive from the SDK's own fitted estimators. Here an independent recursion fits
every level on the declared rows only:

- a meta-model learns its sources' out-of-fold predictions *inside* the outer training rows;
- a held-out row receives each source refitted on the whole training scope;
- the full refit reuses the outer folds for the out-of-fold features.

The regression inner folds are declared by the plan. The stratified inner folds are read from
the rows that one base classifier was actually fitted on, then checked for class balance.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.meta import StackingConfig
from nirs4all.operators.models.meta import TestAggregation as FoldAggregation
from nirs4all.pipeline.dagml.rt import RtError

from ._dagml_cli import dagml_cli_path

pytestmark = [pytest.mark.parity]

Folds = list[tuple[np.ndarray, np.ndarray]]


def _transport(mechanism: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")


def _run(pipeline: list[Any], x: np.ndarray, y: np.ndarray, train_rows: int, workspace: Any) -> Any:
    return nirs4all.run(pipeline, (x, y, {"train": train_rows}), engine="dag-ml", allow_fallback=False, workspace_path=workspace,
                        save_artifacts=False, save_charts=False, verbose=0)


def _terminal_rows(result: Any, folds: Folds) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any], bool]]:
    """Return (training rows, sample ids, prediction row, is refit) for the terminal model."""
    rows = result.predictions.filter_predictions(load_arrays=True)
    selected = []
    for index, (train, validation) in enumerate(folds):
        row, = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == str(index)]
        assert sorted(row["sample_indices"]) == sorted(validation)
        selected.append((train, np.asarray(row["sample_indices"]), row, False))
    row, = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
    selected.append((np.sort(np.concatenate([validation for _, validation in folds])), np.asarray(row["sample_indices"]), row, True))
    return selected


# --------------------------------------------------------------------------- #
# Regression chains
# --------------------------------------------------------------------------- #

_ROWS, _TRAIN = 60, 48
_REGRESSION_CV = KFold(3, shuffle=True, random_state=42)
_BASES = {"PLSRegression": PLSRegression(n_components=2), "Ridge": Ridge(alpha=100.0)}
_FIRST = ("first", Ridge(), ["PLSRegression", "Ridge"])
_CHAINS: dict[str, list[tuple[str, Any, list[str]]]] = {
    "one_source": [("only", Ridge(), ["PLSRegression"])],
    "two_levels": [_FIRST, ("second", Lasso(alpha=0.1), ["first"])],
    "three_levels": [_FIRST, ("second", Lasso(alpha=0.1), ["first"]), ("third", Ridge(alpha=2.0), ["second"])],
    "second_level_reuses_a_base": [_FIRST, ("second", Lasso(alpha=0.1), ["first", "Ridge"])],
    "base_before_previous_meta": [_FIRST, ("second", Lasso(alpha=0.1), ["Ridge", "first"])],
}


def _regression_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(_ROWS, 6)).astype(np.float32)
    y = 2 * x[:, 0] - x[:, 1] + 1.5 * x[:, 2] * x[:, 3] + 0.3 * rng.normal(size=_ROWS)
    return x, y


def _declared_inner_folds(rows: np.ndarray) -> Folds:
    """Two alternating halves of the training rows, ordered by their text identity."""
    order = np.asarray(sorted(rows, key=lambda row: f"s{row}"))
    halves = np.sort(order[::2]), np.sort(order[1::2])
    return [(halves[1], halves[0]), (halves[0], halves[1])]


class _RegressionChain:
    """Independent recursion over the declared sources."""

    def __init__(self, x: np.ndarray, y: np.ndarray, chain: list[tuple[str, Any, list[str]]]) -> None:
        self.x, self.y = x, y
        self.nodes = {**{name: (model, None) for name, model in _BASES.items()}, **{name: (model, sources) for name, model, sources in chain}}

    def oof(self, name: str, folds: Folds) -> np.ndarray:
        values = np.full(len(self.y), np.nan)
        for train, held_out in folds:
            values[held_out] = self.predict(name, train, held_out)
        return values

    def fitted_meta(self, name: str, fit: np.ndarray, folds: Folds) -> Any:
        model, sources = self.nodes[name]
        assert sources is not None
        return clone(model).fit(np.column_stack([self.oof(source, folds) for source in sources])[fit], self.y[fit])

    def predict(self, name: str, fit: np.ndarray, query: np.ndarray, refit_folds: Folds | None = None) -> np.ndarray:
        model, sources = self.nodes[name]
        if sources is None:
            return np.asarray(clone(model).fit(self.x[fit], self.y[fit]).predict(self.x[query])).ravel()
        meta = self.fitted_meta(name, fit, refit_folds or _declared_inner_folds(fit))
        return np.asarray(meta.predict(np.column_stack([self.predict(source, fit, query, refit_folds) for source in sources]))).ravel()


def _chain_steps(chain: list[tuple[str, Any, list[str]]], **options: Any) -> list[Any]:
    metas = [{"model": MetaModel(model, source_models=sources, name=name, **options)} for name, model, sources in chain]
    return [_REGRESSION_CV, *_BASES.values(), *metas]


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("chain_name", list(_CHAINS))
def test_named_regression_chain_matches_recursive_oof_oracle(tmp_path, monkeypatch, mechanism: str, chain_name: str) -> None:
    """Every level sees out-of-fold columns; the refit and its archive replay the same recursion."""
    _transport(mechanism, monkeypatch)
    x, y = _regression_data()
    chain = _CHAINS[chain_name]
    oracle, terminal = _RegressionChain(x, y, chain), chain[-1][0]
    folds = list(_REGRESSION_CV.split(x[:_TRAIN]))
    pooled = np.full(_ROWS, np.nan)
    with _run(_chain_steps(chain), x, y, _TRAIN, tmp_path) as result:
        for fit, samples, row, refit in _terminal_rows(result, folds):
            expected = oracle.predict(terminal, fit, samples, folds if refit else None)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=0, atol=1e-5)
            if not refit:
                pooled[samples] = expected
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((y[:_TRAIN] - pooled[:_TRAIN]) ** 2)), abs=1e-5)
        test_rows = np.arange(_TRAIN, _ROWS)[::-1]
        replayed = np.asarray(nirs4all.predict(result.export(tmp_path / "chain.n4a"), x[test_rows]).y_pred).ravel()
        np.testing.assert_allclose(replayed, oracle.predict(terminal, np.arange(_TRAIN), test_rows, folds), rtol=0, atol=1e-5)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_per_source_models_stack_out_of_fold_columns(tmp_path, monkeypatch, mechanism: str) -> None:
    """Each source trains its own model, and the terminal model sees one nested OOF column per source."""
    _transport(mechanism, monkeypatch)
    x, y = _regression_data()
    sources = [x[:, :2], x[:, 2:3], x[:, 3:]]
    dataset = SpectroDataset("sources")
    for partition, rows in (("train", slice(None, _TRAIN)), ("test", slice(_TRAIN, None))):
        options = {"headers": [[str(1000 + column) for column in range(block.shape[1])] for block in sources]} if partition == "train" else {}
        dataset.add_samples([block[rows] for block in sources], {"partition": partition}, **options)
    dataset.add_targets(y.reshape(-1, 1))
    base, terminal = make_pipeline(MinMaxScaler(), Ridge(alpha=0.5)), Ridge(alpha=2.0)

    def columns(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return np.column_stack([clone(base).fit(block[fit], y[fit]).predict(block[query]) for block in sources])

    def expected(fit: np.ndarray, query: np.ndarray, folds: Folds) -> np.ndarray:
        oof = np.full((_ROWS, len(sources)), np.nan)
        for train, held_out in folds:
            oof[held_out] = columns(train, held_out)
        return np.asarray(clone(terminal).fit(oof[fit], y[fit]).predict(columns(fit, query)))

    pipeline = [_REGRESSION_CV, {"branch": {"by_source": True, "steps": [MinMaxScaler(), {"model": Ridge(alpha=0.5)}]}}, {"merge": "predictions"}, {"model": terminal}]
    folds = list(_REGRESSION_CV.split(x[:_TRAIN]))
    with nirs4all.run(pipeline, dataset, engine="dag-ml", allow_fallback=False, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
    for index, (fit, validation) in enumerate(folds):
        shown = {row["branch_name"]: row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == str(index)}
        assert len(shown) == len(sources) + 1
        for position in range(len(sources)):
            row = shown[f"source_{position}"]
            assert sorted(row["sample_indices"]) == sorted(validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), columns(fit, row["sample_indices"])[:, position], rtol=0, atol=1e-5)
        meta, = [row for name, row in shown.items() if not name]
        np.testing.assert_allclose(np.ravel(meta["y_pred"]), expected(fit, np.asarray(meta["sample_indices"]), _declared_inner_folds(fit)), rtol=0, atol=1e-5)
    final, = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final" and not row["branch_name"]]
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected(np.arange(_TRAIN), np.asarray(final["sample_indices"]), folds), rtol=0, atol=1e-5)


def test_probability_flag_does_not_change_a_regression_chain(tmp_path, monkeypatch) -> None:
    """Regressors have no probability: the chain keeps their predictions as features."""
    _transport("in_process", monkeypatch)
    x, y = _regression_data()
    chain = _CHAINS["three_levels"]
    oracle, folds = _RegressionChain(x, y, chain), list(_REGRESSION_CV.split(x[:_TRAIN]))
    with _run(_chain_steps(chain, use_proba=True), x, y, _TRAIN, tmp_path) as result:
        for fit, samples, row, refit in _terminal_rows(result, folds):
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oracle.predict("third", fit, samples, folds if refit else None), rtol=0, atol=1e-5)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("aggregation", [FoldAggregation.BEST_FOLD, FoldAggregation.WEIGHTED_MEAN])
@pytest.mark.parametrize("chain_name", ["two_levels", "three_levels"])
def test_fold_aggregation_replays_complete_cv_stacks(tmp_path, monkeypatch, mechanism: str, aggregation: FoldAggregation, chain_name: str) -> None:
    """The last meta-model reads the previous level's CV stacks, chosen or weighted by validation RMSE.

    The mean strategy uses the refitted previous level instead, so the two answers must differ.
    """
    _transport(mechanism, monkeypatch)
    x, y = _regression_data()
    chain = _CHAINS[chain_name]
    terminal, _, (previous,) = chain[-1]
    oracle, folds, train = _RegressionChain(x, y, chain), list(_REGRESSION_CV.split(x[:_TRAIN])), np.arange(_TRAIN)
    steps = _chain_steps(chain)
    steps[-1]["model"].stacking_config = StackingConfig(test_aggregation=aggregation)
    with _run(steps, x, y, _TRAIN, tmp_path) as result:
        *_, (_, samples, final, _) = _terminal_rows(result, folds)
        replayed = np.asarray(nirs4all.predict(result.export(tmp_path / "folds.n4a"), x[samples]).y_pred).ravel()

    errors = np.asarray([np.sqrt(np.mean((y[held_out] - oracle.predict(previous, fit, held_out)) ** 2)) for fit, held_out in folds])
    stacks = np.asarray([oracle.predict(previous, fit, samples) for fit, _ in folds])
    column = stacks[np.argmin(errors)] if aggregation == FoldAggregation.BEST_FOLD else np.average(stacks, axis=0, weights=1 / errors)
    expected = oracle.fitted_meta(terminal, train, folds).predict(column[:, None]).ravel()
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=1e-5)
    np.testing.assert_allclose(replayed, expected, rtol=0, atol=1e-5)
    assert np.abs(expected - oracle.predict(terminal, train, samples, folds)).max() > 1e-3


# --------------------------------------------------------------------------- #
# Classification: rows seen by a Gaussian naive Bayes base reveal the nested folds
# --------------------------------------------------------------------------- #

_CLASS_ROWS, _CLASS_TRAIN = 90, 72
_CLASS_CV = StratifiedKFold(3, shuffle=True, random_state=11)
_NAIVE_BAYES_FIT = GaussianNB.fit


def _classes(n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    y = np.arange(_CLASS_ROWS) % n_classes
    return (rng.normal(size=(_CLASS_ROWS, 6)) + np.eye(n_classes, 6)[y] * 0.8).astype(np.float32), y


def _fit(model: Any, x: np.ndarray, y: np.ndarray) -> Any:
    fitted = clone(model)
    return _NAIVE_BAYES_FIT(fitted, x, y) if isinstance(fitted, GaussianNB) else fitted.fit(x, y)


@pytest.fixture
def observed_fits(monkeypatch: pytest.MonkeyPatch) -> Callable[[np.ndarray], set[frozenset[int]]]:
    """Record the raw rows of every naive Bayes fit during a run."""
    seen: list[np.ndarray] = []

    def recorded(model: GaussianNB, x: Any, y: Any, *args: Any, **kwargs: Any) -> GaussianNB:
        seen.append(np.asarray(x, dtype=np.float32))
        return _NAIVE_BAYES_FIT(model, x, y, *args, **kwargs)

    recorded.__signature__ = inspect.signature(_NAIVE_BAYES_FIT)  # type: ignore[attr-defined]
    monkeypatch.setattr(GaussianNB, "fit", recorded)

    def rows(x: np.ndarray) -> set[frozenset[int]]:
        index = {row.tobytes(): position for position, row in enumerate(x)}
        return {frozenset(index[row.tobytes()] for row in block) for block in seen}

    return rows


def _nested_folds(fitted_rows: set[frozenset[int]], fit: np.ndarray, y: np.ndarray) -> Folds:
    """Find the two complementary fits inside one training scope and check their class balance."""
    scope = frozenset(int(row) for row in fit)
    half = next(rows for rows in fitted_rows if rows < scope and scope - rows in fitted_rows)
    left, right = np.asarray(sorted(half)), np.asarray(sorted(scope - half))
    assert np.abs(np.bincount(y[left], minlength=y.max() + 1) - np.bincount(y[right], minlength=y.max() + 1)).max() <= 1
    return [(left, right), (right, left)]


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("use_proba", [False, True], ids=["labels", "probabilities"])
def test_named_classifier_chain_matches_nested_oof_oracle(tmp_path, monkeypatch, observed_fits, n_classes: int, use_proba: bool) -> None:
    """Labels or probabilities of every source feed two nested levels.

    ``use_proba`` forwards the class-1 column of a binary source and every class of a multiclass source.
    """
    _transport("in_process", monkeypatch)
    x, y = _classes(n_classes)
    nodes = {
        "LogisticRegression": (LogisticRegression(max_iter=300), None),
        "GaussianNB": (GaussianNB(), None),
        "first": (LogisticRegression(C=2.0, max_iter=300), ["LogisticRegression", "GaussianNB"]),
        "second": (LogisticRegression(C=0.5, max_iter=300), ["first", "GaussianNB"]),
    }
    pipeline = [_CLASS_CV, *(
        model if sources is None else {"model": MetaModel(model, source_models=sources, use_proba=use_proba, name=name)}
        for name, (model, sources) in nodes.items()
    )]
    folds = list(_CLASS_CV.split(x[:_CLASS_TRAIN], y[:_CLASS_TRAIN]))
    with _run(pipeline, x, y, _CLASS_TRAIN, tmp_path) as result:
        observations = _terminal_rows(result, folds)
        replayed = np.asarray(nirs4all.predict(result.export(tmp_path / "classes.n4a"), x[_CLASS_TRAIN:]).y_pred).ravel()
    fitted_rows = observed_fits(x)

    def column(name: str, fit: np.ndarray, query: np.ndarray, refit_folds: Folds | None) -> np.ndarray:
        model, features = fitted(name, fit, refit_folds)
        values = features(query)
        if not use_proba:
            return np.asarray(model.predict(values)).reshape(len(query), 1)
        probabilities = np.asarray(model.predict_proba(values))
        return probabilities[:, 1:] if n_classes == 2 else probabilities

    def fitted(name: str, fit: np.ndarray, refit_folds: Folds | None) -> tuple[Any, Callable[[np.ndarray], np.ndarray]]:
        model, sources = nodes[name]
        if sources is None:
            return _fit(model, x[fit], y[fit]), lambda query: x[query]
        oof = np.full((len(y), len(sources) * (n_classes if use_proba and n_classes > 2 else 1)), np.nan)
        for train, held_out in refit_folds or _nested_folds(fitted_rows, fit, y):
            oof[held_out] = np.column_stack([column(source, train, held_out, None) for source in sources])
        return _fit(model, oof[fit], y[fit]), lambda query: np.column_stack([column(source, fit, query, refit_folds) for source in sources])

    for fit, samples, row, refit in observations:
        model, features = fitted("second", fit, folds if refit else None)
        probabilities = model.predict_proba(features(samples))
        np.testing.assert_allclose(np.asarray(row["y_proba"]).reshape(len(samples), -1), probabilities, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), probabilities.argmax(axis=1))
        score = row["test_score"] if refit else row["val_score"]
        assert score == pytest.approx(balanced_accuracy_score(y[samples], probabilities.argmax(axis=1)), abs=1e-6)
        if refit:
            by_sample = dict(zip(samples, np.ravel(row["y_pred"]), strict=True))
            np.testing.assert_array_equal(replayed, [by_sample[sample] for sample in range(_CLASS_TRAIN, _CLASS_ROWS)])


_FIRST_BRANCH = [GaussianNB(), LogisticRegression(C=0.01, max_iter=300)]
_SECOND_BRANCH = [LogisticRegression(C=0.5, max_iter=300), LogisticRegression(C=2.0, max_iter=300)]


def _branch_pipeline(first_branch: list[Any], **first_selector: Any) -> list[Any]:
    return [
        _CLASS_CV,
        {"branch": [[{"model": model} for model in branch] for branch in (first_branch, _SECOND_BRANCH)]},
        {"merge": {"predictions": [{"branch": 0, "aggregate": "proba_mean", **first_selector}, {"branch": 1, "aggregate": "proba_mean"}]}},
        {"model": LogisticRegression(max_iter=300)},
    ]


def _branch_stack(x: np.ndarray, y: np.ndarray, branches: list[list[Any]], fit: np.ndarray, query: np.ndarray, folds: Folds) -> np.ndarray:
    """Average each branch's class probabilities, then stack all class columns."""
    oof, future = [], []
    for branch in branches:
        values = np.full((len(y), y.max() + 1), np.nan)
        for train, held_out in folds:
            values[held_out] = np.mean([_fit(model, x[train], y[train]).predict_proba(x[held_out]) for model in branch], axis=0)
        oof.append(values[fit])
        future.append(np.mean([_fit(model, x[fit], y[fit]).predict_proba(x[query]) for model in branch], axis=0))
    return np.asarray(LogisticRegression(max_iter=300).fit(np.hstack(oof), y[fit]).predict_proba(np.hstack(future)))


def _probabilities(row: dict[str, Any]) -> np.ndarray:
    return np.asarray(row["y_proba"]).reshape(len(row["sample_indices"]), -1)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_branch_probability_means_match_nested_oof_oracle(tmp_path, monkeypatch, observed_fits, n_classes: int) -> None:
    """Both transports stack every class column of each branch's mean probability."""
    x, y = _classes(n_classes)
    folds = list(_CLASS_CV.split(x[:_CLASS_TRAIN], y[:_CLASS_TRAIN]))
    _transport("in_process", monkeypatch)
    with _run(_branch_pipeline(_FIRST_BRANCH), x, y, _CLASS_TRAIN, tmp_path / "in_process") as result:
        observations = _terminal_rows(result, folds)
    fitted_rows = observed_fits(x)
    for fit, samples, row, refit in observations:
        nested = folds if refit else _nested_folds(fitted_rows, fit, y)
        np.testing.assert_allclose(_probabilities(row), _branch_stack(x, y, [_FIRST_BRANCH, _SECOND_BRANCH], fit, samples, nested), rtol=0, atol=1e-5)
    _transport("subprocess", monkeypatch)
    with _run(_branch_pipeline(_FIRST_BRANCH), x, y, _CLASS_TRAIN, tmp_path / "subprocess") as result:
        for (_, samples, row, _), (_, other_samples, other, _) in zip(observations, _terminal_rows(result, folds), strict=True):
            np.testing.assert_array_equal(samples, other_samples)
            np.testing.assert_allclose(_probabilities(row), _probabilities(other), rtol=0, atol=1e-12)


_SELECTION_SCORES: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "f1": lambda truth, probability: f1_score(truth, probability.argmax(axis=1)),
    "accuracy": lambda truth, probability: accuracy_score(truth, probability.argmax(axis=1)),
    "auc": lambda truth, probability: roc_auc_score(truth, probability[:, 1]),
    "log_loss": lambda truth, probability: -log_loss(truth, probability),
}
_UNRANKED = pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Defect, also in the published 1.10.0 package: no validation report carries this metric, so merge selection silently keeps the first declared model."
))


@pytest.mark.parametrize(("metric", "best_declared_first"), [
    ("f1", True), ("f1", False), ("accuracy", True), ("accuracy", False),
    # The first position hides the defect when it is also the best rank.
    ("auc", True), pytest.param("auc", False, marks=_UNRANKED),
    ("log_loss", True), pytest.param("log_loss", False, marks=_UNRANKED),
])
def test_branch_selection_ranks_candidates_by_the_requested_metric(tmp_path, monkeypatch, observed_fits, metric: str, best_declared_first: bool) -> None:
    """The kept branch model has the best nested validation score, whatever the declaration order.

    A metric that cannot be ranked must be refused. It must not select by position.
    """
    _transport("in_process", monkeypatch)
    x, y = _classes(2)
    weak, strong = _FIRST_BRANCH
    branch = [strong, weak] if best_declared_first else [weak, strong]
    folds = list(_CLASS_CV.split(x[:_CLASS_TRAIN], y[:_CLASS_TRAIN]))
    try:
        result = _run(_branch_pipeline(branch, select="best", metric=metric), x, y, _CLASS_TRAIN, tmp_path)
    except RtError:
        assert metric in ("auc", "log_loss")
        return
    with result:
        observations = _terminal_rows(result, folds)
    fitted_rows = observed_fits(x)
    for fit, samples, row, refit in observations:
        nested = folds if refit else _nested_folds(fitted_rows, fit, y)
        scores = [np.mean([_SELECTION_SCORES[metric](y[b], _fit(model, x[a], y[a]).predict_proba(x[b])) for a, b in nested]) for model in branch]
        kept = branch[int(np.argmax(scores))]
        assert kept is strong and abs(scores[0] - scores[1]) > 1e-6
        np.testing.assert_allclose(_probabilities(row), _branch_stack(x, y, [[kept], _SECOND_BRANCH], fit, samples, nested), rtol=0, atol=1e-5)
