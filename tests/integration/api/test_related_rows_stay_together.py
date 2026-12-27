"""Rows that share a repetition or a group must never be on both sides of a fit."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace import open_workspace

RNG = np.random.default_rng(11)


def _dataset(n_train: int, metadata: dict[str, list[Any]], *, repetition: str | None = None, X: np.ndarray | None = None, y: np.ndarray | None = None) -> SpectroDataset:
    total = len(next(iter(metadata.values())))
    X = RNG.normal(size=(total, 6)) if X is None else X
    y = X @ np.arange(1.0, X.shape[1] + 1.0) if y is None else y
    dataset = SpectroDataset("related")
    for partition, rows in (("train", slice(0, n_train)), ("test", slice(n_train, total))):
        dataset.add_samples(X[rows], {"partition": partition}, headers=[str(1000 + i) for i in range(X.shape[1])], header_unit="nm")
        dataset.add_targets(y[rows])
        dataset.add_metadata(pd.DataFrame({name: values[rows] for name, values in metadata.items()}))
    if repetition:
        dataset.set_repetition(repetition)
    return dataset


def _validation_rows(result: Any) -> dict[tuple[str, str], tuple[int, ...]]:
    """Validation rows of each fold, by candidate."""
    return {
        (row["config_name"], str(row["fold_id"])): tuple(sorted(int(i) for i in row["sample_indices"]))
        for row in result.predictions.filter_predictions(partition="val")
        if str(row["fold_id"]).removeprefix("fold").isdigit()
    }


@pytest.mark.parametrize(("values", "missing"), [
    ([f"u{i // 2}" for i in range(30)], None),
    ([f"u{i // 2}" for i in range(30)], " "),
    ([float(i // 2) for i in range(30)], float("nan")),
])
def test_rows_without_a_group_label_stay_together_with_a_warning(values: list[Any], missing: Any) -> None:
    """Unlabelled rows can be replicates of one sample, so no fold separates them, as in SDK 1.10.0."""
    unlabelled = set(range(12))
    labels = [missing if i in unlabelled else value for i, value in enumerate(values)]
    with pytest.warns(UserWarning, match="12 of 24 training rows have no label in 'unit', so their sample or group is unknown"):
        result = nirs4all.run(
            [{"split": GroupKFold(3), "group_by": "unit"}, Ridge()], _dataset(24, {"unit": labels}),
            verbose=0, save_artifacts=False, save_charts=False, plots_visible=False,
        )
    folds = list(_validation_rows(result).values())
    assert sorted(row for fold in folds for row in fold) == list(range(24))
    assert sum(unlabelled <= set(fold) for fold in folds) == 1
    for fold in folds:
        assert all((row ^ 1) in fold for row in fold if row not in unlabelled)


def _run(pipeline: list[Any], dataset: SpectroDataset, **options: Any) -> Any:
    return nirs4all.run(pipeline, dataset, verbose=0, save_artifacts=False, save_charts=False, plots_visible=False, **options)


def test_a_run_with_missing_repetitions_is_stored(tmp_path: Path) -> None:
    """12 rows without a label stay in one fold. The workspace has the scores of the run, which are those of its folds."""
    labels = [float("nan") if i < 12 else float(i // 3) for i in range(30)]
    dataset = _dataset(24, {"sample": labels}, repetition="sample")
    dataset.set_aggregate("sample")
    with pytest.warns(UserWarning, match="12 of 24 training rows have no label in 'sample'"):
        result = nirs4all.run([KFold(3, shuffle=True, random_state=2), Ridge()], dataset, workspace_path=tmp_path / "ws", verbose=0, save_charts=False)
    folds = list(_validation_rows(result).values())
    assert sorted(row for fold in folds for row in fold) == list(range(24))
    assert sum(set(range(12)) <= set(fold) for fold in folds) == 1
    assert all(set(range(row - row % 3, row - row % 3 + 3)) <= set(fold) for fold in folds for row in fold if row >= 12)
    x, y = dataset.x({"partition": "train"}), np.ravel(dataset.y({"partition": "train"}))
    for row in result.filter(partition="val"):
        if row["fold_id"] in ("fold0", "fold1", "fold2"):
            held = np.isin(np.arange(24), row["sample_indices"])
            expected = np.sqrt(np.mean((Ridge().fit(x[~held], y[~held]).predict(x[held]) - y[held]) ** 2))
            assert row["scores"]["val"]["rmse"] == pytest.approx(expected, rel=1e-9)
    with open_workspace(tmp_path / "ws") as workspace:
        stored = workspace.predictions().filter_predictions()

    def scores(rows: list[dict[str, Any]]) -> dict[tuple[str, str], tuple[Any, ...]]:
        return {(row["fold_id"], row["partition"]): (row["scores"], np.asarray(row["y_pred"]).tolist()) for row in rows}

    assert len(stored) == len(scores(stored))
    assert scores(stored) == scores(result.predictions.filter_predictions())


def test_a_site_may_be_in_training_and_test_but_not_on_both_sides_of_a_fold() -> None:
    """Folds test new sites. The declared test set holds new samples of known sites, and one warning says so."""
    sites = ["ABCD"[i % 4] for i in range(24)] + ["ABE"[i % 3] for i in range(6)]
    dataset = _dataset(24, {"site": sites})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run([{"split": GroupKFold(4), "group_by": "site"}, Ridge()], dataset)
    messages = [str(item.message) for item in caught if "known groups" in str(item.message)]
    assert len(messages) == 1
    assert messages[0].startswith("2 group(s) are in both the training and the test partition")
    folds = list(_validation_rows(result).values())
    assert {frozenset(sites[row] for row in fold) for fold in folds} == {frozenset(site) for site in "ABCD"}


def test_a_repetition_shared_with_the_test_partition_is_refused() -> None:
    samples = [f"s{i // 2}" for i in range(24)] + ["s0", "s90", "s91", "s92", "s93", "s94"]
    sites = ["ABC"[(i // 2) % 3] for i in range(30)]
    with pytest.raises(ValueError, match="cannot cross partitions"):
        _run([{"split": GroupKFold(3), "group_by": "site"}, Ridge()], _dataset(24, {"sample": samples, "site": sites}, repetition="sample"))


def test_folds_keep_repetitions_and_groups_together() -> None:
    """A sample measured at two sites joins these sites, so three independent blocks remain."""
    samples = [f"s{i // 2}" for i in range(24)] + [f"t{i}" for i in range(6)]
    sites = ["ABCD"[i // 6] for i in range(24)] + ["Z"] * 6
    sites[5] = "B"  # s2 is measured at A and B.
    result = _run([{"split": GroupKFold(3), "group_by": "site"}, Ridge()], _dataset(24, {"sample": samples, "site": sites}, repetition="sample"))
    assert sorted(_validation_rows(result).values()) == [tuple(range(12)), tuple(range(12, 18)), tuple(range(18, 24))]


@pytest.mark.parametrize("choices", [
    {"_or_": [Ridge(alpha=1.0), Lasso(alpha=0.1)]},
    {"_or_": [Ridge(alpha=1.0), Ridge(alpha=2.0)]},
    {"model": {"_or_": [Ridge(), KNeighborsRegressor()]}},
    {"model": Ridge(), "_range_": [1, 3, 1], "param": "alpha"},
])
@pytest.mark.parametrize("repetition", [None, "sample"])
def test_candidates_are_compared_on_the_same_folds(choices: dict[str, Any], repetition: str | None) -> None:
    """An unseeded splitter is drawn once per run, not once per candidate."""
    dataset = _dataset(40, {"sample": [f"s{i // 2}" for i in range(48)]}, repetition=repetition)
    rows = _validation_rows(_run([KFold(4, shuffle=True), choices], dataset))
    by_candidate: dict[str, set[tuple[int, ...]]] = {}
    for (candidate, _fold), validation in rows.items():
        by_candidate.setdefault(candidate, set()).add(validation)
    assert len(by_candidate) >= 2
    assert all(folds == next(iter(by_candidate.values())) for folds in by_candidate.values())


class _Copy(TransformerMixin, BaseEstimator):
    """Augment with an exact copy."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _Copy:
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.array(X, copy=True)


def test_candidates_that_precede_an_augmentation_use_the_same_folds() -> None:
    """A choice before the augmentation builds one augmented dataset per candidate, on one draw of the folds."""
    choices = {"_or_": [StandardScaler(), MinMaxScaler()]}
    augment = {"sample_augmentation": {"transformers": [_Copy()], "count": 1, "selection": "all", "random_state": 0}}
    rows = _validation_rows(_run([choices, augment, KFold(4, shuffle=True), Ridge()], _dataset(40, {"sample": [f"s{i}" for i in range(48)]})))
    by_candidate: dict[str, set[tuple[int, ...]]] = {}
    for (candidate, _fold), validation in rows.items():
        by_candidate.setdefault(candidate, set()).add(validation)
    assert len(by_candidate) == 2
    first, second = by_candidate.values()
    assert first == second


class _RowRecorder(LinearRegression):
    """Record the row numbers (stored in the last column) of every fit."""

    fits: list[tuple[str, frozenset[int]]] = []

    def __init__(self, tag: str = "model", alpha: float = 0.0) -> None:
        super().__init__()
        self.tag = tag
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> _RowRecorder:
        type(self).fits.append((self.tag, frozenset(int(round(value)) for value in np.asarray(X)[:, 7])))
        super().fit(X, y)
        return self


@pytest.mark.parametrize(("relation", "recipe"), [
    *((relation, recipe) for relation in ("repetition", "group_by") for recipe in ("residual", "grouped", "choice")),
    ("group_by", "branch"),
])
def test_inner_fits_never_separate_related_rows(relation: str, recipe: str) -> None:
    """Every fit, inner ones included, holds both measurements of a sample or neither."""
    from nirs4all.operators.models.residual import ResidualModel

    X = np.column_stack([RNG.normal(size=(76, 7)), np.arange(76.0)])
    dataset = _dataset(60, {"sample": [f"s{i // 2}" for i in range(76)]}, repetition="sample" if relation == "repetition" else None, X=X, y=X[:, 0] + X[:, 1])
    split = KFold(3, shuffle=True, random_state=3) if relation == "repetition" else {"split": GroupKFold(3), "group_by": "sample"}
    search = {"model": _RowRecorder(), "finetune_params": {"n_trials": 2, "sampler": "grid", "approach": "grouped", "model_params": {"alpha": [0.0, 1.0]}}}
    steps = {
        "residual": [{"model": ResidualModel(base=_RowRecorder("base"), learner=_RowRecorder("learner"))}],
        "choice": [{"_or_": [search, {"model": Ridge()}]}],
        "branch": [{"branch": {"first": [search], "second": [{"model": Ridge()}]}}, {"merge": "predictions"}, {"model": Ridge()}],
    }.get(recipe, [search])
    _RowRecorder.fits = []
    _run([split, *steps], dataset)
    assert len({rows for _tag, rows in _RowRecorder.fits}) > 4, "the inner fits must be observed"
    assert all((row ^ 1) in rows for _tag, rows in _RowRecorder.fits for row in rows)


def test_tuning_selects_the_parameter_that_grouped_validation_selects() -> None:
    """Three near-copies per sample make k=1 look perfect when the copies are separated."""
    base = np.random.default_rng(1).normal(size=(50, 5))
    noise = np.random.default_rng(2)
    X = np.repeat(base, 3, 0) + 1e-3 * noise.normal(size=(150, 5))
    y = np.repeat(base[:, 0] + noise.normal(size=50), 3)
    samples = np.repeat([f"s{i}" for i in range(50)], 3)
    choices = [1, 3, 9, 15, 30]
    grouped = {k: -cross_val_score(KNeighborsRegressor(k), X[:120], y[:120], cv=GroupKFold(3), groups=samples[:120], scoring="neg_root_mean_squared_error").mean() for k in choices}
    result = _run(
        [{"split": GroupKFold(3), "group_by": "sample"}, {"model": KNeighborsRegressor(), "finetune_params": {"n_trials": 5, "sampler": "grid", "eval_mode": "mean", "model_params": {"n_neighbors": choices}}}],
        _dataset(120, {"sample": samples.tolist()}, X=X, y=y),
    )
    best = min(grouped, key=grouped.__getitem__)
    assert best > 3
    expected = KNeighborsRegressor(best).fit(X[:120], y[:120]).predict(X[120:])
    final = result.predictions.filter_predictions(partition="test", fold_id="final")[0]
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-6)


@pytest.mark.parametrize("method", ["mean", "median"])
def test_each_target_is_aggregated_per_sample(method: str) -> None:
    """The aggregated rows are the per-sample mean or median of every target column."""
    X = RNG.normal(size=(48, 6))
    y = X @ RNG.normal(size=(6, 2)) + 0.2 * RNG.normal(size=(48, 2))
    samples = np.repeat([f"s{i}" for i in range(16)], 3)
    dataset = _dataset(36, {"sample": samples.tolist()}, X=X, y=y)
    dataset.set_aggregate("sample")
    dataset.set_aggregate_method(method)
    result = _run([KFold(3), LinearRegression()], dataset)
    row, = result.predictions.filter_predictions(partition="test", fold_id="final_agg")
    reduce = getattr(np, method)
    predicted = LinearRegression().fit(X[:36], y[:36]).predict(X[36:]).reshape(4, 3, 2)
    expected, observed = reduce(predicted, axis=1), reduce(y[36:].reshape(4, 3, 2), axis=1)
    np.testing.assert_allclose(row["y_pred"], expected, atol=1e-5)
    np.testing.assert_allclose(row["y_true"], observed, atol=1e-6)
    # The multi-target RMSE is the mean of the target RMSEs, as for the rows that are not aggregated.
    raw, = result.predictions.filter_predictions(partition="test", fold_id="final")
    for scored, prediction, truth in ((row, expected, observed), (raw, predicted.reshape(12, 2), y[36:])):
        assert scored["test_score"] == pytest.approx(np.sqrt(np.mean((prediction - truth) ** 2, axis=0)).mean(), rel=1e-4)


def test_ignore_repetition_changes_no_fold_and_says_so() -> None:
    """Replicates are one specimen. The option cannot separate them, and one warning explains why."""
    samples = [f"s{i // 2}" for i in range(30)]
    X = RNG.normal(size=(30, 6))
    split = KFold(3, shuffle=True, random_state=5)
    expected = _run([split, Ridge()], _dataset(24, {"sample": samples}, repetition="sample", X=X))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run([{"split": split, "ignore_repetition": True}, Ridge()], _dataset(24, {"sample": samples}, repetition="sample", X=X))
    assert sum("`ignore_repetition`: the option has no effect" in str(item.message) for item in caught) == 1
    folds = _validation_rows(result)
    assert sorted(folds.values()) == sorted(_validation_rows(expected).values())
    assert all((row ^ 1) in fold for fold in folds.values() for row in fold)
    assert result.cv_best_score == expected.cv_best_score


def test_a_model_that_keeps_its_rows_is_refused_in_a_branch_before_the_run() -> None:
    from n4m import roles

    pipeline = [KFold(3), {"branch": [[{"model": roles.KernelPLS(n_components=2)}], [Ridge()]]}, {"merge": "predictions"}, Ridge()]
    with pytest.raises(ValueError, match="kernel retains training rows"):
        _run(pipeline, _dataset(24, {"sample": list(range(30))}))


def test_the_last_search_gives_the_parameters_of_the_final_model() -> None:
    """The reported alpha reproduces the final predictions."""
    X = RNG.normal(size=(78, 20))
    y = X[:, 0] + 0.8 * RNG.normal(size=78)
    choices = [0.01, 1.0, 30.0, 300.0]
    result = _run(
        [KFold(3), {"model": Ridge(), "finetune_params": {"n_trials": 4, "sampler": "grid", "model_params": {"alpha": choices}}}],
        _dataset(60, {"sample": list(range(78))}, X=X, y=y),
    )
    final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    params = result.searches[-1]["params"]
    assert set(params) == {"alpha"}
    np.testing.assert_allclose(np.ravel(final["y_pred"]), Ridge(**params).fit(X[:60], y[:60]).predict(X[60:]), atol=1e-5)


def test_a_splitter_of_groups_does_not_split_rows_without_groups() -> None:
    """Rows of one plant could then stand on both sides of a fold."""
    dataset = _dataset(24, {"plant": [f"u{i // 2}" for i in range(30)]})
    split = roles.BinnedStratifiedGroupKFold(n_splits=3)
    with pytest.raises(ValueError, match="requires groups.*`group_by` beside `split`"):
        _run([split, Ridge()], dataset)
    result = _run([{"split": split, "group_by": "plant"}, Ridge()], dataset)
    for rows in _validation_rows(result).values():
        assert {i ^ 1 for i in rows} == set(rows)


def test_a_model_of_each_site_never_learns_a_scan_of_a_validated_specimen(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scans of a specimen stand far apart, and the folds are drawn before the rows go to the model of their site."""
    specimens = [f"p{i % 9 if i < 36 else 9 + i % 3}" for i in range(48)]
    sites = ["north" if i % 2 else "south" for i in range(48)]
    dataset = _dataset(36, {"specimen": specimens, "site": sites}, repetition="specimen")
    scans = {tuple(row): name for row, name in zip(dataset.x({}), specimens, strict=True)}
    learned: list[tuple[int, set[str]]] = []
    fit = Lasso.fit

    def recorded(self: Lasso, x: np.ndarray, y: np.ndarray, *more: Any, **options: Any) -> Any:
        learned.append((len(x), {scans[tuple(row)] for row in x}))
        return fit(self, x, y, *more, **options)

    monkeypatch.setattr(Lasso, "fit", recorded)
    result = _run([KFold(3, shuffle=True, random_state=4), {"branch": {"by_metadata": "site", "steps": [Lasso(0.01)]}}, {"merge": "concat"}], dataset)
    folds = {}
    for row in result.predictions.filter_predictions(partition="val"):
        if str(row["fold_id"]).removeprefix("fold").isdigit():
            folds.setdefault(row["fold_id"], set()).update(int(i) for i in row["sample_indices"])
    assert sorted(i for rows in folds.values() for i in rows) == list(range(36))
    expected = []
    for rows in folds.values():
        held = {specimens[i] for i in rows}
        assert rows == {i for i in range(36) if specimens[i] in held}
        for site in ("north", "south"):
            train = [i for i in range(36) if i not in rows and sites[i] == site]
            expected.append((len(train), {specimens[i] for i in train}))
    expected += [(18, {specimens[i] for i in range(36) if sites[i] == site}) for site in ("north", "south")]
    assert sorted((count, sorted(names)) for count, names in learned) == sorted((count, sorted(names)) for count, names in expected)
