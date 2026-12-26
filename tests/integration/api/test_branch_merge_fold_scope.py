"""Branch merges must build downstream features inside each outer training fold."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.meta import BranchScope, StackingConfig
from tests._core_reads import score_set

_TRAIN_ROWS = 24
_BRANCH_NAMES = ("light", "heavy")
_DOWNSTREAM_ALPHA = 0.4


@pytest.fixture
def spectra() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5))
    y = X @ np.arange(1, 6) + rng.normal(size=len(X))
    return X, y


def _branch_operators() -> list[tuple[Any, Ridge]]:
    return [(StandardScaler(), Ridge(alpha=0.1)), (MinMaxScaler(feature_range=(-2, 1)), Ridge(alpha=10.0))]


def _run(profile: str, X: np.ndarray, y: np.ndarray, workspace: Path, *, refit: bool = True) -> nirs4all.RunResult:
    branches = {
        label: [transform, {"model": model}]
        for label, (transform, model) in zip(_BRANCH_NAMES, _branch_operators(), strict=True)
    }
    if profile == "named":
        remaining_steps = [
            {"name": "BranchMeta", "model": MetaModel(Ridge(alpha=1.0), stacking_config=StackingConfig(branch_scope=BranchScope.ALL_BRANCHES))},
            {"merge": {
                "predictions": [{"branch": index, "select": "best", "metric": "rmse"} for index in range(len(branches))],
                "output_as": "features",
            }},
        ]
    else:
        remaining_steps = [{"merge": "all"}]
    result = nirs4all.run(
        [KFold(3), {"branch": branches}, *remaining_steps, {"model": Ridge(alpha=_DOWNSTREAM_ALPHA)}],
        (X, y, {"train": _TRAIN_ROWS}),
        refit=refit,
        save_artifacts=False,
        save_charts=False,
        verbose=0,
        workspace_path=workspace,
    )
    assert isinstance(result, nirs4all.RunResult)
    return result


def _outer_rows(result: nirs4all.RunResult, sample_ids: np.ndarray) -> list[dict[str, Any]]:
    rows = result.predictions.filter_predictions(partition="val")
    expected_ids = set(sample_ids)
    matched = [row for row in rows if set(row["sample_indices"]) == expected_ids]
    assert matched, f"No validation predictions for {sorted(expected_ids)}"
    return matched


def _aligned_predictions(row: dict[str, Any], sample_ids: np.ndarray) -> np.ndarray:
    values = np.asarray(row["y_pred"]).ravel()
    by_id = dict(zip(row["sample_indices"], values, strict=True))
    assert len(by_id) == len(values) == len(sample_ids)
    return np.asarray([by_id[sample_id] for sample_id in sample_ids])


def _check_validation_score(row: dict[str, Any], y: np.ndarray) -> None:
    residuals = np.asarray(row["y_pred"]).ravel() - y[np.asarray(row["sample_indices"])]
    assert row["val_score"] == pytest.approx(np.sqrt(np.mean(np.square(residuals))), abs=2e-6)


@pytest.mark.parametrize("profile", ["named", "all"])
def test_branch_merge_is_independent_of_outer_validation_targets(spectra, tmp_path, profile):
    X, y = spectra
    _, validation = next(KFold(3).split(X[:_TRAIN_ROWS]))
    changed = y.copy()
    changed[validation] += np.linspace(20, 200, len(validation))
    before = _run(profile, X, y, tmp_path / "before")
    try:
        after = _run(profile, X, changed, tmp_path / "after")
        try:
            def rows_by_model(result):
                rows = _outer_rows(result, validation)
                indexed = {(row["branch_name"], row["model_name"]): row for row in rows}
                assert len(rows) == len(indexed)
                assert {branch for branch, _ in indexed if branch} == set(_BRANCH_NAMES)
                assert sum(not branch for branch, _ in indexed) == 1
                return indexed

            original = rows_by_model(before)
            modified = rows_by_model(after)
            assert original.keys() == modified.keys()
            for model, row in original.items():
                np.testing.assert_allclose(
                    _aligned_predictions(row, validation),
                    _aligned_predictions(modified[model], validation),
                    rtol=2e-6, atol=2e-6, err_msg=f"Outer validation labels changed {model!r} predictions",
                )
            downstream, = (row for (branch, _), row in original.items() if not branch)
            _check_validation_score(downstream, y)
            _check_validation_score(next(row for (branch, _), row in modified.items() if not branch), changed)
        finally:
            after.close()
    finally:
        before.close()


def _nested_merge_all_prediction(X: np.ndarray, y: np.ndarray, train: np.ndarray, validation: np.ndarray) -> np.ndarray:
    """Compose the requested merge independently with sklearn and an ID-keyed OOF join."""

    train_features, val_features = [], []
    train_predictions, val_predictions = [], []
    for transform, estimator in _branch_operators():
        outer_transform = clone(transform).fit(X[train], y[train])
        train_features.append(outer_transform.transform(X[train]))
        val_features.append(outer_transform.transform(X[validation]))
        outer_model = clone(estimator).fit(train_features[-1], y[train])
        val_predictions.append(outer_model.predict(val_features[-1]))

        inner_oof: dict[int, float] = {}
        for inner_train, inner_val in _inner_folds(train):
            branch = make_pipeline(clone(transform), clone(estimator)).fit(X[inner_train], y[inner_train])
            inner_oof.update(zip(inner_val, branch.predict(X[inner_val]), strict=True))
        train_predictions.append(np.asarray([inner_oof[sample_id] for sample_id in train]))

    train_matrix = np.column_stack([*train_features, *train_predictions]).astype(float)
    val_matrix = np.column_stack([*val_features, *val_predictions]).astype(float)
    return np.asarray(Ridge(alpha=_DOWNSTREAM_ALPHA).fit(train_matrix, y[train]).predict(val_matrix))


def test_merge_all_combines_fold_local_features_and_nested_oof(spectra, tmp_path):
    X, y = spectra
    result = _run("all", X, y, tmp_path)
    try:
        for train, validation in KFold(3).split(X[:_TRAIN_ROWS]):
            downstream, = (row for row in _outer_rows(result, validation) if not row.get("branch_name"))
            expected = _nested_merge_all_prediction(X, y, train, validation)
            np.testing.assert_allclose(_aligned_predictions(downstream, validation), expected, rtol=2e-6, atol=2e-6)
            _check_validation_score(downstream, y)
    finally:
        result.close()


def _inner_folds(ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition sorted wire identities round-robin, as declared by the nested plan."""
    order = np.asarray(sorted(ids, key=lambda sample_id: f"s{sample_id}"))
    return [(order[1::2], order[::2]), (order[::2], order[1::2])]


class _SquareInPlace(TransformerMixin, BaseEstimator):
    """Writes its result into the array that it receives."""

    def fit(self, X: np.ndarray, y: Any = None) -> "_SquareInPlace":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X **= 2
        return X


@pytest.mark.parametrize("in_place_first", [True, False])
def test_a_step_that_changes_its_input_leaves_the_other_branches_alone(spectra, tmp_path, in_place_first):
    X, y = spectra
    steps = [_SquareInPlace(), StandardScaler()] if in_place_first else [StandardScaler(), _SquareInPlace()]
    with nirs4all.run([KFold(3), {"branch": [[step] for step in steps]}, {"merge": "features"}, Ridge()], (X, y, {"train": _TRAIN_ROWS}),
                      save_charts=False, verbose=0, workspace_path=tmp_path) as result:
        (row,) = result.predictions.filter_predictions(partition="test", fold_id="final")
    columns = np.hstack([X ** 2, StandardScaler().fit(X[:_TRAIN_ROWS]).transform(X)][::1 if in_place_first else -1])
    expected = Ridge().fit(columns[:_TRAIN_ROWS], y[:_TRAIN_ROWS]).predict(columns[_TRAIN_ROWS:])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-4)


def test_merge_of_predictions_needs_a_splitter(spectra, tmp_path):
    """Without folds, the last model could only learn from predictions of rows that the branch models know."""
    X, y = spectra
    branches = {"branch": [[transform, {"model": model}] for transform, model in _branch_operators()]}
    with pytest.raises(Exception, match="out-of-fold predictions"):
        nirs4all.run([branches, {"merge": "all"}, {"model": Ridge()}], (X, y, {"train": _TRAIN_ROWS}),
                     save_artifacts=False, save_charts=False, verbose=0, workspace_path=tmp_path)
