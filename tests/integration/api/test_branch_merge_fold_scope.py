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
            {"name": "BranchMeta", "model": MetaModel(Ridge(alpha=1.0))},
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
        engine="dag-ml",
        refit=refit,
        save_artifacts=False,
        save_charts=False,
        verbose=0,
        workspace_path=workspace,
    )
    assert isinstance(result, nirs4all.RunResult)
    return result


def _outer_rows(result: nirs4all.RunResult, sample_ids: np.ndarray) -> list[dict[str, Any]]:
    rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
    expected_ids = set(sample_ids)
    matched = [row for row in rows if set(row["sample_indices"]) == expected_ids]
    assert matched, f"No validation predictions for {sorted(expected_ids)}"
    return matched


def _aligned_predictions(row: dict[str, Any], sample_ids: np.ndarray) -> np.ndarray:
    values = np.asarray(row["y_pred"]).ravel()
    by_id = dict(zip(row["sample_indices"], values, strict=True))
    assert len(by_id) == len(values) == len(sample_ids)
    return np.asarray([by_id[sample_id] for sample_id in sample_ids])


def _native_validation_score(result: nirs4all.RunResult, row: dict[str, Any], y: np.ndarray) -> None:
    scores = result._dagml_score_set
    assert scores is not None, "Validation scores must come from DAG-ML"
    provenance = row["result_metadata"]["dagml_projection"]
    fold = provenance["score_provenance"]["val"]
    reports = [
        report for report in scores["reports"]
        if report["producer_node"] == provenance["producer_node"]
        and report["fold_id"] == fold["fold_id"]
        and report.get("variant_id") == fold.get("variant_id")
        and report["partition"] == "validation"
        and "rmse" in report["metrics"]
    ]
    assert reports
    sample_ids = np.asarray(row["sample_indices"])
    residuals = np.asarray(row["y_pred"]).ravel() - y[sample_ids].astype(np.float32)
    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    assert any(report["row_count"] == len(sample_ids) and report["metrics"]["rmse"] == pytest.approx(rmse, abs=2e-6) for report in reports)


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
            _native_validation_score(before, downstream, y)
            _native_validation_score(after, next(row for (branch, _), row in modified.items() if not branch), changed)
        finally:
            after.close()
    finally:
        before.close()


def _nested_merge_all_prediction(X: np.ndarray, y: np.ndarray, train: np.ndarray, validation: np.ndarray) -> np.ndarray:
    """Compose the requested merge independently with sklearn and an ID-keyed OOF join."""
    X = X.astype(np.float32)
    y = y.astype(np.float32).astype(float)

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
            _native_validation_score(result, downstream, y)
    finally:
        result.close()


def _inner_folds(ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition sorted wire identities round-robin, as declared by the nested plan."""
    order = np.asarray(sorted(ids, key=lambda sample_id: f"s{sample_id}"))
    return [(order[1::2], order[::2]), (order[::2], order[1::2])]


def _named_outputs(
    X: np.ndarray, y: np.ndarray, train: np.ndarray, predict: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
) -> Iterator[tuple[str | None, str, np.ndarray]]:
    """Independently fit both candidates per branch, then select within this training scope."""
    X = X.astype(np.float32)
    y = y.astype(np.float32).astype(float)
    inputs, outputs = [], []
    for label, operators in zip(_BRANCH_NAMES, _branch_operators(), strict=True):
        def candidates(fit_ids, future, splits, operators=operators):
            def base(a, b):
                return make_pipeline(*(clone(op) for op in operators)).fit(X[a], y[a]).predict(X[b]).ravel()

            oof = np.full(len(X), np.nan)
            for a, b in splits:
                oof[b] = base(a, b)
            model = Ridge(alpha=1.0).fit(oof[fit_ids, None], y[fit_ids])
            raw = base(fit_ids, future).astype(float)
            return np.column_stack((raw, model.predict(raw[:, None])))

        predicted = candidates(train, predict, folds)
        yield label, "Ridge", predicted[:, 0]
        yield label, "BranchMeta", predicted[:, 1]
        scores = []
        inner = np.full((len(X), 2), np.nan)
        for a, b in folds:
            inner[b] = candidates(a, b, _inner_folds(a))
            scores.append(np.sqrt(np.mean((inner[b] - y[b, None]) ** 2, axis=0)))
        winner = np.argmin(np.mean(scores, axis=0))
        inputs.append(inner[train, winner])
        outputs.append(predicted[:, winner])
    final = Ridge(alpha=_DOWNSTREAM_ALPHA).fit(np.column_stack(inputs), y[train])
    yield None, "Ridge", final.predict(np.column_stack(outputs))


def test_named_selection_uses_fold_local_candidates_and_refit_reselects(spectra, tmp_path, monkeypatch):
    """The second branch switches from the base model in CV to its meta model at REFIT."""
    from nirs4all.pipeline.bundle import BundleLoader

    X, y = spectra
    result = _run("named", X, y, tmp_path / "named")
    try:
        folds = list(KFold(3).split(X[:_TRAIN_ROWS]))
        final = np.arange(_TRAIN_ROWS, len(X))
        terminal_prediction = None
        for index, (a, b) in enumerate([*folds, (np.arange(_TRAIN_ROWS), final)]):
            refit = index == len(folds)
            rows = result.predictions.filter_predictions(
                partition="test" if refit else "val", fold_id="final" if refit else str(index), load_arrays=True,
            )
            assert len(rows) == 5
            for label, model, expected in _named_outputs(X, y, a, b, folds if refit else _inner_folds(a)):
                if refit and label is None:
                    terminal_prediction = expected
                row, = [r for r in rows if r["branch_name"] == label and r["model_name"] == model]
                np.testing.assert_allclose(_aligned_predictions(row, b), expected, atol=2e-6, rtol=2e-6)
        assert terminal_prediction is not None
        assert not result.best["branch_name"]
        monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected refit"))
        with BundleLoader(result.export(tmp_path / "selected.n4a")) as archive:
            actual = np.asarray(archive.predict(X[final[::-1]].astype(np.float32))).ravel()
        np.testing.assert_allclose(actual, terminal_prediction[::-1], atol=2e-6, rtol=2e-6)
    finally:
        result.close()


@pytest.mark.parametrize("profile", ["named", "all"])
def test_prediction_feature_cv_only_does_not_fit_full_training_pool(spectra, tmp_path, monkeypatch, profile):
    X, y = spectra
    fit = Ridge.fit

    def guarded_fit(model, x, target, **kwargs):
        assert len(target) < _TRAIN_ROWS
        return fit(model, x, target, **kwargs)

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    monkeypatch.setattr(Ridge, "fit", guarded_fit)
    result = _run(profile, X, y, tmp_path, refit=False)
    try:
        assert result._dagml_score_set
        assert not result._dagml_refit_artifacts
        assert not result.predictions.filter_predictions(fold_id="final")
        assert result.cv_best["model_name"] == "Ridge"
        assert not result.cv_best["branch_name"]
    finally:
        result.close()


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
        (row,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    columns = np.hstack([X ** 2, StandardScaler().fit(X[:_TRAIN_ROWS]).transform(X)][::1 if in_place_first else -1])
    expected = Ridge().fit(columns[:_TRAIN_ROWS], y[:_TRAIN_ROWS]).predict(columns[_TRAIN_ROWS:])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-4)


def test_merge_of_predictions_needs_a_splitter(spectra, tmp_path):
    """Without folds, the last model could only learn from predictions of rows that the branch models know."""
    X, y = spectra
    branches = {"branch": [[transform, {"model": model}] for transform, model in _branch_operators()]}
    with pytest.raises(Exception, match="out-of-fold predictions"):
        nirs4all.run([branches, {"merge": "all"}, {"model": Ridge()}], (X, y, {"train": _TRAIN_ROWS}), engine="dag-ml",
                     save_artifacts=False, save_charts=False, verbose=0, workspace_path=tmp_path)
