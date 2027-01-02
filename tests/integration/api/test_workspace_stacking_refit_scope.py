"""Public retained stack REFIT uses ordered out-of-fold features and held-out rows."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import open_workspace
from nirs4all.data import SpectroDataset
from nirs4all.operators.models import MetaModel
from tests._core_reads import lines


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_retained_stack_uses_ordered_oof_for_refit_and_never_uses_test_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    heterogeneous: bool,
) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    x[32:] += 8
    y = (x @ np.arange(1.0, 7.0) + rng.normal(scale=0.05, size=len(x))).astype(np.float32)
    train_x, test_x = x[:32], x[32:]
    train_y, test_y = y[:32], y[32:]
    folds = KFold(3, shuffle=True, random_state=42)
    base_models = [PLSRegression(n_components=3), RandomForestRegressor(n_estimators=5, random_state=42), KNeighborsRegressor(n_neighbors=3)] if heterogeneous else [Ridge(alpha=0.5), Ridge(alpha=2.0)]
    branch_names = ("late-first", "early-second", "middle-third")[: len(base_models)]
    order = list(range(len(base_models)))
    steps = [
        StandardScaler(),
        folds,
        {"branch": {name: [StandardScaler(), clone(model)] for name, model in zip(branch_names, base_models, strict=True)}},
        {"merge": "predictions"},
        Ridge(alpha=0.1),
    ]
    oof = np.empty((len(train_y), len(order)), dtype=np.float64)
    held_out = np.empty((len(test_y), len(order)), dtype=np.float64)
    for column, index in enumerate(order):
        base = make_pipeline(StandardScaler(), StandardScaler(), clone(base_models[index]))
        for fit, val in folds.split(train_x):
            oof[val, column] = base.fit(train_x[fit], train_y[fit]).predict(train_x[val]).ravel()
        held_out[:, column] = base.fit(train_x, train_y).predict(test_x).ravel()
    expected = Ridge(alpha=0.1).fit(oof, train_y)
    ridge_fit = Ridge.fit
    meta_fits = []

    def observe_fit(model, values, targets, *args, **kwargs):
        fitted = ridge_fit(model, values, targets, *args, **kwargs)
        if model.alpha == 0.1:
            meta_fits.append((np.asarray(values).copy(), np.asarray(targets).ravel().copy(), fitted.coef_.copy()))
        return fitted

    monkeypatch.setattr(Ridge, "fit", observe_fit)
    for shift in (0.0, 10_000.0):
        observed_y = y.copy()
        observed_y[32:] += shift
        project = tmp_path / f"stack-{shift:g}"
        meta_fits.clear()
        with nirs4all.run(
            steps,
            (x, observed_y, {"train": 32}),
            workspace_path=project,
            refit=True,
            save_artifacts=True,
            save_charts=False,
            verbose=0,
        ) as result:
            val = lines(result, partition="cv")
            test = lines(result, partition="test", fold="refit")
            for fold, (_, indices) in enumerate(folds.split(train_x)):
                (terminal,) = [row for row in val if row["branch"] is None and row["fold"] == f"fold{fold}"]
                assert terminal["model"].n_features == len(base_models)
                terminal_ids = np.asarray(terminal["positions"])
                np.testing.assert_array_equal(np.sort(terminal_ids), indices)
                np.testing.assert_array_equal(np.ravel(terminal["measured"]), y[terminal_ids])
                error = np.ravel(terminal["measured"]) - np.ravel(terminal["predicted"])
                assert terminal["score"] == pytest.approx(np.sqrt(np.mean(error**2)), abs=1e-5)
                for column, index in enumerate(order):
                    (row,) = [row for row in val if row["fold"] == f"fold{fold}" and row["branch"] == branch_names[index]]
                    assert row["model"].n_features == train_x.shape[1]
                    base_ids = np.asarray(row["positions"])
                    np.testing.assert_array_equal(np.sort(base_ids), indices)
                    np.testing.assert_allclose(np.ravel(row["predicted"]), oof[base_ids, column], atol=1e-5, rtol=1e-5)
            (terminal,) = [row for row in test if row["branch"] is None]
            assert terminal["model"].n_features == len(base_models)
            np.testing.assert_array_equal(terminal["positions"], np.arange(32, 40))
            np.testing.assert_array_equal(np.ravel(terminal["measured"]), observed_y[32:])
            for column, index in enumerate(order):
                (base_final,) = [row for row in test if row["branch"] == branch_names[index]]
                np.testing.assert_array_equal(base_final["positions"], np.arange(32, 40))
                np.testing.assert_allclose(np.ravel(base_final["predicted"]), held_out[:, column], atol=1e-5, rtol=1e-5)
            archive = result.export(tmp_path / f"stack-{shift:g}.n4a")
        cv_fits = [fit for fit in meta_fits if len(fit[1]) != len(train_y)]
        assert len(cv_fits) == 3
        assert {matrix.shape[1] for matrix, _, _ in cv_fits} == {len(order)}
        (refit,) = [fit for fit in meta_fits if len(fit[1]) == len(train_y)]
        assert len(np.unique(train_y)) == len(train_y)
        order_by_target = np.argsort(train_y)
        fitted_ids = order_by_target[np.searchsorted(train_y, refit[1], sorter=order_by_target)]
        np.testing.assert_array_equal(np.sort(fitted_ids), np.arange(len(train_y)))
        np.testing.assert_array_equal(refit[1], train_y[fitted_ids])
        np.testing.assert_allclose(refit[0], oof[fitted_ids], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(refit[2], expected.coef_, atol=1e-5, rtol=1e-5)
        points = expected.predict(held_out)
        np.testing.assert_allclose(np.ravel(terminal["predicted"]), points, atol=1e-5, rtol=1e-5)
        with open_workspace(project) as workspace:
            assert workspace.results().best.refitted
            (stored,) = [row for row in lines(workspace.results(), partition="test", fold="refit") if row["branch"] is None]
            assert stored["model"].n_features == len(base_models)
            np.testing.assert_array_equal(stored["predicted"], terminal["predicted"])

        with monkeypatch.context() as guard:
            for model_type in {Ridge, *(type(model) for model in base_models)}:
                guard.setattr(model_type, "fit", lambda *args, **kwargs: pytest.fail("archive replay must not fit"))
            replay = nirs4all.predict(archive, test_x)
        np.testing.assert_allclose(np.ravel(replay.predicted), points, atol=1e-5, rtol=1e-5)


def test_a_stack_without_test_rows_is_stored_with_its_validation_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x, new = rng.normal(size=(48, 6)), rng.normal(size=(5, 6))
    y = x @ np.arange(1.0, 7.0) + rng.normal(size=48)
    folds = list(KFold(3).split(x))
    bases = [PLSRegression(2, scale=False), Ridge(100)]
    recipe = [KFold(3), {"branch": [[base] for base in bases]}, {"merge": "predictions"}, {"model": Ridge(2), "name": "last"}]
    result = nirs4all.run(recipe, (x, y), workspace_path=tmp_path / "ws", verbose=0, save_charts=False)

    held = np.empty((48, 2))
    for fit, out in folds:
        held[out] = np.c_[tuple(np.ravel(clone(base).fit(x[fit], y[fit]).predict(x[out])) for base in bases)]
    last = Ridge(2).fit(held, y)
    expected = last.predict(np.c_[tuple(np.ravel(clone(base).fit(x, y).predict(new)) for base in bases)])
    with open_workspace(tmp_path / "ws") as workspace:
        every = lines(workspace.results(), partition="cv")
        rows = lines(workspace.results(), name="last")
        file = workspace.results().export(tmp_path / "stored.n4a")
    for path in (file, result.export(tmp_path / "live.n4a")):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(path, new).predicted), expected, rtol=1e-9)
    assert not [row for row in rows if row["partition"] == "test"]
    assert np.isnan(result.best.score("test.rmse"))
    assert {row["fold"] for row in rows if row["partition"] == "cv"} >= {"fold0", "fold1", "fold2", "folds"}
    for column, name in enumerate(("PLSRegression", "Ridge")):  # What the last model learned from.
        for index, (_, out) in enumerate(folds):
            (row,) = [row for row in every if row["name"] == name and row["fold"] == f"fold{index}"]
            np.testing.assert_allclose(np.ravel(row["predicted"]), held[row["positions"], column], rtol=1e-9)
            assert sorted(row["positions"]) == out.tolist()


def test_grouped_single_base_stack_keeps_repeated_specimens_together(tmp_path: Path) -> None:
    rng = np.random.default_rng(216)
    spectra = rng.normal(size=(24, 4)).astype(np.float32)
    y = (2 * spectra[:, 0] + spectra[:, 1] + 0.1 * rng.normal(size=len(spectra))).astype(np.float32)
    groups = np.tile([f"batch-{i}" for i in range(8)], 3)
    folds = GroupKFold(2)
    outer_folds = list(folds.split(spectra, y, groups))
    changed = y.copy()
    changed[outer_folds[0][1]] += 10_000

    def execute(targets: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        dataset = SpectroDataset("repeated-specimens")
        dataset.set_task_type("regression", forced=True)
        dataset.add_samples(spectra, {"partition": "train"})
        dataset.add_targets(targets)
        dataset.add_metadata(pd.DataFrame({"batch": groups}))
        with nirs4all.run(
            [{"split": folds, "group_by": "batch"}, PLSRegression(n_components=2), {"model": MetaModel(Ridge(alpha=0.4))}],
            dataset,
            workspace_path=tmp_path / name,
            refit=False,
            save_artifacts=False,
            save_charts=False,
            verbose=0,
        ) as result:
            validation = []
            for fold, (fit, val) in enumerate(outer_folds):
                rows = lines(result, partition="cv", fold=f"fold{fold}")
                (row,) = [row for row in rows if row["name"].startswith("MetaModel")]
                indices = np.asarray(row["positions"])
                np.testing.assert_array_equal(np.sort(indices), val)
                np.testing.assert_array_equal(np.ravel(row["measured"]), targets[indices])
                assert set(groups[fit]).isdisjoint(groups[indices])
                assert np.all(np.isfinite(row["predicted"]))
                rmse = np.sqrt(np.mean(np.square(np.ravel(row["predicted"]) - targets[indices])))
                assert row["score"] == pytest.approx(rmse, abs=1e-5)
                validation.append((indices, row["predicted"]))
            assert not lines(result, partition="test")
            return validation[0]

    base_ids, before = execute(y, "grouped")
    changed_ids, after = execute(changed, "perturbed")
    np.testing.assert_array_equal(changed_ids, base_ids)
    np.testing.assert_array_equal(after, before)


def test_a_stack_keeps_the_repetitions_of_a_sample_in_one_part_of_every_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(42).normal(size=(30, 4))
    dataset = SpectroDataset("repetitions")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(x[:, 0])
    dataset.add_metadata(np.repeat(np.arange(10), 3)[:, None], headers=["sid"])
    dataset.set_repetition("sid")
    fit, learned = Ridge.fit, []

    def noted(model: Ridge, X: np.ndarray, y: np.ndarray, *args: Any, **kwargs: Any) -> Ridge:
        if model.alpha == 0.5:
            learned.append({int(np.flatnonzero((x == row).all(axis=1)).item()) for row in X})
        return fit(model, X, y, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", noted)
    result = nirs4all.run([KFold(3), Ridge(0.5), {"model": MetaModel(Ridge(0.1))}], dataset, verbose=0, save_charts=False)
    held = [set(row["positions"]) for row in lines(result.models.score_on("scan"), partition="cv", name="Ridge") if row["fold"] in ("fold0", "fold1", "fold2")]
    assert len(held) == 3 and any(len(rows) < 18 for rows in learned)  # A fold learns 18 rows or more, and an inner fold fewer.
    for rows in [*held, *learned]:
        assert all({3 * (index // 3) + scan for scan in range(3)} <= rows for index in rows)
