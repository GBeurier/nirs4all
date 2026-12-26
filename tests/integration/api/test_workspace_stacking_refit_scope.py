"""Public retained stack REFIT uses ordered out-of-fold features and held-out rows."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nirs4all_core import open_workspace
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.pipeline.dagml.rt import RtError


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
            engine="dag-ml",
            workspace_path=project,
            refit=True,
            save_artifacts=True,
            save_charts=False,
            verbose=0,
        ) as result:
            val = result.predictions.filter_predictions(partition="val", load_arrays=True)
            test = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            for fold, (_, indices) in enumerate(folds.split(train_x)):
                (terminal,) = [row for row in val if row["branch_id"] is None and row["fold_id"] == str(fold)]
                assert terminal["n_features"] == len(base_models)
                terminal_ids = np.asarray(terminal["sample_indices"])
                np.testing.assert_array_equal(np.sort(terminal_ids), indices)
                np.testing.assert_array_equal(np.ravel(terminal["y_true"]), y[terminal_ids])
                error = np.ravel(terminal["y_true"]) - np.ravel(terminal["y_pred"])
                assert terminal["val_score"] == pytest.approx(np.sqrt(np.mean(error**2)), abs=1e-5)
                for column, index in enumerate(order):
                    (row,) = [row for row in val if row["fold_id"] == str(fold) and row["branch_id"] == index]
                    assert row["branch_name"] == branch_names[index]
                    assert row["n_features"] == train_x.shape[1]
                    base_ids = np.asarray(row["sample_indices"])
                    np.testing.assert_array_equal(np.sort(base_ids), indices)
                    np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[base_ids, column], atol=1e-5, rtol=1e-5)
            (terminal,) = [row for row in test if row["branch_id"] is None]
            assert terminal["n_features"] == len(base_models)
            np.testing.assert_array_equal(terminal["sample_indices"], np.arange(32, 40))
            np.testing.assert_array_equal(np.ravel(terminal["y_true"]), observed_y[32:])
            for column, index in enumerate(order):
                (base_final,) = [row for row in test if row["branch_id"] == index]
                assert base_final["branch_name"] == branch_names[index]
                np.testing.assert_array_equal(base_final["sample_indices"], np.arange(32, 40))
                np.testing.assert_allclose(np.ravel(base_final["y_pred"]), held_out[:, column], atol=1e-5, rtol=1e-5)
            producer = terminal["result_metadata"]["dagml_projection"]["producer_node"]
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
        np.testing.assert_allclose(np.ravel(terminal["y_pred"]), points, atol=1e-5, rtol=1e-5)
        with open_workspace(project) as workspace:
            (entry,) = workspace.runs()
            assert entry["model_retained"]
            (stored,) = [row for row in workspace.query_predictions(entry["run_id"]) if row["partition"] == "test" and row["fold_id"] == "final" and row["score_links"]["test"]["report"]["producer_node"] == producer]
            np.testing.assert_array_equal(stored["y_pred"], terminal["y_pred"])
        from nirs4all.workspace.store import WorkspaceStore

        with WorkspaceStore.open_readonly(project) as reader:
            restored = reader.get_prediction(terminal["id"], load_arrays=False)
            assert restored["n_features"] == len(base_models)
        with monkeypatch.context() as guard:
            for model_type in {Ridge, *(type(model) for model in base_models)}:
                guard.setattr(model_type, "fit", lambda *args, **kwargs: pytest.fail("archive replay must not fit"))
            replay = nirs4all.predict(archive, test_x, verbose=0)
        np.testing.assert_allclose(np.ravel(replay.y_pred), points, atol=1e-5, rtol=1e-5)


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
            engine="dag-ml",
            workspace_path=tmp_path / name,
            refit=False,
            save_artifacts=False,
            save_charts=False,
            verbose=0,
        ) as result:
            validation = []
            for fold, (fit, val) in enumerate(outer_folds):
                rows = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
                (row,) = [row for row in rows if row["branch_id"] is None]
                indices = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(np.sort(indices), val)
                np.testing.assert_array_equal(np.ravel(row["y_true"]), targets[indices])
                assert set(groups[fit]).isdisjoint(groups[indices])
                assert np.all(np.isfinite(row["y_pred"]))
                rmse = np.sqrt(np.mean(np.square(np.ravel(row["y_pred"]) - targets[indices])))
                assert row["val_score"] == pytest.approx(rmse, abs=1e-5)
                validation.append((indices, row["y_pred"]))
            assert not result.predictions.filter_predictions(partition="test")
            return validation[0]

    base_ids, before = execute(y, "grouped")
    changed_ids, after = execute(changed, "perturbed")
    np.testing.assert_array_equal(changed_ids, base_ids)
    np.testing.assert_array_equal(after, before)


def test_sequential_stack_without_cv_refuses_before_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(42).normal(size=(30, 4))
    y = x[:, 0] + x[:, 1]
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("stack with no held-out fold must not fit"))
    with pytest.raises(RtError, match="A MetaModel needs a splitter"):
        nirs4all.run(
            [Ridge(0.5), {"model": MetaModel(Ridge(0.1))}],
            (x, y, {"train": 24}),
            engine="dag-ml",
            workspace_path=tmp_path / "no-cv",
            save_charts=False,
            verbose=0,
        )


def test_a_stack_keeps_the_repetitions_of_a_sample_in_one_part_of_every_fold() -> None:
    x = np.random.default_rng(42).normal(size=(30, 4))
    dataset = SpectroDataset("repetitions")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(x[:, 0])
    dataset.add_metadata(np.repeat(np.arange(10), 3)[:, None], headers=["sid"])
    dataset.set_repetition("sid")
    result = nirs4all.run([KFold(3), Ridge(0.5), {"model": MetaModel(Ridge(0.1))}], dataset, verbose=0, save_charts=False)
    rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
    assert {str(row["fold_id"]) for row in rows} >= {"fold0", "fold1", "fold2", "fold0.inner.fold0", "fold0.inner.fold1"}
    for row in rows:
        held = set(map(int, row["sample_indices"]))
        assert all({3 * (index // 3) + scan for scan in range(3)} <= held for index in held)
