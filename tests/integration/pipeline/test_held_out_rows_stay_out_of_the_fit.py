"""What no fit may see does not change it, for each shape of recipe. No reference value is needed.

One run has other test rows: X * 1000 and other targets. No row of a fold, no
validation score and no choice of a variant changes. The other run has other
values in half of the validation rows of one fold, other test targets, and the
test rows in another order. The model of this fold gives the same predictions
for its training rows, for the other validation rows and for each test row.

Two more tests change rows that are foreign to a result: those of another
dataset of the same run, and the rows predicted together with a new one.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, PredefinedSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel

N_TRAIN, N_ROWS, WIDTH = 54, 72, 14
CV = KFold(3, shuffle=True, random_state=42)
BLOCKS = PredefinedSplit(np.repeat([0, 1, 2], 18))
LINEAR, NEAR = {"model": Ridge(alpha=0.01)}, {"model": KNeighborsRegressor(3)}
TREE = {"model": DecisionTreeRegressor(max_depth=4, random_state=3)}
SCALED_Y, STACK, JOIN = {"y_processing": StandardScaler()}, {"merge": "predictions"}, {"merge": "concat"}
BASES = {"branch": [[LINEAR], [NEAR]]}


def _best(count: int = 4) -> SelectKBest:
    return SelectKBest(f_regression, k=count)


def _pca(components: int = 3) -> PCA:
    return PCA(components, random_state=0)


def _tuned(**options: Any) -> dict[str, Any]:
    return {"model": Ridge(), "finetune_params": {"n_trials": 3, "sampler": "random", "seed": 1, "model_params": {"alpha": ("float_log", 1e-3, 1e4)}} | options}


def _noise(**options: Any) -> dict[str, Any]:
    return {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "random_state": 42, **({"count": 1} | options)}}


def _outliers(threshold: float = 1.5) -> dict[str, Any]:
    return {"exclude": roles.YOutlierFilter(method="zscore", threshold=threshold)}


def _by_site(*steps: Any) -> dict[str, Any]:
    return {"branch": {"by_metadata": "site", "steps": list(steps)}}


def _residual() -> dict[str, Any]:
    return {"model": ResidualModel(base=PLSRegression(2), learner=KNeighborsRegressor(3))}


SHAPES: dict[str, tuple[Callable[[], list[Any]], dict[str, Any]]] = {
    "selection_and_scaled_y": (lambda: [CV, _best(), SCALED_Y, NEAR], {}),
    "declared_folds": (lambda: [BLOCKS, StandardScaler(), NEAR], {}),
    "sweep": (lambda: [CV, {"_or_": [_pca(1), _pca(5), _best()]}, NEAR], {}),
    "tuned": (lambda: [CV, _best(), {"model": Ridge(), "finetune_params": {"n_trials": 3, "sampler": "grid", "model_params": {"alpha": [1e4, 1.0, 0.01]}}}], {}),
    "mean_of_branches": (lambda: [CV, {"branch": [[_best(), LINEAR], [_pca(), NEAR]]}, {"merge": "mean"}], {}),
    "merged_features": (lambda: [CV, {"branch": [[_best()], [_pca()]]}, {"merge": "features"}, NEAR], {}),
    "stack": (lambda: [CV, _best(8), {"branch": [[_best(), LINEAR], [SCALED_Y, NEAR]]}, STACK, TREE], {}),
    "meta_model": (lambda: [CV, LINEAR, NEAR, {"model": MetaModel(Ridge(alpha=0.5))}], {}),
    "residual": (lambda: [CV, SCALED_Y, _residual()], {}),
    "excluded_targets": (lambda: [CV, _outliers(), NEAR], {}),
    "residual_after_branches": (lambda: [CV, BASES, STACK, {"model": ResidualModel(base=PLSRegression(1), learner=KNeighborsRegressor(3))}], {}),
    "excluded_spectra": (lambda: [CV, _pca(), {"exclude": roles.XOutlierFilter(method="mahalanobis", threshold=3.0, seed=0)}, NEAR], {}),
    "augmented": (lambda: [_noise(), CV, StandardScaler(), NEAR], {}),
    "balanced_sites": (lambda: [CV, _noise(balance="site", ref_percentage=1.0, count=None), NEAR], {"site": True}),
    "models_by_site": (lambda: [CV, _by_site(StandardScaler(), NEAR), JOIN], {"site": True}),
    "filter_branches": (lambda: [CV, {"branch": {"by_filter": roles.SpectralQualityFilter(max_value=2.75), "steps": {"passing": [StandardScaler()], "failing": [MinMaxScaler()]}}}, JOIN, NEAR], {}),
    "sources": (lambda: [CV, {"branch": {"by_source": True, "steps": [_best(3)]}}, {"merge": {"sources": "concat"}}, NEAR], {"sources": True}),
    "grouped_scans": (lambda: [GroupKFold(3), _best(), NEAR], {"scans": True}),
    "methods_steps": (lambda: [CV, roles.SNV(), roles.OSC(), {"model": roles.PLSRegression(n_components=3)}], {}),
    "tuned_on_grouped_scans": (lambda: [GroupKFold(3), _best(), _tuned(eval_mode="mean")], {"scans": True}),
    "tuned_by_methods": (lambda: [CV, _tuned(engine="n4m", approach="individual")], {}),
    "tuned_after_two_filters": (lambda: [CV, {"exclude": [_outliers()["exclude"], roles.XOutlierFilter(method="mahalanobis", threshold=5.0, seed=0)], "mode": "any"}, _tuned(sampler="tpe")], {}),
    "sources_by_group": (lambda: [{"split": GroupKFold(3), "group_by": "site"}, {"branch": {"by_source": True, "steps": [StandardScaler(), _best(3)]}}, {"merge": {"sources": "concat"}}, NEAR], {"sources": True, "site": True}),
    "balanced_classes": (lambda: [BLOCKS, _noise(balance="y", ref_percentage=1.0, count=None), {"model": KNeighborsClassifier(1)}], {"classes": True}),
    "class_stack": (lambda: [BLOCKS, {"branch": [[{"model": LogisticRegression(max_iter=500)}], [{"model": KNeighborsClassifier(1)}]]}, STACK, {"model": GaussianNB()}], {"classes": True}),
}


def _cohort(classes: bool = False, scans: bool = False, **_: Any) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    axis, parts = np.linspace(0, 1, 23), rng.normal(size=(N_ROWS, 5))
    peaks = np.array([np.exp(-(((axis - centre) / 0.12) ** 2)) for centre in (0.1, 0.3, 0.5, 0.7, 0.9)])
    X = 2 + 0.6 * axis + 0.25 * parts @ peaks + 0.02 * rng.normal(size=(N_ROWS, 23))
    y = 10 + 3 * parts[:, 0] - 2 * parts[:, 1] + 2 * parts[:, 2] * parts[:, 3] + parts[:, 4] + 0.2 * rng.normal(size=N_ROWS)
    if scans:
        y = np.repeat(y.reshape(-1, 3).mean(axis=1), 3)
    return X, np.digitize(y, np.quantile(y, [0.33, 0.66])) if classes else y


def _other(y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    changed = y.copy()
    changed[rows] = (y[rows] + 1) % 3 if y.dtype.kind == "i" else 3 * y[rows] + 500
    return changed


def _dataset(X: np.ndarray, y: np.ndarray, order: np.ndarray, sources: bool = False, site: bool = False, scans: bool = False, **_: Any) -> SpectroDataset:
    data = SpectroDataset("cohort")
    sites = np.array(["C", "A", "B", "A"])[np.random.default_rng(3).permutation(N_ROWS) % 4]
    for partition, rows in (("train", order[:N_TRAIN]), ("test", order[N_TRAIN:])):
        data.add_samples([X[rows][:, :WIDTH], X[rows][:, WIDTH:]] if sources else X[rows], {"partition": partition})
        data.add_targets(y[rows])
        if site or scans:
            data.add_metadata((sites if site else np.array([f"p{row // 3:02d}" for row in range(N_ROWS)]))[rows].reshape(-1, 1).astype(object), headers=["site" if site else "specimen"])
    if scans:
        data.set_repetition("specimen")
    return data


def _rows(shape: str, folder: Any, X: np.ndarray, y: np.ndarray, order: np.ndarray) -> dict[tuple[Any, ...], tuple[Any, dict[int, Any]]]:
    """Each stored row of the run: its validation score, and its prediction for each row of the cohort."""
    steps, options = SHAPES[shape]
    with nirs4all.run(steps(), _dataset(X, y, order, **options), workspace_path=folder, save_charts=False, verbose=0, random_state=0) as result:
        found = {}
        for row in result.predictions.filter_predictions(load_arrays=True):
            predicted = np.asarray(row["y_pred"], dtype=float)
            # A synthetic row has a number after those of the cohort.
            samples = np.array([order[index] if index < N_ROWS else index for index in row["sample_indices"]], dtype=int)
            key = (row["model_name"], row["branch_name"], row["fold_id"], row["partition"], row["config_name"])
            found[key] = (row["val_score"], dict(zip(samples.tolist(), predicted.reshape(len(predicted), -1), strict=True)))
        found["best"] = (result.best["val_score"], {})
        return found


@pytest.mark.parametrize("shape", SHAPES)
def test_held_out_rows_do_not_change_a_fit(tmp_path, shape):
    X, y = _cohort(**SHAPES[shape][1])
    order, test = np.arange(N_ROWS), np.arange(N_TRAIN, N_ROWS)
    base = _rows(shape, tmp_path / "base", X, y, order)

    extreme = X.copy()
    extreme[test] *= 1000
    other = _rows(shape, tmp_path / "test", extreme, _other(y, test), order)
    assert other.keys() == base.keys()
    for key, (score, predicted) in base.items():
        assert other[key][0] == pytest.approx(score, abs=1e-6), key
        if "test" not in key:
            assert other[key][1].keys() == predicted.keys(), key
            for row, value in predicted.items():
                np.testing.assert_allclose(other[key][1][row], value, atol=1e-5, err_msg=f"{key} row {row}")

    validation = next(sorted(predicted) for key, (_, predicted) in base.items() if key[2:4] == ("0", "val") and predicted)
    half = np.array(validation[:9])
    changed = X.copy()
    changed[half] = 3 * X[half] + np.sin(np.arange(23))
    moved = np.concatenate([order[:N_TRAIN], np.random.default_rng(5).permutation(test)])
    other = _rows(shape, tmp_path / "fold", changed, _other(_other(y, half), test), moved)
    compared = 0
    for key in base.keys() & other.keys():
        if key[2] != "0":
            continue
        assert other[key][1].keys() == base[key][1].keys(), key
        for row in set(base[key][1]) - set(half.tolist()):
            np.testing.assert_allclose(other[key][1][row], base[key][1][row], atol=1e-5, err_msg=f"{key} row {row}")
            compared += 1
    assert compared >= 9


@pytest.mark.parametrize("shape", ["tuned", "stack"])
def test_another_dataset_of_the_run_does_not_change_a_result(tmp_path, shape):
    X, y = _cohort()
    rows, found = np.arange(N_ROWS), []
    for number, (spectra, targets) in enumerate(((X[:, ::-1], 2 * y), (1000 * X, 500 - 3 * y))):
        datasets = [_dataset(X, y, rows), _dataset(spectra, targets, rows)]
        datasets[0].name, datasets[1].name = "own", "foreign"
        with nirs4all.run(SHAPES[shape][0](), datasets, workspace_path=tmp_path / str(number), save_charts=False, verbose=0, random_state=0) as result:
            found.append({(row["fold_id"], row["partition"], str(row["best_params"])): [row["val_score"], *np.ravel(row["y_pred"])]
                          for row in result.predictions.filter_predictions(dataset_name="own", load_arrays=True)})
    own, other = found
    assert len(own) >= 6
    assert own.keys() == other.keys()
    for key, values in own.items():
        np.testing.assert_allclose(other[key], values, atol=1e-5, err_msg=str(key))


@pytest.mark.parametrize("shape", ["selection_and_scaled_y", "stack"])
def test_rows_predicted_together_do_not_change_each_other(tmp_path, shape):
    X, y = _cohort()
    steps = [CV, SCALED_Y, _pca(5), NEAR] if shape == "selection_and_scaled_y" else [CV, BASES, STACK, LINEAR]
    data = _dataset(X, np.column_stack([y, 100 - 20 * X[:, 4] + X[:, 9]]), np.arange(N_ROWS))
    new, extreme = X[N_TRAIN:], np.vstack([X[N_TRAIN:N_TRAIN + 1], 1000 * X[N_TRAIN + 1:]])
    archive, again = tmp_path / "model.n4a", tmp_path / "again.n4a"
    with nirs4all.run(steps, data, workspace_path=tmp_path / "run", save_charts=False, verbose=0, random_state=0) as result:
        result.export(archive)
    with nirs4all.retrain(archive, data, verbose=0) as result:
        result.export(again)
    for source in (archive, again):
        together = np.asarray(nirs4all.predict(source, new, verbose=0).y_pred)
        assert together.shape == (len(new), 2)
        for spectra, rows in ((extreme, [0]), (new[:1], [0]), (new[::-1], range(len(new))[::-1])):
            predicted = np.asarray(nirs4all.predict(source, spectra, verbose=0).y_pred)
            np.testing.assert_allclose(predicted[:len(rows)], together[list(rows)], atol=1e-5)
