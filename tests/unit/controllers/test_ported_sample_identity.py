"""Sample identity through exclusion, branches and prediction merges.

Replaces the 1.10.0 checks that ran the retired controller engine. Expected
values come from scikit-learn estimators fitted here on explicit row lists.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.filters import MetadataFilter

N_TRAIN = 36
TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}


def _spectra(n_targets: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(37)
    x = rng.normal(size=(N_TRAIN + 6, 7)).astype(np.float32)
    y = x[:, :n_targets] * 2 - x[:, 3:4] + 0.2 * rng.normal(size=(len(x), n_targets)) + 5 * np.arange(n_targets)
    return x, y[:, 0] if n_targets == 1 else y


def _dataset(x: np.ndarray, y: np.ndarray) -> SpectroDataset:
    dataset = SpectroDataset("lot")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    batch = np.full(len(x), "ok", dtype=object)
    batch[[0, 17]] = "bad"
    dataset.add_metadata(batch[:, None], headers=["batch"])
    return dataset


def _run(pipeline: list, dataset: SpectroDataset, workspace: Path, **options):
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0, **options,
    )


def _rows(result, **filters) -> list[dict]:
    return result.predictions.filter_predictions(load_arrays=True, **filters)


def test_excluded_samples_never_reach_a_fit_or_a_score(tmp_path: Path) -> None:
    x, y = _spectra()
    y = y.copy()
    y[[0, 17]] = 1000.0  # The two excluded rows would change every fit that saw them.
    kept = np.setdiff1d(np.arange(N_TRAIN), [0, 17])
    pipeline = [{"exclude": MetadataFilter("batch", values_to_exclude=["bad"])}, KFold(3), Ridge()]
    with _run(pipeline, _dataset(x, y), tmp_path, save_artifacts=False) as result:
        for row in _rows(result):
            ids = np.asarray(row["sample_indices"])
            assert not set(ids) & {0, 17}
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[ids])
        for fold, (fit, held) in enumerate(KFold(3).split(kept)):
            (row,) = _rows(result, partition="val", fold_id=f"fold{fold}")
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), kept[held])
            expected = Ridge().fit(x[kept[fit]], y[kept[fit]]).predict(x[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, **TOLERANCE)
        (final,) = _rows(result, partition="test", fold_id="final")
        expected = Ridge().fit(x[kept], y[kept]).predict(x[N_TRAIN:])
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, **TOLERANCE)


@pytest.mark.parametrize("n_targets", [2, 5])
def test_merged_multi_target_predictions_keep_every_target(tmp_path: Path, n_targets: int) -> None:
    """1.10.0 refused this merge because it would have flattened the targets.

    The current engine stacks one column per base model and target. The meta
    model must be fitted on out-of-fold columns in that order.
    """
    x, y = _spectra(n_targets)
    folds = list(KFold(3).split(x[:N_TRAIN]))
    alphas = (1.0, 20.0)
    oof = np.empty((N_TRAIN, len(alphas) * n_targets))
    held_out = np.empty((len(x) - N_TRAIN, oof.shape[1]))
    for index, alpha in enumerate(alphas):
        columns = slice(index * n_targets, (index + 1) * n_targets)
        for fit, held in folds:
            oof[held, columns] = Ridge(alpha).fit(x[fit], y[fit]).predict(x[held])
        held_out[:, columns] = Ridge(alpha).fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:])
    expected = Ridge(alpha=0.1).fit(oof, y[:N_TRAIN]).predict(held_out)

    pipeline = [KFold(3), {"branch": [[Ridge(alpha)] for alpha in alphas]}, {"merge": "predictions"}, Ridge(alpha=0.1)]
    with _run(pipeline, _dataset(x, y), tmp_path / "workspace") as result:
        (final,) = _rows(result, partition="test", fold_id="final")
        assert final["n_features"] == oof.shape[1]
        np.testing.assert_array_equal(final["y_true"], y[N_TRAIN:])
        np.testing.assert_allclose(final["y_pred"], expected, **TOLERANCE)
        for fold, (_, held) in enumerate(folds):
            (row,) = _rows(result, partition="val", fold_id=f"fold{fold}")
            np.testing.assert_array_equal(np.sort(row["sample_indices"]), held)
            np.testing.assert_array_equal(row["y_true"], y[row["sample_indices"]])
        archive = result.export(tmp_path / "stack.n4a")
    replay = nirs4all.predict(archive, x[N_TRAIN:][::-1], verbose=0)
    np.testing.assert_allclose(replay.y_pred, expected[::-1], **TOLERANCE)


_SELECTIVE = [
    ([SelectKBest(f_regression, k=3), StandardScaler()], Ridge(alpha=1.0)),
    ([SelectKBest(f_regression, k=4), MinMaxScaler()], Ridge(alpha=2.0)),
    ([SelectKBest(f_regression, k=5), PCA(2)], Ridge(alpha=3.0)),
]
_SUBSTEPS = [
    ([{"concat_transform": [StandardScaler(), PCA(2)]}, PCA(3)], Ridge(alpha=1.0)),
    ([MinMaxScaler(), {"concat_transform": [StandardScaler(), PCA(2)]}], Ridge(alpha=2.0)),
    ([StandardScaler()], Ridge(alpha=3.0)),
]


def _estimator(steps: list, model: Ridge):
    """Build the same branch in scikit-learn, with a FeatureUnion for concat_transform."""
    stages = [
        FeatureUnion([(str(i), clone(op)) for i, op in enumerate(step["concat_transform"])]) if isinstance(step, dict) else clone(step)
        for step in steps
    ]
    return make_pipeline(StandardScaler(), *stages, clone(model))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("definitions", [_SELECTIVE, _SUBSTEPS], ids=["supervised_selection", "concat_substeps"])
def test_each_branch_fits_its_own_steps_inside_each_fold(tmp_path: Path, definitions: list, parallel: bool) -> None:
    x, y = _spectra()
    splitter = KFold(2, shuffle=True, random_state=17)
    folds = list(splitter.split(x[:N_TRAIN]))
    branches = [[*(clone(step) if not isinstance(step, dict) else step for step in steps), clone(model)] for steps, model in definitions]
    pipeline = [StandardScaler(), splitter, {"branch": branches, "parallel": parallel, "n_jobs": 2 if parallel else 1}]
    with _run(pipeline, _dataset(x, y), tmp_path / "workspace") as result:
        for branch, (steps, model) in enumerate(definitions):
            test_folds = []
            for fold, (fit, held) in enumerate(folds):
                fitted = _estimator(steps, model).fit(x[fit], y[fit])
                test_folds.append(fitted.predict(x[N_TRAIN:]))
                (row,) = _rows(result, partition="val", fold_id=f"fold{fold}", branch_id=branch)
                ids = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(np.sort(ids), held)
                np.testing.assert_allclose(np.ravel(row["y_pred"]), fitted.predict(x[ids]), **TOLERANCE)
                (row,) = _rows(result, partition="test", fold_id=f"fold{fold}", branch_id=branch)
                np.testing.assert_allclose(np.ravel(row["y_pred"]), test_folds[-1], **TOLERANCE)
            (average,) = _rows(result, partition="test", fold_id="avg", branch_id=branch)
            np.testing.assert_allclose(np.ravel(average["y_pred"]), np.mean(test_folds, axis=0), **TOLERANCE)

            expected = _estimator(steps, model).fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:])
            (final,) = _rows(result, partition="test", fold_id="final", branch_id=branch)
            np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, **TOLERANCE)
            archive = result.export(tmp_path / f"branch-{branch}.n4a", chain_id=final["chain_id"])
            replay = nirs4all.predict(archive, x[N_TRAIN:], verbose=0)
            np.testing.assert_allclose(np.ravel(replay.y_pred), expected, **TOLERANCE)


def test_prediction_does_not_need_the_fold_file_used_for_training(tmp_path: Path) -> None:
    x, y = _spectra()
    # Uneven folds that no default splitter would produce.
    held = [list(range(0, 5)), list(range(5, 20)), list(range(20, N_TRAIN))]
    folds = [{"train": [i for i in range(N_TRAIN) if i not in part], "val": part} for part in held]
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps(folds), encoding="utf-8")
    project = tmp_path / "workspace"
    with _run([{"split": str(fold_file)}, Ridge()], _dataset(x, y), project) as result:
        for fold, rows in enumerate(folds):
            (row,) = _rows(result, partition="val", fold_id=f"fold{fold}")
            ids = np.asarray(row["sample_indices"])
            assert sorted(ids) == rows["val"]
            np.testing.assert_allclose(np.ravel(row["y_pred"]), Ridge().fit(x[rows["train"]], y[rows["train"]]).predict(x[ids]), **TOLERANCE)
        best = result.best
    fold_file.unlink()
    replay = nirs4all.predict(best, x[N_TRAIN:], workspace_path=project, trust_host_state=True, verbose=0)
    np.testing.assert_allclose(np.ravel(replay.y_pred), Ridge().fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:]), **TOLERANCE)
