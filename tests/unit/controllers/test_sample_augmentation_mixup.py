"""Supervised n4m Mixup/LocalMixup in ``sample_augmentation``.

One owner call mixes the spectra and targets of the training rows. Each
generated row keeps its primary parent as origin and records its second
parent, primary weight and mixed target; it joins a selection only with both
parents. Unsupported shapes are refused before the dataset changes.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps.step_runner import StepRunner

roles = pytest.importorskip("n4m.roles")

pytestmark = pytest.mark.methods

TRAIN, TEST = {"partition": "train"}, {"partition": "test"}
BATCH = {"count": 1, "selection": "all", "variation_scope": "batch"}
FACTORIES = {"global": lambda **kw: roles.Mixup(alpha=0.65, **kw), "local": lambda **kw: roles.LocalMixup(alpha=0.65, k_neighbors=2, **kw)}


def _dataset(n_train=12, n_test=5, y=None):
    rng = np.random.default_rng(128870)
    X = rng.normal(size=(n_train + n_test, 7))
    targets = (X[:, 0] + rng.normal(size=len(X))) / 3 if y is None else y
    dataset = SpectroDataset("mixup")
    dataset.add_samples(X[:n_train], TRAIN)
    dataset.add_samples(X[n_train:], TEST)
    dataset.add_targets(targets)
    return dataset


def _augment(dataset, step, context=None):
    runner = StepRunner(verbose=0)
    runner.execute({"sample_augmentation": step}, dataset, context or ExecutionContext(), RuntimeContext(step_runner=runner))


def _unchanged(dataset, before):
    np.testing.assert_array_equal(dataset.x({}), before.x({}))
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset._indexer.df.equals(before._indexer.df)
    assert not dataset._indexer.has_mixtures


@pytest.mark.parametrize("kind", ["global", "local"])
def test_mixup_rows_keep_owner_parents_weights_and_mixed_targets(kind):
    dataset = _dataset()
    dataset._indexer.mark_excluded([3], reason="outlier")
    base_ids = dataset._indexer.x_indices(TRAIN, include_augmented=False)
    base_x, base_y = dataset.x(TRAIN, include_augmented=False), dataset.y(TRAIN, include_augmented=False)
    held_out = (dataset.x(TEST).copy(), dataset.y(TEST).copy(), dataset._indexer.x_indices(TEST).copy())

    _augment(dataset, {"transformers": [FACTORIES[kind](seed=7)], **BATCH})

    owner = FACTORIES[kind](seed=7, return_lineage=True).run(base_x.astype(np.float64), base_y.astype(np.float64))
    rows = dataset._indexer.x_indices(TRAIN)
    generated = rows[len(base_ids):]
    np.testing.assert_array_equal(rows[: len(base_ids)], base_ids)
    np.testing.assert_array_equal(generated, np.arange(17, 17 + len(base_ids)))
    lineage = dataset.mixture_lineage(rows.tolist())
    assert lineage[: len(base_ids)] == [None] * len(base_ids)
    assert [entry[0] for entry in lineage[len(base_ids):]] == base_ids.tolist()
    assert [entry[1] for entry in lineage[len(base_ids):]] == base_ids[owner["partner_indices"]].tolist()
    np.testing.assert_array_equal([entry[2] for entry in lineage[len(base_ids):]], owner["primary_weights"].ravel())
    np.testing.assert_array_equal(dataset.y(TRAIN)[len(base_ids):], owner["Y"])
    np.testing.assert_array_equal(dataset.x(TRAIN)[len(base_ids):], owner["X"].astype(np.float32))
    np.testing.assert_array_equal(dataset.y(TRAIN, include_augmented=False), base_y)
    assert 3 not in base_ids and 3 not in {entry[1] for entry in lineage[len(base_ids):]}
    np.testing.assert_array_equal(dataset.x(TEST), held_out[0])
    np.testing.assert_array_equal(dataset.y(TEST), held_out[1])
    np.testing.assert_array_equal(dataset._indexer.x_indices(TEST), held_out[2])


def test_mixture_row_is_selected_only_with_both_parents():
    dataset = _dataset()
    _augment(dataset, {"transformers": [roles.Mixup(alpha=0.65, seed=7)], **BATCH})
    rows = dataset._indexer.x_indices(TRAIN)
    lineage = {row: entry for row, entry in zip(rows.tolist(), dataset.mixture_lineage(rows.tolist()), strict=True) if entry}
    child, (primary, partner, _) = next((row, entry) for row, entry in lineage.items() if entry[0] != entry[1])
    with_primary = dataset._indexer.x_indices({"sample": [primary]}).tolist()
    assert child not in with_primary
    assert child in dataset._indexer.x_indices({"sample": [primary, partner]}).tolist()
    dataset._indexer.mark_excluded([partner], reason="outlier")
    assert child not in dataset._indexer.x_indices(TRAIN).tolist()
    assert len(dataset.x(TRAIN)) == len(dataset.y(TRAIN))


def test_mixture_targets_reach_the_model_and_held_out_predictions(tmp_path):
    dataset = _dataset(n_train=20, n_test=6)
    base_x, base_y = dataset.x(TRAIN, include_augmented=False), dataset.y(TRAIN, include_augmented=False)
    test_x = dataset.x(TEST)
    pipeline = [{"sample_augmentation": {"transformers": [roles.LocalMixup(alpha=0.65, k_neighbors=2, seed=3)], **BATCH}},
                {"model": PLSRegression(n_components=2)}]
    with nirs4all.run(pipeline, dataset, engine="legacy", workspace_path=tmp_path, save_artifacts=False,
                      save_charts=False, refit=False, verbose=0) as result:
        predictions = result.predictions.filter_predictions(partition="test", load_arrays=True)
    owner = roles.LocalMixup(alpha=0.65, k_neighbors=2, seed=3, return_lineage=True).run(base_x.astype(np.float64), base_y.astype(np.float64))
    fit_x = np.vstack([base_x, owner["X"].astype(np.float32)])
    fit_y = np.vstack([base_y, owner["Y"]])
    expected = PLSRegression(n_components=2).fit(fit_x, fit_y).predict(test_x).ravel()
    assert len(predictions) == 1
    np.testing.assert_allclose(np.asarray(predictions[0]["y_pred"]).ravel(), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("step", "match"),
    [
        ({"transformers": [FunctionTransformer(), roles.Mixup(seed=1)], **BATCH}, "single transformer"),
        ({"transformers": [roles.Mixup(seed=1)], "count": 2, "selection": "all", "variation_scope": "batch"}, "count 1"),
        ({"transformers": [roles.Mixup(seed=1)], "count": 1, "selection": "random", "variation_scope": "batch"}, "selection 'all'"),
        ({"transformers": [roles.Mixup(seed=1)], "count": 1, "selection": "all"}, "variation_scope 'batch'"),
        ({"transformers": [roles.Mixup(seed=1)], "balance": "y", **BATCH}, "without balancing"),
        ({"transformers": [roles.LocalMixup()], **BATCH}, "explicit seed"),
    ],
)
def test_unsupported_mixup_steps_are_refused_before_mutation(step, match):
    dataset = _dataset()
    before = deepcopy(dataset)
    with pytest.raises(RuntimeError, match=match):
        _augment(dataset, step)
    _unchanged(dataset, before)


def test_step_random_state_is_an_explicit_mixup_seed():
    dataset = _dataset()
    _augment(dataset, {"transformers": [roles.Mixup(alpha=0.65)], "random_state": 9, **BATCH})
    owner = roles.Mixup(alpha=0.65, seed=9, return_lineage=True).run(
        dataset.x(TRAIN, include_augmented=False).astype(np.float64), dataset.y(TRAIN, include_augmented=False).astype(np.float64))
    np.testing.assert_array_equal(dataset.y(TRAIN)[12:], owner["Y"])


@pytest.mark.parametrize("case", ["folds", "classification", "target_processing", "sources", "processings"])
def test_mixup_refuses_datasets_outside_the_profile(case):
    context = ExecutionContext()
    if case == "classification":
        dataset = _dataset(y=np.arange(17) % 3)
    elif case == "sources":
        rng = np.random.default_rng(1)
        dataset = SpectroDataset("mixup")
        dataset.add_samples([rng.normal(size=(12, 5)), rng.normal(size=(12, 4))], TRAIN)
        dataset.add_targets(rng.normal(size=12))
    else:
        dataset = _dataset()
    if case == "folds":
        dataset.set_folds(KFold(3).split(np.zeros(12)))
    elif case == "target_processing":
        context = context.with_y("scaled")
    elif case == "processings":
        dataset.add_features([dataset.x({}, layout="2d") * 2], ["doubled"])
    before = deepcopy(dataset)
    match = {"folds": "folds are assigned", "classification": "regression", "target_processing": "must not precede",
             "sources": "single source", "processings": "single processing"}[case]
    with pytest.raises(RuntimeError, match=match):
        _augment(dataset, {"transformers": [roles.Mixup(seed=1)], **BATCH}, context)
    _unchanged(dataset, before)


def test_folds_and_target_processing_after_mixup_fail_closed(tmp_path):
    dataset = _dataset()
    _augment(dataset, {"transformers": [roles.Mixup(alpha=0.65, seed=7)], **BATCH})
    with pytest.raises(ValueError, match="both parents"):
        dataset.set_folds(KFold(3).split(np.zeros(12)))
    with pytest.raises(ValueError, match="numeric targets only"):
        dataset.y({"partition": "train", "y": "raw"})
    dataset = _dataset()
    pipeline = [{"sample_augmentation": {"transformers": [roles.Mixup(alpha=0.65, seed=7)], **BATCH}},
                KFold(3), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(RuntimeError, match="both parents"):
        nirs4all.run(pipeline, dataset, engine="legacy", workspace_path=tmp_path, save_artifacts=False,
                     save_charts=False, refit=False, verbose=0)


def test_origin_indices_follow_mixture_admission():
    dataset = _dataset()
    _augment(dataset, {"transformers": [roles.Mixup(alpha=0.65, seed=7)], **BATCH})
    rows = dataset._indexer.x_indices(TRAIN)
    partner = next(entry[1] for entry in dataset.mixture_lineage(rows.tolist()) if entry and entry[0] != entry[1])
    dataset._indexer.mark_excluded([partner], reason="outlier")
    rows = dataset._indexer.x_indices(TRAIN)
    np.testing.assert_array_equal(dataset._indexer.y_indices(TRAIN), dataset._indexer.get_origins_for_samples(rows.tolist()))


def test_hyperparameter_search_after_mixup_is_refused(tmp_path):
    pipeline = [{"sample_augmentation": {"transformers": [roles.Mixup(alpha=0.65, seed=7)], **BATCH}},
                {"model": PLSRegression(), "finetune_params": {"n_trials": 2, "model_params": {"n_components": ("int", 1, 3)}}}]
    with pytest.raises(RuntimeError, match="Hyperparameter search after a supervised Mixup step"):
        nirs4all.run(pipeline, _dataset(), engine="legacy", workspace_path=tmp_path, save_artifacts=False,
                     save_charts=False, refit=False, verbose=0)
