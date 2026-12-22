"""Cross-validation evidence for every registry recipe, recomputed with scikit-learn.

The frozen registry baseline compared row counts and model names of the private engine kept in
the 1.10.0 test tree. The archived comparison checks the refit on the test rows. This module
checks what lies between them, for the same recipes:

- the validation rows of each fold are the rows that the declared splitter holds out, no test
  sample enters cross-validation, and targets follow their sample;
- fold and average scores are the error of the displayed rows, a sample held out several times
  is averaged once, and the best average score wins;
- each declared variant is fitted on the training rows of its fold only. The variants are listed
  here by hand, so a generator that loses, adds or changes one is visible.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from itertools import combinations, permutations, product
from operator import itemgetter
from typing import Any

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate

from . import _conformance_helpers as H
from ._registry import PipelineCase, all_cases
from .test_conformance_dual_engine import EXPECTED_MIGRATION_REFUSAL, EXPECTED_REFUSAL

pytestmark = [pytest.mark.parity]

_SNV, _MSC, _DET, _FD = StandardNormalVariate, roles.MSC, roles.Detrend, FirstDerivative
_ALL = (_SNV, _MSC, _DET, _FD)
_THREE = (_SNV, _MSC, _DET)
_FOREST = RandomForestRegressor(n_estimators=20, max_depth=8, random_state=42, n_jobs=1)
_STAGES = list(product((_SNV, _MSC), (_DET, _FD)))


def _pls(components: int = 10, scale: bool = True) -> PLSRegression:
    return PLSRegression(n_components=components, scale=scale)


def _chains(*chains: tuple[Any, ...], model: Any = None, target: Any = None) -> list[Any]:
    """One estimator per preprocessing chain; operator classes are built with their defaults."""
    estimators = []
    for chain in chains:
        steps = [step() if isinstance(step, type) else step for step in chain]
        estimator = make_pipeline(*steps, clone(model) if model is not None else _pls())
        estimators.append(TransformedTargetRegressor(estimator, transformer=clone(target)) if target is not None else estimator)
    return estimators


def _models(*models: Any) -> list[Any]:
    """One estimator per model, after the common SNV step."""
    return [make_pipeline(_SNV(), model) for model in models]


def _alphas(seed: int, draw: Callable[[random.Random], float]) -> list[Any]:
    generator = random.Random(seed)
    return _models(*(Ridge(alpha=draw(generator)) for _ in range(5)))


def _without(chains: Any, *forbidden: set[type]) -> list[tuple[type, ...]]:
    return [chain for chain in chains if not any(pair <= set(chain) for pair in forbidden)]


class _FoldFiltered(BaseEstimator, RegressorMixin):
    """Learn the exclusion filters on the fit rows, drop what they flag, then fit the model."""

    def __init__(self, filters: list[Any], estimator: Any, drop_when: str = "any") -> None:
        self.filters, self.estimator, self.drop_when = filters, estimator, drop_when

    def fit(self, x: np.ndarray, y: np.ndarray) -> _FoldFiltered:
        flagged = np.asarray([~clone(rule).fit(x, y).get_mask(x, y) for rule in self.filters])
        dropped = flagged.any(axis=0) if self.drop_when == "any" else flagged.all(axis=0)
        self.dropped_ = int(dropped.sum())
        self.fitted_ = clone(self.estimator).fit(x[~dropped], y[~dropped])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted_.predict(x))


def _filtered(filters: list[Any], components: int = 10, drop_when: str = "any") -> list[Any]:
    return [_FoldFiltered(filters, make_pipeline(_SNV(), _pls(components)), drop_when)]


def _per_source(*steps: type, model: Any) -> list[Any]:
    """Three sources of 2151 channels, each with its own transform."""
    width = 2151
    blocks = [make_pipeline(FunctionTransformer(itemgetter((slice(None), slice(index * width, (index + 1) * width)))), step())
              for index, step in enumerate(steps)]
    return [make_pipeline(make_union(*blocks), model)]


_SNV_PLS = _chains((_SNV,))
_CASES: dict[str, list[Any]] = {
    "baseline_vertical_slice": _chains((_SNV,), target=MinMaxScaler()),
    "baseline_snv_plsr_shuffle": _SNV_PLS,
    "baseline_msc_y_processing_ridge": _chains((_MSC,), model=Ridge(), target=StandardScaler()),
    "baseline_classification_rf_stratified": _models(RandomForestClassifier(max_depth=6, n_estimators=30, n_jobs=1, random_state=42)),
    "baseline_savgol_rf_kfold": _chains((SavitzkyGolay(window_length=11, polyorder=2, deriv=0),), model=_FOREST),
    "baseline_detrend_firstderiv_gbr": _chains((_DET, _FD), model=GradientBoostingRegressor(n_estimators=30, max_depth=4, random_state=42)),
    "baseline_kennard_stone_plsr": _SNV_PLS,
    "baseline_spxy_plsr": _SNV_PLS,
    "multi_source_baseline_snv_plsr": _per_source(_SNV, _SNV, _SNV, model=_pls()),
    "multi_source_by_source_branch_shared_preproc": _per_source(_SNV, _SNV, _SNV, model=_pls()),
    "multi_source_by_source_branch_distinct_preproc": _per_source(_SNV, _MSC, _FD, model=_pls()),
    "multi_source_sources_concat_then_rf": _per_source(_SNV, _SNV, _SNV, model=_FOREST),
    "exclude_single_y_zscore": _filtered([roles.YOutlierFilter(method="zscore", threshold=3.0)]),
    "exclude_multi_any_y_and_x": _filtered(
        [roles.YOutlierFilter(method="zscore", threshold=4.0), roles.XOutlierFilter(method="mahalanobis", threshold=8.0, seed=42)], 2,
    ),
    "exclude_multi_all_y_and_x": _filtered(
        [roles.YOutlierFilter(method="zscore", threshold=2.5), roles.XOutlierFilter(method="mahalanobis", threshold=2.5, seed=42)], drop_when="all",
    ),
    "tag_then_exclude_combo": _filtered([roles.YOutlierFilter(method="zscore", threshold=4.0)]),
    "aggregation_rep_mean": _SNV_PLS,
    "aggregation_rep_median": _SNV_PLS,
    "aggregation_rep_outlier_exclude": _SNV_PLS,
    "round_trip_baseline_export_predict": _SNV_PLS,
    "round_trip_with_y_processing_inverse": _chains((_SNV,), model=Ridge(), target=MinMaxScaler()),
    "refit_params_use_all_partitions": _models(_pls(8)),
    "explain_path_baseline": _SNV_PLS,
    "retrain_path_baseline": _SNV_PLS,
    "session_path_baseline": _SNV_PLS,
    "tag_only_no_removal": _SNV_PLS,
    "preprocessing_explicit_keyword": _chains((_SNV, _MSC)),
    "preprocessing_fit_on_all": _SNV_PLS,
    "preprocessing_force_layout_2d": _SNV_PLS,
    # The raw spectra stay in front of the three views, also with action="replace".
    "feature_augmentation_replace_three_views": [make_pipeline(make_union(FunctionTransformer(), _SNV(), _FD(), _DET()), _pls())],
    "branch_dup_two_way_merge_features": [make_pipeline(make_union(_SNV(), _MSC()), _pls(15))],
    "branch_separation_by_metadata_auto": _SNV_PLS,
    "generator_sample_seeded_alpha": _alphas(123, lambda rng: 10 ** rng.uniform(-4, 0)),
    "generator_sample_uniform_alpha": _alphas(42, lambda rng: rng.uniform(0.1, 5.0)),
    "generator_sample_normal_alpha": _alphas(42, lambda rng: rng.gauss(1.0, 0.3)),
    "generator_or_preprocessing_yprocessing": _chains(*((step,) for step in _THREE), target=MinMaxScaler()),
    "generator_mixed_or_and_param_range": [estimator for size in (5, 10, 15) for estimator in _chains((_SNV,), (_MSC,), model=_pls(size))],
    "generator_cartesian_with_param_range": [estimator for size in (5, 10, 15) for estimator in _chains(*_STAGES, model=_pls(size))],
    "generator_or_multistep_branch": _chains((_SNV, _FD), (_MSC, _DET)),
    "generator_chain_param_n_components": _models(_pls(5), _pls(10), _pls(15)),
    "generator_or_arrange_ordered": _chains(*permutations(_THREE, 2)),
    "generator_or_pick_mutex": _chains(*_without(combinations(_ALL, 2), {_SNV, _MSC})),
    "generator_or_pick_mutex3": _chains(*_without(combinations(_ALL, 3), {_SNV, _MSC, _DET})),
    "generator_or_pick_requires": _chains(*(pair for pair in combinations(_ALL, 2) if _SNV not in pair or _MSC in pair)),
    "generator_or_pick_exclude": _chains(*_without(combinations(_ALL, 2), {_SNV, _DET})),
    "generator_cartesian_exclude": _chains(*_without(_STAGES, {_SNV, _DET})),
    "generator_or_single_variant": _SNV_PLS,
    "generator_constraint_prunes_to_one": _chains((_MSC, _DET)),
    "generator_grid_twelve_variants": _models(*(_pls(size, scale) for size in (5, 8, 11, 14) for scale in (True, False, True))),
    "generator_or_models_pls_ridge": _models(_pls(), Ridge()),
    "generator_or_then_pick": _chains(*combinations(_THREE, 2)),
    "generator_or_then_arrange": _chains(*permutations(_THREE, 2)),
    "generator_range_dict_form": _models(*(_pls(size) for size in (5, 10, 15, 20, 25))),
    "generator_log_range_dict_form": _models(*(Ridge(alpha=10.0 ** power) for power in range(-4, 1))),
    "generator_grid_nested_range": _models(*(_pls(size, scale) for size in (5, 10, 15) for scale in (True, False))),
    "generator_zip_nested_range": _models(_pls(5), _pls(10, False), _pls(15)),
    "generator_zip_unequal_lengths": _models(_pls(5), _pls(10, False)),
    "generator_cartesian_pick": _chains(*(first + second for first, second in combinations(_STAGES, 2))),
    "generator_combined_constraints": _chains(*_without(combinations(_ALL, 2), {_SNV, _MSC}, {_DET, _FD})),
    "generator_or_multistep_choices": _chains((_SNV, _FD), (_MSC, _DET), (_SNV,), (_MSC,)),
    "generator_or_multistep_pick": _chains((_SNV, _FD, _MSC), (_SNV, _FD, _DET), (_MSC, _DET)),
    "generator_zip_single_param": _models(_pls(3), _pls(7), _pls(11)),
    "generator_chain_multistep_configs": _chains((_SNV, _FD), (_MSC, _DET)),
    "generator_chain_model_configs": _models(_pls(5), _pls(10), Ridge()),
    "generator_or_with_pick": _chains(*combinations(_ALL, 2)),
    "generator_range_n_components": _models(*(_pls(size) for size in (5, 10, 15, 20, 25))),
    "generator_log_range_alpha": _models(*(Ridge(alpha=10.0 ** power) for power in range(-4, 1))),
    "generator_grid_n_components_scale": _models(*(_pls(size, scale) for size in (5, 10, 15) for scale in (True, False))),
    "generator_cartesian_stages": _chains(*_STAGES),
    "generator_zip_paired": _models(_pls(5), _pls(10, False), _pls(15)),
    **dict.fromkeys(
        ["generator_or_preprocessing", "generator_or_preprocessing_kfold", "generator_or_tags_annotation",
         "generator_or_metadata_annotation", "generator_or_nested", "generator_chain_sequential"],
        _chains(*((step,) for step in _THREE)),
    ),
}
# These recipes run their own randomness, a randomized solver or a search. Their rows, folds and scores are checked here.
_ROWS_ONLY = ["concat_transform_pca_svd_plsr", "sample_augmentation_gaussian", "sample_augmentation_chained", "sample_augmentation_after_savgol",
              "generator_finetune_params_optuna", "generator_sample_log_uniform_alpha"]
# These recipes score fused specimens, votes or stacked models. The named tests recompute them.
_COVERED_ELSEWHERE = {
    "rep_to_sources_basic": "test_conformance_dual_engine.py::test_dual_engine_conformance",
    "rep_to_pp_basic": "test_conformance_dual_engine.py::test_dual_engine_conformance",
    "aggregation_classification_vote": "test_dagml_cli_runner.py::test_repetition_classification_vote_aggregation_executes_without_fallback",
    "branch_dup_three_way_merge_predictions": "../pipeline/test_ported_branch_merges.py::test_prediction_merge_stacks_out_of_fold_columns",
    "branch_dup_named_with_metamodel": "../api/test_branch_merge_fold_scope.py::test_named_selection_uses_fold_local_candidates_and_refit_reselects",
    "branch_dup_merge_all": "../api/test_branch_merge_fold_scope.py::test_merge_all_combines_fold_local_features_and_nested_oof",
    "multi_source_per_source_models_stacking": "test_ported_b_stacking_nested_oof.py::test_per_source_models_stack_out_of_fold_columns",
}
# Largest accepted gap on one validation prediction, as in the archived comparison.
_TOLERANCE = 1e-3
# A seeded draw keeps this many of the listed candidates. Which ones is locked by the generator tests.
_DRAWN: dict[str, tuple[int, list[Any]]] = {
    "generator_cartesian_count_seed": (2, _chains(*_STAGES)),
    "generator_or_count_seed": (3, _chains(*combinations(_ALL, 2))),
    "generator_or_weights_count_seed": (2, _chains(*((step,) for step in _THREE))),
    "generator_sample_choice_ncomp": (5, _models(*(_pls(size) for size in (5, 10, 15, 20) for _ in range(5)))),
}


def _case(name: str) -> PipelineCase:
    return next(case for case in all_cases() if case.name == name)


def _splits(case: PipelineCase, x: np.ndarray, y: np.ndarray, specimens: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = next(step for step in case.pipeline if hasattr(step, "split"))
    if specimens is not None:
        # Every scan of a specimen stays on one side, so the splitter divides specimens.
        names = np.asarray(list(dict.fromkeys(specimens)))
        assert len(names) < len(specimens)
        return [(np.flatnonzero(np.isin(specimens, names[left])), np.flatnonzero(np.isin(specimens, names[right]))) for left, right in splitter.split(names)]
    if case.name in ("baseline_kennard_stone_plsr", "baseline_spxy_plsr"):
        # A distance-based splitter reads the features of its own position, after SNV.
        x = _SNV().fit_transform(x)
        y = None if isinstance(splitter, roles.KennardStone) else y
    return [(np.asarray(train), np.asarray(validation)) for train, validation in splitter.split(x, y)]


def _variants(rows: list[dict[str, Any]]) -> list[dict[tuple[str, str], dict[str, Any]]]:
    """Group the rows of each model and variant by partition and fold."""
    groups: dict[tuple[Any, ...], dict[tuple[str, str], dict[str, Any]]] = {}
    occurrences: dict[tuple[Any, ...], int] = {}
    for row in rows:
        slot = (row["partition"], str(row["fold_id"]))
        identity = (row["config_name"].removesuffix("_refit"), row["model_name"], row["branch_name"])
        occurrence = occurrences.get((identity, slot), 0)
        occurrences[identity, slot] = occurrence + 1
        groups.setdefault((*identity, occurrence), {})[slot] = row
    return [group for group in groups.values() if ("val", "0") in group]


def _check_rows(variant: dict[tuple[str, str], dict[str, Any]], held_out: list[set[int]], targets: dict[int, float]) -> float:
    """Check membership, targets and scores of one variant; return its average validation score."""
    pooled: dict[int, list[float]] = {}
    for fold, expected in enumerate(held_out):
        row = variant["val", str(fold)]
        samples = np.asarray(row["sample_indices"], dtype=int)
        assert len(samples) == len(expected) and set(samples) == expected
        np.testing.assert_allclose(np.ravel(row["y_true"]).astype(float), [targets[sample] for sample in samples], rtol=0, atol=1e-12)
        predicted = np.ravel(row["y_pred"]).astype(float)
        assert row["val_score"] == pytest.approx(_score(row["metric"], np.ravel(row["y_true"]), predicted), abs=1e-9)
        for sample, value in zip(samples, predicted, strict=True):
            pooled.setdefault(int(sample), []).append(float(value))
        training = variant.get(("train", str(fold)))
        if training is not None:
            assert not set(training["sample_indices"]) & expected
    if len(held_out) == 1:
        return float(variant["val", "0"]["val_score"])
    average = variant["val", "avg"]
    assert sorted(average["sample_indices"]) == sorted(pooled)
    if average["metric"] == "rmse":
        # A sample held out by several folds counts once, with its mean prediction.
        errors = [targets[sample] - np.mean(values) for sample, values in pooled.items()]
        assert average["val_score"] == pytest.approx(np.sqrt(np.mean(np.square(errors))), abs=1e-9)
    return float(average["val_score"])


def _score(metric: str, truth: np.ndarray, predicted: np.ndarray) -> float:
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(truth.astype(float), predicted))
    assert metric == "rmse"
    return float(np.sqrt(np.mean((truth.astype(float) - predicted) ** 2)))


def _match_oracles(variants: list[Any], predictions: list[list[dict[int, float]]], *, drawn: bool) -> None:
    """Pair each displayed variant with a distinct recomputed one, over all folds."""
    remaining = list(predictions)
    assert drawn or len(variants) == len(remaining)
    for variant in variants:
        gaps = [max(
            abs(float(value) - fold[int(sample)])
            for index, fold in enumerate(candidate)
            for sample, value in zip(variant["val", str(index)]["sample_indices"], np.ravel(variant["val", str(index)]["y_pred"]), strict=True)
        ) for candidate in remaining]
        closest = int(np.argmin(gaps))
        assert gaps[closest] <= _TOLERANCE, f"no declared variant explains {variant['val', '0']['config_name']!r}: {gaps[closest]}"
        remaining.pop(closest)


@pytest.mark.parametrize("name", [*_CASES, *_DRAWN, *_ROWS_ONLY])
def test_cross_validation_rows_and_scores_follow_the_declared_folds(name: str) -> None:
    """Every variant is held out, scored, ranked and fitted as a direct scikit-learn loop does it."""
    case = _case(name)
    data = H.make_dataset(case).get_dataset_at(0)
    train = {"partition": "train"}
    x, y = np.asarray(data.x(train, layout="2d")), data.y(train).ravel()
    assert x.dtype == np.float32
    samples = np.asarray(data.index_column("sample", train), dtype=int)
    repetition = case.dataset_kwargs.get("repetition")
    folds = _splits(case, x.astype(float), y, np.asarray(data.metadata_column(repetition, train)) if repetition else None)

    result, native = H._run_dagml_leg(case, H.make_dataset(case))  # noqa: SLF001
    assert native, repr(result)
    variants = _variants(result.predictions.filter_predictions(load_arrays=True))
    held_out = [set(samples[validation]) for _, validation in folds]
    scores = [_check_rows(variant, held_out, dict(zip(samples, y, strict=True))) for variant in variants]
    assert result.cv_best_score == pytest.approx(max(scores) if case.task == "classification" else min(scores), abs=1e-9)

    if name in _ROWS_ONLY:
        return
    # The host lane computes on the stored float32 spectra; the mixed lane widens them first.
    # A nearly singular Ridge shows the difference, so the oracle reads the same precision.
    x = x if result.execution_lane == "host_callback" else x.astype(float)
    count, estimators = _DRAWN.get(name) or (len(_CASES[name]), _CASES[name])
    assert len(variants) == count
    recomputed = [
        [dict(zip(samples[validation], np.ravel(clone(estimator).fit(x[fit], y[fit]).predict(x[validation])).astype(float), strict=True))
         for fit, validation in folds]
        for estimator in estimators
    ]
    _match_oracles(variants, recomputed, drawn=name in _DRAWN)


def test_every_registry_recipe_has_cross_validation_evidence() -> None:
    """A new registry case must join this module or name the test that covers it."""
    covered = {*_CASES, *_DRAWN, *_ROWS_ONLY, *_COVERED_ELSEWHERE, *EXPECTED_MIGRATION_REFUSAL, *EXPECTED_REFUSAL}
    assert {case.name for case in all_cases() if not case.skip_reason} <= covered


@pytest.mark.xfail(strict=True, reason=(
    "Defect, also in the published 1.10.0 package: a generator before y_processing gives every variant an empty config_name."
))
def test_variants_before_a_target_transform_keep_their_configuration_name() -> None:
    """Three variants with three scores need three names, or a reader cannot tell which one won."""
    case = _case("generator_or_preprocessing_yprocessing")
    result, _ = H._run_dagml_leg(case, H.make_dataset(case))  # noqa: SLF001
    names = {row["config_name"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg")}
    assert len(names) == 3 and all(names)
