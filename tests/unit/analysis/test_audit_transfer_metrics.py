"""Numerical regression witnesses for VIZ-05–08, VIZ-24/25 and VIZ-28."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib import pyplot as plt
from n4m import roles
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from nirs4all.analysis.results import TransferResult, TransferSelectionResults
from nirs4all.analysis.selector import TransferPreprocessingSelector
from nirs4all.analysis.transfer_metrics import TransferMetrics, compute_transfer_score
from nirs4all.analysis.transfer_utils import apply_stacked_pipeline
from nirs4all.api.catalog import procedure_outputs
from nirs4all.visualization.analysis.transfer import PreprocPCAEvaluator


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def _metrics(**changes):
    return replace(TransferMetrics(1., 1., 0., 1., 0., 1., 2., 1., 1.), **changes)


def test_centroid_distance_retains_instrument_offset_and_common_translation():
    source = np.random.default_rng(12).normal(size=(60, 4))
    target = source + 5
    selector = TransferPreprocessingSelector(preset=None, n_components=4, preprocessings={"identity": FunctionTransformer()}, n_jobs=1, verbose=0)
    forward = selector.fit(source, target)
    translated = selector.fit(source + 100, target + 100)
    reverse = selector.fit(target, source)
    for result in (forward, translated, reverse):
        assert result.raw_metrics["centroid_distance"] == pytest.approx(10., abs=1e-12)
        assert result.best.metrics["centroid_distance"] == pytest.approx(10., abs=1e-12)
        assert result.best.metrics["spread_distance"] == pytest.approx(7.867434106834586, abs=1e-12)


def test_independent_domains_score_covariance_without_implying_pairs():
    rng = np.random.default_rng(12)
    source = rng.normal(size=(60, 4))
    target = source + rng.normal(size=source.shape)
    selector = TransferPreprocessingSelector(
        preset=None, n_components=4, preprocessings={"identity": FunctionTransformer()}, n_jobs=1, verbose=0,
        metric_weights={"centroid": 0., "cka": 1., "spread": 0., "evr": 0.},
    )
    result = selector.fit(source, target)
    expected = roles.TransferMetrics(n_components=4, paired=False, compute_trust=False).run(source, X_target=target)
    for field, value in expected.items():
        np.testing.assert_allclose(result.best.metrics[field], value, atol=1e-12, rtol=0.)
    assert np.isnan(result.best.metrics["cka_similarity"])
    assert result.best.transfer_score == pytest.approx(0.9934157116352476, abs=1e-12)
    assert result.best.transfer_score == pytest.approx(expected["covariance_similarity"], abs=1e-12)
    assert result.best.metrics["centroid_distance"] == pytest.approx(0.30070651071902715, abs=1e-12)
    assert result.best.metrics["spread_distance"] == pytest.approx(3.1494747078366387, abs=1e-12)


def test_emsc_validation_refits_on_each_source_training_fold(monkeypatch):
    from nirs4all.pipeline.dagml.methods_operands import PreprocessingPipeline

    rng = np.random.default_rng(16)
    source = rng.normal(size=(30, 12))
    target = rng.normal(size=(9, 12))
    selector = TransferPreprocessingSelector(
        preset=None, preprocessings={"emsc": roles.EMSC()}, n_components=4, n_jobs=1,
        run_stage4=False, stage4_models=["ridge"], stage4_cv_folds=3, verbose=0,
    )
    candidates = selector.fit(source, target).ranking
    observed = []
    fit = PreprocessingPipeline.fit

    def capture(self, X, y=None):
        observed.append(X.copy())
        return fit(self, X, y)

    monkeypatch.setattr(PreprocessingPipeline, "fit", capture)
    selector._stage4_supervised_validation(source, source[:, 0], candidates)
    assert len(observed) == 3
    for fold, training in enumerate(observed):
        np.testing.assert_array_equal(training, np.delete(source, np.s_[10 * fold:10 * (fold + 1)], axis=0))


def test_cross_dataset_pca_evaluator_reports_real_centroid_reduction():
    source = np.random.default_rng(7).normal(size=(60, 4))
    raw = {'A': source, 'B': source + 5}
    centered = {name: values - values.mean(axis=0) for name, values in raw.items()}
    evaluator = PreprocPCAEvaluator(r_components=4, knn=5).fit(raw, {'centered': centered})
    row = evaluator.cross_dataset_df_.iloc[0]
    assert row['centroid_dist_raw'] == pytest.approx(10.)
    assert row['centroid_dist_pp'] == pytest.approx(0., abs=1e-10)
    assert row['centroid_improvement'] == pytest.approx(1.)


@pytest.mark.parametrize('spread,expected', [(0., 1.), (0.5, 0.75), (2., 0.), (4., -1.)])
def test_spread_score_uses_baseline(spread, expected):
    weights = {'centroid': 0., 'cka': 0., 'spread': 1., 'evr': 0.}
    assert compute_transfer_score(_metrics(spread_distance=spread), _metrics(), weights) == pytest.approx(expected)


@pytest.mark.parametrize('raw,preprocessed,expected', [(1., 0., 0.), (1., 0.5, 0.5), (0., 0., 1.), (0., 1., 0.)])
def test_zero_evr_does_not_receive_full_preservation_credit(raw, preprocessed, expected):
    weights = {'centroid': 0., 'cka': 0., 'spread': 0., 'evr': 1.}
    assert compute_transfer_score(_metrics(evr_source=preprocessed), _metrics(evr_source=raw), weights) == pytest.approx(expected)


@pytest.mark.parametrize('noise', [0.3, 1., 5.])
def test_trustworthiness_matches_sklearn_for_distinct_distances(noise):
    rng = np.random.default_rng(15)
    reference = rng.normal(size=(60, 8))
    embedded = reference[:, :3] + rng.normal(scale=noise, size=(60, 3))
    expected = trustworthiness(reference, embedded, n_neighbors=5)
    ids = [f"sample-{i}" for i in range(len(reference))]
    role = roles.TransferMetrics(n_components=8, k_neighbors=5, paired=True)
    paired = procedure_outputs(role, reference, sample_ids=ids, target=np.pad(embedded[::-1], ((0, 0), (0, 5))), target_ids=ids[::-1])
    # Methods compares independent PCA scores at the smaller retained rank.
    projected = PCA(n_components=3, svd_solver="full").fit_transform(reference)
    assert paired["trustworthiness"] == pytest.approx(trustworthiness(projected, embedded, n_neighbors=5))
    assert PreprocPCAEvaluator()._trust(reference, embedded, 5) == pytest.approx(expected)


def test_augmented_stacked_components_and_stage4_preserve_transform_objects():
    source = np.random.default_rng(16).normal(size=(40, 4))
    target = source + 2
    selector = TransferPreprocessingSelector(
        preset=None, preprocessings={'scale': StandardScaler(), 'norm': MinMaxScaler()},
        n_components=4, n_jobs=1, stage4_models=[], verbose=0,
    )
    selector.fit(source, target)
    results = selector._parallel_evaluate_preprocessings(
        source, target, [('scale>norm+norm', ['scale>norm', 'norm'])], pipeline_type='augmented',
    )
    assert len(results) == 1
    transforms = results[0].get_transforms()
    assert len(transforms) == 2 and all(transform is not None for transform in transforms)
    expected = apply_stacked_pipeline(source, 'scale>norm', selector.preprocessings)
    np.testing.assert_allclose(transforms[0].fit_transform(source), expected)
    validated = selector._stage4_supervised_validation(source, source[:, 0], results)
    assert validated[0].signal_score is not None
    assert validated[0].transforms is results[0].transforms
    selection = TransferSelectionResults(ranking=validated, raw_metrics={})
    assert len(selection.to_preprocessing_list(top_k=1)) == 1
    assert all(transform is not None for transform in selection.to_preprocessing_list(top_k=1)[0])


@pytest.mark.parametrize('metric,cmap_name', [('centroid_distance', 'RdYlGn_r'), ('covariance_similarity', 'RdYlGn')])
def test_metric_comparison_colors_follow_metric_direction(metric, cmap_name):
    ranking = [TransferResult(str(value), 'single', [], value, {metric: value}, 0.) for value in (0.2, 0.8)]
    selection = TransferSelectionResults(ranking=ranking, raw_metrics={})
    fig = selection.plot_metrics_comparison(metrics=[metric])
    colors = [bar.get_facecolor() for bar in fig.axes[0].patches]
    np.testing.assert_allclose(colors[0][:3], plt.get_cmap(cmap_name)(0.)[:3])
    np.testing.assert_allclose(colors[1][:3], plt.get_cmap(cmap_name)(1.)[:3])


@pytest.mark.parametrize('sizes', [(20, 20), (150, 160)])
def test_spread_is_reproducible_without_mutating_global_random_state(sizes):
    rng = np.random.default_rng(91)
    source, target = [rng.normal(size=(size, 3)) for size in sizes]
    def spread(first, second):
        raw = {"A": first, "B": second}
        evaluator = PreprocPCAEvaluator(r_components=3, knn=5).fit(raw, {"identity": raw})
        return evaluator.cross_dataset_df_.iloc[0]["spread_dist_pp"]

    np.random.seed(34)
    expected_state = np.random.get_state()
    values = [spread(source, target) for _ in range(3)]
    assert values == [values[0]] * 3
    actual_state = np.random.get_state()
    np.testing.assert_array_equal(actual_state[1], expected_state[1])
    assert actual_state[2:] == expected_state[2:]
    if sizes == (20, 20):
        assert spread(target, source) == pytest.approx(values[0])
