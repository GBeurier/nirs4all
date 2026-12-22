"""Public preprocessing and PCA geometry on aligned calibration spectra."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian, Haar, SecondDerivative
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.config.component_serialization import deserialize_component
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.visualization.analysis import PreprocPCAEvaluator
from tests.fixtures.data_generators import TestDataManager as DataManager


def _evaluate(root, names, options, pick, components, neighbors):
    authored = PipelineConfigs([MinMaxScaler(), {"_or_": options, "pick": pick, "count": 2}], random_state=42)
    assert len(authored.steps) == len(set(authored.names)) == 2

    raw = {}
    processed = {name: {} for name in authored.names}
    for name in names:
        dataset = DatasetConfigs(str(root / name)).get_dataset_at(0)
        x = dataset.x({"partition": "train"}, layout="2d").copy()
        raw[name] = x
        untouched = x.copy()
        for config, recipe in zip(authored.names, authored.steps, strict=True):
            prefix, transforms = deserialize_component(recipe)
            estimator = make_pipeline(prefix, *transforms)
            transformed = estimator.fit_transform(x)
            assert len(transformed) == len(x) and np.isfinite(transformed).all()
            processed[config][name] = transformed
        np.testing.assert_array_equal(x, untouched)

    evaluator = PreprocPCAEvaluator(r_components=components, knn=neighbors).fit(raw, processed)
    assert set(zip(evaluator.df_["dataset"], evaluator.df_["preproc"], strict=True)) == {
        (dataset, config) for dataset in names for config in authored.names
    }
    assert len(evaluator.df_) == len(names) * len(authored.names)

    def variance(x):
        centered = x.astype(np.float64) - np.mean(x, axis=0, dtype=np.float64)
        power = np.linalg.svd(centered, compute_uv=False) ** 2
        return float(power[:components].sum() / power.sum())

    for row in evaluator.df_.itertuples():
        assert row.r_used == components
        assert np.isfinite(row.evr_pre) and 0 <= row.evr_pre <= 1
        assert row.evr_raw == pytest.approx(variance(raw[row.dataset]), abs=1e-6, rel=0)
        assert row.evr_pre == pytest.approx(variance(processed[row.preproc][row.dataset]), abs=1e-6, rel=0)
    return evaluator


class TestPCAAnalysisIntegration:
    """Exercise the standalone PCA analyzer with materialized preprocessing."""

    @pytest.fixture
    def test_data_manager(self):
        manager = DataManager()
        manager.create_regression_dataset("regression", n_train=48, n_val=16)
        manager.create_classification_dataset("classification", n_train=54, n_val=18)
        yield manager
        manager.cleanup()

    def test_pca_preprocessing_evaluation(self, test_data_manager):
        """Keep both datasets and the selected Q9-style preprocessing variants."""
        options = [roles.Detrend, FirstDerivative, SecondDerivative, Gaussian, StandardNormalVariate, SavitzkyGolay, Haar, roles.MSC]
        _evaluate(test_data_manager.get_temp_directory(), ("regression", "classification"), options[:3], (1, 2), 4, 5)

    def test_pca_evaluator_metrics(self, test_data_manager):
        _evaluate(test_data_manager.get_temp_directory(), ("regression",), [Gaussian, StandardNormalVariate, Haar], 1, 4, 3)

    def test_pca_cross_dataset_analysis(self, test_data_manager):
        evaluator = _evaluate(test_data_manager.get_temp_directory(), ("regression", "classification"), [Gaussian, StandardNormalVariate], 1, 4, 5)
        cross = evaluator.cross_dataset_df_
        assert len(cross) == 2
        assert set(cross["dataset_1"]) == {"regression"}
        assert set(cross["dataset_2"]) == {"classification"}
        assert set(cross["preproc"]) == set(evaluator.df_["preproc"])
        assert np.isfinite(cross[["centroid_dist_raw", "centroid_dist_pp", "spread_dist_raw", "spread_dist_pp"]]).all().all()

    def test_pca_with_minimal_components(self, test_data_manager):
        _evaluate(test_data_manager.get_temp_directory(), ("regression",), [Gaussian, roles.Detrend], 1, 3, 5)

    def test_pca_without_keep_datasets_flag(self, test_data_manager, tmp_path: Path, monkeypatch):
        """Snapshot requests fail explicitly; ordinary execution does not retain preprocessing matrices."""
        dataset = str(test_data_manager.get_temp_directory() / "regression")
        steps = [MinMaxScaler(), Gaussian(), {"model": Ridge(1.0)}]
        workspace = tmp_path / "workspace"
        with monkeypatch.context() as no_fit:
            no_fit.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("snapshot request reached model fit"))
            with pytest.raises(RtError, match="does not yet persist dataset snapshots"):
                nirs4all.run(steps, dataset, engine="dag-ml", keep_datasets=True, workspace_path=workspace, verbose=0)
        assert not workspace.exists()
        with nirs4all.run(steps, dataset, engine="dag-ml", save_charts=False, workspace_path=workspace, verbose=0) as result:
            assert result.num_predictions > 0
            assert not getattr(result, "raw_data", None)
            assert not getattr(result, "pp_data", None)
