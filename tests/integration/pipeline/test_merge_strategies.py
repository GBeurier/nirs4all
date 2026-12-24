"""Integration tests for merge strategies (Phase 5).

Tests the concat merge mode configuration parsing and the
unified source merge syntax.

Note: Full integration tests for separation branches with by_tag
require Phase 4 branch execution to be complete.
"""


from functools import partial

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.pipeline.dagml.rt import RtError


class TestMergeAutoDetectsBranchType:
    """Tests for branch type auto-detection in merge."""

    @pytest.fixture
    def simple_dataset(self):
        """Create a simple dataset for testing."""
        return nirs4all.generate.regression(n_samples=50, random_state=42, engine="dag-ml")

    def test_features_merge_with_duplication_branch(self, simple_dataset):
        """Test features merge with standard duplication branches."""
        pipeline = [
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": [[roles.SNV()], [roles.MSC()]]},
            {"merge": "features"},
            {"model": PLSRegression(n_components=5)},
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=simple_dataset,
            engine="dag-ml",
            verbose=0,
        )

        assert all(item["engine"] == "dag-ml" for item in result.per_dataset.values())
        assert np.isfinite(result.cv_best_score)

    def test_concat_with_duplication_branch(self, simple_dataset):
        """Test concat merge with duplication branches still works."""
        pipeline = [
            {"branch": [[roles.SNV()], [roles.MSC()]]},
            {"merge": "concat"},  # Using concat with duplication branches
            {"model": PLSRegression(n_components=5)},
        ]

        # Should still complete successfully (concat falls back to features mode)
        result = nirs4all.run(
            pipeline=pipeline,
            dataset=simple_dataset,
            engine="dag-ml",
            verbose=0,
        )

        assert all(item["engine"] == "dag-ml" for item in result.per_dataset.values())
        assert np.isfinite(result.best_rmse)

    def test_branch_only_model_comparison(self, simple_dataset):
        """Named branch models remain separately scored without a merge step."""
        pipeline = [
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "snv_pls": [roles.SNV(), PLSRegression(n_components=5)],
                "msc_pls": [roles.MSC(), PLSRegression(n_components=5)],
            }},
        ]
        result = nirs4all.run(pipeline=pipeline, dataset=simple_dataset, engine="dag-ml", verbose=0)
        assert all(item["engine"] == "dag-ml" for item in result.per_dataset.values())
        assert set(result.predictions.get_unique_values("branch_name")) == {"snv_pls", "msc_pls"}
        assert np.isfinite(result.cv_best_score)

    def test_branch_only_model_comparison_without_cv(self, simple_dataset, tmp_path):
        transforms = {"snv_pls": roles.SNV, "msc_pls": roles.MSC}
        pipeline = [{"branch": {name: [transform(), PLSRegression(5)] for name, transform in transforms.items()}}]
        train, test = {"partition": "train"}, {"partition": "test"}
        x, y = simple_dataset.x(train, layout="2d"), simple_dataset.y(train)
        xt, yt = simple_dataset.x(test, layout="2d"), simple_dataset.y(test)
        sample_ids = simple_dataset.index_column("sample", test)
        ordered_ids = [f"sample-{index}" for index in reversed(sample_ids)]
        with nirs4all.run(pipeline, simple_dataset, engine="dag-ml", verbose=0, save_charts=False, workspace_path=tmp_path / "workspace") as result:
            assert not result.best and np.isnan(result.best_rmse) and np.isnan(result.cv_best_score)
            assert set(result.predictions.get_unique_values("branch_name")) == transforms.keys()
            with pytest.raises(ValueError, match="explicit source or retained chain_id"):
                result.export(tmp_path / "ambiguous.n4a")
            exports = {}
            rows = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            assert len(rows) == len(transforms)
            for row in rows:
                name = row["branch_name"]
                assert row["result_metadata"]["evaluation"]["test_used_for_selection"] is False
                assert list(row["sample_indices"]) == sample_ids
                expected = make_pipeline(transforms[name](), PLSRegression(5)).fit(x, y).predict(xt).reshape(yt.shape)
                np.testing.assert_allclose(np.asarray(row["y_pred"]).reshape(yt.shape), expected, atol=1e-6, rtol=1e-6)
                score = root_mean_squared_error(yt, expected)
                assert row["test_score"] == pytest.approx(score, abs=1e-6, rel=1e-6)
                exports[name] = result.export(tmp_path / f"{name}.n4a", source=row), expected

        for archive, expected in exports.values():
            replayed = nirs4all.predict(archive, xt[::-1], sample_ids=ordered_ids, verbose=0)
            assert list(replayed.sample_ids) == ordered_ids
            np.testing.assert_allclose(np.asarray(replayed.y_pred).reshape(yt.shape), expected[::-1], atol=1e-6, rtol=1e-6)

class TestSourceMergeUnifiedSyntax:
    """Tests for source merge via merge keyword configuration."""

    def test_sources_concat_syntax(self):
        """Test {"merge": {"sources": "concat"}} syntax is parsed."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({"sources": "concat"})

        assert config.source_merge is not None
        assert config.source_merge.strategy == "concat"

    def test_sources_stack_syntax(self):
        """Test {"merge": {"sources": "stack"}} syntax is parsed."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({"sources": "stack"})

        assert config.source_merge is not None
        assert config.source_merge.strategy == "stack"

    def test_sources_dict_syntax(self):
        """Test {"merge": {"sources": "dict"}} syntax is parsed."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({"sources": "dict"})

        assert config.source_merge is not None
        assert config.source_merge.strategy == "dict"

    def test_sources_with_full_config(self):
        """Test sources with full configuration dict."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({
            "sources": {
                "strategy": "stack",
                "sources": ["source_0", "source_1"],
                "on_incompatible": "pad",
                "output_name": "merged_features",
            }
        })

        assert config.source_merge is not None
        assert config.source_merge.strategy == "stack"
        assert config.source_merge.sources == ["source_0", "source_1"]
        assert config.source_merge.on_incompatible == "pad"
        assert config.source_merge.output_name == "merged_features"

class TestMergeModesCombination:
    """Tests for combining different merge modes."""

    @pytest.fixture
    def dataset(self):
        """Use a scalar target to test merge modes independently of multi-target stacking."""
        return nirs4all.generate.regression(n_samples=50, target_component=0, random_state=42, engine="dag-ml")

    @staticmethod
    def _verify_prediction_merge(dataset, tmp_path, monkeypatch, mode):
        """Check the supported consumer's OOF inputs and scored output independently."""
        train, test = {"partition": "train"}, {"partition": "test"}
        x = dataset.x(train, layout="2d")
        y = dataset.y(train).ravel()
        tests = dataset.x(test, layout="2d")
        truth = dataset.y(test).ravel()
        ids = np.asarray(dataset.index_column("sample", train))
        test_ids = dataset.index_column("sample", test)
        splitter = KFold(3, shuffle=True, random_state=42)
        folds = list(splitter.split(x))
        transforms = (roles.SNV, partial(roles.SavitzkyGolay, window_length=11, polyorder=3, mode="interp"))
        pipeline = [splitter, {"branch": [[transform(), PLSRegression(5)] for transform in transforms]}, {"merge": mode}]

        with pytest.raises(RtError, match=r"unsupported_shape"):
            nirs4all.run(pipeline, dataset, engine="dag-ml", refit=False, verbose=0)
        pipeline.append({"model": Ridge(1.0)})

        def branch_result(fitting, evaluation):
            features, points = [], []
            for transform in transforms:
                pre = transform().fit(x[fitting])
                training = pre.transform(x[fitting])
                evaluated = pre.transform(evaluation)
                points.append(PLSRegression(5).fit(training, y[fitting]).predict(evaluated).ravel())
                if mode == "all":
                    features.append(evaluated)
            return features, np.column_stack(points)

        def nested_features(index):
            ordered = np.asarray(sorted(index, key=lambda row: f"s{ids[row]}"))
            block = np.empty((len(x), len(transforms)))
            for side in range(2):
                valid = ordered[side::2]
                _, block[valid] = branch_result(ordered[1 - side::2], x[valid])
            return block[index]

        assert len(set(y)) == len(y)  # Match all terminal fit rows by their unique synthetic targets.
        expected_fits, expected = {}, {}
        outer_oof = np.empty((len(x), len(transforms)))
        for fold, (fitting, validation) in enumerate(folds):
            train_features, _ = branch_result(fitting, x[fitting])
            val_features, val_points = branch_result(fitting, x[validation])
            outer_oof[validation] = val_points
            matrix = np.column_stack([*train_features, nested_features(fitting)])
            expected_fits[frozenset(y[fitting])] = (y[fitting], matrix)
            fitted = Ridge(1.0).fit(matrix, y[fitting])
            expected[str(fold)] = (ids[validation], fitted.predict(np.column_stack([*val_features, val_points])), y[validation])

        all_train = np.arange(len(x))
        train_features, _ = branch_result(all_train, x)
        test_features, test_points = branch_result(all_train, tests)
        matrix = np.column_stack([*train_features, outer_oof])
        expected_fits[frozenset(y)] = (y, matrix)
        expected_final = Ridge(1.0).fit(matrix, y).predict(np.column_stack([*test_features, test_points]))

        seen = set()
        ridge_fit = Ridge.fit

        def verify_fit(self, matrix, targets, *args, **kwargs):
            key = frozenset(targets.ravel())
            expected_y, expected_matrix = expected_fits[key]
            assert targets.size == len(expected_y) and key not in seen
            seen.add(key)
            np.testing.assert_allclose(matrix[np.argsort(targets.ravel())], expected_matrix[np.argsort(expected_y)], rtol=1e-6, atol=1e-6)
            return ridge_fit(self, matrix, targets, *args, **kwargs)

        monkeypatch.setattr(Ridge, "fit", verify_fit)
        with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
            assert result.execution_engine == "dag-ml"
            name, producer = ("Ridge", "model:mixed") if mode == "all" else ("MetaModel_Ridge", "merge:stack")
            rows = [row for row in result.predictions.filter_predictions(partition="val", load_arrays=True)
                    if row["model_name"] == name and row["fold_id"] in expected]
            assert {row["fold_id"] for row in rows} == set(expected)
            assert len(rows) == len(expected)
            for row in rows:
                samples, values, truth_val = expected[row["fold_id"]]
                assert row["result_metadata"]["dagml_projection"]["producer_node"] == producer
                actual_ids = list(row["sample_indices"])
                assert set(actual_ids) == set(samples) and len(actual_ids) == len(samples)
                indices = {sample_id: index for index, sample_id in enumerate(actual_ids)}
                order = [indices[sample_id] for sample_id in samples]
                np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel()[order], truth_val)
                np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel()[order], values, rtol=1e-6, atol=1e-6)
                assert row["val_score"] == pytest.approx(root_mean_squared_error(truth_val, values), abs=1e-6)
            (final,) = [
                row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
                if row["model_name"] == name
            ]
            assert final["result_metadata"]["dagml_projection"]["producer_node"] == producer
            assert list(final["sample_indices"]) == test_ids
            np.testing.assert_allclose(np.asarray(final["y_pred"]).ravel(), expected_final, atol=1e-6, rtol=1e-6)
            assert final["test_score"] == pytest.approx(root_mean_squared_error(truth, expected_final), abs=1e-6)
            archive = result.export(tmp_path / "stack.n4a")

        replay_ids = [f"sample-{index}" for index in reversed(test_ids)]
        replay = nirs4all.predict(archive, tests[::-1], sample_ids=replay_ids, verbose=0)
        assert list(replay.sample_ids) == replay_ids
        np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), expected_final[::-1], rtol=1e-6, atol=1e-6)
        assert seen == set(expected_fits)

    def test_features_and_predictions_merge(self, dataset, tmp_path, monkeypatch):
        self._verify_prediction_merge(dataset, tmp_path, monkeypatch, "all")

    def test_predictions_only_merge(self, dataset, tmp_path, monkeypatch):
        self._verify_prediction_merge(dataset, tmp_path, monkeypatch, "predictions")

    def test_features_only_merge(self, dataset):
        """Test features-only merge."""
        pipeline = [
            {"branch": [[roles.SNV()], [roles.MSC()]]},
            {"merge": "features"},
            {"model": PLSRegression(n_components=5)},
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            engine="dag-ml",
            verbose=0,
        )

        assert all(item["engine"] == "dag-ml" for item in result.per_dataset.values())
        assert np.isfinite(result.best_rmse)

class TestMergeDictConfig:
    """Tests for dict-style merge configuration."""

    @pytest.fixture
    def dataset(self):
        """Create a simple dataset."""
        return nirs4all.generate.regression(n_samples=50, random_state=42, engine="dag-ml")

    def test_dict_features_config(self, dataset):
        """Test dict config for features merge."""
        pipeline = [
            {"branch": [[roles.SNV()], [roles.MSC()], [roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")]]},
            {"merge": {"features": [0, 1]}},  # Only first two branches
            {"model": PLSRegression(n_components=5)},
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            engine="dag-ml",
            verbose=0,
        )

        selected_only = nirs4all.run(
            pipeline=[
                {"branch": [[roles.SNV()], [roles.MSC()]]},
                {"merge": "features"},
                {"model": PLSRegression(n_components=5)},
            ],
            dataset=dataset,
            engine="dag-ml",
            verbose=0,
        )
        assert all(item["engine"] == "dag-ml" for item in result.per_dataset.values())
        assert result.best_rmse == pytest.approx(selected_only.best_rmse)

    def test_dict_concat_config_parsed_correctly(self):
        """Test dict config for concat merge is parsed correctly."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({"concat": True})

        assert config.collect_features is True
        assert config.is_separation_merge is True

class TestConcatModeConfigParsing:
    """Tests for concat merge mode configuration parsing."""

    def test_concat_string_mode_parsed(self):
        """Test 'concat' string mode is parsed correctly."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse("concat")

        assert config.collect_features is True
        assert config.is_separation_merge is True
        assert config.output_as == "features"

    def test_concat_dict_mode_parsed(self):
        """Test {'concat': True} dict mode is parsed correctly."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        config = MergeConfigParser.parse({"concat": True})

        assert config.collect_features is True
        assert config.is_separation_merge is True

    def test_concat_mode_serialization(self):
        """Test concat mode survives serialization."""
        from nirs4all.operators.data.merge import MergeConfig

        config = MergeConfig(
            collect_features=True,
            is_separation_merge=True,
        )

        # Round-trip serialization
        d = config.to_dict()
        restored = MergeConfig.from_dict(d)

        assert restored.is_separation_merge is True
        assert restored.collect_features is True

class TestMergeStrategyValidation:
    """Tests for merge strategy validation."""

    def test_unknown_mode_raises_error(self):
        """Test unknown merge mode raises error."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        with pytest.raises(ValueError, match="Unknown merge mode"):
            MergeConfigParser.parse("invalid_mode")

    def test_valid_modes_accepted(self):
        """Test all valid modes are accepted."""
        from nirs4all.controllers.data.merge import MergeConfigParser

        valid_modes = ["features", "predictions", "all", "concat"]

        for mode in valid_modes:
            config = MergeConfigParser.parse(mode)
            assert config is not None
