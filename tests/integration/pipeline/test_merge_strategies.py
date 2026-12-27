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
from sklearn.pipeline import make_pipeline, make_union

import nirs4all
from tests.fixtures.spectra import regression_dataset


def assert_joined(result, dataset, transforms, model):
    """The final model reads the columns of all the transforms side by side."""
    train, test = {"partition": "train"}, {"partition": "test"}
    y = np.squeeze(dataset.y(train))
    expected = make_pipeline(make_union(*transforms), model).fit(dataset.x(train, layout="2d"), y).predict(dataset.x(test, layout="2d"))
    (row,) = result.filter(partition="test", fold_id="final")
    np.testing.assert_allclose(np.reshape(row["y_pred"], np.shape(expected)), expected, rtol=1e-6, atol=1e-8)


class TestMergeAutoDetectsBranchType:
    """Tests for branch type auto-detection in merge."""

    @pytest.fixture
    def simple_dataset(self):
        """Create a simple dataset for testing."""
        return regression_dataset(50, n_targets=5)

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
            verbose=0,
        )

        assert_joined(result, simple_dataset, [roles.SNV(), roles.MSC()], PLSRegression(n_components=5))

    def test_concat_with_duplication_branch(self, simple_dataset):
        """Test concat merge with duplication branches still works."""
        pipeline = [
            {"branch": [[roles.SNV()], [roles.MSC()]]},
            {"merge": "concat"},  # Using concat with duplication branches
            {"model": PLSRegression(n_components=5)},
        ]

        # The rows are the same in both branches, so their columns are joined.
        result = nirs4all.run(
            pipeline=pipeline,
            dataset=simple_dataset,
            verbose=0,
        )

        assert_joined(result, simple_dataset, [roles.SNV(), roles.MSC()], PLSRegression(n_components=5))

    def test_branch_only_model_comparison(self, simple_dataset):
        """Named branch models remain separately scored without a merge step."""
        pipeline = [
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "snv_pls": [roles.SNV(), PLSRegression(n_components=5)],
                "msc_pls": [roles.MSC(), PLSRegression(n_components=5)],
            }},
        ]
        result = nirs4all.run(pipeline=pipeline, dataset=simple_dataset, verbose=0)
        assert {row["branch_name"] for row in result.predictions.filter_predictions()} == {"snv_pls", "msc_pls"}
        assert np.isfinite(result.cv_best_score)


class TestMergeModesCombination:
    """Tests for combining different merge modes."""

    @pytest.fixture
    def dataset(self):
        """Use a scalar target to test merge modes independently of multi-target stacking."""
        return regression_dataset(50)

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

        with pytest.raises(ValueError):
            nirs4all.run(pipeline, dataset, refit=False, verbose=0)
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
            expected[f"fold{fold}"] = (ids[validation], fitted.predict(np.column_stack([*val_features, val_points])), y[validation])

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
        with nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
            name = "Ridge"
            rows = [row for row in result.predictions.filter_predictions(partition="val")
                    if row["model_name"] == name and row["fold_id"] in expected]
            assert {row["fold_id"] for row in rows} == set(expected)
            assert len(rows) == len(expected)
            for row in rows:
                samples, values, truth_val = expected[row["fold_id"]]
                actual_ids = list(row["sample_indices"])
                assert set(actual_ids) == set(samples) and len(actual_ids) == len(samples)
                indices = {sample_id: index for index, sample_id in enumerate(actual_ids)}
                order = [indices[sample_id] for sample_id in samples]
                np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel()[order], truth_val)
                np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel()[order], values, rtol=1e-6, atol=1e-6)
                assert row["val_score"] == pytest.approx(root_mean_squared_error(truth_val, values), abs=1e-6)
            (final,) = [
                row for row in result.predictions.filter_predictions(partition="test", fold_id="final")
                if row["model_name"] == name
            ]
            assert list(final["sample_indices"]) == test_ids
            np.testing.assert_allclose(np.asarray(final["y_pred"]).ravel(), expected_final, atol=1e-6, rtol=1e-6)
            assert final["test_score"] == pytest.approx(root_mean_squared_error(truth, expected_final), abs=1e-6)
            archive = result.export(tmp_path / "stack.n4a")

        replay_ids = [f"sample-{index}" for index in reversed(test_ids)]
        replay = nirs4all.predict(archive, tests[::-1], sample_ids=replay_ids)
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
            verbose=0,
        )

        assert_joined(result, dataset, [roles.SNV(), roles.MSC()], PLSRegression(n_components=5))


class TestMergeDictConfig:
    """Tests for dict-style merge configuration."""

    @pytest.fixture
    def dataset(self):
        """Create a simple dataset."""
        return regression_dataset(50, n_targets=5)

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
            verbose=0,
        )

        selected_only = nirs4all.run(
            pipeline=[
                {"branch": [[roles.SNV()], [roles.MSC()]]},
                {"merge": "features"},
                {"model": PLSRegression(n_components=5)},
            ],
            dataset=dataset,
            verbose=0,
        )
        assert result.best_rmse == pytest.approx(selected_only.best_rmse)
