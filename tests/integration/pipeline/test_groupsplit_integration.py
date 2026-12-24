"""
Integration tests for group-based splitting (Q1_groupsplit example).

Tests GroupKFold and StratifiedGroupKFold with Sample_ID metadata.
Based on Q1_groupsplit.py example.
"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.data import DatasetConfigs
from tests.fixtures.data_generators import TestDataManager as DataManager


def _check_grouped_run(pipeline, folder, workspace, *, chart_steps=()):
    """Compare scored folds and predictions to independent sklearn fits."""
    dataset = DatasetConfigs(folder).get_dataset_at(0)
    train = {"partition": "train"}
    x = np.asarray(dataset.x(train, layout="2d"))
    y = np.asarray(dataset.y(train)).ravel()
    groups = pd.read_csv(Path(folder) / "Mcal.csv.gz", sep=";")["Sample_ID"].to_numpy()
    split_step = next(step for step in pipeline if isinstance(step, dict) and "split" in step)
    folds = list(deepcopy(split_step["split"]).split(x, y, groups))
    operators = [step for step in pipeline if not isinstance(step, (str, dict))]
    models = [(step.get("name", type(step["model"]).__name__), step["model"]) for step in pipeline if isinstance(step, dict) and "model" in step]
    if not models:
        model = operators.pop()
        models = [(type(model).__name__, model)]
    with nirs4all.run(
        pipeline, folder, engine="dag-ml", workspace_path=workspace, save_artifacts=False,
        save_charts=bool(chart_steps), verbose=0, plots_visible=False,
    ) as result:
        assert {row["model_name"] for row in result.predictions.to_dicts(load_arrays=False)} == {name for name, _ in models}
        for name, model in models:
            matched = result.predictions.filter_predictions(model_name=name)
            assert {
                str(row["fold_id"]) for row in matched
                if row["partition"] == "val" and str(row["fold_id"]).isdigit()
            } == {str(fold) for fold in range(len(folds))}
            validation_ids = []
            for fold_id, (fit_ids, val_ids) in enumerate(folds):
                train_row, = [r for r in matched if r["partition"] == "train" and str(r["fold_id"]) == str(fold_id)]
                val_row, = [r for r in matched if r["partition"] == "val" and str(r["fold_id"]) == str(fold_id)]
                np.testing.assert_array_equal(train_row["sample_indices"], fit_ids)
                np.testing.assert_array_equal(val_row["sample_indices"], val_ids)
                assert set(groups[fit_ids]).isdisjoint(groups[val_ids])
                validation_ids.extend(val_ids)
                oracle = make_pipeline(*(clone(op) for op in [*operators, model]))
                oracle.fit(x[fit_ids], y[fit_ids])
                points = oracle.predict(x[val_ids]).ravel()
                np.testing.assert_array_equal(np.asarray(val_row["y_true"]).ravel(), y[val_ids])
                if isinstance(model, RandomForestClassifier):
                    np.testing.assert_array_equal(np.asarray(val_row["y_pred"]).ravel(), points)
                    np.testing.assert_allclose(val_row["y_proba"], oracle.predict_proba(x[val_ids]), atol=1e-12, rtol=0)
                    assert val_row["val_score"] == pytest.approx(balanced_accuracy_score(y[val_ids], points))
                else:
                    np.testing.assert_allclose(np.asarray(val_row["y_pred"]).ravel(), points, atol=1e-6, rtol=1e-6)
                    assert val_row["val_score"] == pytest.approx(np.sqrt(np.mean(np.square(points - y[val_ids]))), abs=1e-6)
            assert sorted(validation_ids) == list(range(len(x)))
        if chart_steps:
            reports = [Path(report) for item in result.per_dataset.values() for report in item["chart_reports"]]
            assert len(reports) == len(chart_steps)
            for report, (has_folds, has_colors) in zip(reports, chart_steps, strict=True):
                assert report.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
                payload = json.loads(report.with_suffix(".json").read_text())
                expected_folds = [[fit.tolist(), val.tolist()] for fit, val in folds] if has_folds else []
                assert payload["folds"] == expected_folds
                table = pd.read_csv(report.with_suffix(".csv"))
                assert not table.empty
                if has_colors:
                    plotted = table.drop_duplicates("sample_index").set_index("sample_index")["color_Sample_ID_0"]
                    for sample_id, expected in enumerate(groups):
                        assert plotted[sample_id] == expected


class TestGroupSplitIntegration:
    """Integration tests for group-based splitting strategies."""

    @pytest.fixture
    def test_data_with_groups(self):
        """Create test data with Sample_ID metadata for grouping."""
        manager = DataManager()

        # Create classification dataset
        manager.create_classification_dataset("classification")

        # Create separate metadata file with Sample_ID
        temp_dir = manager.get_temp_directory()
        data_dir = temp_dir / "classification"

        # Load existing data to get actual sample count (without treating header as data)
        # TestDataManager creates files with headers, so we need to read properly
        X_cal = pd.read_csv(data_dir / "Xcal.csv.gz", sep=';')  # Auto-detect headers
        X_val = pd.read_csv(data_dir / "Xval.csv.gz", sep=';')  # Auto-detect headers

        # Create Sample_ID column (simulate repeated measurements)
        def create_sample_ids(n_samples):
            sample_ids = []
            sample_counter = 1
            i = 0
            np.random.seed(42)  # For reproducibility
            while i < n_samples:
                repeats = np.random.choice([2, 3])
                for _ in range(min(repeats, n_samples - i)):
                    sample_ids.append(f"Sample_{sample_counter:03d}")
                    i += 1
                sample_counter += 1
            return sample_ids[:n_samples]

        # Create metadata files for cal and val
        M_cal = pd.DataFrame({'Sample_ID': create_sample_ids(len(X_cal))})
        M_val = pd.DataFrame({'Sample_ID': create_sample_ids(len(X_val))})

        # Save metadata files (with header)
        M_cal.to_csv(data_dir / "Mcal.csv.gz", sep=';', index=False, header=True)
        M_val.to_csv(data_dir / "Mval.csv.gz", sep=';', index=False, header=True)

        yield manager
        manager.cleanup()

    def test_group_kfold_basic(self, test_data_with_groups, tmp_path):
        """Test basic GroupKFold splitting with Sample_ID."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            "fold_Sample_ID",  # Visualize fold distribution by Sample_ID
            {
                "split": GroupKFold(n_splits=3),
                "group": "Sample_ID"
            },
            "fold_Sample_ID",  # Visualize after split
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path, chart_steps=((False, True), (True, True)))


    def test_stratified_group_kfold(self, test_data_with_groups, tmp_path):
        """Test StratifiedGroupKFold splitting."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            "fold_Sample_ID",
            {
                "split": StratifiedGroupKFold(n_splits=3),
                "group": "Sample_ID"
            },
            "fold_Sample_ID",
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path, chart_steps=((False, True), (True, True)))


    def test_group_kfold_with_shuffle(self, test_data_with_groups, tmp_path):
        """Keep the original unshuffled case and exercise the seeded shuffle."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        splitters = {"historical": GroupKFold(n_splits=3)}
        if "shuffle" in GroupKFold.__init__.__code__.co_varnames:  # scikit-learn 1.6 or later
            splitters["shuffled"] = GroupKFold(n_splits=3, shuffle=True, random_state=42)
        for label, splitter in splitters.items():
            pipeline = [
                {"split": splitter, "group": "Sample_ID"},
                RandomForestClassifier(max_depth=10, random_state=42),
            ]
            _check_grouped_run(pipeline, dataset_folder, tmp_path / label)

    def test_group_kfold_no_leakage(self, test_data_with_groups, monkeypatch):
        """Test that GroupKFold prevents data leakage from same sample."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            {
                "split": GroupKFold(n_splits=2),
                "group_by": "Sample_ID"
            },
            RandomForestClassifier(max_depth=5, random_state=42)
        ]

        groups = pd.read_csv(f"{dataset_folder}/Mcal.csv.gz", sep=";")["Sample_ID"].to_numpy()
        dataset = DatasetConfigs(dataset_folder).get_dataset_at(0)
        features = np.asarray(dataset.x({"partition": "train"}))
        assert len(np.unique(groups)) < len(groups) == len(features)
        assert len(np.unique(features, axis=0)) == len(features)

        fitted_rows = []
        fit = RandomForestClassifier.fit

        def capture_fit(model, X, y, **kwargs):
            fitted_rows.append(sorted(map(tuple, np.asarray(X))))
            return fit(model, X, y, **kwargs)

        monkeypatch.setattr(RandomForestClassifier, "fit", capture_fit)
        expected_fit_rows = [sorted(map(tuple, features))]  # Full refit.
        with nirs4all.run(pipeline, dataset_folder, engine="dag-ml", save_artifacts=False, verbose=0) as result:
            rows = result.predictions.filter_predictions(load_arrays=True)
            validated = []
            for fold in ("0", "1"):
                train, = [r["sample_indices"] for r in rows if str(r["fold_id"]) == fold and r["partition"] == "train"]
                valid, = [r["sample_indices"] for r in rows if str(r["fold_id"]) == fold and r["partition"] == "val"]
                assert len(train) and len(valid)
                assert sorted([*train, *valid]) == list(range(len(groups)))
                assert set(groups[train]).isdisjoint(groups[valid])
                expected_fit_rows.append(sorted(map(tuple, features[train])))
                validated.extend(valid)
            assert sorted(validated) == list(range(len(groups)))
        assert sorted(fitted_rows) == sorted(expected_fit_rows)

    def test_group_kfold_with_preprocessing(self, test_data_with_groups, tmp_path):
        """Test GroupKFold with preprocessing steps."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        from n4m.roles import Gaussian
        from sklearn.preprocessing import StandardScaler

        pipeline = [
            StandardScaler(),
            Gaussian(),
            {
                "split": GroupKFold(n_splits=3),
                "group": "Sample_ID"
            },
            RandomForestClassifier(max_depth=8, random_state=42)
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path)


    def test_stratified_group_kfold_with_fold_chart(self, test_data_with_groups, tmp_path):
        """Test StratifiedGroupKFold with fold visualization."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            "fold_Sample_ID",
            {
                "split": StratifiedGroupKFold(n_splits=2),
                "group": "Sample_ID"
            },
            "fold_chart",  # Generic fold visualization
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path, chart_steps=((False, True), (True, False)))


    def test_group_kfold_multiple_models(self, test_data_with_groups, tmp_path):
        """Test GroupKFold with multiple models."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            {
                "split": GroupKFold(n_splits=2),
                "group": "Sample_ID"
            },
            {"model": RandomForestClassifier(max_depth=5, random_state=42), "name": "RF_depth5"},
            {"model": RandomForestClassifier(max_depth=10, random_state=42), "name": "RF_depth10"},
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path)


    def test_group_missing_error_handling(self, test_data_with_groups, tmp_path):
        """Test error handling when group column doesn't exist."""
        dataset_folder = str(test_data_with_groups.get_temp_directory() / "classification")

        pipeline = [
            {
                "split": GroupKFold(n_splits=3),
                "group": "NonExistent_Column"  # This column doesn't exist
            },
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        with pytest.raises((KeyError, ValueError), match="NonExistent_Column"):
            nirs4all.run(pipeline, dataset_folder, engine="dag-ml", workspace_path=tmp_path,
                         save_artifacts=False, save_charts=False, verbose=0)


    def test_group_kfold_regression(self, test_data_with_groups, tmp_path):
        """Test GroupKFold with regression (not just classification)."""
        # Create regression dataset with groups
        manager = test_data_with_groups
        manager.create_regression_dataset("regression_grouped")

        temp_dir = manager.get_temp_directory()
        data_dir = temp_dir / "regression_grouped"

        # Create metadata file with Sample_ID (not in X)
        X_cal = pd.read_csv(data_dir / "Xcal.csv.gz", sep=';')  # Auto-detect headers
        n_samples = len(X_cal)
        sample_ids = [f"Sample_{i//3:03d}" for i in range(n_samples)]
        M_cal = pd.DataFrame({'Sample_ID': sample_ids})
        M_cal.to_csv(data_dir / "Mcal.csv.gz", sep=';', index=False, header=True)

        dataset_folder = str(data_dir)

        pipeline = [
            {
                "split": GroupKFold(n_splits=3),
                "group": "Sample_ID"
            },
            PLSRegression(n_components=5)
        ]

        _check_grouped_run(pipeline, dataset_folder, tmp_path)
