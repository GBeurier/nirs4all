"""Successive model checkpoints share folds and retain their own fitted prefix."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from tests._core_reads import score_set


@pytest.mark.parametrize("with_split", [True, False])
def test_successive_models_preserve_prefix_and_captured_export(tmp_path, monkeypatch, with_split):
    import nirs4all

    rng = np.random.default_rng(126)
    X = rng.normal(size=(30, 5))
    y = X @ np.arange(1.0, 6.0)
    splitter = KFold(n_splits=3, shuffle=True)
    calls = []
    original_split = splitter.split

    def split(*args, **kwargs):
        calls.append(1)
        return original_split(*args, **kwargs)

    monkeypatch.setattr(splitter, "split", split)
    pipeline = [StandardScaler(), *([splitter] if with_split else []), Ridge(0.1), RobustScaler(), Ridge(10)]
    result = nirs4all.run(pipeline, (X, y), save_artifacts=False, results_path=tmp_path / "results")
    assert len(calls) == int(with_split)
    expected = make_pipeline(StandardScaler(), Ridge(0.1)).fit(X, y).predict(X)  # The less penalised model wins.
    np.testing.assert_allclose(nirs4all.predict(result.export(tmp_path / "model.n4a"), X).y_pred, expected, atol=1e-6)


def test_successive_models_preserve_explicit_groups():
    import polars as pl
    from sklearn.model_selection import GroupKFold

    import nirs4all
    from nirs4all.data.dataset import SpectroDataset

    rng = np.random.default_rng(23)
    X = rng.normal(size=(24, 4))
    groups = np.repeat(np.arange(12), 2)
    dataset = SpectroDataset("grouped_checkpoints")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(X @ np.arange(1.0, 5.0))
    dataset.add_metadata(pl.DataFrame({"specimen": groups}))
    result = nirs4all.run(
        [StandardScaler(), {"split": GroupKFold(3), "group_by": "specimen"}, Ridge(1), Ridge(2)],
        dataset, save_artifacts=False,
    )
    memberships = []
    names = {row["model_id"] for row in result.predictions.filter_predictions()}
    assert len(names) == 2
    for name in names:
        rows = [row for row in result.predictions.filter_predictions() if row["model_id"] == name]
        by_fold = {str(row["fold_id"]): set(row["sample_indices"]) for row in rows if row["partition"] == "val"}
        for samples in by_fold.values():
            assert all((2 * group in samples) == (2 * group + 1 in samples) for group in range(12))
        memberships.append(by_fold)
    assert memberships[0] == memberships[1]


def test_successive_models_preserve_validation_ids_and_fit_filters_on_training_only(tmp_path):
    from n4m import roles

    import nirs4all

    rng = np.random.default_rng(4)
    x = rng.normal(size=(60, 8))
    y = x[:, 0] + 0.2 * rng.normal(size=60)
    shifted = y.copy()
    shifted[:20] += 100.0
    predictions = []
    for target in (y, shifted):
        pipeline = [
            {"exclude": [roles.YOutlierFilter(threshold=0.5)], "mode": "any", "keep_in_oof": True},
            StandardScaler(), KFold(3), Ridge(0.1), Ridge(10),
        ]
        batch = nirs4all.run(pipeline, (x, target), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
        assert len(batch.runs) == 2
        for child in batch.runs:
            rows = child.predictions.filter_predictions()
            validation = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "fold0"]
            train = [row for row in rows if row["partition"] == "train" and str(row["fold_id"]) == "fold0"]
            assert len(train) == len(validation) == 1
            np.testing.assert_array_equal(validation[0]["sample_indices"], np.arange(20))
            train_ids = np.asarray(train[0]["sample_indices"])
            assert 0 < train_ids.size < 40 and min(train_ids) >= 20
            predictions.append((train_ids, validation[0]["y_pred"]))
    for index in range(2):
        for left, right in zip(predictions[index], predictions[index + 2], strict=True):
            np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(predictions[0][0], predictions[1][0])
    assert not np.array_equal(predictions[0][1], predictions[1][1])
