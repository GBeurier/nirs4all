"""Successive model checkpoints share folds and retain their own fitted prefix."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


@pytest.mark.parametrize("with_split", [True, False])
def test_successive_models_preserve_prefix_and_captured_export(tmp_path, with_split):
    import nirs4all

    rng = np.random.default_rng(126)
    X = rng.normal(size=(30, 5))
    y = X @ np.arange(1.0, 6.0)
    splitter = KFold(n_splits=3, shuffle=True)
    pipeline = [StandardScaler(), *([splitter] if with_split else []), Ridge(0.1), RobustScaler(), Ridge(10)]
    result = nirs4all.run(pipeline, (X, y), save_artifacts=False, results_path=tmp_path / "results")
    prefixes = [["StandardScaler"], ["StandardScaler", "RobustScaler"]]
    expected = [
        make_pipeline(StandardScaler(), Ridge(0.1)).fit(X, y).predict(X),
        make_pipeline(StandardScaler(), RobustScaler(), Ridge(10)).fit(X, y).predict(X),
    ]
    finals = result.filter(fold_id="final")
    assert len(finals) == 2
    memberships = []
    for index, final in enumerate(finals):
        rows = [row for row in result.predictions.filter_predictions() if row["model_id"] == final["model_id"]]
        assert all([step["name"] for step in row["steps"]] == prefixes[index] for row in rows)
        memberships.append({row["fold_id"]: tuple(row["sample_indices"]) for row in rows if row["partition"] == "val"})
        path = result.export(tmp_path / f"model-{index}.n4a", source=final)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(path, X).y_pred), expected[index], atol=1e-6)
    # The splitter has no seed: both models still have the same folds.
    assert memberships[0] == memberships[1]
    # The less penalised model wins.
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), X).y_pred), expected[0], atol=1e-6)


def test_successive_models_preserve_explicit_groups():
    import pandas as pd
    from sklearn.model_selection import GroupKFold

    import nirs4all
    from nirs4all.data.dataset import SpectroDataset

    rng = np.random.default_rng(23)
    X = rng.normal(size=(24, 4))
    groups = np.repeat(np.arange(12), 2)
    dataset = SpectroDataset("grouped_checkpoints")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(X @ np.arange(1.0, 5.0))
    dataset.add_metadata(pd.DataFrame({"specimen": groups}))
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
