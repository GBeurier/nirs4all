"""Verify that Methods splitters receive the dataset's categorical group partition."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.data import SpectroDataset
from tests import _legacy_oracle

pytestmark = pytest.mark.methods


@pytest.mark.parametrize("engine", ["dag-ml", "legacy"])
@pytest.mark.parametrize("method", ["binned_strat_group_kfold", "spxy_g_fold"])
def test_methods_splitter_preserves_compound_groups(
    engine: str, method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    roles = pytest.importorskip("n4m.roles")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    params = {"n_bins": 3, "seed": 26} if method == "binned_strat_group_kfold" else {}
    splitter = roles.method_class(f"splitters.{method}")(n_splits=3, **params)

    rng = np.random.default_rng(1)
    spectra = rng.normal(size=(36, 7))
    targets = spectra[:, 0] + spectra[:, 2] + rng.normal(size=36) / 10
    train_size = 30
    group_ids = np.arange(len(spectra)) % 12
    group_ids[train_size:] += 12
    dataset = SpectroDataset(name="grouped-methods")
    dataset.add_samples(spectra[:train_size], {"partition": "train"})
    dataset.add_samples(spectra[train_size:], {"partition": "test"})
    dataset.add_targets(targets)
    dataset.add_metadata(pd.DataFrame({
        "batch": [f"batch-{group % 6}" for group in group_ids],
        "site": [f"site-{group // 6}" for group in group_ids],
    }))

    expected = list(splitter.split(spectra[:train_size].astype(np.float32), targets[:train_size], groups=group_ids[:train_size]))
    pipeline = [{"split": splitter, "group_by": ["batch", "site"]}, {"model": Ridge()}]
    result = (_legacy_oracle.run if engine == "legacy" else nirs4all.run)(
        pipeline, dataset, engine=engine, refit=False, workspace_path=tmp_path,
        save_artifacts=False, save_charts=False, verbose=0,
    )
    try:
        if engine == "dag-ml":
            assert result.execution_lane == "mixed"  # Core PLAN and host Ridge
        validated = []
        for fold_id, (expected_train, expected_val) in enumerate(expected):
            train_row, = result.predictions.filter_predictions(partition="train", fold_id=str(fold_id), load_arrays=True)
            val_row, = result.predictions.filter_predictions(partition="val", fold_id=str(fold_id), load_arrays=True)
            train_ids, val_ids = train_row["sample_indices"], val_row["sample_indices"]
            np.testing.assert_array_equal(train_ids, expected_train)
            np.testing.assert_array_equal(val_ids, expected_val)
            assert set(group_ids[train_ids]).isdisjoint(group_ids[val_ids])
            assert np.all(np.isfinite(val_row["y_pred"]))
            validated.extend(val_ids)
        assert len(expected) == 3
        assert sorted(validated) == list(range(train_size))
    finally:
        result.close()
