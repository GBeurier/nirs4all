"""Identity-aligned repetition and lot aggregation in live and persisted DAG predictions."""

from pathlib import Path

import numpy as np
import pytest

import nirs4all
from nirs4all.data import SpectroDataset


@pytest.mark.parametrize("split_first", [False, True])
def test_external_test_rejects_repeated_training_specimen_before_fit(
    tmp_path: Path, split_first: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distinct observation ID does not make a new physical specimen."""
    from n4m.roles import KennardStone
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(413)
    groups = np.r_[np.tile(np.arange(16), 2), np.tile([0, 17, 18, 19], 2)]
    dataset = SpectroDataset("repeated-specimen")
    dataset.add_samples(rng.normal(size=(40, 9)), {"partition": ["train"] * 32 + ["test"] * 8})
    dataset.add_targets(rng.normal(size=20)[groups])
    dataset.add_metadata(groups[:, None], headers=["specimen"])
    dataset.set_task_type("regression")
    dataset.set_repetition("specimen")
    pipeline = [StandardScaler(), Ridge()]
    pipeline.insert(0 if split_first else 1, KennardStone(test_size=0.25))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("fitted on a contaminated partition"))
    with pytest.raises(ValueError, match="An origin cannot cross partitions or folds"):
        nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
