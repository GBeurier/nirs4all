"""Identity-aligned repetition and lot aggregation in live and persisted DAG predictions."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data import SpectroDataset


@pytest.mark.parametrize("column", ["specimen", "physical_sample_id"])
@pytest.mark.parametrize("split_first", [False, True])
def test_external_test_rejects_repeated_training_specimen_before_fit(
    tmp_path: Path, column: str, split_first: bool, monkeypatch: pytest.MonkeyPatch,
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
    dataset.add_metadata(groups[:, None], headers=[column])
    dataset.set_task_type("regression")
    if column == "specimen":
        dataset.set_repetition(column)
    pipeline = [StandardScaler(), Ridge()]
    pipeline.insert(0 if split_first else 1, KennardStone(test_size=0.25))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("fitted on a contaminated partition"))
    with pytest.raises(ValueError, match=rf"{column}.*train.*test"):
        nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, verbose=0)


def test_file_holdout_cannot_split_a_repetition_group(tmp_path: Path) -> None:
    import json

    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(17)
    dataset = SpectroDataset("holdout")
    dataset.add_samples(rng.normal(size=(20, 6)), {"partition": "train"})
    dataset.add_targets(np.tile(rng.normal(size=10), 2))
    dataset.add_metadata(np.tile(np.arange(10), 2)[:, None], headers=["specimen"])
    dataset.set_repetition("specimen")
    dataset.set_task_type("regression")
    fold = tmp_path / "holdout.json"
    fold.write_text(json.dumps([{"train": list(range(10)), "val": list(range(10, 20))}]), encoding="utf-8")
    with pytest.raises(ValueError, match="leaks group"):
        nirs4all.run([{"split": str(fold)}, Ridge()], dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
