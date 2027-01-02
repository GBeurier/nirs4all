"""Public checkpoints with a new splitter between two models."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import chosen, lines

from ._reference import reference_lines

# Exact SDK 1.10.0 rows retain their historical order and final aliases.
_SPLITTER_REFERENCES = json.loads(Path(__file__).with_name("interleaved_splitter_reference.json").read_text(encoding="utf-8"))


def _dataset() -> tuple[SpectroDataset, np.ndarray]:
    rng = np.random.default_rng(804)
    features = rng.normal(size=(34, 8))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=34)
    dataset = SpectroDataset("interleaved_splitters")
    dataset.add_samples(features[:30], {"partition": "train"}, feature_names=[str(index) for index in range(8)])
    dataset.add_samples(features[30:], {"partition": "test"})
    dataset.add_targets(targets.reshape(-1, 1))
    return dataset, features[30:]


@pytest.mark.parity
@pytest.mark.parametrize("second_seed", [1, 7])
def test_new_splitter_uses_independent_native_fold_sets_and_refits(
    tmp_path, second_seed: int,
) -> None:
    """One recipe for each splitter gives the CV outputs of 1.10; native REFIT is a real full-train fit."""
    first = [KFold(2, shuffle=True, random_state=1), {"model": PLSRegression(n_components=2)}]
    second = [KFold(2, shuffle=True, random_state=second_seed), {"model": Ridge(alpha=0.3)}]
    with pytest.raises(ValueError, match="give one recipe for each splitter"):
        nirs4all.run([*first, *second], _dataset()[0], workspace_path=tmp_path / "one", save_charts=False, verbose=0)
    pipeline = [first, second]
    historical = _SPLITTER_REFERENCES[str(second_seed)]
    native_data, x_test = _dataset()
    native = nirs4all.run(pipeline, native_data,
                          workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert [model.name for model in chosen(native)] == historical["models"] == ["PLSRegression", "Ridge"]
        assert len(native.runs) == 2
        native_rows = lines(native)
        legacy_rows = reference_lines(historical["rows"])
        for model in ("PLSRegression", "Ridge"):
            for partition, fold_id in (("cv", "fold0"), ("cv", "fold1"), ("test", "fold0"), ("test", "fold1"),
                                       ("test", "average"), ("test", "weighted_average")):
                native_row = next(row for row in native_rows if row["name"] == model
                                  and row["partition"] == partition and row["fold"] == fold_id)
                legacy_row = next(row for row in legacy_rows if row["name"] == model
                                  and row["partition"] == partition and row["fold"] == fold_id)
                assert list(native_row["positions"]) == list(legacy_row["positions"])
                np.testing.assert_allclose(np.asarray(native_row["predicted"]).ravel(),
                                           np.asarray(legacy_row["predicted"]).ravel(), atol=1e-5)
                assert native_row["score"] == pytest.approx(legacy_row["score"], abs=1e-5)
        # Legacy's four Ridge rows labeled `final` duplicate its fold/mean
        # TEST predictions. The native run retains those four source rows and
        # additionally emits a genuine full-train REFIT with its own artifact.
        legacy_aliases = [row for row in legacy_rows if row["name"] == "Ridge"
                          and row["partition"] == "test" and row["fold"] == "refit"]
        assert len(legacy_aliases) == 4
        for alias, fold_id in zip(legacy_aliases, ("fold0", "fold1", "average", "weighted_average"), strict=True):
            source = next(row for row in legacy_rows if row["name"] == "Ridge"
                          and row["partition"] == "test" and row["fold"] == fold_id)
            np.testing.assert_array_equal(alias["predicted"], source["predicted"])
        native_refit = next(row for row in native_rows if row["name"] == "Ridge"
                            and row["partition"] == "test" and row["fold"] == "refit")
        assert not np.allclose(np.asarray(native_refit["predicted"]).ravel(),
                               np.asarray(legacy_aliases[-1]["predicted"]).ravel(), atol=1e-5)
        selected = native.best.name
        selected_final = next(row for row in native_rows if row["name"] == selected
                              and row["partition"] == "test" and row["fold"] == "refit")
        archive = native.export(tmp_path / "splitter_checkpoints.n4a")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).predicted).ravel(),
                                   np.asarray(selected_final["predicted"]).ravel(), atol=1e-4)
    finally:
        native.close()
