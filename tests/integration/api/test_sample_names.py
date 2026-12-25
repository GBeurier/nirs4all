"""Any text names a sample or a group, and the name changes no value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.identity import validate_data_id

ROWS = 30
PLAIN = [f"s{i:02d}" for i in range(ROWS)]
FREE = [f"Lot {i:02d} é/a|b:1" for i in range(ROWS)]
RNG = np.random.default_rng(3)
X, B = RNG.normal(size=(ROWS, 12)), RNG.normal(size=(ROWS, 4))
Y = X[:, 0] + B[:, 0] + 0.1 * RNG.normal(size=ROWS)


def _table(names: list[str], groups: list[str] | None = None) -> SpectroDataset:
    dataset = SpectroDataset("names")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(Y)
    dataset.add_metadata(np.array([names, groups or names], dtype=object).T, headers=["sample", "plant"])
    dataset.set_identity_columns(sample_id="sample", group_id="plant" if groups else None)
    return dataset


def _samples(names: list[str]) -> Any:
    return _table(names), [KFold(3), StandardScaler(), PLSRegression(2)]


def _groups(names: list[str]) -> Any:
    return _table(names, [name.replace("Lot", "plant") for name in names[:10]] * 3), [GroupKFold(3), StandardScaler(), PLSRegression(2)]


def _two_sources(names: list[str]) -> Any:
    io = pytest.importorskip("nirs4all_io.multimodal")
    sources = {name: io.TensorSource(values, names, representation_id="tabular_numeric") for name, values in (("a", X), ("b", B))}
    cohort = io.MultimodalDataset(sources, sample_ids=names, y=Y, target_names=["y"], source_alignment="left", name="d")
    fused = [{"branch": {"by_source": True, "steps": {"a": [StandardScaler()], "b": [StandardScaler()]}}}, {"merge": {"sources": "concat"}}]
    return cohort, [KFold(3), *fused, PLSRegression(2)]


@pytest.mark.parametrize("data", [_samples, _groups, _two_sources])
def test_the_names_come_back_and_change_no_value(data: Any, tmp_path: Any) -> None:
    rows = []
    for names in (PLAIN, FREE):
        cohort, recipe = data(names)
        with nirs4all.run(recipe, cohort, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / names[0][:3]) as result:
            row = next(row for row in result.predictions.top(20) if row["fold_id"] == "avg" and row["partition"] == "val")
        ids = [str(name) for name in row["metadata"]["physical_sample_id"]]
        assert sorted(ids) == sorted(names)
        order = np.argsort([names.index(name) for name in ids])
        rows.append((row["val_score"], np.ravel(row["y_pred"])[order]))
    assert rows[0][0] == rows[1][0]
    np.testing.assert_array_equal(rows[0][1], rows[1][1])


@pytest.mark.parametrize("name", ["", "  ", "a\tb", "a\nb", "a\x85b", "é" * 129])
def test_a_name_without_text_or_with_a_control_character_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="1 to 128 characters"):
        validate_data_id(name)


def test_a_name_of_128_characters_is_accepted() -> None:
    assert validate_data_id("é" * 128) == "é" * 128
