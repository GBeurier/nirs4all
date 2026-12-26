"""A recipe names a source by its id in the IO specification."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from tests._core_reads import predict_stored

pytestmark = pytest.mark.sklearn


def _recipe(names: tuple[str, str]) -> list[Any]:
    lanes = dict(zip(names, ([StandardScaler(), Ridge()], [MinMaxScaler(), Ridge(3.0)]), strict=True))
    return [KFold(3), {"branch": {"by_source": True, "steps": lanes}}, {"merge": "predictions"}, {"model": Ridge()}]


def _dataset(folder: Path, seed: int) -> DatasetConfigs:
    rng = np.random.default_rng(seed)
    nir, snp = rng.normal(size=(30, 4)), rng.normal(size=(30, 3))
    y = nir[:, 0] - 2 * snp[:, 1] + rng.normal(scale=0.1, size=30)
    folder.mkdir()
    for name, header, table in (("nir", "sample,x1,x2,x3,x4,y", np.column_stack([nir, y])), ("snp", "sample,m1,m2,m3", snp)):
        lines = [header, *(",".join([f"S{row}", *map(str, values)]) for row, values in enumerate(table))]
        (folder / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    source = {"kind": "table", "key": "sample", "params": {"delimiter": ","}}
    bands = [{"role": "features", "select": ["x1", "x2", "x3", "x4"]}, {"role": "targets", "select": ["y"]}]
    return DatasetConfigs.from_io({
        "schema_version": 1, "name": "two", "sample_index": {"by": "id", "key": "sample"},
        "sources": [{**source, "id": "nir", "role": "mixed", "input": str(folder / "nir.csv"), "columns": bands},
                    {**source, "id": "snp", "role": "features", "input": str(folder / "snp.csv"), "columns": [{"role": "features", "select": ["m1", "m2", "m3"]}]}],
    })


def test_a_recipe_reads_the_sources_by_their_id(tmp_path: Path) -> None:
    data = _dataset(tmp_path / "data", 0).get_dataset_at(0)
    named = nirs4all.run(_recipe(("nir", "snp")), data, workspace_path=tmp_path / "named", verbose=0)
    data.source_ids = []
    counted = nirs4all.run(_recipe(("source_0", "source_1")), data, workspace_path=tmp_path / "counted", verbose=0)
    assert named.cv_best_score == counted.cv_best_score


@pytest.mark.parametrize("names", [("nir", "typo"), ("source_0", "source_1")], ids=["unknown", "positions"])
def test_a_wrong_name_is_refused_with_the_names_of_the_dataset(names: tuple[str, str], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='names of the branch must be the sources of the dataset; without steps: .*"snp"'):
        nirs4all.run(_recipe(names), _dataset(tmp_path / "data", 0), workspace_path=tmp_path / "workspace", verbose=0)
