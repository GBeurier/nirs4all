"""A recipe names a source by its id in the IO specification or by its position, with the same results."""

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
from nirs4all.pipeline.dagml.envelope import resolve_source_names

pytestmark = pytest.mark.sklearn

POSITIONS, IDS = ("source_0", "source_1"), ("nir", "snp")


def _by_source(names: Any, first: list[Any], second: list[Any]) -> dict[str, Any]:
    return {"branch": {"by_source": True, "steps": dict(zip(names, (first, second), strict=True))}}


RECIPES = {
    "stacked": lambda names: [KFold(3), _by_source(names, [StandardScaler(), Ridge()], [MinMaxScaler(), Ridge(3.0)]), {"merge": "predictions"}, {"model": Ridge()}],
    "prepared": lambda names: [KFold(3), _by_source(names, [StandardScaler()], [MinMaxScaler()]), {"merge": {"sources": {"sources": list(names)}}}, Ridge()],
    "merged": lambda names: [KFold(3), {"merge_sources": {"strategy": "concat", "sources": list(names)}}, Ridge()],
    "branches": lambda names: [KFold(3), {"branch": {
        "a": [_by_source(names, [StandardScaler()], [MinMaxScaler()]), {"merge": {"sources": "concat"}}, Ridge()],
        "b": [_by_source(names, [MinMaxScaler()], [StandardScaler()]), {"merge": {"sources": "concat"}}, Ridge()],
    }}],
}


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


def _rows(result: Any) -> list[Any]:
    keys = ("config_name", "branch_name", "partition", "fold_id", "val_score", "y_pred")
    return [[np.asarray(row[key]).tolist() if key == "y_pred" else row.get(key) for key in keys] for row in result.predictions.filter_predictions(load_arrays=True)]


@pytest.mark.parametrize("recipe", RECIPES)
def test_ids_and_positions_give_the_same_run_file_and_workspace(recipe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data, new = _dataset(tmp_path / "data", 0), _dataset(tmp_path / "new", 1)
    outcomes = []
    for names in (POSITIONS, IDS):
        workspace, archive = tmp_path / names[0], tmp_path / f"{names[0]}.n4a"
        with nirs4all.run(RECIPES[recipe](names), data, workspace_path=workspace, save_charts=False, verbose=0) as result:
            rows, selected = _rows(result), {"chain_id": result.best_final["chain_id"], "workspace_path": workspace}
            result.export(archive)
        reopened = nirs4all.predict(selected, new, trust_host_state=True, verbose=0).y_pred
        from_file = nirs4all.predict(archive, new, verbose=0).y_pred
        np.testing.assert_array_equal(reopened, from_file)
        with nirs4all.retrain(archive, new, save_charts=False, verbose=0) as retrained:
            assert not np.array_equal(_rows(retrained)[0][-1], rows[0][-1])
            with zipfile.ZipFile(archive) as members:
                outcomes.append((rows, np.asarray(from_file).tolist(), _rows(retrained), json.loads(members.read("train_pipeline.json"))))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("names", [("nir", "typo"), ("nir", "source_0")], ids=["unknown", "twice"])
def test_a_wrong_name_is_refused_with_the_accepted_names(names: tuple[str, str], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"nir \(or source_0\), snp \(or source_1\)"):
        nirs4all.run(RECIPES["stacked"](names), _dataset(tmp_path / "data", 0), workspace_path=tmp_path / "workspace", verbose=0)


def test_an_id_that_looks_like_a_position() -> None:
    dataset = SpectroDataset("two")
    dataset.add_samples([np.zeros((3, 2)), np.zeros((3, 4))], {"partition": "train"})
    dataset.source_ids = ["source_1", "source_2"]
    named = resolve_source_names([_by_source(["source_1", "source_2"], [1], [2])], dataset)
    assert named == [_by_source(POSITIONS, [1], [2])]
    recipe = [_by_source(["source_1", "source_0"], [2], [1]), {"rep_to_sources": "plant"}, {"merge_sources": {"sources": ["source_0", "source_5"]}}]
    assert resolve_source_names(recipe, dataset) is recipe
