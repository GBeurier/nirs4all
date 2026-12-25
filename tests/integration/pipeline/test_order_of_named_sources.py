"""New data that names its sources is read by name. The expected values are those of scikit-learn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset

pytestmark = pytest.mark.sklearn

RECIPES = {
    "joined": [KFold(3), {"merge_sources": "concat"}, Ridge()],
    "by_source": [
        KFold(3), {"branch": {"by_source": True, "steps": {"source_0": [StandardScaler()], "source_1": [MinMaxScaler()]}}},
        {"merge": {"sources": "concat"}}, Ridge(),
    ],
}


def _values(seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Two sources of one width without band names: only the names of the sources tell them apart."""
    rng = np.random.default_rng(seed)
    nir, snp = rng.normal(size=(30, 4)), 5 + 2 * rng.normal(size=(30, 4))
    return {"nir": nir, "snp": snp}, nir[:, 0] - 2 * snp[:, 1] + rng.normal(scale=0.1, size=30)


def _dataset(seed: int, order: tuple[str, ...] = ("nir", "snp"), names: tuple[str, ...] | None = None) -> SpectroDataset:
    sources, y = _values(seed)
    dataset = SpectroDataset("two")
    dataset.add_samples([sources[name] for name in order], {"partition": "train"})
    dataset.add_targets(y)
    dataset.source_ids = list(order if names is None else names)
    return dataset


def _by_hand(recipe: str, train: int, new: int) -> np.ndarray:
    (fitted, y), (read, _) = _values(train), _values(new)
    if recipe == "by_source":
        scalers = {"nir": StandardScaler().fit(fitted["nir"]), "snp": MinMaxScaler().fit(fitted["snp"])}
        fitted, read = ({name: scalers[name].transform(table[name]) for name in scalers} for table in (fitted, read))
    model = Ridge().fit(np.hstack([fitted["nir"], fitted["snp"]]), y)
    return model.predict(np.hstack([read["nir"], read["snp"]]))


@pytest.fixture(params=RECIPES)
def model(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, Path, dict[str, Any]]:
    archive = tmp_path / "model.n4a"
    with nirs4all.run(RECIPES[request.param], _dataset(0), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        result.export(archive)
        return request.param, archive, {"chain_id": result.best_final["chain_id"], "workspace_path": tmp_path / "ws"}


def test_sources_in_another_order_give_the_same_predictions(model: tuple[str, Path, dict[str, Any]]) -> None:
    recipe, archive, stored = model
    expected = _by_hand(recipe, 0, 1)
    for order in (("nir", "snp"), ("snp", "nir")):
        data = _dataset(1, order)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, data, verbose=0).y_pred), expected, atol=1e-4)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(stored, data, trust_host_state=True, verbose=0).y_pred), expected, atol=1e-4)
        assert data.source_ids == list(order)


def test_a_retraining_reads_the_sources_by_name(model: tuple[str, Path, dict[str, Any]], tmp_path: Path) -> None:
    recipe, archive, _ = model
    with nirs4all.retrain(archive, _dataset(1, ("snp", "nir")), save_charts=False, verbose=0) as result:
        result.export(tmp_path / "again.n4a")
    predicted = nirs4all.predict(tmp_path / "again.n4a", _dataset(2), verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(predicted), _by_hand(recipe, 1, 2), atol=1e-4)


def test_a_name_at_another_place_beside_an_unknown_one_is_refused(model: tuple[str, Path, dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match=r"trained on the sources \['nir', 'snp'\], and the new data has \['mir', 'nir'\]"):
        nirs4all.predict(model[1], _dataset(1, names=("mir", "nir")), verbose=0)


def test_one_other_name_gives_a_warning(model: tuple[str, Path, dict[str, Any]]) -> None:
    with pytest.warns(UserWarning, match=r"the new data has \['nir', 'mir'\]. The sources are read by position"):
        predicted = nirs4all.predict(model[1], _dataset(1, names=("nir", "mir")), verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(predicted), _by_hand(model[0], 0, 1), atol=1e-4)


@pytest.mark.parametrize("names", [(), ("test_x_0", "test_x_1")])
@pytest.mark.filterwarnings("error:The model was trained on the sources")
def test_data_without_names_of_its_own_is_read_by_position(model: tuple[str, Path, dict[str, Any]], names: tuple[str, ...]) -> None:
    predicted = nirs4all.predict(model[1], _dataset(1, names=names), verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(predicted), _by_hand(model[0], 0, 1), atol=1e-4)


def test_files_without_an_id_are_read_in_their_order(tmp_path: Path) -> None:
    def files(folder: str, seed: int, part: str) -> DatasetConfigs:
        sources, y = _values(seed)
        (tmp_path / folder).mkdir()
        paths = []
        for name, table in {**sources, "y": y[:, None]}.items():
            paths.append(str(tmp_path / folder / f"{folder}_{name}.csv"))
            header = ";".join(["y"] if name == "y" else [str(1000 + band) for band in range(table.shape[1])])
            np.savetxt(paths[-1], table, delimiter=";", header=header, comments="")
        return DatasetConfigs.from_io({f"{part}_x": paths[:2], f"{part}_y": paths[2]})

    with nirs4all.run(RECIPES["joined"], files("cal", 0, "train"), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        result.export(tmp_path / "model.n4a")
    predicted = nirs4all.predict(tmp_path / "model.n4a", files("new", 1, "test"), verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(predicted), _by_hand("joined", 0, 1), atol=1e-4)


def _files(folder: Path, seed: int, order: tuple[str, ...]) -> DatasetConfigs:
    """The same two sources in files, given to IO in this order."""
    sources, y = _values(seed)
    folder.mkdir(exist_ok=True)
    declared = {}
    for name, table in sources.items():
        columns = [f"{name}{band}" for band in range(4)]
        rows = [",".join(["sample", *columns, "y"]), *(",".join(map(str, [f"S{row}", *values, y[row]])) for row, values in enumerate(table))]
        (folder / f"{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        roles: list[dict[str, Any]] = [{"role": "features", "select": columns}]
        roles += [{"role": "targets", "select": ["y"]}] if name == "nir" else [{"role": "ignore", "select": ["y"]}]
        declared[name] = {"id": name, "kind": "table", "key": "sample", "role": "mixed", "params": {"delimiter": ","}, "input": str(folder / f"{name}.csv"), "columns": roles}
    return DatasetConfigs.from_io({"schema_version": 1, "name": "two", "sample_index": {"by": "id", "key": "sample"}, "sources": [declared[name] for name in order]})


def test_files_in_another_order_give_the_same_predictions(tmp_path: Path) -> None:
    data = _files(tmp_path / "train", 0, ("nir", "snp"))
    if not data.get_dataset_at(0).source_ids:
        pytest.skip("this version of nirs4all-io does not give the names of the sources")
    with nirs4all.run(RECIPES["joined"], data, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        result.export(tmp_path / "model.n4a")
    for order in (("nir", "snp"), ("snp", "nir")):
        predicted = nirs4all.predict(tmp_path / "model.n4a", _files(tmp_path / "new", 1, order), verbose=0).y_pred
        np.testing.assert_allclose(np.ravel(predicted), _by_hand("joined", 0, 1), atol=1e-4)
