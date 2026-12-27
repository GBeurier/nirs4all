"""Archives exported by published versions still predict what those versions predicted.

``tests/fixtures/published_archives/make_archives.py`` made the archives with the published
packages. ``expected.npz`` holds the predictions of the exporting version. Never replace it with
values of the current version: a difference here is a regression.
"""

import importlib.util
import json
import zlib
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest

import nirs4all
from nirs4all import archive_1_10
from nirs4all.data.dataset import SpectroDataset

ROOT = Path(__file__).parents[1] / "fixtures" / "published_archives"


def _load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"published_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load(ROOT / "make_archives.py")
cohorts = _load(ROOT / "cohorts.py")


def _expected(version: str, name: str) -> np.ndarray:
    with np.load(ROOT / version / "expected.npz") as values:
        return values[name]


def _assert_same(actual: Any, expected: np.ndarray) -> None:
    actual = np.asarray(actual)
    if expected.dtype.kind == "U":
        assert actual.astype(str).tolist() == expected.tolist()
    else:
        # The models compute in float32, whose last digit depends on the CPU.
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("name", make.DAG)
def test_archives_of_1_10_predict_the_same_values(name: str) -> None:
    rows = make.new_rows(make.DAG[name][1])
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows).y_pred, _expected("1.10.0", f"{name}/y_pred"))


def test_a_transferred_model_of_1_10_predicts_the_same_values() -> None:
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / "transferred.n4a", make.new_rows({})).y_pred, _expected("1.10.0", "transferred/y_pred"))


@pytest.mark.parametrize("name", ["aom_regressor", "aom_role", "bipls", "sweep_aom", "sweep_robust", "sweep_cppls", "tuned_branches"])
def test_the_models_of_n4m_in_1_10_predict(name: str) -> None:
    """The exporting version stored no predictions of these models. They follow the target of the rows."""
    rows = make.wide_spectra(2)[: make.NEW]
    assert np.corrcoef(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows).y_pred, rows[:, [5, 20]] @ [3, -2])[0, 1] > 0.98


def test_a_multimodal_archive_of_1_10_predicts_the_same_values() -> None:
    rows = cohorts.four_modalities(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "multimodal_early_fusion.n4a", rows)
    _assert_same(result.y_pred, _expected("1.10.0", "multimodal_early_fusion/y_pred"))


@pytest.mark.torch
def test_a_torch_stack_of_1_10_predicts_the_same_values() -> None:
    pytest.importorskip("torch")
    rows = cohorts.four_small_sources(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "torch_late_fusion.n4a", rows)
    _assert_same(result.y_pred[:, None], _expected("1.10.0", "torch_late_fusion/y_pred"))


def test_1_10_archives_predict_only() -> None:
    archive = ROOT / "1.10.0" / "preprocessing.n4a"
    for call in (lambda: nirs4all.retrain(archive, make.RETRAIN_DATA), lambda: nirs4all.explain(archive, make.new_rows({})), lambda: nirs4all.load_session(archive)):
        with pytest.raises(ValueError, match="nirs4all 1.11 or later"):
            call()


def test_a_missing_metadata_column_is_named() -> None:
    with pytest.raises(ValueError, match="needs the metadata column 'site'"):
        nirs4all.predict(ROOT / "1.10.0" / "model_per_site.n4a", make.new_rows({}))


def test_a_changed_model_of_1_10_is_refused(tmp_path: Path) -> None:
    changed = tmp_path / "changed.n4a"
    with ZipFile(ROOT / "1.10.0" / "scaled_target.n4a") as source, ZipFile(changed, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            target.writestr(name, zlib.compress(zlib.decompress(content), 1) if name.endswith(".joblib") and content[:1] == b"x" else content + b" " * name.endswith(".joblib"))
    with pytest.raises(ValueError, match="is not the one that nirs4all wrote"):
        nirs4all.predict(changed, np.zeros((2, 5)))


@pytest.mark.parametrize(("needed", "message"), [
    ({"dependencies": {"numpy": "999.0"}}, "needs numpy 999.0 or later, and this environment has 2"),
    ({"dependencies": {"numpy": "1.0", "nirs4all": "0.1-other", "no-such-package": "1.0"}}, "needs no-such-package 1.0 or later, and this environment has no such package"),
    ({"dependencies": {"cloudpickle": "0.1"}, "python": "3.4.1"}, "needs Python 3.4.1"),
])
def test_an_archive_of_1_10_names_the_package_it_needs_before_its_models_are_loaded(
    needed: dict[str, Any], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = tmp_path / "changed.n4a"
    with ZipFile(ROOT / "1.10.0" / "multimodal_early_fusion.n4a") as source, ZipFile(changed, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name == archive_1_10.MANIFEST:
                manifest = json.loads(content)
                manifest["multimodal_host"] |= needed
                content = json.dumps(manifest).encode()
            target.writestr(name, content)
    monkeypatch.setattr(archive_1_10._Reader, "load", lambda self: pytest.fail("the models were loaded"))
    with pytest.raises(ImportError, match=message):
        nirs4all.predict(changed, cohorts.four_modalities(29, prediction=True))
