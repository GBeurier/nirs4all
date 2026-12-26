"""Archives exported by published versions still predict what those versions predicted.

``tests/fixtures/published_archives/make_archives.py`` made the archives with the published
packages. ``expected.npz`` holds the predictions of the exporting version. Never replace it with
values of the current version: a difference here is a regression.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import nirs4all
from nirs4all.data.dataset import SpectroDataset

ROOT = Path(__file__).parents[1] / "fixtures" / "published_archives"
EXAMPLES = Path(__file__).parents[2] / "examples" / "user"


def _load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"published_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load(ROOT / "make_archives.py")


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
    rows = _load(EXAMPLES / "02_data_handling" / "U07_multimodal.py").make_cohort(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "multimodal_early_fusion.n4a", rows)
    _assert_same(result.y_pred, _expected("1.10.0", "multimodal_early_fusion/y_pred"))


@pytest.mark.torch
def test_a_torch_stack_of_1_10_predicts_the_same_values() -> None:
    pytest.importorskip("torch")
    rows = _load(EXAMPLES / "04_models" / "U24_structural_hpo_torch.py").make_dataset(29, prediction=True)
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
