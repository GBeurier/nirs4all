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
from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.sklearn.classifier import NIRSPipelineClassifier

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
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows, verbose=0).y_pred, _expected("1.10.0", f"{name}/y_pred"))


def test_a_transferred_model_of_1_10_predicts_and_retrains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recipe in the archive holds frozen transforms. A full retrain must learn them again."""
    monkeypatch.chdir(tmp_path)
    archive, rows = ROOT / "1.10.0" / "transferred.n4a", make.new_rows({})
    _assert_same(nirs4all.predict(archive, rows, verbose=0).y_pred, _expected("1.10.0", "transferred/y_pred"))
    with nirs4all.retrain(archive, make.RETRAIN_DATA, verbose=0, save_charts=False) as result:
        again = result.export(tmp_path / "again.n4a")
    _assert_same(nirs4all.predict(again, rows, verbose=0).y_pred, _expected("1.10.0", "transferred/retrained"))


def test_a_multimodal_archive_of_1_10_predicts_the_same_values() -> None:
    rows = _load(EXAMPLES / "02_data_handling" / "U07_multimodal.py").make_cohort(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "multimodal_early_fusion.n4a", rows, verbose=0)
    _assert_same(result.y_pred, _expected("1.10.0", "multimodal_early_fusion/y_pred"))


@pytest.mark.torch
def test_a_torch_stack_of_1_10_predicts_the_same_values() -> None:
    pytest.importorskip("torch")
    rows = _load(EXAMPLES / "04_models" / "U24_structural_hpo_torch.py").make_dataset(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "torch_late_fusion.n4a", rows, verbose=0)
    _assert_same(result.y_pred, _expected("1.10.0", "torch_late_fusion/y_pred"))


@pytest.mark.parametrize("name", make.FORMER)
def test_archives_of_the_former_engine_predict_the_same_values(name: str) -> None:
    options = make.FORMER[name][1]
    archive, rows = ROOT / "1.6.1" / f"{name}.n4a", make.new_rows(options)
    with BundleLoader(archive) as bundle:
        _assert_same(bundle.predict(rows), _expected("1.6.1", f"{name}/y_pred"))
    if "target" in options:
        _assert_same(NIRSPipelineClassifier.from_bundle(archive).predict_proba(rows), _expected("1.6.1", f"{name}/proba"))


def test_refusals_name_the_exporting_version() -> None:
    rows = make.new_rows({})
    with pytest.raises(RtError, match=r"nirs4all 1\.6\.1 exported it.*BundleLoader"):
        nirs4all.predict(ROOT / "1.6.1" / "former_features_and_predictions.n4a", rows, verbose=0)
    with pytest.raises(RtError, match=r"did not record its version \(2026-.*BundleLoader"):
        nirs4all.predict(ROOT / "1.6.1" / "former_single_model.n4a", rows, verbose=0)
    with pytest.raises(ValueError, match=r"exported by nirs4all 1\.6\.1.*MultiplicativeScatterCorrection"):
        nirs4all.predict(ROOT / "1.6.1" / "removed_operator.n4a", rows, verbose=0)
