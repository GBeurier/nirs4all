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


def test_a_dataset_pickled_by_1_10_gives_the_rows_to_predict() -> None:
    """1.10.0 had no declared identities, no groups column and no roles of the validation rows."""
    rows = SpectroDataset("rows")
    rows.add_samples(make.new_rows({}), {"partition": "test"})
    later = {"_identity_columns", "_groups_column", "_validation_measures", "_regressors_choose_class"}
    published = SpectroDataset.__new__(SpectroDataset)
    published.__setstate__({name: value for name, value in vars(rows).items() if name not in later})
    result = nirs4all.predict(ROOT / "1.10.0" / "preprocessing.n4a", published, verbose=0)
    _assert_same(result.y_pred, _expected("1.10.0", "preprocessing/y_pred"))


def test_a_transferred_model_of_1_10_predicts_and_retrains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recipe in the archive holds frozen transforms. A full retrain must learn them again."""
    monkeypatch.chdir(tmp_path)
    archive, rows = ROOT / "1.10.0" / "transferred.n4a", make.new_rows({})
    _assert_same(nirs4all.predict(archive, rows, verbose=0).y_pred, _expected("1.10.0", "transferred/y_pred"))
    with nirs4all.retrain(archive, make.RETRAIN_DATA, verbose=0, save_charts=False) as result:
        again = result.export(tmp_path / "again.n4a")
    _assert_same(nirs4all.predict(again, rows, verbose=0).y_pred, _expected("1.10.0", "transferred/retrained"))


def test_branches_without_a_merge_of_1_10_retrain_every_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The archive predicts with the best branch. Its recipe holds both."""
    monkeypatch.chdir(tmp_path)
    with nirs4all.retrain(ROOT / "1.10.0" / "branches_without_merge.n4a", make.RETRAIN_DATA, verbose=0, save_charts=False) as result:
        assert {row["branch_name"] for row in result.predictions.filter_predictions() if row["fold_id"] == "final"} == {"a", "b"}
        again = result.export(tmp_path / "again.n4a")
    _assert_same(nirs4all.predict(again, make.new_rows({}), verbose=0).y_pred, _expected("1.10.0", "branches_without_merge/retrained"))


@pytest.mark.parametrize("name", ["aom_regressor", "aom_role", "bipls", "sweep_aom", "sweep_robust", "sweep_cppls", "tuned_branches"])
def test_a_retrain_keeps_the_defaults_that_n4m_had_in_1_10(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recipe in the archive names the class only, or the archive of a sweep holds a model of 1.10. The present defaults give another model."""
    monkeypatch.chdir(tmp_path)
    with nirs4all.retrain(ROOT / "1.10.0" / f"{name}.n4a", make.WIDE_RETRAIN_DATA, verbose=0, save_charts=False) as result:
        assert result.cv_best_score == pytest.approx(float(_expected("1.10.0", f"{name}/rmsecv")), rel=1e-5, nan_ok=True)  # The model of a sweep has no folds.
        again = result.export(tmp_path / "again.n4a")
    _assert_same(nirs4all.predict(again, make.wide_spectra(2)[: make.NEW], verbose=0).y_pred, _expected("1.10.0", f"{name}/retrained"))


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
    with pytest.raises(ValueError, match=r"saved by nirs4all 1\.6\.1.*MultiplicativeScatterCorrection"):
        nirs4all.predict(ROOT / "1.6.1" / "removed_operator.n4a", rows, verbose=0)
