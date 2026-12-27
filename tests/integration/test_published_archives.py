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

import nirs4all_core as core
import numpy as np
import pytest
from nirs4all_io import MultimodalDataset
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all import archive_1_10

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


@pytest.mark.parametrize("name", ["learned_target_bins", "native_target_bins"])
def test_new_measurements_have_the_classes_of_1_10(name: str) -> None:
    result = nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", make.new_rows({}))
    scoring = result.scoring_targets(make.MEASURED)
    np.testing.assert_array_equal(scoring["values"], _expected("1.10.0", f"{name}/scoring"))
    assert scoring["task_type"] == "multiclass_classification" and set(scoring["values"][scoring["validity_mask"]]) == {0, 1, 2}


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


@pytest.mark.parametrize("name", make.SOURCE_STACKS)
def test_the_models_of_1_10_on_named_sources_predict_the_same_values(name: str) -> None:
    rows = make.named_sources(False, **make.SOURCE_STACKS[name])
    _assert_same(nirs4all.predict(ROOT / "1.10.0" / f"{name}.n4a", rows).y_pred, _expected("1.10.0", f"{name}/y_pred"))


def test_a_model_of_1_10_finds_its_sources_by_name_and_needs_them_all() -> None:
    rows = make.named_sources(False)
    turned = MultimodalDataset(dict(reversed(rows.sources.items())), sample_ids=rows.sample_ids, partitions=["predict"] * len(rows), task_type="regression")
    for name in ("stacked_sources", "joined_named_sources"):
        path = ROOT / "1.10.0" / f"{name}.n4a"
        _assert_same(nirs4all.predict(path, turned).y_pred, _expected("1.10.0", f"{name}/y_pred"))
        with pytest.raises(ValueError, match="needs the source 'a' for each row, and 3 of the new rows lack it"):
            nirs4all.predict(path, make.named_sources(False, missing=True))
    with pytest.raises(ValueError, match="does not name the sources"):
        nirs4all.predict(ROOT / "1.10.0" / "stacked_branches.n4a", rows)


@pytest.mark.torch
def test_a_torch_stack_of_1_10_predicts_the_same_values() -> None:
    pytest.importorskip("torch")
    rows = cohorts.four_small_sources(29, prediction=True)
    result = nirs4all.predict(ROOT / "1.10.0" / "torch_late_fusion.n4a", rows)
    _assert_same(result.y_pred[:, None], _expected("1.10.0", "torch_late_fusion/y_pred"))


def test_the_files_of_the_native_engine_of_1_10_predict_the_same_values() -> None:
    rows, names = make.spectra(50, make.NEW), [f"new{at}" for at in range(make.NEW)]
    result = nirs4all.predict(ROOT / "1.10.0" / "native_engine.n4a", rows, sample_ids=names)
    _assert_same(result.y_pred, _expected("1.10.0", "native_engine/y_pred").ravel())
    assert result.sample_ids == names
    result = nirs4all.predict(ROOT / "1.10.0" / "canonical.n4a", {"record": make.record(rows, None, "predict"), "partition": "predict"})
    _assert_same(result.y_pred, _expected("1.10.0", "canonical/y_pred").ravel())
    assert result.sample_ids == [f"predict{at}" for at in range(make.NEW)]
    # The partition chooses rows among others.
    record = make.record(np.vstack([rows[::-1], rows]), None, "predict")
    record["dataset"]["partitions"]["values"][make.NEW:] = ["test"] * make.NEW
    result = nirs4all.predict(ROOT / "1.10.0" / "canonical.n4a", {"record": record, "partition": "test"})
    _assert_same(result.y_pred, _expected("1.10.0", "canonical/y_pred").ravel())
    assert result.sample_ids == [f"predict{at}" for at in range(make.NEW, 2 * make.NEW)]
    with pytest.raises(ValueError, match="unknown partition `train`"):
        nirs4all.predict(ROOT / "1.10.0" / "canonical.n4a", {"record": record, "partition": "train"})


@pytest.mark.parametrize("name", ["preprocessing", "native_engine"])
def test_a_session_of_a_1_10_archive_keeps_what_it_read(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.n4a"
    path.write_bytes((ROOT / "1.10.0" / f"{name}.n4a").read_bytes())
    session = nirs4all.load_session(path)
    path.write_bytes(b"another file")
    rows = make.new_rows({})
    models, start = [], core.FittedModel.__init__
    monkeypatch.setattr(core.FittedModel, "__init__", lambda self, *given: models.append(self) or start(self, *given))
    for _ in range(2):
        _assert_same(session.predict(rows).y_pred, _expected("1.10.0", f"{name}/y_pred").ravel())
    assert len(models) == (name == "native_engine")
    _assert_same(nirs4all.predict(session.save(tmp_path / "copy.n4a"), rows).y_pred, _expected("1.10.0", f"{name}/y_pred").ravel())
    with pytest.raises(ValueError, match="not a model"):
        nirs4all.load_session(path)


def test_inspection_loads_no_object_of_a_1_10_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nirs4all.archive_1_10._Reader", None)
    manifest = nirs4all.inspect_n4a(ROOT / "1.10.0" / "preprocessing.n4a")["readability"]["manifest"]
    assert "host/bundle_manifest.json" in {member["path"] for member in manifest["members"]}


def test_1_10_archives_predict_only() -> None:
    archive = ROOT / "1.10.0" / "preprocessing.n4a"
    for call in (lambda: nirs4all.retrain(archive, make.RETRAIN_DATA), lambda: nirs4all.explain(archive, make.new_rows({})), lambda: nirs4all.load_session(archive).retrain(make.RETRAIN_DATA)):
        with pytest.raises(ValueError, match="nirs4all 1.11 or later"):
            call()


def test_a_missing_metadata_column_is_named() -> None:
    with pytest.raises(ValueError, match="needs the metadata column 'site'"):
        nirs4all.predict(ROOT / "1.10.0" / "model_per_site.n4a", make.new_rows({}))


def test_a_changed_or_missing_model_of_1_10_is_refused_before_it_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nirs4all.archive_1_10._Reader.load", lambda self: pytest.fail("the model was loaded"))
    changed, lost, older, version_1_6 = (tmp_path / f"{name}.n4a" for name in ("changed", "lost", "older", "version_1_6"))
    with ZipFile(ROOT / "1.10.0" / "scaled_target.n4a") as source, ZipFile(changed, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            target.writestr(name, zlib.compress(zlib.decompress(content), 1) if name.endswith(".joblib") and content[:1] == b"x" else content + b" " * name.endswith(".joblib"))
    with ZipFile(changed) as source, ZipFile(lost, "w") as target:
        target.writestr("host/bundle_manifest.json", source.read("host/bundle_manifest.json"))
    with ZipFile(changed) as source, ZipFile(version_1_6, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name == "host/bundle_manifest.json":
                content = json.dumps(json.loads(content) | {"nirs4all_version": "1.6.1"}).encode()
            target.writestr(name, content)
    with ZipFile(older, "w") as target:
        target.writestr("artifacts/step_1.joblib", b"")
    for file, message in ((changed, "is not the one that nirs4all wrote"), (lost, r"lacks its fitted model `artifacts/step_\w+.joblib`"), (older, "older.n4a` is not a model file of nirs4all 1.10 or later"),
                          (version_1_6, "nirs4all 1.6.1 wrote .* Predict with the version that wrote it, or train again")):
        with pytest.raises(ValueError, match=message):
            nirs4all.predict(file, np.zeros((2, 5)))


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


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_the_archived_snv_and_derivative_keep_their_options_and_the_type_of_the_rows(kind: type) -> None:
    from scipy.signal import savgol_filter

    from nirs4all.archive_1_10.models import Smoothing, StandardNormalVariate

    def step(cls: type, **options: Any) -> Any:
        made = cls()
        vars(made).update(options)
        return made

    x = (np.cumsum(np.random.default_rng(3).normal(size=(9, 21)), axis=1) + 5).astype(kind)
    wide = x.astype(float)
    centre = lambda axis: (wide - wide.mean(axis, keepdims=True)) / wide.std(axis, ddof=1, keepdims=True)  # noqa: E731
    slope = savgol_filter(wide, 7, 2, deriv=1, delta=2.0, mode="interp")
    for made, expected in ((step(StandardNormalVariate, axis=1, with_mean=True, with_std=True, ddof=1), centre(1)),
                           (step(StandardNormalVariate, axis=0, with_mean=True, with_std=True, ddof=1), centre(0)),
                           (step(Smoothing, window_length=7, polyorder=2, deriv=1, delta=2.0), slope)):
        found = made.transform(x)
        assert found.dtype == kind
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-5 if kind is np.float32 else 1e-12)


class _Near:
    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(np.abs(X).mean(axis=1) < 1.0)


def test_the_router_of_a_1_10_archive_sends_each_row_to_its_branch() -> None:
    """The class is written with the fitted state of a file of 1.10 as its attributes."""
    from nirs4all.archive_1_10.models import CLASSES

    x = np.random.default_rng(42).normal(size=(12, 3)) * np.where(np.arange(12) % 3 == 0, 5.0, 0.5)[:, None]
    near, far = StandardScaler().fit(x), MinMaxScaler().fit(x)
    router = CLASSES["FilterRouter"]()
    vars(router).update(predicate_=_Near(), branches_=[[near], [far]], width_=3, dtype_=np.dtype(float))
    expected = np.where(_Near().get_mask(x)[:, None], near.transform(x), far.transform(x))
    np.testing.assert_allclose(router.transform(x), expected, rtol=1e-12)
    np.testing.assert_allclose(router.transform(x[:1]), expected[:1], rtol=1e-12)
