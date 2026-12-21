"""Measure installed booster providers without fitting or loading host state."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from nirs4all.pipeline.dagml.host_dependencies import component_provider, provider_files


def test_unknown_and_spoofed_boosters_do_not_trigger_imports(monkeypatch):
    spoofed = type("LGBMClassifier", (), {"__module__": "lightgbm.sklearn"})

    def forbid_import(name):
        pytest.fail(f"unexpected provider import: {name}")

    monkeypatch.setattr("nirs4all.pipeline.dagml.host_dependencies.import_module", forbid_import)
    assert component_provider(object()) is None
    assert component_provider(spoofed()) is None
    assert provider_files([]) == {}
    with pytest.raises(ValueError, match="Unsupported booster provider"):
        provider_files(["lightgbm", "importlib"])

    def missing_distribution(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("nirs4all.pipeline.dagml.host_dependencies.distribution", missing_distribution)
    with pytest.raises(ValueError, match="one installed wheel inventory.*catboost"):
        provider_files(["catboost"])


@pytest.mark.parametrize(
    ("name", "controller", "classifier", "regressor", "runtime"),
    [
        ("lightgbm", "lightgbm.sklearn", "LGBMClassifier", "LGBMRegressor", "lightgbm.basic"),
        ("xgboost", "xgboost.sklearn", "XGBClassifier", "XGBRegressor", "xgboost.core"),
        ("catboost", "catboost.core", "CatBoostClassifier", "CatBoostRegressor", "catboost.core"),
    ],
)
def test_installed_booster_reports_actual_runtime_files(name, controller, classifier, regressor, runtime, monkeypatch, tmp_path):
    pytest.importorskip(name)
    owner = import_module(controller)
    assert component_provider(getattr(owner, classifier)()) == name
    assert component_provider(getattr(owner, regressor)()) == name
    measured = provider_files(iter([name, name]))
    assert set(measured) == {f"{name}-metadata", f"{name}-controller", f"{name}-native"}
    assert measured[f"{name}-controller"] == str(Path(owner.__file__).resolve())
    assert all(Path(path).is_absolute() and Path(path).is_file() for path in measured.values())
    assert Path(measured[f"{name}-metadata"]).name == "METADATA"

    loaded = import_module(runtime)
    handle, attr = (loaded._catboost, "__file__") if name == "catboost" else (loaded._LIB, "_name")
    library = Path(getattr(handle, attr)).resolve()
    assert measured[f"{name}-native"] == str(library)
    print(name, import_module(name).__version__, measured)
    misplaced = tmp_path / library.name
    misplaced.write_bytes(b"not the recorded library")
    monkeypatch.setattr(handle, attr, str(misplaced))
    with pytest.raises(ValueError, match="differs from its wheel inventory"):
        provider_files([name])
