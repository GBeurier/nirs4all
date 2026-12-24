"""Measure installed booster providers without fitting or loading host state."""

import os
import shutil
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import patch

import nirs4all_core
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml import general_archive, host_dependencies, host_workspace
from nirs4all.pipeline.dagml.host_dependencies import component_provider, provider_files, runtime_inventory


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


def _measures(core):
    return sum(call.args[1] == "runtime_inventory" for call in core.call_args_list)


def test_files_are_hashed_again_only_after_a_change(tmp_path):
    interpreter, library = tmp_path / "python", tmp_path / "library.so"
    interpreter.write_bytes(b"interpreter")
    library.write_bytes(b"release 1")
    files = {"runtime": "python", "executable": str(interpreter), "components": [{"id": "library", "path": str(library)}]}
    project = tmp_path / "project"
    nirs4all_core.native_workspace(project, "create", project_id="trial")
    with patch.object(nirs4all_core, "native_workspace", wraps=nirs4all_core.native_workspace) as core:
        first = runtime_inventory(project, files)
        assert runtime_inventory(project, files) == first
        assert _measures(core) == 1

        # Another library of the same size and date takes the place of the first one.
        before = library.stat()
        other = tmp_path / "other.so"
        other.write_bytes(b"release 2")
        os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
        other.replace(library)
        changed = runtime_inventory(project, files)
        assert _measures(core) == 2
        assert changed["lock"]["components"] != first["lock"]["components"]
        assert changed["lock"]["executable"] == first["lock"]["executable"]


def test_run_hashes_its_files_once_and_names_a_file_replaced_during_the_fit(tmp_path, monkeypatch):
    module = tmp_path / "general_archive.py"
    shutil.copyfile(general_archive.__file__, module)
    monkeypatch.setattr(general_archive, "__file__", str(module))
    x = np.random.default_rng(3).normal(size=(24, 5))

    def run():
        return nirs4all.run([KFold(2), Ridge()], (x, x[:, 0]), workspace_path=tmp_path / "project", save_charts=False, verbose=0)

    with patch.object(nirs4all_core, "native_workspace", wraps=nirs4all_core.native_workspace) as core:
        run().close()
        run().close()
        assert _measures(core) == 1

        fit = Ridge.fit

        def replace_during_fit(self, *args, **kwargs):
            module.write_text("# Another release", encoding="utf-8")
            return fit(self, *args, **kwargs)

        monkeypatch.setattr(Ridge, "fit", replace_during_fit)
        with pytest.warns(UserWarning, match="changed during the training: .*general_archive.py"):
            run().close()
        assert _measures(core) == 2


@pytest.mark.parametrize(("change", "alphas"), [("saved", [1.0, 5.0]), ("removed", [1.0])])
def test_every_recipe_is_stored_when_the_user_changes_his_code_during_the_training(tmp_path, monkeypatch, change, alphas):
    """The class is loaded. The stored runs describe its file as it was at the start, so a later process sees that the file changed."""
    source = tmp_path / "n4a_user_model.py"
    before = "from sklearn.linear_model import Ridge\n\n\nclass Mine(Ridge):\n    pass\n"
    source.write_text(before, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "n4a_user_model", raising=False)
    mine = import_module("n4a_user_model").Mine
    fit = Ridge.fit

    def change_during_fit(self, *args, **kwargs):
        if source.exists():
            source.unlink() if change == "removed" else source.write_text(before + "# A comment", encoding="utf-8")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", change_during_fit)
    x = np.random.default_rng(3).normal(size=(24, 5))
    recipes = [[KFold(2), mine(alpha=alpha)] for alpha in alphas]
    with pytest.warns(UserWarning) as caught:
        result = nirs4all.run(recipes, (x, x[:, 0]), workspace_path=tmp_path / "project", save_charts=False, verbose=0)
    said = [str(item.message) for item in caught if "changed during the training" in str(item.message)]
    assert len(said) == 1 and str(source) in said[0]
    with result:
        chains = {row["chain_id"] for row in result.predictions.filter_predictions(fold_id="final")}
    assert len(chains) == len(alphas)
    monkeypatch.setattr(host_workspace, "_live", {})  # As in a new process.

    def predict(chain):
        return nirs4all.predict(chain_id=chain, workspace_path=tmp_path / "project", data=x[:3], trust_host_state=True)

    for chain in chains:
        with pytest.raises(ValueError, match="your module 'n4a_user_model'"):
            predict(chain)
    source.write_text(before, encoding="utf-8")
    assert {len(predict(chain).y_pred) for chain in chains} == {3}


def test_installed_packages_are_read_again_only_after_an_installation(tmp_path, monkeypatch):
    def install(name, version):
        folder = tmp_path / f"{name}-{version}.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "__init__.py").touch()
        (folder / "RECORD").write_text(f"{name}/__init__.py,,\n{folder.name}/METADATA,,\n", encoding="utf-8")
        # Two installations of this test can fall in one tick of the file clock.
        install.date += 10**9
        os.utime(tmp_path, ns=(install.date, install.date))
        return folder

    def owners():
        return host_dependencies._read_owners(host_dependencies._package_folders())

    install.date = 10**18
    first = install("n4a_first", "1.0")
    monkeypatch.syspath_prepend(tmp_path)
    with (patch.object(host_dependencies, "distribution", wraps=host_dependencies.distribution) as files,
          patch.object(host_dependencies, "packages_distributions", wraps=host_dependencies.packages_distributions) as packages):
        for _ in range(3):
            assert provider_files(["python-package:n4a_first"]) == {"python-package:n4a_first": str(first / "METADATA")}
            assert owners()["n4a_first"] == ["n4a_first"]
        assert (files.call_count, packages.call_count) == (1, 1)

        # A notebook installs a package, then another version of the first one.
        assert "n4a_second" not in owners()
        second = install("n4a_second", "1.0")
        assert owners()["n4a_second"] == ["n4a_second"]
        assert provider_files(["python-package:n4a_second"]) == {"python-package:n4a_second": str(second / "METADATA")}
        shutil.rmtree(first)
        newer = install("n4a_first", "2.0")
        assert provider_files(["python-package:n4a_first"]) == {"python-package:n4a_first": str(newer / "METADATA")}
