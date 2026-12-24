"""Models of a workspace open after an update of the installed packages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import distribution, version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml import host_workspace

TRANSFORM = """from sklearn.base import BaseEstimator, TransformerMixin


class Scale(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X * 2
"""
COMMON = """import json, sys, warnings
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import nirs4all
from own_transform import Scale

rng = np.random.default_rng(5)
X, query = rng.normal(size=(40, 6)), rng.normal(size=(7, 6))
y = X[:, 0] - X[:, 3]
"""
TRAIN = COMMON + """
runs = {}
for name, steps in {
    "ridge": [KFold(4), Ridge()], "own": [Scale(), KFold(4), Ridge()],
    "ranked": [KFold(4), {"model": Ridge, "_grid_": {"alpha": [0.01, 1.0, 1000.0]}}],
}.items():
    refit = {"top_k": 2} if name == "ranked" else True
    with nirs4all.run(steps, (X, y), workspace_path="project", refit=refit, verbose=0, save_charts=False) as result:
        (dataset,) = result.per_dataset.values()
        runs[name] = dataset["run_id"]
        result.export(f"{name}.n4a")
json.dump(runs, open("runs.json", "w"))
"""
# Prints for each request the predictions or the error, and the warnings about the installation.
REOPEN = COMMON + """
runs = json.load(open("runs.json"))
trust = {"trust_host_state": True, "verbose": 0}

def predict(name):
    return nirs4all.predict(chain_id=runs[name], workspace_path="project", data=query, **trust)

def retrain(name):
    source = {"chain_id": runs[name], "workspace_path": "project"}
    with nirs4all.retrain(source, (X, y), mode="full", save_charts=False, **trust) as result:
        result.export("again.n4a")
    return nirs4all.predict("again.n4a", query, verbose=0)

def exported(name):
    from nirs4all.workspace.store import WorkspaceStore

    with WorkspaceStore.open_readonly("project") as store:
        store.export_chain(runs[name], "chain.n4a")
    return nirs4all.predict("chain.n4a", query, verbose=0)

answers = {}
for request in sys.argv[1:]:
    call, name = request.split(":")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            answer = {"values": np.ravel({"predict": predict, "retrain": retrain, "export": exported}[call](name).y_pred).tolist()}
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
    answer["warnings"] = [str(item.message) for item in caught if "saved model was trained" in str(item.message)]
    answers[request] = answer
print(json.dumps(answers))
"""


def _python(directory: Path, script: str, *arguments: str, path: tuple[Path, ...] = ()) -> str:
    entries = [*map(str, path), str(directory), str(Path(nirs4all.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, entries)), "N4A_DAGML_INPROCESS": "1",
                   "PYTHONDONTWRITEBYTECODE": "1", "NIRS4ALL_WORKSPACE": str(directory / "active")}
    done = subprocess.run([sys.executable, "-c", script, *arguments], cwd=directory, env=environment, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def _reopen(directory: Path, *requests: str, path: tuple[Path, ...] = ()) -> dict[str, dict[str, Any]]:
    return dict(json.loads(_python(directory, REOPEN, *requests, path=path).strip().splitlines()[-1]))


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("trained")
    (directory / "own_transform.py").write_text(TRANSFORM)
    _python(directory, TRAIN)
    return directory


@pytest.fixture
def project(trained: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(trained, tmp_path / "copy"))


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    """Predictions of scikit-learn alone."""
    rng = np.random.default_rng(5)
    x, query = rng.normal(size=(40, 6)), rng.normal(size=(7, 6))
    y = x[:, 0] - x[:, 3]
    errors = {alpha: np.sqrt(np.mean(np.concatenate([
        Ridge(alpha=alpha).fit(x[train], y[train]).predict(x[test]) - y[test] for train, test in KFold(4).split(x)]) ** 2)) for alpha in (0.01, 1.0, 1000.0)}
    return {"ridge": Ridge().fit(x, y).predict(query), "own": Ridge().fit(x * 2, y).predict(query * 2),
            "ranked": Ridge(alpha=min(errors, key=errors.__getitem__)).fit(x, y).predict(query)}


def _updated_sdk(directory: Path) -> Path:
    package = Path(nirs4all.__file__).resolve().parent
    shutil.copytree(package, directory / "nirs4all", ignore=shutil.ignore_patterns("__pycache__"))
    return directory


def _check(answers: dict[str, dict[str, Any]], reference: dict[str, np.ndarray], named: str | None) -> None:
    for request, answer in answers.items():
        assert "error" not in answer, (request, answer)
        np.testing.assert_allclose(answer["values"], reference[request.split(":")[1]], atol=2e-6, err_msg=request)
        if named is None or request.startswith("export"):
            assert answer["warnings"] == [], request
        else:
            (message,) = answer["warnings"]
            assert named in message


def test_the_same_installation_gives_no_warning(project: Path, reference: dict[str, np.ndarray]) -> None:
    _check(_reopen(project, "predict:ridge", "predict:own", "predict:ranked", "retrain:ridge", "export:ridge"), reference, None)


def test_models_open_after_an_update_of_nirs4all(project: Path, tmp_path: Path, reference: dict[str, np.ndarray]) -> None:
    sdk = _updated_sdk(tmp_path / "sdk")
    source = sdk / "nirs4all" / "__init__.py"
    current = f'__version__ = "{nirs4all.__version__}"'
    assert current in source.read_text()
    source.write_text(source.read_text().replace(current, '__version__ = "99.0.1"'))
    answers = _reopen(project, "predict:ridge", path=(sdk,))
    _check(answers, reference, f"nirs4all {nirs4all.__version__} -> 99.0.1")

    with (sdk / "nirs4all" / "pipeline" / "dagml" / "node_runner.py").open("a") as stream:
        stream.write("# corrected\n")
    answers = _reopen(project, "predict:ridge", "predict:own", "predict:ranked", "retrain:ridge", "retrain:own", "export:ridge", path=(sdk,))
    _check(answers, reference, f"nirs4all {nirs4all.__version__} -> 99.0.1")


def test_an_edited_sdk_file_is_named_without_a_version_change(project: Path, tmp_path: Path, reference: dict[str, np.ndarray]) -> None:
    sdk = _updated_sdk(tmp_path / "sdk")
    with (sdk / "nirs4all" / "pipeline" / "dagml" / "node_runner.py").open("a") as stream:
        stream.write("# corrected\n")
    _check(_reopen(project, "predict:ridge", path=(sdk,)), reference, f"nirs4all {nirs4all.__version__} (other files)")


def test_models_open_after_an_update_of_numpy(project: Path, tmp_path: Path, reference: dict[str, np.ndarray]) -> None:
    dist = distribution("numpy")
    old = f"numpy-{dist.version}.dist-info"
    new = tmp_path / "site" / "numpy-99.1.0.dist-info"
    new.mkdir(parents=True)
    (new / "METADATA").write_text(dist.read_text("METADATA").replace(f"Version: {dist.version}\n", "Version: 99.1.0\n", 1), encoding="utf-8")
    (new / "RECORD").write_text(dist.read_text("RECORD").replace(old, new.name))
    answers = _reopen(project, "predict:ridge", "retrain:ridge", "export:ridge", path=(new.parent,))
    _check(answers, reference, f"numpy {version('numpy')} -> 99.1.0")


def test_an_edited_transform_is_refused_and_named(project: Path, reference: dict[str, np.ndarray]) -> None:
    module = project / "own_transform.py"
    module.write_text(TRANSFORM.replace("X * 2", "X * 4"))
    answers = _reopen(project, "predict:own", "retrain:own", "predict:ridge")
    for request in ("predict:own", "retrain:own"):
        assert "'own_transform'" in answers[request]["error"] and str(module) in answers[request]["error"]
    _check({"predict:ridge": answers["predict:ridge"]}, reference, None)
    module.write_text(TRANSFORM)
    _check(_reopen(project, "predict:own"), reference, None)


def test_damaged_model_bytes_are_refused_after_an_update(project: Path, tmp_path: Path) -> None:
    sdk = _updated_sdk(tmp_path / "sdk")
    with (sdk / "nirs4all" / "pipeline" / "dagml" / "node_runner.py").open("a") as stream:
        stream.write("# corrected\n")
    run_id = json.loads((project / "runs.json").read_text())["ridge"]
    from nirs4all_core import native_workspace

    entry = next(run for run in native_workspace(project / "project", "list", read_only=True)["result"]["runs"] if run["run_id"] == run_id)
    (project / "project" / "objects" / entry["host_refit"]["sha256"]).write_bytes(b"damaged")
    assert "object_integrity" in _reopen(project, "predict:ridge", path=(sdk,))["predict:ridge"]["error"]


def test_a_missing_module_of_the_caller_is_named(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    changes = [{"id": "python-module:own_transform", "status": "missing", "trained": None, "installed": None}]
    monkeypatch.setattr("nirs4all_core.native_workspace", lambda *_, **__: {"result": {"package_sha256": "0" * 64, "changes": changes}})
    with pytest.raises(ValueError, match="'own_transform', which was not found"):
        host_workspace._match_installation(tmp_path, "run", [], {})
