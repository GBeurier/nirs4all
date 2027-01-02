"""Release smoke tests refuse stale SDK code and package data."""

import importlib.util
import re
import tomllib
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/smoke_installed_package.py"
SPEC = importlib.util.spec_from_file_location("smoke_installed_package", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


@pytest.mark.parametrize(
    ("changed", "extra"),
    [
        pytest.param(None, None, id="matches"),
        pytest.param(None, "nirs4all/runner.py", id="removed-python"),
        pytest.param("nirs4all/__init__.py", None, id="changed-python"),
        pytest.param("nirs4all/data.json", "nirs4all/old-data.json", id="stale-data"),
    ],
)
def test_installed_wheel_payload_matches_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str | None, extra: str | None,
) -> None:
    source = tmp_path / "source"
    site = tmp_path / "site"
    (source / "nirs4all").mkdir(parents=True)
    (site / "nirs4all/__pycache__").mkdir(parents=True)
    payload = {"nirs4all/__init__.py": b"__all__ = []\n", "nirs4all/data.json": b'{"value":1}\n', "nirs4all/py.typed": b""}
    bytecode = "nirs4all/__pycache__/__init__.cpython-311.pyc"
    for path, contents in payload.items():
        (source / path).write_bytes(contents)
        (site / path).write_bytes(b"stale" if path == changed else contents)
    (site / bytecode).write_bytes(b"installer-generated")
    records = [*payload, bytecode, "nirs4all-1.11.0.dist-info/RECORD"]
    if extra:
        (site / extra).write_bytes(b"stale")
        records.append(extra)
    metadata = site / "nirs4all-1.11.0.dist-info"
    metadata.mkdir()
    (metadata / "RECORD").write_text("".join(f"{path},,\n" for path in records), encoding="utf-8")
    monkeypatch.setattr(smoke, "distribution", lambda _: PathDistribution(metadata))
    if not (changed or extra):
        smoke.check_installed_sdk_sources(source)
        return
    with pytest.raises(SystemExit) as exc:
        smoke.check_installed_sdk_sources(source)
    if extra:
        assert f"absent from its source tree:\n{extra}" in str(exc.value)
    if changed:
        assert f"differ from their source bytes or are missing:\n{changed}" in str(exc.value)


def test_the_extra_explain_installs_the_engines_that_explain_names() -> None:
    project = tomllib.loads((SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = {re.split(r"[<>=\[ ]", requirement)[0] for requirement in project["optional-dependencies"]["explain"]}
    assert {"shap", "lime"} <= names


@pytest.mark.parametrize("complete", ["all", "all-gpu"])
def test_the_complete_installation_has_every_small_extra(complete):
    project = tomllib.loads((SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = {
        extra: {re.split(r"[<>=\[ ]", requirement)[0] for requirement in requirements}
        for extra, requirements in project["optional-dependencies"].items()
    }
    for extra in ("tensorflow", "keras", "jax", "optuna", "onnx", "viz", "explain"):
        assert extras[extra] <= extras[complete], extra
