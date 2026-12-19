"""The U15 driver must leave user installations untouched and require archive replay."""

from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path

import pytest

tool = runpy.run_path(str(Path(__file__).resolve().parents[3] / "scripts/prepare_u15_capture.py"))


@pytest.fixture
def modules(tmp_path: Path) -> Path:
    root = tmp_path / "installed"
    for name, version in (("dag-ml-wasm", "0.12.1"), ("nirs4all", "0.10.0"), ("@nirs4all/methods", "1.10.0")):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "package.json").write_text(json.dumps({"name": name, "version": version}))
    return root


def test_preparation_refuses_existing_output(tmp_path: Path, modules: Path) -> None:
    with pytest.raises(FileExistsError):
        tool["prepare"](tmp_path, modules, modules)


@pytest.mark.parametrize(("name", "version"), [("dag-ml-wasm", "0.11.0"), ("nirs4all", "0.9.0")])
def test_preparation_refuses_mismatched_runtime(tmp_path: Path, modules: Path, name: str, version: str) -> None:
    (modules / name / "package.json").write_text(json.dumps({"name": name, "version": version}))
    with pytest.raises(ValueError, match=name):
        tool["prepare"](tmp_path, modules, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


@pytest.mark.parametrize("replayed", [False, True])
def test_capture_requires_separate_consumer(tmp_path: Path, modules: Path, monkeypatch: pytest.MonkeyPatch, replayed: bool) -> None:
    stage = tmp_path / "adapter"
    for path in ("dag-ml-wasm/dag_ml_wasm.js", "dag-ml-wasm/dag_ml_wasm_bg.wasm",
                 "nirs4all/src/methods/n4m_controller.mjs", "nirs4all/src/methods/n4m_hpo_optimizer.mjs"):
        (modules / path).parent.mkdir(parents=True, exist_ok=True)
        (modules / path).touch()

    def blob(command: list[str]) -> bytes:
        assert command[-1].startswith(tool["HARNESS"] + ":")
        return b"fixture"

    def run(command: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check and command[0] == "node"
        assert Path(env["NIRS4ALL_CORE_WASM_MODULE"]) == modules / "nirs4all/src/index.js"
        view = Path(command[2])
        assert (view / "n4m_controller.mjs").resolve() == modules / "nirs4all/src/methods/n4m_controller.mjs"
        assert (view / "dag_ml_wasm.js").resolve() == modules / "dag-ml-wasm/dag_ml_wasm.js"
        archive = {"coreTransportQualified": True, "semanticClosureValidated": True, "consumers": [{}] if replayed else []}
        Path(command[-1]).write_text(json.dumps({"completeArchive": {"archiveV2": archive}}))

    monkeypatch.setattr(subprocess, "check_output", blob)
    monkeypatch.setattr(subprocess, "run", run)
    if replayed:
        assert tool["prepare"](tmp_path, modules, stage) == stage / "node-capture.json"
    else:
        with pytest.raises(RuntimeError, match="archive replay"):
            tool["prepare"](tmp_path, modules, stage)
    assert (stage / "node-capture.json").exists() == replayed
    assert not any(path.is_symlink() for path in stage.rglob("*"))
    assert not (modules / "dag-ml-wasm/n4m_controller.mjs").exists()
