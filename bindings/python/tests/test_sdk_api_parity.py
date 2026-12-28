"""Every function that `docs/SDK_API_PARITY.md` names exists in its language."""

from __future__ import annotations

import os
import re
from importlib import import_module, util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "docs" / "SDK_API_PARITY.md"
HEAD = "| Task | Python | R | MATLAB/Octave | JavaScript |"
R_PACKAGE = Path(os.environ.get("NIRS4ALL_R", ROOT.parent / "nirs4all-r"))
# Backticks after these words name an option or a value.
OPTION = re.compile(r"(?:\bwith|\bfor|\bwithout|\bnot|\bof|\bmake|\bin|, and|\ba|\band) (?:an? |the )?$")


def cells(column: int):
    table = False
    for line in PAGE.read_text().splitlines():
        table = line.startswith(HEAD) or (table and line.startswith("|"))
        if table and not line.startswith((HEAD, "| ---")):
            yield line.strip("|").split(" | ")[column].strip()


def names(column: int) -> set[str]:
    """The functions of a language: the names in backticks that are not options or suffixes of files."""
    found = set()
    for cell in cells(column):
        parts = cell.split("`")
        for before, name in zip(parts[::2], parts[1::2], strict=False):
            if not (OPTION.search(before) or name.startswith(".")):
                found.add(re.split(r"[(.]\.*(?=[(.]|$)|\(", name)[0].rstrip("."))
    return found


def test_the_python_functions_exist():
    known = {"core": import_module("nirs4all_core")}
    import_module("nirs4all_core.generator")
    if util.find_spec("nirs4all"):
        known["nirs4all"] = import_module("nirs4all")
    listed = {name for name in names(1) if name.startswith(("core.", "nirs4all."))}
    assert "nirs4all.calibrate" in listed
    missing = []
    for name in sorted(listed):
        package, *path = name.split(".")
        item = known.get(package)
        for part in path if item is not None else ():
            item = getattr(item, part, None)
            if item is None:
                missing.append(name)
                break
    assert not missing


def test_the_r_functions_are_exported():
    if not (R_PACKAGE / "NAMESPACE").is_file():
        pytest.skip("needs the package nirs4all of R in NIRS4ALL_R")
    exported = set(re.findall(r"^export\((\w+)\)", (R_PACKAGE / "NAMESPACE").read_text(), re.M))
    listed = names(2)
    assert "nirs4all_calibrate" in listed
    assert not listed - exported


def test_the_matlab_functions_exist():
    package = ROOT / "bindings" / "matlab" / "+nirs4all"
    listed = {name.removeprefix("nirs4all.") for name in names(3)}
    assert "calibrate" in listed
    missing = []
    for name in sorted(listed):
        file, _, method = name.partition(".")
        source = package / f"{file}.m"
        if not source.is_file() or method and not re.search(rf"function (?:.*= *)?{method}\(", source.read_text()):
            missing.append(name)
    assert not missing


def test_the_javascript_functions_are_declared():
    source = ROOT / "bindings" / "wasm" / "src"
    listed = names(4)
    assert "calibrate" in listed
    exported = "\n".join((source / name).read_text() for name in ("index.d.ts", "classic-ml.d.ts"))
    declared = "\n".join(path.read_text() for path in source.glob("*.d.ts"))
    missing = []
    for name in sorted(listed):
        owner, _, method = name.partition(".")
        found = re.search(rf"\b{owner}\b", exported)
        if method:
            body = re.search(rf"(?:class|interface) {owner}\b.*?\n\}}", declared, re.S)
            found = found and body and re.search(rf"\b{method}\s*[(<]", body[0])
        if not found:
            missing.append(name)
    assert not missing
