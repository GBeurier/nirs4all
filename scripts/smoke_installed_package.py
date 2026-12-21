"""Check the built SDK's source inventory, installed origins, dependencies and native ABI."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import tomllib
from importlib.metadata import distribution, requires, version
from pathlib import Path

from packaging.requirements import Requirement


def check_installed_sdk_sources(source: Path) -> None:
    """Reject stale Python files recorded by the SDK wheel."""
    installed = distribution("nirs4all").files
    if installed is None:
        raise SystemExit("SDK wheel is missing its installed file inventory")
    extra = sorted(
        entry.as_posix()
        for entry in installed
        if entry.parts[:1] == ("nirs4all",) and entry.suffix == ".py" and not (source / entry).is_file()
    )
    if extra:
        raise SystemExit("SDK wheel contains Python files absent from its source tree:\n" + "\n".join(extra))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    check_installed_sdk_sources(source)
    assignments = ast.parse((source / "nirs4all/__init__.py").read_text(encoding="utf-8"))
    expected = next(
        ast.literal_eval(node.value)
        for node in assignments.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
    )
    owners = ("dag-ml", "dag-ml-data", "nirs4all-core", "nirs4all-io", "nirs4all-formats", "nirs4all-methods", "pls4all")
    project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {req.name: req for req in map(Requirement, project["dependencies"])}
    installed = {req.name: req for req in map(Requirement, requires("nirs4all") or ()) if req.marker is None}
    distributions = {name: version(name) for name in ("nirs4all", *owners)}
    assert distributions["nirs4all"] == expected, distributions
    for package in owners:
        assert installed[package] == declared[package], (installed[package], declared[package])
        assert distributions[package] in declared[package].specifier, distributions
    origins = {}
    for name in ("nirs4all", "dag_ml", "dag_ml_data", "nirs4all_core", "nirs4all_io", "nirs4all_formats", "n4m", "pls4all"):
        module = importlib.import_module(name)
        assert module.__file__ is not None, f"Missing installed module origin for {name}"
        origin = Path(module.__file__).resolve()
        assert not origin.is_relative_to(source), f"Imported source checkout instead of installed package: {origin}"
        origins[name] = str(origin)
    sdk = importlib.import_module("nirs4all")
    assert sdk.__version__ == expected
    assert callable(sdk.run)
    assert importlib.import_module("dag_ml").version() == distributions["dag-ml"]
    methods = importlib.import_module("n4m")
    assert methods.abi_version()[:2] == (2, 31)
    assert methods.version().split("+abi.")[0] == distributions["nirs4all-methods"]
    library = Path(methods.library_path()).resolve()
    assert library.is_file() and not library.is_relative_to(source)
    with library.open("rb") as stream:
        library_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps({"distributions": distributions, "origins": origins, "methods_abi": methods.abi_version(), "methods_library": str(library), "methods_sha256": library_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
