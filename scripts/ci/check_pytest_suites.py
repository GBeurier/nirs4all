"""Check that responsibility and historical selectors partition the pytest collection."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def collect(selection: str, manifest: Path) -> Counter[str]:
    """Collect node IDs in a fresh pytest process without running tests."""
    manifest.unlink(missing_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "scripts.ci.pytest_collection_manifest",
            "-o",
            "addopts=",
            "--collect-only",
            "-q",
            selection,
        ],
        env={**os.environ, "N4A_PYTEST_MANIFEST": str(manifest)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        raise SystemExit(f"pytest collection failed for {selection} (exit {result.returncode})")
    nodes = json.loads(manifest.read_text(encoding="utf-8"))
    counts = Counter(nodes)
    print(f"{selection}: {counts.total()} node IDs", flush=True)
    return counts


def main() -> int:
    """Compare the full collection with all effective suite selections."""
    with TemporaryDirectory() as directory:
        manifest = Path(directory) / "collection.json"
        full = collect("tests/", manifest)
        selected: Counter[str] = Counter()
        for suite in sorted(Path("tests/suites").glob("*.txt")):
            nodes = collect(f"@{suite}", manifest)
            if suite.name == "historical-reference.txt":
                # Keep the frozen allocation explicit: a new candidate test must not
                # enter the historical lane through a broad file or class selector.
                declared = Counter(suite.read_text(encoding="utf-8").splitlines())
                if not declared or nodes != declared or any(count != 1 for count in declared.values()):
                    print(f"{suite}: expected each historical node to be explicitly listed exactly once", file=sys.stderr)
                    return 1
            selected.update(nodes)

    missing = full.keys() - selected.keys()
    unexpected = selected.keys() - full.keys()
    duplicates = {node for node, count in selected.items() if count > 1}
    full_duplicates = {node for node, count in full.items() if count > 1}
    for label, nodes in (
        ("Missing from suite selections", missing),
        ("Selected outside full collection", unexpected),
        ("Selected more than once", duplicates),
        ("Duplicated in full collection", full_duplicates),
    ):
        for node in sorted(nodes):
            print(f"{label}: {node}", file=sys.stderr)
    if missing or unexpected or duplicates or full_duplicates:
        return 1
    print("Suite selections match the full collection and are disjoint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
