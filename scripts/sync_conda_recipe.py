#!/usr/bin/env python3
"""Check the tracked Conda recipe or refresh it from a published SDK checkout.

Run without arguments for an offline comparison. Use --update or --sha VERSION
after publication to refresh the source version, digest and run dependencies.
"""

import argparse
import json
import re
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META_YAML = ROOT / "conda-forge" / "meta.yaml"
VERSION_LINE = re.compile(r'^{% set version = "[^"]+" %}$', re.MULTILINE)
# Conda has no extras: the packages that an extra adds are requirements of the recipe itself.
EXTRAS = {
    "nirs4all-core[multimodal]": {"dag-ml": ">=0.13,<0.14"},
    "nirs4all-io[dagml]": {"dag-ml-data": ">=0.4,<0.5"},
}
DIGEST_LINE = re.compile(r"^  sha256: [a-f0-9]{64}$", re.MULTILINE)


def read_version() -> str:
    """Read the dynamic package version without importing the SDK."""
    text = (ROOT / "nirs4all/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise ValueError("Missing SDK version")
    return match.group(1)


def run_dependencies() -> dict[str, str]:
    """Map the base SDK requirements to the names used in the Conda recipe."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = {}
    for spec in project["dependencies"]:
        match = re.fullmatch(r"([\w.-]+)(\[\w+\])?\s*([<>=!~\d.,]*)", spec)
        if not match or (match[2] and match[1] + match[2] not in EXTRAS):
            raise ValueError(f"Review the Conda translation for {spec}")
        requirements.update(EXTRAS[match[1] + match[2]] if match[2] else {})
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        requirements["matplotlib-base" if name == "matplotlib" else name] = match[3]
    return requirements


def render(text: str, version: str) -> str:
    """Refresh existing run entries, preserving build requirements and extras."""
    if len(VERSION_LINE.findall(text)) != 1 or len(DIGEST_LINE.findall(text)) != 1:
        raise ValueError("Expected one SDK version and one source digest")
    source = VERSION_LINE.sub(f'{{% set version = "{version}" %}}', text)
    source = re.sub(r"^  # Verified against the published PyPI .* source distribution\.\n", "", source, flags=re.MULTILINE)
    head, body = source.split("  run:\n")
    run, tail = body.split("  run_constrained:\n")
    remaining = run_dependencies()
    lines = run.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.lstrip().startswith("#") or not line.strip():
            continue
        match = re.fullmatch(r"    - ([\w.-]+)(?: [^#\n]+)?\n", line)
        if not match:
            raise ValueError(f"Review Conda run entry {line.strip()}")
        name = match[1]
        if name == "python":
            continue
        if name not in remaining:
            raise ValueError(f"Unexpected or repeated Conda dependency {name}")
        lines[index] = f"    - {name} {remaining.pop(name)}".rstrip() + "\n"
    if remaining:
        raise ValueError(f"Missing Conda dependencies {sorted(remaining)}")
    return head + "  run:\n" + "".join(lines) + "  run_constrained:\n" + tail


def fetch_sha256(version: str) -> str:
    """Require the digest of the exact source archive named in the recipe."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/nirs4all/{version}/json", timeout=30) as response:
        files = json.load(response)["urls"]
    digests = [
        item["digests"]["sha256"] for item in files
        if item["filename"] == f"nirs4all-{version}.tar.gz" and item["packagetype"] == "sdist" and not item["yanked"]
    ]
    if len(digests) != 1 or not re.fullmatch(r"[a-f0-9]{64}", digests[0]):
        raise ValueError(f"Missing or invalid source digest for nirs4all {version}")
    return digests[0]


def main() -> None:
    """Write a coherent recipe only after validating the release and the full dependency set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="Refresh the recipe from PyPI for the checked-out release")
    parser.add_argument("--sha", metavar="VERSION", help="Refresh the recipe and require a matching checkout")
    args = parser.parse_args()
    try:
        version = read_version()
        if args.sha is not None and args.sha != version:
            raise ValueError(f"Check out SDK {args.sha} before updating its recipe (current version {version})")
        original = META_YAML.read_text(encoding="utf-8")
        updated = render(original, version)
        if args.update or args.sha is not None:
            sha = fetch_sha256(version)
            META_YAML.write_text(DIGEST_LINE.sub(f"  sha256: {sha}", updated), encoding="utf-8")
            print(f"nirs4all {version} source SHA256 {sha}")
        elif updated != original:
            raise ValueError(f"Conda recipe differs from SDK {version}. Run with --update after publication.")
        else:
            print(f"Conda version and base dependencies match SDK {version}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
