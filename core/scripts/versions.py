"""Manage the independently distributed Core packages without changing SDK or R versions."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = {"rust": "core-v", "python": "core-python-v", "npm": "npm-v", "matlab": "matlab-v"}
CRATES = {"rust": "rust/nirs4all", "python": "python-native", "npm": "wasm-native"}
FINAL = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"


def manifests(root: Path) -> dict[str, str]:
    bindings = root / "bindings"
    return {
        "rust": tomllib.loads((bindings / "rust/nirs4all/Cargo.toml").read_text())["package"]["version"],
        "python": tomllib.loads((bindings / "python/pyproject.toml").read_text())["project"]["version"],
        "npm": json.loads((bindings / "wasm/package.json").read_text())["version"],
        "matlab": (bindings / "matlab/VERSION").read_text().strip(),
    }


def changes(root: Path, versions: dict[str, str]) -> dict[Path, str]:
    """Collect all edits before writing. Match local crates by name in Cargo.lock."""
    edits: dict[Path, str] = {}

    def replace(name: str, pattern: str, version: str) -> None:
        path = root / name
        before = edits.get(path, path.read_text(encoding="utf-8"))
        after, count = re.subn(pattern, lambda match: match[1] + version, before, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"{name}: expected one version field, found {count}")
        if before != after:
            edits[path] = after

    for target, version in versions.items():
        if not re.fullmatch(FINAL, version):
            raise ValueError(f"{target}: expected a final X.Y.Z version, got {version!r}")
        # wasm-pack builds a private Rust crate. A JS-only patch must leave Cargo.lock intact.
        for crate in {"rust": ("rust", "npm"), "python": ("python",)}.get(target, ()):
            manifest = f"bindings/{CRATES[crate]}/Cargo.toml"
            name = tomllib.loads((root / manifest).read_text())["package"]["name"]
            replace(manifest, r'^(version = ")[^"]+', version)
            replace("Cargo.lock", rf'^(name = "{re.escape(name)}"\nversion = ")[^"]+', version)
        if target == "python":
            replace("bindings/python/pyproject.toml", r'^(version = ")[^"]+', version)
            replace("bindings/python/src/nirs4all_core/__init__.py", r'^(__version__ = ")[^"]+', version)
        elif target == "matlab":
            replace("bindings/matlab/VERSION", r"^()[^\n]+$", version)
        elif target == "npm":
            for name in ("package.json", "package-lock.json"):
                path = root / "bindings/wasm" / name
                data = json.loads(path.read_text())
                records = [data]
                if name == "package-lock.json":
                    records.append(data["packages"][""])
                if any(record["version"] != version for record in records):
                    for record in records:
                        record["version"] = version
                    edits[path] = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    return edits


def check_history(versions: dict[str, str], tags: list[str]) -> None:
    for target, version in versions.items():
        prefix = PREFIX[target]
        released = [tag[len(prefix):] for tag in tags if re.fullmatch(prefix + FINAL, tag)]
        if not released:
            continue
        major, minor, patch = max(tuple(map(int, item.split("."))) for item in released)
        current = tuple(map(int, version.split(".")))
        if current not in {(major, minor, patch), (major, minor, patch + 1), (major, minor + 1, 0), (major + 1, 0, 0)}:
            raise ValueError(f"{target}: {version} is not current or next after {major}.{minor}.{patch}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail on drift without writing")
    mode.add_argument("--bump", metavar="X.Y.Z", help="update the selected target, or all Core packages when --target is omitted")
    parser.add_argument("--target", choices=PREFIX)
    parser.add_argument("--tag", help="match a final tag against --target and its manifest")
    parser.add_argument("--history", action="store_true", help="compare against each channel's previous tags")
    args = parser.parse_args()
    if (args.tag is not None or args.history) and not args.check:
        parser.error("--tag and --history require --check")
    versions = manifests(ROOT)
    if args.target:
        versions = {args.target: versions[args.target]}
    if args.tag is not None and (not args.target or args.tag != PREFIX[args.target] + versions[args.target]):
        parser.error(f"unexpected release tag {args.tag!r} for {versions}")
    if args.history:
        check_history(versions, subprocess.check_output(["git", "tag"], cwd=ROOT, text=True).splitlines())
    if args.bump is not None:
        versions = dict.fromkeys(versions, args.bump)
    edits = changes(ROOT, versions)
    if args.check and edits:
        raise SystemExit("Version drift in " + ", ".join(str(path.relative_to(ROOT)) for path in edits))
    for path, content in edits.items():
        path.write_text(content, encoding="utf-8")
    print(" ".join(f"{key}={value}" for key, value in versions.items()))


if __name__ == "__main__":
    main()
