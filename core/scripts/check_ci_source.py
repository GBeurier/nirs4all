#!/usr/bin/env python3
"""Validate an ordinary qualification run or an explicitly pinned tag repair."""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

if __package__:
    from .versions import FINAL, PREFIX, manifests
else:
    from versions import FINAL, PREFIX, manifests


def validate_source(root: Path, repair_tag: str = "", methods_ref: str = "") -> None:
    if methods_ref and not re.fullmatch(r"[0-9a-f]{40}", methods_ref):
        raise ValueError("methods_ref must be an immutable lowercase Git commit SHA")
    if not repair_tag:
        return
    target = next((name for name, prefix in PREFIX.items() if re.fullmatch(prefix + FINAL, repair_tag)), None)
    if target is None:
        raise ValueError("repair_tag must name a Core release tag")
    if repair_tag != PREFIX[target] + manifests(root)[target]:
        raise ValueError("repair tag and source package version do not match")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", f"refs/tags/{repair_tag}", "HEAD"],
        cwd=root, check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-tag", default="")
    parser.add_argument("--methods-ref", default="")
    args = parser.parse_args()
    validate_source(Path(__file__).resolve().parents[1], args.repair_tag, args.methods_ref)


if __name__ == "__main__":
    main()
