#!/usr/bin/env python3
"""Verify the Core candidate cohort across parity refs and dependency locks."""

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def toml(path):
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def resolve_dist(name, version):
    """Fetch the exact public tarball and SRI for a deferred npm release."""
    result = subprocess.check_output([
        "npm", "view", f"{name}@{version}", "dist", "--json",
        "--registry=https://registry.npmjs.org/",
    ])
    dist = json.loads(result)
    return {"resolved": dist["tarball"], "integrity": dist["integrity"]}


def check(published, resolve_npm=False, published_cargo=False):
    upstreams = {row["key"]: row for row in toml("compat/upstreams.toml")["upstream"]}
    cargo = {row["name"]: row for row in toml("Cargo.lock")["package"]}
    wasm = ROOT / "bindings/wasm"
    package = json.loads((wasm / "package.json").read_text())
    lock_path = wasm / "package-lock.json"
    lock = json.loads(lock_path.read_text())
    npm = lock["packages"]
    for field in ("dependencies", "devDependencies", "peerDependencies", "peerDependenciesMeta"):
        if npm[""].get(field, {}) != package.get(field, {}):
            raise ValueError(f"npm root {field} differs from package.json")

    owners = (
        ("methods", ("n4m",), "0.8.0", "@nirs4all/methods"),
        ("dag_ml", ("dag-ml", "dag-ml-core", "dag-ml-results"), None, "dag-ml-wasm"),
        ("dag_ml_data", ("dag-ml-data", "dag-ml-data-core", "dag-ml-data-provider"), None, "dag-ml-data-wasm"),
        ("io", ("nirs4all-io", "nirs4all-io-core", "nirs4all-io-dagml"), None, "@nirs4all/io-wasm"),
        ("formats", ("nirs4all-formats", "nirs4all-formats-core"), None, None),
    )
    pending = []
    for key, crates, binding_version, npm_name in owners:
        owner = upstreams[key]
        if not re.fullmatch(r"[a-f0-9]{40}", owner["ref"]):
            raise ValueError(f"{key} must name an exact upstream revision")
        for crate in crates:
            row = cargo[crate]
            if row["version"] != (binding_version or owner["version"]):
                raise ValueError(f"{crate} differs from the locked parity version")
            if not row.get("checksum") or not row.get("source", "").startswith("registry+"):
                pending.append(crate)
                if published_cargo or owner.get("status") != "candidate":
                    raise ValueError(f"{crate} is missing a registry checksum")
        if npm_name:
            row = npm[f"node_modules/{npm_name}"]
            if row["version"] != owner["version"]:
                raise ValueError(f"{npm_name} differs from the locked parity version")
            if owner.get("status") == "npm-pending" and resolve_npm:
                row.update(resolve_dist(npm_name, owner["version"]))
            if not row.get("resolved", "").startswith("https://registry.npmjs.org/") or not row.get("integrity"):
                pending.append(npm_name)
                if owner.get("status") not in ("candidate", "npm-pending"):
                    raise ValueError(f"{npm_name} is missing registry integrity outside a candidate")
    if any(row.get("resolved", "").startswith("file:") for row in npm.values()):
        raise ValueError("npm lockfiles must use portable package identities")
    if pending and (published or resolve_npm):
        raise ValueError("Unpublished upstream registry records: " + ", ".join(pending))
    if resolve_npm:
        lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
    print("Upstream locks match parity pins" + (f" (pending records: {', '.join(pending)})" if pending else ""))
    return not pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", action="store_true", help="require registry integrity for candidate packages")
    parser.add_argument("--resolve-npm", action="store_true", help="complete deferred public npm records before checking publication")
    parser.add_argument("--published-cargo", action="store_true", help="require registry integrity for all crates")
    parser.add_argument("--github-output", type=Path, help="write publication readiness to GitHub Actions")
    args = parser.parse_args()
    try:
        ready = check(args.published, args.resolve_npm, args.published_cargo)
        if args.github_output:
            with args.github_output.open("a") as out:
                print(f"npm_ready={str(ready).lower()}", file=out)
    except (ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
