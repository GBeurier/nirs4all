"""Join primary role comparisons across a single frozen four-host cohort."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from run import inventory


def methods_source(index, manifest):
    """Resolve the native source without changing the reported build identity."""
    build = manifest["build"]
    if index["build"] != build or index["abi"] != manifest["abi"]:
        raise ValueError("Native Methods manifest drift")
    if build["revision"]:
        return {"revision": build["revision"], "source": "embedded"}

    # The published 1.10.0 Linux wheel omitted its revision. The PyPI
    # attestation covers the wheel, so pin the extracted member as well.
    wheel = json.loads(Path(__file__).with_name("methods-wheel.json").read_text())
    if (
        build["revision"] != ""
        or index["library_sha256"] != wheel["library_sha256"]
        or build["version"] != wheel["version"]
        or index["abi"] != wheel["abi"]
    ):
        raise ValueError("Unidentified native Methods build")
    return {"revision": wheel["revision"], "source": "attested_wheel", "wheel": wheel}


def aggregate(root, manifest):
    expected = {
        (r["method_id"], r["role"]): r["fixture"]
        for r in inventory(json.loads((root / "crosswalk.json").read_text()), manifest)
    }
    rows, hosts, inputs = [], {}, {}
    native = None
    for sdk in ("rust", "python", "octave", "wasm"):
        path = root / sdk / "records.jsonl"
        index = json.loads((path.parent / "index.json").read_text())
        if sdk == "rust":
            native = index
            source = methods_source(index, manifest)
        expected_revision = source["revision"] if sdk == "wasm" else manifest["build"]["revision"]
        if index["build"]["revision"] != expected_revision:
            raise ValueError(f"{sdk} Methods revision drift")
        if index["abi"] != native["abi"] or index["build"]["version"] != native["build"]["version"]:
            raise ValueError(f"{sdk} Methods version or ABI drift")
        if index["core"] != native["core"] or (
            sdk != "wasm" and index["library_sha256"] != native["library_sha256"]
        ):
            raise ValueError(f"{sdk} Core revision or native artifact drift")
        for extra in ("conditional", "paired"):
            probe = json.loads((path.parent / f"{extra}.json").read_text())
            if probe["parity"]["status"] != "pass" or probe["fold_locality"] != "pass":
                raise ValueError(f"{sdk} {extra} failed")
        hosts[sdk] = dict(
            index, records_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
        seen = set()
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                key = row["method_id"], row["role"]
                if key in seen or expected[key] != row["fixture"]:
                    raise ValueError(f"{sdk} duplicate or wrong fixture {key}")
                seen.add(key)
                if (
                    any(
                        row[k] != index[k]
                        for k in ("sdk", "core", "build", "abi", "library_sha256")
                    )
                    or row["sdk"] != sdk
                ):
                    raise ValueError(f"{sdk} provenance mismatch {key}")
                fixture = json.dumps([row["request"], row["direct"]], sort_keys=True)
                digest = hashlib.sha256(fixture.encode()).hexdigest()
                if digest != inputs.setdefault(key, digest):
                    raise ValueError(f"{sdk} fixture drift {key}")
                for part in ("cli", "n4a", "parity"):
                    item = row[part]
                    if item["status"] != "pass" and not item.get("reason"):
                        raise ValueError(f"{sdk} unexplained {part} failure {key}")
                rows.append(
                    {
                        **{
                            k: row[k]
                            for k in (
                                "method_id",
                                "role",
                                "fixture",
                                "sdk",
                                "operation",
                                "comparison",
                                "tolerance",
                                "parity",
                                "fold_locality",
                            )
                        },
                        **{
                            k: {
                                field: value
                                for field, value in row[k].items()
                                if field != "output"
                            }
                            for k in ("cli", "n4a")
                        },
                        "fixture_sha256": digest,
                        "record": f"{sdk}/records.jsonl#{number}",
                    }
                )
        if seen != expected.keys():
            raise ValueError(f"{sdk} missing cells {expected.keys() - seen}")
    return {
        "schema_version": 1,
        "ids": len({k[0] for k in expected}),
        "pairs": len({(r["method_id"], r["sdk"]) for r in rows}),
        "cells": Counter(r["parity"]["status"] for r in rows),
        "locality": Counter(r["fold_locality"] for r in rows),
        "methods_source": source,
        "hosts": hosts,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = aggregate(args.root, json.loads((args.root / "manifest.json").read_text()))
    (args.root / "index.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k not in ("hosts", "rows")})
    raise SystemExit(
        any(
            any(row[side]["status"] != "pass" for side in ("cli", "n4a", "parity"))
            or row["fold_locality"]
            != ("not_applicable" if row["role"] == "splitter" else "pass")
            for row in result["rows"]
        )
    )
