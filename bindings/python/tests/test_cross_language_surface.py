"""Static cross-language public-surface parity gate for the aggregate.

The nirs4all-core aggregate public surface is declared once per language
binding. Two invariants must hold for the aggregate to be truthful, and none
of them is otherwise checked when Node, Octave, or a Rust toolchain are
unavailable (those runtime gates simply skip):

1. The upstream registry (keys and role strings) is identical across all four
   bindings and the machine-readable ``compat`` registry.
2. Every binding exposes a thin facade or re-export for the upstream DAG-ML
   process-local loss/metric registry.

Native execution profiles are gated separately by ``test_capability_matrix.py``.
These checks run in pure Python by reading the binding source files, so surface
drift in *any* binding is caught in the required Python gate even on machines
where Node, Octave, or ``cargo`` are unavailable. They complement (do not
duplicate) the tests of ``bindings/wasm``, ``bindings/matlab`` and ``cargo test``,
which additionally require the respective runtimes.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import nirs4all_core as n4core

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - local Python < 3.11 fallback
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[3]
PYTHON_INIT = ROOT / "bindings/python/src/nirs4all_core/__init__.py"
PYTHON_UPSTREAMS = ROOT / "bindings/python/src/nirs4all_core/_upstreams.py"
WASM_UPSTREAMS = ROOT / "bindings/wasm/src/upstreams.js"
WASM_TYPES = ROOT / "bindings/wasm/src/index.d.ts"
WASM_PACKAGE = ROOT / "bindings/wasm/package.json"
WASM_PACKAGE_LOCK = ROOT / "bindings/wasm/package-lock.json"
WASM_NATIVE_CARGO = ROOT / "bindings/wasm-native/Cargo.toml"
PYPROJECT = ROOT / "bindings/python/pyproject.toml"
MATLAB_README = ROOT / "bindings/matlab/README.md"
MATLAB_BUILDER = ROOT / "scripts/build-matlab-package.sh"
RUST_CARGO = ROOT / "bindings/rust/nirs4all/Cargo.toml"
RUST_LIB = ROOT / "bindings/rust/nirs4all/src/lib.rs"
COMPAT = ROOT / "compat/upstreams.toml"

EXPECTED_UPSTREAM_COUNT = 6


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _bracketed(text: str, pattern: str) -> str:
    match = re.search(pattern, text, re.DOTALL)
    if match is None:
        raise AssertionError(f"could not locate block for pattern: {pattern!r}")
    return match.group(1)


def _wasm_upstreams() -> tuple[list[str], dict[str, str]]:
    block = _bracketed(
        _read(WASM_UPSTREAMS),
        r"export const upstreams\s*=\s*Object\.freeze\(\[(.*?)\]\);",
    )
    keys = re.findall(r"key:\s*'([^']+)'", block)
    roles = re.findall(r"role:\s*'([^']+)'", block)
    return keys, dict(zip(keys, roles))


def _rust_upstreams() -> tuple[list[str], dict[str, str]]:
    block = _bracketed(
        _read(RUST_LIB),
        r"UPSTREAMS:\s*&\[Upstream\]\s*=\s*&\[(.*?)\];",
    )
    keys = re.findall(r'key:\s*"([^"]+)"', block)
    roles = re.findall(r'role:\s*"([^"]+)"', block)
    return keys, dict(zip(keys, roles))


def _compat_upstreams() -> tuple[list[str], dict[str, str]]:
    data = tomllib.loads(_read(COMPAT))["upstream"]
    keys = [item["key"] for item in data]
    return keys, {item["key"]: item["role"] for item in data}


def _cargo_to_pep440(version: str) -> str:
    base, sep, prerelease = version.partition("-")
    if not sep:
        return base
    kind, _, number = prerelease.partition(".")
    suffix = {"alpha": "a", "beta": "b", "rc": "rc"}[kind]
    return f"{base}{suffix}{number or '0'}"


class VersionMetadataParityTests(unittest.TestCase):
    def test_binding_manifest_versions_match_the_rust_source_of_truth(self) -> None:
        cargo_version = str(tomllib.loads(_read(RUST_CARGO))["package"]["version"])
        pyproject = tomllib.loads(_read(PYPROJECT))
        wasm_package = json.loads(_read(WASM_PACKAGE))
        wasm_lock = json.loads(_read(WASM_PACKAGE_LOCK))
        wasm_native = tomllib.loads(_read(WASM_NATIVE_CARGO))

        self.assertEqual(
            pyproject["project"]["version"],
            _cargo_to_pep440(cargo_version),
        )
        self.assertEqual(n4core.__version__, pyproject["project"]["version"])
        self.assertEqual(wasm_package["version"], cargo_version)
        self.assertEqual(wasm_lock["version"], cargo_version)
        self.assertEqual(wasm_lock["packages"][""]["version"], cargo_version)
        self.assertEqual(wasm_native["package"]["version"], cargo_version)

    def test_release_surface_version_metadata_covers_all_bindings(self) -> None:
        manifest = n4core.release_topology_manifest()
        surfaces = {item["ecosystem"]: item for item in manifest["v1_release_surfaces"]}
        expected = {
            "python": ("bindings/python/pyproject.toml:project.version", "pep440"),
            "javascript_wasm": ("bindings/wasm/package.json:version", "cargo-semver"),
            "rust": (
                "bindings/rust/nirs4all/Cargo.toml:package.version",
                "cargo-semver",
            ),
            "matlab_octave": (
                "bindings/rust/nirs4all/Cargo.toml:package.version",
                "derived-cargo-semver",
            ),
        }

        self.assertEqual(set(surfaces), set(expected))
        for ecosystem, (source, spelling) in expected.items():
            with self.subTest(ecosystem=ecosystem):
                surface = surfaces[ecosystem]
                self.assertEqual(
                    (surface["version_source"], surface["version_spelling"]),
                    (source, spelling),
                )
                self.assertTrue((ROOT / surface["package_manifest"]).exists())

        self.assertTrue(surfaces["rust"]["version_source_of_truth"])
        self.assertEqual(
            surfaces["matlab_octave"]["package_manifest"],
            "bindings/matlab/README.md",
        )
        self.assertTrue(MATLAB_README.exists())
        self.assertIn("bindings/rust/nirs4all/Cargo.toml", _read(MATLAB_BUILDER))


class UpstreamRegistryParityTests(unittest.TestCase):
    def test_upstream_keys_are_identical_and_ordered_across_bindings(self) -> None:
        python = list(n4core.upstreams)
        self.assertEqual(len(python), EXPECTED_UPSTREAM_COUNT)

        wasm_keys, _ = _wasm_upstreams()
        rust_keys, _ = _rust_upstreams()
        compat_keys, _ = _compat_upstreams()

        bindings = {
            "wasm": wasm_keys,
            "rust": rust_keys,
            "compat": compat_keys,
        }
        for label, keys in bindings.items():
            with self.subTest(binding=label):
                self.assertEqual(keys, python)

    def test_upstream_role_strings_match_across_bindings_and_compat(self) -> None:
        python = {name: item.role for name, item in n4core.upstreams.items()}
        self.assertEqual(len(python), EXPECTED_UPSTREAM_COUNT)

        _, wasm_roles = _wasm_upstreams()
        _, rust_roles = _rust_upstreams()
        _, compat_roles = _compat_upstreams()

        bindings = {
            "wasm": wasm_roles,
            "rust": rust_roles,
            "compat": compat_roles,
        }
        for label, roles in bindings.items():
            with self.subTest(binding=label):
                self.assertEqual(roles, python)


class LocalImplementationRegistryFacadeParityTests(unittest.TestCase):
    def test_all_bindings_expose_the_upstream_dag_ml_registry(self) -> None:
        markers = {
            "python-export": (PYTHON_INIT, r"\blocal_implementation_registry\b"),
            "python-delegation": (
                PYTHON_UPSTREAMS,
                r"(?s)def local_implementation_registry\(\).*require_upstream\(\"dag_ml\"\)",
            ),
            "python-task-bound-loss": (PYTHON_UPSTREAMS, r"\bbind_training_loss\b"),
            "wasm-module": (WASM_TYPES, r"loadDagMlWasm\("),
            "rust-reexport": (RUST_LIB, r"pub use dag_ml_crate::\*;"),
            "rust-facade": (
                RUST_LIB,
                r"pub fn local_implementation_registry<T>\(\) -> LocalImplementationRegistry<T>",
            ),
        }
        for label, (path, pattern) in markers.items():
            with self.subTest(binding=label):
                self.assertRegex(_read(path), pattern)


if __name__ == "__main__":
    unittest.main()
