import json
import unittest
from pathlib import Path

import nirs4all_core as n4core
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - local Python < 3.11 fallback
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[3]


def _load_pyproject() -> dict[str, object]:
    return tomllib.loads((ROOT / "bindings/python/pyproject.toml").read_text())


def _load_wasm_package() -> dict[str, object]:
    return json.loads((ROOT / "bindings/wasm/package.json").read_text())


def _load_wasm_package_lock() -> dict[str, object]:
    return json.loads((ROOT / "bindings/wasm/package-lock.json").read_text())


def _load_workflow(name: str) -> str:
    return (ROOT.parent / ".github" / "workflows" / name).read_text()


def _load_workflow_yaml(name: str) -> dict[str, object]:
    return yaml.safe_load(_load_workflow(name))


def _load_compat_upstreams() -> dict[str, dict[str, object]]:
    upstreams = tomllib.loads((ROOT / "compat/upstreams.toml").read_text())["upstream"]
    return {item["key"]: item for item in upstreams}


def _step_by_name(job: dict[str, object], name: str) -> dict[str, object]:
    matches = [step for step in job["steps"] if step.get("name") == name]
    if len(matches) != 1:
        raise AssertionError(f"expected one step named {name}, got {len(matches)}")
    return matches[0]


def _job_run_text(job: dict[str, object]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job["steps"])


def _makefile_target_dependencies(makefile: str, target: str) -> list[str]:
    for line in makefile.splitlines():
        if line.startswith(f"{target}:"):
            return line.partition(":")[2].split()
    raise AssertionError(f"Makefile target not found: {target}")


class ReleaseMetadataTests(unittest.TestCase):
    def test_python_package_and_import_names(self) -> None:
        pyproject = _load_pyproject()
        self.assertEqual(pyproject["project"]["name"], "nirs4all-core")
        self.assertNotEqual(pyproject["project"]["name"], "nirs4all-lite")
        self.assertNotIn("nirs4all-core", pyproject["project"].get("dependencies", []))
        self.assertNotIn("nirs4all-lite", pyproject["project"].get("dependencies", []))

        self.assertEqual(pyproject["build-system"]["build-backend"], "maturin")
        self.assertEqual(pyproject["build-system"]["requires"], ["maturin==1.14.1"])
        self.assertEqual(
            pyproject["project"]["license-files"],
            ["LICENSE", "LICENSES/*", "LICENSING.md", "THIRD_PARTY_NOTICES.md"],
        )
        maturin = pyproject["tool"]["maturin"]
        self.assertEqual(maturin["module-name"], "nirs4all_core._native")
        self.assertEqual(maturin["python-source"], "src")
        self.assertEqual(maturin["python-packages"], ["nirs4all_core"])
        self.assertEqual(
            set(maturin["exclude"]),
            {"**/__pycache__", "**/__pycache__/**", "**/*.pyc", "**/*.pyo"},
        )
        self.assertEqual(maturin["sbom"], {"rust": False, "auditwheel": True})
        self.assertEqual(maturin["manifest-path"], "../python-native/Cargo.toml")

    def test_language_release_gates_and_licenses(self) -> None:
        wasm_package = _load_wasm_package()
        makefile = (ROOT / "Makefile").read_text()
        self.assertEqual(
            _makefile_target_dependencies(makefile, "test-v1-surfaces"),
            [
                "test-rust",
                "test-python-v1-surfaces",
                "test-wasm-v1-surfaces",
                "test-matlab-parity-if-available",
            ],
        )
        self.assertIn("bindings/python/tests/test_release_topology.py", makefile)
        self.assertIn("bindings/python/tests/test_cross_language_surface.py", makefile)
        self.assertIn("bindings/python/tests/test_capability_matrix.py", makefile)
        self.assertIn("test:v1-surface", makefile)
        self.assertIn("command -v octave >/dev/null 2>&1", makefile)
        self.assertIn(
            "SKIP/RISK: MATLAB/Octave execution parity not checked: octave is not installed",
            makefile,
        )

        matlab_builder = (ROOT / "scripts/build-matlab-package.sh").read_text()
        self.assertIn("bindings/matlab/VERSION", matlab_builder)
        self.assertIn('archive="nirs4all-matlab-octave-${version}.zip"', matlab_builder)
        self.assertIn("bindings/matlab/LICENSES", matlab_builder)
        self.assertIn("bindings/matlab/LICENSING.md", matlab_builder)
        self.assertIn("bindings/matlab/THIRD_PARTY_NOTICES.md", matlab_builder)
        self.assertIn("LICENSES", wasm_package["files"])
        self.assertIn("LICENSING.md", wasm_package["files"])
        self.assertIn("THIRD_PARTY_NOTICES.md", wasm_package["files"])

        expected_license_hashes = {
            path.name: path.read_bytes()
            for path in (ROOT / "LICENSES").iterdir()
            if path.is_file()
        }
        for binding_dir in (
            ROOT / "bindings/python/LICENSES",
            ROOT / "bindings/wasm/LICENSES",
            ROOT / "bindings/matlab/LICENSES",
        ):
            for name, expected in expected_license_hashes.items():
                with self.subTest(binding_dir=binding_dir, license=name):
                    self.assertEqual((binding_dir / name).read_bytes(), expected)
        for relative in (
            "bindings/python/LICENSING.md",
            "bindings/wasm/LICENSING.md",
            "bindings/matlab/LICENSING.md",
        ):
            with self.subTest(licensing_notice=relative):
                self.assertEqual(
                    (ROOT / relative).read_bytes(),
                    (ROOT / "LICENSING.md").read_bytes(),
                )
        for relative in (
            "bindings/python/THIRD_PARTY_NOTICES.md",
            "bindings/wasm/THIRD_PARTY_NOTICES.md",
            "bindings/matlab/THIRD_PARTY_NOTICES.md",
        ):
            with self.subTest(third_party_notice=relative):
                self.assertEqual(
                    (ROOT / relative).read_bytes(),
                    (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes(),
                )

    def test_package_versions_match_their_own_consumers(self) -> None:
        self.assertEqual(n4core.__version__, _load_pyproject()["project"]["version"])
        wasm_package = _load_wasm_package()
        wasm_lock = _load_wasm_package_lock()
        self.assertEqual(wasm_lock["version"], wasm_package["version"])
        self.assertEqual(wasm_lock["packages"][""]["version"], wasm_package["version"])
        self.assertEqual(wasm_package["repository"]["directory"], "core/bindings/wasm")
        self.assertEqual(wasm_package["repository"]["url"], "git+https://github.com/GBeurier/nirs4all.git")

    def test_distinct_tags_and_non_publishing_dispatches(self) -> None:
        guard = _load_workflow_yaml("core-version-guard.yml")["jobs"]["guard"]
        self.assertIn("scripts/bump_version.sh --check --history", _job_run_text(guard))
        for kind, prefix in {"python": "core-python", "crates": "core", "source": "core",
                             "matlab": "matlab", "npm": "npm"}.items():
            with self.subTest(kind=kind):
                workflow = _load_workflow_yaml(f"release-{kind}.yml")
                events = workflow[True]  # PyYAML interprets unquoted 'on' as True.
                self.assertEqual(events["push"]["tags"], [prefix + "-v[0-9]+.[0-9]+.[0-9]+"])
                self.assertEqual(events["workflow_dispatch"], {})
                self.assertEqual(workflow["defaults"]["run"]["working-directory"], "core")
                jobs = workflow["jobs"]
                self.assertIn('--tag "$GITHUB_REF_NAME"', " ".join(map(_job_run_text, jobs.values())))
                uploads = [step.get("if", job.get("if")) for job in jobs.values() for step in job["steps"]
                           if step.get("uses", "").startswith(("softprops/action-gh-release@", "pypa/gh-action-pypi-publish@"))
                           or "npm publish --access" in step.get("run", "")
                           or "CARGO_REGISTRY_TOKEN" in step.get("env", {})]
                self.assertTrue(uploads)
                self.assertEqual(set(uploads), {"github.event_name == 'push'"})

    def test_windows_checkout_supports_digest_addressed_fixture_paths(self) -> None:
        for workflow, job in (("core-ci.yml", "windows-archive-durability"), ("release-python.yml", "build")):
            steps = _load_workflow_yaml(workflow)["jobs"][job]["steps"]
            checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
            env = checkout["env"]
            self.assertEqual(env["GIT_CONFIG_COUNT"], "1")
            self.assertEqual(env["GIT_CONFIG_KEY_0"], "core.longpaths")
            self.assertEqual(env["GIT_CONFIG_VALUE_0"], "true")

    def test_ci_exercises_atomic_archive_publication_on_windows(self) -> None:
        workflow = _load_workflow_yaml("core-ci.yml")
        job = workflow["jobs"]["windows-archive-durability"]
        runs = _job_run_text(job)

        self.assertEqual(job["runs-on"], "windows-latest")
        self.assertEqual(job["needs"], "repair-guard")
        self.assertIn(
            "durability::tests::directory_metadata_can_be_flushed_after_publication",
            runs,
        )
        self.assertIn("n4a_file_publishes_a_relative_target_without_cleanup_error", runs)
        self.assertIn(
            "production_roundtrip_exact_bytes_hashes_and_borrowed_ranges",
            runs,
        )
        self.assertIn("cargo build --locked --release -p nirs4all --bin nirs4all-core-archive", runs)
        artifacts = [step["with"] for step in job["steps"] if str(step.get("uses", "")).startswith("actions/upload-artifact@")]
        self.assertIn(
            {"name": "core-windows-cli", "path": "core/target/release/nirs4all-core-archive.exe", "if-no-files-found": "error"},
            artifacts,
        )

    def test_python_release_workflow_uses_current_repo_trusted_publisher_tuple(self) -> None:
        workflow = _load_workflow_yaml("release-python.yml")
        publish = workflow["jobs"]["publish-pypi"]
        workflow_text = _load_workflow("release-python.yml")

        self.assertEqual(publish["environment"]["name"], "pypi")
        self.assertEqual(publish["environment"]["url"], "https://pypi.org/p/nirs4all-core")
        self.assertEqual(publish["permissions"]["id-token"], "write")
        self.assertIn("repo=nirs4all workflow=release-python.yml", workflow_text)
        self.assertNotIn("repo = nirs4all-lite", workflow_text)

        uploads = [step for step in publish["steps"] if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@")]
        self.assertEqual([step["with"]["packages-dir"] for step in uploads], ["windows-dist", "dist"])
        stage = _step_by_name(publish, "Stage the Windows wheels for first publication")
        self.assertIn("mv dist/*-win_amd64.whl windows-dist/", stage["run"])
        self.assertLess(publish["steps"].index(stage), publish["steps"].index(uploads[0]))

        preflight = _step_by_name(publish, "Validate Trusted Publisher release tuple")
        self.assertIn('expected_repo="GBeurier/nirs4all"', preflight["run"])
        self.assertIn("GITHUB_REPOSITORY", preflight["run"])
        self.assertIn("GITHUB_WORKFLOW_REF", preflight["run"])
        self.assertIn("environment=pypi", preflight["run"])

    def test_public_releases_retain_guards_without_historical_local_receipts(self) -> None:
        expected_jobs = {
            "release-npm.yml": "build-and-publish",
            "release-matlab.yml": "matlab-package",
            "release-crates.yml": "publish-crates",
            "release-python.yml": "publish-pypi",
            "release-source.yml": "source-release",
        }
        for name, publisher in expected_jobs.items():
            with self.subTest(workflow=name):
                workflow = _load_workflow_yaml(name)
                workflow_text = _load_workflow(name)
                self.assertIn(publisher, workflow["jobs"])
                self.assertNotIn("continue-on-error", workflow_text)
                self.assertNotIn("npm test --prefix bindings/wasm", workflow_text)
                self.assertNotIn("make test-matlab-parity", workflow_text)
        ci = _load_workflow_yaml("core-ci.yml")
        self.assertNotIn("strict-parity", ci["jobs"])
        self.assertNotIn("cargo test --workspace", _job_run_text(ci["jobs"]["rust"]))
        self.assertNotIn("npm test --prefix bindings/wasm", _job_run_text(ci["jobs"]["npm"]))
        makefile = (ROOT / "Makefile").read_text()
        for target in ("test-rust-parity:", "test-python-parity:", "test-wasm-parity-strict:", "test-matlab-parity:", "test-cross-language-e2e:"):
            self.assertIn(target, makefile)
        npm = _load_workflow_yaml("release-npm.yml")["jobs"]
        self.assertEqual(npm["build-and-publish"]["needs"], "release-preflight")
        guard = _step_by_name(npm["release-preflight"], "Validate npm release")
        self.assertIn("scripts/bump_version.sh --check --target npm", guard["run"])
        matlab = _load_workflow_yaml("release-matlab.yml")["jobs"]
        self.assertNotIn("needs", matlab["matlab-package"])

    def test_wasm_package_locks_typechecked_optional_peers(self) -> None:
        package = _load_wasm_package()
        lock = _load_wasm_package_lock()
        root_lock = lock["packages"][""]
        upstream_peers = {
            "@nirs4all/datasets-wasm",
            "@nirs4all/formats-wasm",
            "@nirs4all/io-wasm",
            "@nirs4all/methods",
            "dag-ml-data-wasm",
            "dag-ml-wasm",
        }
        classic_ml_peers = {
            "ml-cart": "^2.1.1",
            "ml-knn": "^3.0.0",
            "ml-pca": "^4.1.1",
            "ml-random-forest": "^2.1.0",
            "ml": "^8.0.0",
            "scikitjs": "^1.24.0",
            "@tensorflow/tfjs": "^3.21.0",
        }
        expected_peers = upstream_peers | set(classic_ml_peers)

        self.assertEqual(lock["lockfileVersion"], 3)
        self.assertEqual(package["types"], "./src/index.d.ts")
        self.assertEqual(package["exports"]["."]["types"], package["types"])
        self.assertEqual(package["exports"]["./classic-ml"]["types"], "./src/classic-ml.d.ts")
        self.assertEqual(
            package["scripts"]["test"],
            "npm run build:native && npm run test:js && npm run typecheck",
        )
        self.assertEqual(package["scripts"]["typecheck"], "tsc --project tsconfig.typecheck.json")
        self.assertEqual(package["devDependencies"]["typescript"], "5.9.3")
        self.assertEqual(set(package["peerDependencies"]), expected_peers)
        self.assertEqual(set(package["peerDependenciesMeta"]), expected_peers)
        self.assertEqual(set(root_lock["peerDependencies"]), expected_peers)
        self.assertEqual(set(root_lock["peerDependenciesMeta"]), expected_peers)
        self.assertEqual(root_lock["license"], package["license"])
        # Cross-repository owners are minor-level ranges; the lock and the release
        # order carry the exact cohort, and the Methods runtime ABI check refuses an
        # older native library.
        pinned_peers = {
            "@nirs4all/methods": "~1.11.0",
            "dag-ml-wasm": "^0.13.0",
            "dag-ml-data-wasm": "^0.4.0",
            "@nirs4all/formats-wasm": "^0.6.0",
            "@nirs4all/io-wasm": "^0.8.0",
            "@nirs4all/datasets-wasm": "^0.5.0",
        }
        for peer in upstream_peers:
            self.assertEqual(package["peerDependencies"][peer], pinned_peers.get(peer, "*"))
            self.assertTrue(package["peerDependenciesMeta"][peer]["optional"])
            self.assertEqual(root_lock["peerDependencies"][peer], pinned_peers.get(peer, "*"))
            self.assertTrue(root_lock["peerDependenciesMeta"][peer]["optional"])
        for peer, version in classic_ml_peers.items():
            self.assertEqual(package["peerDependencies"][peer], version)
            self.assertEqual(root_lock["peerDependencies"][peer], version)
            self.assertTrue(package["peerDependenciesMeta"][peer]["optional"])
            self.assertTrue(root_lock["peerDependenciesMeta"][peer]["optional"])
            self.assertEqual(package["devDependencies"][peer], version)
        self.assertEqual(package["devDependencies"]["dag-ml-wasm"], "^0.13.0")
        # The IO facade tests run the published owner module; it stays an optional peer for consumers.
        self.assertEqual(package["devDependencies"]["@nirs4all/io-wasm"], "^0.8.0")

        typescript = lock["packages"]["node_modules/typescript"]
        self.assertEqual(typescript["version"], package["devDependencies"]["typescript"])
        self.assertTrue(typescript["dev"])
        self.assertIn("tsc", typescript["bin"])

        tsconfig = json.loads((ROOT / "bindings/wasm/tsconfig.typecheck.json").read_text())
        self.assertEqual(tsconfig["compilerOptions"]["module"], "NodeNext")
        self.assertTrue(tsconfig["compilerOptions"]["strict"])
        consumer = (ROOT / "bindings/wasm/tests/types/consumer.ts").read_text()
        self.assertIn("from 'nirs4all'", consumer)
        self.assertIn("produce_n4a_native", consumer)
        self.assertIn("predict_n4a_native", consumer)
        self.assertIn("retrain_n4a_native", consumer)
        self.assertNotIn("runPortablePipeline", consumer)
        self.assertNotIn("predictPortablePipeline", consumer)

    def test_optional_upstreams_are_explicit_and_match_python_extras(self) -> None:
        pyproject = _load_pyproject()
        extras = pyproject["project"]["optional-dependencies"]
        all_extra = extras["all"]
        self.assertFalse(
            any(dependency.startswith("nirs4all-datasets") for dependency in all_extra)
        )
        self.assertEqual(extras["datasets"], ["nirs4all-datasets>=0.5,<0.6"])
        self.assertEqual(extras["dag-ml"], ["dag-ml>=0.13,<0.14"])
        self.assertIn("nirs4all-methods>=1.11,<1.12", extras["methods"])
        self.assertIn("pls4all>=1.11,<1.12", extras["methods"])
        self.assertIn("scikit-learn>=1.6.0", extras["methods"])
        self.assertIn("nirs4all-formats>=0.7,<0.8", all_extra)
        self.assertIn("nirs4all-io>=0.9,<0.10", all_extra)
        self.assertIn("dag-ml>=0.13,<0.14", all_extra)
        self.assertIn("dag-ml-data>=0.4,<0.5", all_extra)
        self.assertIn("nirs4all-methods>=1.11,<1.12", all_extra)
        self.assertIn("pls4all>=1.11,<1.12", all_extra)
        self.assertNotIn("nirs4all-methods>=1.0.5", extras["methods"])

    def test_python_imports_match_the_upstream_registry(self) -> None:
        for key, entry in _load_compat_upstreams().items():
            with self.subTest(upstream=key):
                self.assertEqual(bool(entry["python_imports"]), "python" in entry["bindings"])
                if entry.get("r_packages"):
                    self.assertIn("r", entry["bindings"])
                if entry.get("wasm_packages"):
                    self.assertIn("wasm", entry["bindings"])


if __name__ == "__main__":
    unittest.main()


class CrossRepositoryRangeTests(unittest.TestCase):
    """Owner dependencies accept one tested series; locks carry exact versions."""

    OWNER_CRATES = {
        "dag-ml", "dag-ml-core", "dag-ml-results", "dag-ml-data", "dag-ml-data-provider",
        "n4m", "nirs4all-formats", "nirs4all-io", "nirs4all-io-core", "nirs4all-io-dagml",
    }
    OWNER_DISTRIBUTIONS = (
        "dag-ml", "dag-ml-data", "nirs4all-formats", "nirs4all-io", "nirs4all-datasets",
        "nirs4all-methods", "pls4all",
    )
    OWNER_NPM = (
        "@nirs4all/methods", "@nirs4all/formats-wasm", "@nirs4all/io-wasm",
        "@nirs4all/datasets-wasm", "dag-ml-wasm", "dag-ml-data-wasm",
    )

    def test_owner_requirements_are_minor_level_ranges(self) -> None:
        import re

        for manifest in ("bindings/rust/nirs4all/Cargo.toml", "bindings/wasm-native/Cargo.toml", "bindings/python-native/Cargo.toml"):
            dependencies = tomllib.loads((ROOT / manifest).read_text())["dependencies"]
            for alias, spec in dependencies.items():
                name = spec.get("package", alias) if isinstance(spec, dict) else alias
                if name not in self.OWNER_CRATES:
                    continue
                version = spec["version"] if isinstance(spec, dict) else spec
                with self.subTest(manifest=manifest, crate=name):
                    if name == "dag-ml-core":
                        # First release that exposes onnx_neural::inspect.
                        self.assertEqual(version, "0.13.1")
                    else:
                        self.assertRegex(version, r"^\d+\.\d+$")

        extras = _load_pyproject()["project"]["optional-dependencies"]
        for requirement in (item for values in extras.values() for item in values):
            name = re.split(r"[<>=!~\[ ]", requirement, maxsplit=1)[0]
            if name in self.OWNER_DISTRIBUTIONS:
                with self.subTest(requirement=requirement):
                    bounds = re.fullmatch(
                        r">=(\d+)\.(\d+)(?:\.\d+)?,<(\d+)\.(\d+)",
                        requirement[len(name):],
                    )
                    self.assertIsNotNone(bounds)
                    lower_major, lower_minor, upper_major, upper_minor = map(int, bounds.groups())
                    self.assertEqual((upper_major, upper_minor), (lower_major, lower_minor + 1))

        package = _load_wasm_package()
        for section in ("dependencies", "devDependencies", "peerDependencies"):
            for name, version in package.get(section, {}).items():
                if name in self.OWNER_NPM:
                    with self.subTest(section=section, package=name):
                        if version.startswith("~"):
                            self.assertRegex(version, r"^~[1-9]\d*\.\d+\.\d+$")
                        else:
                            # An additive owner entry may require a patch floor
                            # while remaining within one tested 0.x minor series.
                            self.assertRegex(version, r"^\^0\.\d+\.\d+$")
