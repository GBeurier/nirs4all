"""Contract tests for the release publication workflow."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

WORKFLOW_PATH = Path(__file__).resolve().parents[3] / ".github/workflows/publish.yml"
WORKFLOWS_DIR = WORKFLOW_PATH.parent
PYPROJECT_PATH = Path(__file__).resolve().parents[3] / "pyproject.toml"


def _load_workflow() -> dict[str, Any]:
    # BaseLoader keeps GitHub's ``on`` key as a string instead of YAML 1.1 bool.
    return cast(dict[str, Any], yaml.load(WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader))


def _load_named_workflow(name: str) -> dict[str, Any]:
    path = WORKFLOWS_DIR / name
    return cast(dict[str, Any], yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader))


def test_manual_dispatch_is_guarded_and_registry_publication_is_verified() -> None:
    workflow = _load_workflow()
    assert set(workflow["on"]) == {"push", "workflow_dispatch"}
    assert "qualification_ref" not in workflow["on"]["workflow_dispatch"]["inputs"]

    jobs = workflow["jobs"]
    assert set(jobs["publish-pypi"]["needs"]) == {"release-preflight", "build", "package-smoke"}
    assert jobs["publish-pypi"]["permissions"] == {"id-token": "write", "contents": "read"}
    assert jobs["publish-pypi"]["environment"] == "pypi"

    verification_steps = [
        step
        for step in jobs["build"]["steps"]
        if step.get("name") == "Verify version consistency"
    ]
    assert len(verification_steps) == 1
    verification = verification_steps[0]
    assert verification["if"] == "needs.release-preflight.outputs.publish_package == 'true'"
    assert "needs.release-preflight.outputs.release_tag" in verification["env"]["RELEASE_TAG"]
    assert 'TAG_VERSION="${TAG_VERSION//-rc./rc}"' in verification["run"]
    assert 'if [[ "$PKG_VERSION" != "$TAG_VERSION" ]]' in verification["run"]

    package = jobs["publish-pypi"]
    assert package["if"] == "needs.release-preflight.outputs.publish_package == 'true'"
    assert "build" in package["needs"]
    image_jobs = _load_named_workflow("publish-docker.yml")["jobs"]
    assert image_jobs["publish-docker"]["needs"] == ["release-preflight"]
    assert "publish-pypi" not in image_jobs

    public_smoke = jobs["post-publish-smoke"]
    assert public_smoke["if"] == "needs.release-preflight.outputs.publish_package == 'true'"
    assert "publish-pypi" in public_smoke["needs"]
    smoke_steps = {step.get("name"): step for step in public_smoke["steps"]}
    install_script = smoke_steps["Install the exact PyPI release"]["run"]
    verify_script = smoke_steps["Verify public installed package metadata, origins and native ABI"]["run"]
    assert "--index-url https://pypi.org/simple/" in install_script
    assert '"nirs4all==${package_version}"' in install_script
    assert 'cd "$RUNNER_TEMP"' in verify_script
    assert 'scripts/smoke_installed_package.py" --source-root "$source_root"' in verify_script
    assert "python -m pip check" in verify_script
    assert "pytest" not in install_script + verify_script

    metadata_steps = [
        step
        for step in image_jobs["publish-docker"]["steps"]
        if step.get("uses") == "docker/metadata-action@v6"
    ]
    assert len(metadata_steps) == 1
    assert (
        "type=raw,value=latest,enable=${{ needs.release-preflight.outputs.prerelease == 'false' }}"
        in metadata_steps[0]["with"]["tags"]
    )


@pytest.mark.skipif(os.name == "nt", reason="runs a step of a Linux workflow in bash")
@pytest.mark.parametrize(("version", "expected"), [("1.8.0", 1), ("1.7.0", 0), ("1.8.0rc1", 0)])
def test_release_build_checks_final_citations_even_on_dry_runs(tmp_path: Path, version: str, expected: int) -> None:
    steps = _load_workflow()["jobs"]["build"]["steps"]
    names = [step.get("name") for step in steps]
    gate = names.index("Verify final release citations")
    assert gate < names.index("Build the qualified distributions")
    assert "if" not in steps[gate]

    (tmp_path / "scripts").mkdir()
    checker = "scripts/check_doc_metadata.py"
    (tmp_path / checker).write_bytes((PYPROJECT_PATH.parent / checker).read_bytes())
    (tmp_path / "nirs4all").mkdir()
    (tmp_path / "nirs4all/__init__.py").write_text(f'__version__ = "{version}"\n')
    (tmp_path / ".zenodo.json").write_text('{"title": "nirs4all", "version": "1.7.0"}')
    (tmp_path / "Dockerfile").write_text("FROM python:3.11\n")
    # The step calls "python": use the one that runs the tests.
    environment = {**os.environ, "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])}
    result = subprocess.run(["bash", "-ec", steps[gate]["run"]], cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=10)
    assert result.returncode == expected, result.stdout + result.stderr
    if expected:
        assert ".zenodo.json" in result.stdout


@pytest.mark.parametrize("project", ["packaged_regressor", "packaged_sgd"])
def test_worker_examples_target_the_current_sdk_series(project: str) -> None:
    """The isolated worker resolver must be able to install the released SDK."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    from nirs4all import __version__

    manifest = PYPROJECT_PATH.parent / "examples" / "developer" / project / "pyproject.toml"
    dependencies = tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]["dependencies"]
    sdk, = [req for req in map(Requirement, dependencies) if req.name == "nirs4all"]
    version = Version(__version__)
    assert sdk.specifier == SpecifierSet(f">={version.major}.{version.minor},<{version.major}.{version.minor + 1}")


def test_release_metadata_closes_the_published_v1_stack_and_legal_files() -> None:
    """The base wheel owns Studio's full V1 runtime and dual-license notices."""

    with PYPROJECT_PATH.open("rb") as stream:
        pyproject = tomllib.load(stream)

    dependencies = set(pyproject["project"]["dependencies"])
    assert {
        "dag-ml>=0.13,<0.14",
        "dag-ml-data>=0.3,<0.4",
        "nirs4all-io>=0.8,<0.9",
        "nirs4all-formats>=0.6,<0.7",
        "nirs4all-core>=0.11,<0.12",
        "nirs4all-methods>=1.11,<1.12",
        "pls4all>=1.11,<1.12",
    } <= dependencies
    assert pyproject["project"]["license"] == "CeCILL-2.1 OR AGPL-3.0-or-later"
    assert set(pyproject["project"]["license-files"]) == {
        "LICENSE",
        "LICENSING.md",
        "THIRD_PARTY_NOTICES.md",
        "LICENSES/*",
    }


def test_release_type_checks_use_the_same_mypy_series() -> None:
    for workflow, job_name in (("CI.yaml", "type-check"), ("pre-publish.yml", "mypy")):
        steps = _load_named_workflow(workflow)["jobs"][job_name]["steps"]
        assert any('"mypy>=2.3.1,<2.4"' in step.get("run", "") for step in steps)
        assert any(step.get("run") == "mypy nirs4all" for step in steps)


def test_github_delivery_checks_keep_scientific_suites_local() -> None:
    """GitHub builds and verifies packages and runs pytest; release qualification and examples stay local."""

    ci = _load_named_workflow("CI.yaml")
    assert set(ci["on"]) == {"push", "pull_request"}
    assert {"main", "rc/**", "release/**"} <= set(ci["on"]["push"]["branches"])
    assert set(ci["jobs"]) == {"lint", "type-check", "tests", "minimum-versions", "package-smoke"}

    docs = _load_named_workflow("docs-quality.yml")
    assert {"main", "rc/**", "release/**"} <= set(docs["on"]["push"]["branches"])
    assert {".zenodo.json", "README.md"} <= set(docs["on"]["pull_request"]["paths"])

    for workflow_name, job_name in (
        ("CI.yaml", "package-smoke"), ("publish.yml", "package-smoke"),
        ("shared-test-and-docs.yml", "run-tests"), ("pre-publish.yml", "test-build"),
    ):
        job = _load_named_workflow(workflow_name)["jobs"][job_name]
        assert "strategy" not in job
        steps = job["steps"]
        install_index = next(index for index, step in enumerate(steps) if "pip install dist/*.whl" in step.get("run", ""))
        smoke_index = next(index for index, step in enumerate(steps) if "scripts/smoke_installed_package.py" in step.get("run", ""))
        assert install_index < smoke_index
        assert "if" not in steps[install_index] and "if" not in steps[smoke_index]
        assert 'cd "$RUNNER_TEMP"' in steps[smoke_index]["run"]
        assert "--source-root" in steps[smoke_index]["run"]
        assert "python -m pip check" in steps[smoke_index]["run"]

    shared = _load_named_workflow("shared-test-and-docs.yml")
    assert shared["jobs"]["run-tests"]["if"] == "${{ !inputs.skip-tests }}"
    trigger = _load_named_workflow("full-dagml-tests.yml")
    assert set(trigger["on"]) == {"workflow_dispatch"}
    assert trigger["jobs"]["exhaustive"]["uses"] == "./.github/workflows/shared-test-and-docs.yml"
    assert trigger["jobs"]["exhaustive"]["with"]["skip-tests"] == "false"
    assert trigger["jobs"]["exhaustive"]["with"]["upload-coverage"] == "false"

    for workflow_name in ("pre-publish.yml", "publish.yml"):
        workflow = _load_named_workflow(workflow_name)
        assert "local-qualification" not in workflow["jobs"]
        assert "scripts/verify_local_qualification.py" not in yaml.safe_dump(workflow)
    examples = _load_named_workflow("examples.yml")
    assert set(examples["on"]) == {"workflow_dispatch"}
    assert set(examples["jobs"]) == {"example-source"}
    assert "python -m compileall -q examples/user examples/developer examples/reference" in yaml.safe_dump(examples["jobs"])

    for workflow_name in ("CI.yaml", "publish.yml", "shared-test-and-docs.yml", "pre-publish.yml", "examples.yml"):
        jobs = _load_named_workflow(workflow_name)["jobs"]
        commands = "\n".join(step.get("run", "") for job in jobs.values() for step in job.get("steps", []))
        assert ("python -m pytest" in commands) == (workflow_name == "CI.yaml")
        assert "run_full_dagml_pytest.py" not in commands
        assert "run_ci_examples.sh" not in commands


def _pytest_commands(job: dict[str, Any]) -> list[list[str]]:
    return [step["run"].split() for step in job["steps"] if "python -m pytest" in step.get("run", "")]


def _selected_test_files(arguments: list[str]) -> set[Path]:
    """The test files one pytest command line selects, from its path and ``--ignore`` arguments."""
    root = WORKFLOW_PATH.parents[2]
    ignored = [root / argument.split("=", 1)[1] for argument in arguments if argument.startswith("--ignore=")]
    selected: set[Path] = set()
    for argument in arguments:
        if not argument.startswith("tests/"):
            continue
        path = root / argument
        assert path.exists(), f"workflow selects a missing test path: {argument}"
        files = [path] if path.is_file() else path.rglob("test_*.py")
        selected.update(file for file in files if not any(file == skip or skip in file.parents for skip in ignored))
    return selected


def test_hosted_pytest_runs_the_whole_suite_and_nothing_is_silently_excluded() -> None:
    """Every test file runs in the nightly workflow; pull requests run all but the named slow suites."""

    root = WORKFLOW_PATH.parents[2]
    every_test_file = set((root / "tests").rglob("test_*.py"))

    fast = _load_named_workflow("CI.yaml")["jobs"]["tests"]
    (fast_command,) = _pytest_commands(fast)
    assert fast["env"]["CUDA_VISIBLE_DEVICES"] == ""
    slow_suites = {"tests/integration/parity", "tests/integration/api", "tests/integration/pipeline", "tests/e2e"}
    assert {argument.split("=", 1)[1] for argument in fast_command if argument.startswith("--ignore=")} == slow_suites
    deferred = every_test_file - _selected_test_files(fast_command)
    assert deferred and all(any((root / suite) in file.parents for suite in slow_suites) for file in deferred)

    full = _load_named_workflow("tests-full.yml")
    assert {"schedule", "workflow_dispatch"} <= set(full["on"])
    job = full["jobs"]["suite"]
    assert str(job["strategy"]["fail-fast"]).lower() == "false"
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == ""
    shard_command, serial_command = _pytest_commands(job)
    assert "${{" in " ".join(shard_command) and "-n 0" in " ".join(serial_command)
    covered = _selected_test_files(serial_command)
    for shard in job["strategy"]["matrix"]["include"]:
        files = _selected_test_files(shard["selection"].split())
        assert files, shard["shard"]
        assert not files & covered, f"{shard['shard']} repeats a test file of another shard"
        covered |= files
    assert covered == every_test_file

    # Hosted runs are CPU-only: gpu is the single marker they deselect, and no test is
    # deselected by keyword or node id.
    for command in (fast_command, shard_command, serial_command):
        line = " ".join(command)
        assert line.startswith("python -m pytest ")
        assert [command[index + 1:index + 3] for index, word in enumerate(command) if word == "-m"][1:] in ([['"not', 'gpu"']], [])
        assert "-k" not in command and not any(word.startswith("--deselect") for word in command)
    assert '-m "not gpu"' in " ".join(fast_command) and '-m "not gpu"' in " ".join(shard_command)


@pytest.mark.skipif(os.name == "nt", reason="runs a step of a Linux workflow in bash")
@pytest.mark.parametrize("changed_science", [False, True])
def test_publication_refuses_checkout_that_differs_from_immutable_tag(tmp_path: Path, changed_science: bool) -> None:
    """Package gates must run against the immutable release commit."""
    workflow = _load_workflow()
    root = tmp_path / "tag"

    def commit(directory: Path, contents: dict[str, str]) -> str:
        for name, value in contents.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        subprocess.run(["git", "init", "--quiet", str(directory)], check=True)
        subprocess.run(["git", "-C", str(directory), "add", "."], check=True)
        subprocess.run([
            "git", "-C", str(directory), "-c", "user.name=CI fixture", "-c", "user.email=ci@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture",
        ], check=True)
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()

    tag = commit(root, {"nirs4all/__init__.py": "qualified package\n"})
    if changed_science:
        commit(root, {"nirs4all/__init__.py": "unqualified scientific change\n"})
    for name in ("package-smoke",):
        steps = workflow["jobs"][name]["steps"]
        checkout = next(step for step in steps if step.get("uses") == "actions/checkout@v6")
        assert "needs.release-preflight.outputs.tag_sha" in checkout["with"]["ref"]
        guard = next(step for step in steps if step.get("name") == "Verify checked out commit matches publication target")
        result = subprocess.run(
            ["bash", "-e", "-c", guard["run"]], cwd=root,
            env={**os.environ, "EXPECTED_TAG_SHA": tag}, capture_output=True, text=True, check=False,
        )
        assert (result.returncode != 0) == changed_science, result.stdout + result.stderr
