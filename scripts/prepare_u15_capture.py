"""Stage the pinned U15 Octave adapter and generate its input using installed Node packages."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# Last DAG tree containing the Methods campaign harness. Only the fixture,
# adapter and test drivers come from this tree. Runtime code comes from npm.
HARNESS = "efc6d07389c161321d07d378f54f2c05a8003cf3"
FILES = (
    "scripts/qualify_multimodal_methods_hpo_octave.py",
    "scripts/matrix_sidecar.py",
    "scripts/smoke_wasm_multimodal_methods_hpo.mjs",
    "scripts/replay_wasm_role_pipeline_archive.mjs",
    "scripts/fixtures/methods_four_source_relation_identity.json",
    "examples/adapters/octave_methods_roles_adapter.m",
    "examples/fixtures/training/training_request_refit.v1.json",
    "crates/dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json",
)


def prepare(repository: Path, modules: Path, output: Path) -> Path:
    """Create a fresh adapter directory without changing the Git checkout or installed packages."""
    modules = modules.resolve(strict=True)
    for name, series in (("dag-ml-wasm", "0.12"), ("@nirs4all/methods", "1.10"), ("nirs4all", "0.10")):
        metadata = json.loads((modules / name / "package.json").read_bytes())
        if metadata["name"] != name or not metadata["version"].startswith(series + "."):
            raise ValueError(f"U15 requires {name} {series}.x")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for relative in FILES:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output([
            "git", "--no-replace-objects", "-C", str(repository), "cat-file", "blob", f"{HARNESS}:{relative}",
        ]))

    core = modules / "nirs4all/src"
    # The frozen driver expects the controller and optimizer next to the DAG
    # binding. Node resolves the links to the current owners for their imports.
    with TemporaryDirectory(dir=output) as temporary:
        for directory, files in (
            (modules / "dag-ml-wasm", ("package.json", "dag_ml_wasm.js", "dag_ml_wasm_bg.wasm")),
            (core / "methods", ("n4m_controller.mjs", "n4m_hpo_optimizer.mjs")),
        ):
            for filename in files:
                (Path(temporary) / filename).symlink_to((directory / filename).resolve(strict=True))
        capture = Path(temporary) / "node-capture.json"
        subprocess.run(
            ["node", str(output / "scripts/smoke_wasm_multimodal_methods_hpo.mjs"), temporary,
             str(modules / "@nirs4all/methods/dist"), str(capture)],
            check=True, env={**os.environ, "NIRS4ALL_CORE_WASM_MODULE": str(core / "index.js")},
        )
        archive = json.loads(capture.read_bytes())["completeArchive"]["archiveV2"]
        if not archive["coreTransportQualified"] or not archive["semanticClosureValidated"] or len(archive["consumers"]) != 1:
            raise RuntimeError("U15 requires an independent Core archive replay")
        return capture.rename(output / capture.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dag-repo", type=Path, required=True, help=f"Local DAG-ML repository with commit {HARNESS}")
    parser.add_argument("--node-modules", type=Path, required=True, help="Installed DAG-ML, Methods and Core npm packages")
    parser.add_argument("--output", type=Path, required=True, help="New directory for --dag-ml-root and node-capture.json")
    args = parser.parse_args()
    print(prepare(args.dag_repo, args.node_modules, args.output))
