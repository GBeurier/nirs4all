"""One offline resolution, preparation and restoration scenario for three installed hosts."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def python_client():
    from nirs4all_core import _native_workspace
    from nirs4all_core._native_pipeline import _invoke

    # Exercise the embedded wheel and retain the same locks as the CLI clients.
    os.environ.pop("NIRS4ALL_CORE_CLI", None)
    env = os.environ
    inventories = {}
    approvals = []
    for name, options in [
        (
            "python",
            {
                "python": env["NIRS4ALL_PYTHON_BASE"],
                "uv": env["NIRS4ALL_UV"],
                "wheelhouse": env["NIRS4ALL_WHEELHOUSE"],
            },
        ),
        ("r", {"bundle": env["NIRS4ALL_R_BUNDLE"]}),
    ]:
        lock = json.loads(Path(env[f"NIRS4ALL_{name.upper()}_LOCK"]).read_bytes())
        if name == "python":
            lock["schema"] = "nirs4all.python-wheels.v2"
            Path("approved.json").write_text(json.dumps(lock))
            requirements = {
                **lock,
                "schema": "nirs4all.python-requirements.v1",
                "packages": {
                    package: "==" + wheel["version"]
                    for package, wheel in lock["packages"].items()
                },
            }
            Path("requirements.json").write_text(json.dumps(requirements))
            resolved = _invoke(None, "resolve_python_runtime", requirements, **options)
        else:
            requirements = {
                "schema": "nirs4all.r-requirements.v1",
                "inventory_sha256": lock["inventory_sha256"],
                "version": {"min": lock["version"], "before": "5.0"},
                "packages": {"jsonlite": {"min": "1.0", "before": "3.0"}},
            }
            Path("r-requirements.json").write_text(json.dumps(requirements))
            resolved = _invoke(None, "resolve_r_runtime", requirements, **options)
        assert resolved == lock
        lock = resolved
        reply = _invoke(None, f"runtime-prepare-{name}", lock, destination=Path("first"), **options)
        assert not reply["reused"]
        inventories[name] = {
            **reply["inventory"],
            "resolution": {"spec": lock, "sha256": reply["resolution_sha256"]},
        }
        approvals.append(
            {
                "source": {"runtime": name, **options},
                "lock_sha256": reply["inventory"]["lock_sha256"],
                "resolution_sha256": reply["resolution_sha256"],
            }
        )
        Path(f"first-{name}.json").write_text(json.dumps(reply))
        try:
            _invoke(
                None, f"runtime-prepare-{name}", lock,
                destination=Path("first"),
                restore_inventory_sha256="0" * 64,
                **options,
            )
        except RuntimeError as err:
            assert "runtime_inventory_mismatch" in str(err), err
        else:
            raise AssertionError("Mismatched inventory accepted")

    # Exercise offline binding only. No scientific execution or controller
    # compatibility claim is made for this inert training pair.
    pair = (
        HERE.parents[2]
        / "bindings/rust/nirs4all/tests/fixtures/methods/multi_output_target_claims/explain"
    )
    _native_workspace.native_workspace("history", "create", project_id="restore")
    published = _native_workspace.native_workspace(
        "history",
        "import_training",
        outcome=str(pair / "outcome.json"),
        package=str(pair / "package.json"),
        requirements=[
            {
                "node": node,
                "runtime": runtime,
                "lock_sha256": inventories[runtime]["lock_sha256"],
            }
            for node, runtime in [
                ("model:base", "python"),
                ("model:second", "python"),
                ("transform:snv", "r"),
            ]
        ],
        inventories=list(inventories.values()),
    )
    run_id = published["result"]["run_id"]
    plan = _native_workspace.native_workspace(
        "history", "plan_installations", read_only=True, run_id=run_id
    )
    targets = plan["result"]["targets"]
    assert [t["nodes"] for t in targets] == [
        ["model:base", "model:second"],
        ["transform:snv"],
    ]
    assert all(t["status"] == "approval_required" for t in targets)
    assert str(Path.cwd()) not in json.dumps(plan)
    request = {
        "schema": "nirs4all.runtime-restore.v1",
        "run_id": run_id,
        "workspace_id": published["workspace_id"],
        "expected_revision": published["revision"],
        "approvals": approvals[::-1],
    }
    Path("restore.json").write_text(json.dumps(request))
    for override, reason in [
        ({"workspace_id": "wrong"}, "workspace_identity_mismatch"),
        ({"expected_revision": 0}, "revision_conflict"),
        ({"approvals": approvals[:1]}, "runtime_installation_coverage"),
        ({"approvals": approvals[:1] * 2}, "duplicate_runtime_approval"),
        (
            {
                "approvals": [
                    approvals[0],
                    {**approvals[1], "resolution_sha256": "a" * 64},
                ]
            },
            "runtime_approval_mismatch",
        ),
    ]:
        try:
            _invoke(
                None, "restore_runtimes", {**request, **override}, workspace="history", destination="restored"
            )
        except RuntimeError as err:
            assert reason in str(err), err
        else:
            raise AssertionError(reason)
        assert not list(Path("restored").iterdir())
    restored = _invoke(None, "restore_runtimes", request, workspace="history", destination="restored")
    prepared = restored["prepared"]
    assert not any(p["reused"] for p in prepared)
    verified = _native_workspace.native_workspace(
        "history",
        "verify_installations",
        read_only=True,
        run_id=run_id,
        installations=[p["installation"] for p in prepared],
    )
    assert verified["revision"] == published["revision"]
    assert verified["result"]["installation_indices"] == {
        "model:base": 0,
        "model:second": 0,
        "transform:snv": 1,
    }
    # Use a distinct inert request with preprocessing and one model. It
    # exercises training admission independently of the retained predictor.
    training = (
        pair.parents[1] / "examples/fixtures/training/training_request_refit.v1.json"
    )
    Path("training.json").write_bytes(training.read_bytes())
    binding = {
        "schema": "nirs4all.runtime-bind-training.v1",
        "requirements": [
            r
            for r in published["result"]["requirements"]
            if r["node"] != "model:second"
        ],
        "installations": [p["installation"] for p in prepared[::-1]],
    }
    Path("binding.json").write_text(json.dumps(binding))
    bound = _invoke(None, "bind_training_runtimes", binding, training_request="training.json")
    assert bound["installation_indices"] == {"model:base": 1, "transform:snv": 0}
    Path("bound.json").write_text(json.dumps(bound))
    Path("verified.json").write_text(
        json.dumps({**restored, "prepared": [{**p, "reused": True} for p in prepared]})
    )


def check(root):
    verified = json.loads((root / "verified.json").read_bytes())
    bound = json.loads((root / "bound.json").read_bytes())
    for name in ("r", "octave"):
        assert json.loads((root / f"bound-{name}.json").read_bytes()) == bound
        assert json.loads((root / f"restored-{name}.json").read_bytes()) == verified
    for name in ("python", "r"):
        first, second, third = (
            json.loads((root / f"{step}-{name}.json").read_bytes())
            for step in ("first", "second", "third")
        )
        for step, reply in zip(
            ("first", "second", "third"), (first, second, third), strict=True
        ):
            assert not reply["reused"]
            assert first["resolution_sha256"] == reply["resolution_sha256"]
            assert first["inventory"] == reply["inventory"]
            executable = Path(reply["installation"]["executable"])
            assert executable.is_file() and executable.is_relative_to(root / step)
        if name == "python":
            assert "site-packages" in first["inventory"]["lock"]["components"]
        print(name, first["inventory"]["lock_sha256"])


def main():
    with tempfile.TemporaryDirectory(prefix="provider-") as directory:
        root = Path(directory).resolve()
        for step in ("first", "second", "third", "restored"):
            (root / step).mkdir()
        for command in (
            [sys.executable, "-I", "-B", str(HERE / "providers.py"), "python"],
            [
                os.environ.get("RSCRIPT", "Rscript"),
                "--vanilla",
                str(HERE / "providers.R"),
            ],
            [os.environ.get("OCTAVE", "octave-cli"), "-qf", str(HERE / "providers.m")],
        ):
            subprocess.run(command, cwd=root, check=True)
        check(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["python"]:
        python_client()
    else:
        main()
