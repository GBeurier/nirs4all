"""Rebind a retained DAG package to explicit local components without execution."""

import hashlib
import json
from pathlib import Path

import pytest
from nirs4all_core._native_workspace import native_workspace


def test_training_installations(tmp_path: Path) -> None:
    project = tmp_path / "history"
    native_workspace(project, "create", project_id="fixture")
    executable = tmp_path / "interpreter"
    executable.write_bytes(b"not an executable")
    library = tmp_path / "lib"
    library.mkdir()
    module = library / "model.py"
    module.write_bytes(b"raise AssertionError()")
    transform = tmp_path / "transform"
    transform.write_bytes(b"fixture")
    model_spec = {
        "runtime": "example",
        "executable": str(executable),
        "components": [{"id": "lib", "path": str(library)}],
    }
    transform_spec = {
        **model_spec,
        "components": [{"id": "lib", "path": str(transform)}],
    }

    def measure(spec):
        result = native_workspace(
            project, "runtime_inventory", installation=spec, read_only=True
        )["result"]
        assert str(tmp_path) not in json.dumps(result)
        canonical = json.dumps(result["lock"], sort_keys=True, separators=(",", ":"))
        assert result["lock_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
        return result

    model = measure(model_spec)
    transform = measure(transform_spec)
    pair = (
        Path(__file__).resolve().parents[2]
        / "rust/nirs4all/tests/fixtures/methods/multi_output_target_claims/explain"
    )
    requirements = [
        {"node": node, "runtime": "example", "lock_sha256": lock}
        for node, lock in (
            ("model:base", model["lock_sha256"]),
            ("model:second", model["lock_sha256"]),
            ("transform:snv", transform["lock_sha256"]),
        )
    ]

    def retain(*inventories):
        return native_workspace(
            project,
            "import_training",
            outcome=str(pair / "outcome.json"),
            package=str(pair / "package.json"),
            requirements=requirements,
            inventories=list(inventories),
        )

    with pytest.raises(RuntimeError, match="runtime_installation_coverage"):
        retain(model)
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        retain(model, model)
    changed = {**model, "lock": {**model["lock"], "arch": "changed"}}
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        retain(changed, transform)
    with pytest.raises(RuntimeError, match="unknown field"):
        retain({**model, "path": str(executable)}, transform)
    reply = retain(model, transform)
    assert retain(transform, model) == reply
    entry = reply["result"]
    assert reply["revision"] == 1

    def verify(*specs):
        return native_workspace(
            project,
            "verify_installations",
            installations=list(specs),
            run_id=entry["run_id"],
            read_only=True,
        )["result"]

    def plan():
        return native_workspace(
            project, "plan_installations", run_id=entry["run_id"], read_only=True
        )["result"]

    attached = plan()
    assert len(attached["targets"]) == 2
    assert all(
        item["status"] == "attachment_required" and item["resolution"] is None
        for item in attached["targets"]
    )
    verified = verify(transform_spec, model_spec)
    assert verified["installation_indices"] == {
        "model:base": 1,
        "model:second": 1,
        "transform:snv": 0,
    }
    assert verified["controllers"] == entry["controllers"]
    assert (
        verified["package_sha256"]
        == hashlib.sha256((pair / "package.json").read_bytes()).hexdigest()
    )
    with pytest.raises(RuntimeError, match="runtime_installation_coverage"):
        verify(model_spec)
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        verify(model_spec, model_spec)
    (library / "extra").write_bytes(b"")
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        verify(model_spec, transform_spec)
    executable.unlink()
    assert plan() == attached
    backup = tmp_path / "copy"
    native_workspace(project, "backup", destination=str(backup), read_only=True)
    view = native_workspace(backup, "list", read_only=True)
    assert view["result"]["runs"] == [entry]
    assert entry["inventories"] == sorted(
        [model, transform], key=lambda item: item["lock_sha256"]
    )
    view = native_workspace(project, "query", run_id=entry["run_id"], read_only=True)
    assert view["revision"] == 1
    assert (
        view["result"]["score_set"]
        == json.loads((pair / "outcome.json").read_bytes())["score_set"]
    )
