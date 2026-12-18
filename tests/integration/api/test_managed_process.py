"""Installed Linux CPU journey for independently approved Python and R runtimes."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset

from tests.integration.api.test_methods_mixed_process import META, PACKAGED, R_NODE, _compose
from tests.integration.parity._dagml_cli import dagml_cli_path

pytestmark = pytest.mark.skipif("NIRS4ALL_MIXED_RUNTIMES" not in os.environ, reason="requires approved Core provider installations")


@pytest.mark.parametrize("stack", [False, True], ids=["installed_regressor", "nested_oof"])
def test_managed_training_backup_and_replay(tmp_path: Path, stack: bool) -> None:
    """Check real binding, worker assignment, stored artifacts and target-free replay."""
    from n4m.roles import Ridge
    from nirs4all_core import native_workspace

    from nirs4all.pipeline.dagml._model_process import InstalledModel
    from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost
    from tests.integration.api.test_methods_multimodal_u07 import example, prepare_qualification

    tmp_path = tmp_path.resolve()
    providers = json.loads(Path(os.environ["NIRS4ALL_MIXED_RUNTIMES"]).read_bytes())
    capture = prepare_qualification(tmp_path / "reference")
    cohort = example.make_cohort(capture["seed"])
    py_id, = capture["node_params"]
    assignments = {py_id: "python", R_NODE: "r"}
    modules = {}
    extra = None
    if stack:
        assignments[META] = "r"
    else:
        assignments[PACKAGED] = "model"
        spec = providers["model"]["installation"]
        extra = InstalledModel(spec["executable"], Path(spec["components"][0]["path"]), "n4a_example_nir")
        modules[extra.declaration()["controller"]["controller_id"]] = extra.module
        assert spec["executable"] != providers["python"]["installation"]["executable"]
    request, files = _compose(capture, cohort, stack=stack, extra=extra)
    requirements = [
        {"node": node, "runtime": providers[tag]["installation"]["runtime"], "lock_sha256": providers[tag]["inventory"]["lock_sha256"]}
        for node, tag in assignments.items()
    ]
    candidates = [providers[key]["installation"] for key in sorted(set(assignments.values()))]
    core = Path(os.environ["NIRS4ALL_CORE_CLI"])
    host = MixedProcessHost(core, dagml_cli_path(), candidates, requirements, modules)
    project, backup = tmp_path / "project", tmp_path / "backup"
    initial = native_workspace(project, "create", cli=core, project_id="mixed")
    train = tmp_path / "train"
    entry = host.train(project, expected_revision=initial["revision"], workdir=train, name="mixed", request=request,
                       cohort=cohort, envelopes=files["data-envelopes"], relations=files["relations"], influence=files["influence"])
    row = entry["result"]
    assert row["training_request_fingerprint"] == row["binding"]["training_request_fingerprint"] == request["request_fingerprint"]
    for node, index in row["binding"]["installation_indices"].items():
        assert candidates[index] == providers[assignments[node]]["installation"]
    assert row["selection_output_id"] == ("output:meta" if stack else "output:prediction")
    native_workspace(project, "backup", destination=str(backup), cli=core, read_only=True)
    for folder in (project, train, tmp_path / "reference"):
        shutil.rmtree(folder)

    envelope, = capture["prediction_envelopes"].values()
    fresh = MultimodalDataset.from_dict(capture["prediction_dataset"])
    fields: dict[str, Any] = {
        "expected_revision": entry["revision"], "run_id": row["run_id"], "package_sha256": row["sha256"],
        "cohort": fresh, "envelopes": dict.fromkeys(files["data-envelopes"], envelope),
    }
    cold = replace(host, installations=candidates[::-1])
    with pytest.raises(ValueError, match="local approval"):
        cold.predict(backup, workdir=tmp_path / "denied", **{**fields, "package_sha256": "0" * 64})
    assert not list((tmp_path / "denied").iterdir())
    with pytest.raises(RuntimeError, match="runtime_installation_coverage"):
        replace(host, installations=candidates[:-1]).predict(backup, workdir=tmp_path / "missing", **fields)
    assert not list((tmp_path / "missing").iterdir())
    replay = tmp_path / "replay"
    loaded = cold.predict(backup, workdir=replay, **fields)
    assert json.loads((replay / "transfer/training_request.json").read_bytes()) == request
    reports = json.loads((replay / "transfer/score_set.json").read_bytes())["reports"]
    assert sum(r["producer_node"] == (META if stack else PACKAGED) for r in reports) == (11 if stack else 12)
    events = [json.loads(line) for line in (replay / "r/role/lifecycle.jsonl").read_text().splitlines()]
    lifecycle = ["hydrate", "PREDICT", "dispose", "release"]
    for node, tag in assignments.items():
        if tag == "r":
            assert [e["operation"] for e in events if e["node_id"] == node] == lifecycle
        else:
            trace = replay / ("python" if tag == "python" else "model-0") / "lifecycle.json"
            assert [e["operation"] for e in json.loads(trace.read_bytes())] == lifecycle
    train_ids = request["campaign"]["split_invocation"]["fold_set"]["sample_ids"]
    assert fresh.y is None and len(fresh.sample_ids) == 12 and set(train_ids).isdisjoint(fresh.sample_ids)
    assert len(loaded["outputs"]) == len(assignments)
    values = {}
    for output in loaded["outputs"]:
        block, = output["predictions"]
        by_id = dict(zip(block["sample_ids"], block["values"], strict=True))
        assert set(by_id) == set(fresh.sample_ids) and len(block["sample_ids"]) == len(by_id)
        values[block["producer_node"]] = np.asarray([by_id[key] for key in fresh.sample_ids]).ravel()
    assert values.keys() == assignments.keys()
    if not stack:
        np.testing.assert_array_equal(values[py_id], capture["expected_prediction"])
    data = cohort.take(train_ids)
    for node, alpha in ((R_NODE, 0.2), (PACKAGED, 2.0)):
        if node in values:
            expected = Ridge(alpha=alpha).fit(data.sources["nir"].values, data.y).predict(fresh.sources["nir"].values)
            np.testing.assert_allclose(values[node], expected.ravel(), rtol=0, atol=1e-10)
