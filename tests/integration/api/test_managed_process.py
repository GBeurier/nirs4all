"""Installed Linux CPU journey for independently approved Python and R runtimes."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset

from tests.integration.api.test_methods_mixed_process import META, PACKAGED, R_NODE, _compose
from tests.integration.parity._dagml_cli import dagml_cli_path

_REQUIRE_SGD = os.environ.get("NIRS4ALL_REQUIRE_PACKAGED_SGD") == "1"
if _REQUIRE_SGD and not os.environ.get("NIRS4ALL_MIXED_RUNTIMES"):
    raise pytest.UsageError("NIRS4ALL_REQUIRE_PACKAGED_SGD requires NIRS4ALL_MIXED_RUNTIMES with the installed SGD example")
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
    if stack and sys.platform == "linux" and sys.byteorder == "little":
        mapped = tmp_path / "mapped"
        predicted = cold.predict(backup, workdir=mapped, transport="sealed_memfd_v1", **fields)
        assert predicted["outputs"] == loaded["outputs"]
        log = (mapped / "r/role/lifecycle.jsonl").read_text().splitlines()
        predictions = {event["node_id"]: event for event in map(json.loads, log) if event["operation"] == "PREDICT"}
        assert predictions.keys() == {R_NODE, META}
        assert predictions[R_NODE]["transport"]["copied_bytes"] == 0
        assert "transport" not in predictions[META]


@pytest.mark.parametrize("streaming", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not _REQUIRE_SGD, reason="requires the installed SGD example")),
], ids=["fixed", "streaming"])
def test_fixed_mixed_regression_from_unfitted_declaration(tmp_path: Path, streaming: bool) -> None:
    """Rebuild all inputs from a backed-up signed request and matching IO rows."""
    from nirs4all_core import native_workspace
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml._model_process import InstalledModel
    from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost, prepare_mixed_regression
    from tests.integration.api.test_methods_multimodal_u07 import _model, example

    providers = json.loads(Path(os.environ["NIRS4ALL_MIXED_RUNTIMES"]).read_bytes())
    model = _model(model__alpha=0.37, source_weights__image=0.9)
    cohort = example.make_cohort(23)
    modules = {}
    options: dict[str, Any] = {}
    tags = ["python", "r"]
    if streaming:
        spec = providers["model"]["installation"]
        installed = InstalledModel(spec["executable"], Path(spec["components"][0]["path"]), "n4a_example_sgd")
        modules["controller:example.python.sgd"] = installed.module
        options = {"packaged": installed.declaration(), "packaged_params": {}}
        tags.append("model")
    request = prepare_mixed_regression(model, cohort, r_alpha=0.41, **options)
    nodes = request["graph"]["nodes"]
    python, r = nodes[:2]
    requirements = [
        {"node": node["id"], "runtime": providers[tag]["installation"]["runtime"], "lock_sha256": providers[tag]["inventory"]["lock_sha256"]}
        for node, tag in zip(nodes, tags, strict=True)
    ]
    core = Path(os.environ["NIRS4ALL_CORE_CLI"])
    host = MixedProcessHost(core, dagml_cli_path(), [providers[tag]["installation"] for tag in reversed(tags)], requirements, modules)
    root = tmp_path.resolve()
    project, backup = root / "original", root / "backup"
    created = native_workspace(project, "create", cli=core, project_id="fixed")
    stored = host.train(project, expected_revision=created["revision"], workdir=root / "train", name="fixed", request=request, cohort=cohort)
    entry = stored["result"]
    native_workspace(project, "backup", destination=str(backup), cli=core, read_only=True)
    shutil.rmtree(root / "train")
    shutil.rmtree(project)
    fresh = example.make_cohort(31, prediction=True)
    loaded = host.predict(backup, expected_revision=stored["revision"], workdir=root / "predict", run_id=entry["run_id"],
                          package_sha256=entry["sha256"], cohort=fresh)
    assert len(loaded["outputs"]) == len(tags)
    train_ids = request["campaign"]["split_invocation"]["fold_set"]["sample_ids"]
    data = cohort.take(train_ids)
    # Check all unseen rows against independent sklearn encoders fit on training observations only.
    features, unseen = [], []
    for name, transformer in model.transformers.items():
        fitted = clone(transformer).fit(data.sources[name].values, data.y)
        weight = (model.source_weights or {}).get(name, 1.0)
        features.append(fitted.transform(data.sources[name].values) * weight)
        unseen.append(fitted.transform(fresh.sources[name].values) * weight)
    expected = {
        python["id"]: clone(model.model).fit(np.hstack(features), data.y).predict(np.hstack(unseen)),
        # The Methods single-source Ridge role scales X on the training pool.
        r["id"]: make_pipeline(StandardScaler(), clone(model.model).set_params(alpha=0.41))
        .fit(data.sources["nir"].values, data.y).predict(fresh.sources["nir"].values),
    }
    if streaming:
        from sklearn.linear_model import SGDRegressor

        # A single full pass is independent of the controller's seven-row batching.
        fold_set = request["campaign"]["split_invocation"]["fold_set"]
        reports = json.loads((root / "predict/transfer/score_set.json").read_bytes())["reports"]
        for fold in [*fold_set["folds"], None]:
            rows = cohort.take(fold["train_sample_ids"]) if fold else data
            estimator = SGDRegressor(penalty=None, shuffle=False, random_state=17, learning_rate="constant", eta0=0.001, max_iter=1, tol=None)
            estimator.fit(rows.sources["nir"].values.astype(np.float64), rows.y)
            if fold:
                valid = cohort.take(fold["validation_sample_ids"])
                report, = [item for item in reports if item["producer_node"] == "model:packaged"
                           and item["partition"] == "validation" and item["fold_id"] == fold["fold_id"]]
                prediction = estimator.predict(valid.sources["nir"].values)
                assert report["row_count"] == len(prediction)
                assert report["metrics"]["rmse"] == pytest.approx(np.sqrt(np.mean((prediction - valid.y) ** 2)), abs=1e-10, rel=0)
            else:
                expected["model:packaged"] = estimator.predict(fresh.sources["nir"].values)
        events = json.loads((root / "predict/model-0/lifecycle.json").read_bytes())
        assert [event["operation"] for event in events] == ["hydrate", "PREDICT", "dispose", "release"]
    for output in loaded["outputs"]:
        block, = output["predictions"]
        actual = dict(zip(block["sample_ids"], block["values"], strict=True))
        assert set(actual) == set(fresh.sample_ids)
        np.testing.assert_allclose(np.asarray([actual[key] for key in fresh.sample_ids]).ravel(),
                                   expected.pop(block["producer_node"]).ravel(), rtol=0, atol=2e-7)
    assert not expected
    restored = json.loads((root / "predict/transfer/training_request.json").read_bytes())
    assert restored == request
    second = native_workspace(root / "second", "create", cli=core, project_id="second")
    repeated = host.train(root / "second", expected_revision=second["revision"], workdir=root / "repeat", name="fixed",
                          request=restored, cohort=cohort)
    assert repeated["result"]["sha256"] == entry["sha256"]
