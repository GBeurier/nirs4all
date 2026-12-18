"""Opt-in installed package proof. See examples/developer/packaged_regressor."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from importlib.metadata import distributions
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from nirs4all.pipeline.dagml._model_process import InstalledModel
from tests.integration.api.test_methods_mixed_process import PACKAGED, R_NODE, _cold_replay, _compose, _run, _worker_site

pytestmark = pytest.mark.skipif(os.environ.get("NIRS4ALL_REQUIRE_PACKAGED_PROCESS") != "1", reason="requires a second Python minor with the example wheel and R")


def _installation() -> InstalledModel:
    """Require the explicit wheel installation, without importing its code here."""
    worker = InstalledModel(os.environ["NIRS4ALL_PACKAGED_PYTHON"], Path(os.environ["NIRS4ALL_PACKAGED_SITE"]), "n4a_example_nir")
    version = subprocess.check_output([worker.interpreter, "-I", "-S", "-c", "import sys; print(sys.version_info.minor)"], text=True)
    assert int(version) != sys.version_info.minor
    distribution, = distributions(path=[str(worker.site)], name="n4a-example-nir")
    assert distribution.version == worker.declaration()["controller"]["controller_version"] == "1.0.0"
    assert worker.declaration()["controller"]["controller_id"] == "controller:example.python.nir"
    assert "n4a_example_nir/controller.json" in {str(f) for f in distribution.files or ()}
    return worker


def test_installed_regression_controller(tmp_path: Path) -> None:
    """One signed DAG, three separate model processes and a cold target-free replay."""
    from n4m.roles import Ridge

    from tests.integration.api.test_methods_multimodal_u07 import example, prepare_qualification

    tmp_path = tmp_path.resolve()
    site, extra = _worker_site(tmp_path), _installation()
    capture = prepare_qualification(tmp_path / "reference")
    cohort = example.make_cohort(capture["seed"])
    request, files = _compose(capture, cohort, extra=extra)
    py_id, = capture["node_params"]
    refused = tmp_path / "foreign.json"
    with pytest.raises(ValueError, match="approved installation"):
        extra.prepare(refused, node_id=R_NODE, dataset=cohort.to_dict(), envelopes=files["data-envelopes"], training_request=request)
    assert not refused.exists()
    work = tmp_path / "training"
    result = _run(work, site, request, cohort, files, extra=extra)
    outcome, package = result["outcome"], result["portable_package"]
    assert outcome["selection_output_id"] == "output:prediction"
    assert {b["binding_id"]: b["node_id"] for b in package["output_bindings"]} == {"output:prediction": py_id, "output:r": R_NODE, "output:packaged": PACKAGED}
    original, = capture["package"]["execution_bundle"]["raw_artifact_payloads"].values()
    payloads = package["execution_bundle"]["raw_artifact_payloads"]
    assert len(payloads) == 3 and original in payloads.values()
    assert [b["load_mode"] for b in package["artifact_bindings"]] == ["native_portable"] * 3
    assert [e for e in outcome["oof_averages"] if e["predictions"]["producer_node"] == py_id] == capture["training_outcome"]["oof_averages"]
    reports = outcome["score_set"]["reports"]
    assert Counter(r["producer_node"] for r in reports) == {py_id: 12, R_NODE: 12, PACKAGED: 12}

    fold_set = outcome["effective_plan"]["fold_set"]
    train = fold_set["sample_ids"]
    test = files["data-envelopes"][PACKAGED + ".x"]["predict_cohort"]["physical_sample_ids"]
    assert len(train) == 36 and len(test) == 12 and set(train).isdisjoint(test)
    scopes = [f["train_sample_ids"] for f in fold_set["folds"]] + [train]
    assert list(map(len, scopes)) == [24, 24, 24, 36]
    events = json.loads((work / "packaged/lifecycle.json").read_text())
    for stream in (events, json.loads((work / "python/lifecycle.json").read_text()), [json.loads(line) for line in (work / "r/role/lifecycle.jsonl").read_text().splitlines()]):
        assert [e["sample_ids"] for e in stream if e["operation"] == "fit"] == scopes
    assert [e["views"] for e in events if "views" in e] == [
        *({"validation": fold["validation_sample_ids"], "test": test} for fold in fold_set["folds"]),
        {"final": train, "test": test},
    ]
    assert sum(e["operation"] == "dispose" for e in events) == 4

    # Compare every raw fold and REFIT report to independent calls on the exact keyed population.
    assert cohort.y is not None
    targets = dict(zip(cohort.sample_ids, cohort.y, strict=True))
    for fold, ids in zip([*fold_set["folds"], None], scopes, strict=True):
        model = Ridge(alpha=2.0).fit(cohort.take(ids).sources["nir"].values, np.asarray([targets[k] for k in ids]))
        fold_id = fold["fold_id"] if fold else None
        primary = ("validation", fold["validation_sample_ids"]) if fold else ("final", train)
        for partition, keys in (primary, ("test", test)):
            report, = [r for r in reports if r["producer_node"] == PACKAGED and r["partition"] == partition and r["fold_id"] == fold_id]
            prediction = model.predict(cohort.take(keys).sources["nir"].values).ravel()
            rmse = np.sqrt(np.mean((prediction - np.asarray([targets[k] for k in keys])) ** 2))
            assert report["row_count"] == len(keys)
            assert report["metrics"]["rmse"] == pytest.approx(rmse, abs=1e-10, rel=0)

    fresh, values = _cold_replay(tmp_path, site, request, capture, files, package, extra=extra)
    audit = json.loads((tmp_path / "replay/packaged/lifecycle.json").read_text())
    assert [e["operation"] for e in audit] == ["hydrate", "PREDICT", "dispose", "release"]
    physical = next(iter(capture["prediction_envelopes"].values()))["predict_cohort"]["physical_sample_ids"]
    assert audit[1]["views"] == {"final": physical}
    assert set(physical) == set(fresh.sample_ids)
    np.testing.assert_array_equal(values[py_id], capture["expected_prediction"])
    np.testing.assert_allclose(values[PACKAGED], model.predict(fresh.sources["nir"].values).ravel(), atol=1e-10, rtol=0)
    assert all(not np.allclose(a, b) for a, b in combinations(values.values(), 2))
