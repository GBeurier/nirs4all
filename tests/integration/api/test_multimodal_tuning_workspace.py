"""Preserve completed multisource search evidence alongside its selected REFIT."""

import hashlib
import json
from pathlib import Path

from nirs4all_core import native_workspace

from nirs4all.pipeline.dagml.host_container import open_n4a_source
from nirs4all.pipeline.dagml.workspace_record import PROFILE
from tests.integration.api.test_multimodal_tuning import _cohort, _run


def test_retained_multisource_refit_keeps_search_evidence(tmp_path: Path) -> None:
    project = tmp_path / "core"
    native_workspace(project, "create", project_id="multisource-search")
    result = _run(_cohort(), {
        "engine": "n4m", "sampler": "random", "seed": 19, "metric": "rmse",
        "n_trials": 2, "space": {"model__alpha": [0.01, 1.0]},
    }, project)
    try:
        tuning = result.tuning_result
        assert tuning is not None
        assert [trial.state for trial in tuning.trials] == ["COMPLETE", "COMPLETE"]
        scores = [(trial.value, trial.params) for trial in tuning.trials if trial.value is not None]
        assert len(scores) == 2
        value, params = min(scores, key=lambda score: score[0])
        assert tuning.best_value == value
        assert tuning.best_params == params
        with result.export(tmp_path / "selected.n4a").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inventory = native_workspace(project, "list", read_only=True)["result"]
        entry, = inventory["runs"]
        assert entry["host_refit"]["sha256"] == digest
        with open_n4a_source(tmp_path / "selected.n4a") as source:
            manifest = source.require_host().bundle_manifest
        companion = native_workspace(
            project, "read_record", read_only=True, profile=PROFILE, record_id=entry["run_id"],
        )["result"]
        observed = (
            manifest["multimodal_host"].get("tuning"),
            json.loads(companion["payload_json"])["provenance"].get("tuning"),
        )
        expected = tuning.to_dict()
        assert observed == (expected, expected)
    finally:
        result.close()
