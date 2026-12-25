"""Tests for the keyword registry Sphinx extension."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_extension():
    pytest.importorskip("docutils")
    path = Path(__file__).resolve().parents[3] / "docs" / "source" / "_ext" / "keyword_registry.py"
    spec = importlib.util.spec_from_file_location("nirs4all_docs_keyword_registry", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_keyword_registry_extension_writes_static_json_artifact(tmp_path) -> None:
    """Docs builds publish the words of a recipe and the two summary schemas."""

    extension = _load_extension()
    app = SimpleNamespace(outdir=str(tmp_path / "html"))

    extension.write_keyword_registry_static_artifact(app, None)

    static = tmp_path / "html" / "_static"
    words = json.loads((static / "keyword-registry.json").read_text(encoding="utf-8"))
    robustness_summary_schema = json.loads((static / "robustness-summary.schema.json").read_text(encoding="utf-8"))
    tuning_summary_schema = json.loads((static / "tuning-summary.schema.json").read_text(encoding="utf-8"))
    assert {"name": "_or_", "place": "generator"}.items() <= next(word for word in words if word["name"] == "_or_").items()
    assert robustness_summary_schema["$id"] == "https://nirs4all.org/schemas/robustness-summary/v1"
    assert robustness_summary_schema["properties"]["format"]["const"] == "nirs4all.robustness.summary"
    guarantee_schema = robustness_summary_schema["properties"]["conformal_guarantee_status"]
    assert guarantee_schema["type"] == ["object", "null"]
    assert guarantee_schema["properties"]["effective_engine"] == {"type": "string"}
    assert guarantee_schema["properties"]["coverage"] == {"type": "array", "items": {"type": "number"}}
    spectral_replay_schema = robustness_summary_schema["properties"]["spectral_replay"]
    assert spectral_replay_schema["required"] == ["route", "sample_ids_forwarded", "source"]
    assert spectral_replay_schema["properties"]["source"]["enum"] == ["predictor", "predictor_bundle"]
    assert tuning_summary_schema["$id"] == "https://nirs4all.org/schemas/tuning-summary/v1"
    assert tuning_summary_schema["properties"]["format"]["const"] == "nirs4all.tuning.summary"
    assert tuning_summary_schema["properties"]["sampler"] == {"type": ["string", "null"]}
    assert tuning_summary_schema["properties"]["pruner"] == {"type": ["string", "null"]}
    assert tuning_summary_schema["properties"]["seed"] == {"type": ["integer", "null"]}


def test_keyword_registry_extension_skips_static_json_after_failed_build(tmp_path) -> None:
    """A failed docs build must not publish a misleading fresh registry artifact."""

    extension = _load_extension()
    app = SimpleNamespace(outdir=str(tmp_path / "html"))

    extension.write_keyword_registry_static_artifact(app, RuntimeError("build failed"))

    assert not (tmp_path / "html" / "_static" / "keyword-registry.json").exists()
    assert not (tmp_path / "html" / "_static" / "robustness-summary.schema.json").exists()
    assert not (tmp_path / "html" / "_static" / "tuning-summary.schema.json").exists()
