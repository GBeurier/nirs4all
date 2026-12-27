"""Tests for the keyword registry Sphinx extension."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirs4all import get_keyword_registry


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
    """Docs builds publish the words of a recipe."""

    extension = _load_extension()
    app = SimpleNamespace(outdir=str(tmp_path / "html"))

    extension.write_keyword_registry_static_artifact(app, None)

    static = tmp_path / "html" / "_static"
    words = json.loads((static / "keyword-registry.json").read_text(encoding="utf-8"))
    assert words == get_keyword_registry()
    assert {"name": "_or_", "place": "generator"}.items() <= next(word for word in words if word["name"] == "_or_").items()


def test_a_changed_copy_of_the_words_changes_no_other_copy() -> None:
    words = get_keyword_registry()
    before = json.dumps(words)
    words[0]["text"] = "changed"
    words.pop()
    assert json.dumps(get_keyword_registry()) == before


def test_keyword_registry_extension_skips_static_json_after_failed_build(tmp_path) -> None:
    """A failed docs build must not publish a misleading fresh registry artifact."""

    extension = _load_extension()
    app = SimpleNamespace(outdir=str(tmp_path / "html"))

    extension.write_keyword_registry_static_artifact(app, RuntimeError("build failed"))

    assert not (tmp_path / "html" / "_static" / "keyword-registry.json").exists()
