"""Every recipe that the user documentation and the examples show has the keywords, classes and parameters of a run."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import textwrap
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

import nirs4all

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "source"
PAGES = [ROOT / "README.md", *(page for folder in ("guide", "getting_started", "user_guide", "reference", "examples", "migration") for page in sorted((DOCS / folder).rglob("*.md")))]
SAMPLES = sorted(path for path in (ROOT / "examples" / "pipeline_samples").rglob("*") if path.suffix in {".json", ".yaml"})
SCRIPTS = sorted(path for folder in ("user", "developer", "reference") for path in (ROOT / "examples" / folder).rglob("*.py"))
BLOCK = re.compile(r"^(?P<indent>[ \t]*)```(?P<language>python|json|yaml)\b[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.S | re.M)


FUNCTION = re.compile(r"(?<![\w./@:-])nirs4all\.([A-Za-z_]\w*)")


def _blocks(page: Path, *languages: str) -> Iterator[tuple[int, str, str]]:
    text = page.read_text(encoding="utf-8")
    for match in BLOCK.finditer(text):
        if match["language"] in languages:
            yield text.count("\n", 0, match.start()) + 1, match["language"], textwrap.dedent(match["body"])


def test_functions_of_the_guide() -> None:
    """A name that the guide writes as `nirs4all.<name>` is a public name or a module of the package."""
    missing = []
    for page in sorted((DOCS / "guide").glob("*.md")):
        text = re.sub(r"^```matlab\n.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
        code = "\n".join(re.findall(r"^```python\n.*?^```|`[^`\n]+`", text, flags=re.S | re.M))
        missing += [f"{page.name}: nirs4all.{name}" for name in sorted(set(FUNCTION.findall(code))) if name not in nirs4all.__all__ and not importlib.util.find_spec(f"nirs4all.{name}")]
    assert missing == []


def test_imports_of_the_pages() -> None:
    """A name that a page imports from nirs4all or n4m exists."""
    names = set()
    for page in PAGES:
        for _, _, body in _blocks(page, "python"):
            try:
                tree = ast.parse(body)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in {"nirs4all", "n4m"}:
                    names |= {(node.module, alias.name, page.relative_to(ROOT).as_posix()) for alias in node.names}
    missing = []
    for module_name, name, page_name in sorted(names):
        try:
            module = importlib.import_module(module_name)
            if not hasattr(module, name):
                importlib.import_module(f"{module_name}.{name}")
        except ImportError as error:
            if (error.name or "").split(".")[0] in {"nirs4all", "n4m"}:
                missing.append(f"{page_name}: from {module_name} import {name}")
    assert missing == []
