"""Every recipe that the user documentation and the examples show must pass the validator of a run."""

from __future__ import annotations

import ast
import importlib
import json
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from nirs4all.config.validator import validate_pipeline_config
from nirs4all.pipeline.config.step_options import _STEP_OPTIONS

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "source"
PAGES = [ROOT / "README.md", *(page for folder in ("getting_started", "user_guide", "reference", "examples", "migration") for page in sorted((DOCS / folder).rglob("*.md")))]
SAMPLES = sorted(path for path in (ROOT / "examples" / "pipeline_samples").rglob("*") if path.suffix in {".json", ".yaml"})
SCRIPTS = sorted(path for folder in ("user", "developer", "reference") for path in (ROOT / "examples" / folder).rglob("*.py"))
BLOCK = re.compile(r"^(?P<indent>[ \t]*)```(?P<language>python|json|yaml)\b[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.S | re.M)
# This page shows the removed classes beside their replacement.
OLD_IMPORTS = {"user_guide/troubleshooting/migration.md"}


def _blocks(page: Path, *languages: str) -> Iterator[tuple[int, str, str]]:
    text = page.read_text(encoding="utf-8")
    for match in BLOCK.finditer(text):
        if match["language"] in languages:
            yield text.count("\n", 0, match.start()) + 1, match["language"], textwrap.dedent(match["body"])


def _problems(recipe: Any, check_class_paths: bool) -> list[str]:
    """Return the errors and warnings, without the operators that this environment does not have."""
    _, errors, warnings = validate_pipeline_config(recipe, check_class_paths=check_class_paths)
    return [text for text in errors + warnings if "(will be skipped)" not in text and not re.search(r"No module named '(tensorflow|torch|jax|flax|my_model|module)", text)]


def _outline(node: ast.expr) -> Any:
    """Keep the structure of a Python recipe: its keys and its literals. Any other value becomes ``None``."""
    if isinstance(node, ast.List):
        return [_outline(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {key.value: _outline(value) for key, value in zip(node.keys, node.values, strict=True) if isinstance(key, ast.Constant)}
    return node.value if isinstance(node, ast.Constant) and node.value is not Ellipsis else None


def _python_recipes(tree: ast.AST) -> Iterator[tuple[int, Any]]:
    """Find the lists that are named or passed as a pipeline, and the single steps with a step keyword."""
    for node in ast.walk(tree):
        found: list[ast.expr] = []
        if isinstance(node, ast.Assign) and re.search("pipeline", ast.unparse(node.targets[0])):
            found = [node.value]
        elif isinstance(node, ast.Call) and not any(option.arg == "tuning" for option in node.keywords):  # Tuning has its own step names.
            found = [option.value for option in node.keywords if option.arg == "pipeline"]
            if ast.unparse(node.func).endswith((".run", "PipelineConfigs")):
                found += node.args[:1]
        elif isinstance(node, ast.Expr):
            found = [node.value]
        for value in found:
            recipe = _outline(value)
            if isinstance(recipe, dict) and _STEP_OPTIONS.keys() & recipe.keys():
                recipe = [recipe]
            if isinstance(recipe, list) and recipe:
                yield value.lineno, recipe


@pytest.mark.parametrize("path", SAMPLES, ids=lambda path: path.name)
def test_pipeline_sample(path: Path) -> None:
    assert _problems(str(path), check_class_paths=True) == []


def test_json_and_yaml_recipes_of_the_pages() -> None:
    problems = []
    for page in PAGES:
        for line, language, body in _blocks(page, "json", "yaml"):
            try:
                recipe = json.loads(body) if language == "json" else yaml.safe_load(body)
            except (ValueError, yaml.YAMLError):
                continue  # An extract, not a complete recipe.
            if isinstance(recipe, dict) and isinstance(recipe.get("pipeline"), list):
                problems += [f"{page.relative_to(ROOT)}:{line}: {text}" for text in _problems(recipe, check_class_paths=True)]
    assert problems == []


def test_python_recipes_of_the_pages_and_examples() -> None:
    sources = [(page, line, body) for page in PAGES for line, _, body in _blocks(page, "python")]
    sources += [(script, 0, script.read_text(encoding="utf-8")) for script in SCRIPTS]
    problems = []
    for path, line, body in sources:
        if "expand_spec" in body or "resolve_presets" in body:
            continue  # It shows the generator on plain texts, or a recipe before its presets are resolved.
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue  # An extract or a signature.
        for offset, recipe in _python_recipes(tree):
            problems += [f"{path.relative_to(ROOT)}:{line + offset}: {text}" for text in _problems(recipe, check_class_paths=False)]
    assert problems == []


def test_imports_of_the_pages() -> None:
    """A name that a page imports from nirs4all or n4m exists."""
    names = set()
    for page in PAGES:
        if page.is_relative_to(DOCS) and page.relative_to(DOCS).as_posix() in OLD_IMPORTS:
            continue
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
