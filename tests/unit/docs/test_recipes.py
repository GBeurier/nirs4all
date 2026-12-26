"""Every recipe that the user documentation and the examples show has the keywords, classes and parameters of a run."""

from __future__ import annotations

import ast
import importlib
import json
import re
import textwrap
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from nirs4all.pipeline.config.step_options import _STEP_OPTIONS, warn_unused_step_keys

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


def _component_errors(node: Any, is_step: bool = True) -> Iterator[str]:
    """Build every operator of a step and describe those that fail.

    A text names a class where a step or its operator is expected (``is_step``), and is a plain value elsewhere.
    """
    from nirs4all.controllers.splitters.fold_file_loader import is_fold_file
    from nirs4all.pipeline.config import component_serialization as components
    from nirs4all.pipeline.config.generator import GENERATION_KEYWORDS, GENERATOR_OPTIONS, expand_spec_iter
    from nirs4all.pipeline.dagml.run_backend import _is_chart_step
    from nirs4all.pipeline.dagml.steps import _RESERVED_STEP_KEYS, _apply_model_params
    from nirs4all.pipeline.dagml_bridge import _require_imported

    children: list[tuple[Any, bool]] = []
    if isinstance(node, list):
        children = [(item, is_step) for item in node]
    elif isinstance(node, dict):
        # The choices beside a model are values of its parameters.
        steps_of_choices = GENERATION_KEYWORDS if node.keys().isdisjoint({"model", "class"}) else frozenset()
        for key, value in node.items():
            if key in ("branch", "steps") and isinstance(value, dict) and components._SEPARATION_KEYS.isdisjoint(value):
                value = list(value.values())  # The keys are the names of the branches.
            if key not in components._DESCRIPTIVE_KEYS:
                holds_steps = key in ("model", "preprocessing", "y_processing", "branch", "steps") or key in steps_of_choices
                if key == "split":
                    holds_steps = not is_fold_file(value)
                children.append((value, is_step and holds_steps))
    errors = [error for child, holds_steps in children for error in _component_errors(child, holds_steps)]
    yield from errors
    is_model = is_step and isinstance(node, dict) and "model" in node
    is_component = components._declares_component(node) if isinstance(node, dict) else is_step and isinstance(node, str) and not _is_chart_step(node)
    if errors or not (is_model or is_component):
        return
    if is_model:
        parameters = {key: value for key, value in node.items() if key not in _RESERVED_STEP_KEYS}
        for generator in ("_grid_", "_zip_"):
            grid = parameters.pop(generator, {})
            parameters.update({name: values if isinstance(values, dict) else {"_or_": values} for name, values in grid.items()})
        sweep = {key: parameters.pop(key) for key in (GENERATION_KEYWORDS | GENERATOR_OPTIONS) & parameters.keys()}
        if "param" in parameters:  # {"model": ..., "_range_": [1, 5], "param": "n_components"}
            parameters[parameters.pop("param")] = sweep
        node = {"model": node["model"], **(node.get("model_params") or {}), **parameters}
    try:
        # The alternatives of a generator are checked one by one above. Its first variant is enough for the names.
        built = components.deserialize_component(next(iter(expand_spec_iter(node))), strict_imports=True)
        if is_model:
            _apply_model_params([built])
        _require_imported(built["model"] if is_model else built)
    except Exception as exc:  # A constructor can raise anything.
        yield str(exc)


def _problems(steps: list[Any], check_class_paths: bool) -> list[str]:
    """Return the errors and warnings, without the operators that this environment does not have."""
    problems: list[str] = []
    for number, step in enumerate(steps, 1):
        with warnings.catch_warnings(record=True) as ignored_keys:
            warnings.simplefilter("always")
            try:
                warn_unused_step_keys(step)
            except NotImplementedError as exc:
                problems.append(f"Step {number}: {exc}")
        problems += [f"Step {number}: {item.message}" for item in ignored_keys]
        if check_class_paths:
            problems += [f"Step {number}: {error}" for error in _component_errors(step)]
    return [text for text in problems if not re.search(r"No module named '(tensorflow|torch|jax|flax|my_model|module)", text)]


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
    text = path.read_text(encoding="utf-8")
    recipe = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    assert _problems(recipe if isinstance(recipe, list) else recipe.get("pipeline") or recipe["steps"], check_class_paths=True) == []


def test_json_and_yaml_recipes_of_the_pages() -> None:
    problems = []
    for page in PAGES:
        for line, language, body in _blocks(page, "json", "yaml"):
            try:
                recipe = json.loads(body) if language == "json" else yaml.safe_load(body)
            except (ValueError, yaml.YAMLError):
                continue  # An extract, not a complete recipe.
            if isinstance(recipe, dict) and isinstance(recipe.get("pipeline"), list):
                problems += [f"{page.relative_to(ROOT)}:{line}: {text}" for text in _problems(recipe["pipeline"], check_class_paths=True)]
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
