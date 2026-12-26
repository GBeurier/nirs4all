"""Every ``nirs4all`` name that a page of the documentation or an example uses exists."""

from __future__ import annotations

import ast
import importlib
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "source"
# These two folders name what earlier versions had.
EARLIER = {"legacy", "migration"}
PAGES = [
    *(ROOT / name for name in ("README.md", "AGENTS.md", "AGENT_OPERATIONS.md", ".github/copilot-instructions.md", "docs/AGENT_WORKFLOW.md", "examples/README.md")),
    *(page for page in sorted(DOCS.rglob("*.md")) if page.relative_to(DOCS).parts[0] not in EARLIER),
]
SCRIPTS = sorted(path for folder in ("user", "developer", "reference") for path in (ROOT / "examples" / folder).rglob("*.py"))
BLOCK = re.compile(r"^(?P<indent>[ \t]*)```python\b[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.S | re.M)


def _codes() -> Iterator[tuple[Path, str]]:
    for page in PAGES:
        for block in BLOCK.finditer(page.read_text(encoding="utf-8")):
            yield page, textwrap.dedent(block["body"])
    for script in SCRIPTS:
        yield script, script.read_text(encoding="utf-8")


def _names(code: str) -> set[str]:
    """The dotted names below ``nirs4all`` that a code imports or reads."""
    try:
        tree = ast.parse(code)
    except SyntaxError:  # an outline: its import lines still count
        lines = [line for line in code.splitlines() if re.fullmatch(r"(from|import) nirs4all\b[\w.]*( import [\w, ]+)?", line)]
        tree = ast.parse("\n".join(lines))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names |= {f"{node.module}.{alias.name}" for alias in node.names if alias.name != "*"}
        elif isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Attribute):
            parts, value = [node.attr], node.value
            while isinstance(value, ast.Attribute):
                parts.append(value.attr)
                value = value.value
            if isinstance(value, ast.Name) and value.id == "nirs4all":
                names.add(".".join(["nirs4all", *reversed(parts)]))
    return {name for name in names if name.split(".")[0] == "nirs4all"}


def _exists(name: str) -> bool:
    """Whether ``name`` leads to an object. A name behind an optional library that is not installed counts as present."""
    value, path = importlib.import_module("nirs4all"), "nirs4all"
    for part in name.split(".")[1:]:
        path += f".{part}"
        try:  # a module first: a package can export a function that has the name of its module
            value = importlib.import_module(path)
        except ModuleNotFoundError as error:
            if error.name is not None and error.name.split(".")[0] != "nirs4all":
                return True
            try:
                value = getattr(value, part)
            except AttributeError:
                return False
            except ImportError:
                return True
        except ImportError:  # the message of nirs4all for an optional library
            return True
    return True


def test_the_names_of_the_pages_and_the_examples_exist() -> None:
    users: dict[str, set[str]] = {}
    for path, code in _codes():
        for name in _names(code):
            users.setdefault(name, set()).add(str(path.relative_to(ROOT)))
    assert len(users) > 50
    assert {name: sorted(paths) for name, paths in users.items() if not _exists(name)} == {}
