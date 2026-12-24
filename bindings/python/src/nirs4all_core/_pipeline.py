"""Pipeline document decoding and presentation for the native owner adapter."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode, ScalarNode

from ._n4m_roles import n4m_role_method_id, resolves_n4m_role


@dataclass(frozen=True)
class PipelineDefinition:
    """A pipeline display view retaining its complete source document."""

    name: str
    description: str
    random_state: int | None
    pipeline: list[Any]
    source: dict[str, Any] | list[Any] | None = None
    source_text: str | None = None

    def as_dict(self) -> dict[str, Any] | list[Any]:
        """Return a detached original document, or a manually built definition."""
        if self.source is not None:
            return deepcopy(self.source)
        result: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "pipeline": deepcopy(self.pipeline),
        }
        if self.random_state is not None:
            result["random_state"] = self.random_state
        return result


def load_pipeline_definition(source: str | Path | dict[str, Any] | list[Any]) -> PipelineDefinition:
    """Decode a document without granting permission to execute its operators."""

    source_text = None
    if isinstance(source, (dict, list)):
        data = deepcopy(source)
    else:
        path = source if isinstance(source, Path) else _path_like_source(source)
        if path is not None:
            if not path.is_file():
                raise FileNotFoundError(f"Configuration file does not exist: {path}")
            source_text = path.read_bytes().decode("utf-8")
            data = _parse_text(source_text, suffix=path.suffix.lower())
        else:
            source_text = str(source)
            data = _parse_text(source_text, suffix="")

    original = deepcopy(data)
    data = _normalize_pipeline_root(data)

    pipeline = data["pipeline"]
    if not isinstance(pipeline, list):
        raise ValueError("Pipeline definition key 'pipeline' or 'steps' must contain a list of steps.")  # noqa: TRY004

    cleaned_pipeline = _strip_comments(pipeline)
    _require_resolved_role_tokens(cleaned_pipeline)

    random_state = data.get("random_state")
    if isinstance(random_state, bool):
        random_state = None
    if random_state is not None and not isinstance(random_state, int):
        raise TypeError("'random_state' must be an integer when provided.")

    return PipelineDefinition(
        name=str(data.get("name") or "pipeline"),
        description=str(data.get("description") or ""),
        random_state=random_state,
        pipeline=cleaned_pipeline,
        source=original,
        source_text=source_text,
    )


def portable_class_names(definition: PipelineDefinition | dict[str, Any] | list[Any]) -> list[str]:
    """Return class names used by a portable pipeline definition, preserving order."""

    if isinstance(definition, PipelineDefinition):
        root: Any = definition.pipeline
    elif isinstance(definition, dict) and "pipeline" in definition:
        root = definition["pipeline"]
    else:
        root = definition

    classes: list[str] = []
    _collect_classes(root, classes)
    return classes


def _unique_mapping(pairs: Iterable[tuple[Any, Any]]) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate pipeline key {key!r}")
        result[key] = value
    return result


# Plain numbers that YAML 1.1 and YAML 1.2 readers decode differently.
# The words yes, no, on and off stay Booleans in Python.
_AMBIGUOUS_NUMBER = re.compile(
    r"[-+]?(0[0-9_]+|[0-9]+_[0-9_]*(\.[0-9_]*)?|[0-9]+\.[0-9]*_[0-9_]*"
    r"|[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?)"
)


class RecipeLoader(yaml.SafeLoader):
    """SafeLoader that refuses the plain numbers other hosts read differently."""

    def compose_scalar_node(self, anchor: dict[Any, Any]) -> ScalarNode:
        plain = self.peek_event().implicit[0]
        node = super().compose_scalar_node(anchor)
        if plain and _AMBIGUOUS_NUMBER.fullmatch(node.value):
            raise ValueError(
                f"ambiguous YAML value '{node.value}': write a number in plain decimal digits, "
                "and a text in quotes"
            )
        return node


class _PipelineLoader(RecipeLoader):
    """Keep PyYAML's safe constructors and reject competing explicit keys."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        # Inspect the explicit keys before PyYAML expands inherited defaults.
        _unique_mapping(
            (self.construct_object(key, deep=deep), None)
            for key, _ in node.value
            if key.tag != "tag:yaml.org,2002:merge"
        )
        return super().construct_mapping(node, deep=deep)


def _parse_text(text: str, *, suffix: str) -> Any:
    if suffix not in {".yaml", ".yml"}:
        try:
            return json.loads(text, object_pairs_hook=_unique_mapping)
        except json.JSONDecodeError:
            if suffix == ".json":
                raise
    return yaml.load(text, Loader=_PipelineLoader)


def _path_like_source(source: str) -> Path | None:
    if "\n" in source or "\r" in source:
        return None

    path = Path(source)
    if path.suffix.lower() in {".json", ".yaml", ".yml"}:
        return path
    if path.exists():
        return path
    return None


def _normalize_pipeline_root(data: Any) -> dict[str, Any]:
    if isinstance(data, list):
        return {"pipeline": data}

    if not isinstance(data, dict):
        raise TypeError("Pipeline definition must be a list or mapping with a 'pipeline'/'steps' key.")

    normalized = deepcopy(data)
    if "pipeline" not in normalized:
        if "steps" not in normalized:
            raise ValueError(
                "Invalid pipeline definition format. Expected a list or a mapping "
                "with a 'pipeline' or 'steps' key."
            )
        normalized["pipeline"] = normalized["steps"]
    return normalized


def _strip_comments(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_comments(item) for item in value if not _is_comment_step(item)]
    if isinstance(value, dict):
        return {
            key: _strip_comments(item)
            for key, item in value.items()
            if key != "_comment"
        }
    return value


def _is_comment_step(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"_comment"}


def _require_resolved_role_tokens(pipeline: list[Any]) -> None:
    """Refuse ``"n4m:<method id>"`` tokens the Methods manifest does not resolve.

    Other class names are display data: their execution is admitted or refused
    by the native owner, not by this decoder.
    """

    unresolved = [
        name
        for name in portable_class_names(pipeline)
        if n4m_role_method_id(name) is not None and not resolves_n4m_role(name)
    ]
    if unresolved:
        raise ValueError(
            "Pipeline uses operators outside the current nirs4all-core portable subset: "
            + ", ".join(dict.fromkeys(unresolved))
        )


def _collect_classes(value: Any, output: list[str]) -> None:
    if isinstance(value, list):
        for item in value:
            if n4m_role_method_id(item) is not None:
                output.append(item)
            _collect_classes(item, output)
        return

    if isinstance(value, dict):
        class_name = value.get("class")
        if isinstance(class_name, str):
            output.append(class_name)
        for item in value.values():
            _collect_classes(item, output)
