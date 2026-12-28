"""Pipeline document decoding and presentation for the native owner adapter."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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

    from . import _native

    source_text = None
    if isinstance(source, (dict, list)):
        text = json.dumps(source, allow_nan=False)
    else:
        source_text = text = recipe_text(source)
    original, data = json.loads(_native.pipeline_document(text))
    return PipelineDefinition(
        name=str(data.get("name") or "pipeline"),
        description=str(data.get("description") or ""),
        random_state=data.get("random_state"),
        pipeline=data["pipeline"],
        source=original,
        source_text=source_text,
    )


def portable_class_names(definition: PipelineDefinition | dict[str, Any] | list[Any]) -> list[str]:
    """Class names in source order."""
    from . import _native

    value = definition.pipeline if isinstance(definition, PipelineDefinition) else definition
    return _native.portable_class_names(json.dumps(value, allow_nan=False))


def recipe_text(source: str | Path) -> str:
    """The text that the user gives directly or in a file."""
    path = source if isinstance(source, Path) else _path_like_source(source)
    return path.read_bytes().decode("utf-8") if path else source


def _path_like_source(source: str) -> Path | None:
    if "\n" in source or "\r" in source:
        return None

    path = Path(source)
    if path.suffix.lower() in {".json", ".yaml", ".yml"}:
        return path
    if path.exists():
        return path
    return None
