"""Serialized step values retained at their original joblib import path."""

from dataclasses import dataclass
from typing import Any


@dataclass
class _StepArtifactValue:
    """Persist a tuple producer's lookup name with its fitted value."""

    name: str
    value: Any
    replay: Any = None

    def __getattr__(self, name: str) -> Any:
        # Unpickling probes attributes before the value field is restored.
        if name == "value":
            raise AttributeError(name)
        return getattr(self.value, name)
