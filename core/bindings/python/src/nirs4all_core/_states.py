"""The fitted states of a run: `bytes` in the records of this process, base64 in a JSON text.

A record has each state once, in ``states``, by its SHA-256. The native library of this
package reads and gives the bytes beside the JSON, where `null` stands for them.
"""
from __future__ import annotations

import json
from base64 import b64decode, b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from typing import Any


def _holders(record: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The record, and those of the other models that it holds."""
    if "states" in record:
        yield record
    for inner in (*record.get("runs", ()), *record.get("other_refits", ())):
        yield from _holders(inner)
    for target in record.get("target_models", ()):
        yield from _holders(target["model"])


def dumps(record: Any, beside: list[bytes] | None = None, default: Callable[[Any], Any] | None = None, allow_nan: bool = True) -> str:
    """The JSON of `record`. `beside` receives the states, which the text then leaves out."""

    def text(value: Any) -> Any:
        if isinstance(value, bytes):
            if beside is None:
                return b64encode(value).decode("ascii")
            beside.append(value)
            return None
        if default is None:
            raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
        return default(value)

    return json.dumps(record, allow_nan=allow_nan, default=text)


def read(record: dict[str, Any], made: Mapping[str, bytes] | None = None, given: Sequence[bytes] = ()) -> dict[str, Any]:
    """`record` with its states as `bytes`: from its text, or from those that stand beside it."""
    for holder in _holders(record):
        for name, state in holder["states"].items():
            if isinstance(state, str):
                holder["states"][name] = b64decode(state)
            elif state is None:
                known = made if made and name in made else {sha256(one).hexdigest(): one for one in given}
                holder["states"][name] = known[name]
    return record


def complete(record: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of `record` that `json` can write, with its states in base64."""
    copy = deepcopy(dict(record))
    for holder in _holders(copy):
        holder["states"] = {name: b64encode(state).decode("ascii") for name, state in holder["states"].items()}
    return copy
