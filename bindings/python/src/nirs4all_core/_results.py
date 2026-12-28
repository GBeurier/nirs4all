"""Persist and query a native DAG result with an optional Core model archive.

The experiment directory is an index over two distinct native products: a
dag-ml results V2 directory and, when available, a Core Archive V2 model.
Neither a checkpoint nor a legacy SDK workspace is interpreted here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._run_result import RunResult


@dataclass(frozen=True)
class Experiment:
    """A reopened native result; score values remain native-owned.

    For a live workspace read, the index contains only the experiment identity
    and no model path. The workspace fields identify the read revision.
    """

    path: Path
    _owner: Any
    view: dict[str, Any]
    workspace_id: str | None = None
    workspace_revision: int | None = None

    @property
    def index(self) -> dict[str, Any]:
        return self._owner.index

    @property
    def winner_variant_id(self) -> str:
        return self.index["winner_variant_id"]

    @property
    def model_archive(self) -> Path | None:
        return self._owner.model_archive

    def summary(self) -> dict[str, Any]:
        """Return identity and scope; no score is recomputed or aggregated."""
        return self._owner.summary()

    def compare(self, *, variant_id: str | None = None, partition: str | None = None) -> list[dict[str, Any]]:
        """Expose each native score report with its own fold and partition."""
        return self._owner.projection("scores", variant_id, partition, None)

    def predictions(self, *, variant_id: str | None = None, partition: str | None = None, fold_id: str | None = None) -> list[dict[str, Any]]:
        """Extract native prediction rows, including sample identity and shape."""
        return self._owner.projection("predictions", variant_id, partition, fold_id)

    def export(self, destination: str | Path, *, kind: str = "predictions", variant_id: str | None = None,
               partition: str | None = None, fold_id: str | None = None) -> Path:
        """Export a queried native JSON projection without changing its scores."""
        payload = self._owner.projection(kind, variant_id, partition, fold_id)
        target = Path(destination)
        with target.open("x", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return target


def save_experiment(object: RunResult | str | Path, destination: str | Path, model_archive: str | Path | None = None, **identity: str) -> Experiment:
    """Save a run or an existing native results folder as an experiment."""
    from . import _native
    from ._native_pipeline import command
    from ._run_result import RunResult

    if isinstance(object, RunResult):
        object.save(destination)
    elif identity:
        owner = _native.Experiment.save(object, destination, model_archive=model_archive, **identity)
        return Experiment(Path(destination), owner, owner.view)
    else:
        command("save_experiment", {"input": object, "destination": destination, "archive": model_archive})
    return open_experiment(destination)


def open_experiment(path: str | Path) -> Experiment:
    """Reopen a closed experiment after file hashes and native validation."""
    from . import _native

    owner = _native.Experiment.open(path)
    return Experiment(Path(path), owner, owner.view)
