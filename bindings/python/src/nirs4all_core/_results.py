"""Persist and query a native DAG result with an optional Core model archive.

The experiment directory is an index over two distinct native products: a
dag-ml results V2 directory and, when available, a Core Archive V2 model.
Neither a checkpoint nor a legacy SDK workspace is interpreted here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
    _arrays: bool = True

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
        return self._owner.compare(variant_id, partition)

    def predictions(self, *, variant_id: str | None = None, partition: str | None = None, fold_id: str | None = None) -> list[dict[str, Any]]:
        """Extract native prediction rows, including sample identity and shape."""
        return self._owner.predictions(self._arrays, variant_id, partition, fold_id)

    def export(self, destination: str | Path, *, kind: str = "predictions", variant_id: str | None = None,
               partition: str | None = None, fold_id: str | None = None) -> Path:
        """Export a queried native JSON projection without changing its scores."""
        if kind == "predictions":
            payload = self.predictions(variant_id=variant_id, partition=partition, fold_id=fold_id)
        elif kind == "scores":
            if fold_id is not None:
                raise ValueError("score export filters use variant_id and partition")
            payload = self.compare(variant_id=variant_id, partition=partition)
        else:
            raise ValueError("kind must be 'predictions' or 'scores'")
        target = Path(destination)
        with target.open("x", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return target


def save_experiment(
    native_results_dir: str | Path,
    destination: str | Path,
    *,
    run_id: str,
    winner_variant_id: str,
    model_archive: str | Path | None = None,
) -> Experiment:
    """Copy a native result and optional verified Core Archive V2 atomically."""
    from . import _native

    owner = _native.Experiment.save(native_results_dir, destination, run_id, winner_variant_id, model_archive)
    return Experiment(Path(destination), owner, owner.view)


def open_experiment(path: str | Path) -> Experiment:
    """Reopen a closed experiment after file hashes and native validation."""
    from . import _native

    owner = _native.Experiment.open(path)
    return Experiment(Path(path), owner, owner.view)


def open_workspace_experiment(
    path: str | Path,
    run_id: str,
    *,
    expected_revision: int | None = None,
    at_revision: int | None = None,
    expected_workspace_id: str | None = None,
    arrays: bool = True,
    cli: str | Path | None = None,
) -> Experiment:
    """Read the exact view of a closed experiment in a live Core workspace.

    The returned experiment holds the results at the receipt's workspace
    revision. Its model archive is unavailable through this read surface.
    Supply `expected_revision` to require a specific catalog revision, or
    `at_revision` to read an earlier one after later writes. With `arrays`
    false, the rows have their scores and array shapes, without the arrays.
    """
    from . import _native
    from ._native_workspace import native_workspace

    fields: dict[str, Any] = {} if arrays else {"arrays": False}
    if expected_revision is not None:
        fields["expected_revision"] = expected_revision
    if at_revision is not None:
        fields["at_revision"] = at_revision
    if expected_workspace_id is not None:
        fields["expected_workspace_id"] = expected_workspace_id
    receipt = native_workspace(path, "query", run_id=run_id, read_only=True, cli=cli, **fields)
    view = receipt["result"]
    owner = _native.Experiment.from_workspace(path, run_id, view)
    return Experiment(Path(path), owner, view, receipt["workspace_id"], receipt["revision"], arrays)
