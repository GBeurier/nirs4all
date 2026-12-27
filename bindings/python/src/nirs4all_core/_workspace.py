"""Closeable Python handles over Core's native project and snapshot protocol."""
from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Self

from ._native_workspace import native_workspace
from ._native_pipeline import _record
from ._results import Experiment, open_experiment, open_workspace_experiment
from ._run_result import Predictions
from .host import installed_host


def _new_path(path: str | Path) -> Path:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _in_words(pipeline: Any) -> Any:
    """A recipe without Python objects. A ValueError names the first step that no other session can read."""
    try:
        json.dumps(pipeline)
        return pipeline
    except TypeError:
        written = installed_host().recipe(pipeline)
    steps = written
    while isinstance(steps, dict):
        steps = next((steps[key] for key in ("dsl", "pipeline", "steps") if key in steps), [])
    for number, step in enumerate(steps, start=1):
        if found := re.search(r'"python:object\.[0-9a-f]+\.([^"]+)"', json.dumps(step)):
            raise ValueError(
                f"Step {number} holds a `{found[1]}` that has no words: its settings are not in its parameters, or no import finds its class. "
                "Define the class at the top of a module and keep its settings in the arguments of `__init__`, or save the recipe of a run with `from_run`."
            )
    return written


class Workspace:
    """Pin one local project revision. A write of this handle moves its pin; reopen after
    another writer.

    A backup retains the original workspace identity. The pin is a local
    concurrency precondition, not an identity for the contents of two copies.
    """

    def __init__(self, path: Path, receipt: dict[str, Any], cli: str | Path | None, snapshot: bool = False):
        self.path = path
        self.workspace_id: str = receipt["workspace_id"]
        self.project_id: str = receipt["project_id"]
        self.revision: int = receipt["revision"]
        self._catalog = receipt["result"]
        self._cli = cli
        self._revision_field = "at_revision" if snapshot else "expected_revision"
        self._exports: tempfile.TemporaryDirectory[str] | None = None
        self.closed = False

    def _pin(self) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("workspace is closed")
        return {self._revision_field: self.revision, "expected_workspace_id": self.workspace_id}

    def _read(self, operation: str, **fields: Any) -> dict[str, Any]:
        return native_workspace(self.path, operation, read_only=True, cli=self._cli, **self._pin(), **fields)

    def _write(self, operation: str, **fields: Any) -> Any:
        """Change the catalog, then pin the new revision."""
        self._pin()
        receipt = native_workspace(self.path, operation, cli=self._cli, expected_workspace_id=self.workspace_id, **fields)
        view = native_workspace(self.path, "list", read_only=True, cli=self._cli, expected_workspace_id=self.workspace_id)
        self.revision, self._catalog = view["revision"], view["result"]
        return receipt["result"]

    def __enter__(self) -> Self:
        self._pin()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Invalidate child sessions and release any extracted native models."""
        self.closed = True
        if self._exports is not None:
            self._exports.cleanup()
            self._exports = None

    @property
    def index(self) -> dict[str, Any]:
        """Return the catalog at the pinned revision without loading fitted state."""
        self._read("identity")
        return deepcopy(self._catalog)

    def runs(self) -> list[dict[str, Any]]:
        """Return native run inventories, including retained model digests."""
        self._read("identity")
        return deepcopy(self._catalog["runs"])

    def find_runs(self, dataset: str | None = None) -> list[dict[str, Any]]:
        """Return the runs by date: name, `status` (`finished` or `failed`), dates, datasets, models and metrics.

        A failed run has its `error`, and the finished `trials` of its search with `tuning`.
        """
        return self._read("find_runs", dataset=dataset)["result"]

    def predictions(self, *run_ids: str) -> Predictions:
        """The scored rows of these runs, or of every finished run, to rank and filter together."""
        self._pin()
        stored = [entry["run_id"] for entry in self._catalog["runs"] if entry["profile"] == "nirs4all.experiment.v2"]
        return Predictions(self._read("query", run_id=list(run_ids) or stored)["result"], self._cli)

    def import_run(self, experiment: Experiment | str | Path) -> None:
        """Add a saved run: the folder that `RunResult.save` writes."""
        source = experiment.path if isinstance(experiment, Experiment) else experiment
        self._write("import_experiment", artifact=str(Path(source).absolute()))

    def export_model(self, run_id: str, destination: str | Path) -> Path:
        """Write the model of a run to a new `.n4a` file."""
        target = _new_path(destination).absolute()
        self._read("export_model", run_id=run_id, destination=str(target))
        return target

    def remove_run(self, run_id: str) -> None:
        """Remove a run, finished or failed. `backup` then makes a copy without its files."""
        self._write("remove_run", run_id=run_id, workspace_id=self.workspace_id, expected_revision=self.revision)

    def merge(self, source: Workspace | str | Path) -> dict[str, Any]:
        """Copy what another workspace has and this one does not. The answer counts the
        entries that are `copied` and names those that are `left_out`, with the reason."""
        folder = source.path if isinstance(source, Workspace) else Path(source).absolute()
        return dict(self._write("merge", source=str(folder)))

    def backup(self, destination: str | Path) -> Path:
        """Copy this revision to a new folder, without the files that nothing uses."""
        self._pin()
        target = _new_path(destination).absolute()
        native_workspace(self.path, "backup", destination=str(target), read_only=True, cli=self._cli,
                         expected_revision=self.revision, expected_workspace_id=self.workspace_id)
        return target

    def save_recipe(
        self,
        recipe_id: str,
        pipeline: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        from_run: str | None = None,
        category: str | None = None,
        description: str | None = None,
        tags: Sequence[str] = (),
        replace: bool = False,
    ) -> dict[str, Any]:
        """Keep a recipe under a name: ``pipeline``, or the recipe of the run ``from_run``.

        The objects of ``pipeline`` are written in words, as for a run. An object without words is refused.
        """
        pipeline = None if pipeline is None else _in_words(pipeline)
        return dict(self._write("save_recipe", recipe_id=recipe_id, pipeline=pipeline, from_run=from_run, category=category,
                                description=description, tags=list(tags), replace=replace))

    def recipe(self, recipe_id: str) -> dict[str, Any]:
        """Return a named recipe: `pipeline` runs with `run_pipeline`."""
        return self._read("read_recipe", recipe_id=recipe_id)["result"]

    def find_recipes(self, *, category: str | None = None, tags: Sequence[str] = (), text: str | None = None) -> list[dict[str, Any]]:
        """Return the names and descriptions of the recipes of a category, with one of ``tags``, or with ``text``."""
        return self._read("find_recipes", category=category, tags=list(tags), text=text)["result"]

    def remove_recipe(self, recipe_id: str) -> None:
        self._write("remove_recipe", recipe_id=recipe_id)

    def record(self, profile: str, record_id: str) -> dict[str, Any] | None:
        """Return a verified host record with its exact payload_json, or None."""
        return self._read("read_record", profile=profile, record_id=record_id)["result"]

    def records(self, profile: str, *, offset: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        """Read a profile's history, ordered by descending publication revision."""
        return self._read("read_records", profile=profile, offset=offset, limit=limit)["result"]

    def _entry(self, run_id: str) -> dict[str, Any]:
        self._pin()
        for entry in self._catalog["runs"]:
            if entry["run_id"] == run_id:
                if not entry.get("model_retained"):
                    for other in self._catalog.get("experiment_variants", ()):
                        if other["run_id"] == run_id:
                            return other
                return entry
        raise KeyError(run_id)

    def _view(self, run_id: str) -> Experiment:
        return open_workspace_experiment(self.path, run_id, cli=self._cli, **self._pin())

    def experiment(self, run_id: str) -> Experiment:
        """Open a closed result, retaining a portable model until handle close."""
        entry = self._entry(run_id)
        if "model.n4a" not in entry.get("members", {}):
            return self._view(run_id)
        if self._exports is None:
            self._exports = tempfile.TemporaryDirectory(prefix="nirs4all-models-")
        path = Path(self._exports.name) / entry["sha256"]
        if path.exists():
            self._read("identity")
        else:
            self._read("export_run", run_id=run_id, experiment_sha256=entry["sha256"], destination=str(path))
        return open_experiment(path)

    def query_predictions(self, run_id: str) -> list[dict[str, Any]]:
        """Read the exact DAG prediction blocks without extracting a model."""
        return self._view(run_id).predictions()

    def read_prediction(self, prediction_id: str) -> dict[str, Any]:
        """Read a typed point prediction and its provenance at this revision."""
        return self._read("read_prediction", prediction_id=prediction_id)["result"]

    def score_summaries(self, run_id: str) -> list[dict[str, Any]]:
        """Read descriptive fold and final scores from a linked DAG experiment."""
        return self._read("query_score_summaries", run_id=run_id)["result"]

    def session(self, run_id: str, *, methods_library_path: str | Path | None = None, host: Any = None) -> WorkspaceSession:
        """Bind prediction to a single native archive. ``host`` runs its operators: see ``run_pipeline``."""
        entry = self._entry(run_id)
        if entry.get("host_refit") is not None:
            raise ValueError("host_runtime_required")
        if "model.n4a" not in entry.get("members", {}):
            raise ValueError("model_not_retained")
        return WorkspaceSession(self, run_id, methods_library_path, host)

    def export(self, destination: str | Path) -> Path:
        """Pack the complete revision, including opaque records and states."""
        self._pin()
        target = _new_path(destination)
        native_workspace(self.path, "pack", destination=str(target), read_only=True, cli=self._cli,
                         expected_revision=self.revision, expected_workspace_id=self.workspace_id)
        return target


class WorkspaceSession:
    """Read-only matrix prediction over a retained native experiment."""

    def __init__(self, workspace: Workspace, run_id: str, library: str | Path | None, host: Any = None):
        self._workspace = workspace
        self._host = host
        self._run_id = run_id
        self._library = library
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or self._workspace.closed

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        if self.closed:
            raise RuntimeError("workspace session is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def predict(
        self, X: Any = None, *, sample_ids: Any = None, metadata: Mapping[str, Sequence[str]] | None = None, dataset: Any = None
    ) -> dict[str, Any]:
        """Return points, target and sample order, provenance and any intervals.

        Without `sample_ids`, the names of the rows of `X` are `predict:1`, `predict:2`...
        `metadata` gives the text columns that a branch by metadata reads. `dataset`, in place
        of the others, has the rows with their sources, names and metadata. A model that reads
        several sources or repetitions needs it.
        """
        if self.closed:
            raise RuntimeError("workspace session is closed")
        library = self._library or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
        if (X is None) == (dataset is None) or (dataset is not None and (sample_ids is not None or metadata is not None)):
            raise ValueError("Give `dataset`, or `X` with `sample_ids` and `metadata`")
        if dataset is not None:
            rows = {"dataset": _record(dataset)}
        else:
            rows = {"x": X.tolist() if hasattr(X, "tolist") else X}
            if sample_ids is not None:
                rows["sample_ids"] = list(sample_ids)
            if metadata is not None:
                rows["metadata"] = {name: list(metadata[name]) for name in metadata}
        answer = self._workspace._read(
            "predict_matrix", run_id=self._run_id, methods_library_path=library, host=self._host, **rows,
        )["result"]
        for text in answer["metadata"]["warnings"]:
            warnings.warn(text, stacklevel=2)
        return dict(answer)


def save_workspace(
    experiments: list[Experiment | str | Path],
    destination: str | Path,
    *,
    project_id: str = "workspace",
    cli: str | Path | None = None,
) -> Workspace:
    """Publish a group of distinct experiments to an absent destination."""
    target = _new_path(destination)
    with tempfile.TemporaryDirectory(prefix=".workspace-", dir=target.parent) as scratch:
        stage = Path(scratch) / "project"
        native_workspace(stage, "create", project_id=project_id, cli=cli)
        for value in experiments:
            source = value.path if isinstance(value, Experiment) else value
            native_workspace(stage, "import_experiment", artifact=str(source), cli=cli)
        view = native_workspace(stage, "list", read_only=True, cli=cli)
        if len(view["result"]["runs"]) != len(experiments):
            raise ValueError("Duplicate native workspace run")
        native_workspace(stage, "backup", destination=str(target), read_only=True,
                         expected_revision=view["revision"], expected_workspace_id=view["workspace_id"], cli=cli)
    return open_workspace(target, cli=cli)


def create_workspace(path: str | Path, *, project_id: str = "workspace", cli: str | Path | None = None) -> Workspace:
    """Create an empty workspace in a folder, which can hold other files."""
    root = Path(path).absolute()
    root.parent.mkdir(parents=True, exist_ok=True)
    native_workspace(root, "create", project_id=project_id, allow_existing_directory=True, cli=cli)
    return open_workspace(root, cli=cli)


def open_workspace(path: str | Path, *, cli: str | Path | None = None, snapshot: bool = False) -> Workspace:
    """Inspect one verified local Core catalog without an execution runtime.

    Every read fails with ``revision_conflict`` once another process wrote.
    With ``snapshot=True`` reads keep returning the opened state, until a run
    is removed. ``export`` needs the current revision in both cases.
    A folder without a workspace raises ``FileNotFoundError``.
    """
    root = Path(path).absolute()
    try:
        receipt = native_workspace(root, "list", read_only=True, verify_objects=True, cli=cli)
    except RuntimeError as error:
        if str(error).endswith("holds no workspace"):
            raise FileNotFoundError(str(error)) from None
        raise
    if unsupported := receipt["result"].get("unsupported"):
        warnings.warn(f"{root} holds entries of another version of nirs4all that cannot be read: {unsupported}", stacklevel=2)
    return Workspace(root, receipt, cli, snapshot)


def import_workspace(
    archive_path: str | Path, destination: str | Path, *, cli: str | Path | None = None
) -> Workspace:
    """Verify a native .n4w snapshot and publish a new project atomically."""
    target = _new_path(destination)
    native_workspace(target, "unpack", archive=str(archive_path), cli=cli)
    return open_workspace(target, cli=cli)
