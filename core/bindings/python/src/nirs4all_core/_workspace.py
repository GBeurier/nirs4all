"""A folder that keeps runs, recipes, records and predictions."""
from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

from ._frame import as_table
from ._native_workspace import native_workspace
from ._predictions import Predictions
from ._question import Question, given
from ._results import Results
from ._sdk import Sdk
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


def _lines(records: Sequence[Mapping[str, Any]]) -> Any:
    """A table with one line for each record."""
    names = dict.fromkeys(name for record in records for name in record)
    return as_table({name: [record.get(name) for record in records] for name in names})


class Workspace:
    """A workspace, at the revision that it had when it was opened.

    A write of this object moves it to its own revision. Every read fails with ``revision_conflict`` once another process
    wrote: open the workspace again.

    Example:
        >>> with nirs4all.open_workspace("wheat") as workspace:
        ...     workspace.results(dataset="corn").models.sort("cv.rmse").table()
        ...     workspace.results(run=identifier).best.export("model.n4a")
    """

    def __init__(self, path: Path, receipt: Mapping[str, Any], cli: str | Path | None, snapshot: bool, sdk: Sdk) -> None:
        self.path = path
        self.workspace_id: str = receipt["workspace_id"]
        self.revision: int = receipt["revision"]
        self._cli, self._snapshot, self._sdk = cli, snapshot, sdk
        self._closed = False

    def _pin(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("workspace is closed")
        return {"opened_revision": self.revision, "expected_workspace_id": self.workspace_id, "snapshot": self._snapshot}

    def _seen(self) -> dict[str, Any]:
        """The state of the workspace that results and predictions are read from."""
        self._pin()
        return {"expected_workspace_id": self.workspace_id, "at_revision" if self._snapshot else "expected_revision": self.revision}

    def _read(self, operation: str, **fields: Any) -> Any:
        return native_workspace(self, operation, read_only=True, **fields)["result"]

    def _write(self, operation: str, **fields: Any) -> Any:
        """Change the workspace, then pin the new revision."""
        receipt = native_workspace(self, operation, **fields)
        self.revision = receipt["revision"]
        return receipt["result"]

    def __enter__(self) -> Self:
        self._pin()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Workspace({str(self.path)!r}, revision={self.revision})"

    def close(self) -> None:
        """End the use of this workspace. The results that it gave stay open."""
        self._closed = True

    def results(self, run: str | Sequence[str] | None = None, dataset: str | Sequence[str] | None = None, status: str | Sequence[str] | None = None,
                project: str | Sequence[str] | None = None, started: Mapping[str, str] | None = None) -> Results:
        """The runs with these values, as one `Results`.

        Args:
            run: The identifier of a run, or several.
            dataset: The name of a dataset, or several.
            status: ``finished`` or ``failed``, or both. Without it, the finished runs.
            project: The name of a project, or several.
            started: The days of the runs, as ``{"min": "2027-01-01", "max": "2027-01-31"}``.
        """
        from ._native import ResultsHandle

        conditions = given(run=run, dataset=dataset, status=status, project=project, started=started)
        pins = self._seen()
        # Refuse a state that the workspace has no more.
        native_workspace(self.path, "identity", read_only=True, cli=self._cli, **pins)
        return Results(ResultsHandle.of_workspace(self.path, json.dumps(pins), json.dumps(conditions)), self._sdk)

    def add(self, results: Results | str | Path, project: str | None = None) -> list[str]:
        """Keep results, or the folder that `Results.save` wrote. The answer gives the identifiers of the runs."""
        if isinstance(results, Results):
            with TemporaryDirectory(prefix="nirs4all-results-") as folder:
                return self.add(results.save(Path(folder) / "results"), project)
        kept = self._write("add", results=str(Path(results).absolute()), **given(project=project))
        return [run["run_id"] for run in kept["runs"]]

    def remove_run(self, run: str | Sequence[str]) -> None:
        """Remove runs, finished or failed. `backup` then makes a copy without their files."""
        self._write("remove_run", run=run)

    def remove_predictions(self, run: str, models: str | Sequence[str], dry_run: bool = False) -> dict[str, Any]:
        """Remove the predictions and the files of models. Their scores stay. The answer counts the bytes, and `dry_run` only counts them."""
        return dict(self._write("remove_predictions", run=run, models=models, dry_run=dry_run))

    def set_project(self, run: str | Sequence[str], project: str | None) -> None:
        """Put runs in a project. None takes them out of their project."""
        self._write("set_project", run=run, project=project)

    def projects(self) -> Any:
        """A table of the projects with their number of runs."""
        return _lines(self._read("projects"))

    def rename_project(self, project: str, name: str) -> None:
        """Give another name to a project."""
        self._write("rename_project", project=project, new_name=name)

    def save_predictions(self, predictions: Predictions, name: str, metadata: Mapping[str, Any] | None = None) -> None:
        """Keep the predictions of new samples under a name, with what `metadata` says about them."""
        with TemporaryDirectory(prefix="nirs4all-predictions-") as folder:
            target = Path(folder) / "predictions"
            predictions._alone().save(target)
            self._write("save_predictions", saved_as=name, predictions=str(target), **given(metadata=metadata))

    def load_predictions(self, name: str) -> Predictions:
        """The predictions that the workspace keeps under this name."""
        from ._native import ResultsHandle

        return Predictions(Question(ResultsHandle.saved_predictions(self.path, json.dumps(self._seen()), name), self._sdk))

    def saved_predictions(self) -> Any:
        """A table of the predictions that the workspace keeps."""
        return _lines(self._read("saved_predictions"))

    def save_recipe(self, name: str, recipe: Mapping[str, Any] | Sequence[Any] | None, **options: Any) -> str:
        """Keep a recipe under a name, and return its identifier.

        The objects of `recipe` are written in words, as for a run. An object without words is refused.

        Args:
            name: The identifier of the recipe.
            recipe: The recipe, or None with ``from_run``.
            **options: ``from_run``, a run that gives its recipe, ``category``, ``description``, ``tags``, and ``replace`` to take the place
                of the recipe with this name.
        """
        words = None if recipe is None else _in_words(recipe)
        return str(self._write("save_recipe", recipe_id=name, recipe=words, **options)["recipe_id"])

    def recipe(self, recipe_id: str) -> dict[str, Any]:
        """A recipe with its description: ``pipeline`` is what `run` takes."""
        return dict(self._read("read_recipe", recipe_id=recipe_id))

    def find_recipes(self, category: str | None = None, tags: Sequence[str] | None = None, text: str | None = None) -> Any:
        """A table of the recipes of a category, with one of `tags`, or with `text`."""
        return _lines(self._read("find_recipes", **given(category=category, tags=tags, text=text)))

    def remove_recipe(self, recipe_id: str) -> None:
        """Remove a recipe."""
        self._write("remove_recipe", recipe_id=recipe_id)

    def record(self, profile: str, record_id: str) -> dict[str, Any] | None:
        """A record of another program with its exact ``payload_json``, or None."""
        return self._read("read_record", profile=profile, record_id=record_id)

    def records(self, profile: str, offset: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        """The records of a profile, the last one first."""
        return list(self._read("read_records", profile=profile, offset=offset, limit=limit))

    def merge(self, source: Workspace | str | Path, dataset: str | Sequence[str] | None = None) -> dict[str, Any]:
        """Copy what another workspace has and this one does not, or only what was made on `dataset`.

        The answer counts the entries that are ``copied`` and names those that are ``left_out``, with the reason.
        """
        folder = source.path if isinstance(source, Workspace) else Path(source).absolute()
        return dict(self._write("merge", source=str(folder), dataset=dataset))

    def backup(self, path: str | Path) -> Path:
        """Copy the workspace to a new folder, without the files that nothing uses. The copy has the same identifier."""
        target = _new_path(path).absolute()
        self._read("backup", path=str(target))
        return target

    def export(self, path: str | Path) -> Path:
        """Write the workspace in one file, which `import_workspace` reads."""
        target = _new_path(path)
        self._read("pack", path=str(target))
        return target

    def index(self) -> dict[str, Any]:
        """All the entries of the workspace: runs, recipes, records and files."""
        return dict(self._read("list"))


def create_workspace(path: str | Path, *, name: str = "workspace", cli: str | Path | None = None, sdk: Sdk | None = None) -> Workspace:
    """Create an empty workspace in a folder, which can hold other files."""
    root = Path(path).absolute()
    root.parent.mkdir(parents=True, exist_ok=True)
    native_workspace(root, "create", project_id=name, allow_existing_directory=True, cli=cli)
    return open_workspace(root, cli=cli, sdk=sdk)


def open_workspace(path: str | Path, *, cli: str | Path | None = None, snapshot: bool = False, sdk: Sdk | None = None) -> Workspace:
    """Open a workspace after a check of its files.

    Every read fails with ``revision_conflict`` once another process wrote. With ``snapshot=True`` results, recipes, records and saved
    predictions stay those of the opened state, until a run is removed. ``export`` needs the current revision in both cases.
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
    return Workspace(root, receipt, cli, snapshot, sdk or Sdk(installed_host()))


def import_workspace(archive: str | Path, path: str | Path, *, sdk: Sdk | None = None) -> Workspace:
    """Restore the file of `Workspace.export` in a new folder."""
    target = _new_path(path)
    native_workspace(target, "unpack", archive=str(archive))
    return open_workspace(target, sdk=sdk)
