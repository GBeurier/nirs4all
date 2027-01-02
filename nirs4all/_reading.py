"""Results and workspaces that are opened, with the operators of Python and the datasets of this package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nirs4all_core import _predictions, _results, _workspace
from nirs4all_core._predictions import Predictions
from nirs4all_core._results import Results
from nirs4all_core._workspace import Workspace

from ._sdk import PythonSdk


def open_results(path: str | Path) -> Results:
    """Open what ``Results.save`` wrote, a folder or a zip file, or a ``.n4a`` file that holds results.

    A file with Python operators loads their fitted objects, which can run code: open only a file that you trust.

    Example:
        >>> result.save("wheat")
        >>> nirs4all.open_results("wheat").models.table()
    """
    return _results.open_results(path, PythonSdk())


def predictions(predicted: Any, sample_ids: Any = None, *, measured: Any = None, probabilities: Any = None, classes: Sequence[Any] | None = None,
                targets: Sequence[str] | None = None, metadata: Mapping[str, Any] | None = None, name: str | None = None) -> Predictions:
    """Make `Predictions` from the values of another program, to score them, draw them or add them to results.

    Args:
        predicted: One value or one class for each row. Several targets are the columns of a matrix or of a table.
        sample_ids: The names of the samples. A name that comes back is a sample with several scans.
        measured: The measured values, in the same form.
        probabilities: One column for each class.
        classes: The names of these columns. A table has them already.
        targets: The names of the targets, when `predicted` is a matrix.
        metadata: Columns of the samples by name.
        name: The name of the model.

    Example:
        >>> mine = nirs4all.predictions([12.1, 11.4], ["leaf 1", "leaf 2"], measured=[12.4, 11.9], name="my network")
        >>> mine.score("rmse")
        >>> result.add(mine).models.table()
    """
    return _predictions.predictions(predicted, sample_ids, measured=measured, probabilities=probabilities, classes=classes, targets=targets,
                                    metadata=metadata, name=name, sdk=PythonSdk())


def open_workspace(path: str | Path, *, cli: str | Path | None = None, snapshot: bool = False) -> Workspace:
    """Open a workspace. With `snapshot`, it stays as it is now, whatever other programs write.

    Example:
        >>> nirs4all.open_workspace("workspace").results(dataset="wheat").models.table()
    """
    return _workspace.open_workspace(path, cli=cli, snapshot=snapshot, sdk=PythonSdk())


def create_workspace(path: str | Path, *, name: str = "workspace", cli: str | Path | None = None) -> Workspace:
    """Make a workspace in a new folder."""
    return _workspace.create_workspace(path, name=name, cli=cli, sdk=PythonSdk())


def import_workspace(archive: str | Path, path: str | Path) -> Workspace:
    """Make a workspace from the file that ``Workspace.export`` wrote."""
    return _workspace.import_workspace(archive, path, sdk=PythonSdk())
