"""Run recipes with Core, and call its commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ._dataset import dataset as _dataset

if TYPE_CHECKING:
    from ._results import Results
    from ._sdk import Sdk


class CommandRefused(RuntimeError, ValueError):
    """What a command of Core refuses: a `ValueError`, as from a run, and the `RuntimeError` of each command."""


def _command(cli: str | Path | None) -> str:
    value = str(cli or os.environ.get("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
    if not Path(value).is_file() and shutil.which(value) is None:
        raise RuntimeError("Native workflows require the nirs4all-core-archive CLI; set NIRS4ALL_CORE_CLI")
    return value


def _native_command(cli: str | Path | None, hosts: Sequence[Any]) -> Callable[..., Any] | None:
    """The commands of Core in this process, where the objects of `hosts` are. None: its command line."""
    if not hosts and (cli is not None or os.environ.get("NIRS4ALL_CORE_CLI")):
        return None
    try:
        from ._native import execute_archive_command
    except ImportError:
        return None
    return execute_archive_command


def _invoke(cli: str | Path | None, operation: str, record: Any, *, hosts: Sequence[Any] = (), **flags: Any) -> Any:
    with tempfile.TemporaryDirectory(prefix="nirs4all-request-") as directory:
        request = Path(directory) / "input.json"
        output = Path(directory) / "output.json"
        args = [operation, "--output", str(output)]
        native = _native_command(cli, hosts)
        if record is not None:
            request.write_text(json.dumps(record, allow_nan=False, default=plain), encoding="utf-8")
            args.extend(["--input", str(request)])
        for name, value in flags.items():
            if value is not None:
                args.extend(["--" + name.replace("_", "-"), str(value)])
        if native is not None:
            native(args, list(hosts))
        else:
            completed = subprocess.run([_command(cli), *args], capture_output=True, text=True, check=False)
            if completed.returncode:
                raise CommandRefused(completed.stderr.strip() or completed.stdout.strip() or "Native workflow failed")
        text = output.read_text(encoding="utf-8")
        return text if operation == "help" else json.loads(text)


def command(name: str, options: Mapping[str, Any] | None = None, record: Any = None) -> Any:
    """Run a command of Core and return its answer."""
    return _invoke(None, name, record, **(options or {}))


def native_json(object: Any) -> str:
    """Write a record of Core, such as a calibration or a dataset, as a JSON text."""
    return json.dumps(object.to_dict() if hasattr(object, "to_dict") else object, allow_nan=False, default=plain)


def operator(name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Name an operator and its parameters in a recipe."""
    return {"class": name, "params": dict(params or {})}


def run_command(args: Sequence[str]) -> int:
    """Run one command of Core, for example ``["workspace-runs", "--workspace", "results"]``.

    The result goes to the standard output, or to the file of ``--output``. Returns the exit status.
    """
    from ._native import execute_archive_command

    try:
        execute_archive_command(list(args), [])
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


def generate(choices: dict[str, list[Any]], *, strategy: str = "cartesian", constraints: dict[str, Any] | None = None,
             count: int | None = None, random_state: int = 0, max_variants: int = 10000, cli: str | Path | None = None) -> list[dict[str, Any]]:
    """Enumerate or sample native variants, preserving array-valued choices."""
    record = {"choices": choices, "strategy": strategy, "constraints": constraints or {}, "count": count,
              "random_state": random_state, "max_variants": max_variants}
    return _invoke(cli, "generate", record)["variants"]


def _methods_library(path: str | Path | None) -> str | None:
    """Use the installed Methods library when the caller supplied no path."""
    path = path or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    if path and not Path(path).is_dir():
        return str(path)  # `n4m` finds the library in the folder that N4M_LIB_PATH can name.
    if find_spec("n4m") is None:
        return None  # Charts can omit the optional Methods binding.
    from n4m import library_path

    return library_path()


def _library(value: str | Path | None) -> str:
    value = _methods_library(value)
    if value is None:
        raise ValueError("methods_library_path or N4M_LIBRARY_PATH is required")
    return str(Path(value).resolve())


def _rows(x: Any, dataset: Any, sample_ids: Any, metadata: Mapping[str, Sequence[str]] | None) -> dict[str, Any]:
    """The fields of a prediction, including names given beside the data."""
    if (x is None) == (dataset is None):
        raise ValueError("Provide either x or dataset")
    if hasattr(x, "columns"):
        from nirs4all_io import dataset_item, load_rows

        data = dataset_item(*load_rows({"X": x, "sample_ids": sample_ids, "metadata": metadata}))["dataset"]
        source = data["dataset"]["sources"][0]
        source["array"]["values"] = _cells(source["array"]["values"])
        return {"dataset": data}
    rows = {"x": x} if dataset is None else {"dataset": _record(dataset)}
    if sample_ids is not None:
        rows["sample_ids"] = [str(name) for name in sample_ids]
    if metadata is not None:
        rows["metadata"] = {name: list(cells) for name, cells in metadata.items()}
    return rows


def _cells(x: Any) -> Any:
    """The rows of a matrix for JSON, where null is a missing value."""
    if not hasattr(x, "tolist"):
        return x
    if x.dtype.kind == "f" and (missing := x != x).any():
        x = x.astype(object)
        x[missing] = None
    return x.tolist()


def plain(value: Any) -> Any:
    """A value of NumPy, a path or a set for JSON."""
    if hasattr(value, "tolist"):
        return _cells(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _warned(answer: dict[str, Any]) -> dict[str, Any]:
    """An answer of Core, after its warnings."""
    for text in answer.get("warnings") or []:
        warnings.warn(text, stacklevel=4)
    return answer


def _hosts(host: Any) -> list[Any]:
    return list(host) if isinstance(host, (list, tuple)) else [host] if host is not None else []


@dataclass(frozen=True)
class Call:
    """What `run` says and does not keep in its results: its warnings, and the charts that the steps of each run describe."""

    warnings: list[str]
    charts: list[dict[str, Any]]


def run_pipelines(
    datasets: Sequence[Mapping[str, Any]],
    pipelines: Sequence[Any],
    *,
    sdk: Sdk,
    options: Mapping[str, Any] | None = None,
    source_id: str = "",
    run_id: str | None = None,
    n_jobs: int | None = None,
    checkpoint: str | Path | None = None,
    workspace: str | Path | None = None,
    results_path: str | Path | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
    trials: Callable[[dict[str, Any]], object] | None = None,
) -> tuple[Results, Call]:
    """Run each recipe on each dataset, in this process. One `Results` ranks them together.

    An item of ``datasets`` has a ``dataset``, and optional ``operands``, ``folds``, ``score_data`` and
    ``test_data``, as `run_pipeline` takes them. ``row_numbers`` gives the numbers of its rows in the
    positions of the results, when the record leaves rows of the user out. The results have the runs of the first dataset first.
    A recipe whose operator fails in cross-validation is in a warning, and the others go on.
    ``sdk`` has the hosts and the library of Methods, and the results keep it.
    ``options`` holds what a recipe can also have at its root: ``name``, ``random_state``, ``refit``, ``selection`` and
    ``tuning``, in the place of those of the recipe, and ``keep_predictions`` and ``keep_models``.
    ``source_id``, ``n_jobs``, ``checkpoint``, ``workspace``, ``progress`` and ``trials`` are those of `run_pipeline`.
    One checkpoint holds every run, and a task has ``pair``, the recipe and the dataset of its run.
    ``results_path`` names a folder that gets the results and the models: see `open_results`.

    The `values` of a source in a dataset record can be a float64 matrix of NumPy, which
    crosses to the native library as it is.
    """
    rows = ("dataset", "score_data", "calibration_data", "test_data")
    given = {name: value for name, value in (options or {}).items() if value is not None}
    shared = {key: _record(given.pop(key)) for key in rows if key in given}
    request = {
        "datasets": [{name: _record(value) if name in rows else value for name, value in item.items()} for item in datasets],
        "pipelines": [_recipe(pipeline, sdk.hosts) for pipeline in pipelines],
        **_recipe(given, sdk.hosts),
        **shared,
        **_run_options(n_jobs, checkpoint, workspace, results_path),
    }
    return _run(request, source_id, sdk, run_id, progress, trials)


def _run(request: Mapping[str, Any], source_id: str | None, sdk: Sdk, run_id: str | None,
         progress: Callable[[dict[str, Any]], object] | None, trials: Callable[[dict[str, Any]], object] | None) -> tuple[Results, Call]:
    from ._native import run_pipeline
    from ._results import Results
    from ._sdk import with_matrices

    text, matrices = with_matrices(request)
    handle, call = run_pipeline(text, source_id or "", sdk.library, run_id or f"run:pipeline:{uuid4().hex}", sdk.hosts, progress, matrices, trials)
    return Results(handle, sdk), Call(**json.loads(call))


def _run_options(n_jobs: int | None, checkpoint: str | Path | None, workspace: str | Path | None, results_path: str | Path | None = None) -> dict[str, Any]:
    paths = {"checkpoint": checkpoint, "workspace": workspace, "results_path": results_path}
    options = {"n_jobs": n_jobs} | {name: None if path is None else str(Path(path).resolve()) for name, path in paths.items()}
    return {key: value for key, value in options.items() if value is not None}


def _record(data: Any) -> dict[str, Any]:
    """The record of a dataset. Core checks the record of a caller itself."""
    if isinstance(data, Mapping) and str(data.get("schema", "")).startswith("nirs4all.dataset."):
        return dict(data)
    return dict(_dataset(data).to_dict())


def _recipe(pipeline: Any, hosts: Sequence[Any]) -> Any:
    return hosts[0].recipe(pipeline) if hosts else dict(pipeline) if isinstance(pipeline, Mapping) else list(pipeline)


def run_pipeline(
    data: Any,
    pipeline: Mapping[str, Any] | Sequence[Any],
    *,
    operands: Mapping[str, Any] | None = None,
    folds: Sequence[Mapping[str, Any]] | None = None,
    search_checkpoint: str | Path | Mapping[str, Any] | None = None,
    aggregate: Mapping[str, Any] | None = None,
    repetition: Any = None,
    row_numbers: Sequence[int] | None = None,
    score_data: Any = None,
    calibration_data: Any = None,
    test_data: Any = None,
    source_id: str | None = None,
    methods_library_path: str | Path | None = None,
    run_id: str | None = None,
    host: Any = None,
    n_jobs: int | None = None,
    checkpoint: str | Path | None = None,
    workspace: str | Path | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
    trials: Callable[[dict[str, Any]], object] | None = None,
    random_state: int | None = None,
) -> Results:
    """Compile a live-catalog native recipe, execute CV/OOF selection and refit.

    ``pipeline`` is a list of steps, or a mapping that has this list.
    ``operands`` supplies fit inputs declared by the selected recipe.
    ``folds`` lists the folds of a pipeline, each with ``fold_id``,
    ``train_sample_ids`` and ``validation_sample_ids``. A row may be validated
    several times or never. A row that no fold names is not used, and a warning
    counts these rows.
    ``search_checkpoint`` names a file that keeps the finished trials of ``tuning``, or is
    a mapping with ``storage``, ``study_name`` and ``resume``. A
    run that finds this file continues its search. A ``study_name`` that exists is refused
    without ``resume``. ``finetune_params`` takes these three
    options itself, and each fold has its file.

    ``score_data`` is a dataset with the rows that score the trials of ``tuning``, in place of
    folds: no model learns from them. ``calibration_data`` is a dataset with the rows that
    calibrate the intervals of each trial, for a ``metric`` as ``conformal_mean_width``, which
    needs no ``score_data``: no model learns from them. ``test_data`` is a dataset with test rows.
    All have the sources of ``data``.

    ``aggregate`` adds scores by sample, for repeated
    measurements: ``column`` is the metadata column that names the sample of each row,
    ``method`` is ``mean``, ``median`` or ``vote``, and ``exclude_outliers`` leaves out the
    predictions far from the others of their sample.

    A recipe reads every source of the data: each step prepares each
    source alone, until a merge or the model joins them. ``source_id`` names the one
    source to read.

    The key ``refit`` of a recipe chooses the final models: ``True`` refits the
    best pipeline, ``False`` none, and ``{"top_k": 3}`` the best three. The result
    predicts with the best one, and ``models.filter(refitted=True)`` gives them all.

    Default folds and splitters see the training rows in the order of the dataset.
    The run predicts and scores the rows of the ``test``
    partition: see `Results`. Other rows outside training are not used: pass
    them to ``predict``. The ``warnings`` of the results count these rows and name the
    operands that no step reads.

    ``host`` runs the operators that Methods does not have, such as
    ``SklearnHost()``. A list gives one host for each language: ``python:`` or ``r:``
    before the name of an operator chooses its host, and a name without a language is of
    the first one. A `_HostProgram` is the program of another language, and Core also starts
    the one that the variable ``NIRS4ALL_HOST_R`` names. The pipeline can then hold classes and objects. The run stays in this process, and
    the result predicts with the same hosts. An operator whose ``random_state`` is
    empty receives a seed, which a notice gives.

    ``n_jobs`` is the number of workers of the cross-validation, and -1 is one for each
    processor. The methods of Methods run in threads. A host of Python has one process for
    each worker, which receives the operators as pickles. The scores do not depend on it.

    ``checkpoint`` names a file that keeps each finished fold. The same call with the same
    file goes on after a stop and gives the result of a run without a stop. Another recipe,
    seed, dataset or library version is refused. Core does not see a change inside your own
    classes: use a new file then.

    ``workspace`` names the folder of a workspace, which is created when it is absent. It
    keeps each run with its results and its model, and a run that fails with its error.

    ``progress`` is a function that receives each finished
    task as a dictionary: ``node_id``, ``phase``, ``variant_id``, ``fold_id``,
    ``folds_done`` and ``folds_total``. An error that it raises stops the run, as Ctrl-C does.

    ``trials`` is a function that receives the finished trials of ``tuning`` after each new
    one, as the content of the file ``search_checkpoint``: ``trials`` lists them. An error that
    it raises stops the search between two trials.

    ``random_state`` is the seed of the run, in place of the one of the recipe.
    """
    from ._sdk import Sdk

    sdk = Sdk(host, methods_library_path)
    request: dict[str, Any] = {"dataset": _record(data), "pipeline": _recipe(pipeline, sdk.hosts), **_run_options(n_jobs, checkpoint, workspace)}
    if operands is not None:
        request["operands"] = dict(operands)
    if folds is not None:
        request["folds"] = [dict(fold) for fold in folds]
    if search_checkpoint is not None:
        given = isinstance(search_checkpoint, Mapping)
        request["search_checkpoint"] = dict(search_checkpoint) if given else str(Path(search_checkpoint).resolve())
    if aggregate is not None:
        request["aggregate"] = aggregate
    if repetition is not None:
        request["repetition"] = repetition
    if row_numbers is not None:
        request["row_numbers"] = row_numbers
    more = {"score_data": score_data, "calibration_data": calibration_data, "test_data": test_data}
    request |= {name: _record(rows) for name, rows in more.items() if rows is not None}
    if random_state is not None:
        request["random_state"] = random_state
    return _run(request, source_id, sdk, run_id, progress, trials)[0]
