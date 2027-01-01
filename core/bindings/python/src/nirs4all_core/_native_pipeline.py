"""Thin product façade over native DAG catalog pipelines and portable N4ME states."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import _states
from ._dataset import dataset as _dataset
from ._step_rows import StepRows, step_rows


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
        states: list[bytes] = []
        if record is not None:
            request.write_text(_states.dumps(record, states if native else None, allow_nan=False), encoding="utf-8")
            args.extend(["--input", str(request)])
        for name, value in flags.items():
            if value is not None:
                args.extend(["--" + name.replace("_", "-"), str(value)])
        made = None
        if native is not None:
            made = native(args, list(hosts), states)
        else:
            completed = subprocess.run([_command(cli), *args], capture_output=True, text=True, check=False)
            if completed.returncode:
                raise CommandRefused(completed.stderr.strip() or completed.stdout.strip() or "Native workflow failed")
        text = output.read_text(encoding="utf-8")
        if operation == "help":
            return text
        result = json.loads(text)
        if not isinstance(result, dict):
            return result
        return _states.read(result, made, states)


def command(name: str, options: Mapping[str, Any] | None = None, record: Any = None) -> Any:
    """Run a command of Core and return its answer."""
    return _invoke(None, name, record, **(options or {}))


def native_json(object: Any) -> str:
    """Write a Core record with the fitted states in the JSON text."""
    from ._run_result import RunResult

    if isinstance(object, RunResult):
        object = object.pipeline
    return _states.dumps(object.to_dict() if hasattr(object, "to_dict") else object, allow_nan=False)


def operator(name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Name an operator and its parameters in a recipe."""
    return {"class": name, "params": dict(params or {})}


def resolve_python_runtime(requirements: Any, python: str, uv: str, wheelhouse: str) -> dict[str, Any]:
    """Lock the Python packages of a recipe."""
    return _invoke(None, "resolve_python_runtime", requirements, python=python, uv=uv, wheelhouse=wheelhouse)


def resolve_r_runtime(requirements: Any, bundle: str) -> dict[str, Any]:
    """Lock the R packages of a recipe."""
    return _invoke(None, "resolve_r_runtime", requirements, bundle=bundle)


def prepare_python_runtime(lock: Any, destination: str, python: str, uv: str, wheelhouse: str, restore_inventory_sha256: str | None = None) -> dict[str, Any]:
    """Install a locked Python environment."""
    return _invoke(None, "prepare_python_runtime", lock, destination=destination, python=python, uv=uv, wheelhouse=wheelhouse, restore_inventory_sha256=restore_inventory_sha256)


def prepare_r_runtime(lock: Any, destination: str, bundle: str, restore_inventory_sha256: str | None = None) -> dict[str, Any]:
    """Install a locked R environment."""
    return _invoke(None, "prepare_r_runtime", lock, destination=destination, bundle=bundle, restore_inventory_sha256=restore_inventory_sha256)


def bind_training_runtimes(training_request: str, request: Any) -> dict[str, Any]:
    """Name the prepared runtimes of a training request."""
    return _invoke(None, "bind_training_runtimes", request, training_request=training_request)


def restore_runtimes(workspace: str, request: Any, destination: str) -> dict[str, Any]:
    """Install the runtimes named by a workspace."""
    return _invoke(None, "restore_runtimes", request, workspace=workspace, destination=destination)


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


def _warned(replay: dict[str, Any]) -> dict[str, Any]:
    """Show the warnings of a prediction, such as another version of the library of a model."""
    for text in replay.get("warnings") or []:
        warnings.warn(text, stacklevel=4)
    if "cut_targets" in replay:
        replay["cut_points"] = dict(zip(replay.pop("cut_targets"), replay["cut_points"], strict=True))
    return replay


def _unpickled(state: bytes | None) -> Any:
    """The object of a state of the host of Python."""
    return None if state is None else pickle.loads(state)


def _hosts(host: Any) -> list[Any]:
    return list(host) if isinstance(host, (list, tuple)) else [host] if host is not None else []


class NativePipeline:
    """CV-selected, fully refitted native pipeline.

    Each transformer learns inside its training fold; native DAG owns OOF,
    selection and refit. The envelope is a JSON package; the ``.n4a`` file of a DAG-ML
    recipe holds the same model.
    """

    def __init__(
        self,
        record: Mapping[str, Any],
        cli: str | Path | None = None,
        methods_library_path: str | Path | None = None,
        host: Any = None,
    ) -> None:
        self._record = _states.read(deepcopy(dict(record)))
        self._hosts = _hosts(host)
        self._cli = cli
        self._methods_library_path = methods_library_path

    @classmethod
    def _of(cls, record: dict[str, Any], library: str, hosts: list[Any], cli: str | Path | None = None) -> NativePipeline:
        """The answer of a run, which nobody else holds."""
        made = cls({}, cli, library, hosts)
        made._record = record
        return made

    @property
    def outcome(self) -> dict[str, Any]:
        return deepcopy(self._record["training_outcome"])

    @property
    def config(self) -> dict[str, Any]:
        return deepcopy(self._record["config"])

    @property
    def classes(self) -> list[Any]:
        """The classes of the final model, in the order of its probabilities: names or numbers. Empty for a regression,
        and one list for each target when there are several."""
        request = {"model": self._record, "request": {"name": "classes"}}
        return list(_invoke(self._cli, "results", request)["rows"])

    def model_of(self, row: Mapping[str, Any]) -> NativePipeline:
        """Select a refitted model of this run, including a run read from its file."""
        from ._run_result import _model_row

        record = _invoke(self._cli, "model", {"model": self._record, "row": _model_row(row)})
        return NativePipeline(record, self._cli, self._methods_library_path, self._hosts)

    @property
    def refits(self) -> list[NativePipeline]:
        """The refitted pipelines, the best one in cross-validation first."""
        first = {key: value for key, value in self._record.items() if key != "other_refits"}
        records = [first] if self._record["package"] else []
        records += self._record.get("other_refits", [])
        return [NativePipeline(record, self._cli, self._methods_library_path, self._hosts) for record in records]

    def to_dict(self) -> dict[str, Any]:
        """The record of the run, which `json` can write: its fitted states are base64."""
        return _states.complete(self._record)

    def predict(
        self,
        x: Any = None,
        *,
        dataset: Any = None,
        sample_ids: Any = None,
        metadata: Mapping[str, Sequence[str]] | None = None,
        methods_library_path: str | Path | None = None,
        cli: str | Path | None = None,
    ) -> dict[str, Any]:
        """Predict new rows. `metadata` gives the text columns that a branch by metadata reads.

        `dataset` gives the rows with their sources, names and metadata. A model that reads
        several sources needs it. A matrix of NumPy crosses to the native library as it is.
        """
        return self._ask_rows("predict", {"model": self._record, **_rows(x, dataset, sample_ids, metadata)}, methods_library_path, cli)

    def transform(
        self,
        x: Any = None,
        *,
        step: str | None = None,
        dataset: Any = None,
        sample_ids: Any = None,
        metadata: Mapping[str, Sequence[str]] | None = None,
        methods_library_path: str | Path | None = None,
        cli: str | Path | None = None,
    ) -> list[StepRows]:
        """New rows after the fitted steps of the model, given as for `predict`.

        Without ``step``, the rows as each model of the pipeline reads them: one table, or several for a stack and for
        the models of a branch. ``step`` is the ``name`` or the ``node`` of one of `steps`: a name that several branches
        or sources have gives one table for each of them.
        """
        record = {"model": self._record, **_rows(x, dataset, sample_ids, metadata)} | ({} if step is None else {"step": step})
        return step_rows(self._ask_rows("transform", record, methods_library_path, cli))

    @property
    def steps(self) -> list[dict[str, Any]]:
        """The steps before the models, in the order of the recipe: ``node``, ``kind``, ``name``, ``operator``, ``params``,
        ``seed``, ``branch`` and ``sources``. A step of the kind ``y_transform`` is on the target."""
        return list(_invoke(self._cli, "results", {"model": self._record, "request": {"name": "steps"}})["rows"])

    def fitted_step(self, node: str) -> Any:
        """The fitted object of the step ``node`` when a library of Python runs it, else None."""
        from ._native import host_step_state

        states: list[bytes] = []
        text = _states.dumps(self._record, states)
        return _unpickled(host_step_state(text, node, states))

    def _ask_rows(self, what: str, record: dict[str, Any], library: str | Path | None, cli: str | Path | None) -> dict[str, Any]:
        """The answer of Core for new rows. A matrix of NumPy crosses to the native library as it is."""
        x = record.get("x")
        if hasattr(x, "__array_interface__") and x.ndim == 2 and self._in_process(cli):
            record["x"] = {"matrix": 0}
            return self._ask(what, record, library, cli, [x if x.dtype == "float64" else x.astype("float64")])
        if x is not None:
            record["x"] = _cells(x)
        return self._ask(what, record, library, cli)

    def explain(
        self,
        x: Any = None,
        *,
        dataset: Any = None,
        sample_ids: Any = None,
        metadata: Mapping[str, Sequence[str]] | None = None,
        methods_library_path: str | Path | None = None,
        cli: str | Path | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Explain how much each group of columns moves the prediction of each row.

        The numbers come from Methods and the predictions of the complete pipeline,
        and the answer is a ``nirs4all.explanation.v1`` record. The rows are given as for
        `predict`. The options are ``method`` (``auto``, ``linear``, ``permutation``,
        ``kernel``, ``exact``, ``lime``, ``occlusion`` or a fitted profile
        ``vip``, ``selectivity_ratio`` or ``coefficients``), ``baseline`` (``background``, ``mean`` or
        ``interpolate``),
        ``n_background``, ``background_indices``, ``sample_indices``, ``group_width`` or
        ``group_ranges``, ``n_permutations``, ``n_coalitions``, ``lime_kernel_width``,
        ``lime_ridge``, ``random_state``, ``output`` and ``feature_names``.
        """
        record = {"model": self._record, **_rows(_cells(x), dataset, sample_ids, metadata), "options": options}
        return self._ask("explain", record, methods_library_path, cli)

    def _in_process(self, cli: str | Path | None) -> bool:
        """Whether the native library of this package answers, and not a command line."""
        if cli or self._cli or os.environ.get("NIRS4ALL_CORE_CLI"):
            return bool(self._hosts)
        return find_spec("._native", __package__) is not None

    def _ask(
        self,
        what: str,
        record: dict[str, Any],
        library: str | Path | None,
        cli: str | Path | None,
        matrices: Sequence[Any] = (),
    ) -> dict[str, Any]:
        """The answer of Core, in this process for the operators of a host and for `matrices`."""
        library, run_id = _library(library or self._methods_library_path), f"run:{what}:{uuid4().hex}"
        if self._hosts or matrices:
            from . import _native

            ask = getattr(_native, f"{what}_pipeline_json")
            beside = [list(matrices)] if matrices else []
            states: list[bytes] = []
            text = _states.dumps(record, states)
            return _warned(json.loads(ask(text, library, run_id, self._hosts, *beside, states=states)))
        return _warned(
            _invoke(cli or self._cli, what, record, methods_library=library, run_id=run_id)
        )

    def trained_on(self, dataset: Any) -> bool:
        """Whether this run trained on `dataset`: the same samples, names, values and partitions."""
        request = {"model": self._record, "dataset": _record(dataset)}
        return bool(_invoke(self._cli, "trained_on", request)["trained_on"])

    def retrain(self, data: Any, **options: Any) -> NativePipeline:
        defaults = {"cli": self._cli, "methods_library_path": self._methods_library_path, "host": self._hosts}
        return run_pipeline(data, _retrain_of=self._record, **(defaults | options))

    def export(self, path: str | Path) -> Path:
        """Write the model as a ``.n4a`` file, or as its JSON package in a ``.json`` file.

        The answer is the written file: ``model_v1.2`` gives ``model_v1.2.n4a``.

        The fitted objects of a host are members of the archive, with their library and its
        version. Another language reads its scores, recipe and inventory, and predicts only
        with the operators of Methods.
        """
        path = Path(path)
        written = _invoke(self._cli, "export", self._record, destination=path.resolve())
        return path.with_name(Path(written["path"]).name)

    @classmethod
    def load(
        cls,
        value: Mapping[str, Any] | str | Path,
        *,
        cli: str | Path | None = None,
        methods_library_path: str | Path | None = None,
        host: Any = None,
    ) -> NativePipeline:
        """Read a package or a ``.n4a`` file. A host runs its operators: see ``run_pipeline``.

        Loading runs no code of a host. A prediction loads its pickles, which run code.
        """
        record = _invoke(cli, "load_model", dict(value)) if isinstance(value, Mapping) else _invoke(cli, "load_model", None, archive=Path(value).resolve())
        if "config" not in record or "target_models" in record:
            raise ValueError("NativePipeline.load reads a run. Use load_model for other models.")
        return cls(record, cli, methods_library_path, host)


class PipelineRuns(list[NativePipeline]):
    """The runs of several recipes, those of the first dataset first.

    `failed` has the recipes whose operator failed in cross-validation: `pipeline` and
    `dataset`, their places in the call, `error`, the error of the operator with its fold, and
    `message`, which names the step. `warnings` says it to the user.
    """

    failed: list[dict[str, Any]] = []
    warnings: list[str] = []


def run_pipelines(
    datasets: Sequence[Mapping[str, Any]],
    pipelines: Sequence[Any],
    *,
    options: Mapping[str, Any] | None = None,
    source_id: str = "",
    methods_library_path: str | Path | None = None,
    run_id: str | None = None,
    host: Any = None,
    n_jobs: int | None = None,
    checkpoint: str | Path | None = None,
    workspace: str | Path | None = None,
    results_path: str | Path | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
    trials: Callable[[dict[str, Any]], object] | None = None,
) -> PipelineRuns:
    """Run each recipe on each dataset, in this process. `RunResult` ranks them together.

    An item of ``datasets`` has a ``dataset``, and optional ``operands``, ``folds``, ``score_data`` and
    ``test_data``, as `run_pipeline` takes them. ``row_numbers`` gives the numbers of its rows in the
    ``sample_indices`` of the results, when the record leaves rows of the user out. The answer has the runs of the first dataset first.
    A recipe whose operator fails in cross-validation is in the `failed` of the answer, and the others go on.
    ``options`` holds what a recipe can also have at its root: ``name``, ``random_state``, ``refit``, ``selection`` and
    ``tuning``, in the place of those of the recipe.
    ``source_id``, ``n_jobs``, ``checkpoint``, ``workspace``, ``progress`` and ``trials`` are those of `run_pipeline`.
    One checkpoint holds every run, and a task has ``pair``, the recipe and the dataset of its run.
    ``results_path`` names a folder that gets one experiment for each run, with its scores, its
    predictions and its model: see `open_experiment`.

    The `values` of a source in a dataset record can be a float64 matrix of NumPy, which
    crosses to the native library as it is.
    """
    from ._native import run_pipeline_json

    hosts = _hosts(host)
    rows = ("dataset", "score_data", "calibration_data", "test_data")
    given = {name: value for name, value in (options or {}).items() if value is not None}
    shared = {key: _record(given.pop(key)) for key in rows if key in given}
    request = {
        "datasets": [{name: _record(value) if name in rows else value for name, value in item.items()} for item in datasets],
        "pipelines": [_recipe(pipeline, hosts) for pipeline in pipelines],
        **_recipe(given, hosts),
        **shared,
        **_run_options(n_jobs, checkpoint, workspace, results_path),
    }
    library, run_id = _library(methods_library_path), run_id or "run:pipeline:" + uuid4().hex
    matrices: list[Any] = []

    def named(value: Any) -> Any:
        """The place of a matrix in `matrices`, where the text of the request has none."""
        if getattr(value, "ndim", 0) != 2:
            raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
        matrices.append(value)
        return {"matrix": len(matrices) - 1}

    text = _states.dumps(request, default=named)
    answer, states = run_pipeline_json(text, source_id, library, run_id, hosts, progress, matrices, trials)
    record = _states.read(json.loads(answer), states)
    runs = PipelineRuns(NativePipeline._of(run, library, hosts) for run in record["runs"])
    runs.failed, runs.warnings = record["failed"], record["warnings"]
    return runs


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
    pipeline: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    stack: Mapping[str, Any] | None = None,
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
    cli: str | Path | None = None,
    host: Any = None,
    n_jobs: int | None = None,
    checkpoint: str | Path | None = None,
    workspace: str | Path | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
    trials: Callable[[dict[str, Any]], object] | None = None,
    random_state: int | None = None,
    _retrain_of: Mapping[str, Any] | None = None,
) -> NativePipeline:
    """Compile a live-catalog native recipe, execute CV/OOF selection and refit.

    Provide either a pipeline with ``steps`` and ``candidates``, or a stack with
    ``method_id``, ordered ``bases``, ``inner_folds`` and ``ridge_lambda``.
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

    ``aggregate`` adds scores by sample to a recipe in the DAG-ML DSL, for repeated
    measurements: ``column`` is the metadata column that names the sample of each row,
    ``method`` is ``mean``, ``median`` or ``vote``, and ``exclude_outliers`` leaves out the
    predictions far from the others of their sample.

    A recipe in the DAG-ML DSL reads every source of the data: each step prepares each
    source alone, until a merge or the model joins them. ``source_id`` names the one
    source to read. The other recipes read one source, and need its name when the data
    has several.

    The key ``refit`` of a DSL recipe chooses the final models: ``True`` refits the
    best pipeline, ``False`` none, and ``{"top_k": 3}`` the best three. The result
    predicts with the best one, and its ``refits`` lists them all.

    Default folds and splitters see the training rows in the order of the dataset.
    A ``dag-ml.pipeline-dsl.v1`` recipe predicts and scores the rows of the ``test``
    partition: see ``RunResult``. Other rows outside training are not used: pass
    them to ``predict``. The outcome's ``warnings`` count these rows and name the
    operands that no step reads.

    ``host`` runs the operators that Methods does not have, such as
    ``SklearnHost()``. A list gives one host for each language: ``python:`` or ``r:``
    before the name of an operator chooses its host, and a name without a language is of
    the first one. A `_HostProgram` is the program of another language, and Core also starts
    the one that the variable ``NIRS4ALL_HOST_R`` names. The pipeline is then a recipe in the DAG-ML DSL, or its list of
    steps, and can hold classes and objects. The run stays in this process, and
    the result predicts with the same hosts. An operator whose ``random_state`` is
    empty receives a seed; the outcome's ``warnings`` give it.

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
    if _retrain_of is None and (pipeline is None) == (stack is None):
        raise ValueError("Provide exactly one pipeline or stack recipe")
    library = _library(methods_library_path)
    hosts = _hosts(host)
    request: dict[str, Any] = {"dataset": _record(data), **_run_options(n_jobs, checkpoint, workspace)}
    if _retrain_of is not None:
        request["retrain_of"] = _retrain_of
    elif stack is not None:
        request["stack"] = dict(stack)
    else:
        request["pipeline"] = _recipe(pipeline, hosts)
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
    if hosts or progress is not None or trials is not None:
        from ._native import run_pipeline_json

        run_id = run_id or "run:pipeline:" + uuid4().hex
        states: list[bytes] = []
        text = _states.dumps(request, states)
        answer, made = run_pipeline_json(text, source_id or "", library, run_id, hosts, progress, [], trials, states)
        record = _states.read(json.loads(answer), made)
        return NativePipeline._of(record, library, hosts, cli)
    record = _invoke(
        cli,
        "run",
        request,
        source_id=source_id or "",
        methods_library=library,
        run_id=run_id or "run:pipeline:" + uuid4().hex,
    )
    return NativePipeline(record, cli, library)
