"""Thin product façade over native DAG catalog pipelines and portable N4ME states."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._dataset import dataset
from ._workflow import _invoke


def _library(value: str | Path | None) -> str:
    value = (
        value or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    )
    if value is None:
        raise ValueError("methods_library_path or N4M_LIBRARY_PATH is required")
    return str(Path(value).resolve())


def _warned(replay: dict[str, Any]) -> dict[str, Any]:
    """Show the warnings of a prediction, such as another version of the library of a model."""
    for text in replay.get("warnings") or []:
        warnings.warn(text, stacklevel=3)
    return replay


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
        self._record = deepcopy(dict(record))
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

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self._record)

    def predict(
        self,
        x: Any,
        *,
        sample_ids: Any = None,
        metadata: Mapping[str, Sequence[str]] | None = None,
        methods_library_path: str | Path | None = None,
        cli: str | Path | None = None,
    ) -> dict[str, Any]:
        """Predict new rows. `metadata` gives the text columns that a branch by metadata reads."""
        rows = x.tolist() if hasattr(x, "tolist") else x
        ids = (
            list(sample_ids)
            if sample_ids is not None
            else [f"predict:{i}" for i in range(len(rows))]
        )
        record = {"model": self.to_dict(), "x": rows, "sample_ids": ids}
        if metadata is not None:
            record["metadata"] = {name: list(metadata[name]) for name in metadata}
        if self._hosts:
            from ._native import predict_pipeline_json

            library = _library(methods_library_path or self._methods_library_path)
            run_id = "run:predict:" + uuid4().hex
            return _warned(json.loads(predict_pipeline_json(json.dumps(record), library, run_id, self._hosts)))
        return _warned(
            _invoke(
                cli or self._cli,
                "pipeline-predict",
                record,
                methods_library=_library(
                    methods_library_path or self._methods_library_path
                ),
                run_id="run:predict:" + uuid4().hex,
            )
        )

    def retrain(self, data: Any, **options: Any) -> NativePipeline:
        config = self.config
        # Release 1.10 wrote this schema, and its recipes can leave out a former default.
        former = self._record.get("schema") == "nirs4all.native-pipeline.v1"
        return run_pipeline(
            data,
            config.get("pipeline"),
            stack=config.get("stack"),
            _retrain_of=self.outcome if former else None,
            **(
                {
                    "source_id": config["source_id"],
                    "cli": self._cli,
                    "methods_library_path": self._methods_library_path,
                    "host": self._hosts,
                }
                | options
            ),
        )

    def export(self, path: str | Path) -> Path:
        """Write the model as ``.n4a``, or as the JSON package under another suffix.

        The fitted objects of a host are members of the archive, with their library and its
        version. Another language reads its scores, recipe and inventory, and predicts only
        with the operators of Methods.
        """
        path = Path(path)
        command = "pipeline-archive" if path.suffix == ".n4a" else "pipeline-export"
        _invoke(self._cli, command, self.to_dict(), destination=path.resolve())
        return path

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
        if isinstance(value, (str, Path)) and Path(value).suffix == ".n4a":
            record = _invoke(cli, "pipeline-load", None, archive=Path(value).resolve())
            return cls(record, cli, methods_library_path, host)
        record = (
            dict(value)
            if isinstance(value, Mapping)
            else json.loads(Path(value).read_text(encoding="utf-8"))
        )
        return cls(_invoke(cli, "pipeline-load", record), cli, methods_library_path, host)


def run_pipelines(
    datasets: Sequence[Mapping[str, Any]],
    pipelines: Sequence[Any],
    *,
    source_id: str = "spectra",
    methods_library_path: str | Path | None = None,
    run_id: str | None = None,
    host: Any = None,
) -> list[NativePipeline]:
    """Run each recipe on each dataset, in this process. `RunResult` ranks them together.

    An item of ``datasets`` has a ``dataset``, and optional ``operands`` and ``folds``, as
    `run_pipeline` takes them. The answer has the runs of the first dataset first.
    """
    from ._native import run_pipeline_json

    hosts = _hosts(host)
    request = {
        "datasets": [{**item, "dataset": _record(item["dataset"])} for item in datasets],
        "pipelines": [_recipe(pipeline, hosts) for pipeline in pipelines],
    }
    library, run_id = _library(methods_library_path), run_id or "run:pipeline:" + uuid4().hex
    record = json.loads(run_pipeline_json(json.dumps(request), source_id, library, run_id, hosts))
    return [NativePipeline._of(run, library, hosts) for run in record["runs"]]


def _hosts(host: Any) -> list[Any]:
    return list(host) if isinstance(host, (list, tuple)) else [host] if host is not None else []


def _record(data: Any) -> dict[str, Any]:
    """The record of a dataset. Core checks the record of a caller itself."""
    if isinstance(data, Mapping) and str(data.get("schema", "")).startswith("nirs4all.dataset."):
        return dict(data)
    return dict(dataset(data).to_dict())


def _recipe(pipeline: Any, hosts: Sequence[Any]) -> dict[str, Any]:
    if not isinstance(pipeline, Mapping):
        pipeline = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": list(pipeline)}
    return dict(pipeline) if not hosts else hosts[0].recipe(pipeline)


def run_pipeline(
    data: Any,
    pipeline: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    stack: Mapping[str, Any] | None = None,
    operands: Mapping[str, Any] | None = None,
    folds: Sequence[Mapping[str, Any]] | None = None,
    search_checkpoint: str | Path | None = None,
    source_id: str = "spectra",
    methods_library_path: str | Path | None = None,
    run_id: str | None = None,
    cli: str | Path | None = None,
    host: Any = None,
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
    ``search_checkpoint`` names a file that keeps the finished trials of ``tuning``. A
    run that finds this file continues its search.

    Default folds and splitters see the training rows in the order of the dataset.
    A ``dag-ml.pipeline-dsl.v1`` recipe predicts and scores the rows of the ``test``
    partition: see ``RunResult``. Other rows outside training are not used: pass
    them to ``predict``. The outcome's ``warnings`` count these rows and name the
    operands that no step reads.

    ``host`` runs the operators that Methods does not have, such as
    ``SklearnHost()``. A list gives one host for each language: ``python:`` or ``r:``
    before the name of an operator chooses its host, and a name without a language is of
    the first one. The pipeline is then a recipe in the DAG-ML DSL, or its list of
    steps, and can hold classes and objects. The run stays in this process, and
    the result predicts with the same hosts. An operator whose ``random_state`` is
    empty receives a seed; the outcome's ``warnings`` give it.
    """
    if (pipeline is None) == (stack is None):
        raise ValueError("Provide exactly one pipeline or stack recipe")
    library = _library(methods_library_path)
    hosts = _hosts(host)
    request: dict[str, Any] = {"dataset": _record(data)}
    if stack is not None:
        request["stack"] = dict(stack)
    else:
        request["pipeline"] = _recipe(pipeline, hosts)
    if operands is not None:
        request["operands"] = dict(operands)
    if folds is not None:
        request["folds"] = [dict(fold) for fold in folds]
    if search_checkpoint is not None:
        request["search_checkpoint"] = str(Path(search_checkpoint).resolve())
    if _retrain_of is not None:
        request["retrain_of"] = _retrain_of
    if hosts:
        from ._native import run_pipeline_json

        run_id = run_id or "run:pipeline:" + uuid4().hex
        record = json.loads(run_pipeline_json(json.dumps(request), source_id, library, run_id, hosts))
        return NativePipeline._of(record, library, hosts, cli)
    record = _invoke(
        cli,
        "pipeline-run",
        request,
        source_id=source_id,
        methods_library=library,
        run_id=run_id or "run:pipeline:" + uuid4().hex,
    )
    return NativePipeline(record, cli, library)
