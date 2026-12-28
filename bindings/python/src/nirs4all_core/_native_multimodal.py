"""Thin native ragged/missing-modality/partial-target workflow transport."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import _states
from ._dataset import dataset
from ._native_pipeline import _invoke, _library


class NativeMultimodal:
    """Source contracts plus independent captured native model states per target."""

    def __init__(
        self,
        record: Mapping[str, Any],
        cli: str | Path | None = None,
        methods_library_path: str | Path | None = None,
    ):
        self._record = _states.read(deepcopy(dict(record)))
        self._cli = cli
        self._methods_library_path = methods_library_path

    @property
    def config(self) -> dict[str, Any]:
        return deepcopy(self._record["config"])

    @property
    def outcomes(self) -> list[dict[str, Any]]:
        return [
            deepcopy(entry["model"]["training_outcome"])
            for entry in self._record["target_models"]
        ]

    def to_dict(self) -> dict[str, Any]:
        """The record of the run, which `json` can write: its fitted states are base64."""
        return _states.complete(self._record)

    def predict(
        self,
        data: Any,
        *,
        sample_ids: Any = None,
        methods_library_path: str | Path | None = None,
        cli: str | Path | None = None,
    ) -> dict[str, Any]:
        request = {"model": self._record, "dataset": dataset(data).to_dict()}
        if sample_ids is not None:
            request["sample_ids"] = list(sample_ids)
        return _invoke(
            cli or self._cli,
            "predict",
            request,
            methods_library=_library(
                methods_library_path or self._methods_library_path
            ),
            run_id="run:multimodal:predict:" + uuid4().hex,
        )

    def export(self, path: str | Path) -> Path:
        path = Path(path)
        _invoke(
            self._cli,
            "export",
            self._record,
            destination=path.resolve(),
        )
        return path

    def retrain(
        self,
        data: Any,
        *,
        methods_library_path: str | Path | None = None,
        mode: str = "full",
        new_model: Any = None,
        random_state: int | None = None,
        run_id: str | None = None,
        cli: str | Path | None = None,
    ) -> NativeMultimodal:
        cli = cli or self._cli
        library = _library(methods_library_path or self._methods_library_path)
        request = {"model": self._record, "dataset": dataset(data).to_dict(), "mode": mode}
        if new_model is not None:
            request["new_model"] = new_model
        if random_state is not None:
            request["random_state"] = random_state
        record = _invoke(
            cli,
            "retrain",
            request,
            methods_library=library,
            run_id=run_id or "run:multimodal:" + uuid4().hex,
        )
        return NativeMultimodal(record, cli, library)

    @classmethod
    def load(
        cls,
        value: Mapping[str, Any] | str | Path,
        *,
        cli: str | Path | None = None,
        methods_library_path: str | Path | None = None,
    ) -> NativeMultimodal:
        record = (
            dict(value)
            if isinstance(value, Mapping)
            else json.loads(Path(value).read_text(encoding="utf-8"))
        )
        return cls(
            _invoke(cli, "native-multimodal-load", record), cli, methods_library_path
        )


def run_multimodal(
    data: Any,
    pipeline: Mapping[str, Any],
    source_policies: Sequence[Mapping[str, Any]],
    *,
    methods_library_path: str | Path | None = None,
    run_id: str | None = None,
    cli: str | Path | None = None,
) -> NativeMultimodal:
    library = _library(methods_library_path)
    record = _invoke(
        cli,
        "run_multimodal",
        {
            "dataset": dataset(data).to_dict(),
            "pipeline": dict(pipeline),
            "source_policies": list(source_policies),
        },
        methods_library=library,
        run_id=run_id or "run:multimodal:" + uuid4().hex,
    )
    return NativeMultimodal(record, cli, library)
