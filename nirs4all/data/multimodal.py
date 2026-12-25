"""Adapt IO-owned multimodal cohorts to the Python DAG scientific host.

The adapter keeps raw source buffers in IO. It reuses the existing target,
metadata and observation index interfaces, without inventing dense features.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from nirs4all.data.dataset import SpectroDataset


@contextmanager
def explain_words(dataset: Any) -> Iterator[None]:
    """Name the columns of words of a single source when a step or a model needs numbers."""
    try:
        yield
    except Exception as error:
        if not isinstance(dataset, MultimodalSpectroDataset) or dataset.n_sources != 1 or "could not convert string to float" not in str(error):
            raise
        name, source = next(iter(dataset.cohort.sources.items()))
        columns = [repr(source.feature_names[index] if source.feature_names else index) for index, column in enumerate(np.asarray(source.values).T) if any(isinstance(cell, str) for cell in column)]
        raise ValueError(
            f"The source {name!r} has words in the columns {', '.join(columns)}, and a step or the model needs numbers. "
            "Add a step before it that turns them into numbers, for example a ColumnTransformer with a OneHotEncoder"
        ) from error


class MultimodalSpectroDataset(SpectroDataset):
    """DAG host view of a :class:`nirs4all_io.MultimodalDataset`."""

    def __init__(self, cohort: Any) -> None:
        super().__init__(cohort.name)
        self.cohort = cohort
        self._data_provider_evidence = copy.deepcopy(getattr(cohort, "_data_provider_evidence", None))
        self.sample_ids = tuple(cohort.sample_ids)
        self.source_names: tuple[str, ...] = tuple(cohort.sources)
        units = getattr(cohort, "independent_unit_ids", None)
        repetitions = getattr(cohort, "repetition_ids", None)
        self._independent_unit_ids = None if units is None else tuple(units)
        self._repetition_ids = None if repetitions is None else tuple(repetitions)
        for index, partition in enumerate(cohort.partitions):
            self._indexer.add_samples(1, partition="test" if partition == "predict" else partition, sample_indices=[index])
        if cohort.task_type is not None:
            self.set_task_type(cohort.task_type)
        if cohort.y is not None:
            targets = cohort.y
            if not np.all(cohort.target_mask):
                if cohort.task_type != "regression":
                    raise ValueError("partial multimodal targets require an explicit task_type='regression'")
                # The mask remains authoritative; zero is only a finite wire
                # placeholder and must never enter fitting or native scoring.
                targets = np.asarray(np.where(cohort.target_mask, targets, 0), dtype=float)
            train_rows = [index for index, partition in enumerate(cohort.partitions) if partition == "train"]
            # Fit target conversion only on training rows, while preserving the
            # cohort's storage order. A prediction-only cohort uses no learned
            # target state from here: replay owns its captured label decoder.
            self._targets.add_targets(
                targets, fit_indices=train_rows or None,
                preserve_regression_precision=targets.dtype != np.float32,
            )
        columns: dict[str, Any] = {"sample_id": list(self.sample_ids)}
        if cohort.groups is not None:
            columns["group_id"] = list(cohort.groups)
        if self.independent_unit_ids is not None:
            columns["independent_unit_id"] = list(self.independent_unit_ids)
        if self.repetition_ids is not None:
            columns["repetition_id"] = list(self.repetition_ids)
        import pandas as pd

        self.add_metadata(pd.DataFrame(columns))
        # One complete source of numbers is an ordinary feature table. ``SpectroDataset`` then serves its values and its axis.
        block = next(iter(cohort.sources.values()))
        self.is_table = len(cohort.sources) == 1 and len(block.values.shape) == 2 and block.values.dtype.kind in "biuf" and bool(np.all(block.presence_mask))
        if self.is_table:
            axis = block.axes[1]
            coordinates, unit = block.axis_coordinates.get(axis), block.axis_units.get(axis)
            headers = [str(value) for value in coordinates or block.feature_names or ()]
            self._features.add_samples(np.asarray(block.values), headers or None, (unit if coordinates and unit in ("nm", "cm-1") else "text") if headers else None)

    @property
    def independent_unit_ids(self) -> tuple[str, ...] | None:
        """The copied explicit unit labels, independently of split groups."""
        return self._independent_unit_ids

    @property
    def repetition_ids(self) -> tuple[str, ...] | None:
        """The copied explicit repetition labels, independently of observations."""
        return self._repetition_ids

    @property
    def num_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def num_features(self) -> list[int]:
        """Fixed raw dimensions; variable-length series contribute channel counts."""
        return [int(np.prod([size for size in source.values.shape[1:] if size is not None])) for source in self.cohort.sources.values()]

    @property
    def n_sources(self) -> int:
        return len(self.source_names)

    def features_sources(self) -> int:
        return self.n_sources

    def is_multi_source(self) -> bool:
        return self.n_sources > 1

    def source_name(self, index: int) -> str:
        return self.source_names[index]

    def headers(self, src: int = 0) -> list[str]:
        if self.is_table:
            return list(super().headers(src) or [])
        block = self.cohort.sources[self.source_names[src]]
        return list(block.feature_names or [])

    def header_unit_recorded(self, src: int = 0) -> bool:
        """IO owns the axes of several sources; no host header unit is declared for them."""
        return self.is_table and super().header_unit_recorded(src)

    def x_rows(self, sample_ints: list[int], layout: Any = "2d", concat_source: bool = True) -> Any:
        if self.is_table:
            return super().x_rows(sample_ints, layout, concat_source)
        blocks = self.cohort.source_values(sample_ints)
        if not concat_source:
            return blocks
        if self.n_sources > 1:
            raise ValueError("raw multimodal sources require a source-aware model; fuse them inside the pipeline")
        name = self.source_names[0]
        absent = [self.sample_ids[row] for row in sample_ints if not self.cohort.sources[name].presence_mask[row]]
        if absent:
            raise ValueError(f"The source {name!r} has no values for {len(absent)} samples, for example {absent[0]!r}. Remove these samples, or use a multimodal model with an explicit missing_source_policy")
        return blocks[0]

    def x(self, selector: Any, layout: Any = "2d", concat_source: bool = True, include_augmented: bool = True, include_excluded: bool = False) -> Any:
        return self.x_rows(self.index_column("sample", selector or {}), layout, concat_source)

    def content_hash(self, source_index: int | None = None, sample_rows: list[int] | None = None) -> str:
        """Fingerprint typed source buffers, optionally restricted to a cohort's rows."""
        digest = hashlib.sha256()
        if self.independent_unit_ids is not None:
            selected = range(len(self.sample_ids)) if sample_rows is None else sample_rows
            digest.update(json.dumps({
                "independent_unit_ids": [self.independent_unit_ids[index] for index in selected],
                "repetition_ids": None if self.repetition_ids is None else [self.repetition_ids[index] for index in selected],
            }, sort_keys=True).encode())
        items = list(self.cohort.sources.items())
        if source_index is not None:
            items = [items[source_index]]
        for name, source in items:
            descriptor = source.schema_descriptor(name)
            presence = np.asarray(source.presence_mask)
            rows = None
            if sample_rows is not None:
                rows = np.arange(len(presence))[sample_rows]
                presence = presence[sample_rows]
            if descriptor["native_representation"]["ragged"]:
                if rows is None:
                    rows = np.arange(len(presence))
                batch = source.values.take_rows(rows[presence])
                digest.update(json.dumps([descriptor, (len(rows), *source.values.shape[1:])], sort_keys=True).encode())
                digest.update(np.ascontiguousarray(presence).tobytes())
                for buffer in (batch.values, batch.offsets, batch.time_coordinates):
                    if buffer is not None:
                        digest.update(json.dumps([str(buffer.dtype), buffer.shape]).encode())
                        digest.update(np.ascontiguousarray(buffer).tobytes())
                continue
            values = np.asarray(source.values)
            if rows is not None:
                values = values[rows]
            if not presence.all():
                values = values.copy()
                values[~presence] = "" if values.dtype.kind in "US" else 0
            digest.update(json.dumps([descriptor, values.shape], sort_keys=True).encode())
            digest.update(np.ascontiguousarray(presence).data)
            if values.dtype.kind in "OUS":
                if values.dtype.kind == "O":
                    values = np.asarray([cell.item() if isinstance(cell, np.generic) else cell for cell in values.flat], dtype=object).reshape(values.shape)
                digest.update(json.dumps(values.tolist(), ensure_ascii=False, allow_nan=False).encode())
            else:
                digest.update(np.ascontiguousarray(values).data)
        return digest.hexdigest()

    def split_features(self, splitter: Any, pool: list[int]) -> np.ndarray:
        """Expose row indices only to explicitly index/label/group-based splitters."""
        from sklearn import model_selection

        supported = tuple(getattr(model_selection, name) for name in (
            "KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold",
            "ShuffleSplit", "StratifiedShuffleSplit", "GroupShuffleSplit",
            "RepeatedKFold", "RepeatedStratifiedKFold", "LeaveOneOut", "LeaveOneGroupOut",
        ))
        if type(splitter) not in supported:
            raise ValueError("raw multimodal input requires an index-, label- or group-based sklearn splitter")
        return np.asarray(pool).reshape(-1, 1)

    def groups_for_rows(self, rows: list[int]) -> np.ndarray | None:
        if self.cohort.groups is None:
            return None
        return np.asarray(self.cohort.groups, dtype=object)[rows]

    def data_schema(self, source_ids: list[str], sample_ids: list[str]) -> dict[str, Any]:
        """Translate the IO descriptors into DAG-ML-Data's typed source schema."""
        from nirs4all.pipeline.dagml.envelope import _target_representation

        sources = []
        for source_id, descriptor in zip(source_ids, self.cohort.descriptors(), strict=True):
            representation = dict(descriptor["native_representation"])
            representation["axes"] = [dict(axis) for axis in representation["axes"]]
            representation["axes"][0]["size"] = len(sample_ids)
            sources.append({
                "id": source_id, "name": descriptor["source_id"], "type_id": representation["type_id"],
                "modality": descriptor["modality"], "native_representation": representation,
                "sample_key": "sample_id", "granularity": "per_sample", "schema": {}, "tags": {},
            })
        return {"dataset_id": f"nirs4all.{self.name}", "sample_ids": sample_ids, "sources": sources,
                "targets": {"y": _target_representation(self, len(sample_ids))}, "metadata": {}}

    def data_plan(self, source_ids: list[str]) -> dict[str, Any]:
        steps = [{
            "kind": "materialize", "source_id": source_id, "adapter_id": None,
            "input_representation": None, "output_representation": source.representation_id,
            "fit_scope": "stateless", "requires_user_choice": False, "metadata": {"output": f"src:{source_id}"},
        } for source_id, source in zip(source_ids, self.cohort.sources.values(), strict=True)]
        steps.append({
            "kind": "join", "source_id": None, "adapter_id": None, "input_representation": None,
            "output_representation": "feature_block_set", "fit_scope": "stateless", "requires_user_choice": False,
            "metadata": {"inputs": [f"src:{source_id}" for source_id in source_ids], "output": "port:X"},
        })
        return {"id": f"plan.{self.name}", "steps": steps, "output_representation": "feature_block_set", "issues": []}

    def source_layout(self, source_ids: list[str]) -> dict[str, Any]:
        return {"kind": "typed_source_blocks", "source_order": list(self.source_names), "source_ids": source_ids,
                "blocks": self.cohort.descriptors(), "alignment": "sample_id"}
