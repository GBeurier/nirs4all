"""Keep target-missing samples out of training and scoring only.

A sample whose selected target is missing stays in the dataset: loading,
preview and analysis keep it unless the user asked ``remove_sample``. A DAG-ML
training run excludes it ONLY from fitting and scoring, as DAG-ML 0.3.44
specifies for ``FoldSet.target_missing_sample_ids``. Exclusion is the only
training behavior: DAG-ML refuses non-finite scoring targets in host results
and dag-ml-data refuses them in provider target tables, so no model can be
trained or scored on a missing target. During a run:

* the host moves it out of the train/test partitions of its working dataset
  for the duration of the run, so no fold, CV relation, held-out test cohort
  or provider target table ever contains it (the splitter partitions only the
  target-observed samples);
* every fold set of the run declares it in ``target_missing_sample_ids``;
* the captured refit model then predicts it through a native ``inference``
  cohort, published as a ``prediction`` row without targets or scores.

The selected targets are the target columns of the dataset being trained: a
sample is target-missing when any of them is missing, because one estimator
fits them together. Training a single target of a sparse multi-target dataset
loads that target alone, so only the samples missing it are excluded.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

PREDICTION_PARTITION = "prediction"
"""Partition label of prediction-only rows, as ``save_workspace_predict_result`` writes them."""

_ISOLATION_PARTITION = "predict"


@dataclass(frozen=True)
class TargetMissingSamples:
    """Sample ints whose selected target is missing, by original partition."""

    train: tuple[int, ...]
    test: tuple[int, ...]

    @property
    def samples(self) -> tuple[int, ...]:
        """Every target-missing sample int in storage order."""
        return tuple(sorted((*self.train, *self.test)))

    def to_metadata(self) -> dict[str, Any]:
        """JSON record of the exclusion for result provenance."""
        return {
            "policy": "excluded_from_training_and_scoring",
            "train_sample_indices": list(self.train),
            "test_sample_indices": list(self.test),
            "count": len(self.train) + len(self.test),
        }


def missing_target_rows(values: Any) -> np.ndarray:
    """Boolean mask of the rows where at least one target value is missing."""
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    rows = array.reshape(len(array), -1)
    return np.asarray(pd.isna(rows).any(axis=1), dtype=bool)


def find_target_missing(spectro: Any) -> TargetMissingSamples | None:
    """Return the train/test samples with a missing selected target, or ``None``.

    Multimodal IO cohorts carry their own authoritative ``target_mask`` and are
    left to that contract.
    """
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    from .envelope import num_targets

    if isinstance(spectro, MultimodalSpectroDataset) or num_targets(spectro) == 0:
        return None
    found: dict[str, tuple[int, ...]] = {}
    for partition in ("train", "test"):
        selector = {"partition": partition}
        samples = spectro._indexer.x_indices(selector, include_augmented=False, include_excluded=True)
        values = np.asarray(spectro.y(selector, include_augmented=False, include_excluded=True))
        if len(samples) and not len(values) and partition == "train":
            raise ValueError(
                f"The train partition has {len(samples)} samples and no target rows. Row i of the targets belongs to sample i: "
                "add the training samples first. Only the test partition can have no targets at all."
            )
        # A test partition without any target row, such as a file of new samples, is predicted and not scored.
        mask = missing_target_rows(values) if len(values) else np.ones(len(samples), dtype=bool)
        found[partition] = tuple(int(sample) for sample in np.asarray(samples)[mask])
    if not found["train"] and not found["test"]:
        return None
    if len(found["train"]) == len(spectro._indexer.x_indices({"partition": "train"}, include_augmented=False, include_excluded=True)):
        raise ValueError("every training sample has a missing target; at least one observed target is required to train")
    return TargetMissingSamples(train=found["train"], test=found["test"])


def warn_about_missing_targets(spectro: Any, missing: TargetMissingSamples) -> None:
    """Warn with the number of rows without a target. For a test partition without any target, the end of the run says it."""
    counts = [f"{len(missing.train)} training"] if missing.train else []
    if missing.test and len(missing.test) < _test_size(spectro):
        counts.append(f"{len(missing.test)} test")
    if counts:
        warnings.warn(
            f"Rows without a target: {' and '.join(counts)}. They take no part in the fits and scores. "
            "In a file, an empty cell and words such as NA, None or null are read as no target.",
            UserWarning, stacklevel=2,
        )


def _test_size(spectro: Any) -> int:
    return len(spectro._indexer.x_indices({"partition": "test"}, include_augmented=False, include_excluded=True))


@contextmanager
def isolate_target_missing(spectro: Any, missing: TargetMissingSamples | None) -> Iterator[None]:
    """Hold target-missing samples outside train/test while a run executes.

    The working dataset keeps every sample, so wire identities do not change.
    The samples' original partitions and the identity declaration are
    restored on exit, whatever the outcome of the run.
    """
    if missing is None:
        yield
        return
    spectro._indexer.update_by_indices(list(missing.samples), {"partition": _ISOLATION_PARTITION})
    spectro._dagml_target_missing = missing.samples
    try:
        yield
    finally:
        del spectro._dagml_target_missing
        for partition, samples in (("train", missing.train), ("test", missing.test)):
            if samples:
                spectro._indexer.update_by_indices(list(samples), {"partition": partition})


def _projection_identity(source: dict[str, Any]) -> dict[str, Any]:
    """Join the source row's native projection identity, without its score evidence.

    Workspace chains and target-domain protocol checks group rows by this
    identity; a prediction-only row carries no scores or score provenance.
    """
    projection = (source.get("result_metadata") or {}).get("dagml_projection")
    if not isinstance(projection, dict):
        return {}
    identity = {key: value for key, value in projection.items() if key not in {"score_provenance", "target_domains", "unavailable_partitions"}}
    for role in ("train", "test"):
        link = projection.get("score_provenance", {}).get(role)
        if link and link["partition"] in ("final", "test") and link["fold_id"] is None:
            identity.update(producer_node=link["producer_node"], producer_port=link.get("producer_port"))
            break
    else:
        # A stack has no training score. Without a test set, its folds name the output.
        link = projection.get("score_provenance", {}).get("val")
        if link:
            identity.update(producer_node=link["producer_node"], producer_port=link.get("producer_port"))
    return {"dagml_projection": {**identity, "role": "refit", "score_provenance": {}, "unavailable_partitions": ["train", "val", "test"]}}


def _archive_predictions(archive: Path, spectro: Any) -> list[tuple[dict[str, Any] | None, Any]]:
    """Replay every output of an exported archive: one, or each independent named output."""
    from .general_archive import load_general_archive, predict_general_archive

    loaded = load_general_archive(archive)
    topology = loaded["manifest"].get("dagml_independent_output_topology")
    outputs = (topology.get("ranked_outputs") or topology.get("outputs")) if isinstance(topology, dict) else None
    items: list[dict[str, Any] | None] = list(outputs) if isinstance(outputs, list) else [None]
    return [
        (item, predict_general_archive(
            archive, spectro, expected_archive_fingerprint=loaded["archive_fingerprint"], loaded_archive=loaded,
            output=None if item is None else item["output_binding_id"],
        ))
        for item in items
    ]


def attach_target_missing_predictions(result: Any, spectro: Any, missing: TargetMissingSamples) -> None:
    """Record the exclusion and predict the excluded samples with the refit model.

    ``spectro`` is the dataset as it was before the run: execution may add
    rows (augmentation) that are not prediction inputs.

    The run's exported refit model (single estimator, native aggregate such as
    a stack, or each independent per-source output) is replayed through a
    native PREDICT-only ``inference`` cohort, exactly as ``nirs4all.predict``
    replays an archive. Exporting persists nothing in the caller's workspace
    and leaves the result's export state unchanged. A run without an
    exportable refit model (``refit=False``, or a topology whose export is
    refused) records the exclusion and the reason, without predictions.
    """
    from nirs4all.core.logging import get_logger

    from .identity import mint_identity
    from .rt import RtError

    record: dict[str, Any] = {**missing.to_metadata(), "predicted": False}
    for metadata in result.per_dataset.values():
        metadata["target_missing"] = record
    predictions: list[tuple[dict[str, Any] | None, Any]] = []
    if not result._dagml_refit_artifacts:
        record["unpredicted_reason"] = "the run has no refit model"
    else:
        export_state = (result._dagml_results_dir, result._dagml_export_directory)
        try:
            with TemporaryDirectory(prefix="n4a-target-missing-") as directory:
                predictions = _archive_predictions(result.export(Path(directory) / "refit.n4a"), spectro)
        except (RtError, NotImplementedError) as exc:
            record["unpredicted_reason"] = f"the refit model cannot be exported: {exc}"
        finally:
            export_directory = result._dagml_export_directory
            if export_directory is not None and export_directory is not export_state[1]:
                export_directory.cleanup()
            result._dagml_results_dir, result._dagml_export_directory = export_state
    if "unpredicted_reason" in record:
        get_logger(__name__).warning(
            "%d target-missing sample(s) were excluded from training and scoring and are not predicted: %s",
            record["count"], record["unpredicted_reason"],
        )
        return
    record["predicted"] = True
    if missing.test and len(missing.test) == _test_size(spectro):
        warnings.warn(
            f"The test partition has no targets: predictions without a score. Read them for its {len(missing.test)} samples with "
            f"`result.predictions.filter_predictions(partition={PREDICTION_PARTITION!r})`.",
            UserWarning, stacklevel=2,
        )
    identity = mint_identity(spectro)
    row_of = {sample.sample_int: row for row, sample in enumerate(identity.identities)}
    samples = list(missing.samples)
    sample_ids = [identity.to_wire(sample) for sample in samples]
    finals = result.predictions.filter_predictions(fold_id="final", load_arrays=False)
    for item, prediction in predictions:
        # Label each row with its refit entry (the output's source branch for
        # independent outputs), or the CV winner for compositions (e.g.
        # stacking) that project no refit rows.
        branch = None if item is None else item.get("source_id")
        source = next((row for row in finals if branch is not None and row.get("branch_name") == branch), None) or result.final or result.best
        domain = prediction.metadata.get("target_domain")
        probabilities = None
        if domain is not None:
            # Use the verified DAG block before replay decodes its class IDs.
            blocks = [
                block
                for node in prediction.metadata["node_results"]
                for block in node["predictions"]
                if block["prediction_id"] == prediction.metadata["native_prediction_id"]
            ]
            if len(blocks) != 1:
                raise ValueError("Target-free learned-bin inference requires one native prediction block")
            block = blocks[0]
            replay_ids = block["sample_ids"]
            positions = {sample_id: index for index, sample_id in enumerate(replay_ids)}
            codes = np.asarray(block["values"])
            if (
                len(positions) != len(replay_ids)
                or not set(sample_ids).issubset(positions)
                or codes.shape != (len(replay_ids), 1)
                or not np.isin(codes, domain["class_labels"]).all()
            ):
                raise ValueError("Target-free learned-bin inference disagrees with its sample identities or fitted class IDs")
            values = codes[[positions[sample_id] for sample_id in sample_ids], 0].astype(np.int64)
        else:
            values = np.asarray(prediction.y_pred)[[row_of[sample] for sample in samples]]
            if "classif" in str(source.get("task_type", "")):
                from .prediction_targets import prediction_probabilities

                # Ordinary classification replay returns the original labels.
                values = np.asarray(spectro._targets.transform_predictions(values, "raw", "numeric"), dtype=float)
                values = values.ravel() if values.ndim == 2 and values.shape[1] == 1 else values
                distribution = prediction_probabilities(prediction)
                if distribution is not None:
                    positions = {key: index for index, key in enumerate(prediction.sample_ids)}
                    columns = np.argsort(distribution["class_ids"])
                    probabilities = np.asarray(distribution["values"])[[positions[key] for key in sample_ids]][:, columns]
        result.predictions.add_prediction(
            dataset_name=spectro.name,
            config_name=source.get("config_name", ""),
            model_name=source.get("model_name", ""),
            model_classname=source.get("model_classname", ""),
            fold_id="final",
            partition=PREDICTION_PARTITION,
            sample_indices=samples,
            metadata={"physical_sample_id": sample_ids},
            y_pred=values,
            y_proba=probabilities,
            metric=source.get("metric", ""),
            task_type=source.get("task_type", "regression"),
            n_samples=len(samples),
            branch_name=branch,
            refit_context="standalone",
            result_metadata={**_projection_identity(source), "target_missing_prediction": {
                "schema": "nirs4all.target-missing-prediction.v1",
                "phase": prediction.metadata["phase"],
                "predict_cohort_role": prediction.metadata["predict_cohort"]["role"],
                "archive_fingerprint": prediction.metadata["archive_fingerprint"],
                "output_binding_id": None if item is None else item["output_binding_id"],
                "train_sample_indices": list(missing.train),
                "test_sample_indices": list(missing.test),
                **({"target_domain": domain} if domain is not None else {}),
            }},
        )
