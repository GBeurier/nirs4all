"""Fail-closed public replay adapter for native Package V2/V3 Core containers.

This module only performs host-input adaptation.  Core owns container and
selected-closure validation (the declared owner, content type, profile and
operation), DAG-ML owns replay contracts and scheduling, and the Methods runtime
owns numerical execution.  The caller passes the one retained Core handle of its
public call (:class:`~nirs4all.pipeline.dagml.host_container.N4aSource`) or, for a
direct path call, Core opens the path itself.  No legacy runner or Python model
callback is part of this path.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from .identity import validate_data_id

_MAX_METHODS_LIBRARY_BYTES = 67_108_864
CANONICAL_N4A_V1 = "nirs4all.n4a.container.v1"


class CoreArchiveReplayError(RuntimeError):
    """A recognized Core archive cannot be replayed safely."""


class CoreArchiveDependencyError(CoreArchiveReplayError):
    """A required native Archive V2 component is absent or incompatible."""

    def __init__(self, dependency: str, message: str, *, mitigation: str) -> None:
        self.dependency = dependency
        self.mitigation = mitigation
        super().__init__(message)


@dataclass(frozen=True)
class CoreArchiveValidation:
    """Core-derived, byte-bound evidence cached by one strict consumer."""

    core: Any
    package: dict[str, Any]
    predictors: tuple[dict[str, Any], ...]
    methods_library_path: str
    methods_library_sha256: str


def core_input(archive_path: str | Path, source: Any = None) -> Any:
    """The Core reader input of one public call: the retained ``NativePackage``, else the path.

    ``source`` is the :class:`N4aSource` already opened by the caller; its retained Core
    ``NativePackage`` carries the selected proof, so every read reuses one verified closure.
    """

    if source is not None:
        return source.native_input()
    return str(Path(archive_path))


def predict_core_methods_archive_v2(
    archive_path: str | Path,
    data: Any,
    *,
    methods_library_path: str | Path | None,
    validated_archive: CoreArchiveValidation | None = None,
    source: Any = None,
    outcome_id: str = "outcome:nirs4all.core_archive_predict",
    run_id: str = "run:nirs4all.core_archive_predict",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replay one exact, explicitly identified raw cohort through Core V2.

    ``validated_archive`` is the immutable package-contract cache owned by a
    loaded :class:`Session`; it is bound to that Session's retained Core handle
    (``source``), whose reads Core verifies against the opened container, so a
    changed file is refused by Core rather than re-hashed here. Core reads the
    selected closure for every replay, and the Methods runtime keeps all native
    handles scoped to that call. It is not a general replay-result cache.
    """

    candidate = Path(archive_path)
    if validated_archive is None:
        validation = validate_core_methods_archive_v2(
            candidate,
            methods_library_path=methods_library_path,
            source=source,
        )
    else:
        validation = validated_archive
        if methods_library_path is not None:
            requested_path, requested_sha256 = _resolve_methods_library_identity(
                methods_library_path
            )
            if (
                requested_path != validation.methods_library_path
                or requested_sha256 != validation.methods_library_sha256
            ):
                raise CoreArchiveReplayError(
                    "Core Archive V2 Session is bound to a different libn4m identity"
                )

    from .methods_multimodal import is_methods_multimodal_package, predict_methods_multimodal_archive
    from .native_pls_phase_replay import is_native_pls_phase_package, predict_native_pls_phase_archive

    if is_methods_multimodal_package(validation.package):
        return predict_methods_multimodal_archive(candidate, data, methods_library_path=validation.methods_library_path,
                                                  outcome_id=outcome_id, run_id=run_id, source=source)

    if is_native_pls_phase_package(validation.package):
        try:
            return predict_native_pls_phase_archive(
                candidate, data, methods_library_path=validation.methods_library_path,
                outcome_id=outcome_id, run_id=run_id, source=source,
            )
        except Exception as error:
            raise CoreArchiveReplayError("Core/DAG-ML/Methods native PLS phase archive replay failed") from error

    X, sample_ids = _normalize_dataset(data)
    binding = _single_binding(validation.package)
    target_names = tuple(binding["target_names"])
    metadata = {
        "engine": "core-native",
        "archive_path": str(candidate),
        "archive_schema_version": 2,
        "sample_ids": list(sample_ids),
        "target_names": list(target_names),
        "native_predictor_descriptors": [
            dict(descriptor) for descriptor in validation.predictors
        ],
        "outcome_id": outcome_id,
        "run_id": run_id,
    }
    if len(validation.predictors) > 1:
        # The matrix call of Core takes one input. Each model of a stack declares its own, here with the same rows.
        from .native_archive_replay import predict_methods_archive_v2_raw

        return predict_methods_archive_v2_raw(
            candidate, X, sample_ids=list(sample_ids), methods_library_path=validation.methods_library_path,
            outcome_id=outcome_id, run_id=run_id, source=source,
        ), metadata
    predict = getattr(validation.core, "predict_methods_archive_v2_matrix", None)
    if not callable(predict):
        raise CoreArchiveDependencyError(
            "nirs4all-core",
            "installed nirs4all-core is too old for closed Archive V2 matrix prediction",
            mitigation="install the nirs4all-core version pinned by the release lock",
        )
    try:
        outcome = predict(
            core_input(candidate, source),
            list(sample_ids),
            X.tolist(),
            list(target_names),
            methods_library_path=validation.methods_library_path,
            methods_library_sha256=validation.methods_library_sha256,
            request_id="replay:nirs4all.core_archive_predict",
            outcome_id=outcome_id,
            run_id=run_id,
            warnings=(),
            diagnostics={"caller": "nirs4all.predict", "archive_schema_version": 2},
        )
    except Exception as error:
        raise CoreArchiveReplayError("Core/DAG-ML/Methods Archive V2 replay failed") from error
    values = _decode_prediction(outcome, sample_ids, target_names=target_names)
    return name_classes(values, next(iter(binding.get("class_labels", ())), None)), metadata


def validate_core_methods_archive_v2(
    archive_path: str | Path,
    *,
    methods_library_path: str | Path | None = None,
    source: Any = None,
) -> CoreArchiveValidation:
    """Validate one Package V2 container and derive its predictors from native bytes."""

    core = _load_core_bridge()
    read_package = getattr(core, "read_portable_predictor_package_v2", None)
    inspect_predictors = getattr(core, "inspect_methods_archive_v2_predictors", None)
    predict = getattr(core, "predict_methods_archive_v2_matrix", None)
    if (
        not callable(read_package)
        or not callable(inspect_predictors)
        or not callable(predict)
    ):
        raise CoreArchiveDependencyError(
            "nirs4all-core",
            "installed nirs4all-core is too old for native predictor inspection and closed Archive V2 prediction",
            mitigation="install the nirs4all-core version pinned by the release lock",
        )
    library_path, library_sha256 = _resolve_methods_library_identity(methods_library_path)
    try:
        package_bytes = read_package(core_input(archive_path, source))
    except Exception as error:
        raise CoreArchiveReplayError("nirs4all-core refused Archive V2 validation") from error
    package = _decode_package(package_bytes)
    from .methods_multimodal import PROFILE, is_methods_multimodal_package

    if is_methods_multimodal_package(package):
        from nirs4all.api.portable_archive import read_portable_predictor_archive_v2

        loaded = read_portable_predictor_archive_v2(archive_path, source=source)
        native_profile = PROFILE
        if any(record.get("artifact", {}).get("kind") == "methods_multimodal_classifier_pipeline"
               for record in loaded.to_dict()["execution_bundle"]["refit_artifacts"]):
            from .methods_classification import PROFILE as CLASSIFICATION_PROFILE

            native_profile = CLASSIFICATION_PROFILE
        return CoreArchiveValidation(core=core, package=loaded.to_dict(), predictors=({"native_profile": native_profile},),
                                     methods_library_path=library_path, methods_library_sha256=library_sha256)
    from .native_pls_phase_replay import is_native_pls_phase_package, read_native_pls_phase_archive

    if is_native_pls_phase_package(package):
        try:
            loaded, models = read_native_pls_phase_archive(archive_path, methods_library_path=library_path, source=source)
        except Exception as error:
            raise CoreArchiveReplayError("Core/DAG-ML/Methods refused native PLS phase archive inspection") from error
        return CoreArchiveValidation(
            core=core, package=loaded.to_dict(), predictors=tuple(models),
            methods_library_path=library_path, methods_library_sha256=library_sha256,
        )
    try:
        raw_predictors = inspect_predictors(
            core_input(archive_path, source),
            methods_library_path=library_path,
            methods_library_sha256=library_sha256,
        )
    except Exception as error:
        raise CoreArchiveReplayError(
            "Core/DAG-ML/Methods refused Archive V2 predictor inspection"
        ) from error
    predictors = _validate_native_predictor_evidence(package, raw_predictors)
    return CoreArchiveValidation(
        core=core,
        package=package,
        predictors=predictors,
        methods_library_path=library_path,
        methods_library_sha256=library_sha256,
    )


def _load_core_bridge() -> Any:
    try:
        return importlib.import_module("nirs4all_core")
    except ImportError as error:
        raise CoreArchiveDependencyError(
            "nirs4all-core",
            "Core Archive V2 replay requires a matching nirs4all-core native wheel",
            mitigation="install the nirs4all-core native wheel pinned by the release lock",
        ) from error


def _decode_package(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, bytes):
        raise CoreArchiveReplayError("Core Archive V2 reader returned non-byte package data")
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CoreArchiveReplayError("Core Archive V2 package is not UTF-8 JSON") from error
    if not isinstance(document, dict) or document.get("schema_version") != 2:
        raise CoreArchiveReplayError("Core Archive V2 does not contain a Package V2 object")
    return document


def _normalize_dataset(
    data: Any,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if not isinstance(data, Mapping) or "X" not in data or "sample_ids" not in data:
        raise TypeError(
            "Core Archive V2 predict requires data={'X': matrix, 'sample_ids': explicit_ids}"
        )
    unsupported = sorted(
        key for key in ("groups", "metadata") if data.get(key) is not None
    )
    if unsupported:
        raise ValueError(
            "Core Archive V2 closed matrix prediction does not accept cohort fields: "
            f"{unsupported}"
        )
    X = np.ascontiguousarray(np.asarray(data["X"], dtype=np.dtype("<f8")))
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Core Archive V2 predict requires a non-empty rank-2 X matrix")
    if not np.isfinite(X).all():
        raise ValueError("Core Archive V2 predict X must contain only finite values")
    raw_ids = data["sample_ids"]
    if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
        raise TypeError("Core Archive V2 predict sample_ids must be a sequence")
    if len(raw_ids) != X.shape[0]:
        raise ValueError("Core Archive V2 predict sample_ids must align with X rows")
    sample_ids = tuple(validate_data_id(str(value)) for value in raw_ids)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Core Archive V2 predict sample_ids must be unique")
    return X, sample_ids


def _validate_native_predictor_evidence(
    package: Mapping[str, Any],
    raw_predictors: Any,
) -> tuple[dict[str, Any], ...]:
    """Match Core-derived descriptors to the package and admit V1 topology."""

    if not isinstance(raw_predictors, list) or not raw_predictors or not all(
        isinstance(descriptor, dict) for descriptor in raw_predictors
    ):
        raise CoreArchiveReplayError(
            "Core Archive V2 inspection returned an invalid predictor descriptor list"
        )
    predictors = tuple(dict(descriptor) for descriptor in raw_predictors)
    bundle = _object(package, "execution_bundle")
    records = bundle.get("refit_artifacts")
    if not isinstance(records, list):
        raise CoreArchiveReplayError("Package V2 lacks refit_artifacts")
    native_records: list[dict[str, Any]] = []
    embedded: list[dict[str, Any] | None] = []
    for record in records:
        if not isinstance(record, dict):
            raise CoreArchiveReplayError("Package V2 refit artifact is not an object")
        artifact = record.get("artifact")
        if not isinstance(artifact, dict):
            raise CoreArchiveReplayError("Package V2 refit artifact lacks artifact metadata")
        if artifact.get("kind") != "n4m_model":
            continue
        native_records.append(record)
        descriptor = artifact.get("native_predictor_descriptor")
        if descriptor is not None and not isinstance(descriptor, dict):
            raise CoreArchiveReplayError(
                "Package V2 native predictor descriptor is not an object"
            )
        embedded.append(descriptor)

    if len(native_records) != len(predictors):
        raise CoreArchiveReplayError(
            "Core-derived predictors do not exactly cover Package V2 refit artifacts"
        )
    present = [descriptor is not None for descriptor in embedded]
    if any(present) and not all(present):
        raise CoreArchiveReplayError(
            "Package V2 mixes present and historical absent native predictor descriptors"
        )
    if all(present):
        expected = Counter(_canonical_json(descriptor) for descriptor in embedded)
        observed = Counter(_canonical_json(descriptor) for descriptor in predictors)
        if expected != observed:
            raise CoreArchiveReplayError(
                "Package V2 native predictor descriptors do not match Core-derived bytes"
            )

    binding = _single_binding(package)
    final_records = [record for record in native_records if record.get("node_id") == binding.get("node_id")]
    if len(final_records) != 1:
        raise CoreArchiveReplayError(
            "Package V2 output binding must select exactly one native predictor"
        )
    final_record = final_records[0]
    final_index = native_records.index(final_record)
    final_descriptor = predictors[final_index]
    final_owner = final_descriptor.get("owner_controller")
    target_names = binding["target_names"]
    dimensions = final_descriptor.get("dimensions")
    if not isinstance(dimensions, dict) or dimensions.get("n_targets") != len(target_names):
        raise CoreArchiveReplayError(
            "Package V2 final native predictor dimensions do not match output targets"
        )

    owners = [descriptor.get("owner_controller") for descriptor in predictors]
    prediction_inputs = final_record.get("prediction_requirement_keys", [])
    data_inputs = final_record.get("data_requirement_keys", [])
    if not isinstance(prediction_inputs, list) or not isinstance(data_inputs, list):
        raise CoreArchiveReplayError(
            "Package V2 final native predictor requirements are invalid"
        )
    if final_owner == "controller:methods.pls":
        if len(predictors) != 1 or prediction_inputs:
            raise CoreArchiveReplayError(
                "strict Archive V2 prediction accepts only one raw Methods PLS predictor"
            )
    elif final_owner == "controller:methods.ridge":
        if (
            len(predictors) < 2
            or final_index != len(predictors) - 1
            or any(owner != "controller:methods.pls" for owner in owners[:-1])
            or not prediction_inputs
        ):
            raise CoreArchiveReplayError(
                "strict Archive V2 prediction accepts Ridge only as the final stacking predictor"
            )
    else:
        raise CoreArchiveReplayError(
            "strict Archive V2 prediction supports raw PLS or final stacking Ridge only"
        )
    return predictors


def _single_binding(package: Mapping[str, Any]) -> dict[str, Any]:
    raw = package.get("output_bindings")
    if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], dict):
        raise CoreArchiveReplayError("Package V2 replay requires exactly one output binding")
    binding = raw[0]
    if not isinstance(binding.get("binding_id"), str) or not binding["binding_id"]:
        raise CoreArchiveReplayError("Package V2 output binding lacks binding_id")
    targets = binding.get("target_names")
    if (
        not isinstance(targets, list)
        or not targets
        or not all(isinstance(item, str) and item.strip() for item in targets)
        or len(set(targets)) != len(targets)
    ):
        raise CoreArchiveReplayError("Package V2 output binding lacks target_names")
    return binding


def _object(container: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = container.get(name)
    if not isinstance(value, dict):
        raise CoreArchiveReplayError(f"Package V2 lacks object `{name}`")
    return value


def _resolve_methods_library_path(path: str | Path | None) -> str:
    if path is not None:
        return str(Path(path))
    try:
        n4m = importlib.import_module("n4m")
    except ImportError as error:
        raise CoreArchiveDependencyError(
            "nirs4all-methods",
            "Core Archive V2 replay requires nirs4all-methods or an explicit methods_library_path",
            mitigation="install the nirs4all-methods wheel pinned by the release lock or pass methods_library_path",
        ) from error
    resolver = getattr(n4m, "library_path", None)
    if not callable(resolver):
        raise CoreArchiveDependencyError(
            "nirs4all-methods",
            "installed nirs4all-methods does not expose library_path()",
            mitigation="install the nirs4all-methods wheel pinned by the release lock",
        )
    value = resolver()
    if not isinstance(value, (str, Path)):
        raise CoreArchiveDependencyError(
            "nirs4all-methods",
            "nirs4all-methods returned an invalid library path",
            mitigation="install the nirs4all-methods wheel pinned by the release lock",
        )
    return str(value)


def _resolve_methods_library_identity(
    path: str | Path | None,
) -> tuple[str, str]:
    """Resolve and hash the exact libn4m bytes attested again by Core."""

    candidate = Path(_resolve_methods_library_path(path))
    try:
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file() or resolved.stat().st_size > _MAX_METHODS_LIBRARY_BYTES:
            raise OSError("libn4m is not a bounded regular file")
        digest = hashlib.sha256()
        with resolved.open("rb") as library:
            for chunk in iter(lambda: library.read(1_048_576), b""):
                digest.update(chunk)
    except OSError as error:
        raise CoreArchiveDependencyError(
            "nirs4all-methods",
            "Core Archive V2 replay cannot attest the selected libn4m file",
            mitigation="install the nirs4all-methods wheel pinned by the release lock or pass its canonical library path",
        ) from error
    return str(resolved), digest.hexdigest()


def _decode_prediction(
    outcome: Any,
    sample_ids: tuple[str, ...],
    *,
    target_names: tuple[str, ...],
) -> np.ndarray:
    if not isinstance(outcome, dict):
        raise CoreArchiveReplayError("Core Archive V2 replay returned a non-object outcome")
    outputs = outcome.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict):
        raise CoreArchiveReplayError("Core Archive V2 replay requires exactly one output")
    blocks = outputs[0].get("predictions")
    if not isinstance(blocks, list) or len(blocks) != 1 or not isinstance(blocks[0], dict):
        raise CoreArchiveReplayError("Core Archive V2 replay requires exactly one prediction block")
    block = blocks[0]
    if block.get("sample_ids") != list(sample_ids):
        raise CoreArchiveReplayError("Core Archive V2 prediction identities do not match the request")
    values = np.asarray(block.get("values"), dtype=float)
    if (
        values.ndim != 2
        or values.shape != (len(sample_ids), len(target_names))
        or not np.isfinite(values).all()
    ):
        raise CoreArchiveReplayError("Core Archive V2 predictions are not a finite aligned matrix")
    return cast(np.ndarray, values)


def name_classes(values: Any, names: Sequence[str] | None) -> np.ndarray:
    """Give the class names of a model that learned text classes. Without names, the numbers are the classes."""
    return np.asarray(names)[np.asarray(values).astype(int)] if names else np.asarray(values)


def replayed_probabilities(outcome: dict[str, Any], sample_ids: Sequence[str]) -> tuple[np.ndarray, list[Any]] | None:
    """Class probabilities of a native replay in ``sample_ids`` order, with the class of each column."""
    blocks = outcome.get("classification_probabilities")
    if not blocks:
        return None
    (block,) = blocks
    row = {sample_id: index for index, sample_id in enumerate(block["sample_ids"])}
    values = np.asarray(block["values"], dtype=float)[[row[sample_id] for sample_id in sample_ids]]
    return values, name_classes([int(label) for label in block["class_labels"]], outcome.get("class_labels")).tolist()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


__all__ = [
    "CANONICAL_N4A_V1",
    "CoreArchiveDependencyError",
    "CoreArchiveReplayError",
    "CoreArchiveValidation",
    "core_input",
    "predict_core_methods_archive_v2",
    "name_classes",
    "replayed_probabilities",
    "validate_core_methods_archive_v2",
]
