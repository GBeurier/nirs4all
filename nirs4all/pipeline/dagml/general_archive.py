"""Trusted Python model archive replay through an explicit DAG PREDICT phase.

These host artifacts are not portable Core archives. Their digest protects
against corruption, not a malicious producer: joblib can execute Python code.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .host_container import HostContainer, N4aSource, load_host_joblib, open_n4a_source
from .rt import ModelFileNotFoundError

if TYPE_CHECKING:
    import numpy as np

    from nirs4all.api.result import PredictResult

_GENERATED_VIEW_MEMBER = "dagml_generated_view_manifest.json"


def _validate_generated_archive_before_model(archive: HostContainer, manifest: dict[str, Any]) -> None:
    """Verify generated training provenance and predict-only scope before joblib."""
    ref = manifest.get("dagml_generated_view_manifest_ref")
    contract = manifest.get("dagml_generated_model_replay")
    if ref is None and contract is None:
        if _GENERATED_VIEW_MEMBER in archive.namelist():
            raise ValueError("general archive has an undeclared generated-view manifest")
        return
    host = manifest.get("multimodal_host")
    if (not isinstance(ref, dict) or set(ref) != {"path", "sha256", "fingerprint"}
            or ref.get("path") != _GENERATED_VIEW_MEMBER
            or not isinstance(contract, dict)
            or set(contract) != {"schema_version", "mode", "source_order", "input_schema", "input_schema_sha256", "view_manifest_fingerprint", "artifact_id"}
            or contract.get("schema_version") != 1 or contract.get("mode") != "explicit_cohort_predict_only"
            or contract.get("view_manifest_fingerprint") != ref.get("fingerprint")
            or not isinstance(contract.get("source_order"), list)
            or not all(isinstance(name, str) and name for name in contract["source_order"])
            or len(contract["source_order"]) != len(set(contract["source_order"]))
            or not isinstance(contract.get("input_schema"), dict)
            or set(contract["source_order"]) != set(contract["input_schema"])
            or not isinstance(contract.get("artifact_id"), str) or not contract["artifact_id"]
            or not isinstance(host, dict) or host.get("input_schema") != contract["input_schema"]
            or "train_pipeline.json" in archive.namelist()):
        raise ValueError("general archive has an invalid generated-model prediction contract")
    if _GENERATED_VIEW_MEMBER not in archive.namelist():
        raise ValueError("general archive generated-view manifest is missing")
    from .multimodal_contracts import generated_input_schema_sha256

    try:
        if contract["input_schema_sha256"] != generated_input_schema_sha256(contract["input_schema"]):
            raise ValueError("general archive generated input schema fingerprint mismatch")
    except (TypeError, ValueError) as exc:
        raise ValueError("general archive generated input schema fingerprint mismatch") from exc
    if archive.digest(_GENERATED_VIEW_MEMBER).removeprefix("sha256:") != ref["sha256"]:
        raise ValueError("general archive generated-view manifest byte fingerprint mismatch")
    from .native_results import _validate_generated_view_manifest_bytes

    if _validate_generated_view_manifest_bytes(archive.read(_GENERATED_VIEW_MEMBER)) != ref["fingerprint"]:
        raise ValueError("general archive generated-view manifest TCV1 fingerprint mismatch")


class _NamedOutputAdapter:
    """Expose one explicitly selected archive output to the DAG PREDICT phase."""

    def __init__(self, model: Any, output: str) -> None:
        self.model = model
        self.output = output

    def predict(self, X: Any) -> Any:
        from nirs4all.api.result import _DagmlRankedIndependentSourceModels

        if isinstance(self.model, _DagmlRankedIndependentSourceModels):
            return self.model.predict_numeric_output(self.output, X)
        return self.model.predict_output(self.output, X)


def general_archive_manifest(path: str | Path, *, source: N4aSource | None = None) -> dict[str, Any] | None:
    """Read host provenance from one source without deserializing operators."""
    archive_path = Path(path)
    with open_n4a_source(archive_path) if source is None else nullcontext(source) as opened:
        if opened.path.resolve() != archive_path.resolve():
            raise ValueError("general archive source does not match its path")
        if opened.kind != "host":
            return None
        manifest = opened.require_host().bundle_manifest
        return manifest if manifest is not None and manifest.get("source_type") == "dagml_native" else None


def load_general_archive(
    path: str | Path, *, expected_archive_fingerprint: str | None = None, source: N4aSource | None = None,
) -> dict[str, Any]:
    """Verify one trusted host model; borrow a supplied source, otherwise close our open."""
    return _read_general_archive(path, expected_archive_fingerprint=expected_archive_fingerprint, source=source)


def _read_general_archive(
    path: str | Path, *, expected_archive_fingerprint: str | None, source: N4aSource | None = None, live_model: Any = None,
) -> dict[str, Any]:
    """Bind the verified archive to a model loaded now or retained by its publisher."""
    archive_path = Path(path)
    with open_n4a_source(archive_path) if source is None else nullcontext(source) as opened:
        if opened.path.resolve() != archive_path.resolve():
            raise ValueError("general archive source does not match its path")
        if opened.kind != "host":
            if not archive_path.exists():
                raise ModelFileNotFoundError("replay", path)
            raise ValueError("general archive requires a current host container; re-export it with the current nirs4all")
        container = opened.require_host()
        archive_fingerprint = container.sha256
        if expected_archive_fingerprint is not None and archive_fingerprint != expected_archive_fingerprint:
            raise ValueError("general Session source archive changed after loading")
        model, manifest, member, fingerprint, expected, initial_package = _load_verified_archive(container, live_model=live_model)
    if not callable(getattr(model, "predict", None)):
        raise ValueError("general archive model is not predict-capable")
    from .ranked_refit import SHAPE, RankedRefits, selected_model

    if isinstance(model, RankedRefits) != (manifest.get("dagml_native_export_shape") == SHAPE):
        raise ValueError("Ranked REFIT model and archive shape disagree")
    if isinstance(model, RankedRefits):
        selected_model(model, manifest, None)
    from .multimodal_contracts import (
        validate_late_partial_archive_contract,
        validate_named_archive_contract,
        validate_stacking_archive_contract,
    )

    named_artifact = validate_named_archive_contract(manifest, model)
    validate_stacking_archive_contract(manifest, model)
    late_contract = validate_late_partial_archive_contract(manifest, model)
    from nirs4all.api.result import _DagmlExportedModel

    from .torch_topology_replay import CapturedTorchTopology

    captured_topology = model.estimator if isinstance(model, _DagmlExportedModel) else model
    if isinstance(captured_topology, CapturedTorchTopology):
        captured_topology.validate()

    if "dagml_generated_model_replay" in manifest:
        from nirs4all.api.result import _DagmlExportedModel

        from .multimodal_contracts import generated_prediction_contract

        captured = model.estimator if isinstance(model, _DagmlExportedModel) else model
        expected_contract = dict(manifest["dagml_generated_model_replay"])
        expected_contract.pop("view_manifest_fingerprint")
        expected_contract.pop("artifact_id")
        if generated_prediction_contract(captured) != expected_contract:
            raise ValueError("general archive model disagrees with its generated prediction contract")
    artifact = {"artifact_id": member, "estimator": model, "y_transform": None, "content_fingerprint": fingerprint}
    if named_artifact is not None:
        artifact.update(named_artifact)
        artifact["serialization_fingerprint"] = fingerprint
    if late_contract is not None:
        from .tuning_contracts import tcv1_sha256

        artifact["late_partial_refit_contract"] = late_contract
        artifact["late_partial_refit_fingerprint"] = tcv1_sha256(late_contract)
        artifact["serialization_fingerprint"] = fingerprint
        artifact["content_fingerprint"] = artifact["late_partial_refit_fingerprint"]
    return {
        "artifact": artifact,
        "manifest": manifest, "archive_fingerprint": archive_fingerprint,
        "initial_full_refit_package": initial_package,
        "artifact_integrity_verified": expected is not None,
        "pipeline": [{"model": model}],
        "model_name": archive_path.stem, "source_path": archive_path.resolve(),
    }


def initial_refit_package(archive: HostContainer, manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Verify a no-split source package and bind every output before model hydration."""
    names = archive.namelist()
    package_ref = manifest.get("dagml_initial_full_refit_package_ref")
    if package_ref is not None:
        if not isinstance(package_ref, dict) or package_ref.get("path") != "dagml_initial_full_refit_package.json":
            raise ValueError("general archive has an invalid initial full-refit package reference")
        package_member = package_ref["path"]
        if package_member not in names:
            raise ValueError("general archive initial full-refit package is missing")
        if archive.digest(package_member).removeprefix("sha256:") != package_ref.get("sha256"):
            raise ValueError("general archive initial full-refit package fingerprint mismatch")
        initial_package = archive.read_json(package_member)
        if not isinstance(initial_package, dict):
            raise ValueError("general archive initial full-refit package must be an object")
        from dag_ml import DagMlError, InitialFullRefitPackage

        try:
            InitialFullRefitPackage(initial_package)
        except DagMlError as exc:
            raise ValueError(f"general archive initial full-refit package is invalid: {exc}") from exc
    else:
        if "dagml_initial_full_refit_package.json" in names:
            raise ValueError("general archive has an undeclared initial full-refit package")
        return None

    topology = manifest.get("dagml_independent_output_topology")
    if (manifest.get("dagml_native_export_shape") != "independent_by_source_multi"
            or "dagml_source_training_capture_ref" in manifest or "dagml_source_training_capture.json" in names
            or not isinstance(topology, dict) or topology.get("schema_id") != "dag-ml.host_independent_outputs.v1"
            or topology.get("kind") != "independent_by_source" or topology.get("input_relation") != "aligned_rows"
            or "ranked_outputs" in topology):
        raise ValueError("archive has an invalid initial full-refit topology")
    entries = topology.get("outputs")
    outputs = {item["node_id"]: item["output_id"] for item in initial_package["outputs"]}
    artifacts = {item["record"]["node_id"]: item["record"]["artifact"]["id"] for item in initial_package["artifacts"]}
    nodes = initial_package["effective_plan"]["graph_plan"]["graph"]["nodes"]
    sources = {node["id"]: node.get("metadata", {}).get("source_index") for node in nodes}
    if (not isinstance(entries, list) or len(entries) < 2 or len(entries) != manifest.get("dagml_artifact_count")
            or len(outputs) != len(initial_package["outputs"]) or len(artifacts) != len(initial_package["artifacts"])
            or len(entries) != len(outputs) or outputs.keys() != artifacts.keys()):
        raise ValueError("archive initial full-refit package requires one output per source")
    source_ids: set[str] = set()
    for index, item in enumerate(entries):
        node = item.get("producer_node") if isinstance(item, dict) else None
        source_id = item.get("source_id") if isinstance(item, dict) else None
        if (not isinstance(node, str) or node not in outputs or type(sources.get(node)) is not int or sources[node] != index
                or not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids
                or type(item.get("source_index")) is not int or item["source_index"] != index
                or item.get("output_binding_id") != f"output:source_{index}"
                or item.get("dagml_output_id") != outputs[node] or item.get("dagml_artifact_id") != artifacts[node]):
            raise ValueError("archive independent outputs disagree with its initial full-refit package")
        source_ids.add(source_id)
    return initial_package


def _load_verified_archive(
    archive: HostContainer, *, live_model: Any = None,
) -> tuple[Any, dict[str, Any], str, str, str | None, dict[str, Any] | None]:
    from .host_artifacts import hydrate_host_artifacts, verify_host_artifacts

    with tempfile.TemporaryDirectory(prefix="nirs4all_archive_model_") as model_dir:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("general archive contains duplicate member names")
        manifest = archive.bundle_manifest
        if not isinstance(manifest, dict) or manifest.get("source_type") != "dagml_native":
            raise ValueError("archive is not a captured DAG host-model archive")
        from .ranked_refit import SHAPE, ranked_outputs

        if manifest.get("dagml_native_export_shape") == SHAPE or "dagml_ranked_refits" in manifest:
            ranked_outputs(manifest)
        initial_package = initial_refit_package(archive, manifest)
        from .multimodal_contracts import late_partial_archive_contract, named_archive_artifact, validate_dependencies

        named_origin = named_archive_artifact(manifest)
        late_contract = late_partial_archive_contract(manifest)
        validate_dependencies(manifest)
        source_capture = None
        if "dagml_source_training_capture_ref" in manifest or "dagml_source_training_capture.json" in archive.namelist():
            from .attested_by_source import validate_source_archive_before_model

            source_capture = validate_source_archive_before_model(archive, manifest)
        _validate_generated_archive_before_model(archive, manifest)
        members = [name for name in names if name.startswith("artifacts/") and not name.endswith("/")]
        if len(members) != 1 or not members[0].endswith(".joblib"):
            raise ValueError("general archive requires exactly one captured host-model payload")
        member = members[0]
        fingerprint = archive.digest(member)
        expected = manifest.get("artifact_integrity", {}).get(member)
        if (named_origin is not None or late_contract is not None) and expected is None:
            raise ValueError("attested REFIT archive requires its serialized artifact digest before model load")
        if expected is not None and expected != fingerprint:
            raise ValueError("general archive artifact content fingerprint mismatch; refusing to deserialize")
        if "artifact_integrity" in manifest and expected is None:
            raise ValueError("general archive integrity manifest omits its model artifact")
        if expected is None:
            warnings.warn("This older DAG host archive has no recorded artifact digest. Load only from a trusted producer; integrity provenance is unavailable.", UserWarning, stacklevel=2)
        sidecar_refs = manifest.get("host_artifacts")
        if sidecar_refs is not None and (
            not isinstance(sidecar_refs, list)
            or any(not isinstance(directory, dict) or not isinstance(directory.get("files"), list)
                   or any(not isinstance(file_ref, dict) or not isinstance(file_ref.get("uri"), str)
                          for file_ref in directory["files"])
                   for directory in sidecar_refs)
        ):
            raise ValueError("general archive has an invalid host sidecar manifest")
        declared = {file_ref["uri"] for directory in sidecar_refs or [] for file_ref in directory["files"]}
        actual_sidecars = {name for name in names if name.startswith("host_artifacts/") and not name.endswith("/")}
        if actual_sidecars != declared:
            raise ValueError("general archive sidecar manifest does not match container members")
        for directory in sidecar_refs or []:
            for file_ref in directory["files"]:
                uri = file_ref["uri"]
                if archive.size(uri) != file_ref.get("size_bytes") or archive.digest(uri) != file_ref.get("content_fingerprint"):
                    raise ValueError(f"host sidecar integrity mismatch: {uri}")
        if live_model is not None:
            if expected is None or declared:
                raise ValueError("Live workspace replay requires a self-contained fingerprinted model")
            if source_capture is not None:
                from nirs4all.api.result import _DagmlRankedIndependentSourceModels

                if not isinstance(live_model, _DagmlRankedIndependentSourceModels) or live_model._live_members is None:
                    raise ValueError("Live workspace replay requires retained independent outputs")
                live_model.validate_source_capture(source_capture, manifest["dagml_source_training_capture_ref"]["sha256"])
            return live_model, manifest, member, fingerprint, expected, initial_package
        # AutoGluon may lazily read its directory after load; keep the verified
        # extracted files for the lifetime of the returned estimator.
        sidecar_owner = tempfile.TemporaryDirectory(prefix="nirs4all_archive_sidecars_")
        sidecar_root = Path(sidecar_owner.name)
        try:
            for uri in declared:
                from .host_artifacts import _safe_uri

                target = sidecar_root / _safe_uri(uri)
                archive.extract(uri, target)
            directories = verify_host_artifacts(sidecar_root, sidecar_refs)
            model = load_host_joblib(archive, member, Path(model_dir))
            if source_capture is not None:
                from nirs4all.api.result import _DagmlRankedIndependentSourceModels

                if not isinstance(model, _DagmlRankedIndependentSourceModels):
                    raise ValueError("source native capture requires its original sidecar-backed model")
                model.validate_source_capture(source_capture, manifest["dagml_source_training_capture_ref"]["sha256"])
            hydrate_host_artifacts(model, directories, owner=sidecar_owner)
        except Exception:
            sidecar_owner.cleanup()
            raise
        if not declared:
            sidecar_owner.cleanup()
    return model, manifest, member, fingerprint, expected, initial_package


def _captured_predict_result(
    values: np.ndarray, metadata: dict[str, Any], model_name: str, artifact: dict[str, Any],
) -> PredictResult:
    """Expose the identities already ordered alongside the replayed values."""
    from nirs4all.api.result import PredictResult

    from .prediction_targets import attach_categorical_scoring_context

    result = PredictResult(y_pred=values, metadata=metadata, model_name=model_name, sample_ids=list(metadata["sample_ids"]))
    return attach_categorical_scoring_context(result, artifact)


def predict_general_archive(
    path: str | Path,
    data: Any,
    *,
    expected_archive_fingerprint: str | None = None,
    loaded_archive: dict[str, Any] | None = None,
    source: N4aSource | None = None,
    output: str | None = None,
) -> PredictResult:
    """Replay a captured aggregate model; no old executor or retraining is used."""
    from nirs4all.data.bands import align_new_data, source_read

    from .dataset import _materialize_dataset
    from .general_replay import predict_captured_artifact

    if loaded_archive is None:
        loaded = load_general_archive(path, expected_archive_fingerprint=expected_archive_fingerprint, source=source)
    else:
        loaded = loaded_archive
        archive_path = Path(path)
        if archive_path.resolve() != loaded["source_path"] or expected_archive_fingerprint != loaded["archive_fingerprint"]:
            raise ValueError("general Session archive cache does not match its source")
        # Keep the exact source binding on every platform, including Windows
        # where ctime can mean creation time. Stream the digest with bounded
        # memory, reusing the verified model without decompression or unpickling.
        with archive_path.open("rb") as stream:
            fingerprint = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        if fingerprint != loaded["archive_fingerprint"]:
            raise ValueError("general Session source archive changed after loading")
    from .ranked_refit import RankedRefits, selected_model

    ranked = loaded["artifact"]["estimator"]
    selected_output = output
    if isinstance(ranked, RankedRefits):
        member = selected_model(ranked, loaded["manifest"], output)
        selected_output = output or loaded["manifest"]["dagml_ranked_refits"][0]["output_binding_id"]
        loaded = {**loaded, "artifact": {**loaded["artifact"], "estimator": member}, "pipeline": [{"model": member}]}
        output = None
    topology = loaded["manifest"].get("dagml_independent_output_topology")
    named_outputs = topology.get("outputs") if isinstance(topology, dict) else None
    initial_package = None
    if loaded["manifest"].get("dagml_native_export_shape") == "independent_by_source_multi":
        if (not isinstance(topology, dict)
                or topology.get("schema_id") != "dag-ml.host_independent_outputs.v1"
                or topology.get("kind") != "independent_by_source"
                or topology.get("input_relation") != "aligned_rows"
                or not isinstance(named_outputs, list) or len(named_outputs) < 2):
            raise ValueError("archive has an invalid independent-output topology")
        ids = tuple(item.get("output_binding_id") for item in named_outputs if isinstance(item, dict))
        if len(ids) != len(named_outputs) or ids != tuple(f"output:source_{index}" for index in range(len(ids))):
            raise ValueError("archive has invalid output binding IDs")
        for item in named_outputs:
            if "feature_axis_cm1" not in item:
                continue
            axis = item["feature_axis_cm1"]
            if (not isinstance(axis, list) or len(axis) != item.get("feature_width")
                    or not all(isinstance(value, str) for value in axis)):
                raise ValueError("archive has an invalid independent-source spectral axis")
            try:
                if not all(math.isfinite(float(value)) for value in axis):
                    raise ValueError("archive has a non-finite independent-source spectral axis")
            except (TypeError, ValueError) as exc:
                raise ValueError("archive has an invalid independent-source spectral axis") from exc
        initial_package = loaded.get("initial_full_refit_package")
        model = loaded["artifact"]["estimator"]
        manifest_axes = tuple(
            tuple(item["feature_axis_cm1"]) if isinstance(item.get("feature_axis_cm1"), list) else None
            for item in named_outputs
        )
        ranked_outputs = topology.get("ranked_outputs")
        if ranked_outputs is not None:
            if "dagml_source_training_capture_ref" not in loaded["manifest"] or ranked_outputs != getattr(model, "native_outputs", None):
                raise ValueError("archive ranked outputs require their original native training captures")
            ids = tuple(item["output_binding_id"] for item in ranked_outputs)
        if (tuple(getattr(model, "output_binding_ids", ())) != ids
                or tuple(getattr(model, "source_ids", ())) != tuple(item.get("source_id") for item in named_outputs)
                or tuple(getattr(model, "source_widths", ())) != tuple(item.get("feature_width") for item in named_outputs)
                or tuple(getattr(model, "feature_axes_cm1", (None,) * len(ids))) != manifest_axes):
            raise ValueError("archive model disagrees with its independent-output topology")
        if ranked_outputs is not None:
            named_outputs = ranked_outputs
    if isinstance(named_outputs, list) and output is None:
        raise ValueError("archive has multiple named outputs; pass output= to nirs4all.predict")
    if output is not None:
        if not isinstance(named_outputs, list) or output not in [item.get("output_binding_id") for item in named_outputs if isinstance(item, dict)]:
            raise ValueError(f"archive has no named output {output!r}")
        adapter = _NamedOutputAdapter(loaded["artifact"]["estimator"], output)
        from nirs4all.api.result import _DagmlRankedIndependentSourceModels

        transform = adapter.model.public_target_transform(output) if isinstance(adapter.model, _DagmlRankedIndependentSourceModels) else loaded["artifact"].get("y_transform")
        loaded = {**loaded, "artifact": {**loaded["artifact"], "estimator": adapter, "y_transform": transform},
                  "pipeline": [{"model": adapter}]}
    from nirs4all.api.result import _DagmlRankedIndependentSourceModels

    selected_model = loaded["artifact"]["estimator"]
    binding = getattr(selected_model, "selected_output_binding_id", None)
    if isinstance(selected_model, _DagmlRankedIndependentSourceModels) and binding is not None:
        adapter = _NamedOutputAdapter(selected_model, binding)
        loaded = {**loaded, "artifact": {**loaded["artifact"], "estimator": adapter, "y_transform": selected_model.public_target_transform(binding)},
                  "pipeline": [{"model": adapter}]}
    source_sample_ids = None
    sample_ids = None
    axis_checked = False
    if initial_package is None and isinstance(data, Mapping) and isinstance(named_outputs, list):
        if output is None:
            raise ValueError("archive has multiple named outputs; pass output= to nirs4all.predict")
        model = loaded["artifact"]["estimator"]
        assert isinstance(model, _NamedOutputAdapter)
        named_data = data
        data = model.model.aligned_source_matrix(named_data)
        # The model compares each axis with its own. The matrix has no band names left to check.
        axis_checked = all("feature_axis_cm1" in payload for payload in named_data["sources"].values())
        source_sample_ids = list(named_data["sample_ids"])
        sample_ids = source_sample_ids
    elif isinstance(data, Mapping) and "sample_ids" in data and (initial_package is None or "sources" not in data):
        sample_ids = data["sample_ids"]
        data = {key: value for key, value in data.items() if key != "sample_ids"}
    if initial_package is not None and output is not None:
        from .initial_refit_replay import predict_initial_refit_output

        assert isinstance(loaded["artifact"]["estimator"], _NamedOutputAdapter)
        values, metadata = predict_initial_refit_output(
            initial_package, loaded["artifact"]["estimator"].model,
            data, topology, output,
            loaded["manifest"].get("target_names", ["y"]), sample_ids=sample_ids, training_bands=loaded["manifest"].get("training_bands"),
        )
    else:
        spectro = _materialize_dataset(data)
        bands, source_index = loaded["manifest"].get("training_bands"), source_read(loaded["manifest"], output)
        if not axis_checked:
            spectro = align_new_data(bands, spectro, source_index)
        with _explain_other_columns(bands, spectro, source_index):
            values, metadata = predict_captured_artifact(
                loaded["artifact"], spectro, pipeline=loaded["pipeline"],
                target_names=loaded["manifest"].get("target_names", ["y"]), sample_ids=sample_ids,
            )
    metadata.update({
        "archive_fingerprint": loaded["archive_fingerprint"],
        "artifact_integrity_verified": loaded["artifact_integrity_verified"],
        "training_provenance": loaded["manifest"], "portable": False,
    })
    if selected_output is not None:
        metadata["selected_output"] = selected_output
    if source_sample_ids is not None:
        metadata["source_sample_ids"] = source_sample_ids
    return _captured_predict_result(values, metadata, loaded["model_name"], loaded["artifact"])


@contextmanager
def _explain_other_columns(training: list[dict[str, Any]] | None, spectro: Any, source: int | None = None) -> Iterator[None]:
    """Name both numbers of columns when a step fails and they differ. A step that accepts any number still predicts.

    The arguments are those of :func:`nirs4all.data.bands.align_new_data`.
    """
    import dag_ml

    from nirs4all.data.bands import dataset_bands, other_columns

    try:
        yield
    except dag_ml.DagMlRuntimeError as error:
        widths, new = ([len(bands["kept"]) for bands in sources or ()] for sources in (training, dataset_bands(spectro)))
        if widths and new and sum(new) != sum(widths) and (source is None or new != [widths[source]]):
            raise ValueError(other_columns(widths, new)) from error
        raise


def predict_general_result(result: Any, data: Any) -> PredictResult:
    """Use the live fitted artifact of a general Session without requiring disk."""
    from nirs4all.data.bands import align_new_data

    from .dataset import _materialize_dataset
    from .general_replay import predict_captured_artifact

    children = getattr(result, "runs", None)
    if children is not None:
        result = result._source_run(None)
    artifacts = result._dagml_refit_artifacts
    if len(result._dagml_ranked_variants) > 1:
        from .ranked_refit import ranked_artifacts

        artifacts = [ranked_artifacts(result, artifacts)[0][1]]
    if len(artifacts) != 1:
        raise NotImplementedError("live Session replay for a multi-artifact composition requires its captured aggregate model")
    artifact = artifacts[0]
    spectro = _materialize_dataset(data)
    spectro = align_new_data(result._dagml_training_bands, spectro)
    with _explain_other_columns(result._dagml_training_bands, spectro):
        values, metadata = predict_captured_artifact(
            artifact, spectro, pipeline=[{"model": artifact["estimator"]}], target_names=result._dagml_target_names,
        )
    metadata["portable"] = False
    metadata["training_evaluation"] = {name: item["evaluation"] for name, item in result.per_dataset.items() if "evaluation" in item}
    return _captured_predict_result(values, metadata, result.best.get("model_name", ""), artifact)


def archive_destination(target: str | Path) -> Path:
    """Add ``.n4a`` to the name of an exported model and keep the rest of the name.

    Raises:
        ValueError: If the name asks for a pickle, joblib or Python file.
    """
    path = Path(target)
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".joblib", ".py"}:
        raise ValueError(f"A model is exported as an .n4a file, not as {suffix}. Give a name such as {archive_destination(path.stem).name!r}.")
    return path.with_suffix(".n4a") if suffix == ".n4a" else path.with_name(path.name + ".n4a")


def copy_general_archive(
    path: Path, target: str | Path, *, expected_fingerprint: str | None, source: N4aSource | None = None,
) -> Path:
    """Save the verified source bytes atomically without fitting or materializing them."""
    archive_path = Path(path)
    with open_n4a_source(archive_path) if source is None else nullcontext(source) as opened:
        if opened.path.resolve() != archive_path.resolve():
            raise ValueError("general archive source does not match its path")
        container = opened.require_host()
        if container.sha256 != expected_fingerprint:
            raise ValueError("general Session source archive changed after loading")
        destination = archive_destination(target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        container.copy_to(destination)
    return destination
