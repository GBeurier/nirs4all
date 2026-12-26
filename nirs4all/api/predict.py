"""
Module-level predict() function for nirs4all.

This module provides a simple interface for making predictions with trained
nirs4all models. Replay dispatch follows the fitted result or archive schema.

Prediction paths supported by the public API:

1. **Store-based** (preferred): ``nirs4all.predict(chain_id="abc", data=X)``
   replays a stored chain directly from the workspace store.

2. **Model-based**: ``nirs4all.predict(model="model.n4a", data=X)``
   resolves via PredictionResolver / BundleLoader.

3. **Calibrated replayed-array**: ``nirs4all.predict(model=calibrated, data={"y_pred": y, "sample_ids": ids})``
   applies an existing conformal calibrator to already computed point predictions.

4. **Attached conformal model bundle**: ``nirs4all.predict(model="model.calibrated.n4a", data={"X": X, "sample_ids": ids}, coverage=0.9)``
   replays the model bundle and selects already materialized conformal intervals.
   ``all_predictions=True`` remains fail-closed for conformal sidecars until
   every returned prediction entry carries calibrated identity mapping.

Example:
    >>> import nirs4all
    >>> result = nirs4all.predict(
    ...     model="exports/best_model.n4a",
    ...     data=X_new,
    ...     verbose=1
    ... )
    >>> print(f"Predictions shape: {result.shape}")
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, Union, cast

import numpy as np

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.host_container import N4aSource, former_engine_message, open_n4a_source
from nirs4all.pipeline.dagml.rt import ModelFileNotFoundError, RtError
from nirs4all.pipeline.engine import resolve_engine

from .native_refit_result import NativeMethodsRefitResult
from .native_result import NativeMethodsRunResult
from .native_session import NativeMethodsSession
from .result import PredictResult, RunResult
from .session import NativeArchiveSession, Session

if TYPE_CHECKING:
    from nirs4all_io import MultimodalDataset

    from nirs4all.pipeline.dagml.host_workspace import RetainedExperiment


# Type aliases for clarity
ModelSpec: TypeAlias = (
    RunResult  # Result of a previous run: its best model
    | dict[str, Any]  # Prediction dict from previous run
    | str  # Path to bundle (.n4a) or config
    | Path  # Path to bundle or config
)

DataSpec: TypeAlias = Union[
    str  # Path to data folder
    | Path  # Path to data folder
    | np.ndarray  # X array
    | tuple[np.ndarray, ...]  # (X,) or (X, y)
    | dict[str, Any]  # Dict with X key
    | SpectroDataset  # Direct SpectroDataset instance
    | DatasetConfigs,  # Backward compat
    "MultimodalDataset",  # Named raw modalities for captured host replay
]


def predict(
    model: ModelSpec | None = None,
    data: DataSpec | None = None,
    *,
    chain_id: str | None = None,
    trust_host_state: bool = False,
    workspace_path: str | Path | None = None,
    name: str = "prediction_dataset",
    output: str | None = None,
    all_predictions: bool = False,
    session: Session | None = None,
    verbose: int = 0,
    coverage: float | list[float] | tuple[float, ...] | None = None,
    save_to_workspace: bool = False,
    workspace_metadata: Mapping[str, Any] | None = None,
    workspace_result_metadata: Mapping[str, Any] | None = None,
    **runner_kwargs: Any,
) -> PredictResult:
    """Make predictions with a trained model on new data.

    This function provides a simple interface for running inference with
    trained nirs4all pipelines.

    Main prediction paths are supported:

    **Store-based** (preferred) -- pass ``chain_id`` together with a
    raw numpy array for ``data``:

    >>> result = nirs4all.predict(chain_id="abc123", data=X_new)

    **Model-based** -- pass ``model`` together with ``data``:

    >>> result = nirs4all.predict(model="exports/model.n4a", data=X_new)

    **Calibrated replayed-array** -- pass a calibrated result or conformal
    result archive together with already computed point predictions:

    >>> result = nirs4all.predict(model=calibrated, data={"y_pred": y_pred, "sample_ids": ids}, coverage=0.9)

    **Attached conformal model bundle** -- pass a model ``.n4a`` carrying a
    conformal sidecar and explicit prediction sample ids:

    >>> result = nirs4all.predict(model="exports/model.calibrated.n4a", data={"X": X_new, "sample_ids": ids}, coverage=0.9)

    Args:
        model: Trained model specification. Can be:
            - Result of ``nirs4all.run``: the same as its ``result.best``
            - Prediction dict from ``result.best`` or ``result.top()``
            - Path to exported bundle: ``"exports/model.n4a"``
            - Path to pipeline config directory
            Mutually exclusive with ``chain_id``.

        data: Data to predict on. Can be:
            - Path to data folder: ``"new_data/"``
            - Numpy array: ``X_new`` (n_samples, n_features)
            - Tuple: ``(X,)`` or ``(X, y)`` for evaluation
            - Dict: ``{"X": X, "metadata": meta}``
            - SpectroDataset instance

            Dense Python host archives and trusted workspace replay accept one
            unique ID per row in input order. Supply ``sample_ids=ids`` with the
            matrix or use ``{"X": X, "sample_ids": ids}``. Names that do not
            identify each row, such as one name for two scans, give a warning,
            and the rows keep generated IDs.

        chain_id: Chain identifier in the workspace store or a native project host run ID.
            Mutually exclusive with ``model``.

        trust_host_state: Explicitly allow Python code execution from a trusted native
            project's fitted host archive. Requires a retained result dictionary
            or a chain_id. A result dictionary of a run
            of this process does not need it, also after the result is closed.
            A row read from a workspace does.

        workspace_path: Workspace root directory that holds the model of a
            ``chain_id`` or of a row. Without it, the workspace of the
            ``session``, then the one that the row names, then ``"workspace"``
            in the current folder.

        name: Name for the prediction dataset (for logging).
            Default: "prediction_dataset"

        output: Explicit named output of a multi-output DAG host archive.
            Omit for ordinary single-output models.

        all_predictions: If True, return predictions from all folds/entries for
            non-conformal predictions. With a conformal sidecar and
            ``coverage=...``, only ``all_predictions=False`` is currently
            supported.

        coverage: Optional conformal interval coverage selector. This is
            supported when ``model`` is either a calibrated replayed-array
            result/store/bundle with ``data={"y_pred": ..., "sample_ids": ...}``
            or a model ``.n4a`` bundle carrying an attached conformal sidecar
            with ``data={"X": ..., "sample_ids": ...}``. The selector must
            reference already materialized coverages; it never recalibrates or
            creates a new guarantee. If a model bundle contains a ``conformal/``
            sidecar, the sidecar is validated strictly; invalid sidecars fail
            validation instead of falling back to uncalibrated prediction.

        save_to_workspace: If ``True``, publish the returned ``PredictResult``
            and add ``workspace_prediction_id`` to ``result.metadata``.
            Workspace REFIT predictions link to the retained experiment at
            the revision used for inference. A concurrent change raises a
            revision conflict without publishing the prediction. Use
            ``save_workspace_calibrated_result(...)`` to retain a calibrator.

        workspace_metadata: Optional sample-level metadata forwarded to the
            workspace prediction sidecar when ``save_to_workspace=True``.

        workspace_result_metadata: Optional result-level metadata merged over
            ``result.metadata`` when publishing the workspace prediction row.

        session: Optional Session for resource reuse.
            If provided, uses the fitted session.

        verbose: Verbosity level (0=quiet, 1=info, 2=debug).
            Default: 0

        **runner_kwargs: Additional replay options.
            Common options: plots_visible

    Returns:
        PredictResult containing:
            - y_pred: Predicted values array (n_samples,)
            - metadata: Additional prediction metadata
            - model_name: Name of the model used
            - preprocessing_steps: List of preprocessing steps applied

        Use ``result.to_dataframe()`` for pandas DataFrame output.

    Raises:
        ValueError: If neither ``model`` nor ``chain_id`` is provided,
            or if both are provided. Also if a stored model is damaged.
        FileNotFoundError: If model bundle, stored model or data path doesn't exist.

    Examples:
        Predict from a stored chain (preferred):

        >>> import nirs4all
        >>> result = nirs4all.predict(chain_id="abc123", data=X_new)

        Predict from an exported bundle:

        >>> result = nirs4all.predict(
        ...     model="exports/wheat_model.n4a",
        ...     data=X_new
        ... )

        Predict using a result from a previous run:

        >>> train_result = nirs4all.run(pipeline, train_data)
        >>> pred_result = nirs4all.predict(
        ...     model=train_result.best,
        ...     data=X_test
        ... )

    See Also:
        - :func:`nirs4all.run`: Train a pipeline
        - :func:`nirs4all.explain`: Generate SHAP explanations
        - :class:`nirs4all.api.result.PredictResult`: Result class
    """
    from .catalog import CatalogResult, CatalogSession
    from .core_model import core_model
    from .core_model import predict as predict_on_core

    if (fitted := core_model(model)) is not None:
        options = {key: value for key, value in runner_kwargs.items() if key not in ("engine", "allow_fallback", "plots_visible", "methods_library_path")}
        if "sample_ids" in options:
            data = {"X": data, "sample_ids": options.pop("sample_ids")}
        options |= {"chain_id": chain_id, "output": output, "all_predictions": all_predictions, "session": session, "coverage": coverage, "save_to_workspace": save_to_workspace}
        return predict_on_core(fitted, data, options)

    requested_engine = runner_kwargs.pop("engine", None)
    native_source = isinstance(session, (NativeArchiveSession, NativeMethodsSession, CatalogSession)) or isinstance(model, (NativeMethodsRunResult, NativeMethodsRefitResult, CatalogResult))
    engine = resolve_engine(requested_engine, allow_fallback=bool(runner_kwargs.pop("allow_fallback", False)))
    if native_source and requested_engine is None:
        engine = "native"
    if native_source and engine != "native":
        raise ValueError(
            "a native Methods result or session selects native prediction; an explicit non-native engine is refused"
        )
    if isinstance(model, RunResult) and not isinstance(model, NativeMethodsRunResult):
        model = model.best
        if not model:
            raise ValueError("This result has several outputs and no best one. Pass the row of one model, for example result.runs[0].best")
    # ---- Validate mutually exclusive arguments ----
    if model is not None and chain_id is not None:
        raise ValueError("Provide either 'model' or 'chain_id', not both.")
    if model is None and chain_id is None and not isinstance(session, (NativeArchiveSession, NativeMethodsSession, CatalogSession)):
        raise ValueError("Provide either 'model' or 'chain_id'.")
    if data is None:
        raise ValueError("'data' is required.")
    if output is not None and (not isinstance(output, str) or not output):
        raise ValueError("output= must be a nonempty named output string")

    explicit_sample_ids = runner_kwargs.pop("sample_ids", None)
    if explicit_sample_ids is not None:
        if isinstance(data, Mapping):
            if "sample_ids" in data:
                raise ValueError("prediction receives sample_ids either in data or as a keyword, not both")
            data = {**data, "sample_ids": explicit_sample_ids}
        else:
            data = {"X": data, "sample_ids": explicit_sample_ids}

    selection = None
    native_session = isinstance(session, (NativeArchiveSession, NativeMethodsSession, CatalogSession))
    chain_workspace = workspace_path or (session.workspace_path if session is not None and not native_session else None)
    if isinstance(model, dict):
        from nirs4all.pipeline.dagml.host_workspace import chain_locator, workspace_selection

        if workspace_selection(model):
            selection = model
            chain_id = model.get("chain_id")
            chain_workspace = chain_workspace or model.get("workspace_path")
            if not chain_id:
                raise ValueError("Selected prediction has no retained workspace REFIT")
        elif chain_locator(model):
            chain_id, chain_workspace, model = model["chain_id"], chain_workspace or model.get("workspace_path"), None
        elif model.get("chain_id") and (chain_workspace is not None or model.get("workspace_path")):
            raise ValueError("Replay requires an intact Core workspace selection and trust_host_state=True after reopening")
    native_chain = chain_id and (Path(chain_workspace or "workspace") / "catalog.sqlite").exists()
    if chain_id and not native_chain and not native_session:
        from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format

        workspace_info = inspect_workspace_format(chain_workspace or "workspace")
        if workspace_info.format != "new-or-empty":
            raise UnsupportedWorkspace(workspace_info)
    if trust_host_state or selection is not None or native_chain:
        if type(trust_host_state) is not bool or not chain_id or native_session or not (chain_workspace or native_chain):
            raise ValueError("Trusted host replay requires a chain_id or a row of a result, its workspace_path, and no native session")
        chain_workspace = Path(chain_workspace or "workspace")
        if (requested_engine is not None or os.environ.get("N4A_ENGINE")) and engine != "dag-ml":
            if not trust_host_state:
                raise RtError("predict", "unsupported_capability", "Python workspace REFIT requires the dag-ml engine")
            raise ValueError("Python host state requires the dag-ml engine")
        if coverage is not None:
            raise NotImplementedError("A workspace model has no calibrated intervals: use a calibrated result or a .n4a file with a conformal sidecar")
        if runner_kwargs:
            raise TypeError(f"Workspace prediction does not accept options: {sorted(runner_kwargs)}")
        if all_predictions:
            warnings.warn("all_predictions has no effect here: a workspace keeps the final model only, and its prediction is returned.", UserWarning, stacklevel=2)
        if not save_to_workspace and (workspace_metadata or workspace_result_metadata):
            raise ValueError("Workspace metadata requires save_to_workspace=True")
        from nirs4all.pipeline.dagml.host_workspace import predict_host_refit

        try:
            prediction, experiment = predict_host_refit(chain_workspace, chain_id, data, selection=selection,
                                                         trust_host_state=trust_host_state, output=output)
        except RuntimeError as exc:
            # Core reports a missing and a damaged file of the workspace as text only.
            if str(exc).startswith("Core archive refusal") and "(os error 2)" in str(exc):
                raise FileNotFoundError(str(exc)) from exc
            if "Core archive refusal: object_integrity" in str(exc):
                raise ValueError(str(exc)) from exc
            raise
        return _maybe_publish_predict_result(
            prediction, data=data, name=name, save_to_workspace=save_to_workspace, workspace_path=chain_workspace,
            session=None, workspace_metadata=workspace_metadata, workspace_result_metadata=workspace_result_metadata,
            source=experiment,
        )

    # Tools workspace conversion preserves results and pipeline metadata, but
    # does not create a fitted predictor for new samples.  Identify this exact
    # output shape before routing it as a legacy pipeline directory.
    if isinstance(model, (str, Path)):
        converted_workspace = Path(model)
        if (
            converted_workspace.is_dir()
            and (converted_workspace / "migration-manifest.json").is_file()
            and (converted_workspace / "store.sqlite").is_file()
        ):
            raise RtError(
                "predict",
                "unsupported_capability",
                "a converted workspace does not expose a fitted model for new samples",
                mitigation="supply a fitted .n4a archive or retrain a pipeline before predicting new samples",
                unsupported_capability="converted_workspace_has_no_fitted_model",
            )

    methods_library_path = runner_kwargs.get("methods_library_path")

    published_native_object = isinstance(model, (NativeMethodsRunResult, NativeMethodsRefitResult, CatalogResult))
    published_native_session = isinstance(session, (NativeArchiveSession, NativeMethodsSession, CatalogSession))
    if published_native_object or published_native_session:
        if engine != "native":
            raise ValueError("native Methods results and sessions require engine='native'")
        if published_native_session and model is not None:
            raise ValueError("engine='native' accepts either model or NativeMethodsSession, not both")
        if not isinstance(data, Mapping) or "X" not in data or "sample_ids" not in data:
            raise TypeError("engine='native' prediction requires data={'X': matrix, 'sample_ids': explicit_ids}")
        if all_predictions or coverage is not None:
            raise NotImplementedError(
                "in-memory native Methods prediction exposes one selected point output without interval selection"
            )
        catalog = model if isinstance(model, CatalogResult) else session
        if isinstance(catalog, (CatalogResult, CatalogSession)):
            if runner_kwargs or set(data) != {"X", "sample_ids"} or save_to_workspace or output is not None or (session is not None and model is not None):
                raise ValueError("Catalog replay accepts one fitted source, X and explicit sample_ids")
            replay = catalog.predict(data["X"], sample_ids=data["sample_ids"])
            (prediction,) = replay["outputs"][0]["predictions"]
            from nirs4all.pipeline.dagml.core_archive_replay import name_classes, replayed_probabilities

            y_proba, class_names = replayed_probabilities(replay, prediction["sample_ids"]) or (None, None)
            return PredictResult(
                y_pred=name_classes(prediction["values"], replay.get("class_labels")), y_proba=y_proba, class_names=class_names, model_name="Methods", metadata={"engine": "native", "sample_ids": prediction["sample_ids"], "target_names": prediction["target_names"]}, preprocessing_steps=[]
            )
        if published_native_session:
            assert isinstance(session, (NativeArchiveSession, NativeMethodsSession))
            return session.predict(
                data["X"],
                sample_ids=data["sample_ids"],
                groups=data.get("groups"),
                metadata=data.get("metadata"),
            )
        if isinstance(model, NativeMethodsRefitResult):
            return model.predict(
                data["X"],
                sample_ids=data["sample_ids"],
                groups=data.get("groups"),
                metadata=data.get("metadata"),
            )
        assert isinstance(model, NativeMethodsRunResult)
        values = model.native_estimator.predict_with_identity(
            data["X"],
            sample_ids=data["sample_ids"],
            groups=data.get("groups"),
            metadata=data.get("metadata"),
        )
        return PredictResult(
            y_pred=np.asarray(values),
            metadata={"engine": "native", "sample_ids": list(data["sample_ids"])},
            model_name="MethodsN4MM",
            preprocessing_steps=[],
        )

    with open_n4a_source(Path(model)) if isinstance(model, (str, Path)) else nullcontext(None) as source:
        from nirs4all.pipeline.dagml.general_archive import general_archive_manifest, predict_general_archive
        from nirs4all.pipeline.dagml.ranked_refit import SHAPE as RANKED_REFITS

        # An unselected engine (no ``engine=`` and no ``N4A_ENGINE``) auto-dispatches a host bundle to the
        # general DAG profile below; only an explicit native selection is refused here.
        explicit_engine = requested_engine is not None or bool(os.environ.get("N4A_ENGINE"))
        if source is not None and source.kind == "host" and source.require_host().bundle_manifest is not None and engine == "native" and explicit_engine:
            raise RtError("predict", "unsupported_capability", "host archives require the general DAG host profile", unsupported_capability="host_artifact_requires_dagml")
        if source is not None and source.kind == "none" and isinstance(model, (str, Path)) and Path(model).is_file() and Path(model).suffix.lower() == ".n4a":
            raise ValueError("unsupported .n4a source; re-export old SDK ZIP bundles with current nirs4all")

        general_manifest = general_archive_manifest(model, source=source) if isinstance(model, (str, Path)) else None
        if output is not None and (
            general_manifest is None
            or general_manifest.get("dagml_native_export_shape") not in ("independent_by_source_multi", RANKED_REFITS)
        ):
            raise ValueError("output= is supported only by a named multi-output DAG host archive")
        if general_manifest is not None:
            if output is not None and general_manifest.get("dagml_native_export_shape") == RANKED_REFITS:
                from nirs4all.pipeline.dagml.ranked_refit import ranked_outputs

                if not any(item["output_binding_id"] == output for item in ranked_outputs(general_manifest)):
                    raise ValueError(f"Archive has no ranked output {output!r}")
            if requested_engine is None and not os.environ.get("N4A_ENGINE"):
                engine = "dag-ml"
            if engine != "dag-ml":
                raise RtError("predict", "unsupported_capability", "this archive requires the general DAG host profile, not portable native replay", unsupported_capability="host_artifact_requires_dagml")
            if coverage is not None:
                raise NotImplementedError("general host archive conformal replay requires its separately qualified calibration sidecar")
            if runner_kwargs:
                raise TypeError(f"general archive prediction does not accept options: {sorted(runner_kwargs)}")
            assert isinstance(model, (str, Path))
            result = predict_general_archive(model, data, output=output, source=source)
            return _maybe_publish_predict_result(
                result, data=data, name=name, save_to_workspace=save_to_workspace, workspace_path=workspace_path,
                session=session, workspace_metadata=workspace_metadata, workspace_result_metadata=workspace_result_metadata,
            )

        from nirs4all.pipeline.dagml.core_archive_replay import CANONICAL_N4A_V1, CoreArchiveReplayError

        core_archive_version: int | str | None = (
            CANONICAL_N4A_V1 if source is not None and source.kind == "canonical"
            else source.package_version if source is not None and source.kind == "native"
            else None
        )
        if core_archive_version is not None:
            assert isinstance(model, (str, Path))
            methods_library_path = runner_kwargs.pop("methods_library_path", None)
            if core_archive_version == CANONICAL_N4A_V1:
                # Canonical Core container: Core validates at this boundary and its
                # refusals propagate; no Archive V2/V3 or bundle fallback exists.
                if engine != "native":
                    raise CoreArchiveReplayError("a canonical Core .n4a is replayed only with engine='native'")
                if session is not None or all_predictions or coverage is not None or save_to_workspace or runner_kwargs:
                    raise NotImplementedError(
                        "canonical .n4a prediction supports only an explicit IO record: no session, "
                        "all_predictions, coverage, workspace publication or extra options"
                    )
                if name != "prediction_dataset" or workspace_path is not None or workspace_metadata is not None or workspace_result_metadata is not None:
                    raise NotImplementedError(
                        "canonical .n4a prediction writes no workspace and has no dataset name: "
                        "name, workspace_path and workspace metadata are refused rather than ignored"
                    )
                from .native_n4a import predict_canonical_n4a

                return predict_canonical_n4a(model, data, methods_library_path=methods_library_path, verbose=verbose, source=source)
            if engine not in ("native", "dag-ml"):
                raise CoreArchiveReplayError(
                    "recognized Core archives cannot be replayed with the legacy engine"
                )
            if core_archive_version == 3:
                if not isinstance(data, Mapping) or "X" not in data or "sample_ids" not in data:
                    raise TypeError("Core Archive V3 prediction requires data={'X': matrix, 'sample_ids': explicit_ids}")
                native_refit = NativeMethodsRefitResult.load_archive(
                    model,
                    methods_library_path=methods_library_path,
                    source=source,
                )
                return native_refit.predict(
                    data["X"],
                    sample_ids=data["sample_ids"],
                    groups=data.get("groups"),
                    metadata=data.get("metadata"),
                )
            if session is not None:
                raise ValueError("Core Archive V2 prediction does not accept a legacy Session")
            if all_predictions:
                raise NotImplementedError(
                    "Core Archive V2 prediction exposes one identity-aligned final output"
                )
            if coverage is not None:
                raise NotImplementedError(
                    "Core Archive V2 prediction does not project conformal intervals on this facade"
                )
            if save_to_workspace:
                raise NotImplementedError(
                    "Core Archive V2 prediction does not yet publish to the legacy workspace store"
                )
            from nirs4all.pipeline.dagml.core_archive_replay import (
                predict_core_methods_archive_v2,
            )

            values, metadata = predict_core_methods_archive_v2(
                model,
                data,
                methods_library_path=methods_library_path,
                source=source,
            )
            return PredictResult(
                y_pred=values,
                metadata=metadata,
                model_name="MethodsN4MM",
                preprocessing_steps=[],
                y_proba=metadata.pop("y_proba", None),
                class_names=metadata.pop("class_names", None),
            )

        if _is_calibrated_replayed_prediction_request(model, data):
            result = _predict_from_calibrated_replayed_arrays(
                model=model,
                data=data,
                coverage=coverage,
                source=source,
            )
            return _maybe_publish_predict_result(
                result,
                data=data,
                name=name,
                save_to_workspace=save_to_workspace,
                workspace_path=workspace_path,
                session=session,
                workspace_metadata=workspace_metadata,
                workspace_result_metadata=workspace_result_metadata,
            )

        if coverage is not None and _is_conformal_attached_bundle_request(model, source=source):
            raise RtError(
                "predict",
                "unsupported_capability",
                "this legacy .n4a model requires conversion to a portable Core Archive V2",
                mitigation="convert the archive explicitly",
                unsupported_capability="legacy_archive_conversion_required",
                portable_level="legacy",
            )
        if coverage is not None:
            raise NotImplementedError(
                "predict(..., coverage=...) currently requires a calibrated replayed-array result/store/bundle "
                "as 'model' with data={'y_pred': ..., 'sample_ids': ...}, or a model .n4a bundle with an attached "
                "conformal sidecar and data={'X': ..., 'sample_ids': ...}."
            )

        legacy_archive = isinstance(model, (str, Path)) and Path(model).suffix.lower() == ".n4a"
        if legacy_archive and not Path(cast("str | Path", model)).exists():
            raise ModelFileNotFoundError("predict", model)
        raise RtError(
            "predict",
            "unsupported_capability",
            (former_engine_message(source) if legacy_archive else "native prediction does not support this non-portable model or workspace chain"),
            mitigation=("read it with BundleLoader, or run and export the pipeline again" if legacy_archive else "use a portable Core Archive V2"),
            unsupported_capability=("legacy_archive_conversion_required" if legacy_archive else "native_model_replay_unavailable"),
            portable_level="legacy" if legacy_archive else None,
        )


def _maybe_publish_predict_result(
    result: PredictResult,
    *,
    data: DataSpec,
    name: str,
    save_to_workspace: bool,
    workspace_path: str | Path | None,
    session: Session | None,
    workspace_metadata: Mapping[str, Any] | None,
    workspace_result_metadata: Mapping[str, Any] | None,
    source: RetainedExperiment | None = None,
) -> PredictResult:
    """Persist a prediction result when the public ``predict`` call asks for it."""

    if not save_to_workspace:
        return result

    from nirs4all.pipeline.dagml.prediction_targets import prediction_probabilities, prediction_vocabulary

    from ._native_prediction import save_native_prediction

    publish_path = _resolve_publish_workspace_path(workspace_path, session)
    if source is not None:
        reserved = {
            "publisher", "workspace_id", "workspace_path", "workspace_run", "source_run", "source_type",
            "pipeline_id", "chain_id", "run_id", "run_sha256", "artifact_fingerprint", "artifact_scope",
            "artifact_integrity_verified", "cv_artifacts_available", "native_prediction", "selected_output", "output_binding_id",
        }
        if reserved.intersection(workspace_result_metadata or {}) or reserved.intersection(workspace_metadata or {}):
            raise ValueError("Publication metadata cannot change the workspace prediction source")
    result_metadata = {"publisher": "nirs4all.predict"}
    if workspace_result_metadata is not None:
        result_metadata.update(dict(workspace_result_metadata))
    vocabulary = prediction_vocabulary(result)
    task_type = "regression"
    if vocabulary is not None:
        task_type = "binary_classification" if len(vocabulary["class_labels"]) == 2 else "multiclass_classification"
    prediction_id = save_native_prediction(
        publish_path,
        result,
        dataset_name=name,
        metadata=workspace_metadata,
        result_metadata=result_metadata,
        X=_extract_optional_replay_X(data),
        model_name=result.model_name,
        task_type=task_type,
        class_vocabulary=vocabulary,
        probabilities=prediction_probabilities(result),
        source=source,
        preprocessings=result.preprocessing_steps,
    )
    result.metadata["workspace_prediction_id"] = prediction_id
    result.metadata["workspace_path"] = str(publish_path)
    result.metadata["workspace_prediction_published"] = True
    return result


def _resolve_publish_workspace_path(workspace_path: str | Path | None, session: Session | None) -> Path:
    """Return the workspace path used for explicit prediction publication."""

    if session is not None:
        candidate = session.workspace_path
        if candidate is not None:
            return Path(candidate)
    if workspace_path is not None:
        return Path(workspace_path)
    return Path("workspace")


def _extract_optional_replay_X(data: DataSpec) -> np.ndarray | None:
    """Best-effort extraction of row-aligned X for workspace evidence publishing."""

    try:
        return _extract_X(data)
    except (TypeError, ValueError, AttributeError):
        return None


def _is_calibrated_replayed_prediction_request(model: ModelSpec | None, data: DataSpec) -> bool:
    """Whether predict() should route to the narrow conformal replayed-array lane."""

    from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult

    if isinstance(model, CalibratedRunResult):
        return True
    return isinstance(data, Mapping) and "y_pred" in data


def _is_conformal_attached_bundle_request(model: ModelSpec | None, *, source: N4aSource | None = None) -> bool:
    """Check the verified inventory for an attached conformal sidecar."""
    if not isinstance(model, (str, Path)):
        return False
    from nirs4all.pipeline.dagml.conformal_store import BUNDLE_ROOT

    with open_n4a_source(Path(model)) if source is None else nullcontext(source) as opened:
        return opened.kind == "host" and any(name.startswith(BUNDLE_ROOT) for name in opened.require_host().namelist())


def _predict_from_calibrated_replayed_arrays(
    *,
    model: ModelSpec | None,
    data: DataSpec,
    coverage: float | list[float] | tuple[float, ...] | None,
    source: N4aSource | None = None,
) -> PredictResult:
    """Apply a stored conformal calibrator to already computed point predictions."""

    if model is None:
        raise ValueError("'model' must be a calibrated result, store path, or conformal .n4a bundle")
    if not isinstance(data, Mapping):
        raise TypeError("calibrated replayed-array prediction requires data={'y_pred': ..., 'sample_ids': ...}; full predictor replay with coverage is still planned.")

    from nirs4all.api.calibrate import predict_calibrated
    from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult

    if not isinstance(model, (CalibratedRunResult, str, Path)):
        raise TypeError("calibrated replayed-array prediction requires 'model' to be a CalibratedRunResult, a conformal result store path, or a conformal .n4a bundle path")

    calibrated_model: CalibratedRunResult | str | Path = model
    if source is not None and source.kind == "host":
        from nirs4all.pipeline.dagml.conformal_store import load_conformal_result_archive

        calibrated_model = load_conformal_result_archive(model, source=source)

    sample_ids = _extract_prediction_sample_ids(data)
    result_metadata = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else None
    result = predict_calibrated(
        calibrated_model,
        y_pred=data["y_pred"],
        prediction_sample_ids=sample_ids,
        prediction_groups=data.get("groups"),
        prediction_metadata=data.get("prediction_metadata"),
        result_metadata=result_metadata,
        as_predict_result=True,
    )
    assert isinstance(result, PredictResult)
    selected_coverages = _normalize_requested_coverages(coverage)
    if selected_coverages is None:
        return result

    result.intervals = _select_materialized_intervals(result, selected_coverages)
    result.metadata["selected_interval_coverages"] = list(selected_coverages)
    _record_selected_conformal_coverages(result.metadata, selected_coverages)
    return result


def _select_materialized_intervals(result: PredictResult, selected_coverages: tuple[float, ...]) -> dict[float, Any]:
    intervals: dict[float, Any] = {}
    for selected in selected_coverages:
        try:
            intervals[selected] = result.interval(selected)
        except KeyError as exc:
            available = ", ".join(str(value) for value in result.interval_coverages) or "none"
            raise ValueError(f"coverage {selected} was not materialized; available coverages: {available}") from exc
    return intervals


def _normalize_requested_coverages(coverage: float | list[float] | tuple[float, ...] | None) -> tuple[float, ...] | None:
    if coverage is None:
        return None
    if isinstance(coverage, (str, bytes)):
        raise TypeError("coverage must be a float or sequence of floats")
    if isinstance(coverage, (list, tuple)):
        values = tuple(float(value) for value in coverage)
    else:
        values = (float(coverage),)
    if not values:
        raise ValueError("coverage must not be empty")
    if any(not np.isfinite(value) or value <= 0.0 or value >= 1.0 for value in values):
        raise ValueError("coverage values must be finite floats strictly between 0 and 1")
    if len(set(values)) != len(values):
        raise ValueError("coverage values must be unique")
    return values


def _record_selected_conformal_coverages(metadata: dict[str, Any], selected_coverages: tuple[float, ...]) -> None:
    status = metadata.get("conformal_guarantee_status")
    if not isinstance(status, Mapping):
        return
    updated = dict(status)
    updated["coverage"] = list(selected_coverages)
    updated["selected_coverages"] = list(selected_coverages)
    metadata["conformal_guarantee_status"] = updated


def _extract_prediction_sample_ids(data: DataSpec) -> Any:
    """Extract explicit physical sample ids for conformal prediction output."""

    from nirs4all.api.result import _matching_sample_ids

    if isinstance(data, Mapping):
        sample_ids = _matching_sample_ids(data.get("prediction_sample_ids"), data.get("sample_ids"))
        if sample_ids is not None:
            return sample_ids
    raise ValueError("conformal bundle prediction requires explicit physical sample ids: pass data={'X': X_new, 'sample_ids': [...]} or data={'y_pred': ..., 'sample_ids': [...]}")


def _extract_X(data: DataSpec) -> np.ndarray:
    """Extract feature matrix X from various data formats.

    Args:
        data: Data in any supported format.

    Returns:
        Feature matrix as numpy array.

    Raises:
        TypeError: If data format is not supported for chain replay.
    """
    if isinstance(data, np.ndarray):
        return data
    if isinstance(data, tuple):
        return np.asarray(data[0])
    if isinstance(data, dict):
        if "X" in data:
            return np.asarray(data["X"])
        raise TypeError("Dict data must contain an 'X' key for chain replay.")
    if isinstance(data, SpectroDataset):
        return np.asarray(data.x({}))
    raise TypeError(f"Unsupported data type for chain replay: {type(data).__name__}. Pass a numpy array, tuple, dict with 'X' key, or SpectroDataset.")
