from typing import TYPE_CHECKING, Any, Optional

from sklearn.base import TransformerMixin

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.models.base_model import _methods_fit_requirements, n4m_fit_inputs
from nirs4all.controllers.registry import register_controller
from nirs4all.core.exceptions import NAError
from nirs4all.operators.base import SpectraTransformerMixin
from nirs4all.pipeline.config.context import ExecutionContext, ExecutionPhase, RuntimeContext
from nirs4all.pipeline.storage.artifacts.types import ArtifactType

if TYPE_CHECKING:
    from nirs4all.pipeline.steps.parser import ParsedStep
    from nirs4all.spectra.spectra_dataset import SpectroDataset

import dis
import inspect
import sys
import warnings

import numpy as np
from sklearn.base import clone

from nirs4all.core.logging import get_logger
from nirs4all.utils.transform_output import normalize_transform_output

logger = get_logger(__name__)

@register_controller
class TransformerMixinController(OperatorController):
    priority = 10

    @staticmethod
    def _needs_wavelengths(operator: Any) -> bool | str:
        """Check if the operator needs wavelengths passed.

        Args:
            operator: The operator to check.

        Returns:
            True if the operator is a SpectraTransformerMixin with
            _requires_wavelengths set to True or "optional".
        """
        return (
            isinstance(operator, SpectraTransformerMixin) and
            getattr(operator, '_requires_wavelengths', False)
        )

    @staticmethod
    def _requires_y(operator: Any) -> bool:
        """Check if the operator requires y during fit (supervised transform).

        Args:
            operator: The operator to check.

        Returns:
            True if the operator declares a required supervised target.
        """
        # sklearn 1.6+ exposes public structured tags; current estimators no
        # longer implement _more_tags, so legacy-only detection drops y during fit.
        try:
            from sklearn.utils import get_tags
        except ImportError:  # sklearn 1.5 remains supported
            get_tags = None
        if get_tags is not None:
            try:
                if get_tags(operator).target_tags.required:
                    return True
            except AttributeError:
                # Custom legacy operators may only implement the old dictionary
                # protocol. Keep supporting those without changing their API.
                pass

        # Legacy sklearn tags: _get_tags() also collects those of the parent classes
        if hasattr(operator, '_get_tags') or hasattr(operator, '_more_tags'):
            tags = operator._get_tags() if hasattr(operator, '_get_tags') else operator._more_tags()
            if tags.get('requires_y', False):
                return True

        # Fallback: check _tags attribute directly
        if hasattr(operator, '_tags'):
            tags = operator._tags
            if isinstance(tags, dict) and tags.get('requires_y', False):
                return True

        return False

    @staticmethod
    def _allows_nan(operator: Any) -> bool:
        """Honor modern and legacy NaN support without replacing input values."""
        try:
            from sklearn.utils import get_tags
        except ImportError:
            get_tags = None
        if get_tags is not None:
            try:
                if get_tags(operator).input_tags.allow_nan:
                    return True
            except AttributeError:
                pass
        for method in ("_get_tags", "_more_tags"):
            getter = getattr(operator, method, None)
            if callable(getter) and getter().get("allow_nan", False):
                return True
        return bool(getattr(operator, "_tags", {}).get("allow_nan", False))

    @staticmethod
    def _uses_y(operator: Any) -> bool:
        """Honor required targets of a selector's configured estimator or scorer.

        Some selectors permit unsupervised callbacks, so their own tags do not
        require y even when the chosen scorer or nested model needs it.
        """
        needs = _methods_fit_requirements(operator)
        if needs.get("y") == "required" or needs.get("labels") == "required":
            return True
        if TransformerMixinController._requires_y(operator):
            return True
        estimator = getattr(operator, "estimator", None)
        if estimator is not None and TransformerMixinController._requires_y(estimator):
            return True
        # A Pipeline, FeatureUnion or ColumnTransformer needs y when one of its members does.
        members = [item for name in ("steps", "transformer_list", "transformers") for item in (getattr(operator, name, None) or [])]
        if any(isinstance(item, (tuple, list)) and len(item) > 1 and TransformerMixinController._uses_y(item[1]) for item in members):
            return True
        # sklearn's univariate selectors expose their supervised callback as
        # score_func.  Passing y is part of that callback contract even when a
        # particular sklearn release does not propagate requires_y through the
        # selector's public tags (or the callable has an opaque signature).
        if callable(getattr(operator, "score_func", None)):
            return True
        for function in (getattr(operator, "fit", None), getattr(operator, "score_func", None)):
            if not callable(function):
                continue
            try:
                parameters = inspect.signature(function).parameters
                # sklearn 1.5/1.6 used optional y/Y aliases during a required
                # target-parameter rename (e.g. PLSSVD); one must still be given.
                if "y" in parameters and "Y" in parameters:
                    return True
                parameter = parameters.get("y") or parameters.get("Y")
                if parameter is not None and parameter.default is inspect.Parameter.empty:
                    return True
                # The usual fit(X, y=None) of a user learns from y when its code reads y, also in a comprehension.
                # scikit-learn itself reads y only to check it. As in its Pipeline, y is the second argument, whatever
                # its name, or a part of *args, for example under a decorator. Only wavelengths are given by name.
                code = getattr(inspect.unwrap(function), "__code__", None)
                if code is None or function.__module__.partition(".")[0] in {"sklearn", "nirs4all", "n4m"}:
                    continue
                positional = [item for item in parameters.values() if item.kind not in (item.KEYWORD_ONLY, item.VAR_KEYWORD)]
                parameter = next(iter(positional[1:] or [item for item in positional if item.kind is item.VAR_POSITIONAL]), None)
                if parameter is not None and not (parameter.name == "wavelengths" and TransformerMixinController._needs_wavelengths(operator)):
                    if parameter.kind is not parameter.VAR_POSITIONAL and parameter.default is parameter.empty:
                        return True
                    read = [name for item in dis.get_instructions(code) if "LOAD_FAST" in item.opname for name in np.atleast_1d(item.argval)]
                    if parameter.name in {*read, *code.co_cellvars}:
                        return True
            except (TypeError, ValueError):
                pass
        return False

    @staticmethod
    def _extract_wavelengths(
        dataset: 'SpectroDataset',
        source_index: int,
        operator_name: str,
        required: bool = True,
    ) -> np.ndarray | None:
        """Extract wavelengths from dataset for a given source.

        Attempts to get wavelengths using dataset.wavelengths_nm(). If that fails,
        falls back to dataset.float_headers() as a legacy fallback.

        Args:
            dataset: The SpectroDataset to extract wavelengths from.
            source_index: The source index for multi-source datasets.
            operator_name: Name of the operator (for error messages).
            required: False for operators whose wavelengths are optional
                (``_requires_wavelengths == "optional"``): they get None
                when the dataset has none.

        Returns:
            Wavelength array in nm, or None when optional and unavailable.

        Raises:
            ValueError: If required wavelengths cannot be extracted from the dataset.
        """
        try:
            wavelengths = dataset.wavelengths_nm(source_index)
            return np.asarray(wavelengths)
        except (ValueError, AttributeError):
            pass

        # Fall back to inferring from headers
        try:
            wavelengths = dataset.float_headers(source_index)
            if wavelengths is not None and len(wavelengths) > 0:
                return np.asarray(wavelengths)
        except (ValueError, AttributeError):
            pass

        if not required:
            return None
        raise ValueError(
            f"Operator {operator_name} requires wavelengths but dataset has no "
            f"wavelength information for source {source_index}. Ensure the dataset "
            f"has wavelength headers (nm or cm⁻¹)."
        )

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        """Match TransformerMixin objects."""
        # Get the actual model object
        model_obj = None
        if isinstance(step, dict) and 'model' in step:
            model_obj = step['model']
        elif operator is not None:
            model_obj = operator
        else:
            model_obj = step

        # Check if it's a TransformerMixin
        return (isinstance(model_obj, TransformerMixin) or
                (hasattr(model_obj, '__class__') and issubclass(model_obj.__class__, TransformerMixin)))

    @classmethod
    def use_multi_source(cls) -> bool:
        """Check if the operator supports multi-source datasets."""
        return True

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        """TransformerMixin controllers support prediction mode."""
        return True

    @classmethod
    def supports_step_cache(cls) -> bool:
        """Preprocessing transforms benefit from cross-variant step caching."""
        return True

    @staticmethod
    def validate_target_preserving_operator(operator: Any) -> None:
        """Refuse sample mixing without a joint target and parent-ID contract."""
        from nirs4all.operators.augmentation.native import NativeRoleAugmenter

        roles = sys.modules.get("n4m.roles")
        components = [operator]
        if hasattr(operator, "get_params"):
            components.extend(operator.get_params(deep=True).values())
        for component in components:
            role = component.role if isinstance(component, NativeRoleAugmenter) else component
            if roles is not None and isinstance(role, roles.NativeAugmenter) and role.input_requirements()["y"] == "required":
                raise ValueError(
                    "Controller mixup is unsupported: joint X/y mixing and multiple-parent sample identities "
                    "are required. X-only mixing would silently retain unmixed labels. "
                    "Use a catalog augmenter with train-only sample scope."
                )

    @staticmethod
    def _resolve_transform_options(step_info: 'ParsedStep') -> tuple[bool, Any, Any]:
        """Extract step-level transform options from the step configuration.

        Reads ``fit_on_all``, ``na_policy`` and ``fill_value`` from the original
        step dict when present, otherwise returns the defaults.

        Args:
            step_info: The parsed step whose ``original_step`` is inspected.

        Returns:
            Tuple of ``(fit_on_all, na_policy, fill_value)``.
        """
        fit_on_all = False
        na_policy = None
        fill_value = 0
        if isinstance(step_info.original_step, dict):
            fit_on_all = step_info.original_step.get("fit_on_all", False)
            na_policy = step_info.original_step.get("na_policy")
            fill_value = step_info.original_step.get("fill_value", 0)
        return fit_on_all, na_policy, fill_value

    def _prepare_transform_data(
        self,
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        fit_on_all: bool,
        operator_name: str,
    ) -> tuple[list, list]:
        """Fetch transform (`all_data`) and fitting (`fit_data`) arrays, list-normalized.

        Mirrors the original inline behaviour exactly: ``all_data`` includes
        excluded samples (to keep array shapes consistent when replacing
        features); ``fit_data`` excludes filtered samples and, depending on
        ``fit_on_all``, is taken from the full selector or the train partition.
        Emits the same >1GB inflight-memory warning.

        Args:
            dataset: Source dataset.
            context: Execution context providing the selector.
            fit_on_all: Whether to fit on all data rather than train only.
            operator_name: Operator class name (used in the warning message).

        Returns:
            Tuple of ``(all_data, fit_data)`` as lists of 3D arrays.
        """
        # Get all data (always needed for transform)
        # IMPORTANT: Include excluded samples to maintain consistent array shapes
        # when replacing features. Excluded samples are filtered at query time, not transform time.
        all_data = dataset.x(context.selector, "3d", concat_source=False, include_excluded=True)

        # Get fitting data based on fit_on_all option
        # Note: Fitting should EXCLUDE filtered samples to prevent outlier influence
        if fit_on_all:
            # Fit on all data (unsupervised preprocessing) but exclude filtered samples
            fit_data = dataset.x(context.selector, "3d", concat_source=False, include_excluded=False)
        else:
            # Standard: fit on train data only (excluding filtered samples)
            train_context = context.with_partition("train")
            fit_data = dataset.x(train_context.selector, "3d", concat_source=False, include_excluded=False)

        # Ensure data is in list format
        if not isinstance(fit_data, list):
            fit_data = [fit_data]
        if not isinstance(all_data, list):
            all_data = [all_data]

        # Inflight memory check: warn if transient peak (all_data + fit_data) is large
        inflight_bytes = sum(a.nbytes for a in all_data) + sum(a.nbytes for a in fit_data)
        if inflight_bytes > 1024 ** 3:  # > 1 GB
            from nirs4all.utils.memory import format_bytes
            logger.warning(
                f"Transformer {operator_name}: inflight data {format_bytes(inflight_bytes)} "
                f"(all_data + fit_data). Consider reducing dataset size or processings."
            )

        return all_data, fit_data

    @staticmethod
    def _compute_y_fit(
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        fit_on_all: bool,
    ) -> np.ndarray:
        """Fetch the target values used to fit a supervised transformer.

        Selects targets from the full selector or the train partition depending
        on ``fit_on_all``. Every target column is kept.

        Args:
            dataset: Source dataset.
            context: Execution context providing the selector.
            fit_on_all: Whether to fit on all data rather than train only.

        Returns:
            1D array for one target, one column per target otherwise.
        """
        if fit_on_all:
            y_fit = dataset.y(context.selector, include_excluded=False)
        else:
            train_context = context.with_partition("train")
            y_fit = dataset.y(train_context.selector, include_excluded=False)
        y_fit = np.asarray(y_fit)
        return y_fit.ravel() if y_fit.ndim > 1 and y_fit.shape[1] == 1 else y_fit

    @staticmethod
    def _methods_transform_inputs(
        operator: Any, dataset: 'SpectroDataset', fit_ids: np.ndarray,
        declared_inputs: Any, source: int, processing: int,
    ) -> dict[str, Any]:
        fit_context = ExecutionContext(custom={
            "fit_inputs": declared_inputs,
            "_current_source_idx": source,
            "_methods_processing": processing,
        })
        return n4m_fit_inputs(operator, dataset, fit_ids, fit_context)

    @staticmethod
    def _apply_transformed_features(
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        transformed_features_list: list,
        new_processing_names: list,
        processing_names: list,
    ) -> ExecutionContext:
        """Write transformed features back to the dataset and update the context.

        For each source, either adds the transformed features (when
        ``add_feature`` metadata is set) or replaces the existing features, then
        updates the context processing list. Finally clears the ``add_feature``
        flag. Returns the updated context (the input context is not mutated).

        Args:
            dataset: Target dataset to mutate.
            context: Current execution context.
            transformed_features_list: Per-source lists of transformed feature arrays.
            new_processing_names: Per-source new processing names.
            processing_names: Per-source original processing names (for replace).

        Returns:
            The updated execution context.
        """
        for sd_idx, (source_features, src_new_processing_names) in enumerate(zip(transformed_features_list, new_processing_names, strict=False)):
            if not source_features:
                continue
            if context.metadata.add_feature:
                dataset.add_features(source_features, src_new_processing_names, source=sd_idx)
                # Update processing in context (requires creating new list)
                new_processing = list(context.selector.processing)
                new_processing[sd_idx] = src_new_processing_names
                context = context.with_processing(new_processing)
            else:
                dataset.replace_features(
                    source_processings=processing_names[sd_idx],
                    features=source_features,
                    processings=src_new_processing_names,
                    source=sd_idx
                )
                # Update processing in context (requires creating new list)
                new_processing = list(context.selector.processing)
                new_processing[sd_idx] = src_new_processing_names
                context = context.with_processing(new_processing)
        context = context.with_metadata(add_feature=False)
        return context

    def execute(
        self,
        step_info: 'ParsedStep',
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        runtime_context: 'RuntimeContext',
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ):
        """Execute transformer - handles normal, feature augmentation, and sample augmentation modes.

        A transformer that learns from targets always fits on the training rows.
        Supports optional `fit_on_all` parameter in step configuration to fit the transformer
        on all data instead of just training data. This is useful for unsupervised preprocessing
        where you want the transformation to capture the full data distribution.

        Step format:
            # Standard (fit on train, transform all):
            StandardScaler()

            # Fit on ALL data (unsupervised preprocessing):
            {"preprocessing": StandardScaler(), "fit_on_all": True}
        """
        op = step_info.operator
        self.validate_target_preserving_operator(op)

        # Extract step-level options from step configuration
        fit_on_all, na_policy, fill_value = self._resolve_transform_options(step_info)
        # Nested steps share this runtime. Only the fold's training partition
        # can fit a transform, even when the recipe requests all partitions.
        if getattr(runtime_context, "_cv_fitting", False) and runtime_context.phase != ExecutionPhase.REFIT:
            fit_on_all = False
        # Test targets never reach a fit: a transform that learns from y fits on the training rows.
        if fit_on_all and self._uses_y(op):
            fit_on_all = False
        declared_inputs = step_info.original_step.get("fit_inputs", {}) if isinstance(step_info.original_step, dict) else {}
        role_inputs = _methods_fit_requirements(op)

        # Check if we're in sample augmentation mode
        if context.metadata.augment_sample and mode not in ["predict", "explain"]:
            return self._execute_for_sample_augmentation(
                op, dataset, context, runtime_context, mode, loaded_binaries, prediction_store,
                fit_on_all=fit_on_all, declared_inputs=declared_inputs,
            )

        # Normal or feature augmentation execution (existing code)
        operator_name = op.__class__.__name__

        # Generate operator name with parameters for preprocessing chain display
        from nirs4all.utils.operator_formatting import format_operator_with_params
        operator_name_with_params = format_operator_with_params(op)

        # Get all data (for transform) and fit data (for fitting), list-normalized,
        # with an inflight memory warning for large transient peaks.
        all_data, fit_data = self._prepare_transform_data(
            dataset, context, fit_on_all, operator_name
        )

        fitted_transformers = []
        output_axes: dict[int, tuple[list[str] | None, str | None]] = {}
        transformed_features_list: list[list[np.ndarray]] = []
        new_processing_names: list[list[str]] = []
        processing_names: list[list[str]] = []

        # Note: We use runtime_context.next_processing_index() to track processing counter
        # across all sources for unique artifact IDs. This ensures each (source, processing)
        # pair gets a unique substep_index even across feature_augmentation sub-operations.

        # Check if operator needs wavelengths (once, outside source loop)
        needs_wavelengths = self._needs_wavelengths(op)

        # Check if operator requires y (supervised transform like OSC, EPO)
        requires_y = self._uses_y(op)
        y_fit = None
        if requires_y:
            # Get target values for fitting
            y_fit = self._compute_y_fit(dataset, context, fit_on_all)
        fit_selector = context.selector if fit_on_all else context.selector.with_partition("train")
        fit_ids = dataset._indexer.x_indices(fit_selector) if role_inputs and mode not in {"predict", "explain"} else None
        reference_source = None
        if role_inputs.get("X_target") in {"required", "optional"}:
            if not isinstance(declared_inputs, dict):
                raise ValueError("Methods fit_inputs must be a mapping")
            if "target_partition" not in declared_inputs:
                reference_source = declared_inputs.get("target_source")

        # Loop through each data source
        for sd_idx, (fit_x, all_x) in enumerate(zip(fit_data, all_data, strict=False)):
            if sd_idx == reference_source and len(fit_data) > 1:
                transformed_features_list.append([])
                new_processing_names.append([])
                processing_names.append([])
                continue
            # print(f"Processing source {sd_idx}: fit shape {fit_x.shape}, all shape {all_x.shape}")

            # Extract wavelengths for this source if needed
            wavelengths = None
            if needs_wavelengths:
                wavelengths = self._extract_wavelengths(
                    dataset, sd_idx, operator_name, required=needs_wavelengths is True
                )

            # Get processing names for this source
            processing_ids = dataset.features_processings(sd_idx)
            source_processings = processing_ids
            # print("🔹 Processing source", sd_idx, "with processings:", source_processings)
            if context.selector.processing:
                # Handle case where processing list has fewer entries than sources
                # (e.g., after source merge, only source 0 has processings)
                if sd_idx < len(context.selector.processing):
                    source_processings = context.selector.processing[sd_idx]
                else:
                    # Skip this source - it was merged into source 0
                    continue

            source_transformed_features = []
            source_new_processing_names = []
            source_processing_names = []

            # Loop through each processing in the 3D data (samples, processings, features)
            for processing_idx in range(fit_x.shape[1]):
                processing_name = processing_ids[processing_idx]
                # print(f" Processing {processing_name} (idx {processing_idx})")
                # print(processing_name, processing_name in source_processings)
                if processing_name not in source_processings:
                    continue
                fit_2d = fit_x[:, processing_idx, :]      # Data for fitting
                all_2d = all_x[:, processing_idx, :]      # All data to transform

                # --- Pre-transform NA guard ---
                had_nan_before = False
                if dataset._may_contain_nan and np.any(np.isnan(all_2d)):
                    had_nan_before = True
                    # An explicit replacement policy takes precedence over an
                    # operator's allow_nan tag (e.g. StandardScaler propagates
                    # NaNs even though it accepts them during fit/transform).
                    if na_policy == "replace":
                        all_2d = np.where(np.isnan(all_2d), fill_value, all_2d)
                        fit_2d = np.where(np.isnan(fit_2d), fill_value, fit_2d)
                    elif self._allows_nan(op):
                        pass  # Operator natively handles NaN
                    elif na_policy == "ignore":
                        pass  # NaN samples will be handled below after transform
                    else:
                        raise NAError(
                            f"Transform '{operator_name}' received NaN input. "
                            f"Set na_policy on this step or handle NAs upstream."
                        )

                if mode == "predict" or mode == "explain":
                    transformer = None
                    loaded_artifact_name = None

                    # V3: Use artifact_provider for chain-based loading
                    if runtime_context.artifact_provider is not None:
                        step_index = runtime_context.step_number
                        # Load all artifacts for this source, then pick by global index
                        # The global index persists across feature_augmentation sub-operations
                        step_artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                            step_index,
                            branch_path=context.selector.branch_path,
                            source_index=sd_idx,
                            substep_index=None  # Load all artifacts for this source
                        )
                        if step_artifacts:
                            artifacts_list = list(step_artifacts)
                            # Use global artifact load index for this source to handle
                            # feature_augmentation sub-operations correctly
                            artifact_idx = runtime_context.next_artifact_load_index(sd_idx)
                            if artifact_idx < len(artifacts_list):
                                loaded_artifact_name, transformer = artifacts_list[artifact_idx]

                    # Use the artifact name from what was actually loaded, not next_op()
                    if loaded_artifact_name:
                        new_operator_name = loaded_artifact_name
                    else:
                        # Fallback: generate name for error message
                        new_operator_name = f"{operator_name}_{runtime_context.next_op()}"

                    if transformer is None:
                        available = []
                        if runtime_context.artifact_provider is not None:
                            step_artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                                runtime_context.step_number,
                                branch_path=context.selector.branch_path
                            )
                            available = [name for name, _ in step_artifacts] if step_artifacts else []
                        raise ValueError(
                            f"Transformer for {operator_name} not found at step {runtime_context.step_number} "
                            f"(branch_path={context.selector.branch_path}, source={sd_idx}, "
                            f"artifact_idx={artifact_idx if 'artifact_idx' in dir() else 'N/A'}). "
                            f"Available artifacts: {available}"
                        )
                else:
                    new_operator_name = f"{operator_name}_{runtime_context.next_op()}"

                    fit_kwargs: dict[str, Any] = {}
                    if fit_ids is not None:
                        fit_kwargs = self._methods_transform_inputs(op, dataset, fit_ids, declared_inputs, sd_idx, processing_idx)

                    # --- Check-before-fit: reuse cached fitted transformer ---
                    cached_transformer = self._try_cache_lookup(
                        runtime_context=runtime_context,
                        context=context,
                        dataset=dataset,
                        operator_name=operator_name,
                        source_index=sd_idx,
                        operator=op,
                        fit_on_all=fit_on_all,
                        fit_inputs=fit_kwargs if fit_ids is not None else None,
                    )
                    if cached_transformer is not None:
                        transformer = cached_transformer
                    else:
                        transformer = clone(op)
                        if needs_wavelengths:
                            fit_kwargs["wavelengths"] = wavelengths
                        transformer.fit(fit_2d, *((y_fit,) if requires_y else ()), **fit_kwargs)

                transformed_2d = transformer.transform(all_2d, wavelengths=wavelengths) if needs_wavelengths else transformer.transform(all_2d)
                transformed_2d = normalize_transform_output(transformed_2d, operator_name)

                if role_inputs:
                    result = getattr(transformer, "fit_result_", None)
                    if result and {"axis", "axis_unit", "source_columns"}.intersection(result):
                        headers = dataset.headers(sd_idx)
                        unit = dataset.header_unit(sd_idx) if dataset.header_unit_recorded(sd_idx) else None
                        # Methods already permuted X. Its output axis is in that order.
                        if "axis" in result:
                            headers = [str(x) for x in np.ravel(result["axis"])]
                        elif "source_columns" in result and headers is not None:
                            headers = [headers[i] for i in np.ravel(result["source_columns"])]
                        if "axis_unit" in result:
                            unit = str(np.ravel(result["axis_unit"])[0])
                        if headers is not None and len(headers) != transformed_2d.shape[1]:
                            raise ValueError("Methods output axis does not match the transformed width")
                        if sd_idx in output_axes and output_axes[sd_idx] != (headers, unit):
                            raise ValueError("Processings of the same source must share one spectral axis")
                        output_axes[sd_idx] = (headers, unit)

                # --- Post-transform NaN detection ---
                if not had_nan_before and np.any(np.isnan(transformed_2d)):
                    n_new_nan = int(np.isnan(transformed_2d).sum())
                    m_samples = int(np.isnan(transformed_2d).any(axis=1).sum())
                    warnings.warn(
                        f"Transform '{operator_name}' introduced "
                        f"{n_new_nan} NaN values in {m_samples} samples.",
                        UserWarning, stacklevel=2,
                    )
                    dataset._may_contain_nan = True

                # Store results
                source_transformed_features.append(transformed_2d)
                # Use operator name with parameters for better readability
                # Extract the operator counter from new_operator_name (e.g., "SNV_3" -> "3")
                op_counter = new_operator_name.split('_')[-1]
                new_processing_name = f"{processing_name}_{operator_name_with_params}_{op_counter}"
                source_new_processing_names.append(new_processing_name)
                source_processing_names.append(processing_name)

                # Persist fitted transformer using artifact registry
                if mode == "train":
                    if cached_transformer is not None:
                        input_data_hash = None
                    else:
                        input_data_hash = self._fit_cache_hash(op, dataset, context, fit_on_all, fit_kwargs if fit_ids is not None else None)
                    artifact = self._persist_transformer(
                        runtime_context=runtime_context,
                        transformer=transformer,
                        name=new_operator_name,
                        context=context,
                        source_index=sd_idx,
                        processing_index=runtime_context.next_processing_index(),
                        input_data_hash=input_data_hash,
                    )
                    fitted_transformers.append(artifact)

            # print("🔹 Finished processing source", sd_idx, len(fitted_transformers))
            # ("🔹 New processing names:", source_new_processing_names)
            transformed_features_list.append(source_transformed_features)
            new_processing_names.append(source_new_processing_names)
            processing_names.append(source_processing_names)

        for source, (headers, unit) in output_axes.items():
            partial = context.metadata.add_feature or len(processing_names[source]) != len(dataset.features_processings(source))
            if partial and (headers != dataset.headers(source) or unit != dataset.header_unit(source)):
                raise ValueError("Changing the spectral axis requires replacing all processings of a source")
        context = self._apply_transformed_features(
            dataset, context, transformed_features_list, new_processing_names, processing_names
        )
        for source, (headers, unit) in output_axes.items():
            dataset._features.sources[source].set_headers(headers, unit)

        # print(dataset)
        return context, fitted_transformers

    @staticmethod
    def _prepare_sample_aug_fit_data(
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        mode: str,
        fit_on_all: bool,
        requires_y: bool,
        operator: Any,
    ) -> tuple[Any, Any, Any]:
        """Read X, y and Methods row IDs with identical augmentation and exclusion policy."""
        if mode in {"predict", "explain"}:
            return None, None, None
        selector = context.selector if fit_on_all else context.selector.with_partition("train")
        fit_data = dataset.x(selector, "3d", concat_source=False, include_augmented=True)
        if not isinstance(fit_data, list):
            fit_data = [fit_data]
        fit_ids = None
        if _methods_fit_requirements(operator):
            fit_ids = dataset._indexer.x_indices(selector, include_augmented=True)
        y_fit = TransformerMixinController._compute_y_fit(dataset, context, fit_on_all) if requires_y else None
        if context.metadata.fit_samples:
            rows = dataset._indexer.x_indices(selector, include_augmented=True)
            keep = np.isin(rows, context.metadata.fit_samples)
            fit_data = [source[keep] for source in fit_data]
            fit_ids = fit_ids if fit_ids is None else fit_ids[keep]
            y_fit = y_fit if y_fit is None else y_fit[keep]
        return fit_data, y_fit, fit_ids

    def _prefit_sample_aug_transformers(
        self,
        operator: Any,
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        runtime_context: 'RuntimeContext',
        mode: str,
        operator_name: str,
        n_sources: int,
        n_processings: int,
        fit_data: Any,
        y_fit: Any,
        needs_wavelengths: bool | str,
        requires_y: bool,
        wavelengths_cache: dict,
        fitted_transformers_cache: dict,
        fitted_transformers: list,
        fit_ids: np.ndarray | None = None,
        declared_inputs: Any = None,
    ) -> None:
        """Pre-fit one transformer per (source, processing) and persist on train.

        Mutates ``fitted_transformers_cache`` (keyed by ``(source_idx, proc_idx)``),
        ``wavelengths_cache`` (per-source lazy fill) and appends persisted
        artifacts to ``fitted_transformers`` — all in place, preserving the
        original cross-block sharing of those accumulators.

        Args:
            operator: Transformer operator to clone and fit.
            dataset: Source dataset (for wavelength extraction).
            context: Execution context (for persistence).
            runtime_context: Runtime context (for persistence).
            mode: Execution mode; artifacts are persisted only when "train".
            operator_name: Operator class name (for artifact naming / wavelengths).
            n_sources: Number of data sources.
            n_processings: Number of processings per source.
            fit_data: List of per-source 3D fit arrays.
            y_fit: Optional target values for supervised fitting.
            needs_wavelengths: True, "optional" or False (``_requires_wavelengths``).
            requires_y: Whether the operator needs targets to fit.
            wavelengths_cache: Per-source wavelength cache (mutated).
            fitted_transformers_cache: Per-(source, processing) transformer cache (mutated).
            fitted_transformers: Accumulator of persisted artifacts (mutated).
            fit_ids: Fit row identities when the operator declares Methods inputs.
            declared_inputs: Fit input declarations from the step.
        """
        for source_idx in range(n_sources):
            # Extract wavelengths for this source if needed
            wavelengths = None
            if needs_wavelengths:
                if source_idx not in wavelengths_cache:
                    wavelengths_cache[source_idx] = self._extract_wavelengths(
                        dataset, source_idx, operator_name, required=needs_wavelengths is True
                    )
                wavelengths = wavelengths_cache[source_idx]

            for proc_idx in range(n_processings):
                cache_key = (source_idx, proc_idx)
                transformer = clone(operator)
                fit_proc_data = fit_data[source_idx][:, proc_idx, :]
                fit_kwargs = self._methods_transform_inputs(
                    transformer, dataset, fit_ids, declared_inputs, source_idx, proc_idx,
                ) if fit_ids is not None else {}
                if needs_wavelengths:
                    fit_kwargs["wavelengths"] = wavelengths
                transformer.fit(fit_proc_data, *((y_fit,) if requires_y else ()), **fit_kwargs)
                fitted_transformers_cache[cache_key] = transformer

                # Save a single transformer binary per source/processing (not per sample)
                if mode == "train":
                    artifact = self._persist_transformer(
                        runtime_context=runtime_context,
                        transformer=transformer,
                        name=f"{operator_name}_{source_idx}_{proc_idx}",
                        context=context,
                        source_index=source_idx
                    )
                    fitted_transformers.append(artifact)

    def _transform_sample_aug_batches(
        self,
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        runtime_context: 'RuntimeContext',
        mode: str,
        operator_name: str,
        n_sources: int,
        n_processings: int,
        all_origin_data: list,
        needs_wavelengths: bool | str,
        wavelengths_cache: dict,
        fitted_transformers_cache: dict,
    ) -> list:
        """Batch-transform every (source, processing) of the origin samples.

        In predict/explain mode the transformer is loaded from the artifact
        provider (by name, then by ``proc_idx`` position) and a missing one
        raises ``ValueError``. Otherwise the pre-fitted transformer is taken from
        ``fitted_transformers_cache``. ``wavelengths_cache`` is filled lazily and
        mutated in place (shared with the pre-fit pass).

        Args:
            dataset: Source dataset (for wavelength extraction).
            context: Execution context (for artifact branch path).
            runtime_context: Runtime context (artifact provider / step number).
            mode: Execution mode.
            operator_name: Operator class name (for artifact key / wavelengths).
            n_sources: Number of data sources.
            n_processings: Number of processings per source.
            all_origin_data: Per-source 3D origin arrays.
            needs_wavelengths: True, "optional" or False (``_requires_wavelengths``).
            wavelengths_cache: Per-source wavelength cache (mutated).
            fitted_transformers_cache: Per-(source, processing) transformer cache.

        Returns:
            ``all_transformed`` as ``[source][processing] -> (n_samples, n_features)``.
        """
        all_transformed = []  # List[List[ndarray]]: [source][processing] -> (n_samples, n_features)

        for source_idx in range(n_sources):
            source_transformed = []
            source_data = all_origin_data[source_idx]  # (n_samples, n_processings, n_features)

            # Extract wavelengths for this source if needed (for predict/explain mode)
            wavelengths = None
            if needs_wavelengths:
                if source_idx not in wavelengths_cache:
                    wavelengths_cache[source_idx] = self._extract_wavelengths(
                        dataset, source_idx, operator_name, required=needs_wavelengths is True
                    )
                wavelengths = wavelengths_cache[source_idx]

            for proc_idx in range(n_processings):
                proc_data = source_data[:, proc_idx, :]  # (n_samples, n_features)

                if mode in ["predict", "explain"]:
                    transformer = None
                    artifact_key = f"{operator_name}_{source_idx}_{proc_idx}"

                    # V3: Use artifact_provider for chain-based loading
                    if runtime_context.artifact_provider is not None:
                        step_index = runtime_context.step_number
                        step_artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                            step_index,
                            branch_path=context.selector.branch_path,
                            source_index=source_idx
                        )
                        if step_artifacts:
                            artifacts_dict = dict(step_artifacts)
                            transformer = artifacts_dict.get(artifact_key)
                            # Also try matching by proc_idx position if name doesn't match
                            if transformer is None:
                                artifacts_list = list(step_artifacts)
                                if proc_idx < len(artifacts_list):
                                    _, transformer = artifacts_list[proc_idx]

                    if transformer is None:
                        raise ValueError(f"Transformer for {artifact_key} not found at step {runtime_context.step_number}")
                else:
                    # Use pre-fitted transformer from cache
                    cache_key = (source_idx, proc_idx)
                    transformer = fitted_transformers_cache[cache_key]

                # Batch transform all samples at once
                transformed_data = transformer.transform(proc_data, wavelengths=wavelengths) if needs_wavelengths else transformer.transform(proc_data)
                transformed_data = normalize_transform_output(transformed_data, operator_name)
                source_transformed.append(transformed_data)

            all_transformed.append(source_transformed)

        return all_transformed

    @staticmethod
    def _insert_augmented_samples(
        dataset: 'SpectroDataset',
        all_transformed: list,
        n_sources: int,
        target_sample_ids: Any,
        operator_name: str,
    ) -> None:
        """Stack transformed batches into 3D arrays and batch-insert augmented samples.

        Single source produces one 3D array; multi-source produces a list of 3D
        arrays. One index dict per target sample (partition "train", the origin
        sample id, and the augmentation operator name) is built, then a single
        ``add_samples_batch`` insert is performed (O(N) instead of O(N²)).

        Args:
            dataset: Target dataset to mutate.
            all_transformed: ``[source][processing] -> (n_samples, n_features)``.
            n_sources: Number of data sources.
            target_sample_ids: Ordered ids of the origin samples.
            operator_name: Operator class name (recorded as augmentation tag).
        """
        # Build 3D arrays for batch insertion: (n_samples, n_processings, n_features)
        batch_data: np.ndarray | list[np.ndarray]
        if n_sources == 1:
            # Single source: stack transformed data into 3D array
            # all_transformed[0] is list of (n_samples, n_features) arrays, one per processing
            batch_data = np.stack(all_transformed[0], axis=1)  # (n_samples, n_processings, n_features)
        else:
            # Multi-source: create list of 3D arrays
            batch_data_list: list[np.ndarray] = []
            for source_idx in range(n_sources):
                source_3d = np.stack(all_transformed[source_idx], axis=1)
                batch_data_list.append(source_3d)
            batch_data = batch_data_list

        # Build index dictionaries for all samples
        indexes_list = [
            {
                "partition": "train",
                "origin": sample_id,
                "augmentation": operator_name
            }
            for sample_id in target_sample_ids
        ]

        # Single batch insert - O(N) instead of O(N²)
        dataset.add_samples_batch(data=batch_data, indexes_list=indexes_list)

    def _execute_for_sample_augmentation(
        self,
        operator: Any,
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        runtime_context: 'RuntimeContext',
        mode: str,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
        fit_on_all: bool = False,
        declared_inputs: Any = None,
    ) -> tuple[ExecutionContext, list]:
        """
        Apply transformer to origin samples and add augmented samples.

        Optimized implementation:
        - Batch data fetching: fetches all target samples in one call
        - Single transformer fit: fits transformer once on train/all data, reuses for all samples
        - Batch transform: transforms all samples at once per processing
        - Bulk insert: adds all augmented samples in a loop but with pre-fitted transformer

        Args:
            operator: The transformer operator to apply
            dataset: The dataset to operate on
            context: Execution context
            runtime_context: Runtime context with saver, step info, etc.
            mode: Execution mode ("train", "predict", "explain")
            loaded_binaries: Pre-loaded binaries for predict/explain mode
            prediction_store: Not used
            fit_on_all: If True, fit transformer on all data instead of train only
            declared_inputs: Fit input declarations from the step.
        """
        target_sample_ids = context.metadata.target_samples
        if not target_sample_ids:
            return context, []

        operator_name = operator.__class__.__name__
        fitted_transformers: list[Any] = []
        n_targets = len(target_sample_ids)

        # Check if operator needs wavelengths
        needs_wavelengths = self._needs_wavelengths(operator)
        wavelengths_cache: dict[int, Any] = {}  # Cache wavelengths per source

        # Check if operator requires y (supervised transform)
        requires_y = self._uses_y(operator)

        # Get data for fitting (if not in predict/explain mode) - once for all samples
        fitted_transformers_cache: dict[tuple[int, int], Any] = {}  # Cache fitted transformers per source/processing
        fit_data, y_fit, fit_ids = self._prepare_sample_aug_fit_data(
            dataset, context, mode, fit_on_all, requires_y, operator
        )

        # Batch fetch all target samples at once
        batch_selector = {"sample": list(target_sample_ids)}
        all_origin_data = dataset.x(batch_selector, "3d", concat_source=False, include_augmented=False)

        if not isinstance(all_origin_data, list):
            all_origin_data = [all_origin_data]

        # Determine dimensions - use actual data shape, not target_sample_ids length
        n_sources = len(all_origin_data)
        n_actual_samples = all_origin_data[0].shape[0] if n_sources > 0 else 0
        n_processings = all_origin_data[0].shape[1] if n_sources > 0 else 0

        # Ensure we have the expected number of samples
        if n_actual_samples != n_targets:
            # If mismatch, fallback to original sample-by-sample approach
            # This can happen if some target_sample_ids don't exist or are filtered out
            return self._execute_for_sample_augmentation_sequential(
                operator, dataset, context, runtime_context, mode, loaded_binaries, prediction_store,
                fit_on_all=fit_on_all, declared_inputs=declared_inputs,
            )

        # Pre-fit and cache transformers for each source/processing combination (once!)
        if mode not in ["predict", "explain"] and fit_data:
            self._prefit_sample_aug_transformers(
                operator=operator,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                mode=mode,
                operator_name=operator_name,
                n_sources=n_sources,
                n_processings=n_processings,
                fit_data=fit_data,
                y_fit=y_fit,
                needs_wavelengths=needs_wavelengths,
                requires_y=requires_y,
                wavelengths_cache=wavelengths_cache,
                fitted_transformers_cache=fitted_transformers_cache,
                fitted_transformers=fitted_transformers,
                fit_ids=fit_ids,
                declared_inputs=declared_inputs,
            )

        # Batch transform all samples per source/processing
        # all_origin_data[source_idx] shape: (n_samples, n_processings, n_features)
        all_transformed = self._transform_sample_aug_batches(
            dataset=dataset,
            context=context,
            runtime_context=runtime_context,
            mode=mode,
            operator_name=operator_name,
            n_sources=n_sources,
            n_processings=n_processings,
            all_origin_data=all_origin_data,
            needs_wavelengths=needs_wavelengths,
            wavelengths_cache=wavelengths_cache,
            fitted_transformers_cache=fitted_transformers_cache,
        )

        # OPTIMIZED: Collect all augmented samples, then batch insert
        self._insert_augmented_samples(
            dataset, all_transformed, n_sources, target_sample_ids, operator_name
        )

        return context, fitted_transformers

    def _execute_for_sample_augmentation_sequential(
        self,
        operator: Any,
        dataset: 'SpectroDataset',
        context: ExecutionContext,
        runtime_context: 'RuntimeContext',
        mode: str,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
        fit_on_all: bool = False,
        declared_inputs: Any = None,
    ) -> tuple[ExecutionContext, list]:
        """
        Fallback sequential implementation for sample augmentation.
        Used when batch processing is not possible due to data shape mismatches.

        Args:
            operator: The transformer operator to apply
            dataset: The dataset to operate on
            context: Execution context
            runtime_context: Runtime context with saver, step info, etc.
            mode: Execution mode ("train", "predict", "explain")
            loaded_binaries: Pre-loaded binaries for predict/explain mode
            prediction_store: Not used
            fit_on_all: If True, fit transformer on all data instead of train only
            declared_inputs: Fit input declarations from the step.
        """
        target_sample_ids = context.metadata.target_samples
        if not target_sample_ids:
            return context, []

        operator_name = operator.__class__.__name__
        fitted_transformers: list[Any] = []
        fitted_transformers_cache: dict[tuple[int, int], Any] = {}
        wavelengths_cache: dict[int, Any] = {}  # Cache wavelengths per source

        # Check if operator needs wavelengths
        needs_wavelengths = self._needs_wavelengths(operator)

        # Check if operator requires y (supervised transform)
        requires_y = self._uses_y(operator)

        # Get data for fitting (if not in predict/explain mode)
        fit_data, y_fit, fit_ids = self._prepare_sample_aug_fit_data(
            dataset, context, mode, fit_on_all, requires_y, operator
        )

        # Process each target sample
        for sample_id in target_sample_ids:
            # Get origin sample data (all sources, base samples only)
            origin_selector = {"sample": [sample_id]}
            origin_data = dataset.x(origin_selector, "3d", concat_source=False, include_augmented=False)

            if not isinstance(origin_data, list):
                origin_data = [origin_data]

            # Transform each source
            transformed_sources = []

            for source_idx, source_data in enumerate(origin_data):
                source_2d_list = []

                # Extract wavelengths for this source if needed
                wavelengths = None
                if needs_wavelengths:
                    if source_idx not in wavelengths_cache:
                        wavelengths_cache[source_idx] = self._extract_wavelengths(
                            dataset, source_idx, operator_name, required=needs_wavelengths is True
                        )
                    wavelengths = wavelengths_cache[source_idx]

                for proc_idx in range(source_data.shape[1]):
                    proc_data = source_data[:, proc_idx, :]

                    cache_key = (source_idx, proc_idx)

                    if mode in ["predict", "explain"]:
                        transformer = None
                        artifact_key = f"{operator_name}_{source_idx}_{proc_idx}"

                        # V3: Use artifact_provider for chain-based loading
                        if runtime_context.artifact_provider is not None:
                            step_index = runtime_context.step_number
                            step_artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                                step_index,
                                branch_path=context.selector.branch_path,
                                source_index=source_idx
                            )
                            if step_artifacts:
                                artifacts_dict = dict(step_artifacts)
                                transformer = artifacts_dict.get(artifact_key)
                                # Also try matching by proc_idx position if name doesn't match
                                if transformer is None:
                                    artifacts_list = list(step_artifacts)
                                    if proc_idx < len(artifacts_list):
                                        _, transformer = artifacts_list[proc_idx]

                        if transformer is None:
                            raise ValueError(f"Transformer for {artifact_key} not found at step {runtime_context.step_number}")
                    elif cache_key in fitted_transformers_cache:
                        # Reuse already fitted transformer
                        transformer = fitted_transformers_cache[cache_key]
                    else:
                        transformer = clone(operator)
                        if fit_data:
                            fit_proc_data = fit_data[source_idx][:, proc_idx, :]
                            fit_kwargs = self._methods_transform_inputs(
                                transformer, dataset, fit_ids, declared_inputs, source_idx, proc_idx,
                            ) if fit_ids is not None else {}
                            if needs_wavelengths:
                                fit_kwargs["wavelengths"] = wavelengths
                            transformer.fit(fit_proc_data, *((y_fit,) if requires_y else ()), **fit_kwargs)
                        fitted_transformers_cache[cache_key] = transformer

                        # Save transformer binary once
                        if mode == "train":
                            artifact = self._persist_transformer(
                                runtime_context=runtime_context,
                                transformer=transformer,
                                name=f"{operator_name}_{source_idx}_{proc_idx}",
                                context=context,
                                source_index=source_idx
                            )
                            fitted_transformers.append(artifact)

                    transformed_data = transformer.transform(proc_data, wavelengths=wavelengths) if needs_wavelengths else transformer.transform(proc_data)
                    transformed_data = normalize_transform_output(transformed_data, operator_name)
                    source_2d_list.append(transformed_data)

                source_3d = np.stack(source_2d_list, axis=1)
                transformed_sources.append(source_3d)

            # Build index dictionary for the augmented sample
            index_dict = {
                "partition": "train",
                "origin": sample_id,
                "augmentation": operator_name
            }

            data_to_add = transformed_sources[0][0, :, :] if len(transformed_sources) == 1 else [src[0, :, :] for src in transformed_sources]

            dataset.add_samples(data=data_to_add, indexes=index_dict)

        return context, fitted_transformers

    @staticmethod
    def _is_stateless(operator: Any) -> bool:
        """Trust only the operator owner's declaration of row-independent fit state."""
        from nirs4all.pipeline.config.component_serialization import _methods_descriptor

        descriptor = _methods_descriptor(operator)
        if descriptor is not None:
            # Width-only state records schema, without statistics from fit rows.
            return descriptor["state_format"] in ("", "width")
        if getattr(operator, "_stateless", False) is True:
            return True
        tags = getattr(operator, "__sklearn_tags__", None)
        if callable(tags):
            return not tags().requires_fit
        # Older scikit-learn versions use dictionary tags.
        legacy_tags = getattr(operator, "_get_tags", None)
        values = legacy_tags() if callable(legacy_tags) else {}
        return values.get("requires_fit", True) is False or values.get("stateless", False) is True

    @staticmethod
    def _compute_operator_params_hash(operator: Any) -> str:
        """Compute a deterministic hash of an operator's constructor parameters.

        Uses sklearn's ``get_params(deep=False)`` to obtain the parameter
        dict, then hashes a sorted canonical string representation.

        Args:
            operator: A sklearn-compatible estimator.

        Returns:
            Hex string hash of the operator parameters.
        """
        import hashlib
        params = {}
        if hasattr(operator, 'get_params'):
            params = operator.get_params(deep=False)
        # Build a canonical sorted string of (key, repr(value)) pairs
        canonical = ";".join(f"{k}={repr(v)}" for k, v in sorted(params.items()))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def _fit_cache_hash(
        self, operator: Any, dataset: 'SpectroDataset', context: ExecutionContext, fit_on_all: bool = False,
        fit_inputs: dict[str, Any] | None = None,
    ) -> str:
        """Identify the operator parameters, data and fitting cohort used by a cached fit."""
        if operator is None:
            return str(dataset.content_hash())
        from joblib import hash as joblib_hash
        if fit_inputs is not None:
            return str(joblib_hash((self._fit_cache_hash(operator, dataset, context, fit_on_all), fit_inputs)))
        if self._is_stateless(operator):
            return self._compute_operator_params_hash(operator)
        return str(joblib_hash((
            operator.get_params(deep=True), dataset.content_hash(), fit_on_all,
            context.custom.get("sample_partition"), context.custom.get("cv_fit_indices"),
        )))

    def _try_cache_lookup(
        self,
        runtime_context: 'RuntimeContext',
        context: ExecutionContext,
        dataset: 'SpectroDataset',
        operator_name: str,
        source_index: int,
        operator: Any = None,
        fit_on_all: bool = False,
        fit_inputs: dict[str, Any] | None = None,
    ) -> Any | None:
        """Check the artifact registry for a previously fitted transformer with the same chain and data.

        Builds the chain path that ``_persist_transformer`` would produce
        and queries the registry's (chain_path, data_hash) index.  If a
        matching artifact is found, the fitted transformer is loaded and
        returned.

        Stateful fits include constructor parameters, input content, fit_on_all
        and cohort selection in their cache identity. Stateless operators
        (``_stateless = True``) use only their parameter hash, because their
        fitted state is independent of training data.

        Args:
            runtime_context: Runtime context with artifact registry.
            context: Execution context with branch information.
            dataset: Current dataset (used to compute content hash).
            operator_name: Class name of the operator.
            source_index: Source index for multi-source transformers.
            operator: Operator instance whose constructor parameters identify the fit.
            fit_on_all: Whether the fitting cohort includes every partition.

        Returns:
            The loaded fitted transformer if a cache hit occurs, or ``None``.
        """
        registry = runtime_context.artifact_registry
        if registry is None:
            return None

        # Build the chain path that _persist_transformer would create
        # (mirrors the logic there, without actually registering)
        step_index = runtime_context.step_number
        branch_path = context.selector.branch_path or []

        # Peek at the processing counter without incrementing
        substep_index = runtime_context.processing_counter

        from nirs4all.pipeline.storage.artifacts.operator_chain import OperatorChain, OperatorNode

        if runtime_context.trace_recorder is not None:
            current_chain = runtime_context.trace_recorder.current_chain()
        else:
            pipeline_id = getattr(runtime_context, "pipeline_uid", None) or runtime_context.pipeline_name or "unknown"
            current_chain = OperatorChain(pipeline_id=pipeline_id)

        transformer_node = OperatorNode(
            step_index=step_index,
            operator_class=operator_name,
            branch_path=branch_path,
            source_index=source_index,
            fold_id=None,
            substep_index=substep_index,
        )

        artifact_chain = current_chain.append(transformer_node)
        chain_path = artifact_chain.to_path()

        # For stateless operators, use params hash instead of data hash
        stateless = operator is not None and self._is_stateless(operator)
        lookup_hash = self._fit_cache_hash(operator, dataset, context, fit_on_all, fit_inputs)

        # Lookup
        record = registry.get_by_chain_and_data(chain_path, lookup_hash)
        if record is None:
            return None

        # Verify the record is for the same operator class
        if record.class_name != operator_name:
            return None

        # Load the fitted transformer
        try:
            transformer = registry.load_artifact(record)
        except Exception as exc:
            logger.debug("Cache hit but failed to load artifact %s: %s", record.artifact_id, exc)
            return None

        cache_type = "stateless params" if stateless else "data hash"
        logger.info(
            "Cache hit: reusing fitted %s from chain %s (%s match)",
            operator_name,
            chain_path,
            cache_type,
        )
        return transformer

    def _persist_transformer(
        self,
        runtime_context: 'RuntimeContext',
        transformer: Any,
        name: str,
        context: ExecutionContext,
        source_index: int | None = None,
        processing_index: int | None = None,
        input_data_hash: str | None = None,
        format_hint: str = "sklearn",
    ) -> Any:
        """Persist fitted transformer using V3 chain-based artifact registry.

        Uses artifact_registry.register() with V3 chain-based identification
        for complete execution path tracking, including multi-source support.

        Args:
            runtime_context: Runtime context with saver/registry instances.
            transformer: Fitted transformer to persist.
            name: Operator name for the transformer (e.g., "StandardScaler_3").
            context: Execution context with branch information.
            source_index: Source index for multi-source transformers.
            processing_index: Index of processing within source (for multi-processing steps).
            input_data_hash: Optional fitting identity for check-before-fit cache lookups.
            format_hint: Serialization format, including joblib for named tuple values.

        Returns:
            ArtifactRecord with V3 chain-based metadata.
        """
        # Use artifact registry (V3 system)
        if runtime_context.artifact_registry is not None:
            registry = runtime_context.artifact_registry
            pipeline_id = getattr(runtime_context, "pipeline_uid", None) or runtime_context.pipeline_name or "unknown"
            step_index = runtime_context.step_number
            branch_path = context.selector.branch_path or []

            # Use processing_index for substep_index to ensure unique artifact IDs
            # for each processing within a source. This is critical for multi-source
            # pipelines with feature augmentation where multiple transformers are
            # fit per source. Falls back to substep_number for branch contexts.
            if processing_index is not None:
                substep_index = processing_index
            elif runtime_context.substep_number >= 0:
                substep_index = runtime_context.substep_number
            else:
                substep_index = None

            # V3: Build operator chain for this artifact
            from nirs4all.pipeline.storage.artifacts.operator_chain import OperatorChain, OperatorNode

            # Get the current chain from trace recorder or build new one
            current_chain = runtime_context.trace_recorder.current_chain() if runtime_context.trace_recorder is not None else OperatorChain(pipeline_id=pipeline_id)

            # Create node for this transformer with source_index for multi-source
            transformer_node = OperatorNode(
                step_index=step_index,
                operator_class=transformer.__class__.__name__,
                branch_path=branch_path,
                source_index=source_index,
                fold_id=None,  # Transformers are shared across folds
                substep_index=substep_index,
            )

            # Build chain path for this artifact
            artifact_chain = current_chain.append(transformer_node)
            chain_path = artifact_chain.to_path()

            # Generate V3 artifact ID using chain
            artifact_id = registry.generate_id(chain_path, None, pipeline_id)

            # Register artifact with V3 chain tracking
            record = registry.register(
                obj=transformer,
                artifact_id=artifact_id,
                artifact_type=ArtifactType.TRANSFORMER,
                format_hint=format_hint,
                custom_name=name,
                chain_path=chain_path,
                source_index=source_index,
            )

            # Populate cache-key index for check-before-fit lookups
            if input_data_hash:
                from nirs4all.pipeline.storage.artifacts.operator_chain import compute_chain_hash
                chain_path_hash = compute_chain_hash(chain_path)
                registry._by_chain_and_data[(chain_path_hash, input_data_hash)] = artifact_id

            # Record artifact in execution trace with V3 chain info
            runtime_context.record_step_artifact(
                artifact_id=artifact_id,
                is_primary=False,  # Transformers are not primary artifacts
                fold_id=None,
                chain_path=chain_path,
                branch_path=branch_path,
                source_index=source_index,
                metadata={"class_name": transformer.__class__.__name__, "name": name}
            )

            return record

        # No registry available - skip persistence (for unit tests)
        # In production, artifact_registry should always be set by the runner
        return None
