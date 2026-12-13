"""Step runner for executing individual pipeline steps."""
from typing import Any, Optional

from nirs4all.core.logging import get_logger
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.config.context import ExecutionContext
from nirs4all.pipeline.execution.result import ArtifactMeta, StepResult
from nirs4all.pipeline.steps.parser import ParsedStep, StepParser, StepType
from nirs4all.pipeline.steps.router import ControllerRouter

logger = get_logger(__name__)

class StepRunner:
    """Executes a single pipeline step.

    Handles:
    - Step parsing (delegates to StepParser)
    - Controller selection (delegates to ControllerRouter)
    - Controller execution
    - Binary loading/saving for this step

    Attributes:
        parser: Parses step configuration
        router: Routes to appropriate controller
        verbose: Verbosity level
        mode: Execution mode (train/predict/explain)
    """

    def __init__(
        self,
        parser: StepParser | None = None,
        router: ControllerRouter | None = None,
        verbose: int = 0,
        mode: str = "train",
        show_spinner: bool = True,
        plots_visible: bool = False,
        figure_refs: list[Any] | None = None,
    ):
        """Initialize step runner.

        Args:
            parser: Step parser (creates new if None)
            router: Controller router (creates new if None)
            verbose: Verbosity level
            mode: Execution mode (train/predict/explain)
            show_spinner: Whether to show spinner for long operations
            plots_visible: Whether to display plots
            figure_refs: Shared figure references for deferred display
        """
        self.parser = parser or StepParser()
        self.router = router or ControllerRouter()
        self.verbose = verbose
        self.mode = mode
        self.show_spinner = show_spinner
        self.plots_visible = plots_visible
        self._figure_refs = figure_refs if figure_refs is not None else []

    def execute(
        self,
        step: Any,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,  # RuntimeContext
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Predictions | None = None
    ) -> StepResult:
        """Execute a single pipeline step.

        Args:
            step: Raw step configuration
            dataset: Dataset to process
            context: Execution context
            runtime_context: Runtime infrastructure context
            loaded_binaries: Pre-loaded artifacts for this step
            prediction_store: Prediction store for accumulating results

        Returns:
            StepResult with updated context and artifacts

        Raises:
            RuntimeError: If step execution fails
        """
        # Parse the step
        parsed_step = self.parser.parse(step)

        # Handle None/skip steps (e.g., from _or_: [None, SNV(), ...] generator syntax)
        if parsed_step.metadata.get("skip", False):
            step_num = context.state.step_number if context and context.state else "?"
            logger.debug(f"Step {step_num}: None operator selected by generator, skipping (this is normal for _or_/_cartesian_ with None option).")
            return StepResult(updated_context=context, artifacts=[])

        # Handle subpipelines (nested lists)
        if parsed_step.step_type == StepType.SUBPIPELINE:
            substeps = parsed_step.metadata["steps"]
            current_context = context
            all_artifacts = []

            # In predict mode, check if we should only execute a specific substep
            # This is critical for subpipelines with multiple models like [JaxMLPRegressor, nicon]
            # where we want to run only the model that was selected as best during training
            #
            # IMPORTANT: Only apply target_sub_index filtering for MODEL subpipelines.
            # For TRANSFORMER subpipelines (e.g., from feature_augmentation like [SNV, SG]),
            # all substeps must execute because they represent parallel feature channels.
            target_sub_index = None
            if (self.mode in ("predict", "explain") and
                runtime_context and
                hasattr(runtime_context, 'artifact_provider') and
                runtime_context.artifact_provider is not None and
                hasattr(runtime_context.artifact_provider, 'target_sub_index')):
                # Only use target_sub_index filtering if this subpipeline contains models
                # Check if any substep is a model by parsing and routing
                has_model_substep = self._subpipeline_contains_model(substeps)
                if has_model_substep:
                    target_sub_index = runtime_context.artifact_provider.target_sub_index

            # Track substep index for artifact ID uniqueness
            for substep_idx, substep in enumerate(substeps):
                # In predict mode with target_sub_index, skip substeps that don't match
                if target_sub_index is not None and substep_idx != target_sub_index:
                    logger.debug(f"Skipping substep {substep_idx} (target is {target_sub_index})")
                    continue

                # Update runtime_context substep_number for each substep
                if runtime_context:
                    runtime_context.substep_number = substep_idx

                result = self.execute(
                    step=substep,
                    dataset=dataset,
                    context=current_context,
                    runtime_context=runtime_context,
                    loaded_binaries=loaded_binaries,
                    prediction_store=prediction_store
                )
                current_context = result.updated_context
                all_artifacts.extend(result.artifacts)

            # Reset substep_number after processing subpipeline
            if runtime_context:
                runtime_context.substep_number = -1

            return StepResult(updated_context=current_context, artifacts=all_artifacts)

        # Route to controller
        controller = self.router.route(parsed_step, step)

        operator_name = (
            parsed_step.operator.__class__.__name__
            if parsed_step.operator is not None
            else ""
        )
        controller_name = controller.__class__.__name__

        if parsed_step.operator is not None:
            logger.debug(f"Executing controller {controller_name} with operator {operator_name}")
        else:
            logger.debug(f"Executing controller {controller_name} without operator")

        # Check if controller supports prediction mode
        if (self.mode == "predict" or self.mode == "explain") and not controller.supports_prediction_mode():
            logger.warning(
                f"Controller {controller.__class__.__name__} "
                f"does not support prediction mode, skipping step"
            )
            return StepResult(updated_context=context, artifacts=[])

        from nirs4all.pipeline.execution.fitted import prepare_fitted_input

        fitted_input = prepare_fitted_input(dataset, context, runtime_context)
        from nirs4all.pipeline.execution.preprocessing import observe_feature_step

        if (self.mode in ("predict", "explain") or getattr(runtime_context, "_cv_planning", False)) and observe_feature_step(step, dataset, context, runtime_context):
            return StepResult(updated_context=context, artifacts=[])
        previous_container = getattr(runtime_context, "_cv_container", False)
        if runtime_context is not None and parsed_step.keyword in ("feature_augmentation", "concat_transform"):
            runtime_context._cv_container = True

        # Update context with step metadata
        if parsed_step.keyword:
            context = context.with_metadata(keyword=parsed_step.keyword)

        # Capture shape before execution for change logging
        shape_before = (dataset.num_samples, dataset.num_features)

        replay = None
        if self.mode == "train" and runtime_context is not None and runtime_context.artifact_registry is not None:
            from nirs4all.pipeline.execution.preprocessing import PreprocessingReplay, feature_step
            if feature_step(step)[0]:
                replay = PreprocessingReplay.capture(dataset, context)
                replay.steps = [(runtime_context.step_number, step)]

        # Execute controller
        try:
            controller_result = controller.execute(
                step_info=parsed_step,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                source=-1,
                mode=self.mode,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store
            )

            # Controllers return either (context, artifacts) or (context, StepOutput)
            if not isinstance(controller_result, tuple) or len(controller_result) != 2:
                raise RuntimeError(
                    "Controller returned an invalid result format. "
                    "Expected (context, artifacts|StepOutput)."
                )

            updated_context, output_data = controller_result

            # Tuple producers must register while their own branch/substep trace
            # is active, before an enclosing controller completes its trace.
            if isinstance(output_data, list) and any(isinstance(a, tuple) and len(a) >= 2 for a in output_data):
                from nirs4all.pipeline.execution.executor import PipelineExecutor
                executor = PipelineExecutor(self, save_artifacts=runtime_context.save_artifacts)
                executor.step_number = runtime_context.step_number
                output_data = executor._process_step_artifacts(output_data, runtime_context=runtime_context,
                                                              context=updated_context, replay=replay)

            if fitted_input is not None:
                from nirs4all.controllers.models.base_model import BaseModelController
                from nirs4all.controllers.models.meta_model import MetaModelController
                from nirs4all.pipeline.execution.fitted import capture_fitted_step

                capture_fitted_step(
                    step, dataset, context, updated_context, runtime_context,
                    prediction_store, output_data, fitted_input, replay,
                    is_model=isinstance(controller, BaseModelController), is_meta=isinstance(controller, MetaModelController),
                )

            # Log shape changes
            shape_after = (dataset.num_samples, dataset.num_features)
            if shape_before != shape_after:
                step_label = operator_name or controller_name
                logger.warning(f"{step_label}: shape {shape_before} -> {shape_after}")

            # Check if output_data is StepOutput or list of artifacts
            from nirs4all.pipeline.execution.result import StepOutput

            if isinstance(output_data, StepOutput):
                return StepResult(
                    updated_context=updated_context,
                    artifacts=output_data.artifacts,
                    outputs=output_data.outputs
                )

            # output_data is a list of artifacts
            return StepResult(
                updated_context=updated_context,
                artifacts=output_data or [],
                outputs=[]
            )

        except Exception as e:
            raise RuntimeError(f"Step execution failed: {str(e)}") from e
        finally:
            if runtime_context is not None:
                runtime_context._cv_container = previous_container
            # Reset ephemeral metadata flags to prevent leakage between steps
            context.metadata.reset_ephemeral_flags()

    def _subpipeline_contains_model(self, substeps: list) -> bool:
        """Check if a subpipeline contains any model substeps.

        This is used to determine whether target_sub_index filtering should
        be applied during prediction. Model subpipelines (e.g., [model1, model2])
        need filtering to run only the best model. Transformer subpipelines
        (e.g., [SNV, SavGol] from feature_augmentation) need to run all substeps.

        Args:
            substeps: List of substep configurations

        Returns:
            True if any substep is a model, False otherwise
        """
        from nirs4all.controllers.models.base_model import BaseModelController

        for substep in substeps:
            parsed = self.parser.parse(substep)
            if parsed.metadata.get("skip", False):
                continue

            # Check if this substep would route to a model controller
            try:
                controller = self.router.route(parsed, substep)
                if isinstance(controller, BaseModelController):
                    return True
            except Exception:
                # If routing fails, assume it's not a model
                pass

        return False
