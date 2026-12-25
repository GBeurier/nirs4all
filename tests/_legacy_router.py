"""Private controller registry for reproducing historical execution in tests."""

from copy import copy
from typing import Any

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.data.branch import BranchController as RegisteredBranch
from nirs4all.controllers.data.merge import MergeController as RegisteredMerge
from nirs4all.controllers.models.base_model import BaseModelController
from nirs4all.controllers.models.meta_model import MetaModelController as RegisteredMeta
from nirs4all.controllers.models.residual_model import ResidualModelController as RegisteredResidual
from nirs4all.controllers.models.sklearn_model import SklearnModelController as RegisteredSklearn
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps.router import ControllerRouter
from tests._legacy_controllers.branch import BranchController as SeparationBranchController
from tests._legacy_controllers.merge import MergeController
from tests._legacy_model import LegacyBaseModelController, MetaModelController, SklearnModelController
from tests._legacy_residual import ResidualModelController
from tests._legacy_splitters import FoldFileLoaderController, legacy_splitter


class BranchController(SeparationBranchController):
    """Preserve each source projection, including passthroughs with no child steps."""

    def _execute_single_source(
        self,
        src_idx: int,
        src_name: str,
        source_steps: dict[str, Any],
        n_sources: int,
        current_processing: list,
        initial_context: ExecutionContext,
        context: ExecutionContext,
        recorder: Any,
        initial_chain: Any,
        dataset: SpectroDataset,
        runtime_context: RuntimeContext,
        mode: str,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
    ) -> tuple[dict[str, Any], list, list[str] | None]:
        from nirs4all.pipeline.execution.fitted import FittedNode

        parent = initial_context.custom.get("_fitted_input")
        if parent is not None:
            if src_idx == 0:
                # Later sources can see widths changed by earlier transformations.
                values = dataset.x(initial_context.selector, layout="2d", concat_source=False)
                sources = values if isinstance(values, list) else [values]
                initial_context.custom["_fitted_source_widths"] = tuple(source.shape[1] for source in sources)
            source = FittedNode("source", (parent,), {
                "index": src_idx, "source_id": src_name, "widths": initial_context.custom["_fitted_source_widths"],
            })
            # The controller deep-copies this context before executing the branch.
            initial_context = copy(initial_context)
            initial_context.custom = {**initial_context.custom, "_fitted_input": source}
        return super()._execute_single_source(
            src_idx, src_name, source_steps, n_sources, current_processing, initial_context, context,
            recorder, initial_chain, dataset, runtime_context, mode, loaded_binaries, prediction_store,
        )


def _witness(controller: type[OperatorController]) -> type[OperatorController]:
    if controller is RegisteredBranch:
        return BranchController
    if controller is RegisteredMerge:
        return MergeController
    if controller is RegisteredResidual:
        return ResidualModelController
    if controller is RegisteredMeta:
        return MetaModelController
    if controller is RegisteredSklearn:
        return SklearnModelController
    if issubclass(controller, BaseModelController):
        # Share the real backend primitives, with a private fold loop
        # that uses each framework's preferred layout.
        return type(controller.__name__, (controller, LegacyBaseModelController), {})
    return legacy_splitter(controller)


class LegacyControllerRouter(ControllerRouter):
    """Use a private registry without changing controller discovery in production."""

    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        self.registry = [*map(_witness, self.registry), FoldFileLoaderController]
