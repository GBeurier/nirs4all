"""Identify residual model steps for the SDK controller registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.operators.models.residual import ResidualModel

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep


@register_controller
class ResidualModelController(OperatorController):
    """Recognize residual combinations before their individual framework controllers."""

    priority = 5

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        if isinstance(operator, ResidualModel):
            return True
        if keyword == "residual":
            return True
        return isinstance(step, dict) and isinstance(step.get("model"), ResidualModel)

    @classmethod
    def use_multi_source(cls) -> bool:
        return False

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        return True

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: RuntimeContext,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None,
    ) -> tuple[ExecutionContext, Any]:
        """Require DAG-ML to schedule the base model and residual learner together."""
        raise NotImplementedError("Use nirs4all.run to schedule ResidualModel training and selection through DAG-ML.")
