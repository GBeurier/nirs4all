"""The chart steps of the spectra, folds and targets, drawn by Core."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext
    from nirs4all.pipeline.steps.parser import ParsedStep


@register_controller
class DataChartController(OperatorController):
    """Draw the rows of this stage of the pipeline. ``fold_<column>`` colours the folds by a metadata column."""

    priority = 10
    SUPPORTED_KEYWORDS = {
        "chart_2d": "spectra", "2d_chart": "spectra", "chart_3d": "spectra", "3d_chart": "spectra",
        "fold_chart": "folds", "chart_fold": "folds", "y_chart": "targets", "chart_y": "targets",
    }

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        return keyword in cls.SUPPORTED_KEYWORDS or keyword.startswith("fold_")

    @classmethod
    def use_multi_source(cls) -> bool:
        return False  # One picture has the panels of every source.

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        return False

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None,
    ) -> tuple[ExecutionContext, Any]:
        """Return the picture of Core. A visible chart also gets a matplotlib figure for its window."""
        from nirs4all_core import chart

        from nirs4all.data.core_record import core_dataset, core_folds
        from nirs4all.pipeline.execution.result import StepOutput
        from nirs4all.visualization.core_charts import Chart
        from nirs4all.visualization.display import keep_or_close_figures

        if mode in ("predict", "explain"):
            return context, StepOutput()
        step, keyword = step_info.original_step, step_info.keyword
        config = step[keyword] if isinstance(step, dict) and isinstance(step.get(keyword), dict) else {}
        name = self.SUPPORTED_KEYWORDS.get(keyword, "folds")
        options = [] if name == "folds" else ["include_excluded"]
        unknown = sorted(config.keys() - set(options))
        if unknown:
            raise ValueError(f"{keyword} has no option {unknown[0]!r}, only {options}; the step exclusion_chart marks the excluded samples")
        # The spectra are those of the stage. Folds and targets compare all partitions.
        rows = context if name == "spectra" else context.with_partition(None)
        column = None if keyword in self.SUPPORTED_KEYWORDS else keyword.removeprefix("fold_")
        record = core_dataset(dataset, rows, include_excluded=config.get("include_excluded", False), color_column=column)
        drawn = Chart(chart(name, core_folds(dataset.folds), record))
        runner = runtime_context.step_runner
        three = "3d" in keyword
        if runner.plots_visible or three:
            figure = drawn.figure(projection="3d" if three else None)
            image = _png(figure) if three else drawn.png()
            keep_or_close_figures(figure, visible=runner.plots_visible, figure_refs=runner._figure_refs)  # noqa: SLF001
        else:
            image = drawn.png()
        return context, StepOutput(outputs=[(image, name, "png")])


def _png(figure: Any) -> bytes:
    """Core has no 3D drawing, so matplotlib gives the picture of chart_3d."""
    import io

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    return buffer.getvalue()
