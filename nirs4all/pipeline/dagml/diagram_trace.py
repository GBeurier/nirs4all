"""Opt-in geometry from the in-process DAG's actual REFIT calls."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TraceNode:
    node_id: str
    label: str
    kind: str
    branch: str | None


@dataclass(frozen=True)
class TraceEdge:
    source: str
    source_port: str
    target: str
    target_port: str
    requires_oof: bool


@dataclass
class DiagramTrace:
    """One graph and one measured REFIT variant, with no data values."""

    nodes: list[TraceNode] = field(default_factory=list)
    edges: list[TraceEdge] = field(default_factory=list)
    source_axes_cm1: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fold_count: int = 0
    variant_id: str | None = None
    completed: bool = False
    shapes: dict[tuple[str, str], tuple[tuple[int, ...], tuple[int, ...] | None]] = field(default_factory=dict)
    prediction_axes: dict[tuple[str, str], tuple[tuple[str, str, str], ...]] = field(default_factory=dict)

    def open(self, graph: dict[str, Any], dsl: dict[str, Any], envelope: dict[str, Any]) -> None:
        if self.nodes:
            raise ValueError("Measured diagrams require one in-process DAG graph per capture")
        if not any(edge["contract"].get("requires_oof") for edge in graph["edges"]):
            raise ValueError("Measured diagrams currently require an in-process OOF stacking graph")
        for node in graph["nodes"]:
            operator = node["operator"]
            ref = (operator.get("class") or operator.get("ref")) if isinstance(operator, dict) else operator
            params = node.get("params", {})
            label = str(ref).rsplit(".", 1)[-1]
            if label == "PreprocessingPipeline":
                steps = params.get("steps", [])
                if len(steps) == 1 and isinstance(steps[0].get("class"), str):
                    label = steps[0]["class"].rsplit(".", 1)[-1]
                else:
                    label = str(params.get("name", label))
            elif "n_components" in params:
                label = f"{label} ({params['n_components']})"
            self.nodes.append(TraceNode(node["id"], label, node["kind"], node.get("metadata", {}).get("dsl_branch")))
        for edge in graph["edges"]:
            source, target = edge["source"], edge["target"]
            self.edges.append(TraceEdge(
                source["node_id"], source["port_name"], target["node_id"], target["port_name"],
                edge["contract"].get("requires_oof", False),
            ))
        self.source_axes_cm1 = {source: tuple(axis) for source, axis in envelope.get("_host_feature_axes", {}).items() if axis}
        fold_set = (dsl.get("split_invocation") or {}).get("fold_set") or {}
        self.fold_count = len(fold_set.get("folds", []))

    def record(
        self, task: dict[str, Any], node_id: str, view: str, x_shape: tuple[int, ...],
        y_shape: tuple[int, ...] | None = None,
    ) -> None:
        variant = task.get("variant_id") or "base"
        if self.variant_id is not None and variant != self.variant_id:
            raise ValueError("Measured diagrams require one REFIT variant per capture")
        self.variant_id = variant
        measurement = self.shapes.setdefault((node_id, view), (x_shape, y_shape))
        if measurement != (x_shape, y_shape):
            raise ValueError(f"Measured diagram has multiple shapes for {node_id!r} in the {view!r} view")

    def model_call(
        self, task: dict[str, Any], view: str, estimator: Any, upstream_ids: Sequence[str], x: Any,
        invoke: Callable[..., Any], *args: Any, **kwargs: Any,
    ) -> Any:
        """Insert temporary identity probes at existing sklearn boundaries."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer

        from .source_steps import SourceSteps

        node_id = task["node_plan"]["node_id"]
        if not upstream_ids:
            output = invoke(x, *args, **kwargs)
            self.record(task, node_id, view, tuple(x.shape), tuple(output.shape) if view == "test" else None)
            return output
        parts = [part for _, part in estimator.steps[:-1]] if type(estimator) is Pipeline else []
        sizes = [len(part.chains[0]) if isinstance(part := getattr(step, "operator", step), SourceSteps) else 1 for step in parts]
        if sum(sizes) != len(upstream_ids):
            raise ValueError("Measured diagrams require a direct dense preprocessing chain")

        boundaries: list[tuple[int, ...]] = []

        def measure(values: Any) -> Any:
            boundaries.append(tuple(values.shape))
            return values

        original = estimator.steps
        estimator.steps = [
            item
            for index, step in enumerate(original)
            for item in ((f"n4a_trace_{index}", FunctionTransformer(measure)), step)
        ]
        try:
            output = invoke(x, *args, **kwargs)
            fitted = estimator.steps[1::2]
        finally:
            estimator.steps = original
        estimator.steps = fitted
        if len(boundaries) != len(original):
            raise ValueError("Measured diagram did not observe every preprocessing boundary")
        for index, (_, part) in reversed(list(enumerate(estimator.steps[:-1]))):
            if isinstance(part := getattr(part, "operator", part), SourceSteps):
                boundaries[index + 1:index + 2] = [(boundaries[index][0], width) for width in part.step_widths_]
        for index, upstream_id in enumerate(upstream_ids):
            self.record(task, upstream_id, view, boundaries[index], boundaries[index + 1])
        self.record(task, node_id, view, boundaries[-1], tuple(output.shape) if view == "test" else None)
        return output

    def fusion(
        self, task: dict[str, Any], view: str, features: Any, specs: list[dict[str, Any]], predicted: Any = None,
    ) -> None:
        node_id = task["node_plan"]["node_id"]
        axes = tuple(
            (spec["producer_node"], spec.get("source_port", "oof"), target)
            for spec in specs for target in spec["target_names"]
        )
        if len(axes) != features.shape[1]:
            raise ValueError("Measured diagram requires one meta column per observed prediction target")
        self.prediction_axes[node_id, view] = axes
        self.record(task, node_id, view, tuple(features.shape), tuple(predicted.shape) if predicted is not None else None)


_ACTIVE_DIAGRAM: ContextVar[DiagramTrace | None] = ContextVar("active_dag_diagram", default=None)


@contextmanager
def capture_dag_trace() -> Iterator[DiagramTrace]:
    """Capture measured geometry during one in-process DAG-ML stacking run."""
    trace = DiagramTrace()
    token = _ACTIVE_DIAGRAM.set(trace)
    try:
        yield trace
    finally:
        _ACTIVE_DIAGRAM.reset(token)


def active_diagram_trace() -> DiagramTrace | None:
    return _ACTIVE_DIAGRAM.get()
