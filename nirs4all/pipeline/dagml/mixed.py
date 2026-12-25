"""Python operators over identity-keyed views borrowed from Core's feature store."""

from __future__ import annotations

from typing import Any

import numpy as np

from .operator_failure import call_operator
from .resolver import MaterializationResolver


def matrix_bytes(values: Any) -> tuple[Any, ...]:
    """Row-major little-endian doubles, rows and columns: an independent copy, for any memory order and numeric type."""
    x = np.asarray(values, dtype="<f8")
    return x.tobytes(), *x.shape


class _EdgeResolver(MaterializationResolver):
    search_edges: list[dict[str, Any]] = []

    def __init__(self, base: MaterializationResolver, partitions: list[Any]) -> None:
        super().__init__(base._dataset, base._identity)
        self.rows = {key: row for ids, values, width in partitions for key, row in zip(ids, np.asarray(values).reshape(-1, width), strict=True)}

    def expand_with_augmented_children(self, observation_ids: list[str], fold_label: str | None = None) -> list[str]:
        ids = super().expand_with_augmented_children(observation_ids, fold_label)
        return [key for key in ids if key in self.rows]

    def resolve_features(self, observation_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        return {"feature_set_id": "x", "observation_ids": observation_ids, "values": np.asarray([self.rows[key] for key in observation_ids])}

    def resolve_feature_blocks(self, observation_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        return {"feature_set_id": "x", "observation_ids": observation_ids, "blocks": [np.asarray([self.rows[key] for key in observation_ids])]}

    def resolve_source_block(self, observation_ids: list[str], source_index: int, **kwargs: Any) -> dict[str, Any]:
        """A search starts from the values of the source: it fits the steps before the model again in each inner fold."""
        return MaterializationResolver(self._dataset, self._identity).resolve_source_block(observation_ids, source_index, **kwargs)


class HostOperators:
    """Invoke only the scheduled host node. Upstream features are already fitted."""

    def __init__(self, graph: dict[str, Any], resolver: MaterializationResolver, fold_set: dict[str, Any] | None = None) -> None:
        # As on the host lane: classifiers read the folds to know if they vote, AOM models use them when the step asks for it.
        self.nodes = {node["id"]: {**node, "metadata": {**(node.get("metadata") or {}), "nirs4all_pipeline_fold_set": fold_set}} for node in graph["nodes"]}
        self.edges = graph["edges"]
        self.resolver = resolver
        self.transforms: dict[tuple[str, str], Any] = {}
        self.refits: list[tuple[str, str, dict[str, Any]]] = []
        self.store: dict[Any, Any] = {}
        self.calls = 0

    def __call__(self, task: dict[str, Any], fit: Any, validation: Any, test: Any, columns: list[str] | None) -> Any:
        from .in_process_runner import _capture_refit_artifacts, run_node
        from .node_runner import _FittedXChain

        self.calls += 1
        # Core resolved these handles. run_node selects fitting rows from
        # the training view and predicts each companion by its scheduled IDs.
        task = {**task, "input_handles": {}}
        node_id = task["node_plan"]["node_id"]
        variant = task.get("variant_id") or "base"
        for view in task["data_views"].values():
            if view.get("partition") in ("fold_train", "full_train"):
                view["sample_ids"] = [key for key in fit[0] if key not in self.resolver._augmented_observation_ids]
            axes = view.get("extra", {}).get("feature_axes")
            if axes:
                if columns is None:
                    view["extra"].pop("feature_axes")
                elif len(axes) == 1:
                    key = next(iter(axes))
                    view["extra"]["feature_axes"] = {key: [axes[key][int(c[1:])] for c in columns]}
        resolver = _EdgeResolver(self.resolver, [rows for rows in (fit, validation, test) if rows is not None])
        resolver.search_edges = self.edges
        target = self.nodes[node_id].get("metadata", {}).get("nirs4all_target_transform")
        result = run_node(task, resolver, self.nodes.__getitem__, self.store, [], target)
        if task["phase"] == "REFIT":
            for bundle in _capture_refit_artifacts([result], self.store):
                self.refits.append((node_id, variant, bundle))
        if task["node_plan"]["kind"] != "transform":
            return result, None
        handle = result["outputs"]["x_out"]["handle"]
        chain = self.store.pop(handle)
        if not isinstance(chain, _FittedXChain) or len(chain.steps) != 1:
            raise ValueError("Mixed graph expects one fitted transformer per host node")
        transformer = chain.steps[0]
        if task["phase"] == "REFIT":
            self.transforms[(node_id, variant)] = transformer

        def project(view: Any) -> Any:
            if view is None:
                return None
            _, values, width = view
            return matrix_bytes(call_operator(task, self.store, transformer.transform, np.asarray(values).reshape(-1, width)))

        names = getattr(transformer, "get_feature_names_out", None)
        try:
            aligned = columns is not None and callable(names) and list(names(columns)) == columns
        except AttributeError:  # A scikit-learn pipeline or union with a step that does not name its output.
            aligned = False
        return result, (project(fit), project(validation), project(test), aligned)
