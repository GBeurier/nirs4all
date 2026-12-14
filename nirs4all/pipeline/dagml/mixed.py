"""Python operators over identity-keyed views borrowed from Core's feature store."""

from __future__ import annotations

from typing import Any

import numpy as np

from .resolver import MaterializationResolver


class _EdgeResolver(MaterializationResolver):
    def __init__(self, base: MaterializationResolver, partitions: list[Any]) -> None:
        super().__init__(base._dataset, base._identity)
        self.rows = {key: row for ids, values, width in partitions for key, row in zip(ids, np.asarray(values).reshape(-1, width), strict=True)}

    def expand_with_augmented_children(self, observation_ids: list[str], fold_label: str | None = None) -> list[str]:
        ids = super().expand_with_augmented_children(observation_ids, fold_label)
        return [key for key in ids if key in self.rows]

    def resolve_features(self, observation_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        return {"feature_set_id": "x", "observation_ids": observation_ids, "values": [self.rows[key] for key in observation_ids]}


class HostOperators:
    """Invoke only the scheduled host node. Upstream features are already fitted."""

    def __init__(self, graph: dict[str, Any], resolver: MaterializationResolver) -> None:
        self.nodes = {node["id"]: node for node in graph["nodes"]}
        self.resolver = resolver
        self.transforms: dict[tuple[str, str], Any] = {}
        self.refits: list[tuple[str, str, dict[str, Any]]] = []
        self.store: dict[Any, Any] = {}
        self.calls = 0

    def evidence(self) -> Any:
        from .native_vote import collect_vote_evidence

        return collect_vote_evidence(self.store)

    def __call__(self, task: dict[str, Any], fit: Any, prediction: Any, columns: list[str] | None) -> Any:
        from .in_process_runner import _capture_refit_artifacts, run_node
        from .node_runner import _FittedXChain

        self.calls += 1
        # Core already resolved the incoming handles to the supplied matrices.
        # Test scoring is a separate, refit-only operation in this profile.
        views = {k: dict(v) for k, v in task["data_views"].items() if not (task["phase"] == "FIT_CV" and k.endswith(":test"))}
        task = {**task, "input_handles": {}, "data_views": views}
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
        resolver = _EdgeResolver(self.resolver, [fit, prediction] if prediction else [fit])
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
            _, values, width = view
            x = np.asarray(transformer.transform(np.asarray(values).reshape(-1, width)), dtype=float)
            return x.ravel().tolist(), *x.shape

        names = getattr(transformer, "get_feature_names_out", None)
        aligned = columns is not None and callable(names) and list(names(columns)) == columns
        return result, (project(fit), project(prediction) if prediction else None, aligned)
