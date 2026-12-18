"""Provisional worker for an installed, single-source sample regressor.

The local package supplies the factory and its trusted declaration. The SDK
alone handles task frames, population checks, lineage and RAW references.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .methods_process import _check_data, _run_worker
from .node_runner import _build_result
from .worker_environment import controlled_python

Document = dict[str, Any]


@dataclass(frozen=True)
class Features:
    """One complete feature view in DAG order, without labels."""

    sample_ids: tuple[str, ...]
    values: np.ndarray


class Regressor(Protocol):
    """One disposable fit or hydration. Prediction must be keyed by sample ID."""

    def fit(self, x: Features, y: np.ndarray) -> None: ...
    def predict(self, x: Features) -> Mapping[str, float]: ...
    def export_state(self) -> bytes: ...
    def restore_state(self, state: bytes) -> None: ...
    def close(self) -> None: ...


Factory = Callable[[Document, Document], Regressor]


@dataclass(frozen=True)
class InstalledModel:
    """Local host approval. Never populate these fields from a recipe or archive."""

    interpreter: str
    site: Path
    module: str

    def declaration(self) -> Document:
        """Read inert package metadata without importing the worker in the host."""
        if not self.module.isidentifier():
            raise ValueError("Expected one installed package name")
        declaration: Document = json.loads((self.site / self.module / "controller.json").read_text(encoding="utf-8"))
        return declaration

    def prepare(self, path: Path, *, node_id: str, dataset: Document, envelopes: Document,
                training_request: Document | None = None, package: Document | None = None) -> list[str]:
        """Write the assigned worker config and return argv for a controlled local launch."""
        import dag_ml

        if (training_request is None) == (package is None):
            raise ValueError("Supply a signed training request or a replay package")
        plan = package["effective_plan"] if package is not None else dag_ml.project_training_request(training_request).to_dict()["plan"]
        node = plan["node_plans"][node_id]
        graph_node, = (n for n in plan["graph_plan"]["graph"]["nodes"] if n["id"] == node_id)
        installed = self.declaration()
        manifest = plan["controller_manifests"][node["controller_id"]]
        if (manifest != dag_ml.derive_controller_manifest(installed["controller"]).to_dict()
                or graph_node["operator"] != installed["operator"] or len(plan["variants"]) != 1):
            raise ValueError("Expected a fixed model matching the approved installation")
        binding, = node["data_bindings"]
        key = f'{node_id}.{binding["input_name"]}'
        config = {"manifest": manifest, "node": node, "operator": graph_node["operator"], "training": package is None,
                  "dataset": dataset, "envelopes": {key: envelopes[key]}}
        if package is None:
            config["fold_set"] = plan["fold_set"]
        launch = controlled_python(self.interpreter, self.site)
        path.write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
        return [*launch, self.module, str(path)]


def run_model(path: Path, mode: str, *, declaration: Document, factory: Factory) -> None:
    """Start a package-selected factory taking parameters and a source descriptor."""
    _run_worker(path, mode, "nirs4all-packaged-model", lambda config: _Controller(config, declaration, factory))


def _encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class _Controller:
    """One fixed projected model, with no retained cross-fold instances."""

    def __init__(self, config: Document, declaration: Document, factory: Factory) -> None:
        import dag_ml
        from nirs4all_io import MultimodalDataset, TensorSource

        trusted = dag_ml.derive_controller_manifest(declaration["controller"]).to_dict()
        node = config["node"]
        self.controller_id = trusted["controller_id"]
        self.name = node["node_id"]
        if (config["manifest"] != trusted or config["operator"] != declaration["operator"]
                or node["controller_id"] != self.controller_id or node["controller_version"] != trusted["controller_version"]
                or node["kind"] != "model" or node["input_nodes"] or node["output_nodes"]):
            raise ValueError("Expected the installed standalone model declaration")
        self.allow_fit = config["training"]
        cohort = MultimodalDataset.from_dict(config["dataset"])
        ids = _check_data(cohort, config["envelopes"], self.allow_fit)
        binding, = node["data_bindings"]
        self.source_id, = binding["source_ids"]
        index = ids.index(self.source_id)
        name = list(cohort.sources)[index]
        source = cohort.sources[name]
        if (binding["node_id"] != self.name or binding["input_name"] != "x" or binding["metadata"]["source_index"] != {self.source_id: index}
                or name != declaration["source"] or not isinstance(source, TensorSource) or not np.all(source.presence_mask)
                or source.values.ndim != 2 or source.values.dtype.kind not in "fiu" or not np.isfinite(source.values).all()):
            raise ValueError("Expected one complete bound numeric source")
        # IO has already aligned every source by sample ID.
        self.positions = {key: i for i, key in enumerate(cohort.sample_ids)}
        self.x, self.y = source.values, cohort.y
        envelope, = config["envelopes"].values()
        predict = envelope.get("predict_cohort")
        self.predict_ids = predict["physical_sample_ids"] if predict else []
        if predict and (predict["target_names"] != ["y"] or set(self.predict_ids) != {r["sample_id"] for r in predict["relations"]["records"]}):
            raise ValueError("Expected the bound prediction population for y")
        self.folds = {}
        if self.allow_fit:
            fold_set = config["fold_set"]
            self.train_ids = fold_set["sample_ids"]
            # _check_data has matched these group IDs to the actual cohort labels.
            self.groups = {r["sample_id"]: r["group_id"] for r in envelope["coordinator_relations"]["records"]}
            if set(self.train_ids) != self.groups.keys():
                raise ValueError("FoldSet differs from the training population")
            self.folds = {fold["fold_id"]: fold for fold in fold_set["folds"]}

        self.factory = factory
        # DAG rebinds only the population relation when replaying on fresh IDs.
        self.node = node if self.allow_fit else {
            **node, "data_bindings": [{**binding, "relation_fingerprint": envelope["relation_fingerprint"]}],
        }
        self.schema = source.schema_descriptor(name)
        # DAG omits the empty parameter map on a fixed, parameterless node.
        self.params = node.get("params", {})
        self.binding = {key: node[key] for key in ("controller_id", "node_id", "params_fingerprint")}
        self.header = _encode({**self.binding, "version": node["controller_version"], "operator": config["operator"],
                               "params": self.params, "source": self.schema, "source_id": self.source_id,
                               "target": "y", "codec": declaration["codec"]}) + b"\n"
        self.model: Regressor | None = None
        self.reference: Document | None = None
        self.payload: bytes | None = None
        self.handle: Document | None = None
        self.next_handle = 1
        self.audit: list[Document] = []
        self.closed = False

    def _new(self) -> Regressor:
        return self.factory(deepcopy(self.params), deepcopy(self.schema))

    def _reference(self, payload: bytes) -> Document:
        digest = hashlib.sha256(payload).hexdigest()
        return {"id": f"artifact:packaged:{digest}", "kind": "packaged_regressor", "controller_id": self.controller_id,
                "backend": "raw", "uri": f"artifacts/{digest}.bin", "content_fingerprint": digest, "size_bytes": len(payload),
                "plugin": self.controller_id.removeprefix("controller:"), "plugin_version": self.node["controller_version"]}

    def _views(self, task: Document) -> dict[str, list[str]]:
        expected: dict[str, list[str]] = {}
        if task["phase"] == "FIT_CV":
            fold = self.folds[task["fold_id"]]
            train, valid = fold["train_sample_ids"], fold["validation_sample_ids"]
            if not set(train).isdisjoint(valid) or set(train + valid) != set(self.train_ids):
                raise ValueError("Expected disjoint complete fold views")
            if {self.groups[key] for key in train}.intersection(self.groups[key] for key in valid):
                raise ValueError("Training groups overlap the validation population")
            expected.update(fold_train=train, fold_validation=valid)
        elif task["phase"] == "REFIT":
            expected["full_train"] = self.train_ids
        if self.predict_ids:
            expected["predict"] = self.predict_ids
        views = task["data_views"]
        if len(views) != len(expected) or {v["partition"] for v in views.values()} != expected.keys():
            raise ValueError("Unexpected partitions")
        for view in views.values():
            ids = view["sample_ids"]
            if (not ids or len(ids) != len(set(ids)) or ids != expected[view["partition"]] or view["source_ids"] != [self.source_id]
                    or view.get("columns") or view.get("include_augmented")
                    or view.get("include_excluded") and view["partition"] in {"fold_train", "full_train"}):
                raise ValueError("Expected all and only the bound sample and source IDs")
        return expected

    def _features(self, ids: list[str]) -> Features:
        return Features(tuple(ids), self.x[[self.positions[key] for key in ids]])

    def _targets(self, ids: list[str]) -> np.ndarray:
        if self.y is None:
            raise ValueError("Replay has no training targets")
        return np.asarray(self.y[[self.positions[key] for key in ids]]).reshape(len(ids))

    def _result(self, task: Document, model: Regressor, views: dict[str, list[str]]) -> Document:
        predictions, targets = [], []
        for view, ids in views.items():
            if view == "fold_train":
                continue
            partition = "validation" if view == "fold_validation" else "test" if view == "predict" and self.allow_fit else "final"
            keyed = model.predict(self._features(ids))
            if keyed.keys() != set(ids) or any(type(v) is bool or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) for v in keyed.values()):
                raise ValueError("Expected one finite prediction per sample ID")
            predictions.append({"producer_node": self.name, "partition": partition, "fold_id": task.get("fold_id"),
                                "sample_ids": ids, "values": [[float(keyed[key])] for key in ids], "target_names": ["y"]})
            if self.allow_fit:
                targets.append({"level": "sample", "unit_ids": [{"level": "sample", "id": key} for key in ids],
                                "values": self._targets(ids).reshape(-1, 1).tolist(), "target_names": ["y"]})
        self.audit.append({"operation": task["phase"], "views": {p["partition"]: p["sample_ids"] for p in predictions}})
        refs = [self.reference] if self.reference and self.allow_fit else []
        return _build_result(task, predictions, refs, {ref["id"]: self.handle for ref in refs}, targets)

    def operator(self, task: Document) -> Document:
        phase, node = task["phase"], task["node_plan"]
        influence = task.get("fit_influence")
        if (self.closed or phase not in ({"FIT_CV", "REFIT"} if self.allow_fit else {"PREDICT"})
                or any(node[k] != self.node[k] for k in ("kind", "controller_version", "data_bindings", *self.binding))
                or _encode(node.get("params", {})) != _encode(self.params)
                or any(task.get(k) for k in ("prediction_inputs", "data_view_receipts", "required_loss_attestations", "residual_targets"))
                or influence and (influence["mechanism"] != "uniform_rows" or influence.get("row_weights"))):
            raise ValueError("Unsupported phase, inputs or foreign model plan")
        views = self._views(task)
        handles = dict(task.get("input_handles", {}))
        for port in task["data_views"]:
            data = handles.pop(port, None)
            if data is not None and (data["kind"] != "data_view" or data["owner_controller"] != "controller:data.provider"):
                raise ValueError("Foreign data view handle")
        if phase == "PREDICT":
            (key, request), = task["artifact_inputs"].items()
            if (self.model is None or handles != {key: self.handle} or request["artifact"] != self.reference
                    or any(request[k] != v for k, v in self.binding.items())):
                raise ValueError("Missing or foreign hydrated model")
            return self._result(task, self.model, views)
        if task.get("artifact_inputs") or handles or self.model is not None:
            raise ValueError("Expected an independent fit without prior state")
        ids = views["fold_train" if phase == "FIT_CV" else "full_train"]
        model = self._new()
        try:
            model.fit(self._features(ids), self._targets(ids))
            self.audit.append({"operation": "fit", "fold": task.get("fold_id"), "sample_ids": ids})
            if phase == "REFIT":
                state = model.export_state()
                if not isinstance(state, bytes) or not state:
                    raise ValueError("Expected inert model bytes")
                self.payload = self.header + state
                self._retain(model, self._reference(self.payload))
            result = self._result(task, model, views)
        except BaseException:
            self._dispose(model)
            raise
        if phase == "FIT_CV":
            self._dispose(model)
        return result

    def _retain(self, model: Regressor, reference: Document) -> None:
        self.model = model
        self.reference = reference
        self.handle = {"kind": "model", "owner_controller": self.controller_id, "handle": self.next_handle}
        self.next_handle += 1

    def artifact(self, message: Document) -> Any:
        op = message["operation"]
        if self.closed:
            raise ValueError("Closed model controller")
        if op == "export" and self.allow_fit and self.payload is not None and self.reference and message["artifact_id"] == self.reference["id"]:
            self.audit.append({"operation": op})
            return list(self.payload)
        if op == "hydrate" and not self.allow_fit and self.model is None:
            request, payload = message["request"], bytes(message["payload"])
            if (any(request[k] != v for k, v in self.binding.items()) or request["artifact"] != self._reference(payload)
                    or not payload.startswith(self.header) or len(payload) == len(self.header)):
                raise ValueError("Foreign model, parameters, schema, codec or RAW reference")
            model = self._new()
            try:
                model.restore_state(payload[len(self.header):])
            except BaseException:
                self._dispose(model)
                raise
            self._retain(model, request["artifact"])
            self.audit.append({"operation": op})
            return self.handle
        if op == "release" and not self.allow_fit and self.model is not None and message["handle"] == self.handle:
            self._dispose(self.model)
            self.audit.append({"operation": op})
            return None
        raise ValueError("Unknown or foreign model artifact or handle")

    def _dispose(self, model: Regressor) -> None:
        if model is self.model:
            self.model = self.reference = self.payload = self.handle = None
        model.close()
        self.audit.append({"operation": "dispose"})

    def close(self) -> None:
        self.closed = True
        if self.model is not None:
            self._dispose(self.model)
