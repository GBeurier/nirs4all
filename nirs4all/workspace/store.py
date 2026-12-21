"""Read Python run metadata and DAG evidence at one Core catalog revision."""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from nirs4all.core.task_type import matches_task_type

from ._project import require_project

if TYPE_CHECKING:
    from nirs4all.data.predictions import Predictions

_Filter = str | list[str] | None
_Key = tuple[str, str, str | None]


def _output(value: dict[str, Any]) -> _Key:
    return value["variant_id"], value["producer_node"], value["producer_port"]


def _json(value: Any) -> str | None:
    return json.dumps(value, separators=(",", ":"), allow_nan=False) if value is not None else None


def _matches(value: Any, requested: Any) -> bool:
    if isinstance(requested, list):
        return value in requested
    return requested is None or value == requested


def _frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None)


def _page(rows: list[dict[str, Any]], limit: int | None, offset: int) -> pl.DataFrame:
    if offset < 0 or (limit is not None and limit < 0):
        raise ValueError("Page offset and limit must be non-negative")
    rows.sort(key=lambda r: r["created_at"], reverse=True)
    return _frame(rows[offset:None if limit is None else offset + limit])


class WorkspaceStore:
    """Inspect linked SDK runs without opening fitted objects or executing controllers."""

    def __init__(self, workspace_path: str | Path, *, read_only: bool = True) -> None:
        from nirs4all_core import open_workspace

        self.workspace_path = Path(workspace_path)
        self._read_only = read_only
        self._workspace_id = require_project(self.workspace_path)["workspace_id"]
        self._project = open_workspace(self.workspace_path)
        self._history: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None
        self._summaries: dict[str, dict[_Key, dict[str, Any]]] = {}

    @classmethod
    def open_readonly(cls, workspace_path: str | Path) -> WorkspaceStore:
        """Pin the current revision. Reopen after a writer commits."""
        return cls(workspace_path, read_only=True)

    def __enter__(self) -> WorkspaceStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the pinned reader and its descriptive score cache."""
        self._project.close()
        self._history = None
        self._summaries.clear()

    def _runs(self) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
        from nirs4all.pipeline.dagml.workspace_record import PROFILE

        catalog = self._project.index
        if self._history is not None:
            return self._history
        active = {(item["run_id"], item["sha256"]): item
                  for item in [*catalog["runs"], *catalog.get("experiment_variants", [])]}
        history = {}
        for record in self._project.records(PROFILE):
            run_id = record["record_id"]
            ref, = (r for r in record["references"] if r["kind"] == "run" and r["run_id"] == run_id)
            entry = active.get((run_id, ref["sha256"]))
            if entry is None:
                # Core retains the link as a historical receipt on removal.
                continue
            history[run_id] = (entry, json.loads(record["payload_json"]))
        self._history = history
        return history

    @staticmethod
    def _run(entry: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        rows = [item for chain in run["chains"] for item in chain["predictions"]]
        stamps = [item["created_at"] for item in rows]
        summary = {
            "execution_engine": run["config"]["engine"], "num_predictions": len(rows),
            "native_score_set_available": True, **run["provenance"],
        }
        return {
            "run_id": entry["run_id"], "name": run["name"], "project_id": run.get("project"),
            "parent_run_id": run.get("parent_run_id"), "status": "completed", "error": None,
            "config": {**run["config"], "has_refit": any(row["fold_id"] == "final" for row in rows)},
            "datasets": [run["dataset"]], "summary": summary,
            "created_at": run.get("created_at") or min(stamps), "completed_at": run.get("completed_at") or max(stamps),
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return the authored recipe and dataset context without opening the model."""
        pair = self._runs().get(run_id)
        return deepcopy(self._run(*pair)) if pair else None

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        """Return one run with its pipelines, in the order of the stored recipe."""
        pair = self._runs().get(run_id)
        if pair is None:
            return None
        entry, run = pair
        pipelines = [self._pipeline(entry, run, chain) for chain in run["chains"]]
        return deepcopy({**self._run(entry, run), "pipelines": pipelines, "log_summary": run.get("log_summary", [])})

    def run_runtime(self, run_id: str) -> dict[str, Any] | None:
        """Describe the engine and retained runtime requirements without loading them."""
        pair = self._runs().get(run_id)
        if pair is None:
            return None
        entry, run = pair
        runtime = {
            "engine": run["config"]["engine"], "engine_requested": run["config"].get("engine_requested"),
            "engine_diagnostics": run["provenance"].get("engine_diagnostics"), "fallback_policy": None,
            "runtime_manifest": {"requirements": entry.get("requirements", []), "controllers": entry.get("controllers", {})},
            "native_result_refs": [{"run_id": run_id, "sha256": entry["sha256"]}],
        }
        return deepcopy({
            "pipeline_runtime": [{"pipeline_id": chain["pipeline_id"], **runtime} for chain in run["chains"]],
            "runtime_column_provenance": {key: "core" if value is not None else "absent" for key, value in runtime.items()},
        })

    def list_runs(
        self, status: str | None = None, dataset: str | None = None, project_id: str | None = None,
        limit: int = 100, offset: int = 0,
    ) -> pl.DataFrame:
        """List published SDK runs in reverse chronological order."""
        rows = []
        for entry, run in self._runs().values():
            if not _matches(run["dataset"]["name"], dataset) or not _matches(run.get("project"), project_id):
                continue
            row = self._run(entry, run)
            if _matches(row["status"], status):
                rows.append({**row, **{key: _json(row[key]) for key in ("config", "datasets", "summary")}})
        return _page(rows, limit, offset)

    def _chains(
        self, *, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None, dataset_name: _Filter = None,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
        for key, (entry, run) in self._runs().items():
            if not _matches(key, run_id) or not _matches(run["dataset"]["name"], dataset_name):
                continue
            for chain in run["chains"]:
                if _matches(chain["pipeline_id"], pipeline_id) and _matches(chain["chain_id"], chain_id):
                    yield entry, run, chain

    def _summary(self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any]) -> dict[str, Any]:
        run_id = entry["run_id"]
        if run_id not in self._summaries:
            self._summaries[run_id] = {_output(row): row for row in self._project.score_summaries(run_id)}
        owner = self._summaries[run_id][_output(chain)]
        metric = owner["metric"]
        cv, final = owner["cv_scores"], owner["final_scores"]
        return {
            "run_id": run_id, "pipeline_status": "completed", "dataset_name": run["dataset"]["name"],
            "validation_level": entry["validation_level"], "execution_engine": run["config"]["engine"],
            "metric": metric, "task_type": owner["task_type"], "cv_basis": owner["cv_basis"],
            "cv_fold_count": owner["cv_fold_count"], "cv_scores": _json(cv) if cv else None,
            "final_scores": _json(final) if final else None,
            **{f"cv_{role}_score": cv.get(role, {}).get(metric) for role in ("train", "val", "test")},
            **{f"final_{role}_score": final.get(role, {}).get(metric) for role in ("train", "test")},
            **{key: chain.get(key) for key in ("chain_id", "pipeline_id", "model_name", "model_class", "model_step_idx",
                                               "preprocessings", "variant_id", "producer_node", "producer_port")},
            "best_params": _json(chain.get("best_params")), "branch_path": _json(chain.get("branch_path")),
            "target_domain_context": chain.get("target_domain_context"),
        }

    def query_chain_summaries(
        self, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None,
        dataset_name: _Filter = None, model_class: _Filter = None, metric: str | None = None, task_type: str | None = None,
    ) -> pl.DataFrame:
        """Return one descriptive summary per output, without choosing a winner."""
        rows = []
        for entry, run, chain in self._chains(run_id=run_id, pipeline_id=pipeline_id, chain_id=chain_id, dataset_name=dataset_name):
            if not _matches(chain["model_class"], model_class):
                continue
            summary = self._summary(entry, run, chain)
            if _matches(summary["metric"], metric) and (task_type is None or matches_task_type(summary["task_type"], task_type)):
                rows.append(summary)
        return _frame(rows)

    def _pipeline(self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any]) -> dict[str, Any]:
        summary = self._summary(entry, run, chain)
        return {
            "pipeline_id": chain["pipeline_id"], "run_id": entry["run_id"], "name": chain["config_name"],
            "dataset_name": run["dataset"]["name"], "dataset_hash": run["dataset"]["hash"],
            "status": "completed", "engine": run["config"]["engine"], "metric": summary["metric"],
            "best_val": summary["cv_val_score"], "best_test": summary["final_test_score"],
            "created_at": min(p["created_at"] for p in chain["predictions"]),
            "completed_at": max(p["created_at"] for p in chain["predictions"]),
            "original_template": run["config"]["pipeline"], "expanded_config": chain.get("expanded_config"),
            "variant_id": chain["variant_id"], "generator_choices": chain.get("generator_choices"),
        }

    def get_pipeline(self, pipeline_id: str) -> dict[str, Any] | None:
        """Look up one recorded output configuration."""
        for entry, run, chain in self._chains(pipeline_id=pipeline_id):
            return deepcopy(self._pipeline(entry, run, chain))
        return None

    def list_pipelines(self, run_id: str | None = None, dataset_name: str | None = None) -> pl.DataFrame:
        """List SDK configurations by run or dataset."""
        rows = []
        for entry, run, chain in self._chains(run_id=run_id, dataset_name=dataset_name):
            row = self._pipeline(entry, run, chain)
            rows.append({**row, **{key: _json(row[key]) for key in ("original_template", "expanded_config", "generator_choices")}})
        return _page(rows, None, 0)

    def get_chains_for_pipeline(self, pipeline_id: str) -> pl.DataFrame:
        """Return measured output chains for a pipeline."""
        return self.query_chain_summaries(pipeline_id=pipeline_id)

    def get_chain(self, chain_id: str) -> dict[str, Any] | None:
        """Return the binding to the retained terminal only for its actual chain."""
        for entry, run, chain in self._chains(chain_id=chain_id):
            summary = self._summary(entry, run, chain)
            host = entry.get("host_refit")
            artifacts = {}
            if (host and entry["run_id"] == chain_id and entry["winner_variant_id"] == chain["variant_id"]
                    and host["requirement"]["node"] == chain["producer_node"]):
                artifacts["final"] = host["sha256"]
            return {**summary, "fold_artifacts": artifacts,
                    "shared_artifacts": {}, "best_params": deepcopy(chain.get("best_params"))}
        return None

    def _blocks(self, run_id: str) -> dict[tuple[_Key, str, str], dict[str, Any]]:
        blocks = {}
        for row in self._project.query_predictions(run_id):
            role = row["partition"]
            report = row["score_links"][role]["report"]
            output = (row["variant_id"], report["producer_node"], report.get("producer_port"))
            key = output, role, row["fold_id"]
            if key in blocks:
                raise ValueError("Ambiguous native prediction scope")
            blocks[key] = row
        return blocks

    def _predictions(
        self, *, run_id: str | None = None, pipeline_id: str | None = None, chain_id: str | None = None,
        dataset_name: str | None = None, partition: str | None = None, fold_id: str | None = None,
        prediction_id: str | None = None, load_arrays: bool = False, presentation: bool = False,
    ) -> Iterator[dict[str, Any]]:
        from nirs4all.pipeline.dagml.native_results import _restore_array

        current = None
        for entry, run, chain in self._chains(run_id=run_id, pipeline_id=pipeline_id, chain_id=chain_id, dataset_name=dataset_name):
            for item in chain["predictions"]:
                if (not _matches(item["partition"], partition) or not _matches(item["fold_id"], fold_id)
                        or not _matches(item["prediction_id"], prediction_id)):
                    continue
                if current != entry["run_id"]:
                    current = entry["run_id"]
                    blocks = self._blocks(current)
                role = item["partition"]
                native_role = item["native_partition"]
                block = blocks[_output(chain), native_role, item["fold_id"]]
                if role != native_role and (role, native_role, block["refit_context"]) != ("val", "test", "full_train"):
                    raise ValueError("Invalid presentation alias for native prediction")
                scores = block["scores"]
                val = block.get("val_score")
                # Only the SDK's original presentation exposes the no-split test
                # alias. Measurements and chain summaries keep validation absent.
                alias = block["refit_context"] == "full_train" and "test" in scores
                if presentation and alias:
                    scores = {**scores, "val": scores["test"]}
                    val = block.get("test_score")
                row = {
                    "run_id": current, "pipeline_id": chain["pipeline_id"], "chain_id": chain["chain_id"],
                    "dataset_name": block["dataset"], "prediction_id": item["prediction_id"],
                    "created_at": item["created_at"], "step_idx": item["step_idx"], "partition": role,
                    "native_partition": native_role, "validation_alias": "test" if alias else None,
                    "validation_level": entry["validation_level"],
                    "n_samples": len(block["sample_ids"]), "branch_path": _json(chain.get("branch_path")),
                    "scores": _json(scores), "best_params": _json(chain.get("best_params")), "val_score": val,
                    **{k: chain.get(k) for k in ("model_class", "preprocessings", "branch_id", "branch_name")},
                    **{k: block.get(k) for k in ("model_name", "config_name", "variant_id", "task_type", "metric", "test_score",
                                               "train_score", "refit_context", "fold_id")},
                }
                if presentation:
                    projection = {
                        **item["projection"], "variant_id": block["variant_id"], "config_name": chain["config_name"],
                        "target_names": block["target_names"],
                        "score_provenance": {
                            key: {**link["report"], "purpose": link["purpose"],
                                  **({"aggregation": item["aggregations"][key]} if key in item["aggregations"] else {})}
                            for key, link in block["score_links"].items() if link is not None
                        },
                    }
                    row["result_metadata"] = {
                        "dagml_projection": projection,
                        "workspace_run": {"workspace_id": self._workspace_id, "run_id": current, "sha256": entry["sha256"]},
                    }
                    if alias:
                        row["result_metadata"]["evaluation"] = run["provenance"].get("evaluation")
                if load_arrays:
                    row.update({name: _restore_array(block[name], block[name + "_shape"]) for name in ("y_true", "y_pred", "y_proba")})
                    row.update(sample_indices=np.asarray(block["sample_indices"]), sample_metadata={"physical_sample_id": block["sample_ids"]},
                               weights=np.asarray(block["weights"]) if block["weights"] else None)
                yield row

    def get_chain_predictions(self, chain_id: str, partition: str | None = None, fold_id: str | None = None) -> pl.DataFrame:
        """Read individual fold or terminal descriptors without loading fitted state."""
        return _frame(sorted(self._predictions(chain_id=chain_id, partition=partition, fold_id=fold_id),
                             key=lambda r: (r["partition"], r["fold_id"])))

    def query_predictions(
        self, dataset_name: str | None = None, model_class: str | None = None, partition: str | None = None,
        fold_id: str | None = None, branch_id: int | None = None, pipeline_id: str | None = None,
        run_id: str | None = None, task_type: str | None = None, limit: int | None = None, offset: int = 0,
    ) -> pl.DataFrame:
        """List individual measurements. Never rank fold and final scores together."""
        rows = [
            row for row in self._predictions(run_id=run_id, pipeline_id=pipeline_id, dataset_name=dataset_name,
                                             partition=partition, fold_id=fold_id)
            if _matches(row["model_class"], model_class) and _matches(row["branch_id"], branch_id)
            and (task_type is None or matches_task_type(row["task_type"], task_type))
        ]
        return _page(rows, limit, offset)

    def get_prediction(self, prediction_id: str, load_arrays: bool = False) -> dict[str, Any] | None:
        """Read one identified measurement with optional native-shaped arrays."""
        row = next(self._predictions(prediction_id=prediction_id, load_arrays=load_arrays, presentation=True), None)
        if row is not None:
            for key in ("scores", "best_params"):
                if row[key] is not None:
                    row[key] = json.loads(row[key])
        return row

    def load_predictions(self, target: Predictions, dataset_name: str | None, load_arrays: bool) -> None:
        """Restore the public Python presentation from each native block exactly once."""
        for row in self._predictions(dataset_name=dataset_name, load_arrays=load_arrays, presentation=True):
            target.add_prediction(
                dataset_name=row["dataset_name"], config_name=row["config_name"], pipeline_uid=row["pipeline_id"],
                model_name=row["model_name"], model_classname=row["model_class"], step_idx=row["step_idx"],
                fold_id=row["fold_id"], partition=row["partition"], metric=row["metric"], task_type=row["task_type"],
                val_score=row["val_score"], train_score=row["train_score"], test_score=row["test_score"],
                scores=json.loads(row["scores"]), refit_context=row["refit_context"] or None,
                result_metadata=row["result_metadata"], preprocessings=row["preprocessings"], n_samples=row["n_samples"],
                best_params=json.loads(row["best_params"]) if row["best_params"] else None,
                branch_path=json.loads(row["branch_path"]) if row["branch_path"] else None,
                branch_id=row["branch_id"], branch_name=row["branch_name"],
                y_true=row.get("y_true"), y_pred=row.get("y_pred"), y_proba=row.get("y_proba"),
                sample_indices=row.get("sample_indices"), metadata=row.get("sample_metadata"), weights=row.get("weights"),
            )
            target._buffer[-1].update(
                id=row["prediction_id"], prediction_id=row["prediction_id"], created_at=row["created_at"],
                chain_id=row["chain_id"], pipeline_id=row["pipeline_id"], workspace_path=str(self.workspace_path),
            )
        contexts = [run["dataset"] for _, run in self._runs().values() if _matches(run["dataset"]["name"], dataset_name)]
        target._restore_dataset_contexts(contexts)
