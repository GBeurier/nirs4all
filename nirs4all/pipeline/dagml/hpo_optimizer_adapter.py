"""JSONL optimizer for the DAG CLI's serial, unpruned Sobol search.

Run as a module under the SDK interpreter. DAG owns the trial sequence,
scores and winner. Resume only from matching terminal DAG and SDK checkpoints.
"""

from __future__ import annotations

import json
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

from .host_search_checkpoint import HostSearchOptimizer
from .tuning_contracts import parse_tuning_spec


def _initialize(event: dict[str, Any]) -> HostSearchOptimizer:
    if event["operation"] != "init":
        raise ValueError("the first optimizer event must be init")
    request = event["request"]
    options = request["optimizer_descriptor"]["n4m"]
    if (set(options) != {"state_path", "sampler", "pruner", "seed", "space"}
            or options["sampler"] != "sobol" or options["pruner"] != "none"
            or request.get("progressive_pruning") or request.get("phase_trial_budgets") or request.get("structural_catalogue")):
        raise ValueError("expected a fixed-topology, unpruned Sobol search")
    dimension, = options["space"]
    if set(dimension) != {"name", "kind", "low", "high"} or dimension["kind"] != "float":
        raise ValueError("expected a single continuous float dimension")
    path = Path(options["state_path"])
    if not path.name.endswith(".n4mopt.json"):
        raise ValueError("expected a .n4mopt.json optimizer state path")
    spec = parse_tuning_spec({
        "engine": "n4m", "sampler": options["sampler"], "pruner": options["pruner"], "seed": options["seed"],
        "space": {dimension["name"]: ("float", dimension["low"], dimension["high"])},
        "metric": request["metric"], "direction": request["direction"], "n_trials": request["trial_budget"],
        "storage": path.parent.as_uri(), "study_name": path.name.removesuffix(".n4mopt.json"),
        "resume": event["checkpoint"] is not None,
    })
    # Only Hyperband uses the fold count to set its resource limit.
    optimizer = HostSearchOptimizer(spec, n_folds=0)
    if optimizer.resume_checkpoint != event["checkpoint"]:
        optimizer.close()
        raise ValueError("DAG CLI checkpoint differs from the paired optimizer checkpoint")
    return optimizer


def _reply(optimizer: HostSearchOptimizer, event: dict[str, Any]) -> dict[str, Any]:
    operation = event["operation"]
    if operation == "ask":
        if optimizer.pending:
            raise ValueError("the Sobol optimizer adapter requires serial trials")
        return {"params": optimizer(event)}
    if operation in {"tell", "fail"}:
        optimizer(event)
    elif operation == "checkpoint":
        optimizer.checkpoint(event)
    elif operation != "prepare_terminal":
        raise ValueError(f"unsupported optimizer event {operation!r}")
    # prepare_terminal precedes tell/fail. Only checkpoint may publish the pair.
    return {"ok": True}


def main() -> int:
    """Reply to one DAG search, keeping stdout reserved for JSONL."""
    try:
        with closing(_initialize(json.loads(sys.stdin.readline()))) as optimizer:
            print('{"ok":true}', flush=True)
            for line in sys.stdin:
                print(json.dumps(_reply(optimizer, json.loads(line)), allow_nan=False), flush=True)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
