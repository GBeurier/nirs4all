"""Inputs for the CLI tests of procedures, operand identity and training scope."""

from copy import deepcopy


def numerical(name):
    """Keyed, deliberately shuffled operands for a subset of the rows."""
    n = 64
    ids = [f"obs-{7 * i + 11}" for i in range(n)]
    x = [[(i // 2) % 2, (i // 4) % 2] for i in range(n)]
    groups = [[i // 8 + 2**53, (i // 2) % 3] for i in range(n)]
    y = [2 * a + b + 3 * a * b for a, b in x]
    op = {"method_id": name}
    background = {
        "sample_ids": ["b0", "b1", "b2", "b3"],
        "x": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        "cols": 2,
    }
    if name == "model_selection.fanova":
        op.update(
            validation_scores={"sample_ids": ids[::-1], "y": y[::-1], "cols": 1},
            bounds=[[0, 1], [0, 1]],
            feature_types=[0, 2],
            num_trees=12,
            max_depth=8,
            min_samples_leaf=2,
            max_features=0,
            seed=9007199254740993,
            max_order=2,
            max_marginal_evaluations=1000000,
            evaluation={
                "source": background,
                "response": {
                    "sample_ids": background["sample_ids"][::-1],
                    "y": [6.0, 2.0, 1.0, 0.0],
                    "cols": 1,
                },
            },
        )
    elif name == "model_selection.mixed_effects":
        x = [[1.0, (i % 8) - 3.0] for i in range(n)]
        y = [
            3 + 2 * x[i][1] + (i // 8) % 4 + groups[i][1] + (i * i % 7) / 8
            for i in range(n)
        ]
        op.update(
            response={"sample_ids": ids[::-1], "y": y[::-1], "cols": 1},
            group_columns=[
                {"sample_ids": ids[::-1], "values": [g[j] for g in groups[::-1]]}
                for j in range(2)
            ],
            reml=True,
        )
    elif name == "diagnostics.preflight_qualification":
        op.update(kernel={"kind": "nearest_neighbors", "reference": background, "k": 2})
    source = {"sample_ids": ids, "x": [v for pair in x for v in pair], "cols": 2}
    return {"operation": op, "source": source, "sample_ids": ids[::2]}


def dataset(n=24, width=8):
    ids = [f"s{7 * i + 3:04}" for i in range(n)]
    x = [
        [((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37 + i / 8 for j in range(width)]
        for i in range(n)
    ]
    if width > 8:
        import random

        rng = random.Random(741)
        x = [
            [rng.random() + 0.5 + (j % 7) * 0.1 for j in range(width)] for _ in range(n)
        ]
    y = [
        row[0] * 2 - row[2] + i / 4
        for i, row in enumerate(x)
    ]
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * n,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": "catalog",
            "task_type": "regression",
            "sample_ids": ids,
            "sources": [
                {
                    "name": "spectra",
                    "sample_ids": ids,
                    "representation_id": "signal_1d",
                    "axes": ["sample", "wavelength"],
                    "feature_names": None,
                    "axis_units": {},
                    "axis_coordinates": {},
                    "array": {"dtype": "float64", "shape": [n, width], "values": x},
                }
            ],
            "target_names": ["response"],
            "y": {
                "dtype": "float64",
                "shape": [n],
                "values": y,
            },
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [n], "values": ["train"] * n},
        },
    }


def materialize(steps):
    steps = deepcopy(steps)
    first = steps[0]
    name = first["method_id"]
    n, width = (48, 30) if name == "selection.interval_select" else (24, 8)
    record = dataset(n, width)
    data = record["dataset"]
    source = data["sources"][0]
    ids = data["sample_ids"]
    x = source["array"]["values"]
    if name == "selection.interval_select":
        y = [sum((j % 3 + 1) * v for j, v in enumerate(row[:8])) for row in x]
        data["y"]["values"] = y
    keys = [f"f{j}" for j in range(width)]
    source["feature_names"] = keys
    axis = [900 + 5 * j for j in range(width)]
    source["axis_coordinates"] = {"wavelength": axis}
    source["axis_units"] = {"wavelength": "nm"}
    numbers = {
        "weight": [1 + i % 5 for i in range(n)],
        "temperature": [i * i % 17 for i in range(n)],
        "inner": [i % 3 for i in range(n)],
        "group": [i // 4 for i in range(n)],
    }
    aux = {
        "metadata": {
            name: {ids[i]: v[i] for i in reversed(range(n))}
            for name, v in numbers.items()
        },
    }
    mapping = first.get("fit_inputs", {})
    domain = mapping.get("target_domain", mapping.get("X_target"))
    paired = [
        [u * (1 + j / 16) + i % 3 for j, u in enumerate(row)] for i, row in enumerate(x)
    ]
    if domain:
        independent = domain == "reference"
        aux["domains"] = {
            domain: {
                "mode": "independent" if independent else "paired",
                "feature_ids": keys,
                "rows": {
                    (f"ref{i:02}" if independent else ids[i]): paired[i]
                    for i in reversed(range(n))
                },
            }
        }
    request = {"dataset": record, "pipeline": {"steps": steps, "candidates": [{}]}}
    if mapping:
        request["operands"] = aux
    fits = []
    all_rows = list(range(n))
    for k, (fit, probe) in enumerate(
        [
            (all_rows, all_rows),
            (all_rows[1::2], all_rows[::2]),
            (all_rows[::2], all_rows[1::2]),
        ]
    ):
        direct = {
            "train_ids": [ids[i] for i in fit],
            "x": [x[i] for i in fit],
            "probe": [x[i] for i in probe],
            "sample_ids": [ids[i] for i in probe],
        }
        if "draws" in mapping:
            n = len(fit)
            draws = [
                [(i * i + 3 * i + j) % n for i in range(n)] for j in [1, 2]
            ]
            mapping["draws"].append(
                {
                    "node_id": "model:pls",
                    "candidate": first["params"],
                    "phase": "FIT_CV" if k else "REFIT",
                    "fold_id": f"core.fold.{k - 1}" if k else None,
                    "sample_ids": [ids[i] for i in fit],
                    "records": draws,
                }
            )
        fits.append(direct)
    return request, fits


def stack_case(name):
    """Tune two explicit AOM banks inside each nested DAG training population."""
    linear = name == "aom_pop.linear_ridge_stack"
    steps = []
    for i in range(2):
        difference = linear and i
        params = {
            "chain_offsets": [0, 1],
            "op_kinds": [15 if difference else 0],
            "param_offsets": [0, 1 if difference else 0],
            "chain_params": [1.0] if difference else [],
            "cv": 3,
            "scale_x": False,
            "heads": "ridge" if linear or not i else "pls",
            "ridge_lambdas": [0.1, 10.0],
            "pls_components": [1, 2],
        }
        steps.append(
            {
                "method_id": "aom_pop.aom_chain_sweep",
                "role": "regressor",
                "params": params,
                "fit_inputs": {"fold_ids": {"metadata": "inner"}},
            }
        )
    request, _ = materialize(steps)
    del request["pipeline"]
    request["stack"] = {
        "method_id": name,
        "bases": steps,
        "inner_folds": 2,
        "ridge_lambda": 0.25,
    }
    return request
