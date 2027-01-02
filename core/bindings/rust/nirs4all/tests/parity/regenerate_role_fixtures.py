"""Fit the role pipelines of ``fixtures/n4m_role*.json`` again with the Python package of Methods.

Core reads the states and compares its own predictions with the numbers written here, so this
script does not use Core. Run it when Methods changes the states or the numbers of a method:

    N4M_LIB_PATH=<libn4m> PYTHONPATH=<nirs4all-methods>/bindings/python/src \
        python tests/parity/regenerate_role_fixtures.py
"""

import base64
import hashlib
import json
from pathlib import Path

import n4m
import numpy as np
import pandas as pd
from n4m.roles import RolePipeline

FIXTURES = Path(__file__).parent / "fixtures"


def table(rows, names):
    """The rows with the names of their columns, when they have some."""
    return rows if names is None else pd.DataFrame(rows, columns=names)


def fitted(steps, x, y, names=None):
    """The pipeline fitted on ``x``, and its states as the fixtures write them."""
    pipeline = RolePipeline.from_steps(steps).fit(table(x, names), np.asarray(y))
    states = [
        {
            "method_id": method,
            "n4me_base64": base64.b64encode(state).decode(),
            "sha256": hashlib.sha256(state).hexdigest(),
            "contains_training_rows": holds_rows,
        }
        for method, state, holds_rows in pipeline.export_states(allow_training_rows=True)
    ]
    return pipeline, states


def told(name, old, new):
    """Write the new numbers over the old ones, and say how far they are."""
    new = new.tolist()
    if isinstance(new[0], str):
        changed = sum(a != b for a, b in zip(old, new, strict=True))
        print(f"{name}: {changed} labels changed")
    else:
        print(f"{name}: largest change {np.abs(np.asarray(old) - np.asarray(new)).max():.3g}")
    return new


def write(path, document):
    path.write_text(json.dumps(document, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def main():
    path = FIXTURES / "n4m_role_pipeline_methods.json"
    shared = json.loads(path.read_text(encoding="utf-8"))
    shared["abi"] = ".".join(map(str, n4m.abi_version()))
    x, x_test, names = np.asarray(shared["x_train"]), np.asarray(shared["x_test"]), shared["feature_names"]
    own = {}
    for kind, y in (("regression", "y_train"), ("classification", "labels_train")):
        case = shared[kind]
        pipeline, states = fitted(case["steps"], x, shared[y], names)
        for state in states:
            del state["sha256"]
        case["states"] = own[kind] = states
        rows = table(x_test, names)
        case["predict"] = told(f"{kind} predict", case["predict"], pipeline.predict(rows))
        if kind == "regression":
            case["transform"] = told("transform", case["transform"], pipeline.transform(rows))
        else:
            case["class_names"] = [str(name) for name in pipeline.classes_]
            old = case["decision_function"]
            case["decision_function"] = told("decision_function", old, pipeline.decision_function(rows))
    snv, pls, ridge = (state["n4me_base64"] for state in own["regression"])
    for case in shared["cases"]:
        if case["name"] == "recipe_param_differs_from_state":
            steps = [{"class": "n4m:models.pls.cppls", "params": {"n_components": 2}}]
            case["states"] = [fitted(steps, x, shared["y_train"])[1][0]["n4me_base64"]]
        elif case["name"] == "method_mismatch":
            case["states"] = [pls, snv, ridge]
        elif case["name"] == "state_count_mismatch":
            case["states"] = [snv, pls]
        elif case["name"] == "multi_target_supervised_transformer":
            pipeline = fitted(case["steps"], x, shared["y2_train"])[0]
            case["predict"] = told(case["name"], case["predict"], pipeline.predict(x_test))
    write(path, shared)

    for path in (FIXTURES / "n4m_roles_v8_python_named.json", FIXTURES / "n4m_roles_v8_python_trained.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        cases = [document] if "envelope" in document else [document["regression"], document["classification"]]
        for case in cases:
            envelope = case["envelope"]
            names = envelope.get("feature_names")
            pipeline, states = fitted(
                envelope["recipe"]["pipeline"], np.asarray(document["x_train"]), case["y_train"], names
            )
            if "class_names" in envelope["states"][-1]:
                states[-1]["class_names"] = [str(name) for name in pipeline.classes_]
            envelope["states"] = states
            rows = table(np.asarray(document["x_test"]), names)
            case["predict"] = told(path.stem, case["predict"], pipeline.predict(rows))
        write(path, document)


if __name__ == "__main__":
    main()
