"""Replay archives in a process that never trained anything.

Reads one JSON request per line, ``{"archive", "inputs", "output"}``, predicts
through the public API and answers one JSON line.
"""

import json
import sys

import numpy as np

import nirs4all


def main() -> None:
    answers, sys.stdout = sys.stdout, sys.stderr
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with np.load(request["inputs"]) as inputs:
                x = inputs["x"]
            result = nirs4all.predict(request["archive"], x)
            arrays = {"predict": np.asarray(result.y_pred)}
            if result.y_proba is not None:
                arrays |= {"predict_proba": result.y_proba, "classes": np.asarray(result.class_names)}
            with open(request["output"], "wb") as output:
                np.savez(output, **{name: value.astype(str) if value.dtype == object else value for name, value in arrays.items()})
            answer = {"status": "ok"}
        except Exception as error:  # noqa: BLE001 - refusals are part of the observation
            answer = {"status": "refused", "message": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main()
