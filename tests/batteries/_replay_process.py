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
            # A replay evaluates its rows in the order of their IDs, and the order moves the last float32 digits:
            # by 1e-7 for most models, by 7e-4 for Nystroem, whose kernel is singular in float32 on the fixture.
            # Scikit-learn alone gives the same gaps. These IDs keep the row order of the run, so equality is exact.
            result = nirs4all.predict(request["archive"], {"X": x, "sample_ids": [f"row{k:06d}" for k in range(len(x))]})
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
