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
            predictions = np.asarray(result.y_pred)
            np.save(request["output"], predictions.astype(str) if predictions.dtype == object else predictions, allow_pickle=False)
            answer = {"status": "ok"}
        except Exception as error:  # noqa: BLE001 - refusals are part of the observation
            answer = {"status": "refused", "message": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main()
