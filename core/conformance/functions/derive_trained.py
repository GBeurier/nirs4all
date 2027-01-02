"""Write `trained.onnx`, a linear model, and `trained.json`: spectra, targets and the predictions.

    python derive_trained.py    # needs onnx

The targets do not follow the model, so a run that trains it again gives other predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

HERE = Path(__file__).parent
WEIGHTS = np.array([[1.0], [-2.0], [0.5], [3.0]])
OFFSET = np.array([0.25])


def main() -> None:
    rng = np.random.default_rng(8)
    x, new = (np.round(rng.normal(size=(rows, 4)), 3) for rows in (18, 3))
    steps = [helper.make_node("MatMul", ["X", "weights"], ["product"]), helper.make_node("Add", ["product", "offset"], ["y"])]
    held = [numpy_helper.from_array(WEIGHTS, "weights"), numpy_helper.from_array(OFFSET, "offset")]
    shapes = (helper.make_tensor_value_info("X", TensorProto.DOUBLE, [None, 4]), helper.make_tensor_value_info("y", TensorProto.DOUBLE, [None, 1]))
    model = helper.make_model(helper.make_graph(steps, "linear", [shapes[0]], [shapes[1]], held), opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model)
    (HERE / "trained.onnx").write_bytes(model.SerializeToString())
    data = {"X": x.tolist(), "y": (-x[:, 0] + 0.1 * x[:, 1]).tolist(), "new": new.tolist(), "expected": (new @ WEIGHTS + OFFSET)[:, 0].tolist()}
    (HERE / "trained.json").write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
