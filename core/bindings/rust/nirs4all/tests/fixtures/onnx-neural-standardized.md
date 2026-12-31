# Dense regression with double precision standardization

The [ONNX model](onnx-neural-standardized.onnx) and [two test rows](onnx-neural-standardized.json)
come from the synthetic [five-host exchange](../../../../../conformance/archives/neural.py).
The repository's licensing terms apply. No external spectra or weights were used.

The exchange sets PyTorch's CPU seed to 173 and generates 80 rows of five
signals. The raw measurements are `1 + 1e-9 * signal` in float64. Each would
round to exactly 1 in float32. The first 64 rows train the two-fold pipeline.
The final refit centers and scales each column in float64, casts to float32,
and runs a 5 by 12 dense layer, ReLU and a 12 by 2 dense layer.

To reproduce the inputs, run `train_pipeline()` from the linked script.
Keep the first two held-out rows as `values`. Predict **all 16** held-out rows
with `nirs4all.predict(run, held_out).y_pred` and keep the first two rows as
`expected`. The reference comes from the fitted pipeline before ONNX inference.
The comparison allows 2e-6 absolute error and no relative tolerance.
The graph is the `model/graph.onnx` member from the script's export.
Its SHA-256 is `2e72348ba03632f2ad365c7334fbe175145f2df1137803776fb035cba7ff0aa7`.

The producer used Python 3.11, NumPy 2.4.6, scikit-learn 1.9.1,
PyTorch 2.14.0+cpu with one thread and ONNX 1.20.1 on Linux.
To replay the CLI check with a local ONNX Runtime 1.23.2 CPU library,
set `ORT_DYLIB_PATH` to its absolute path and run
`cargo test -p nirs4all --features onnx-runtime --test n4a_onnx_neural -- --include-ignored`.
