"""D05. Export a refitted regressor and use its archive on unseen spectra.

Install nirs4all with the onnx and torch extras. The reader needs only the
onnx extra. Replace the temporary directory with your destination to keep it.
"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all


def main():
    """Train one pipeline and compare its predictions with the portable file."""
    import torch
    from torch import nn

    torch.manual_seed(173)
    x = np.random.default_rng(42).normal(size=(80, 5))
    y = np.column_stack((x[:, 0] ** 2 + x[:, 1], x[:, 3] - x[:, 4]))
    bands = ["900", "950", "1000", "1050", "1100"]
    targets = ["first", "second"]
    network = nn.Sequential(nn.Linear(5, 12), nn.ReLU(), nn.Linear(12, 2))
    pipeline = [
        KFold(2), StandardScaler(),
        {"model": network, "train_params": {"epochs": 20, "batch_size": 32, "device": "cpu", "verbose": 0}},
    ]
    result = nirs4all.run(pipeline, (x[:64], y[:64]), random_state=2, verbose=0, save_artifacts=False)
    archive = nirs4all.export_onnx_neural(
        result, feature_names=bands, target_names=targets,
        input_representation="raw", output_representation="original",
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "pipeline.n4a"
        path.write_bytes(archive)
        data = {
            "profile": "onnx-neural-regression@1", "X": x[64:], "feature_names": bands,
            "sample_ids": [f"unseen-{i}" for i in range(16)], "input_representation": "raw",
        }
        predictions = nirs4all.predict(path, data)
        expected = nirs4all.predict(result, x[64:]).y_pred
        np.testing.assert_allclose(predictions.y_pred, expected, atol=2e-6, rtol=0)
        print(predictions.to_dataframe())


if __name__ == "__main__":
    if all(find_spec(name) for name in ('torch', 'onnx', 'onnxruntime')):
        main()
    else:
        print('Skipped D05. Install the torch and onnx extras to run the neural exchange.')
