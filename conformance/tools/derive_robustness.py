"""Write the spectra and expected report fields of native.robustness.* with NumPy and scikit-learn."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1] / "scenarios"


def write(path, value):
    (ROOT / path).write_text(json.dumps(value, indent=2 if path.startswith("anchors/") else None) + "\n")


def dataset(rng, name, size):
    x = rng.normal(size=(size, 4))
    y = x @ [2, -1, 0.3, 0.5] + rng.normal(scale=0.25, size=size)
    ids = [f"{name}{i}" for i in range(size)]
    source = {
        "name": "nir", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
        "feature_names": None, "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": x.shape, "values": x.tolist()},
    }
    rows = {
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": name, "sample_ids": ids, "sources": [source],
        "y": {"dtype": "float64", "shape": y.shape, "values": y.tolist()}, "groups": None, "task_type": "regression",
        "metadata": {"site": ["north", "south"] * (size // 2)},
        "partitions": {"dtype": "<U5", "shape": [size], "values": ["train"] * size},
    }
    write(f"data/robustness.{name}.json", {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "dataset": rows, "origin_ids": ids, "fold_ids": [None] * size,
    })
    return x, y


def scores(expected, path, errors):
    expected[path + "/n_samples"] = len(errors)
    expected[path + "/metrics/0/metrics/rmse"] = float(np.sqrt(np.mean(errors**2)))
    expected[path + "/metrics/0/metrics/bias"] = float(np.mean(errors))


def main():
    rng = np.random.default_rng(16)
    model = Ridge(alpha=1).fit(*dataset(rng, "train", 24))
    x, y = dataset(rng, "new", 10)
    cal, truth = dataset(rng, "held", 12)
    noise = np.random.default_rng(37).normal(size=x.shape) * x.std(axis=1, keepdims=True) * 0.15
    slope = np.linspace(-0.4, 0.4, x.shape[1])
    for name, changes in (("noise", [noise]), ("slices", [0.3, slope]), ("matched", [slope])):
        expected = {}
        for at, change in enumerate([0, *changes]):
            key = "/reference" if not at else f"/scenarios/{at - 1}"
            error = model.predict(x + change) - y
            scores(expected, key, error)
            if name == "slices":
                for i, site in enumerate(["north", "south"]):
                    part = f"{key}/slices/{i}"
                    expected[part + "/slice/site"] = site
                    scores(expected, part, error[i::2])
            if name == "matched":
                rank = int(np.ceil((len(truth) + 1) * 0.8))
                radius = np.sort(abs(model.predict(cal + change) - truth))[rank - 1]
                expected[key + "/conformal/guarantee"] = "active"
                expected[key + "/conformal/results/0/row_metrics/mean_width"] = float(2 * radius)
                expected[key + "/conformal/results/0/n_covered_units"] = int(np.sum(abs(error) <= radius))
        write(f"anchors/native.robustness.{name}.json", expected)


if __name__ == "__main__":
    main()
