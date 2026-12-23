"""Derive the anchor of the calibrated JavaScript workflow, which filters with mirror edges.

Offline tool, never part of an SDK test run. SciPy and scikit-learn only: SNV, Savitzky-Golay (5 points, degree 2,
`mode="mirror"`), then PLS with 1 or 2 components, chosen by the pooled RMSE of two folds dealt in the order of the
sample IDs. With `interp` edges the same code gives the points of `native.conformal.json`; the tool checks that first.

    python derive_conformal_mirror.py [<scenarios-dir>]
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression

PACK = Path(__file__).resolve().parents[1]


def preprocess(x, mode: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    scaled = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    return savgol_filter(scaled, 5, 2, mode=mode, axis=1)


def fit(x: np.ndarray, y: np.ndarray, components: int) -> PLSRegression:
    return PLSRegression(components, tol=1e-14, max_iter=2000).fit(x, y)


def points(root: Path, mode: str) -> dict:
    """Selected component count and the points of the calibration and test rows, by sample ID."""
    read = lambda name: json.loads((root / "data" / name).read_bytes())  # noqa: E731
    train, calibration = read("workflow_dense_12x7.json")["dataset"], read("conformal_calibration_12x7.json")["dataset"]
    query = read("conformal_query_ordered.json")
    x, y = preprocess(train["sources"][0]["array"]["values"], mode), np.asarray(train["y"]["values"], dtype=float).ravel()
    fold = np.empty(len(y), dtype=int)
    fold[np.argsort(train["sample_ids"])] = np.arange(len(y)) % 2
    rmse = {}
    for components in (1, 2):
        held = np.empty(len(y))
        for k in (0, 1):
            held[fold == k] = fit(x[fold != k], y[fold != k], components).predict(x[fold == k]).ravel()
        rmse[components] = float(np.sqrt(np.mean((held - y) ** 2)))
    selected = min(rmse, key=rmse.get)
    model = fit(x, y, selected)

    def by_id(ids, rows):
        return dict(zip(ids, map(float, model.predict(preprocess(rows, mode)).ravel()), strict=True))

    return {"selected": selected, "rmse": rmse, "points": by_id(query["sample_ids"], query["x"]),
            "calibration_points": by_id(calibration["sample_ids"], calibration["sources"][0]["array"]["values"])}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    stored, interp = json.loads((root / "anchors/native.conformal.json").read_bytes()), points(root, "interp")
    agreement = max(abs(interp[part][i] - value) for part in ("points", "calibration_points") for i, value in stored[part].items())
    assert agreement < 1e-12, agreement
    mirror = points(root, "mirror")
    anchor = {
        "provenance": {
            "method": "independent-composition",
            "tool": "tools/derive_conformal_mirror.py",
            "owners": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
            "selected_components": mirror["selected"],
            "oof_rmse": mirror["rmse"],
            "cross_checks": {"interp_edges_max_abs_difference_to_native_conformal": agreement},
        },
        "calibration_points": mirror["calibration_points"],
        "points": mirror["points"],
    }
    path = root / "anchors/native.conformal.mirror_edges.json"
    path.write_text(json.dumps(anchor, indent=1, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
