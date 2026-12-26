"""Data and anchor of the scenario where `auto_transfer_preproc` chooses the steps.

    python derive_transfer_scenario.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. The test rows come from an instrument with another gain and
offset, that a scatter correction removes and a scaler keeps. The anchor also has the
scores that the other choices give, to show that the scenario tells the difference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from derive_metadata_scenarios import PACK, Case, anchor, everywhere, pls, scale, snv
from derive_registry_scenarios import query_of, record, spectra, write


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data = out / "data"
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    field = np.array(parts) == "test"
    x[field] = 1.7 * x[field] + 0.8
    raw = record(x, y, ids, folds, parts, name="instruments-40x28")
    raw["dataset"]["metadata"] = {"site": np.where(field, "field", "bench").tolist()}
    write(data / "native_instruments_40x28.json", raw)
    query = query_of(x, ids, [30, 5, 2], (1.7 * (0.6 * x[3] + 0.4 * x[20]) + 0.8).tolist())
    write(data / "native_instruments_40x28.query.json", query)

    def left(step) -> float:
        """The share of the distance between the two centers that a step leaves, in standard deviations of the training rows."""

        def distance(bench, other):
            return np.linalg.norm(bench.mean(0) - other.mean(0)) / np.sqrt(bench.var(0).sum())

        return distance(step(x[~field], x[~field]), step(x[~field], x[field])) / distance(x[~field], x[field])

    print("    distance left by the scatter correction and by the scaler:", left(snv), left(scale))
    assert left(snv) < 0.5 < 0.8 < left(scale)
    query["metadata"] = {"site": ["bench"] * 4}
    anchor(out / "anchors" / "native.transfer.choice.json", Case(raw, query), everywhere(snv), pls,
           {"the_scaler": (everywhere(scale), pls), "no_step": (everywhere(lambda _, rows: rows), pls)})


if __name__ == "__main__":
    main()
