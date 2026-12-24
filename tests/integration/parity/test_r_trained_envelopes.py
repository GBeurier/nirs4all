"""Python reads the trained pipelines that the R SDK wrote.

The R repository stores 36 fitted pipelines (envelopes v1 to v7) with the
predictions that R computed on held-out rows. Its own tests compare 13 of them
with formulas written in base R. No R process is started here. Set
NIRS4ALL_R_TRAINED_PIPELINES to read the file from another place.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("n4m")
pytest.importorskip("pls4all")

from nirs4all.pipeline.portable_n4m_trained import PortableN4MTrainedPipeline

_DEFAULT = Path(__file__).resolve().parents[4] / "nirs4all-r/tests/fixtures/trained_pipelines.json"
_FIXTURE = Path(os.environ.get("NIRS4ALL_R_TRAINED_PIPELINES") or _DEFAULT)
_STORED = json.loads(_FIXTURE.read_text(encoding="utf-8")) if _FIXTURE.is_file() else None
_CASES = sorted(_STORED["cases"]) if _STORED else []

pytestmark = [
    pytest.mark.methods,
    pytest.mark.skipif(
        _STORED is None,
        reason=f"sibling nirs4all-r envelopes and schemas not checked out (no {_FIXTURE}): check out nirs4all-r beside nirs4all or set NIRS4ALL_R_TRAINED_PIPELINES",
    ),
]

#: The envelopes hold models of n4m 1.10.1, and a retrain uses the defaults of 1.10.0. This method itself changed since.
_RETRAINED = {
    # NumPy, with a the slopes of each band on y: mean(y) + (x - mean(X)) a / (1.000001 a'a).
    "mir_pls": [1.8468929327378063, 2.7639608425040114, -0.14170412935041],
}


def _data(name: str) -> tuple[pd.DataFrame | np.ndarray, np.ndarray, pd.DataFrame | np.ndarray]:
    data = _STORED["datasets"][name]
    names = data["feature_names"]
    train, held = (pd.DataFrame(data[key], columns=names) if names else np.array(data[key]) for key in ("train", "held"))
    return train, np.array(data["y"]), held


def _assert_predictions(actual: np.ndarray, expected: list, atol: float) -> None:
    if isinstance(expected[0], str):
        assert np.ravel(actual).tolist() == expected
    else:
        assert np.shape(actual) == np.shape(expected)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_the_file_holds_every_envelope_version() -> None:
    assert len(_CASES) == 36
    versions = {case["r"]["envelope"]["schema"] for case in _STORED["cases"].values()}
    assert versions == {f"nirs4all.n4m.trained_pipeline.v{version}" for version in range(1, 8)}


@pytest.mark.parametrize("name", _CASES)
def test_python_replays_and_retrains_the_r_pipeline(name: str) -> None:
    case = _STORED["cases"][name]
    train, y, held = _data(case["dataset"])
    expected = case["r"]["predictions"]
    with PortableN4MTrainedPipeline.from_json(json.dumps(case["r"]["envelope"])) as imported:
        _assert_predictions(imported.predict(held), expected, 1e-12)
        # A prediction belongs to its row, whatever the order of the request.
        _assert_predictions(imported.predict(held[::-1])[::-1], expected, 1e-12)
        if isinstance(held, pd.DataFrame):
            with pytest.raises(ValueError, match="feature"):
                imported.predict(held[held.columns[::-1]])
        _assert_predictions(imported.retrain(train, y).predict(held), _RETRAINED.get(name, expected), 1e-10)
        with PortableN4MTrainedPipeline.from_json(imported.to_json()) as rewritten:
            _assert_predictions(rewritten.predict(held), expected, 1e-12)
