"""Rows of a dataset that are copies of other rows, against fits of scikit-learn."""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._dataset import dataset
from nirs4all_core._native_pipeline import NativePipeline, run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

RNG = np.random.default_rng(17)
X = RNG.normal(size=(24, 5))
Y = 3 * X[:, 0] + 5 + RNG.normal(size=24) / 5
NAMES = [f"r{row}" for row in range(24)]
COPIED = np.array([0, 3, 3, 9, 17, 20])
NOISY = X[COPIED] + RNG.normal(size=(6, 5)) * 0.3


def held_out(result):
    blocks = [entry["predictions"] for entry in result.outcome["oof_averages"]]
    block = next(block for block in blocks if block["fold_id"] == "avg")
    return {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}


def predicted(result, x):
    return np.array(result.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def by_hand(fit, query):
    of_fit = np.isin(COPIED, fit)
    rows, targets = np.concatenate([X[fit], NOISY[of_fit]]), np.concatenate([Y[fit], Y[COPIED[of_fit]]])
    return np.ravel(make_pipeline(StandardScaler(), Ridge()).fit(rows, targets).predict(query))


def test_copies_train_with_their_row_in_the_folds_the_final_model_and_the_file(tmp_path):
    names = NAMES + [f"copy{number}" for number in range(6)]
    copy_of = [None] * 24 + [NAMES[row] for row in COPIED]
    data = dataset({"spectra": np.concatenate([X, NOISY])}, y=np.concatenate([Y, Y[COPIED]]), sample_ids=names, copy_of=copy_of)
    result = run_pipeline(data.to_dict(), [KFold(4), StandardScaler(), {"model": Ridge()}], host=SklearnHost())
    rows = held_out(result)
    assert set(rows) == set(NAMES)
    for fit, held in KFold(4).split(X):
        np.testing.assert_allclose([rows[NAMES[row]] for row in held], by_hand(fit, X[held]), rtol=0, atol=1e-9)
    new = X[:4] + 0.5
    expected = by_hand(np.arange(24), new)
    saved = NativePipeline.load(result.export(tmp_path / "model.n4a"), host=SklearnHost())
    for model in (result, saved, result.retrain(data.to_dict())):
        np.testing.assert_allclose(predicted(model, new), expected, rtol=0, atol=1e-9)


def test_a_copy_adds_no_weight_to_its_unit():
    """Two rows a unit. Its rows and their copies share the weight of one unit."""
    names = NAMES + [f"copy{number}" for number in range(6)]
    copy_of = [None] * 24 + [NAMES[row] for row in COPIED]
    unit = np.concatenate([np.arange(24), COPIED]) // 2
    targets = np.array([Y[unit[:24] == one].mean() for one in unit])
    data = dataset({"spectra": np.concatenate([X, NOISY])}, y=targets, sample_ids=names, copy_of=copy_of).to_dict()
    data["dataset"]["independent_unit_ids"] = [f"u{one}" for one in unit]
    data["dataset"]["repetition_ids"] = [f"scan{row}" for row in range(30)]
    data["origin_ids"] = data["dataset"]["independent_unit_ids"]
    result = run_pipeline(data, [KFold(4), {"model": Ridge()}], host=SklearnHost())

    def weighted(fit, query):
        rows = np.concatenate([fit, 24 + np.flatnonzero(np.isin(COPIED, fit))])
        weights = 1 / np.bincount(unit[rows])[unit[rows]]
        return Ridge().fit(np.concatenate([X, NOISY])[rows], targets[rows], sample_weight=weights).predict(query)

    np.testing.assert_allclose(predicted(result, X), weighted(np.arange(24), X), rtol=0, atol=1e-9)
