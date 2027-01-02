"""A sample measured 2 times by MIR, 3 times by Raman and 2 times by NIRS, against NumPy and scikit-learn."""

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from tests._core_reads import lines

SCANS = {"mir": 2, "raman": 3, "nirs": 2}
SAMPLES = [f"leaf-{number:02d}" for number in range(15)]
TRAIN = 12


@pytest.fixture(scope="module")
def measured():
    """The scans of each source, by sample and scan, and the targets. Two samples lost a Raman scan."""
    rng = np.random.default_rng(3)
    y = rng.uniform(5, 15, len(SAMPLES))
    scans = {name: y[:, None, None] * np.cos(np.arange(4)) + rng.normal(0, 2, (len(SAMPLES), count, 4)) for name, count in SCANS.items()}
    return {name: [list(rows[i, : count - (name == "raman" and i in (1, 5))]) for i in range(len(SAMPLES))] for (name, rows), count in zip(scans.items(), SCANS.values(), strict=True)}, y


def from_arrays(measured, folder, repetitions):
    scans, y = measured
    sources = {name: TensorSource(np.vstack([np.vstack(own) for own in rows]), [sample for sample, own in zip(SAMPLES, rows, strict=True) for _ in own], representation_id="tabular_numeric") for name, rows in scans.items()}
    parts = ["train"] * TRAIN + ["test"] * (len(SAMPLES) - TRAIN)
    return MultimodalDataset(sources, sample_ids=SAMPLES, y=y, partitions=parts, repetitions=repetitions)


def from_files(measured, folder, repetitions):
    scans, y = measured
    config = {"sources": [], "shared_targets": {"path": "y.csv"}, "global_params": {"delimiter": ","}, "repetitions": {"sample": "leaf", **repetitions}}
    pd.DataFrame({"leaf": SAMPLES, "protein": y}).to_csv(folder / "y.csv", index=False)
    for name, rows in scans.items():
        source = {"name": name}
        for part, kept in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, None))):
            own = [(sample, *scan) for sample, scans_of in zip(SAMPLES[kept], rows[kept], strict=True) for scan in scans_of]
            pd.DataFrame(own, columns=["leaf", *(f"{1000 + 10 * band}" for band in range(4))]).to_csv(folder / f"{name}_{part}.csv", index=False)
            source[f"{part}_x"] = f"{name}_{part}.csv"
        config["sources"].append(source)
    (folder / "leaves.json").write_text(json.dumps(config))
    return folder / "leaves.json"


def joined(scans, join):
    """The rows of each sample, by hand."""
    for own in zip(*scans.values(), strict=True):
        yield np.array([np.concatenate(choice) for choice in itertools.product(*own)]) if join == "combinations" else np.hstack([np.mean(rows, axis=0) for rows in own])[None]


@pytest.mark.parametrize("give", [from_arrays, from_files])
@pytest.mark.parametrize("join", ["mean", "combinations"])
def test_the_scans_are_joined_and_a_sample_counts_once(measured, tmp_path, give, join):
    scans, y = measured
    rows = list(joined(scans, join))

    def fitted(samples):
        weights = np.concatenate([np.full(len(rows[i]), 1 / len(rows[i])) for i in samples])
        return Ridge().fit(np.vstack([rows[i] for i in samples]), np.concatenate([np.full(len(rows[i]), y[i]) for i in samples]), sample_weight=weights)

    result = nirs4all.run([KFold(3), Ridge()], give(measured, tmp_path, {"join": join}), workspace_path=tmp_path / "ws", verbose=0, save_charts=False)

    folds = {row["fold"]: [str(name).split(":")[0] for name in row["sample_ids"]] for row in lines(result.models.score_on("scan"), partition="cv") if row["fold"][4:].isdigit()}
    assert len(folds) == 3 and sorted(itertools.chain.from_iterable(map(set, folds.values()))) == SAMPLES[:TRAIN]  # No sample in two folds.
    errors = np.empty(TRAIN)
    for own in folds.values():
        out = sorted({SAMPLES.index(name) for name in own})
        model = fitted([i for i in range(TRAIN) if i not in out])
        errors[out] = [model.predict(rows[i]).mean() - y[i] for i in out]
        assert len(own) == sum(len(rows[i]) for i in out)
    assert result.best.score() == pytest.approx(np.sqrt(np.mean(errors**2)), abs=1e-9)
    final = fitted(range(TRAIN))
    test = [final.predict(rows[i]).mean() - y[i] for i in range(TRAIN, len(SAMPLES))]
    assert result.best.score("test.rmse") == pytest.approx(np.sqrt(np.mean(np.square(test))), abs=1e-9)


def test_a_method_without_weights_names_the_samples_that_differ(measured, tmp_path):
    from sklearn.cross_decomposition import PLSRegression

    with pytest.raises(Exception, match="weighted_pls"):
        nirs4all.run([KFold(3), PLSRegression(2)], from_arrays(measured, tmp_path, {"join": "combinations"}), workspace_path=tmp_path / "ws", verbose=0, save_charts=False)
