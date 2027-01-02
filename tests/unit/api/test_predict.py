"""Unit tests for the public ``nirs4all.predict`` helper."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines


def test_predict_names_a_model_file_that_does_not_exist(tmp_path):
    missing = tmp_path / "missing.n4a"
    for model in (missing, str(missing)):
        with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
            nirs4all.predict(model, np.zeros((2, 3)))


def test_explain_names_a_model_file_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no model file .*missing\.n4a"):
        nirs4all.explain(tmp_path / "missing.n4a", np.zeros((2, 3)), plots_visible=False)


def test_a_model_on_several_sources_predicts_a_dataset():
    rng = np.random.default_rng(3)
    spectra, markers = rng.normal(size=(40, 12)), rng.normal(size=(40, 3))
    target = spectra[:, 0] + markers[:, 1]

    def dataset(rows, partition):
        made = SpectroDataset("two_sources")
        made.add_samples([spectra[rows], markers[rows]], {"partition": partition})
        return made

    training = dataset(slice(0, 30), "train")
    training.add_targets(target[:30].reshape(-1, 1))
    recipe = [KFold(3), {"branch": {"by_source": True, "steps": {"source_0": [StandardScaler()], "source_1": [StandardScaler()]}}}, {"merge": "concat"}, Ridge()]
    with nirs4all.run(recipe, training, save_artifacts=False, verbose=0) as result:
        predicted = nirs4all.predict(result, dataset(slice(30, 40), "test")).predicted

    joined = np.hstack([spectra, markers])
    expected = make_pipeline(StandardScaler(), Ridge()).fit(joined[:30], target[:30]).predict(joined[30:])
    np.testing.assert_allclose(predicted, expected)


def test_sources_with_sample_ids_are_joined_by_these_ids(tmp_path):
    rng = np.random.default_rng(42)
    blocks, bands = [rng.normal(size=(44, 3)), rng.normal(size=(44, 4))], [["1000", "1100", "1200"], ["4000", "4100", "4200", "4300"]]
    target = 3 * blocks[0][:, 0] - 4 * blocks[1][:, 1]
    data = SpectroDataset("two_sources")
    data.add_samples([block[:36] for block in blocks], wavelengths=bands, unit="cm-1")
    data.add_targets(target[:36])
    each = [Ridge(alpha=1.7).fit(block[:36], target[:36]).predict(block[36:]) for block in blocks]
    names = [f"leaf.{row}" for row in range(36, 44)]

    def asked(first_axis=(1000, 1100, 1200)):
        rows = {"sample_ids": names[::-1]}
        return {"sample_ids": names, "sources": {
            "source_1": {**rows, "values": blocks[1][36:][::-1]}, "source_0": {**rows, "values": blocks[0][36:][::-1], "feature_axis_cm1": first_axis},
        }}

    with nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [Ridge(alpha=1.7)]}}, {"merge": "mean"}], data, verbose=0, save_artifacts=False) as result:
        result.export(tmp_path / "mean.n4a")
        for model in (result, tmp_path / "mean.n4a"):
            predicted = nirs4all.predict(model, asked())
            np.testing.assert_allclose(np.ravel(predicted.predicted), np.mean(each, axis=0))
            assert list(predicted.sample_ids) == names
            labels = {"groups": list("aabbccdd"), "metadata": {"site": range(8)}}
            np.testing.assert_array_equal(nirs4all.predict(model, {**asked(), **labels}).predicted, predicted.predicted)
        with pytest.raises(ValueError, match="not in both"):
            nirs4all.predict(result, asked(), sample_ids=names)
        with pytest.raises(ValueError, match="lacks 1 band.* 1200"):
            nirs4all.predict(result, asked((1000, 1100, 1250)))
    with nirs4all.run([KFold(3), {"branch": {"by_source": True, "steps": [Ridge(alpha=1.7)]}}], data, verbose=0, save_artifacts=False) as result:
        rows = {row["branch"]: row for row in lines(result, fold="refit", partition="train")}
        for name, expected in zip(("source_0", "source_1"), each, strict=True):
            np.testing.assert_allclose(np.ravel(nirs4all.predict(rows[name]["model"], asked()).predicted), expected)
