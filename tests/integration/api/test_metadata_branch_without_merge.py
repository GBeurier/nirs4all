"""A metadata branch without a merge trains one independent model per partition."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions

pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize("save_artifacts", [True, False])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_each_partition_keeps_its_own_scores_and_export_routes_new_rows(tmp_path: Path, save_artifacts: bool) -> None:
    rng = np.random.default_rng(91)
    x = rng.normal(size=(40, 5)).astype(np.float32)
    site = np.array(["north", "south"])[np.arange(40) % 2]
    y = x[:, 0] * np.where(site == "north", 3.0, -2.0) + 5 + rng.normal(size=40) / 5
    train, test = np.arange(30), np.arange(30, 40)

    def dataset() -> SpectroDataset:
        data = SpectroDataset("sites")
        for partition, rows in (("train", train), ("test", test)):
            data.add_samples(x[rows], {"partition": partition})
            data.add_targets(y[rows])
        data.add_metadata(site[:, None], headers=["site"])
        return data

    def direct(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return np.ravel(make_pipeline(StandardScaler(), Ridge()).fit(x[fit], y[fit]).predict(x[query]))

    recipe = [KFold(3), {"branch": {"by_metadata": "site", "steps": [StandardScaler(), {"model": Ridge()}]}}]
    project, archive = tmp_path / "workspace", tmp_path / "sites.n4a"
    with nirs4all.run(recipe, dataset(), workspace_path=project, save_artifacts=save_artifacts, save_charts=False, verbose=0) as result:
        live = result.predictions.to_dicts()
        if save_artifacts:
            result.export(archive)
    with Predictions.from_workspace(project) as reopened:
        stored = reopened.to_dicts()

    for rows in (live, stored):
        for name in ("north", "south"):
            branch = [row for row in rows if row["branch_name"] == name]
            measured = {(row["partition"], str(row["fold_id"])): row for row in branch}
            assert len(measured) == len(branch)
            for fold, (fit, validation) in enumerate(KFold(3).split(train)):
                fit, validation = fit[site[fit] == name], validation[site[validation] == name]
                row = measured["val", str(fold)]
                np.testing.assert_array_equal(row["sample_indices"], validation)
                np.testing.assert_allclose(np.ravel(row["y_pred"]), direct(fit, validation), rtol=0, atol=2e-6)
            final = measured["test", "final"]
            held_out = test[site[test] == name]
            expected = direct(train[site[train] == name], held_out)
            np.testing.assert_array_equal(final["sample_indices"], held_out)
            np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=2e-6)
            assert final["test_score"] == pytest.approx(np.sqrt(np.mean((expected - y[held_out]) ** 2)), abs=2e-6)

    if save_artifacts:
        routed = np.ravel(nirs4all.predict(archive, dataset(), verbose=0).y_pred)
        expected = np.empty(40)
        for name in ("north", "south"):
            expected[site == name] = direct(train[site[train] == name], np.flatnonzero(site == name))
        np.testing.assert_allclose(routed, expected, rtol=0, atol=2e-6)
