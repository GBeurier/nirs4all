"""Every registered recipe runs, and its final predictions are those that nirs4all 1.10 measured.

`fixtures/historical_dual_observations.json` holds what 1.10 predicted on the test rows. Core computes with numbers of
64 bits and 1.10 used 32, so the points agree within `CLOSE`, and not to the last digit.
"""

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

import nirs4all
from nirs4all.data import DatasetConfigs

from ._datasets import dataset_path
from ._registry import PipelineCase, all_cases, by_tag, get

pytestmark = [pytest.mark.parity, pytest.mark.slow]

#: The target of the regressions goes from 0 to 140. The numbers of 32 bits of 1.10 moved a derivative after SNV, and a
#: ridge almost without a penalty, more than the other models.
CLOSE = 0.001
WIDER = {"log_range": 0.1, "uniform": 0.004, "pick": 0.004, "multistep": 0.004, "cartesian": 0.004, "count_seed": 0.004, "combined": 0.004}
#: 1.10 refused them too: a filter that reads the target cannot choose the branch of a new row.
REFUSED = ["branch_separation_by_tag", "branch_separation_by_filter"]
#: Recipes whose numbers changed on purpose, with the reason.
CHANGED = {
    "baseline_savgol_rf_kfold": "a forest splits other values with numbers of 64 bits; Core equals scikit-learn",
    "baseline_detrend_firstderiv_gbr": "the trees split other values with numbers of 64 bits; Core equals scikit-learn",
    "concat_transform_pca_svd_plsr": "1.10 fitted PCA and SVD with other rows than those of the model; Core equals scikit-learn",
    "rep_to_sources_basic": "1.10 normalized the first scan of a sample only; Core equals scikit-learn with SNV on every scan",
    "rep_to_pp_basic": "1.10 gave the raw scans to the models; Core equals scikit-learn with SNV on every scan",
    "sample_augmentation_gaussian": "the noise comes from the generator of Methods",
    "sample_augmentation_chained": "the noise comes from the generator of Methods",
    "sample_augmentation_after_savgol": "the noise comes from the generator of Methods",
    "feature_augmentation_replace_three_views": "1.10 kept the raw spectra beside the three views; Core equals scikit-learn on the views alone",
    "multi_source_sources_concat_then_rf": "a forest splits other values with numbers of 64 bits; Core equals scikit-learn",
    "generator_finetune_params_optuna": "a forest splits other values with numbers of 64 bits, so the search meets other scores",
    "generator_sample_log_uniform_alpha": "1.10 drew the parameters without a seed",
    "generator_sample_seeded_alpha": "Core equals Ridge of scikit-learn with the drawn alpha of 0.004256, to 1e-9; no drawn alpha gives the numbers of 1.10",
}


@cache
def _measured() -> dict[str, Any]:
    source = Path(__file__).with_name("fixtures") / "historical_dual_observations.json"
    cases: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))["cases"]
    return cases


def _run(case: PipelineCase, **options: Any) -> nirs4all.RunResult:
    return nirs4all.run(case.pipeline, DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs), save_charts=False, verbose=0, **options)


def _points(row: dict[str, Any]) -> dict[int, float]:
    return dict(zip(np.asarray(row["sample_indices"]).tolist(), np.asarray(row["y_pred"], float).ravel(), strict=True))


@pytest.mark.parametrize("case", [case for case in all_cases() if case.name not in REFUSED], ids=lambda case: case.name)
def test_a_recipe_runs_and_predicts_as_before(case: PipelineCase) -> None:
    result = _run(case, save_artifacts=False)
    assert np.isfinite(result.cv_best_score if result.cv_best else result.final_score)
    rows = [row for row in _measured().get(case.name, {}).get("final_rows", []) if row["partition"] == "test" and "sample_indices" in row]
    winner = _measured().get(case.name, {}).get("direct_live_winner")
    if winner:
        rows = [row for row in rows if (row["config_name"], row["model_name"]) == (winner["config_name"], winner["model_name"])]
    if len(rows) != 1 or case.name in CHANGED:
        return
    (now,) = (row for row in result.filter(partition="test", fold_id="final") if row["model_id"] == result.final["model_id"])
    if case.task == "classification":  # 1.10 numbered the classes, and Core keeps their names.
        assert now["scores"]["test"]["accuracy"] == pytest.approx(rows[0]["final_test_metrics"]["accuracy"], abs=0.01)
        return
    assert now["model_name"] == rows[0]["model_name"]
    before, after = _points(rows[0]), _points(now)
    assert before.keys() == after.keys()
    close = max([CLOSE, *(limit for word, limit in WIDER.items() if word in case.name)])
    np.testing.assert_allclose([after[row] for row in before], list(before.values()), rtol=0, atol=close)
    assert now["test_score"] == pytest.approx(rows[0]["final_test_metrics"]["rmse"], abs=close)


@pytest.mark.parametrize("case", by_tag("round_trip"), ids=lambda case: case.name)
def test_the_file_of_a_recipe_predicts_as_its_result(case: PipelineCase, tmp_path: Path) -> None:
    result = _run(case, workspace_path=tmp_path / "workspace")
    data = DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs)
    from_file = nirs4all.predict(result.export(tmp_path / "model.n4a"), data).values
    np.testing.assert_allclose(from_file, nirs4all.predict(result, data).values, rtol=1e-12)


def test_a_file_trains_again_from_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (case,) = by_tag("retrain")
    data = DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs)
    result = _run(case, workspace_path=tmp_path / "workspace")
    path, learned = result.export(tmp_path / "model.n4a"), []
    fit = PLSRegression.fit
    monkeypatch.setattr(PLSRegression, "fit", lambda self, x, y, *more, **options: learned.append(np.column_stack([x, y])) or fit(self, x, y, *more, **options))
    again = nirs4all.retrain(path, data)
    # Each fold learns from its own training rows, and the final model once from all of them.
    dataset = data.get_dataset_at(0)
    x, y = dataset.x({"partition": "train"}), dataset.y({"partition": "train"})
    rows = np.column_stack([(x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True), y])
    splits = [train for train, _ in ShuffleSplit(n_splits=3, random_state=42).split(x)]
    assert [len(one) for one in learned] == [117, 117, 117, 130]
    for found, train in zip(learned, [*splits, np.arange(130)], strict=True):
        np.testing.assert_allclose(found[np.lexsort(found.T)], rows[np.sort(train)][np.lexsort(rows[np.sort(train)].T)], rtol=1e-9)
    assert again.cv_best_score == pytest.approx(result.cv_best_score, rel=1e-12)
    np.testing.assert_allclose(nirs4all.predict(again, data).values, nirs4all.predict(result, data).values, rtol=1e-9)


@pytest.mark.parametrize("name", REFUSED)
def test_a_filter_on_the_target_does_not_choose_the_model_of_new_rows(name: str) -> None:
    """The branch of a new row would depend on the value to predict. One chain for both branches needs no choice."""
    case = get(name)
    data = DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs)
    with pytest.raises(ValueError, match="y_outlier.*cannot choose the branch of new rows"):
        nirs4all.run(case.pipeline, data, save_charts=False, verbose=0)
    recipe = case.pipeline
    next(step["branch"] for step in recipe if isinstance(step, dict) and "branch" in step)["steps"] = [roles.SNV()]
    assert nirs4all.run(recipe, data, save_charts=False, verbose=0).num_predictions > 0


def test_the_reference_recipe_keeps_its_recorded_scores() -> None:
    """SNV, a scaled target and a PLS of 10 components."""
    result = _run(get("baseline_vertical_slice"), save_artifacts=False)
    assert result.best_rmse == pytest.approx(13.28643149, abs=1e-3)
    assert result.best_r2 == pytest.approx(0.54992991, abs=1e-3)
