"""Public parity cases for independent branch models and repetition sources.

Historical comparison values were measured with SDK 1.10.0 on the same fixtures and recipes.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from tests.integration.pipeline.test_separation_branch_generators import create_dataset_with_metadata

from ._datasets import dataset_path
from .test_dagml_cli_runner import _equal_rep_dataset, _two_source_distinct_dataset


def test_metadata_branch_cv_without_refit_scores_all_groups() -> None:
    """Native fan-out evaluates both metadata groups without fitting final models."""

    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha=1.0)}]}},
    ]
    dataset = create_dataset_with_metadata()
    x, y = np.asarray(dataset.x({"partition": "train"}, layout="2d")), np.ravel(dataset.y({"partition": "train"}))
    site = np.asarray(dataset.metadata_column("site", {"partition": "train"})).astype(str)
    held_out = defaultdict(list)
    for train, validation in ShuffleSplit(n_splits=2, random_state=42).split(x):
        for name in ("site_A", "site_B"):
            fit, rows = train[site[train] == name], validation[site[validation] == name]
            for row, value in zip(rows, Ridge(alpha=1.0).fit(x[fit], y[fit]).predict(x[rows]), strict=True):
                held_out[row].append(value)
    # One score for the rows of both sites. SDK 1.10.0 gave the score of site_A alone, 0.4512.
    expected = np.sqrt(np.mean([(np.mean(values) - y[row]) ** 2 for row, values in held_out.items()]))
    native = nirs4all.run(pipeline, dataset, refit=False, save_artifacts=False, verbose=0)
    assert native.cv_best_score == pytest.approx(expected, rel=1e-6)
    rows = native.predictions.filter_predictions()
    assert {row["partition"] for row in rows} == {"train", "val", "test"}
    assert {row["branch_name"] for row in rows} == {"site_A", "site_B", None}  # None: the rows of both sites
    assert native.final is None


def test_augmented_metadata_branch_cv_without_refit() -> None:
    """The branch consumes augmented fold training rows and scores held-out rows."""

    pipeline = [
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha=1.0)}]}},
    ]
    native = nirs4all.run(pipeline, create_dataset_with_metadata(), refit=False, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    assert np.isfinite(native.cv_best_score)
    assert {row["partition"] for row in native.predictions.filter_predictions()} == {"train", "val", "test"}
    assert native.final is None


def test_by_source_auto_cv_without_refit_matches_direct_oracle() -> None:
    """CV-only keeps independent source scores; legacy's shared score is not a source oracle."""

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = [
        splitter,
        {"branch": {"by_source": True, "steps": {
            "source_0": [PLSRegression(3)], "source_1": [PLSRegression(3)],
        }}},
        {"merge": {"sources": "concat"}},
    ]
    dataset = _two_source_distinct_dataset()
    native = nirs4all.run(pipeline, dataset, refit=False, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    rows = native.predictions.filter_predictions()
    assert {row["partition"] for row in rows} == {"train", "val", "test"}
    assert {row["branch_name"] for row in rows} == {"source_0", "source_1"}
    assert native.final is None
    y = np.ravel(dataset.y({"partition": "train"}))
    for source_index, x in enumerate(dataset.x({"partition": "train"}, layout="2d", concat_source=False)):
        average = next(row for row in rows if row["partition"] == "val" and row["branch_name"] == f"source_{source_index}" and row["fold_id"] == "avg")
        assert average["val_score"] == pytest.approx(root_mean_squared_error(y, cross_val_predict(PLSRegression(3), x, y, cv=splitter)), abs=1e-9)


def test_metadata_model_branches_without_merge_keep_partition_predictions() -> None:
    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha=1.0)}]}},
    ]
    dataset = create_dataset_with_metadata()
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    labels = dict(zip(dataset.index_column("sample", {}), dataset.metadata_column("site", {}), strict=True))
    validation = [row for row in native.predictions.filter_predictions() if row["partition"] == "val" and str(row["fold_id"]).removeprefix("fold").isdigit() and row["branch_name"]]
    assert {row["branch_name"] for row in validation} == {"site_A", "site_B"}
    for row in validation:
        assert len(row["sample_indices"])
        assert all(labels[sample] == row["branch_name"] for sample in row["sample_indices"])


def test_metadata_operator_product_select_archive_replays_fitted_chains(tmp_path) -> None:
    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {
            "by_metadata": "site",
            "steps": [{"_or_": [StandardScaler(), MinMaxScaler()]}, Ridge(alpha=1.0)],
        }},
    ]
    dataset = create_dataset_with_metadata()
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    average_rows = [
        row for row in native.predictions.filter_predictions()
        if row["partition"] == "val" and row["fold_id"] == "avg" and row["branch_name"]  # Not the join of the groups
    ]
    by_variant: dict[str, set[str]] = {}
    for row in average_rows:
        variant_id = row["variant_id"]
        by_variant.setdefault(variant_id, set()).add(row["branch_name"])
    assert len(by_variant) == 4  # Two independent choices at each of two metadata sites.
    assert all(branches == {"site_A", "site_B"} for branches in by_variant.values())

    archive = native.export(tmp_path / "metadata_operator_product.n4a")
    x = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    groups = dataset.metadata_column("site", {"partition": "train"})
    with pytest.raises(ValueError, match="metadata.*site"):
        nirs4all.predict(archive, x)
    replayed = nirs4all.predict(archive, {"X": x, "metadata": {"site": groups}})
    final_rows = [
        row for row in native.predictions.filter_predictions()
        if row["partition"] == "train" and row["fold_id"] == "final" and row["branch_name"]
    ]
    assert {row["branch_name"] for row in final_rows} == {"site_A", "site_B"}
    expected = np.full(len(x), np.nan)
    for row in final_rows:
        expected[np.asarray(row["sample_indices"], dtype=int)] = np.asarray(row["y_pred"]).ravel()
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(np.asarray(replayed.y_pred).ravel(), expected, atol=1e-9)


def test_branch_only_archive_replays_native_selected_refit(tmp_path) -> None:
    pipeline = [
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": {
            "pls": [{"model": PLSRegression(n_components=3)}],
            "ridge": [{"model": Ridge(alpha=1.0)}],
        }},
    ]
    native = nirs4all.run(pipeline, dataset_path("regression"), save_artifacts=False, verbose=0)
    selected = native.best["branch_name"]
    assert selected in {"pls", "ridge"}
    scored = [row for row in native.predictions.filter_predictions() if row["branch_name"] == selected and row["partition"] == "test" and row["fold_id"] == "final"]
    assert len(scored) == 1
    archive = native.export(tmp_path / "branch_selected.n4a")
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    assert list(scored[0]["sample_indices"]) == dataset.index_column("sample", {"partition": "test"})
    features = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    sample_ids = list(scored[0]["sample_ids"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replayed = nirs4all.predict(archive, {"X": features, "sample_ids": sample_ids})
    assert replayed.sample_ids == sample_ids
    np.testing.assert_allclose(np.asarray(replayed.y_pred).ravel(), np.asarray(scored[0]["y_pred"]).ravel(), atol=1e-6)
    # Without IDs the rows are evaluated in another order, which moves the last float32 digits, as in 1.10.0.
    replayed_without_ids = nirs4all.predict(archive, features)
    np.testing.assert_allclose(np.asarray(replayed_without_ids.y_pred).ravel(), np.asarray(scored[0]["y_pred"]).ravel(), rtol=1e-5)
    # Rows are evaluated in the order of their IDs, as in 1.10.0. Renaming can
    # therefore change the float32 rounding of a row, and nothing else. The
    # replay of 1.10.0 differs from its stored prediction by 1.52e-6 relative here.
    renamed_ids = [f"held-{i:03d}" for i in reversed(range(len(features)))]
    renamed = nirs4all.predict(archive, {"X": features, "sample_ids": renamed_ids})
    assert renamed.sample_ids == renamed_ids
    np.testing.assert_allclose(renamed.y_pred, replayed.y_pred, rtol=1e-5)
    np.testing.assert_allclose(replayed_without_ids.y_pred, replayed.y_pred, rtol=1e-5)


def test_stacking_meta_sibling_param_matches_explicit_estimator() -> None:
    prefix = [
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": [[{"model": PLSRegression(n_components=3)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": "predictions"},
    ]
    sibling = [*prefix, {"model": Ridge(), "alpha": 0.2}]
    explicit = [*prefix, {"model": Ridge(alpha=0.2)}]
    native = nirs4all.run(sibling, dataset_path("regression"), save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    direct = nirs4all.run(explicit, dataset_path("regression"), save_artifacts=False, verbose=0)
    assert native.best_rmse == pytest.approx(direct.best_rmse, abs=1e-9)


def test_rep_to_sources_by_source_matches_per_source_oracle() -> None:
    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = [
        {"rep_to_sources": "sample_id"}, splitter,
        {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=3)}]}},
        {"merge": {"sources": "concat"}},
    ]
    native = nirs4all.run(pipeline, _equal_rep_dataset(), save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    dataset = _equal_rep_dataset()
    x = np.asarray(dataset.x({}, layout="2d")).reshape(-1, 3, dataset.num_features)
    y = np.asarray(dataset.y({})).reshape(-1, 3)[:, 0]
    native_avg = {row["branch_name"]: row for row in native.predictions.filter_predictions() if row["partition"] == "val" and row["fold_id"] == "avg"}
    assert set(native_avg) == {"rep_0", "rep_1", "rep_2"}  # The names of the sources that the step makes
    for source_index in range(3):
        oof = cross_val_predict(PLSRegression(n_components=3), x[:, source_index], y, cv=splitter)
        assert native_avg[f"rep_{source_index}"]["val_score"] == pytest.approx(root_mean_squared_error(y, oof), abs=1e-9)


def test_two_ranked_variants_and_the_best_of_each_source_are_refitted() -> None:
    """1.10 ranked the pairs of choices of the sources. Each source has its own candidates now."""

    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_source": True, "steps": {
            "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
            "source_1": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
        }}},
        {"merge": {"sources": "concat"}},
    ]

    native = nirs4all.run(pipeline, _two_source_distinct_dataset(), refit={"top_k": 2}, save_artifacts=False, verbose=0)
    ranked = native.top(4, load_arrays=False)
    best = {row["branch_name"]: row["variant_id"] for row in reversed(ranked)}
    assert set(best) == {"source_0", "source_1"}
    selected = {row["variant_id"] for row in ranked[:2]} | set(best.values())
    final_variants = {
        row["variant_id"]
        for row in native.predictions.filter_predictions() if row["fold_id"] == "final"
    }
    assert final_variants == selected
    native.close()


def test_named_branches_share_one_split_and_export_the_selected_checkpoint(tmp_path, monkeypatch):
    """Two sibling regressors in the same branch remain distinct candidates."""

    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 6)).astype(np.float32)
    y = (x @ np.arange(1.0, 7.0)).astype(np.float32)
    splitter = KFold(3, shuffle=True)
    pipeline = [
        {"y_processing": StandardScaler()}, splitter,
        {"branch": {
            "linear": [StandardScaler(), {"model": Ridge(100), "name": "weak"}, {"model": Ridge(0.01), "name": "strong"}],
            "other": [{"model": Ridge(1000), "name": "baseline"}],
        }},
    ]
    result = nirs4all.run(pipeline, (x, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert result.best["branch_name"] == "linear"
    rows = result.predictions.filter_predictions()
    for fold in range(3):
        validation = [r for r in rows if r["partition"] == "val" and str(r["fold_id"]) == f"fold{fold}"]
        assert {(r["branch_name"], r["model_name"]) for r in validation} == {("linear", "weak"), ("linear", "strong"), ("other", "baseline")}
        assert len({tuple(r["sample_indices"]) for r in validation}) == 1
    archive = result.export(tmp_path / "best.n4a")
    target = StandardScaler()
    scaled_y = target.fit_transform(y.astype(float)[:, None]).ravel()
    fitted = make_pipeline(StandardScaler(), Ridge(0.01)).fit(x, scaled_y)
    expected = target.inverse_transform(fitted.predict(x).astype(float)[:, None]).ravel()
    predict = Ridge.predict
    replayed = []

    def check_checkpoint(model, X):
        np.testing.assert_allclose(model.coef_, fitted[-1].coef_, rtol=0, atol=1e-6)
        np.testing.assert_allclose(model.intercept_, fitted[-1].intercept_, rtol=0, atol=1e-6)
        replayed.append(model.alpha)
        return predict(model, X)

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected refit"))
    monkeypatch.setattr(Ridge, "predict", check_checkpoint)
    actual = np.ravel(nirs4all.predict(archive, x).y_pred)
    assert replayed == [0.01]
    final, = [r for r in rows if r["partition"] == "train" and r["fold_id"] == "final" and r["model_name"] == "strong"]
    # Replay batches rows in sample ID order. Float32 BLAS can round the last
    # few rows differently, and the inverse target transform scales that error.
    np.testing.assert_allclose(actual, np.ravel(final["y_pred"]), rtol=0, atol=4 * np.finfo(np.float32).eps * target.scale_[0])
    np.testing.assert_allclose(actual, expected, atol=1e-5)


