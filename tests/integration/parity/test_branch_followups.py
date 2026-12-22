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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline.dagml.folds import _build_folds
from nirs4all.pipeline.dagml.run_paths import _reshape_for_rep_fusion
from tests.integration.pipeline.test_separation_branch_generators import create_dataset_with_metadata

from ._datasets import dataset_path
from .test_dagml_cli_runner import _equal_rep_dataset, _two_source_distinct_dataset


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_by_source_auto_cv_exports_only_explicit_source(tmp_path, monkeypatch, mechanism: str) -> None:
    """A CV archive retains all named sources and can export one explicitly."""
    from nirs4all.pipeline.bundle.loader import BundleLoader

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    names = [f"source_{index}" for index in range(dataset.features_sources())]
    pipeline = [KFold(2, shuffle=True, random_state=1), {
        "branch": {"by_source": True, "steps": {
            name: [{"model": Ridge(alpha=1.0)}] for name in names
        }},
    }, {"merge": "auto"}]
    result = nirs4all.run(
        pipeline, dataset_path("multi_distinct"), engine="dag-ml", refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert result.num_predictions > 0
    assert result.per_dataset[next(iter(result.per_dataset))]["output_topology"] == "independent_by_source"
    multi_archive = result.export(tmp_path / "all_sources.n4a")
    multi_loader = BundleLoader(multi_archive)
    output_ids = tuple(f"output:source_{index}" for index in range(len(names)))
    assert multi_loader.named_outputs == output_ids
    full_x = np.asarray(dataset.x({"partition": "test"}, "2d"))
    with pytest.raises(ValueError, match="multiple named outputs"):
        multi_loader.predict(full_x)
    outputs = multi_loader.predict_outputs(full_x)
    assert set(outputs) == set(output_ids)
    rows = [row for row in result.predictions.filter_predictions(load_arrays=True)
            if row.get("fold_id") == "final" and row.get("partition") == "test"
            and row.get("branch_name") == names[1]]
    assert len(rows) == 1
    np.testing.assert_allclose(np.asarray(outputs[output_ids[1]]).ravel(), np.asarray(rows[0]["y_pred"]).ravel(), atol=1e-6)
    archive = result.export(tmp_path / "selected.n4a", source=rows[0])
    x = np.asarray(dataset.x({"partition": "test"}, "3d", concat_source=False)[1])
    replay = BundleLoader(archive).predict(x.reshape(len(x), -1))
    np.testing.assert_allclose(np.asarray(replay).ravel(), np.asarray(rows[0]["y_pred"]).ravel(), atol=1e-6)
    full_replay = BundleLoader(archive).predict(full_x)
    np.testing.assert_allclose(np.asarray(full_replay).ravel(), np.asarray(rows[0]["y_pred"]).ravel(), atol=1e-6)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_metadata_branch_cv_without_refit_scores_all_groups(monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    """Native fan-out evaluates both metadata groups without fitting final models."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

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
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", refit=False, save_artifacts=False, verbose=0)
    assert native.cv_best_score == pytest.approx(expected, rel=1e-6)
    assert native._dagml_refit_artifacts == []
    rows = native.predictions.filter_predictions(load_arrays=True)
    assert {row["partition"] for row in rows} == {"train", "val", "test"}
    assert {row["branch_name"] for row in rows} == {"site_A", "site_B"}
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT"
               for frame in native._dagml_node_results)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_augmented_metadata_branch_cv_without_refit(monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    """The branch consumes augmented fold training rows and scores held-out rows."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    pipeline = [
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha=1.0)}]}},
    ]
    native = nirs4all.run(pipeline, create_dataset_with_metadata(), engine="dag-ml", refit=False, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    assert np.isfinite(native.cv_best_score)
    assert native._dagml_refit_artifacts == []
    assert {row["partition"] for row in native.predictions.filter_predictions()} == {"train", "val", "test"}
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT"
               for frame in native._dagml_node_results)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_by_source_auto_cv_without_refit_matches_direct_oracle(monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    """CV-only keeps independent source scores; legacy's shared score is not a source oracle."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = [
        splitter,
        {"branch": {"by_source": True, "steps": {
            "source_0": [PLSRegression(3)], "source_1": [PLSRegression(3)],
        }}},
        {"merge": {"sources": "concat"}},
    ]
    dataset = _two_source_distinct_dataset()
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", refit=False, save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    assert native._dagml_refit_artifacts == []
    rows = native.predictions.filter_predictions(load_arrays=True)
    assert {row["partition"] for row in rows} == {"train", "val", "test"}
    assert {row["branch_name"] for row in rows} == {"source_0", "source_1"}
    folds = _build_folds(splitter, dataset, dataset.index_column("sample", {"partition": "train"}), set())
    for source_index in range(2):
        expected: dict[int, tuple[float, float]] = {}
        for train, validation in folds:
            train_x = np.asarray(dataset.x_rows(train, layout="2d", concat_source=False)[source_index])
            validation_x = np.asarray(dataset.x_rows(validation, layout="2d", concat_source=False)[source_index])
            train_y = np.asarray(dataset.y({"sample": train})).ravel()
            validation_y = np.asarray(dataset.y({"sample": validation})).ravel()
            model = PLSRegression(3).fit(train_x, train_y)
            expected.update({sample: (float(target), float(prediction)) for sample, target, prediction
                             in zip(validation, validation_y, model.predict(validation_x).ravel(), strict=True)})
        sample_ids = sorted(expected)
        oracle = float(np.sqrt(mean_squared_error(
            [expected[sample][0] for sample in sample_ids],
            [expected[sample][1] for sample in sample_ids],
        )))
        average = next(row for row in rows if row["partition"] == "val" and row["branch_name"] == f"source_{source_index}" and row["fold_id"] == "avg")
        assert average["val_score"] == pytest.approx(oracle, abs=1e-9)
    assert all((frame.get("result") or frame).get("lineage", {}).get("phase") != "REFIT"
               for frame in native._dagml_node_results)


def test_metadata_model_branches_without_merge_keep_partition_predictions() -> None:
    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha=1.0)}]}},
    ]
    dataset = create_dataset_with_metadata()
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    labels = dict(zip(dataset.index_column("sample", {}), dataset.metadata_column("site", {}), strict=True))
    validation = [row for row in native.predictions.filter_predictions(load_arrays=True) if row["partition"] == "val" and str(row["fold_id"]).isdigit()]
    assert {row["branch_name"] for row in validation} == {"site_A", "site_B"}
    for row in validation:
        assert row["sample_indices"]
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
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    average_rows = [
        row for row in native.predictions.filter_predictions(load_arrays=True)
        if row["partition"] == "val" and row["fold_id"] == "avg"
    ]
    by_variant: dict[str, set[str]] = {}
    for row in average_rows:
        variant_id = row["result_metadata"]["dagml_projection"]["variant_id"]
        by_variant.setdefault(variant_id, set()).add(row["branch_name"])
    assert len(by_variant) == 4  # Two independent choices at each of two metadata sites.
    assert all(branches == {"site_A", "site_B"} for branches in by_variant.values())

    archive = native.export(tmp_path / "metadata_operator_product.n4a")
    x = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    groups = dataset.metadata_column("site", {"partition": "train"})
    with pytest.raises(ValueError, match="metadata.*site"):
        nirs4all.predict(archive, x, engine="dag-ml")
    replayed = nirs4all.predict(archive, {"X": x, "metadata": {"site": groups}}, engine="dag-ml")
    final_rows = [
        row for row in native.predictions.filter_predictions(load_arrays=True)
        if row["partition"] == "train" and row["fold_id"] == "final"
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
    native = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml", save_artifacts=False, verbose=0)
    selected = native.per_dataset["regression"]["selected_branch"]
    assert selected in {"pls", "ridge"}
    assert native.per_dataset["regression"]["selected_branch_id"] == {"pls": 0, "ridge": 1}[selected]
    scored = [row for row in native.predictions.filter_predictions(load_arrays=True) if row["branch_name"] == selected and row["partition"] == "test" and row["fold_id"] == "final"]
    assert len(scored) == 1
    archive = native.export(tmp_path / "branch_selected.n4a")
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    assert scored[0]["sample_indices"] == dataset.index_column("sample", {"partition": "test"})
    features = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    sample_ids = list(scored[0]["metadata"]["physical_sample_id"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replayed = nirs4all.predict(archive, {"X": features, "sample_ids": sample_ids}, engine="dag-ml")
    assert replayed.sample_ids == sample_ids
    np.testing.assert_allclose(np.asarray(replayed.y_pred).ravel(), np.asarray(scored[0]["y_pred"]).ravel(), atol=1e-6)
    # Without IDs the rows are evaluated in another order, which moves the last float32 digits, as in 1.10.0.
    replayed_without_ids = nirs4all.predict(archive, features, engine="dag-ml")
    np.testing.assert_allclose(np.asarray(replayed_without_ids.y_pred).ravel(), np.asarray(scored[0]["y_pred"]).ravel(), rtol=1e-5)
    # Rows are evaluated in the order of their IDs, as in 1.10.0. Renaming can
    # therefore change the float32 rounding of a row, and nothing else. The
    # replay of 1.10.0 differs from its stored prediction by 1.52e-6 relative here.
    renamed_ids = [f"held-{i:03d}" for i in reversed(range(len(features)))]
    renamed = nirs4all.predict(archive, {"X": features, "sample_ids": renamed_ids}, engine="dag-ml")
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
    native = nirs4all.run(sibling, dataset_path("regression"), engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    direct = nirs4all.run(explicit, dataset_path("regression"), engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.execution_engine == "dag-ml"
    assert native.best_rmse == pytest.approx(direct.best_rmse, abs=1e-9)


def test_rep_to_sources_by_source_matches_per_source_oracle() -> None:
    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = [
        {"rep_to_sources": "sample_id"}, splitter,
        {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=3)}]}},
        {"merge": {"sources": "concat"}},
    ]
    native = nirs4all.run(pipeline, _equal_rep_dataset(), engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.num_predictions > 0
    reshaped = _equal_rep_dataset()
    _reshape_for_rep_fusion({"rep_to_sources": "sample_id"}, reshaped)
    pool = reshaped.index_column("sample", {"partition": "train"})
    folds = _build_folds(splitter, reshaped, pool, set())
    native_avg = {row["branch_name"]: row for row in native.predictions.filter_predictions(load_arrays=True) if row["partition"] == "val" and row["fold_id"] == "avg"}
    assert set(native_avg) == {"source_0", "source_1", "source_2"}
    for source_index in range(3):
        predictions: dict[int, float] = {}
        targets: dict[int, float] = {}
        for train, validation in folds:
            train_x = np.asarray(reshaped.x_rows(train, layout="2d", concat_source=False)[source_index])
            validation_x = np.asarray(reshaped.x_rows(validation, layout="2d", concat_source=False)[source_index])
            train_y = np.asarray(reshaped.y({"sample": train})).ravel()
            validation_y = np.asarray(reshaped.y({"sample": validation})).ravel()
            model = PLSRegression(n_components=3).fit(train_x, train_y)
            for sample, prediction, target in zip(validation, model.predict(validation_x).ravel(), validation_y, strict=True):
                predictions[sample], targets[sample] = float(prediction), float(target)
        ids = sorted(predictions)
        oracle = float(np.sqrt(mean_squared_error([targets[sample] for sample in ids], [predictions[sample] for sample in ids])))
        assert native_avg[f"source_{source_index}"]["val_score"] == pytest.approx(oracle, abs=1e-9)


@pytest.mark.parametrize("generate_second_source", [False, True])
def test_by_source_operator_generator_matches_per_source_oracle(generate_second_source: bool) -> None:
    """Independent operator choices must score the intended source-local fits."""
    splitter = ShuffleSplit(n_splits=2, random_state=42)
    dataset = _two_source_distinct_dataset()
    pipeline = [
        {"y_processing": MinMaxScaler()},
        splitter,
        {"branch": {"by_source": True, "steps": {
            "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
            "source_1": (
                [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)]
                if generate_second_source else [StandardScaler(), PLSRegression(5)]
            ),
        }}},
        {"merge": {"sources": "concat"}},
    ]
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.num_predictions > 0

    pool = dataset.index_column("sample", {"partition": "train"})
    targets = dict(zip(pool, np.asarray(dataset.y({"partition": "train"})).ravel(), strict=True))
    folds = _build_folds(splitter, dataset, pool, set())

    def oracle(source_index: int, scaler: StandardScaler | MinMaxScaler) -> float:
        predictions: dict[int, list[float]] = defaultdict(list)
        for train, validation in folds:
            train_x = np.asarray(dataset.x_rows(train, layout="2d", concat_source=False)[source_index])
            validation_x = np.asarray(dataset.x_rows(validation, layout="2d", concat_source=False)[source_index])
            model = make_pipeline(scaler, PLSRegression(5)).fit(train_x, [targets[sample] for sample in train])
            for sample, prediction in zip(validation, model.predict(validation_x).ravel(), strict=True):
                predictions[sample].append(float(prediction))
        samples = sorted(predictions)
        return float(np.sqrt(mean_squared_error(
            [targets[sample] for sample in samples],
            [np.mean(predictions[sample]) for sample in samples],
        )))

    expected_source_0 = sorted([oracle(0, StandardScaler()), oracle(0, MinMaxScaler())])
    expected_source_1 = sorted([oracle(1, StandardScaler()), oracle(1, MinMaxScaler())]) if generate_second_source else [oracle(1, StandardScaler())]
    averages: dict[str, dict[str, float]] = defaultdict(dict)
    for row in native.predictions.filter_predictions(load_arrays=True):
        if row["partition"] != "val" or row["fold_id"] != "avg":
            continue
        assert len(row["y_pred"]) > 0, "every variant must retain every source's OOF predictions"
        variant_id = row["result_metadata"]["dagml_projection"]["variant_id"]
        averages[variant_id][row["branch_name"]] = row["val_score"]
    assert len(averages) == (4 if generate_second_source else 2)
    assert all(set(branches) == {"source_0", "source_1"} for branches in averages.values())
    assert sorted(branches["source_0"] for branches in averages.values()) == pytest.approx(sorted(expected_source_0 * len(expected_source_1)), abs=1e-9)
    assert sorted(branches["source_1"] for branches in averages.values()) == pytest.approx(sorted(expected_source_1 * 2), abs=1e-9)
    # The native decision ranks on the first source. The refitted variant combines
    # the best choice of each source, whatever its rank among the ties.
    outcome = native._dagml_training_outcome
    assert outcome["selection_output_id"] == "output:source_0"
    decision = next(iter(outcome["execution_bundle"]["selections"].values()))
    ranked = sorted(averages, key=lambda variant: (averages[variant]["source_0"], variant))
    assert [candidate["candidate_id"] for candidate in decision["ranked_candidates"]] == ranked
    assert [candidate["score"] for candidate in decision["ranked_candidates"]] == [
        averages[variant]["source_0"] for variant in ranked
    ]
    assert [candidate["rank"] for candidate in decision["ranked_candidates"]] == list(range(1, len(ranked) + 1))
    assert decision["selected_score"] == pytest.approx(min(expected_source_0), abs=1e-9)
    if generate_second_source:
        # Source_1 choices leave the selected source's evidence exactly equal:
        # the native total-order tie break must use the original variant ID.
        assert decision["ranked_candidates"][0]["score"] == decision["ranked_candidates"][1]["score"]
        assert ranked[0] < ranked[1]
    final_variants = {
        row["result_metadata"]["dagml_projection"]["variant_id"]
        for row in native.predictions.filter_predictions(load_arrays=True)
        if row["fold_id"] == "final"
    }
    assert len(final_variants) == 1
    kept = averages[decision["selected_candidate_id"]]
    assert final_variants.pop() == decision["selected_candidate_id"]
    assert kept == pytest.approx({"source_0": min(expected_source_0), "source_1": min(expected_source_1)}, abs=1e-9)
    assert native.cv_best_score == pytest.approx(min(min(branches.values()) for branches in averages.values()), abs=1e-9)


@pytest.mark.parametrize("in_process", [True, False], ids=["in_process", "cli"])
def test_by_source_operator_product_refits_two_ranked_variants(monkeypatch: pytest.MonkeyPatch, in_process: bool) -> None:
    """Each selected product refits both source models in either runtime."""
    from ._dagml_cli import dagml_cli_path

    if not in_process:
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if in_process else "0")
    pipeline = [
        ShuffleSplit(n_splits=2, random_state=42),
        {"branch": {"by_source": True, "steps": {
            "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
            "source_1": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
        }}},
        {"merge": {"sources": "concat"}},
    ]

    native = nirs4all.run(pipeline, _two_source_distinct_dataset(), engine="dag-ml", refit={"top_k": 2}, save_artifacts=False, verbose=0)
    selected = native.per_dataset[next(iter(native.per_dataset))]["selected_refit_variant_ids"]
    assert len(selected) == 2
    final_variants = {
        row["result_metadata"]["dagml_projection"]["variant_id"]
        for row in native.predictions.filter_predictions() if row["fold_id"] == "final"
    }
    assert final_variants == set(selected)
    assert all(sum(variant_id in artifact["artifact_id"] for artifact in native._dagml_refit_artifacts) == 2 for variant_id in selected)
    native.close()


def test_named_branches_share_one_split_and_export_the_selected_checkpoint(tmp_path, monkeypatch):
    """Two sibling regressors in the same branch remain distinct candidates."""
    from tests._runner_guard import forbid_pipeline_runner

    forbid_pipeline_runner(monkeypatch)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 6)).astype(np.float32)
    y = (x @ np.arange(1.0, 7.0)).astype(np.float32)
    splitter = KFold(3, shuffle=True)
    split = splitter.split
    calls = []

    def capture(*args, **kwargs):
        calls.append(1)
        return split(*args, **kwargs)

    monkeypatch.setattr(splitter, "split", capture)
    pipeline = [
        {"y_processing": StandardScaler()}, splitter,
        {"branch": {
            "linear": [StandardScaler(), {"model": Ridge(100), "name": "weak"}, {"model": Ridge(0.01), "name": "strong"}],
            "other": [{"model": Ridge(1000), "name": "baseline"}],
        }},
    ]
    result = nirs4all.run(pipeline, (x, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert len(calls) == 1
    assert next(iter(result.per_dataset.values()))["selected_branch"] == "linear"
    assert next(iter(result.per_dataset.values()))["selected_branch_id"] == 0
    rows = result.predictions.filter_predictions(load_arrays=True)
    for fold in range(3):
        validation = [r for r in rows if r["partition"] == "val" and str(r["fold_id"]) == str(fold)]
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


def test_named_branches_continue_the_random_numbers_of_the_branch_before(tmp_path) -> None:
    """With ``random_state``, an unseeded model draws after the branch before it, as in SDK 1.10.0.

    The reference seeds NumPy once, then fits the folds and the final model of each branch in turn.
    A new start in each branch would give the first forest of every branch the same draws.
    """
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 5)).astype(np.float32)
    y = (x @ [1, -1, 0.5, 0, 0] + rng.normal(size=60) * 0.3).astype(np.float32)
    scalers = {"a": [StandardScaler()], "b": [MinMaxScaler()], "c": []}

    expected = {}
    np.random.seed(3)
    for name, steps in scalers.items():
        model = make_pipeline(*steps, RandomForestRegressor(5))
        for fold, (train, validation) in enumerate(KFold(3).split(x[:45])):
            predicted = model.fit(x[train], y[train]).predict(x[validation])
            expected[name, str(fold), "val"] = np.sqrt(mean_squared_error(y[validation], predicted))
        expected[name, "final", "test"] = np.sqrt(mean_squared_error(y[45:], model.fit(x[:45], y[:45]).predict(x[45:])))

    branches = {name: [*steps, RandomForestRegressor(5)] for name, steps in scalers.items()}
    data = {"train_x": x[:45], "train_y": y[:45], "test_x": x[45:], "test_y": y[45:]}
    with nirs4all.run([KFold(3), {"branch": branches}], data, random_state=3, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = {(row["branch_name"], str(row["fold_id"]), row["partition"]): row for row in result.predictions.filter_predictions()}
        measured = {key: rows[key][f"{key[2]}_score"] for key in expected}
    assert measured == pytest.approx(expected, rel=1e-6)
