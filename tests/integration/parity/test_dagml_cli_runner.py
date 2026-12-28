"""Integration tests for the dag-ml-cli runner (migration phase 2b-ii.3).

Two layers: (1) a CI-safe plan-level test that the assembled executable DSL actually produces
non-empty per-node data_bindings + a materialized fold_set (the fix for the empty-data_views /
fold_id=None defect), needing only the dag_ml wheel; (2) a skippable end-to-end test that runs
the real dag-ml-cli binary driving the nirs4all process adapter and checks the FIT_CV OOF
predictions match a direct sklearn KFold OOF — proving dag-ml operationally executes the
nirs4all core for a model-on-raw-features pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from nirs4all.data.config import DatasetConfigs

from ._datasets import dataset_path


def _oof_avg_row_count(workdir: Path, subdir: str) -> int | None:
    """The WINNER's OOF cross-fold-average ``row_count`` for a run — engine-agnostic.

    The subprocess path (Mechanism A) writes ``<subdir>/bundle.json``; the cross-fold OOF average
    is a ``scores.reports`` entry with ``partition == "validation"`` and ``fold_id == "avg"``, and
    ``row_count`` is the number of samples validated in the OOF (the leakage/coverage check). The
    in-process path (Mechanism B, ``N4A_DAGML_INPROCESS=1``) writes NO bundle.json — the native
    ScoreSet is returned in-memory and mapped straight to the RunResult, which does not preserve
    ``row_count`` — so this returns ``None``. Callers assert the disk value only when it is present
    (subprocess) and always assert the RunResult ``cv_best_score`` parity, which both engines expose.

    A native generation sweep now surfaces EVERY variant's validation reports (dag-ml #55), so the
    bundle carries one ``avg`` per variant: the WINNER's native re-tagged ``variant_id == None`` plus
    each LOSER's ``variant_id``-stamped avg. The single SELECTED OOF average is the winner's — the
    ``variant_id is None`` row — so we assert there is exactly one of THOSE and return its row_count.
    """
    bundle_path = workdir / subdir / "bundle.json"
    if not bundle_path.exists():
        return None
    winner_avg = [report for report in json.loads(bundle_path.read_text())["scores"]["reports"] if report["partition"] == "validation" and report.get("fold_id") == "avg" and report.get("variant_id") is None]
    assert len(winner_avg) == 1, "the bundle scores must carry exactly one SELECTED (winner) cross-fold OOF average"
    return int(winner_avg[0]["row_count"])


pytestmark = [pytest.mark.parity]

pytest.importorskip("dag_ml", reason="dag-ml not importable (core dependency; broken install?)")

from tests._core_reads import predict_stored

_N_SPLITS = 3


@pytest.mark.parametrize("input_kind", ["steps", "pipeline", "str_path", "path"])
def test_dagml_public_run_accepts_documented_pipeline_inputs(tmp_path, input_kind) -> None:
    """The recipe under `steps` or `pipeline`, or in a YAML file, gives the scores of its scikit-learn chain."""
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline

    import nirs4all

    steps = [
        {"class": "sklearn.preprocessing.StandardScaler"},
        {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}},
        {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 2}},
    ]
    pipeline_path = tmp_path / "pipeline.yaml"
    pipeline_path.write_text(
        "pipeline:\n"
        "  - class: sklearn.preprocessing.StandardScaler\n"
        "  - class: sklearn.model_selection.KFold\n"
        "    params:\n"
        "      n_splits: 3\n"
        "  - class: sklearn.cross_decomposition.PLSRegression\n"
        "    params:\n"
        "      n_components: 2\n",
        encoding="utf-8",
    )
    pipeline = (
        {"name": "mapped-pls", input_kind: steps}
        if input_kind in {"steps", "pipeline"}
        else pipeline_path if input_kind == "path" else str(pipeline_path)
    )

    result = nirs4all.run(
        pipeline=pipeline,
        dataset=dataset_path("regression"),
        save_artifacts=False,
        save_charts=False,
        verbose=0,
    )

    train = {"partition": "train"}
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    x, y = np.asarray(dataset.x(train, layout="2d"), dtype=float), np.ravel(dataset.y(train))
    expected = np.ravel(cross_val_predict(make_pipeline(StandardScaler(), PLSRegression(n_components=2)), x, y, cv=KFold(3)))
    row, = result.filter(partition="val", fold_id="avg")
    np.testing.assert_allclose(np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])], expected, rtol=1e-6)
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((expected - y) ** 2)), rel=1e-6)


def test_public_run_engine_dagml() -> None:
    """The public `nirs4all.run(engine="dag-ml")` runs on the dag-ml engine and returns native scores."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all

    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    # best_rmse == sklearn final-test (refit on full train, predict test)
    model = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
    model.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    test_pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel()
    sklearn_final_test = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), test_pred)))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3

    # cv_best_score == sklearn OOF-concat
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_model = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
        fold_model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(fold_model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3


def test_public_run_engine_dagml_shufflesplit() -> None:
    """engine="dag-ml" runs a NON-OOF (ShuffleSplit) CV: dag-ml relaxes the OOF check (Resampled
    fold set) and natively scores it. best_rmse + the resampled OOF-average == sklearn (per-sample
    aligned to dodge the storage-vs-request order trap)."""
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import ShuffleSplit
    from sklearn.pipeline import make_pipeline

    import nirs4all

    splitter = ShuffleSplit(n_splits=4, test_size=0.25, random_state=42)
    pipeline = [roles.SNV(), splitter, {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in splitter.split(train)]

    def predict_one(model: Any, sample_int: int) -> float:
        return float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    def true_one(sample_int: int) -> float:
        return float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])

    # best_rmse == sklearn final-test (refit on full train)
    final = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
    final.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    sklearn_final_test = float(np.sqrt(mean_squared_error([true_one(i) for i in test_ints], [predict_one(final, i) for i in test_ints])))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3

    # cv_best_score == sklearn resampled OOF average (a sample validated in K folds is averaged)
    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    tru: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        for sample_int in val_ints:
            acc[sample_int] = acc.get(sample_int, 0.0) + predict_one(model, sample_int)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
            tru[sample_int] = true_one(sample_int)
    keys = sorted(acc)
    sklearn_oof = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3


def test_public_run_engine_dagml_generator_or() -> None:
    """engine="dag-ml" expands a `_or_` generator, runs each variant, and selects the best by CV.

    Two preprocessings (SNV vs MinMaxScaler) → two variants; dag-ml runs both natively and the
    backend returns the lower-CV one, with best_rmse = that variant's final-test (both == sklearn)."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    import nirs4all

    preprocessings: list[type] = [roles.SNV, MinMaxScaler]
    pipeline = [{"_or_": [roles.SNV(), MinMaxScaler()]}, KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def predict_one(model: Any, sample_int: int) -> float:
        return float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    def variant_scores(prep_cls: type) -> tuple[float, float]:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = make_pipeline(prep_cls(), PLSRegression(n_components=5))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                acc[sample_int] = acc.get(sample_int, 0.0) + predict_one(model, sample_int)
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
        keys = sorted(acc)
        cv = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))
        final = make_pipeline(prep_cls(), PLSRegression(n_components=5))
        final.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
        test_rmse = float(np.sqrt(mean_squared_error([float(np.asarray(dataset.y({"sample": [i]}), dtype=float).ravel()[0]) for i in test_ints], [predict_one(final, i) for i in test_ints])))
        return cv, test_rmse

    scored = {cls: variant_scores(cls) for cls in preprocessings}
    best_cls = min(scored, key=lambda cls: scored[cls][0])  # lowest CV wins
    best_cv, best_test = scored[best_cls]
    assert abs(result.cv_best_score - best_cv) < 1e-3  # backend selected the best-CV variant
    assert abs(result.best_rmse - best_test) < 1e-3  # and reports that variant's final-test


def test_public_run_engine_dagml_param_sweep() -> None:
    """engine="dag-ml" applies sibling hyperparameters and sweeps them: `n_components: {_range_}`.

    Three n_components (3/9/15) → three variants; the sibling param is applied to the model (not the
    default), and the backend selects the best-CV one with cv_best_score == sklearn for that value."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all

    components = [3, 9, 15]
    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(), "n_components": {"_range_": [3, 16, 6]}}]
    result = nirs4all.run(pipeline, dataset_path("regression"))

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def oof_cv(n_components: int) -> float:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = make_pipeline(roles.SNV(), PLSRegression(n_components=n_components))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                acc[sample_int] = acc.get(sample_int, 0.0) + float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
        keys = sorted(acc)
        return float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    best_cv = min(oof_cv(nc) for nc in components)  # the sweep must pick the best n_components
    assert abs(result.cv_best_score - best_cv) < 1e-3


def test_public_run_engine_dagml_grid_bare_class_with_sibling_param() -> None:
    """A native `_grid_` over a BARE CLASS model carrying a PLAIN sibling param runs (no clone-of-class crash).

    `{"_grid_": {n_components:[…]}, "model": PLSRegression, "max_iter": 600}` routes `param_model`; the
    plain `max_iter` sibling must be applied to an INSTANTIATED model (a bare class cannot be cloned), and
    the swept `n_components` stays a native grid. Regression guard for the bare-class + sibling crash."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"_grid_": {"n_components": [5, 10]}, "model": _PLS, "max_iter": 600}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert np.isfinite(result.best_rmse)
    assert {(row["params"]["n_components"], row["params"]["max_iter"]) for row in result.filter(partition="val", fold_id="avg")} == {(5, 600), (10, 600)}


def test_public_run_engine_dagml_classification() -> None:
    """engine="dag-ml" runs a CLASSIFIER: detects the task type, scores accuracy natively, and
    best_accuracy (final-test) == sklearn. Uses LogisticRegression (order-invariant) so the
    resolver-aligned baseline is comparable (RandomForest bootstraps by row order)."""
    from sklearn.linear_model import LogisticRegression

    import nirs4all

    pipeline = [KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": LogisticRegression(max_iter=500)}]
    result = nirs4all.run(pipeline, dataset_path("classification"))
    assert result.best_accuracy == result.best_accuracy  # not NaN

    dataset = DatasetConfigs(dataset_path("classification")).get_dataset_at(0)
    (x, y), (x_test, y_test) = ((np.asarray(dataset.x({"partition": part}, layout="2d")), np.ravel(dataset.y({"partition": part})))
                                for part in ("train", "test"))
    assert result.best_accuracy == pytest.approx(LogisticRegression(max_iter=500).fit(x, y).score(x_test, y_test), abs=1e-12)


def _excluded_train_ints(dataset, train: list[int], threshold: float) -> set[int]:
    """Fit a YOutlierFilter on the full base train pool and return the excluded sample ints.

    Mirrors ExcludeController / run_backend._excluded_sample_ints exactly: fit on the whole train
    pool (``include_augmented=False``), ``get_mask`` (True=keep), exclude where mask is False.
    """

    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d", concat_source=True, include_augmented=False))
    y_train = np.asarray(dataset.y({"partition": "train"}, include_augmented=False)).flatten()
    filt = roles.YOutlierFilter(method="iqr", threshold=threshold)
    filt.fit(x_train, y_train)
    return {int(s) for s, keep in zip(train, filt.get_mask(x_train, y_train), strict=True) if not keep}


def _xy_for_sample_order(dataset, sample_ints: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Real X/y for ``sample_ints`` in request order, avoiding storage-order coupling."""
    sample_ints = [int(s) for s in sample_ints]
    x = np.asarray(dataset.x_rows(sample_ints, layout="2d"))
    y_block = np.asarray(dataset.y({"sample": sample_ints}, include_augmented=False), dtype=float)
    stored = dataset.index_column("sample", {"sample": sample_ints})
    row_of = {int(sample_int): row for row, sample_int in enumerate(stored)}
    y = y_block[[row_of[int(sample_int)] for sample_int in sample_ints]]
    return x, y.ravel()


def _flagged_by_filter(dataset, sample_ints: list[int], filter_obj) -> set[int]:  # noqa: ANN001
    """Sample ints where ``SampleFilter.get_mask`` is false (the tag/exclude polarity)."""
    x, y = _xy_for_sample_order(dataset, sample_ints)
    filter_obj.fit(x, y)
    mask = filter_obj.get_mask(x, y)
    return {int(sample_int) for sample_int, keep in zip(sample_ints, mask, strict=True) if not keep}


def _direct_exclude_oof_and_test(dataset, filter_obj, n_components: int = 5) -> tuple[float, float, set[int]]:  # noqa: ANN001
    """Fit the filter independently on each training fold and the full refit cohort."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline


    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]
    excluded = _flagged_by_filter(dataset, train, filter_obj)
    kept = [sample_int for sample_int in train if sample_int not in excluded]
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_excluded = _flagged_by_filter(dataset, train_ints, filter_obj)
        train_ints = [row for row in train_ints if row not in fold_excluded]
        model = make_pipeline(roles.SNV(), PLSRegression(n_components=n_components))
        x_train, y_train = _xy_for_sample_order(dataset, train_ints)
        model.fit(x_train, y_train)
        pred = np.asarray(model.predict(_xy_for_sample_order(dataset, val_ints)[0])).ravel()
        true = _xy_for_sample_order(dataset, val_ints)[1]
        for sample_int, value, target in zip(val_ints, pred, true, strict=True):
            oof_pred[sample_int] = float(value)
            oof_true[sample_int] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(roles.SNV(), PLSRegression(n_components=n_components))
    final.fit(*_xy_for_sample_order(dataset, kept))
    x_test, y_test = _xy_for_sample_order(dataset, test)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, np.asarray(final.predict(x_test)).ravel())))
    return cv_oof, test_rmse, excluded


def test_public_run_engine_dagml_exclude_default_legacy_parity() -> None:
    """Both engines fit learned exclusions per fold and on the full refit cohort."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all

    n_comp, threshold = 5, 1.0
    pipeline = lambda: [  # noqa: E731 - fresh filter instance per engine (fit mutates state)
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=threshold)]},
        roles.SNV(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 22.14981547111431
    dagml = nirs4all.run(pipeline(), dataset_path("regression"))

    # Training exclusions must preserve full validation coverage.
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)

    # best_rmse: the selected model's clean refit-on-kept test — both engines now agree
    # (RunResult._selected_metric anchors best_rmse on the selected model; the old legacy get_best quirk was removed).
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    kept = [s for s in train if s not in _excluded_train_ints(dataset, train, threshold)]
    model = make_pipeline(roles.SNV(), PLSRegression(n_components=n_comp))
    model.fit(np.asarray(dataset.x({"sample": kept}, layout="2d")), np.asarray(dataset.y({"sample": kept}), dtype=float))
    test_pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel()
    refit_test_rmse = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), test_pred)))
    assert abs(dagml.best_rmse - refit_test_rmse) < 1e-3, (dagml.best_rmse, refit_test_rmse)


def test_public_run_engine_dagml_exclude_x_outlier_direct_sklearn_parity() -> None:
    """Default exclude with XOutlierFilter matches direct sklearn OOF/final-test on the kept pool."""
    import nirs4all

    n_comp = 5
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    # Use the same native PCA and threshold settings in the independent
    # fold oracle and in the host's ordered exclusion policy.
    seed = 42
    cv_oof, test_rmse, excluded = _direct_exclude_oof_and_test(dataset, roles.XOutlierFilter(seed=seed), n_components=n_comp)
    assert excluded, "XOutlierFilter must exclude at least one sample for this parity lock"

    pipeline = [
        {"exclude": [roles.XOutlierFilter(seed=seed)]},
        roles.SNV(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


def test_public_run_engine_dagml_exclude_keep_in_oof(tmp_path) -> None:
    """exclude (OPT-IN mode, keep_in_oof=True) keeps excluded in the OOF: leakage-pure CV.

    Opt-in mode keeps every sample in its fold's VALIDATION (predicted in OOF) and refits the filter
    on each fold's TRAIN alone, dropping what it flags from that train. Asserts (a) the full-train
    excluded samples DO appear in the validation/OOF predictions and the OOF covers the FULL train
    universe; (b) ``cv_best_score`` matches the default for learned filters; (c) it
    equals the leakage-pure baseline (filter fitted per fold train, validation untouched).
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all

    n_comp, threshold = 5, 1.0

    def pipeline(keep: bool) -> list:
        step: dict = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=threshold)]}
        if keep:
            step["keep_in_oof"] = True
        return [step, roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=n_comp)}]

    default = nirs4all.run(pipeline(False), dataset_path("regression"))
    optin = nirs4all.run(pipeline(True), dataset_path("regression"))

    # (b) A learned filter preserves validation coverage under either spelling.
    assert optin.cv_best_score == default.cv_best_score

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    excluded = _excluded_train_ints(dataset, train, threshold)
    assert excluded, "the filter must exclude at least one sample for this test to be meaningful"

    # (a) The validation rows are those of the whole training set, the excluded ones included.
    assert excluded <= set(optin.cv_best["sample_indices"]) == set(train)

    # (c) cv_best_score == leakage-pure baseline (filter fitted per fold train, fold-val untouched).
    x = np.asarray(dataset.x({"sample": train}, layout="2d"))
    y = np.asarray(dataset.y({"sample": train}), dtype=float).ravel()
    oof = np.empty(len(y))
    for fit, held in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(x):
        low, high = np.percentile(y[fit], [25, 75])
        kept = fit[(y[fit] >= low - threshold * (high - low)) & (y[fit] <= high + threshold * (high - low))]
        oof[held] = make_pipeline(roles.SNV(), PLSRegression(n_components=n_comp)).fit(x[kept], y[kept]).predict(x[held]).ravel()
    assert abs(optin.cv_best_score - np.sqrt(mean_squared_error(y, oof))) < 1e-3


def test_public_run_engine_dagml_exclude_keep_in_oof_ignores_validation_targets() -> None:
    """keep_in_oof=True refits the filter per fold: shifting fold 0's validation Y leaves its predictions unchanged."""
    import nirs4all

    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 8))
    y = X[:, 0] + 0.2 * rng.normal(size=60)
    shifted = y.copy()
    shifted[:20] += 100.0  # KFold(3) without shuffle: rows 0-19 are fold 0's validation

    fold0 = []
    for target in (y, shifted):
        pipeline = [{"exclude": [roles.YOutlierFilter(threshold=0.5)], "keep_in_oof": True}, KFold(3), {"model": PLSRegression(n_components=2)}]
        result = nirs4all.run(pipeline, (X, target), verbose=0, save_artifacts=False, save_charts=False)
        rows = [row for row in result.predictions.filter_predictions() if row.get("partition") in ("val", "validation") and str(row.get("fold_id")) == "fold0"]
        fold0.append(np.asarray(rows[0]["y_pred"], dtype=float))

    np.testing.assert_array_equal(fold0[0], fold0[1])


def test_public_run_engine_dagml_exclude_sequential() -> None:
    """Multiple `exclude` steps are applied SEQUENTIALLY (legacy parity).

    Two `{"exclude": ...}` steps with different filters: each fits on the CURRENT kept train (the pool
    after earlier exclusions), exactly like legacy ExcludeController (which reads include_excluded=False).
    Asserts engine="dag-ml" cv_best_score matches the legacy engine running the same two-exclude
    pipeline — proving both excludes are consumed (a surviving second exclude would hit the bridge's
    raw-exclude NotImplementedError) and the progressive cleaning matches.
    """
    import nirs4all

    def pipeline() -> list:
        return [
            {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.5)]},
            {"exclude": [roles.YOutlierFilter(method="zscore", threshold=2.0)]},
            roles.SNV(),
            KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 22.690030757225955
    dagml = nirs4all.run(pipeline(), dataset_path("regression"))
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)


def test_public_run_engine_dagml_separation_branch_by_metadata(tmp_path, monkeypatch) -> None:
    """A by_metadata separation branch + concat merge on engine="dag-ml" scores natively.

    The native path fans the branch into one model node per distinct `group` value (discovered from
    the envelope relation metadata), runs per-partition FIT_CV, and the native concat-merge handler
    reassembles a full-universe OOF. Asserts `cv_best_score` matches a DIRECT sklearn-per-partition
    OOF baseline (one model per group, each CV'd on its partition's folds, OOF reassembled to the full
    universe, scored) within 1e-3.

    PARITY BASELINE = direct sklearn, NOT legacy. Legacy nirs4all by_metadata branch + concat-merge is
    BROKEN here: the disjoint concat reassembly raises `MERGE-E003` ("Branch 0 source 0 has N samples,
    expected M") for both the model-in-branch and SNV-only shapes (the branch's whole-dataset feature
    snapshot is scattered into a partition-sized slot). So the dag-ml native path is a CORRECTION, and
    the parity target is the direct sklearn computation.

    `best_rmse` is now also native: each per-partition refit model predicts its partition's held-out
    TEST samples (`fold_id=None`), and dag-ml's off-fold concat handler reassembles those into one
    full-universe `(test, fold_id=None)` block. Asserts `best_rmse` == a DIRECT sklearn-per-partition
    TEST baseline (refit one PLS per group on its partition's full train, predict its partition's test
    samples, concat, score) within 1e-3.
    """
    import nirs4all

    n_comp, n_splits = 2, 3
    pipeline = [
        KFold(n_splits=n_splits, shuffle=True, random_state=42),
        {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=n_comp)}]}},
        {"merge": "concat"},
    ]
    result = nirs4all.run(pipeline, dataset_path("with_metadata"), workspace_path=tmp_path)

    dataset = DatasetConfigs(dataset_path("with_metadata")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test = dataset.index_column("sample", {"partition": "test"})
    group_of = {s: str(v) for s, v in zip(train, dataset.metadata_column("group", {"partition": "train"}), strict=True)}
    group_of_test = {s: str(v) for s, v in zip(test, dataset.metadata_column("group", {"partition": "test"}), strict=True)}
    groups = sorted(set(group_of.values()))
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]

    # DIRECT sklearn-per-partition OOF: one PLS per group, each fit on its partition's fold-train and
    # validated on its partition's fold-validation; OOF reassembled to the full universe and scored.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        for value in groups:
            part_train = [s for s in train_ints if group_of[s] == value]
            part_val = [s for s in val_ints if group_of[s] == value]
            if not part_train or not part_val:  # a small group can be absent from a fold's validation
                continue
            model = PLSRegression(n_components=n_comp)
            model.fit(np.asarray(dataset.x({"sample": part_train}, layout="2d")), np.asarray(dataset.y({"sample": part_train}), dtype=float))
            pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": part_val}, layout="2d")))).ravel()
            true = np.asarray(dataset.y({"sample": part_val}), dtype=float).ravel()
            for position, sample_int in enumerate(part_val):
                oof_pred[sample_int] = float(pred[position])
                oof_true[sample_int] = float(true[position])
    from sklearn.metrics import mean_squared_error

    keys = sorted(oof_pred)
    baseline = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - baseline) < 1e-3, (result.cv_best_score, baseline)

    # DIRECT sklearn-per-partition TEST: one PLS per group refit on its partition's FULL train, predict
    # its partition's test samples; concat to the full test universe, score. This is what dag-ml's
    # off-fold concat handler reassembles from each partition model's `(test, fold_id=None)` REFIT block.
    test_pred: dict[int, float] = {}
    test_true: dict[int, float] = {}
    for value in groups:
        part_train = [s for s in train if group_of[s] == value]
        part_test = [s for s in test if s in group_of_test and group_of_test[s] == value]
        if not part_train or not part_test:
            continue
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(dataset.x({"sample": part_train}, layout="2d")), np.asarray(dataset.y({"sample": part_train}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": part_test}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": part_test}), dtype=float).ravel()
        for position, sample_int in enumerate(part_test):
            test_pred[sample_int] = float(pred[position])
            test_true[sample_int] = float(true[position])
    test_keys = [name for name in test if name in test_pred]
    test_baseline = float(np.sqrt(mean_squared_error([test_true[k] for k in test_keys], [test_pred[k] for k in test_keys])))
    assert abs(result.best_rmse - test_baseline) < 1e-3, (result.best_rmse, test_baseline)

    stored = dataset.index_column("sample")
    rows = result.predictions.filter_predictions()
    for role, fold, reference in [("val", "avg", oof_pred), ("test", "final", test_pred)]:
        row, = [r for r in rows if r["partition"] == role and r["fold_id"] == fold and r["branch_name"] is None]
        names = [stored[i] for i in row["sample_indices"]]
        assert sorted(names) == sorted(reference)
        np.testing.assert_allclose(np.ravel(row["y_pred"]), [reference[name] for name in names], atol=1e-3, rtol=0)

    held = test_keys[::-1]
    query = {"X": np.asarray(dataset.x({"sample": test_keys}, layout="2d"))[::-1],
             "metadata": {"group": [group_of_test[i] for i in held]}}
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("a prediction does not fit"))
    # The model of the run, and the one that the workspace keeps.
    for replay in (nirs4all.predict(result, query), predict_stored(tmp_path, result.run_id, query)):
        np.testing.assert_allclose(np.ravel(replay.y_pred), [test_pred[i] for i in held], atol=1e-3, rtol=0)
    query["metadata"]["group"][0] = "unknown"
    with pytest.raises(ValueError, match="unknown"):
        nirs4all.predict(result, query)


# ---------------------------------------------------------------------------
# Group/domain calibration splitters (backlog #25): the host `_build_folds` must feed the splitter
# the REAL X (and y for supervised) it partitions on, not the sample-int pool. KFold/ShuffleSplit are
# index-only (covered above); KennardStone/SPXY/KMeans/SPXYFold/KBinsStratified are distance/supervised
# NIRS splitters. These run wheel-free (no CLI) — they exercise `_build_folds` against the legacy feed.
# ---------------------------------------------------------------------------


def _host_split_oof_and_test(dataset, make_splitter, n_components: int = 5) -> tuple[float, float]:
    """Direct split on normalized spectra + per-fold sklearn OOF + final-test, sample-aligned.

    Mirrors `run_via_dagml`'s pipeline (SNV → PLS) per fold; every X/y read is by sample int via
    `x_rows`/re-keyed `y` so the baseline never falls into the storage-vs-request order trap. Returns
    `(cv_oof_rmse, final_test_rmse)` — what dag-ml's native `cv_best_score`/`best_rmse` must reproduce.
    """
    import warnings

    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline


    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def xof(ids):
        return np.asarray(dataset.x_rows(ids, layout="2d"))

    def yof(ids):
        block = np.asarray(dataset.y({"sample": ids}), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op = make_splitter()
        coordinates = roles.SNV().fit_transform(xof(train))
        targets = {"y": yof(train)} if isinstance(op, (roles.SPXY, roles.SPXYFold)) else {}
        folds = [([train[i] for i in fit], [train[i] for i in val]) for fit, val in op.split(coordinates, **targets)]

    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    tru: dict[int, float] = {}
    for train_ids, val_ids in folds:
        if not val_ids:
            continue
        model = make_pipeline(roles.SNV(), PLSRegression(n_components=n_components))
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        true = yof(val_ids)
        for sample_int, pred, target in zip(val_ids, preds, true):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
            tru[sample_int] = float(target)
    keys = sorted(acc)
    cv_oof = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    final = make_pipeline(roles.SNV(), PLSRegression(n_components=n_components))
    final.fit(xof(train), yof(train))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


def test_public_run_engine_dagml_kennard_stone() -> None:
    """engine="dag-ml" runs a KennardStone (single train/val, X-distance) split == direct host OOF.

    KennardStone is a DISTANCE splitter — it selects the train subset by max-min spectral distance, so
    the host must feed it the real spectra. The engine's native single-fold OOF (`cv_best_score`) and
    final-test (`best_rmse`) match the direct host-split + sklearn baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.KennardStone(test_size=0.25))

    pipeline = [roles.SNV(), roles.KennardStone(test_size=0.25), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


def test_public_run_engine_dagml_spxy() -> None:
    """engine="dag-ml" runs an SPXY (single train/val, joint X+Y distance) split == direct host OOF.

    SPXY is a SUPERVISED distance splitter — it partitions on joint feature+target distance, so the host
    must feed it real X AND y (the index-only feed raised "y required" before the fix). The engine's
    native OOF (`cv_best_score`) and final-test (`best_rmse`) match the direct host-split baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.SPXY(test_size=0.25))

    pipeline = [roles.SNV(), roles.SPXY(test_size=0.25), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


def test_public_run_engine_dagml_spxy_fold() -> None:
    """engine="dag-ml" runs an SPXYFold K-fold (joint X+Y distance, OOF partition) == direct host OOF.

    SPXYFold assigns each sample to one of K folds by joint X+Y distance — a clean OOF partition (so
    dag-ml's cross-fold `avg` report scores it). The native cross-fold OOF average (`cv_best_score`) and
    final-test (`best_rmse`) match the direct host-split + sklearn OOF baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.SPXYFold(n_splits=_N_SPLITS))

    pipeline = [roles.SNV(), roles.SPXYFold(n_splits=_N_SPLITS), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


# ---------------------------------------------------------------------------
# Supervised + column-changing X-transforms (backlog #24): OSC/EPO are SUPERVISED
# orthogonalizations (fit on X AND a second signal); CARS/MCUVE are feature SELECTORS that CHANGE the
# column count. All four are TransformerMixin X-transforms, so the model node's upstream X-chain
# (`make_pipeline(transform, model)`) already runs them leakage-safe: sklearn's `Pipeline.fit` passes
# the fold-train `y` to each transform's `fit_transform` (so OSC sees the supervised signal, fit on
# fold-train only), and the column-count change propagates cleanly through fold-train fit / fold-val +
# test apply. VERIFIED-NATIVE: no host X-chain change was needed — these tests pin that.
#
# CARS/MCUVE `fit` is RNG Monte-Carlo and therefore ROW-ORDER sensitive: the selected feature set
# depends on the training row order. dag-ml's fold-train / full-train ordering is its own identity-keyed
# pool order (fold-encounter order), NOT sorted-train, so the parity baseline must replicate it — exactly
# like the distance-splitter baselines above use `x_rows` in request order. `_dagml_fold_order` derives
# that order from the same folds the KFold splitter feeds, with no dag-ml internals.
# ---------------------------------------------------------------------------


def _dagml_fold_order(dataset, n_splits: int = _N_SPLITS) -> tuple[list[tuple[list[int], list[int]]], list[int]]:
    """The folds + full-train pool in dag-ml's OWN row order, for an order-sensitive transform baseline.

    Returns ``(folds, full_train_pool)`` where each fold is ``(train_ints, validation_ints)`` in the
    KFold split order dag-ml's ``build_fold_set`` preserves, and ``full_train_pool`` is the STORAGE order
    (ascending sample int) ``build_fold_set`` uses for the REFIT ``full_train`` view — matching legacy,
    which refits on ``dataset.x(train)`` in storage order. Mirrors ``envelope.build_fold_set`` exactly so
    an order-sensitive selector (CARS/MCUVE) reproduces the engine's selection without touching dag-ml.
    """
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]
    seen: set[int] = set()
    for train_ints, validation_ints in folds:
        seen.update((*train_ints, *validation_ints))
    pool: list[int] = sorted(seen)
    return folds, pool


def _transform_oof_and_test(dataset, make_transform, n_components: int = 5) -> tuple[float, float]:
    """Direct sklearn OOF + final-test for ``make_pipeline(transform, PLS)`` in dag-ml's row order.

    Per fold: fit ``make_pipeline(transform, PLS)`` on the fold-train rows, predict the fold-validation
    rows; reassemble the OOF and score it (``cv_best_score``). Refit on the full-train pool (dag-ml's
    fold-encounter order) and score the held-out test (``best_rmse``). Every X/y read is by sample int
    via ``x_rows`` / re-keyed ``y`` so the baseline shares dag-ml's exact row order — required for the
    order-sensitive selectors. Returns ``(cv_oof_rmse, final_test_rmse)``.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    folds, pool = _dagml_fold_order(dataset)
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def xof(ids: list[int]) -> np.ndarray:
        return np.asarray(dataset.x_rows([int(i) for i in ids], layout="2d"))

    def yof(ids: list[int]) -> np.ndarray:
        ids = [int(i) for i in ids]
        block = np.asarray(dataset.y({"sample": ids}), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ids, val_ids in folds:
        model = make_pipeline(make_transform(), PLSRegression(n_components=n_components))
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        true = yof(val_ids)
        for sample_int, pred, target in zip(val_ids, preds, true, strict=True):
            oof_pred[sample_int] = float(pred)
            oof_true[sample_int] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(make_transform(), PLSRegression(n_components=n_components))
    final.fit(xof(pool), yof(pool))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


def test_public_run_engine_dagml_osc() -> None:
    """engine="dag-ml" runs OSC (SUPERVISED orthogonalization) == direct sklearn Pipeline(OSC, PLS).

    OSC's `fit(X, y)` needs the target to find Y-orthogonal variation to remove; the X-chain runs it as
    `make_pipeline(OSC, PLS)`, so sklearn passes the fold-train `y` to `OSC.fit_transform` (leakage-safe —
    train only) and re-applies the stored deflation at fold-val/test. The native OOF (`cv_best_score`) and
    final-test (`best_rmse`) match the direct baseline, proving the supervised signal reaches OSC's fit."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _transform_oof_and_test(dataset, lambda: roles.OSC(n_components=2))

    pipeline = [roles.OSC(n_components=2), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


def test_public_run_engine_dagml_epo() -> None:
    """engine="dag-ml" runs EPO (orthogonalization, fit on a second signal) == sklearn Pipeline(EPO, PLS).

    EPO orthogonalizes X against a second `fit(X, d)` argument (the X-chain feeds it the fold-train `y`
    via sklearn's Pipeline), so it exercises the same supervised-fit path as OSC. The native OOF
    (`cv_best_score`) and final-test (`best_rmse`) match the direct `make_pipeline(EPO, PLS)` baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _transform_oof_and_test(dataset, lambda: roles.EPO(differences="design"))

    pipeline = [roles.EPO(differences="design"), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


def test_public_run_engine_dagml_cars() -> None:
    """engine="dag-ml" runs CARS (feature SELECTION — CHANGES the column count) == sklearn Pipeline(CARS, PLS).

    CARS's `fit(X, y)` selects a wavelength subset; the model then sees FEWER columns. The X-chain runs
    `make_pipeline(CARS, PLS)`, so the column-count reduction propagates leakage-safe through fold-train
    fit / fold-val + test apply (CARS fits the mask on fold-train only). The baseline uses dag-ml's own
    row order (`_dagml_fold_order`) because CARS's RNG Monte-Carlo selection is row-order sensitive — the
    native OOF (`cv_best_score`) and final-test (`best_rmse`) then match it exactly."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _transform_oof_and_test(dataset, lambda: roles.CARS(n_components=5, n_runs=20, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1))

    pipeline = [roles.CARS(n_components=5, n_runs=20, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


def test_public_run_engine_dagml_mcuve() -> None:
    """engine="dag-ml" runs MC-UVE (feature SELECTION — CHANGES the column count) == sklearn Pipeline(MCUVE, PLS).

    MC-UVE's `fit(X, y)` eliminates uninformative wavelengths against a noise baseline, so the model sees
    FEWER columns. Same column-changing X-chain path as CARS, leakage-safe (mask fit on fold-train only),
    same row-order-sensitive RNG selection — so the baseline uses dag-ml's own row order. The native OOF
    (`cv_best_score`) and final-test (`best_rmse`) match the direct `make_pipeline(MCUVE, PLS)` baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _transform_oof_and_test(dataset, lambda: roles.UVE(n_components=2, n_runs=4, noise_seed=42, resampling="monte_carlo", ratio=0.8, threshold_percentile=99, min_features=5))

    pipeline = [roles.UVE(n_components=2, n_runs=4, noise_seed=42, resampling="monte_carlo", ratio=0.8, threshold_percentile=99, min_features=5), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


# ---------------------------------------------------------------------------
# concat_transform (backlog #27): the top-level single-source REPLACE-mode form hstacks several
# sub-transformers' outputs into one wider 2D feature matrix — exactly `FeatureUnion` semantics. The
# bridge lowers it to ONE `FeatureConcat` X-transform node, so the model's upstream X-chain runs it
# leakage-safe (fit fold-train, apply fold-val/test), like the column-changing X-transforms above.
# Parity is asserted with ROW-INDEPENDENT sub-transformers (SNV / SavitzkyGolay derivative): each row
# is transformed independently, so the result is deterministic and order-insensitive — unlike a
# PCA/TruncatedSVD concat, whose randomized/near-degenerate SVD makes EXACT parity meaningless (the
# components flip/reorder on a hair of row-order or float noise, a property of those reducers, not the
# concat mechanism). The processing-AXIS shapes (multi-processing, the feature_augmentation `add`
# mode, a named layer, a pass-through channel) need the multi-block data-plane and stay fail-loud
# (backlog #29/#31).
# ---------------------------------------------------------------------------


def test_concat_transform_model_param_sweeps_run_natively() -> None:
    """A downstream model sweep keeps the learned concat inside each fold."""
    from sklearn.linear_model import Ridge

    import nirs4all

    pipeline = [
        roles.SNV(),
        {"concat_transform": [PCA(n_components=5, random_state=42), TruncatedSVD(n_components=3, random_state=42)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": Ridge(), "alpha": {"_range_": [0.1, 1.0, 0.3]}},
    ]

    result = nirs4all.run(pipeline, DatasetConfigs(dataset_path("regression")), verbose=0)
    assert np.isfinite(result.cv_best_score)


def test_methods_step_before_concat_and_parameter_search_matches_independent_fits() -> None:
    """The search fits the Methods step and both projections again in each fold and for each alpha."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import root_mean_squared_error
    from sklearn.pipeline import make_pipeline, make_union

    import nirs4all

    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.normal(size=(60, 30)), axis=1) / 5 + 2).astype(np.float32)
    y = x[:, 5] - 0.5 * x[:, 20] + rng.normal(scale=0.1, size=60)
    folds = KFold(n_splits=3, shuffle=True, random_state=42)

    def predict(alpha: float, fit: np.ndarray, evaluate: np.ndarray) -> np.ndarray:
        union = make_union(PCA(n_components=5, random_state=42), TruncatedSVD(n_components=3, random_state=42))
        model = make_pipeline(roles.SNV(), union, Ridge(alpha=alpha)).fit(x[fit].astype(np.float64), y[fit])
        return np.ravel(model.predict(x[evaluate].astype(np.float64)))

    alphas = [0.001, 0.101, 0.201, 0.301]
    scores = [np.mean([root_mean_squared_error(y[val], predict(alpha, fit, val)) for fit, val in folds.split(x[:48])]) for alpha in alphas]
    pipeline = [roles.SNV(), {"concat_transform": [PCA(n_components=5, random_state=42), TruncatedSVD(n_components=3, random_state=42)]},
                folds, {"model": Ridge(), "alpha": {"_range_": [0.001, 0.301, 0.1]}}]
    result = nirs4all.run(pipeline, (x, y, {"train": 48}), save_artifacts=False, save_charts=False, verbose=0)
    measured = {row["config_name"]: [] for row in result.predictions.to_dicts() if row["partition"] == "val"}
    for row in result.predictions.to_dicts():
        if row["partition"] == "val" and row["fold_id"].startswith("fold"):
            measured[row["config_name"]].append(row["val_score"])
    np.testing.assert_allclose(sorted(np.mean(values) for values in measured.values()), sorted(scores), atol=1e-6)
    final = next(row for row in result.predictions.to_dicts() if row["partition"] == "test" and row["fold_id"] == "final")
    np.testing.assert_allclose(np.ravel(final["y_pred"]), predict(alphas[int(np.argmin(scores))], np.arange(48), np.arange(48, 60)), atol=1e-6)


# ---------------------------------------------------------------------------
# feature_augmentation (backlog #31 / slice S6): extend/add/replace grow the dataset's PROCESSING axis
# (parallel preprocessing layers on the same samples). For a 2D model that axis is materialized by the
# FLAT_2D layout — an `np.hstack` of the layers in processing order (layout_transformer.py) — so the
# model sees the SAME matrix as a `FeatureUnion` over the layer transformers. The bridge lowers a
# single-source feature_augmentation to ONE `FeatureConcat` X-transform node (the augmentation
# sub-transformers fit fold-train, applied fold-val/test — leakage-safe, like concat_transform):
#   * extend/add → `[raw, op1(raw), …]` = FeatureConcat([None, op1, …]) (raw pass-through layer first),
#   * replace    → `[op1(raw), …]`: the earlier views leave.
# The processing axis is a FEATURE axis (no new SAMPLE rows — distinct from sample_augmentation), so
# sample-keying is preserved. Parity uses ROW-INDEPENDENT transforms (SNV / SavitzkyGolay derivative)
# for exact, order-insensitive agreement. A later concat_transform is applied to
# each stored processing layer before the model flattens them. Shapes that need
# true 3D processing channels at a DL model still require the data-plane (#29/#31).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["add", "replace", "extend"])
def test_feature_augmentation_then_concat_transform_matches_direct_fits_and_replays(tmp_path, action: str) -> None:
    """The next step reads each view alone, and `replace` drops the raw spectra. SDK 1.10.0 kept them: its three actions had the same score."""
    from scipy.signal import savgol_filter

    import nirs4all

    folds = KFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = [
        {"feature_augmentation": [roles.SNV()], "action": action},
        {"concat_transform": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1, mode="interp")]},
        folds,
        {"model": PLSRegression(n_components=3)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, save_artifacts=False, verbose=0)

    def snv(x: np.ndarray) -> np.ndarray:
        return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)

    def read(x: np.ndarray) -> np.ndarray:
        def both(view: np.ndarray) -> np.ndarray:
            return np.hstack([snv(view), savgol_filter(view, 11, 2, deriv=1, axis=1)])

        return np.hstack([both(view) for view in ([snv(x)] if action == "replace" else [x, snv(x)])])

    dataset = DatasetConfigs(path).get_dataset_at(0)
    (x, y), (test_x, test_y) = ((np.asarray(dataset.x({"partition": part}, layout="2d"), dtype=float), np.asarray(dataset.y({"partition": part}), dtype=float).ravel()) for part in ("train", "test"))
    oof = np.empty(len(y))
    for fit, held_out in folds.split(x):
        oof[held_out] = PLSRegression(n_components=3).fit(read(x[fit]), y[fit]).predict(read(x[held_out])).ravel()
    final = PLSRegression(n_components=3).fit(read(x), y).predict(read(test_x)).ravel()
    assert native.cv_best_score == pytest.approx(np.sqrt(np.mean((oof - y) ** 2)), abs=1e-5)
    assert native.best_rmse == pytest.approx(np.sqrt(np.mean((final - test_y) ** 2)), abs=1e-5)

    archive = native.export(tmp_path / f"feature_concat_{action}.n4a")
    replay = nirs4all.predict(archive, test_x)
    np.testing.assert_allclose(np.ravel(replay.y_pred), final, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# Repetitions (sample-grain grouping — replicate spectra share one sample). Backlog #21.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Rep fusion: rep_to_sources / rep_to_pp (#31, the last multimodal slice). A one-time HOST RESHAPE
# that turns the replicate axis into either the SOURCE axis (→ S3 early fusion / S5 MB-PLS) or the
# PROCESSING axis (→ S6 feature-concat). After the reshape the unit of analysis is the physical
# SAMPLE (folds/OOF sample-grain), distinct from the plain repetition rep-grain path (#21 above).
# ---------------------------------------------------------------------------

_REP_PHYS, _REP_REPS, _REP_FEAT = 12, 3, 20  # 12 physical samples × 3 equal replicates × 20 features


def _equal_rep_dataset():
    """A synthetic EQUAL-rep dataset: ``_REP_PHYS`` physical samples × ``_REP_REPS`` replicate rows.

    Built from the regression corpus (real spectra) with a ``sample_id`` metadata column grouping
    every ``_REP_REPS`` consecutive rows into one physical sample. Equal rep counts (no NaN padding),
    so the reshape is clean and the direct-sklearn parity arithmetic is exact. All rows land in
    ``partition: train`` — the rep reshape happens BEFORE the CV splitter (the controller's priority-3
    placement), so the splitter runs over the reshaped physical samples (no separate test partition,
    exactly as the legacy rep_to_sources/rep_to_pp pipelines)."""
    import pandas as pd

    from nirs4all.data.dataset import SpectroDataset

    base = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = [int(s) for s in base.index_column("sample", {"partition": "train"})]
    n_rows = _REP_PHYS * _REP_REPS
    x = np.asarray(base.x_rows(train, layout="2d"))[:n_rows, :_REP_FEAT]
    y = np.asarray(base.y({"sample": train}), dtype=float).ravel()[:n_rows]
    sample_ids = [f"p{phys}" for phys in range(_REP_PHYS) for _ in range(_REP_REPS)]

    dataset = SpectroDataset("rep_fusion_synth")
    headers = [str(i) for i in range(_REP_FEAT)]
    dataset.add_samples([x], {"partition": "train"}, wavelengths=[headers], unit="nm")
    dataset.add_targets(y.reshape(-1, 1))
    dataset.add_metadata(pd.DataFrame({"sample_id": sample_ids}))
    return dataset


def test_public_run_engine_dagml_duplication_branch_fusion() -> None:
    """A duplication branch (2 DIFFERENT models on the FULL data) + avg/mean fusion merge scores natively.

    The native path runs each branch model on the full fold data (no fan-out, no branch_view — every model
    sees the full view), and dag-ml's fusion merge handler AVERAGES the branches' held-out Validation OOF
    per sample (leakage-safe) into one full-universe OOF. Asserts `cv_best_score` == a DIRECT avg-ensemble
    sklearn baseline (per fold: fit each branch on fold-train, average their fold-val per-sample
    predictions; OOF reassembled, scored) within 1e-3, AND that the fused score DIFFERS from either branch
    alone (proves the merge averages, not passes through).

    `best_rmse` is now also native: each branch's REFIT predicts the held-out TEST set (`fold_id=None`),
    and dag-ml's off-fold fusion handler averages those base test predictions per sample into one scored
    `(test, fold_id=None)` block under the merge node. Asserts `best_rmse` == a DIRECT avg-ensemble test
    baseline (refit each branch on FULL train, average their test predictions, score) within 1e-3.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    import nirs4all

    n_splits, n_comp, alpha = 3, 5, 1.0
    pipeline = [
        KFold(n_splits=n_splits, shuffle=True, random_state=42),
        {"branch": [[{"model": PLSRegression(n_components=n_comp)}], [{"model": Ridge(alpha=alpha)}]]},
        {"merge": "mean"},
    ]
    result = nirs4all.run(pipeline, dataset_path("regression"))

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]

    def branch_oof(model_factory) -> dict[int, float]:  # noqa: ANN001
        pred: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = model_factory()
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            p = np.asarray(model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
            for position, sample_int in enumerate(val_ints):
                pred[int(sample_int)] = float(p[position])
        return pred

    true: dict[int, float] = {}
    for _train_ints, val_ints in folds:
        yv = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        for position, sample_int in enumerate(val_ints):
            true[int(sample_int)] = float(yv[position])

    pls_oof = branch_oof(lambda: PLSRegression(n_components=n_comp))
    ridge_oof = branch_oof(lambda: Ridge(alpha=alpha))
    keys = sorted(true)
    rmse_pls = float(np.sqrt(mean_squared_error([true[k] for k in keys], [pls_oof[k] for k in keys])))
    rmse_ridge = float(np.sqrt(mean_squared_error([true[k] for k in keys], [ridge_oof[k] for k in keys])))
    rmse_avg = float(np.sqrt(mean_squared_error([true[k] for k in keys], [(pls_oof[k] + ridge_oof[k]) / 2 for k in keys])))

    # The fused OOF == the direct avg-ensemble OOF (the merge averages the branches' held-out predictions).
    assert abs(result.cv_best_score - rmse_avg) < 1e-3, (result.cv_best_score, rmse_avg)
    # And it DIFFERS from either branch alone — proving the merge averages, not passes one branch through.
    assert abs(result.cv_best_score - rmse_pls) > 1e-3, (result.cv_best_score, rmse_pls)
    assert abs(result.cv_best_score - rmse_ridge) > 1e-3, (result.cv_best_score, rmse_ridge)
    # The two branches genuinely differ, so averaging is a real reduction (not a degenerate no-op).
    assert abs(rmse_pls - rmse_ridge) > 1e-3, (rmse_pls, rmse_ridge)

    # best_rmse == a DIRECT avg-ensemble TEST baseline: refit each branch on the FULL train, average
    # their held-out test predictions per sample, score. dag-ml's off-fold fusion handler reassembles
    # exactly that from the branches' `(test, fold_id=None)` REFIT blocks.
    def test_pred(model_factory) -> np.ndarray:  # noqa: ANN001
        model = model_factory()
        model.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
        return np.asarray(model.predict(np.asarray(dataset.x({"sample": test}, layout="2d")))).ravel()

    y_test = np.asarray(dataset.y({"sample": test}), dtype=float).ravel()
    avg_test = (test_pred(lambda: PLSRegression(n_components=n_comp)) + test_pred(lambda: Ridge(alpha=alpha))) / 2
    rmse_avg_test = float(np.sqrt(mean_squared_error(y_test, avg_test)))
    assert abs(result.best_rmse - rmse_avg_test) < 1e-3, (result.best_rmse, rmse_avg_test)


# ---------------------------------------------------------------------------
# MULTI-TARGET y emission (nirs4all-migration #30, slice S0): the host un-ravels the y side of the
# 4-file seam to emit a (sample, target) matrix (target_numeric_matrix) instead of collapsing y to one
# column. dag-ml is already representation-agnostic + multi-target-aware (PredictionBlock /
# RegressionMetricReport are width-aware and emit per-target rmse:yK + a macro-mean), so this is
# HOST-ONLY — no engine change. nirs4all has no multi-target sample_data fixture, so the test
# SYNTHESIZES a multi-target SpectroDataset (3 targets: y0, y0*2+1, cos(y0)) in memory and hands it to
# the adapter via the pickle path (N4A_DAGML_DATASET_PICKLE) exactly like sample_augmentation does.
# ---------------------------------------------------------------------------


def _multi_target_dataset(n_targets: int = 3):
    """A 3-target SpectroDataset built from the regression corpus (X reused, y = [y0, 2*y0+1, cos(y0)]).

    The second target is an affine function of the first, so its per-target RMSE must be ~2x the first's
    — a built-in check that dag-ml scores each target column independently (not a blended number)."""
    from nirs4all.data.dataset import SpectroDataset

    base = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = [int(s) for s in base.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in base.index_column("sample", {"partition": "test"})]

    def _xy(ids: list[int]):
        x = np.asarray(base.x_rows(ids, layout="2d"))
        y_block = np.asarray(base.y({"sample": ids}), dtype=float).reshape(len(ids), -1)
        stored = base.index_column("sample", {"sample": ids})
        row_of = {int(s): r for r, s in enumerate(stored)}
        y0 = y_block[[row_of[int(s)] for s in ids], 0]
        cols = [y0, y0 * 2.0 + 1.0, np.cos(y0)][:n_targets]
        return x, np.column_stack(cols)

    x_train, y_train = _xy(train)
    x_test, y_test = _xy(test)
    dataset = SpectroDataset("multi_target_regression")
    headers = [str(i) for i in range(x_train.shape[1])]
    dataset.add_samples(x_train, {"partition": "train"}, wavelengths=headers, unit="nm")
    dataset.add_samples(x_test, {"partition": "test"}, wavelengths=headers, unit="nm")
    dataset.add_targets(np.vstack([y_train, y_test]))
    return dataset


def test_public_run_engine_dagml_multi_target() -> None:
    """A run with three targets gives the scikit-learn out-of-fold predictions of each target, and the mean of their RMSE as score."""
    import nirs4all

    dataset = _multi_target_dataset(3)
    train = dataset.index_column("sample", {"partition": "train"})
    x = np.asarray(dataset.x({"sample": train}, layout="2d"))
    y = np.asarray(dataset.y({"sample": train}), dtype=float).reshape(len(train), -1)
    splitter = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)
    result = nirs4all.run([splitter, {"model": PLSRegression(n_components=5)}], dataset, save_artifacts=False, verbose=0)

    expected = np.empty_like(y)
    for fit, held in splitter.split(x):
        expected[held] = PLSRegression(n_components=5).fit(x[fit], y[fit]).predict(x[held])
    (row,) = result.predictions.filter_predictions(partition="val", fold_id="avg")
    order = [train.index(sample) for sample in row["sample_indices"]]
    np.testing.assert_allclose(np.asarray(row["y_pred"]).reshape(len(order), -1), expected[order], rtol=0, atol=1e-6)
    per_target = np.sqrt(np.mean((y - expected) ** 2, axis=0))
    assert result.cv_best_score == pytest.approx(per_target.mean(), abs=1e-6)
    assert row["target_width"] == 3 and row["target_names"] == ["y0", "y1", "y2"]
    assert [row["scores"]["val"][f"rmse:{name}"] for name in row["target_names"]] == pytest.approx(per_target, abs=1e-6)
    # The second target is 2 * y0 + 1.
    assert per_target[1] == pytest.approx(2 * per_target[0], rel=1e-9)


def test_public_run_engine_dagml_multi_source_early_fusion() -> None:
    """engine="dag-ml" runs a MULTI-SOURCE pipeline as native early fusion: the engine fuses the N
    per-source blocks by sample_id (host-side, identity-keyed) and the model sees the fused matrix.

    SNV → PLS on the 3-source `multi` corpus. ``cv_best_score`` + ``best_rmse`` == direct sklearn on
    the host-concatenated (early-fused) multi-source matrix, within 1e-3 — proving the engine fusion
    by identity gives the SAME matrix as the host's ``concat_source=True`` hstack (the rewiring is
    behavior-preserving). LEAKAGE: folds/OOF partition over SAMPLES; a sample's per-source blocks all
    land on the same fold side (the fusion is feature-axis, identity-keyed — no cross-sample mixing)."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all

    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("multi"))

    dataset = DatasetConfigs(dataset_path("multi")).get_dataset_at(0)
    assert dataset.features_sources() == 3, "this exercises the >1-source early-fusion path"
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    # concat_source=True IS the host-fused (sample-aligned, feature-axis-concatenated) multi-source matrix.
    def fused_x(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(dataset.x({"sample": sample_ints}, layout="2d", concat_source=True))

    def y(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(dataset.y({"sample": sample_ints}), dtype=float)

    # best_rmse == sklearn final-test on the fused matrix (refit on full train, predict test).
    final = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
    final.fit(fused_x(train), y(train))
    sklearn_final_test = float(np.sqrt(mean_squared_error(y(test_ints).ravel(), np.asarray(final.predict(fused_x(test_ints))).ravel())))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3, (result.best_rmse, sklearn_final_test)

    # cv_best_score == sklearn OOF-concat on the fused matrix.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_model = make_pipeline(roles.SNV(), PLSRegression(n_components=5))
        fold_model.fit(fused_x(train_ints), y(train_ints))
        pred = np.asarray(fold_model.predict(fused_x(val_ints))).ravel()
        true = y(val_ints).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3, (result.cv_best_score, sklearn_oof)


def test_snv_before_pls_reads_each_of_different_sources() -> None:
    """SNV then PLS on three different sources: SNV reads each source alone, as `pipeline_syntax.md` says.

    The scores must equal scikit-learn PLS on SNV of each source, for the pooled out-of-fold predictions and for the final test."""
    from sklearn.metrics import mean_squared_error

    import nirs4all

    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"))

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    assert dataset.features_sources() == 3, "this exercises the >1-source early-fusion path"
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def fused_x(sample_ints: list[int]) -> np.ndarray:
        blocks = dataset.x({"sample": sample_ints}, layout="2d", concat_source=False)
        joined = roles.SNV().fit_transform(np.hstack([np.asarray(block) for block in blocks]))
        each = np.hstack([roles.SNV().fit_transform(np.asarray(block)) for block in blocks])
        assert np.abs(joined - each).max() > 0.1, "the sources must tell both readings apart"
        return each

    def y(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(dataset.y({"sample": sample_ints}), dtype=float)

    # best_rmse == sklearn final-test on the joined matrix (refit on full train, predict test).
    final = PLSRegression(n_components=5)
    final.fit(fused_x(train), y(train))
    sklearn_final_test = float(np.sqrt(mean_squared_error(y(test_ints).ravel(), np.asarray(final.predict(fused_x(test_ints))).ravel())))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3, (result.best_rmse, sklearn_final_test)

    # cv_best_score == sklearn OOF-concat on the joined matrix.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_model = PLSRegression(n_components=5)
        fold_model.fit(fused_x(train_ints), y(train_ints))
        pred = np.asarray(fold_model.predict(fused_x(val_ints))).ravel()
        true = y(val_ints).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3, (result.cv_best_score, sklearn_oof)


def test_public_run_engine_dagml_mbpls_intermediate_fusion() -> None:
    """engine="dag-ml" runs an MB-PLS pipeline as INTERMEDIATE fusion (S5): the host delivers the N
    per-source blocks as a LIST (``concat_source=False``), applies the X-chain PER block, and MB-PLS
    fuses them internally (``MBPLS.fit([X1,X2,X3], y)``) — NOT the early-fusion concat.

    SNV → MB-PLS on the 3-source `multi` corpus. ``cv_best_score`` + ``best_rmse`` == a direct MB-PLS
    run OUTSIDE the engine (per-source SNV fit on fold-train, ``MBPLS.fit([X1,X2,X3], y)``, per-fold
    OOF) within 1e-3 — proving the engine drives the genuine multi-block path. LEAKAGE: folds/OOF over
    SAMPLES (unchanged); the per-source blocks are sample-aligned; each block's SNV fits on fold-train
    only (a per-fold per-block fit); no cross-sample mixing."""
    from sklearn.base import clone
    from sklearn.metrics import mean_squared_error

    import nirs4all

    n_comp = 5
    pipeline = [roles.SNV(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": roles.MBPLS(n_components=n_comp, standardize=True)}]
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"))

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    assert dataset.features_sources() == 3, "this exercises the >1-source intermediate-fusion path"
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def blocks(ids: list[int]) -> list[np.ndarray]:
        """The per-source feature blocks for ``ids`` (concat_source=False), as a list — what MB-PLS fuses."""
        return [np.asarray(block) for block in dataset.x_rows([int(s) for s in ids], layout="2d", concat_source=False)]

    def y(ids: list[int]) -> np.ndarray:
        """y for ``ids`` in REQUEST order (re-keyed off ascending storage order, the storage-vs-request trap)."""
        stored = dataset.index_column("sample", {"sample": [int(s) for s in ids]})
        row_of = {int(s): r for r, s in enumerate(stored)}
        block = np.asarray(dataset.y({"sample": [int(s) for s in ids]}), dtype=float).reshape(len(stored), -1)
        return block[[row_of[int(s)] for s in ids], 0]

    def mbpls_predict(train_ids: list[int], predict_ids: list[int]) -> np.ndarray:
        """Direct MB-PLS multi-block: per-source SNV fit on train, MBPLS.fit([X1,X2,X3], y), predict."""
        x_train_blocks, x_pred_blocks = blocks(train_ids), blocks(predict_ids)
        snvs = [clone(roles.SNV()) for _ in x_train_blocks]
        x_train_t = [snv.fit_transform(block) for snv, block in zip(snvs, x_train_blocks, strict=True)]
        x_pred_t = [snv.transform(block) for snv, block in zip(snvs, x_pred_blocks, strict=True)]
        model = roles.MBPLS(n_components=n_comp, standardize=True)
        model.fit(np.hstack(x_train_t), y(train_ids), blocks=[block.shape[1] for block in x_train_t])
        return np.asarray(model.predict(np.hstack(x_pred_t))).ravel()

    # best_rmse == direct MB-PLS final-test (refit on full train, predict test).
    direct_best = float(np.sqrt(mean_squared_error(y(test_ints), mbpls_predict(train, test_ints))))
    assert abs(result.best_rmse - direct_best) < 1e-3, (result.best_rmse, direct_best)

    # cv_best_score == direct MB-PLS per-fold OOF concat.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        pred = mbpls_predict(train_ints, val_ints)
        for sample_int, value, target in zip(val_ints, pred, y(val_ints), strict=True):
            oof_pred[sample_int], oof_true[sample_int] = float(value), float(target)
    keys = sorted(oof_pred)
    direct_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - direct_oof) < 1e-3, (result.cv_best_score, direct_oof)


def _two_source_distinct_dataset():
    """A 2-source SpectroDataset whose sources are GENUINELY DIFFERENT (so by_source is non-degenerate).

    The `multi` corpus on disk has 3 byte-identical NIR sources, so averaging per-source models there is
    a no-op (by_source == early fusion). To prove the per-source restriction (``metadata.source_index``)
    is real, this fixture splits the regression corpus' features into two halves and transforms the second
    (``*3 + 1``) so the two source models are distinct — by_source then DIFFERS from early fusion."""
    from nirs4all.data.dataset import SpectroDataset

    base = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = [int(s) for s in base.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in base.index_column("sample", {"partition": "test"})]
    x_train = np.asarray(base.x_rows(train, layout="2d"))
    x_test = np.asarray(base.x_rows(test, layout="2d"))
    half = x_train.shape[1] // 2

    def _two_sources(x: np.ndarray) -> list[np.ndarray]:
        return [x[:, :half], x[:, half : half * 2] * 3.0 + 1.0]

    dataset = SpectroDataset("two_source_distinct")
    headers = [str(i) for i in range(half)]
    dataset.add_samples(_two_sources(x_train), {"partition": "train"}, wavelengths=[headers, headers], unit="nm")
    dataset.add_samples(_two_sources(x_test), {"partition": "test"}, wavelengths=[headers, headers], unit="nm")
    y_all = np.concatenate([np.asarray(base.y({"sample": train}), dtype=float).ravel(), np.asarray(base.y({"sample": test}), dtype=float).ravel()])
    dataset.add_targets(y_all.reshape(-1, 1))
    return dataset


def test_public_run_engine_dagml_by_source_fusion() -> None:
    """engine="dag-ml" runs a by_source branch + mean fusion merge as LATE fusion by source (S4): one
    model PER feature source (each fed ONLY that source's block), the per-source held-out predictions
    averaged per sample.

    Shared-body by_source on the 3-source `multi` corpus. ``cv_best_score`` + ``best_rmse`` == a direct
    sklearn per-source baseline (per source: a PLS on that source's fold-train block, predict fold-val;
    average the per-source predictions per sample) within 1e-3. LEAKAGE: folds/OOF over SAMPLES (all
    branches see all samples, just different source columns); the fusion merge averages held-out
    Validation OOF (leakage-safe); no cross-sample mixing."""
    from sklearn.metrics import mean_squared_error

    import nirs4all

    n_comp, n_splits = 5, 3
    pipeline = [
        KFold(n_splits=n_splits, shuffle=True, random_state=42),
        {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=n_comp)}]}},
        {"merge": "mean"},
    ]
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"))

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    n_sources = dataset.features_sources()
    assert n_sources == 3, "this exercises the by_source per-source fan-out"
    train = dataset.index_column("sample", {"partition": "train"})
    test = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]

    def block(ids: list[int], source_index: int) -> np.ndarray:
        """Source-k block for ``ids`` in request order (x_rows is identity-keyed → already request order)."""
        return np.asarray(dataset.x_rows([int(s) for s in ids], layout="2d", concat_source=False)[source_index])

    def y(ids: list[int]) -> np.ndarray:
        stored = dataset.index_column("sample", {"sample": [int(s) for s in ids]})
        row_of = {int(s): r for r, s in enumerate(stored)}
        block_y = np.asarray(dataset.y({"sample": [int(s) for s in ids]}), dtype=float).reshape(len(stored), -1)
        return block_y[[row_of[int(s)] for s in ids], 0]

    # DIRECT per-source OOF: per source, a PLS fit on the source's fold-train block, predict the source's
    # fold-val block; AVERAGE the per-source predictions per sample (late fusion by source).
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        per_source = []
        for source_index in range(n_sources):
            model = PLSRegression(n_components=n_comp)
            model.fit(block(train_ints, source_index), y(train_ints))
            per_source.append(np.asarray(model.predict(block(val_ints, source_index))).ravel())
        avg = np.mean(per_source, axis=0)
        yv = y(val_ints)
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int] = float(avg[position])
            oof_true[sample_int] = float(yv[position])
    keys = sorted(oof_pred)
    baseline_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - baseline_oof) < 1e-3, (result.cv_best_score, baseline_oof)

    # DIRECT per-source TEST: per source, refit on the FULL train block, predict the test block; average.
    per_source_test = []
    for source_index in range(n_sources):
        model = PLSRegression(n_components=n_comp)
        model.fit(block(train, source_index), y(train))
        per_source_test.append(np.asarray(model.predict(block(test, source_index))).ravel())
    baseline_test = float(np.sqrt(mean_squared_error(y(test), np.mean(per_source_test, axis=0))))
    assert abs(result.best_rmse - baseline_test) < 1e-3, (result.best_rmse, baseline_test)


def test_genuine_bug_propagates_through_public_run_not_swallowed_into_legacy() -> None:
    """P0 invariant: a genuine bug under ``engine='dag-ml'`` PROPAGATES through ``run()`` — not a legacy fallback.

    Now that the precheck rejects unsupported SHAPES up front, a non-zero result from the actual dag-ml run
    is a GENUINE bug and must surface — NOT be swallowed into a silent legacy fallback (which would mask the
    error and run a different pipeline). The adapter classifies the node failure with a structured
    ``error_kind`` (``"error"`` for a genuine bug, ``"unsupported"`` for a deliberate ``DagMlUnsupported``),
    so the subprocess path propagates a ``RuntimeError`` for the genuine bug instead of converting rc!=0 →
    ``DagMlUnsupported``, matching the in-process bridge error. Asserted through the PUBLIC ``run`` so the
    fallback wrapper is in play: the run must raise (engine selected by the parity runner's env flag) and
    emit NO fallback warning."""
    import warnings

    import nirs4all

    bug = [StandardScaler(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=99999)}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(Exception) as exc_info:  # noqa: PT011 - genuine bug must surface, not be swallowed
            nirs4all.run(bug, dataset_path("regression"))
    assert not isinstance(exc_info.value, NotImplementedError), "a genuine bug must NOT be a (caught) NotImplementedError/DagMlUnsupported"
    assert not any("falling back to the legacy engine" in str(w.message) for w in caught), "a genuine bug must NOT trigger a silent legacy fallback"


# ---------------------------------------------------------------------------------------------------
# Crash-path coverage gate (cutover-readiness #12): the generator `param:`-keyed dialect, the
# `_cartesian_` / `_or_`+`pick` operator generators, and the multi-source baseline must NEVER crash on
# engine="dag-ml" — each either RUNS (a finite best_rmse) or raises a clean NotImplementedError so the
# try-dag-ml / except-NotImplementedError → legacy fallback can catch it. A bare crash is the only
# unacceptable outcome (a crash is not a NotImplementedError, so the fallback would not catch it).
#
# These pipelines exercise the canonical generator placement from CLAUDE.md (the generator keyword at
# the TOP level of the step dict beside `param` + a CLASS `model`), which `expand_spec` did not expand
# (leaving a bare class that `clone` rejected), and the nested-sub-pipeline shapes that lowered an inner
# `[]` to a `builtins.list` node (→ `make_pipeline([], model)`). `run_backend._expand_operator_generators`
# now serializes → expands → deserializes + flattens, so the variants are flat lists of live instances.


def _gen_case(name: str, _dataset_key: str = "regression") -> list[Any]:
    """Build a fresh pipeline for parity case `name` from the case registry (single source of truth).

    The eight crash cases live as `PipelineCase`s in `cases_generators` / `cases_multi_source`; importing
    the modules registers them. Using the registry keeps the test pipelines byte-identical to the cert's.
    """
    from . import cases_generators, cases_multi_source  # noqa: F401 - import registers the cases
    from ._registry import get as _get_case

    return _get_case(name).pipeline_factory()


def _shuffle_folds(dataset):
    """The ShuffleSplit(n_splits=3, random_state=42) host folds the generator cases declare (in pool order)."""
    from sklearn.model_selection import ShuffleSplit

    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    return train, [([train[i] for i in tr], [train[i] for i in va]) for tr, va in ShuffleSplit(n_splits=3, random_state=42).split(train)]


def _variant_oof_and_test(dataset, folds, train, test, transforms, model) -> tuple[float, float]:
    """OOF-concat CV (a sample validated in K folds is AVERAGED) + final-test RMSE for one concrete variant.

    Mirrors what `run_backend._run_concrete` computes per variant: an sklearn Pipeline of the variant's
    transforms + model, fit on each fold-train (real spectra, sample-keyed) for the OOF, then refit on
    the full train for the held-out-test RMSE. This is the dag-ml/sklearn OOF aggregation — the metric the
    engine SELECTs on (distinct from legacy's ShuffleSplit non-OOF resample).
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    def xof(ids):
        return np.asarray(dataset.x_rows(ids, layout="2d"))

    def yof(ids):
        block = np.asarray(dataset.y({"sample": ids}), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    tru: dict[int, float] = {}
    for train_ids, val_ids in folds:
        pipe = make_pipeline(*[t() for t in transforms], model())
        pipe.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(pipe.predict(xof(val_ids))).ravel()
        for sample_int, pred, target in zip(val_ids, preds, yof(val_ids), strict=True):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
            tru[sample_int] = float(target)
    keys = sorted(acc)
    cv = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    final = make_pipeline(*[t() for t in transforms], model())
    final.fit(xof(train), yof(train))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv, test_rmse


def _best_variant_test_rmse(dataset, variants) -> float:
    """Final-test RMSE of the best-by-OOF-concat-CV variant — what dag-ml's best_rmse must reproduce.

    `variants` is a list of `(transforms, model_factory)` where `transforms` are zero-arg factories and
    `model_factory` builds the swept model instance; the lowest OOF-concat CV wins (the engine's SELECT),
    and its full-train refit final-test RMSE is the headline `best_rmse`.
    """
    train, folds = _shuffle_folds(dataset)
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]
    scored = [(_variant_oof_and_test(dataset, folds, train, test, transforms, model)) for transforms, model in variants]
    return min(scored, key=lambda cv_test: cv_test[0])[1]


def test_public_run_engine_dagml_generator_range_param_keyed() -> None:
    """`{_range_: [5,25,5], param: n_components, model: PLSRegression}` (CLASS model) runs + parity, no crash.

    The canonical param-keyed sweep: the generator + `param` + a CLASS `model` at the step's top level.
    This used to crash (`clone(<class>)`) because `expand_spec` left it unexpanded; the bridge now routes
    it through the same nested-form expansion the sibling list-form uses. The selected variant's final-test
    RMSE must match the best-OOF-concat n_components computed directly with sklearn."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = _gen_case("generator_range_n_components")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([roles.SNV], (lambda nc=nc: _PLS(n_components=nc))) for nc in (5, 10, 15, 20, 25)]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_generator_log_range_param_keyed() -> None:
    """`{_log_range_: [1e-4,1e0,5], param: alpha, model: Ridge}` (CLASS model) runs + parity, no crash."""
    from sklearn.linear_model import Ridge

    import nirs4all

    pipeline = _gen_case("generator_log_range_alpha")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1e0]  # _log_range_ [1e-4, 1e0, 5] geometric, end-inclusive
    variants = [([roles.SNV], (lambda a=a: Ridge(alpha=a))) for a in alphas]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_generator_grid_param_keyed() -> None:
    """`{_grid_: {n_components:[…], scale:[…]}, model: PLSRegression}` (CLASS model) runs + parity, no crash."""
    from itertools import product

    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = _gen_case("generator_grid_n_components_scale")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([roles.SNV], (lambda nc=nc, sc=sc: _PLS(n_components=nc, scale=sc))) for nc, sc in product((5, 10, 15), (True, False))]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_generator_zip_param_keyed() -> None:
    """`{_zip_: {n_components:[…], scale:[…]}, model: PLSRegression}` (CLASS model) runs + parity, no crash."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = _gen_case("generator_zip_paired")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    pairs = list(zip((5, 10, 15), (True, False, True), strict=True))  # _zip_ pairs the columns by position
    variants = [([roles.SNV], (lambda nc=nc, sc=sc: _PLS(n_components=nc, scale=sc))) for nc, sc in pairs]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_generator_sample_param_keyed() -> None:
    """`{_sample_: {log_uniform…}, param: alpha, model: Ridge}` (CLASS model) runs, no crash.

    `_sample_` draws the swept values from an RNG-seeded distribution, so the exact variant set is not
    fixed here — the guarantee that matters for the cutover is that it RUNS (a finite best_rmse) instead
    of crashing on `clone(<class>)`. A finite headline score means the sweep expanded, every variant ran
    natively, and the best was selected."""
    import nirs4all

    pipeline = _gen_case("generator_sample_log_uniform_alpha")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert np.isfinite(result.best_rmse), "_sample_ sweep must run (finite best_rmse), not crash"
    assert np.isfinite(result.cv_best_score)


def test_public_run_engine_dagml_generator_cartesian_stages() -> None:
    """`{_cartesian_: [{_or_: [...]}, {_or_: [...]}]}` runs + parity, no crash (nested-list flatten fix).

    `_cartesian_` expands a stage product into a nested SUB-PIPELINE list per variant (`[[A, B], …]`);
    the bridge used to lower the inner list to a `builtins.list` node → `make_pipeline([], model)` crash.
    `_expand_operator_generators` now flattens the sub-pipeline, so each variant is a flat 2-stage chain.
    The best-OOF-concat stage combination's final-test RMSE must match dag-ml's."""
    from itertools import product

    from n4m.roles import FirstDerivative
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = _gen_case("generator_cartesian_stages")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([a, b], (lambda: _PLS(n_components=10))) for a, b in product((roles.SNV, roles.MSC), (roles.Detrend, FirstDerivative))]
    # `best_rmse` describes the SELECTED variant (the lowest-OOF-CV stage combination), reading its refit
    # final-test RMSE — same model `best_score` describes (RunResult._selected_metric anchors every scalar
    # shortcut on the selected model). For a single-model sweep best_rmse == best_score == that variant's
    # test; both agree across engines (legacy + dag-ml subprocess/in-process). The former #55-host quirk —
    # best_rmse landing on a loser fold via per-metric get_best re-ranking — was removed by the fix.
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_generator_or_with_pick() -> None:
    """`{_or_: [...], pick: 2}` runs + parity, no crash (nested-list flatten fix).

    `_or_`+`pick` builds C(4,2) unordered preprocessing PAIRS, each a nested sub-pipeline list — the same
    `builtins.list` crash as `_cartesian_`. After flattening, dag-ml runs all 6 pairs and selects the
    best by OOF-concat CV; that pair's final-test RMSE must match the direct-sklearn baseline."""
    from itertools import combinations

    from n4m.roles import FirstDerivative
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all

    pipeline = _gen_case("generator_or_with_pick")
    result = nirs4all.run(pipeline, dataset_path("regression"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [(list(pair), (lambda: _PLS(n_components=10))) for pair in combinations((roles.SNV, roles.MSC, roles.Detrend, FirstDerivative), 2)]
    # `best_rmse` describes the SELECTED pair (lowest-OOF-CV), reading its refit final-test RMSE — the same
    # model `best_score` describes (RunResult._selected_metric anchors every shortcut on the selected
    # model); for a single-model sweep best_rmse == best_score == that pair's test, agreeing across engines.
    # The former #55-host quirk (best_rmse landing on a loser fold via per-metric get_best) was removed.
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


def test_public_run_engine_dagml_multi_source_baseline() -> None:
    """`[SNV, ShuffleSplit, PLSR]` on the 3-source `multi` corpus runs + parity, no crash.

    The multi-source baseline (early-fusion concat → SNV → PLSR) must re-materialize in the
    process-adapter subprocess and run natively. Its final-test RMSE matches a direct sklearn baseline on
    the concatenated sources within 1e-3."""
    from sklearn.cross_decomposition import PLSRegression as _PLS
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import ShuffleSplit
    from sklearn.pipeline import make_pipeline

    import nirs4all

    result = nirs4all.run(_gen_case("multi_source_baseline_snv_plsr", "multi"), dataset_path("multi"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("multi")).get_dataset_at(0)
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def fused(ids):
        return np.asarray(dataset.x({"sample": [int(s) for s in ids]}, layout="2d", concat_source=True))

    def yof(ids):
        block = np.asarray(dataset.y({"sample": [int(s) for s in ids]}), dtype=float)
        stored = dataset.index_column("sample", {"sample": [int(s) for s in ids]})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in ShuffleSplit(n_splits=3, random_state=42).split(train)]
    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    for train_ids, val_ids in folds:
        model = make_pipeline(roles.SNV(), _PLS(n_components=10))
        model.fit(fused(train_ids), yof(train_ids))
        for sample_int, pred in zip(val_ids, np.asarray(model.predict(fused(val_ids))).ravel(), strict=True):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
    final = make_pipeline(roles.SNV(), _PLS(n_components=10))
    final.fit(fused(train), yof(train))
    baseline_test = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(fused(test))).ravel())))
    assert abs(result.best_rmse - baseline_test) < 1e-3, (result.best_rmse, baseline_test)


def test_snv_before_pls_reads_each_of_different_sources_with_a_shuffle_split() -> None:
    """`[SNV, ShuffleSplit, PLSR]` on three different sources equals PLS on SNV of each source."""
    from sklearn.cross_decomposition import PLSRegression as _PLS
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import ShuffleSplit

    import nirs4all

    result = nirs4all.run(_gen_case("multi_source_baseline_snv_plsr", "multi"), dataset_path("multi_distinct"))
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def fused(ids):
        blocks = dataset.x({"sample": [int(s) for s in ids]}, layout="2d", concat_source=False)
        return np.hstack([roles.SNV().fit_transform(np.asarray(block)) for block in blocks])

    def yof(ids):
        block = np.asarray(dataset.y({"sample": [int(s) for s in ids]}), dtype=float)
        stored = dataset.index_column("sample", {"sample": [int(s) for s in ids]})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in ShuffleSplit(n_splits=3, random_state=42).split(train)]
    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    for train_ids, val_ids in folds:
        model = _PLS(n_components=10)
        model.fit(fused(train_ids), yof(train_ids))
        for sample_int, pred in zip(val_ids, np.asarray(model.predict(fused(val_ids))).ravel(), strict=True):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
    final = _PLS(n_components=10)
    final.fit(fused(train), yof(train))
    baseline_test = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(fused(test))).ravel())))
    assert abs(result.best_rmse - baseline_test) < 1e-3, (result.best_rmse, baseline_test)
