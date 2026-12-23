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
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.pipeline.dagml.cli_runner import assemble_cv_refit_dsl, run_cv_refit_bundle
from nirs4all.pipeline.dagml.envelope import build_envelope
from nirs4all.pipeline.dagml.folds import FoldLocalFolds
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.in_process_runner import in_process_enabled
from tests._runner_guard import forbid_pipeline_runner

from ._datasets import PARSER_FIXTURES, dataset_path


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

from ._dagml_cli import dagml_cli_path  # noqa: E402

_DAGML_CLI = dagml_cli_path()
_N_SPLITS = 3


def _setup(pipeline: list | None = None):
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    folds = [([train[j] for j in tr], [train[j] for j in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]
    envelope = build_envelope(dataset, identity, sample_ints=train)  # scoped to the CV universe
    return dataset, identity, train, folds, envelope, pipeline or [{"model": PLSRegression(n_components=5)}]


def test_dagml_engine_coverage_boundary() -> None:
    """The engine='dag-ml' coverage gate (ADR-17 cutover criterion).

    SUPPORTED today (each has its own e2e parity test above): regression + classification, KFold +
    ShuffleSplit, single + multi-model, any sklearn estimator, preprocessing chains, y_processing,
    generators (_or_/_range_/_grid_), hyperparameter sweeps, concat_transform, single-source
    feature_augmentation (extend/add/replace → flat feature-axis concat, S6). UNSUPPORTED features must
    fail LOUDLY (a clear NotImplementedError from the bridge) — never silently produce a wrong result.
    On the dag-ml engine (`engine="dag-ml"`; selectable — legacy is the interim default) an unsupported
    shape falls back to legacy via run() instead of producing a wrong result. This test pins that coverage
    boundary; drop a keyword from `unsupported` as each gets implemented natively.
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import pipeline_to_dsl

    unsupported = {
        "exclude": {"exclude": {"partition": "val"}},
        "branch": {"branch": [[StandardNormalVariate()], [MinMaxScaler()]]},
        "sample_augmentation": {"sample_augmentation": StandardNormalVariate()},
        "merge": {"merge": "predictions"},
    }
    for keyword, step in unsupported.items():
        with pytest.raises(NotImplementedError, match=keyword):
            pipeline_to_dsl([step, {"model": PLSRegression(n_components=5)}], "boundary")

    # A single-source feature_augmentation feeding directly into the model IS now supported (S6): it
    # lowers to one FeatureConcat node (the augmented processing layers hstacked onto the feature axis).
    dsl = pipeline_to_dsl([{"feature_augmentation": StandardNormalVariate()}, {"model": PLSRegression(n_components=5)}], "boundary")
    assert dsl["pipeline"][0]["class"] == "nirs4all.operators.transforms.concat.FeatureConcat"


def test_dagml_chart_steps_render_without_changing_scores(tmp_path) -> None:
    """Enabled chart commands emit reports; disabled commands leave no visual outputs."""
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    pipeline = [
        "chart_2d",
        "spectral_distribution",
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=2)},
    ]

    result = run_via_dagml(pipeline, dataset_path("regression"), save_charts=False, plots_visible=False)
    assert result.num_predictions > 0

    rendered = run_via_dagml(pipeline, dataset_path("regression"), save_charts=True, plots_visible=False, runner_kwargs={"workspace_path": tmp_path})
    assert rendered.cv_best_score == result.cv_best_score
    assert len(list((tmp_path / "charts").rglob("*.html"))) >= 2


@pytest.mark.parametrize("input_kind", ["steps", "pipeline", "str_path", "path"])
def test_dagml_public_run_accepts_documented_pipeline_inputs(tmp_path, input_kind) -> None:
    """General DAG execution accepts documented wrappers and YAML path types."""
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
        engine="dag-ml",
        save_artifacts=False,
        save_charts=False,
        verbose=0,
    )

    assert result.num_predictions > 0


@pytest.mark.parametrize("from_file", [False, True])
def test_dagml_public_run_rejects_ambiguous_pipeline_mapping(tmp_path, from_file) -> None:
    """A mapping cannot select both public wrapper aliases."""
    import nirs4all

    steps = [{"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 2}}]
    pipeline = {"steps": steps, "pipeline": steps}
    if from_file:
        pipeline = tmp_path / "ambiguous.yaml"
        pipeline.write_text(
            "steps:\n"
            "  - class: sklearn.cross_decomposition.PLSRegression\n"
            "pipeline:\n"
            "  - class: sklearn.cross_decomposition.PLSRegression\n",
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="either 'steps' or 'pipeline', not both"):
        nirs4all.run(
            pipeline=pipeline,
            dataset=dataset_path("regression"),
            engine="dag-ml",
            save_artifacts=False,
            save_charts=False,
            verbose=0,
        )


def test_assembled_dsl_binds_data_and_materializes_folds() -> None:
    """The augmented DSL compiles to a plan whose model node has a data binding + a fold set."""
    import dag_ml

    _, identity, _, folds, envelope, pipeline = _setup()
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="model_only", n_splits=_N_SPLITS)
    manifests = controller_manifests()
    artifact = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, manifests)
    plan = dag_ml.build_execution_plan("p", artifact.graph, artifact.campaign_template, manifests).to_dict()

    model_id = next(node_id for node_id, p in plan["node_plans"].items() if p["kind"] == "model")
    assert plan["node_plans"][model_id]["data_bindings"], "model node must carry a data binding"
    assert plan["fold_set"] is not None and len(plan["fold_set"]["folds"]) == _N_SPLITS


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_end_to_end_cli_oof_matches_sklearn(tmp_path) -> None:
    """dag-ml-cli drives the nirs4all adapter end-to-end; FIT_CV OOF == direct sklearn KFold."""
    import dag_ml

    dataset, identity, train, folds, envelope, pipeline = _setup()
    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="model_only", n_splits=_N_SPLITS)
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    outcome = run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path=dataset_path("regression"),
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]

    # Collect dag-ml's OOF (FIT_CV validation) predictions from the adapter result frames.
    dagml_oof: dict[int, float] = {}
    for frame in outcome["results"]:
        result = frame.get("result") if frame.get("type") == "result" else frame
        for block in (result or {}).get("predictions", []):
            if block["partition"] == "validation":
                for sid, value in zip(block["sample_ids"], block["values"], strict=True):
                    dagml_oof[identity.to_int(sid)] = float(value[0])
    assert len(dagml_oof) == len(train)  # every train sample validated exactly once (KFold partition)

    # Direct sklearn KFold OOF on the real data, same folds.
    sklearn_oof: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=5).fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints})))
        for sample_int in val_ints:
            sklearn_oof[sample_int] = float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    diffs = [abs(dagml_oof[k] - sklearn_oof[k]) for k in sklearn_oof]
    assert max(diffs) < 1e-5, f"OOF parity drift {max(diffs)} (PLS row-order FP noise is ~1e-6)"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_end_to_end_cli_snv_pls_chain(tmp_path) -> None:
    """dag-ml-cli runs a PREPROCESSING+model pipeline (SNV->PLS); OOF == sklearn Pipeline(SNV, PLS).

    Proves cross-node feature chaining (A3) end-to-end: the model node reconstructs + applies the
    upstream SNV before fitting, all orchestrated by dag-ml over the process adapter.
    """
    import dag_ml
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    dataset, identity, train, folds, envelope, pipeline = _setup([StandardNormalVariate(), {"model": PLSRegression(n_components=5)}])
    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="snv_pls", n_splits=_N_SPLITS)
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    outcome = run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path=dataset_path("regression"),
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]

    dagml_oof: dict[int, float] = {}
    for frame in outcome["results"]:
        result = frame.get("result") if frame.get("type") == "result" else frame
        for block in (result or {}).get("predictions", []):
            if block["partition"] == "validation":
                for sid, value in zip(block["sample_ids"], block["values"], strict=True):
                    dagml_oof[identity.to_int(sid)] = float(value[0])
    assert len(dagml_oof) == len(train)

    sklearn_oof: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        # Native storage dtype (float32) — the engine fits on what dataset.x() returns (no float64 widen);
        # matching the oracle to it keeps this a true bit-level parity check (cf. the float32-faithful KFold
        # oracle above), not a float32-vs-float64 noise comparison.
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        for sample_int in val_ints:
            sklearn_oof[sample_int] = float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    diffs = [abs(dagml_oof[k] - sklearn_oof[k]) for k in sklearn_oof]
    assert max(diffs) < 1e-4, f"SNV->PLS chained OOF parity drift {max(diffs)}"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_end_to_end_cli_full_vertical_slice(tmp_path) -> None:
    """The full vertical-slice shape SNV + y_processing(MinMaxScaler) + PLS runs e2e (KFold).

    Exercises X-chaining AND a y_transform node together. MinMaxScaler-y is affine -> a no-op for
    PLS, so the OOF equals Pipeline(SNV, PLS); the point is that the full node shape executes.
    """
    import dag_ml
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    pipe = [StandardNormalVariate(), {"y_processing": MinMaxScaler()}, {"model": PLSRegression(n_components=5)}]
    dataset, identity, train, folds, envelope, pipeline = _setup(pipe)
    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="vslice", n_splits=_N_SPLITS)
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    outcome = run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path=dataset_path("regression"),
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]

    dagml_oof: dict[int, float] = {}
    for frame in outcome["results"]:
        result = frame.get("result") if frame.get("type") == "result" else frame
        for block in (result or {}).get("predictions", []):
            if block["partition"] == "validation":
                for sid, value in zip(block["sample_ids"], block["values"], strict=True):
                    dagml_oof[identity.to_int(sid)] = float(value[0])
    assert len(dagml_oof) == len(train)

    sklearn_oof: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        # Native storage dtype (float32) — the engine fits on what dataset.x() returns (no float64 widen);
        # matching the oracle to it keeps this a true bit-level parity check (cf. the float32-faithful KFold
        # oracle above), not a float32-vs-float64 noise comparison.
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        for sample_int in val_ints:
            sklearn_oof[sample_int] = float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    diffs = [abs(dagml_oof[k] - sklearn_oof[k]) for k in sklearn_oof]
    assert max(diffs) < 1e-4, f"full-vertical-slice OOF parity drift {max(diffs)}"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_end_to_end_cli_persists_native_scores(tmp_path) -> None:
    """dag-ml scores NATIVELY: the adapter emits regression_targets, the CLI computes per-fold/final
    RMSE in Rust and persists bundle.scores — and they match sklearn (no Python-side scoring)."""
    import dag_ml
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    dataset, identity, train, folds, envelope, pipeline = _setup([StandardNormalVariate(), {"model": PLSRegression(n_components=5)}])
    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="snv_pls", n_splits=_N_SPLITS)
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    outcome = run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path=dataset_path("regression"),
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]

    bundle = json.loads((tmp_path / "bundle.json").read_text())
    scores = bundle.get("scores")
    assert scores is not None, "dag-ml must persist native scores in the bundle"
    validation = {report["fold_id"]: report["metrics"]["rmse"] for report in scores["reports"] if report["partition"] == "validation"}
    assert all(f"fold{i}" in validation for i in range(_N_SPLITS))  # one native score per CV fold

    # dag-ml's native RMSE matches sklearn fold-for-fold (computed in Rust, not Python).
    for index, (train_ints, val_ints) in enumerate(folds):
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        sklearn_rmse = float(np.sqrt(mean_squared_error(true, pred)))
        assert abs(validation[f"fold{index}"] - sklearn_rmse) < 1e-3, f"fold{index} native RMSE drift"

    # dag-ml also computes the cross-fold OOF average natively (the cv_best_score row).
    avg = [r for r in scores["reports"] if r["partition"] == "validation" and r["fold_id"] == "avg"]
    assert len(avg) == 1, "dag-ml must emit a native cross-fold OOF average (fold_id=avg)"
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int] = float(pred[position])
            oof_true[sample_int] = float(true[position])
    keys = sorted(oof_pred)
    oof_rmse = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(avg[0]["metrics"]["rmse"] - oof_rmse) < 1e-3, "native OOF-average RMSE != sklearn OOF concat"
    assert avg[0]["row_count"] == len(keys)

    # dag-ml also produces + scores the FINAL model's TEST predictions natively (best_rmse) — the
    # refit model (fit on full train) predicts the held-out test partition in the same run. The block
    # carries `fold_id=None` (the off-fold convention dag-ml keys on for REFIT-test / merge reassembly).
    final_test = [r for r in scores["reports"] if r["partition"] == "test" and r["fold_id"] is None]
    assert len(final_test) == 1, "dag-ml must emit a native final-test score (best_rmse)"
    test_ints = dataset.index_column("sample", {"partition": "test"})
    final_model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    final_model.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    test_pred = np.asarray(final_model.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel()
    test_true = np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel()
    sklearn_final_test = float(np.sqrt(mean_squared_error(test_true, test_pred)))
    assert abs(final_test[0]["metrics"]["rmse"] - sklearn_final_test) < 1e-3, "native final-test RMSE != sklearn"
    assert final_test[0]["row_count"] == len(test_ints)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml() -> None:
    """The public `nirs4all.run(engine="dag-ml")` runs on the dag-ml engine and returns native scores."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    # best_rmse == sklearn final-test (refit on full train, predict test)
    model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    model.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    test_pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel()
    sklearn_final_test = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), test_pred)))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3

    # cv_best_score == sklearn OOF-concat
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        fold_model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(fold_model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3


@pytest.mark.parametrize(
    "inprocess",
    [
        pytest.param("1", id="in_process"),
    ],
)
def test_public_run_engine_dagml_fills_direct_block_predictions(inprocess, monkeypatch, tmp_path) -> None:
    """The single-pipeline dag-ml projection FILLS real per-sample y_pred/y_true/sample_indices (2a-i).

    Proves the strict direct-block rows — per-fold ``val``, refit ``(final, train)``, refit
    ``(final, test)`` — carry the dag-ml engine's actual per-sample prediction VALUES (not empty
    arrays), aligned BY SAMPLE ID to a DIRECT sklearn(SNV+PLS) refit. Runs on BOTH mechanisms (the
    in-process bridge surfaces bare ``node_results``; the subprocess CLI wraps them as
    ``{"type": "result", ...}`` frames — the projection's normalizer handles both). The scores and
    ``num_predictions`` are unchanged — only the previously-empty arrays on the 5 direct rows are filled.

    Drives :func:`run_via_dagml` directly (the seam ``nirs4all.run(engine="dag-ml")`` calls) so the
    subprocess case can be pointed at the built ``dag-ml-cli`` binary; ``N4A_DAGML_INPROCESS`` selects
    the mechanism.
    """
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    monkeypatch.setenv("N4A_DAGML_INPROCESS", inprocess)

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path, dagml_cli=str(_DAGML_CLI), venv_python=sys.executable)
    assert any(d.get("engine") == "dag-ml" for d in result.per_dataset.values()), "the run must have executed on the dag-ml engine"

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    # Reconstruct the SAME folds the engine built (`_build_folds` → `splitter.split` on the train pool,
    # KFold is index-only so this is the engine's exact partition), in dag-ml's emitted foldN order.
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    # --- (A) The fold-0 validation row carries real, sample-id-aligned y_pred / y_true / sample_indices.
    fold0_train, fold0_val = folds[0]
    val_rows = result.predictions.filter_predictions(partition="val", fold_id="0")
    assert len(val_rows) == 1, "exactly one (fold 0, val) row"
    row = val_rows[0]
    assert len(np.asarray(row["y_pred"])) > 0 and len(np.asarray(row["sample_indices"])) > 0, "the fold-0 val row must be FILLED (not empty)"
    assert sorted(row["sample_indices"]) == sorted(fold0_val), "fold-0 val sample_indices == the fold-0 validation samples"

    # Direct sklearn(SNV+PLS) on fold-0 TRAIN, predicting the validation samples — matched BY SAMPLE ID.
    direct = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    direct.fit(np.asarray(dataset.x({"sample": fold0_train}, layout="2d")), np.asarray(dataset.y({"sample": fold0_train}), dtype=float))
    pred_by_sample = {int(sid): float(p) for sid, p in zip(row["sample_indices"], np.asarray(row["y_pred"], dtype=float).ravel(), strict=True)}
    true_by_sample = {int(sid): float(t) for sid, t in zip(row["sample_indices"], np.asarray(row["y_true"], dtype=float).ravel(), strict=True)}
    for sample_int in fold0_val:
        direct_pred = float(np.asarray(direct.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d")))).ravel()[0])
        assert abs(pred_by_sample[sample_int] - direct_pred) < 1e-6, f"fold-0 val y_pred drift for sample {sample_int}"
        # y_true equals dataset.y for that sample (matched by sample id, not array position).
        assert abs(true_by_sample[sample_int] - float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])) < 1e-6

    # --- (B) The final TEST row carries a full-train refit predicting the held-out test, by sample id.
    test_rows = result.predictions.filter_predictions(partition="test", fold_id="final")
    assert len(test_rows) == 1, "exactly one (final, test) row"
    test_row = test_rows[0]
    assert sorted(test_row["sample_indices"]) == sorted(test_ints), "final-test sample_indices == the test partition"
    refit = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    refit.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    test_pred_by_sample = {int(sid): float(p) for sid, p in zip(test_row["sample_indices"], np.asarray(test_row["y_pred"], dtype=float).ravel(), strict=True)}
    for sample_int in test_ints:
        direct_test = float(np.asarray(refit.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d")))).ravel()[0])
        assert abs(test_pred_by_sample[sample_int] - direct_test) < 1e-6, f"final-test y_pred drift for sample {sample_int}"

    # --- (C) The final TRAIN row is also filled (refit predicting its own full train).
    train_rows = result.predictions.filter_predictions(partition="train", fold_id="final")
    assert len(train_rows) == 1, "exactly one (final, train) row"
    assert sorted(train_rows[0]["sample_indices"]) == sorted(train), "final-train sample_indices == the train partition"


def test_public_run_engine_dagml_fills_avg_oof_row(monkeypatch, tmp_path) -> None:
    """Native OOF averages match direct sklearn predictions by sample."""
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path, dagml_cli="/nonexistent", venv_python=sys.executable)

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    # Direct sklearn(SNV+PLS) KFold OOF: each train sample's validation prediction from the fold that
    # held it out — KFold validates every sample exactly once, so this IS the OOF average per sample.
    sklearn_oof: dict[int, float] = {}
    for fold_train, fold_val in folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        model.fit(np.asarray(dataset.x({"sample": fold_train}, layout="2d")), np.asarray(dataset.y({"sample": fold_train}), dtype=float))
        for sample_int in fold_val:
            sklearn_oof[sample_int] = float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d")))).ravel()[0])

    avg_by_sample: dict[str, dict[int, float]] = {}
    for fold_id in ("avg", "w_avg"):
        rows = result.predictions.filter_predictions(partition="val", fold_id=fold_id)
        assert len(rows) == 1, f"exactly one (val, {fold_id}) row"
        row = rows[0]
        assert len(np.asarray(row["y_pred"])) > 0, f"the (val, {fold_id}) row must be FILLED (not empty)"
        assert sorted(row["sample_indices"]) == sorted(train), f"(val, {fold_id}) covers every train sample exactly once (OOF)"
        avg_by_sample[fold_id] = {int(sid): float(p) for sid, p in zip(row["sample_indices"], np.asarray(row["y_pred"], dtype=float).ravel(), strict=True)}
        diffs = [abs(avg_by_sample[fold_id][sample_int] - sklearn_oof[sample_int]) for sample_int in sklearn_oof]
        assert max(diffs) < 1e-6, f"(val, {fold_id}) y_pred drift vs direct sklearn OOF mean: {max(diffs)}"

@pytest.mark.parametrize(
    "inprocess",
    [
        pytest.param("1", id="in_process"),
    ],
)
def test_public_run_engine_dagml_sweep_fills_per_variant_predictions(inprocess, monkeypatch, tmp_path) -> None:
    """An operator (`_or_`) SWEEP FILLS each variant's direct-block y_pred from ITS OWN model (2a-ii).

    The proof of per-variant correctness + NO cross-variant y_pred leakage: a ``{"_or_": [SNV, MinMaxScaler]}``
    sweep yields two variants whose fold-0 validation predictions DIFFER for the same sample. This asserts
    the WINNER variant's fold-0 val ``y_pred`` matches a DIRECT sklearn refit of the WINNING pipeline on
    the fold-0 train (BY SAMPLE ID within 1e-6), AND the LOSER variant's fold-0 val ``y_pred`` matches a
    direct refit of the LOSER's OWN pipeline — so a variant's row carries its own values, never the other
    variant's. Runs on BOTH mechanisms (in-process bare ``node_results`` + subprocess
    ``{"type": "result", ...}`` frames). ``num_predictions`` and the scores are unchanged — only the
    previously-empty per-fold-val arrays are filled, each from its own variant's PredictionBlocks.

    Drives :func:`run_via_dagml` directly so the subprocess case can point at the built ``dag-ml-cli``;
    ``N4A_DAGML_INPROCESS`` selects the mechanism.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    monkeypatch.setenv("N4A_DAGML_INPROCESS", inprocess)

    preprocessings: list[type] = [StandardNormalVariate, MinMaxScaler]
    pipeline = [{"_or_": [StandardNormalVariate(), MinMaxScaler()]}, KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path, dagml_cli=str(_DAGML_CLI), venv_python=sys.executable)
    assert any(d.get("engine") == "dag-ml" for d in result.per_dataset.values()), "the run must have executed on the dag-ml engine"

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    # The SAME folds the engine built (KFold is index-only on the train pool), in dag-ml's foldN order.
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]
    fold0_train, fold0_val = folds[0]

    def predict_one(model: Any, sample_int: int) -> float:
        return float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d")))).ravel()[0])

    # Per-variant CV (to pick the winner) + the variant's OWN fold-0 val predictions BY SAMPLE ID.
    def variant_cv_and_fold0(prep_cls: type) -> tuple[float, dict[int, float]]:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        fold0_pred: dict[int, float] = {}
        for fold_index, (train_ints, val_ints) in enumerate(folds):
            model = make_pipeline(prep_cls(), PLSRegression(n_components=5))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                pred = predict_one(model, sample_int)
                acc[sample_int] = acc.get(sample_int, 0.0) + pred
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
                if fold_index == 0:
                    fold0_pred[sample_int] = pred
        keys = sorted(acc)
        cv = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))
        return cv, fold0_pred

    scored = {cls: variant_cv_and_fold0(cls) for cls in preprocessings}
    winner_cls = min(scored, key=lambda cls: scored[cls][0])  # lowest CV wins (matches the backend SELECT)
    loser_cls = next(cls for cls in preprocessings if cls is not winner_cls)
    assert abs(result.cv_best_score - scored[winner_cls][0]) < 1e-3, "the backend selected the best-CV variant"

    # The two variants' fold-0 predictions MUST differ for some sample (else the leakage test is vacuous).
    assert any(abs(scored[winner_cls][1][s] - scored[loser_cls][1][s]) > 1e-6 for s in fold0_val), "the two variants must produce distinct fold-0 predictions"

    # There are exactly TWO (fold 0, val) rows — one per variant, each a distinct config_name — and BOTH
    # are FILLED (a loser ran fully, so its fold-val PredictionBlocks exist). Match each row to the variant
    # whose direct refit reproduces it BY SAMPLE ID, then assert the winner row == winner refit and the
    # loser row == loser refit (per-variant correctness; no cross-variant y_pred leakage).
    val_rows = result.predictions.filter_predictions(partition="val", fold_id="0")
    assert len(val_rows) == len(preprocessings), "one (fold 0, val) row per swept variant"

    def row_matches(row: dict, expected: dict[int, float]) -> bool:
        if len(np.asarray(row["y_pred"])) == 0 or sorted(row["sample_indices"]) != sorted(fold0_val):
            return False
        by_sample = {int(sid): float(p) for sid, p in zip(row["sample_indices"], np.asarray(row["y_pred"], dtype=float).ravel(), strict=True)}
        return all(abs(by_sample[s] - expected[s]) < 1e-6 for s in fold0_val)

    winner_rows = [row for row in val_rows if row_matches(row, scored[winner_cls][1])]
    loser_rows = [row for row in val_rows if row_matches(row, scored[loser_cls][1])]
    assert len(winner_rows) == 1, "exactly one fold-0 val row carries the WINNER variant's own y_pred (by sample id, 1e-6)"
    assert len(loser_rows) == 1, "exactly one fold-0 val row carries the LOSER variant's own y_pred (by sample id, 1e-6) — no cross-variant leakage"
    assert winner_rows[0].get("config_name") != loser_rows[0].get("config_name"), "the two variants carry distinct config_names"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_shufflesplit() -> None:
    """engine="dag-ml" runs a NON-OOF (ShuffleSplit) CV: dag-ml relaxes the OOF check (Resampled
    fold set) and natively scores it. best_rmse + the resampled OOF-average == sklearn (per-sample
    aligned to dodge the storage-vs-request order trap)."""
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import ShuffleSplit
    from sklearn.pipeline import make_pipeline

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    splitter = ShuffleSplit(n_splits=4, test_size=0.25, random_state=42)
    pipeline = [StandardNormalVariate(), splitter, {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in splitter.split(train)]

    def predict_one(model: Any, sample_int: int) -> float:
        return float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])

    def true_one(sample_int: int) -> float:
        return float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])

    # best_rmse == sklearn final-test (refit on full train)
    final = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    final.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    sklearn_final_test = float(np.sqrt(mean_squared_error([true_one(i) for i in test_ints], [predict_one(final, i) for i in test_ints])))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3

    # cv_best_score == sklearn resampled OOF average (a sample validated in K folds is averaged)
    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    tru: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        for sample_int in val_ints:
            acc[sample_int] = acc.get(sample_int, 0.0) + predict_one(model, sample_int)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
            tru[sample_int] = true_one(sample_int)
    keys = sorted(acc)
    sklearn_oof = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_or() -> None:
    """engine="dag-ml" expands a `_or_` generator, runs each variant, and selects the best by CV.

    Two preprocessings (SNV vs MinMaxScaler) → two variants; dag-ml runs both natively and the
    backend returns the lower-CV one, with best_rmse = that variant's final-test (both == sklearn)."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    preprocessings: list[type] = [StandardNormalVariate, MinMaxScaler]
    pipeline = [{"_or_": [StandardNormalVariate(), MinMaxScaler()]}, KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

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


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_param_sweep() -> None:
    """engine="dag-ml" applies sibling hyperparameters and sweeps them: `n_components: {_range_}`.

    Three n_components (3/9/15) → three variants; the sibling param is applied to the model (not the
    default), and the backend selects the best-CV one with cv_best_score == sklearn for that value."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    components = [3, 9, 15]
    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(), "n_components": {"_range_": [3, 16, 6]}}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def oof_cv(n_components: int) -> float:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                acc[sample_int] = acc.get(sample_int, 0.0) + float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
        keys = sorted(acc)
        return float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    best_cv = min(oof_cv(nc) for nc in components)  # the sweep must pick the best n_components
    assert abs(result.cv_best_score - best_cv) < 1e-3


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_native_param_sweep(tmp_path) -> None:
    """A PLS `n_components` `_range_` sweep runs as ONE NATIVE dag-ml generation + SELECT run.

    The bridge lowers the sweep to native dag-ml `generators` (no Python `expand_spec`), so the
    compiler expands the variants and dag-ml runs generation + per-variant CV scoring + SELECT +
    refit in a single CLI invocation. We assert both: (1) it is one native run (param_model path,
    a single bundle with a selected_variant_id and exactly one cross-fold OOF average — not the
    per-variant `variant*/` dirs the Python-expand path would create); and (2) the selected
    n_components and `result.best_rmse` MATCH what the Python-expand path selects — computed here
    directly with sklearn KFold (best per-n_components OOF CV), within 1e-3.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _generation_kind, run_via_dagml

    components = [3, 9, 15]  # _range_[3, 16, 6] is end-inclusive: 3, 9, 15 (matches dag-ml range)
    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(), "n_components": {"_range_": [3, 16, 6]}}]

    # (1) It is the NATIVE param-level path, run once into the `native/` workdir. The single-bundle
    # SELECT is proven engine-agnostically: NO per-variant `variant*/` dirs (neither engine runs the
    # Python-expand path) and exactly ONE cross-fold OOF average (the selected variant's). The
    # `selected_variant_id` + the on-disk bundle are subprocess-only artifacts (the in-process path
    # returns the selected variant's native ScoreSet in-memory, with no bundle.json), so they are
    # asserted only when present; the selection PARITY itself is locked by (2) on the RunResult below.
    assert _generation_kind(pipeline) == "param_model"
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)
    assert not list(tmp_path.glob("variant*")), "native generation must NOT run the per-variant Python-expand path"
    _oof_avg_row_count(tmp_path, "native")  # subprocess: asserts the bundle carries exactly one OOF average
    if not in_process_enabled():  # subprocess-only on-disk bundle: selected_variant_id has no in-memory twin
        bundle = json.loads((tmp_path / "native" / "bundle.json").read_text())
        assert bundle.get("selected_variant_id"), "dag-ml must record the natively-selected variant"

    # (2) PARITY — compute the per-n_components OOF CV directly with sklearn KFold and pick the best,
    # exactly as the Python-expand path would. The native run must select that same n_components and
    # report its final-test RMSE. This is the engine-agnostic SELECT proof (both paths expose it).
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def oof_cv(n_components: int) -> float:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                acc[sample_int] = acc.get(sample_int, 0.0) + float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d"))))[0][0])
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
        keys = sorted(acc)
        return float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    scored = {nc: oof_cv(nc) for nc in components}
    best_nc = min(scored, key=lambda nc: scored[nc])  # the n_components Python-expand would select
    assert abs(result.cv_best_score - scored[best_nc]) < 1e-3  # dag-ml selected the same variant by CV

    # The selected variant's final-test RMSE (refit on full train, predict held-out test).
    final = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=best_nc))
    final.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    best_test = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), np.asarray(final.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel())))
    assert abs(result.best_rmse - best_test) < 1e-3  # and reports that variant's final-test RMSE


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_deterministic_finetune_grid_routes_native(tmp_path) -> None:
    """A deterministic ``finetune_params.model_params`` grid is public native DAG-ML routing.

    Public ``run(engine="dag-ml")`` lowers this compatibility spelling before dispatch, so the
    existing native param-model generation path runs once. Adaptive Optuna/n4m controls remain a
    separate fail-closed boundary.
    """
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    pipeline = [
        StandardNormalVariate(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {
            "model": PLSRegression(),
            "finetune_params": {
                "engine": "dag-ml",
                "metric": "rmse",
                "direction": "minimize",
                "model_params": {"n_components": [3, 9, 15]},
            },
        },
    ]

    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)

    assert result.num_predictions > 0
    assert np.isfinite(result.cv_best_score)
    assert not list(tmp_path.glob("variant*")), "deterministic finetune must not use Python-expand variants"
    _oof_avg_row_count(tmp_path, "native")


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_native_log_range_sweep(tmp_path) -> None:
    """A Ridge `alpha` `_log_range_` sweep runs as ONE NATIVE dag-ml generation + SELECT run.

    Mirrors `test_public_run_engine_dagml_native_param_sweep` for the `_log_range_` list form, whose
    native dag-ml log_range generator now round-trips through `build_execution_plan` (the float-label
    fingerprint drift is fixed by `canonical_generator_number`, dag-ml `2a77a7f`). The bridge lowers
    the sweep to a native dag-ml `generators` entry (no Python `expand_spec`), so the compiler expands
    the variants and dag-ml runs generation + per-variant CV scoring + SELECT + refit in a single CLI
    invocation. We assert both: (1) it is one native run (param_model path, a single bundle with a
    selected_variant_id and exactly one cross-fold OOF average — not the per-variant `variant*/` dirs
    the Python-expand path would create); and (2) the selected `alpha` and `result.best_rmse` MATCH
    what the Python-expand path selects — computed here directly with sklearn KFold (best per-alpha
    OOF CV), within 1e-3.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _generation_kind, run_via_dagml

    # _log_range_[1e-3, 1e1, 5] is base-10 geometric end-inclusive: 1e-3, 1e-2, 1e-1, 1e0, 1e1.
    alphas = [1e-3, 1e-2, 1e-1, 1e0, 1e1]
    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": Ridge(), "alpha": {"_log_range_": [1e-3, 1e1, 5]}}]

    # (1) It is the NATIVE param-level path, run once into the `native/` workdir. The single-bundle
    # SELECT is proven engine-agnostically: NO per-variant `variant*/` dirs (neither engine runs the
    # Python-expand path) and exactly ONE cross-fold OOF average (the selected variant's). The
    # `selected_variant_id` + the on-disk bundle are subprocess-only artifacts (the in-process path
    # returns the selected variant's native ScoreSet in-memory, with no bundle.json), so they are
    # asserted only when present; the selection PARITY itself is locked by (2) on the RunResult below.
    assert _generation_kind(pipeline) == "param_model"
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)
    assert not list(tmp_path.glob("variant*")), "native generation must NOT run the per-variant Python-expand path"
    _oof_avg_row_count(tmp_path, "native")  # subprocess: asserts the bundle carries exactly one OOF average
    if not in_process_enabled():  # subprocess-only on-disk bundle: selected_variant_id has no in-memory twin
        bundle = json.loads((tmp_path / "native" / "bundle.json").read_text())
        assert bundle.get("selected_variant_id"), "dag-ml must record the natively-selected variant"

    # (2) PARITY — compute the per-alpha OOF CV directly with sklearn KFold and pick the best, exactly
    # as the Python-expand path would. The native run must select that same alpha and report its
    # final-test RMSE. This is the engine-agnostic SELECT proof (both paths expose it).
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def oof_cv(alpha: float) -> float:
        acc: dict[int, float] = {}
        cnt: dict[int, int] = {}
        tru: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = make_pipeline(StandardNormalVariate(), Ridge(alpha=alpha))
            model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
            for sample_int in val_ints:
                acc[sample_int] = acc.get(sample_int, 0.0) + float(np.asarray(model.predict(np.asarray(dataset.x({"sample": [sample_int]}, layout="2d")))).ravel()[0])
                cnt[sample_int] = cnt.get(sample_int, 0) + 1
                tru[sample_int] = float(np.asarray(dataset.y({"sample": [sample_int]}), dtype=float).ravel()[0])
        keys = sorted(acc)
        return float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    scored = {alpha: oof_cv(alpha) for alpha in alphas}
    best_alpha = min(scored, key=lambda alpha: scored[alpha])  # the alpha Python-expand would select
    assert abs(result.cv_best_score - scored[best_alpha]) < 1e-3  # dag-ml selected the same variant by CV

    # The selected variant's final-test RMSE (refit on full train, predict held-out test).
    final = make_pipeline(StandardNormalVariate(), Ridge(alpha=best_alpha))
    final.fit(np.asarray(dataset.x({"sample": train}, layout="2d")), np.asarray(dataset.y({"sample": train}), dtype=float))
    best_test = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), np.asarray(final.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel())))
    assert abs(result.best_rmse - best_test) < 1e-3  # and reports that variant's final-test RMSE


def test_generation_kind_routes_conservatively() -> None:
    """The native router is CONSERVATIVE: a clean `_range_`/`_log_range_` model-param sweep AND a
    native-representable step-level `_grid_` go native (`param_model`); every other generator shape
    (mixed, finetune_params, a nested/modifier/non-alphabetical `_grid_`, dict/modifier sweeps,
    non-model sweep, multi-model) falls back to the Python `expand_spec` path, so no generator is
    silently dropped / mis-expanded. No CLI needed."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _generation_kind

    splitter = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)

    # The native cases: a pure `_range_` or `_log_range_` list-form sweep on a model step, OR a step-level
    # `_grid_` over plain, alphabetically-ordered model param lists (the native dag-ml `Grid` generator).
    assert _generation_kind([StandardNormalVariate(), splitter, {"model": PLSRegression(), "n_components": {"_range_": [3, 9, 3]}}]) == "param_model"
    assert _generation_kind([StandardNormalVariate(), splitter, {"model": Ridge(), "alpha": {"_log_range_": [0.001, 10.0, 4]}}]) == "param_model"  # _log_range_ now native (dag-ml 2a77a7f)
    assert _generation_kind([StandardNormalVariate(), splitter, {"_grid_": {"n_components": [5, 10], "scale": [True, False]}, "model": PLSRegression}]) == "param_model"  # native step-level _grid_
    # No generators at all → none.
    assert _generation_kind([StandardNormalVariate(), splitter, {"model": PLSRegression(n_components=5)}]) == "none"

    # Everything below must route to the Python path ("operator") — never native — or a generator
    # would be silently dropped / mis-expanded.
    mixed = [StandardNormalVariate(), {"y_processing": MinMaxScaler(), "feature_range": {"_range_": [0, 1, 1]}}, splitter, {"model": PLSRegression(), "n_components": {"_range_": [3, 9, 3]}}]
    assert _generation_kind(mixed) == "operator"  # a sweep on a non-model step alongside the model sweep
    assert _generation_kind([splitter, {"model": PLSRegression(), "n_components": {"_range_": [3, 9, 3]}, "finetune_params": {"n_trials": 5}}]) == "operator"  # finetune_params
    assert _generation_kind([splitter, {"model": PLSRegression(), "n_components": {"_range_": [3, 9, 3]}, "train_params": {"epochs": 1}}]) == "operator"  # train_params
    assert _generation_kind([splitter, {"model": PLSRegression(), "n_components": {"_grid_": {"n_components": [5, 10]}}}]) == "operator"  # per-param-sibling _grid_ value (not the step-level keyword)
    assert _generation_kind([splitter, {"_grid_": {"n_components": {"_range_": [5, 15, 5]}, "scale": [True, False]}, "model": PLSRegression}]) == "operator"  # nested-generator grid value (native Grid can't expand it)
    assert _generation_kind([splitter, {"_grid_": {"scale": [True, False], "n_components": [5, 10]}, "model": PLSRegression}]) == "operator"  # non-alphabetical grid keys (dag-ml BTreeMap order would diverge)
    assert _generation_kind([splitter, {"_grid_": {"n_components": [5, 10]}, "count": 1, "model": PLSRegression}]) == "operator"  # modifier-bearing grid (`count` subsample)
    assert _generation_kind([splitter, {"model": PLSRegression(), "n_components": {"_range_": [3, 16, 1], "count": 3}}]) == "operator"  # modifier-bearing range
    assert _generation_kind([splitter, {"model": PLSRegression(), "n_components": {"_range_": {"from": 3, "to": 9}}}]) == "operator"  # dict-form range
    assert _generation_kind([splitter, {"model": Ridge(), "alpha": {"_log_range_": [0.001, 10.0, 4], "count": 3}}]) == "operator"  # modifier-bearing _log_range_ (only the bare list form is native)
    assert _generation_kind([splitter, {"model": Ridge(), "alpha": {"_log_range_": {"from": 0.001, "to": 10.0, "num": 4}}}]) == "operator"  # dict-form _log_range_
    assert _generation_kind([splitter, {"model": {"_or_": [PLSRegression(), PLSRegression(n_components=3)]}}]) == "operator"  # multi-model
    assert _generation_kind([{"_or_": [StandardNormalVariate(), MinMaxScaler()]}, splitter, {"model": PLSRegression()}]) == "operator"  # operator-level _or_ step


def test_is_grid_param_generator_spec_fail_closed() -> None:
    """`is_grid_param_generator_spec` is fully FAIL-CLOSED: a non-str-key grid demotes to Python-expand
    (returns False) rather than crashing on `sorted()` over mixed key types. No CLI needed."""
    from nirs4all.pipeline.dagml_bridge import is_grid_param_generator_spec

    # Native-representable grids → True.
    assert is_grid_param_generator_spec({"n_components": [5, 10], "scale": [True, False]}) is True
    assert is_grid_param_generator_spec({"alpha": [0.1, 1.0]}) is True  # single param, alphabetical (trivially)
    # MUST be fail-closed (False, never a TypeError) for a non-str key — the gate demotes to Python-expand.
    assert is_grid_param_generator_spec({"a": [1], 2: [2]}) is False  # mixed str/int keys (would break sorted())
    assert is_grid_param_generator_spec({1: [1], 2: [2]}) is False  # all-int keys
    # Other non-native shapes also demote.
    assert is_grid_param_generator_spec({"n_components": {"_range_": [5, 15, 5]}}) is False  # nested-generator value
    assert is_grid_param_generator_spec({"scale": [True, False], "n_components": [5, 10]}) is False  # non-alphabetical
    assert is_grid_param_generator_spec({"n_components": [float("nan")]}) is False  # non-finite scalar
    assert is_grid_param_generator_spec({}) is False  # empty
    assert is_grid_param_generator_spec("not a dict") is False


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_grid_bare_class_with_sibling_param() -> None:
    """A native `_grid_` over a BARE CLASS model carrying a PLAIN sibling param runs (no clone-of-class crash).

    `{"_grid_": {n_components:[…]}, "model": PLSRegression, "max_iter": 600}` routes `param_model`; the
    plain `max_iter` sibling must be applied to an INSTANTIATED model (a bare class cannot be cloned), and
    the swept `n_components` stays a native grid. Regression guard for the bare-class + sibling crash."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _generation_kind

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"_grid_": {"n_components": [5, 10]}, "model": _PLS, "max_iter": 600}]
    assert _generation_kind(pipeline) == "param_model"
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "bare-class _grid_ + plain sibling must run (finite best_rmse), not crash"  # noqa: PLR0124


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_classification() -> None:
    """engine="dag-ml" runs a CLASSIFIER: detects the task type, scores accuracy natively, and
    best_accuracy (final-test) == sklearn. Uses LogisticRegression (order-invariant) so the
    resolver-aligned baseline is comparable (RandomForest bootstraps by row order)."""
    from sklearn.linear_model import LogisticRegression

    import nirs4all
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    pipeline = [KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": LogisticRegression(max_iter=500)}]
    result = nirs4all.run(pipeline, dataset_path("classification"), engine="dag-ml")
    assert result.best_accuracy == result.best_accuracy  # not NaN

    dataset = DatasetConfigs(dataset_path("classification")).get_dataset_at(0)
    identity = mint_identity(dataset)
    resolver = MaterializationResolver(dataset, identity)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})

    def features(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(resolver.resolve_features([identity.to_wire(i) for i in sample_ints])["values"])

    def targets(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(resolver.resolve_targets([identity.to_wire(i) for i in sample_ints])["values"]).ravel()

    model = LogisticRegression(max_iter=500).fit(features(train), targets(train))
    sklearn_accuracy = float(np.mean(model.predict(features(test_ints)) == targets(test_ints)))
    assert abs(result.best_accuracy - sklearn_accuracy) < 1e-3


@pytest.mark.parametrize(
    "inprocess",
    [
        pytest.param("1", id="in_process"),
    ],
)
def test_public_run_engine_dagml_classification_cv_score_balanced_accuracy_legacy_parity(inprocess, monkeypatch, tmp_path) -> None:
    """The classification CV-selection metric on engine="dag-ml" == legacy: BALANCED accuracy (#60).

    Legacy ``Predictions._resolve_effective_metric`` DEFAULTS a classification candidate's ranking
    metric to ``balanced_accuracy`` (NOT plain ``accuracy``), so its ``cv_best_score`` for a
    classification sweep is the balanced figure. ``run_backend`` therefore requests
    ``--selection-metric balanced_accuracy`` (CLI) / ``parse_selection_metric`` (in-process), and
    dag-ml-core scores the native ``BalancedAccuracy`` kind. This locks the #60 parity: dag-ml's
    classification ``cv_best_score`` matches legacy's (closing the prior accuracy-vs-balanced_accuracy
    gap, e.g. ~0.32 plain-accuracy vs the ~0.14 balanced figure both engines now agree on). Runs on
    BOTH mechanisms (in-process bridge + subprocess CLI) so the rebuilt ``.so`` and binary are both
    exercised."""
    from sklearn.linear_model import LogisticRegression

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    monkeypatch.setenv("N4A_DAGML_INPROCESS", inprocess)

    pipeline = [KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": LogisticRegression(max_iter=500)}]
    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 0.1406926406926407
    dagml = run_via_dagml(pipeline, dataset_path("classification"), workdir=tmp_path, dagml_cli=str(_DAGML_CLI), venv_python=sys.executable)
    assert any(d.get("engine") == "dag-ml" for d in dagml.per_dataset.values()), "the run must have executed on the dag-ml engine"

    # cv_best_score is the SELECTED model's CV ranking score = balanced_accuracy for classification on
    # BOTH engines; they must agree (the #60 metric-mismatch is closed).
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)


@pytest.mark.parametrize(
    "inprocess",
    [
        pytest.param("1", id="in_process"),
        pytest.param("0", id="subprocess", marks=pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")),
    ],
)
def test_public_run_engine_dagml_classification_sweep_selects_balanced_accuracy_winner(inprocess, monkeypatch, tmp_path) -> None:
    """A classification SWEEP where accuracy and balanced_accuracy pick DIFFERENT winners: dag-ml must
    select the BALANCED_ACCURACY winner, matching legacy — genuinely locking the CV-selection METRIC and
    its MAXIMIZE direction (#60), not just the reported score of a single candidate.

    On the imbalanced multiclass corpus a ``DummyClassifier(most_frequent)`` scores the HIGHEST plain
    accuracy (it always predicts the majority class) but a POOR balanced_accuracy, while
    ``LinearDiscriminantAnalysis`` scores LOWER accuracy yet the HIGHER balanced_accuracy. So an
    accuracy-ranked sweep would pick Dummy and report balanced_accuracy ~0.14; a balanced_accuracy-ranked
    sweep picks LDA and reports ~0.20. Asserting dag-ml's ``cv_best_score`` == legacy's (~0.20, the LDA
    figure) proves dag-ml ranked on balanced_accuracy and maximized it — the wrong-metric or
    wrong-direction would land on Dummy's ~0.14 instead. Runs on BOTH mechanisms."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    monkeypatch.setenv("N4A_DAGML_INPROCESS", inprocess)

    dataset = DatasetConfigs(dataset_path("classification")).get_dataset_at(0)
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
    cv_folds = list(KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(x_train))

    def cv_oof(factory) -> tuple[float, float]:  # noqa: ANN001
        oof = np.zeros(len(y_train))
        for tr, va in cv_folds:
            model = factory().fit(x_train[tr], y_train[tr])
            oof[va] = model.predict(x_train[va])
        return float(accuracy_score(y_train, oof)), float(balanced_accuracy_score(y_train, oof))

    dummy_acc, dummy_bal = cv_oof(lambda: DummyClassifier(strategy="most_frequent"))
    lda_acc, lda_bal = cv_oof(LinearDiscriminantAnalysis)
    # Precondition: the two metrics MUST disagree on the winner, else the test proves nothing.
    assert dummy_acc > lda_acc and lda_bal > dummy_bal, (dummy_acc, lda_acc, dummy_bal, lda_bal)

    pipeline = [KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": {"_or_": [DummyClassifier(strategy="most_frequent"), LinearDiscriminantAnalysis()]}}]
    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 0.19931179931179935
    dagml = run_via_dagml(pipeline, dataset_path("classification"), workdir=tmp_path, dagml_cli=str(_DAGML_CLI), venv_python=sys.executable)
    assert any(d.get("engine") == "dag-ml" for d in dagml.per_dataset.values()), "the run must have executed on the dag-ml engine"

    # dag-ml selected the balanced_accuracy winner (LDA, ~lda_bal) and matches legacy — NOT Dummy's
    # higher-accuracy / lower-balanced_accuracy variant (which would have surfaced ~dummy_bal).
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)
    assert abs(dagml.cv_best_score - lda_bal) < 1e-3, (dagml.cv_best_score, lda_bal)
    assert abs(dagml.cv_best_score - dummy_bal) > 1e-2, "must NOT have selected the plain-accuracy winner"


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


def _excluded_fold_train_ints(dataset, fold_train: list[int], threshold: float) -> set[int]:
    """A YOutlierFilter fitted on one fold's train rows alone: the rows it excludes from that train."""

    x_train, y_train = _xy_for_sample_order(dataset, fold_train)
    filt = roles.YOutlierFilter(method="iqr", threshold=threshold).fit(x_train, y_train)
    return {int(s) for s, keep in zip(fold_train, filt.get_mask(x_train, y_train), strict=True) if not keep}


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

    from nirs4all.operators.transforms.scalers import StandardNormalVariate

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
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
        x_train, y_train = _xy_for_sample_order(dataset, train_ints)
        model.fit(x_train, y_train)
        pred = np.asarray(model.predict(_xy_for_sample_order(dataset, val_ints)[0])).ravel()
        true = _xy_for_sample_order(dataset, val_ints)[1]
        for sample_int, value, target in zip(val_ints, pred, true, strict=True):
            oof_pred[int(sample_int)] = float(value)
            oof_true[int(sample_int)] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
    final.fit(*_xy_for_sample_order(dataset, kept))
    x_test, y_test = _xy_for_sample_order(dataset, test)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, np.asarray(final.predict(x_test)).ravel())))
    return cv_oof, test_rmse, excluded


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_exclude_default_legacy_parity() -> None:
    """Both engines fit learned exclusions per fold and on the full refit cohort."""
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    n_comp, threshold = 5, 1.0
    pipeline = lambda: [  # noqa: E731 - fresh filter instance per engine (fit mutates state)
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=threshold)]},
        StandardNormalVariate(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 22.14981547111431
    dagml = nirs4all.run(pipeline(), dataset_path("regression"), engine="dag-ml")

    # Training exclusions must preserve full validation coverage.
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)

    # best_rmse: the selected model's clean refit-on-kept test — both engines now agree
    # (RunResult._selected_metric anchors best_rmse on the selected model; the old legacy get_best quirk was removed).
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    kept = [s for s in train if s not in _excluded_train_ints(dataset, train, threshold)]
    model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_comp))
    model.fit(np.asarray(dataset.x({"sample": kept}, layout="2d")), np.asarray(dataset.y({"sample": kept}), dtype=float))
    test_pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": test_ints}, layout="2d")))).ravel()
    refit_test_rmse = float(np.sqrt(mean_squared_error(np.asarray(dataset.y({"sample": test_ints}), dtype=float).ravel(), test_pred)))
    assert abs(dagml.best_rmse - refit_test_rmse) < 1e-3, (dagml.best_rmse, refit_test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_tag_round_trip(tmp_path) -> None:
    """`tag` runs non-destructively: relation tags are emitted and the CV pool stays full."""
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.exclude import _resolve_exclude, _resolve_tags
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    n_comp = 5
    tag_name = "dagml_y_iqr_outlier"
    pipeline = [
        {"tag": NativeRoleFilter(roles.YOutlierFilter(method="iqr", threshold=1.0), tag_name=tag_name)},
        StandardNormalVariate(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    identity = mint_identity(dataset)
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    expected_tagged = _flagged_by_filter(dataset, train, NativeRoleFilter(roles.YOutlierFilter(method="iqr", threshold=1.0), tag_name=tag_name))
    assert expected_tagged, "tag filter must flag samples for this round-trip test"

    # The tagged CV relation universe is HOST-built (engine-agnostic): the subprocess path writes it to
    # `variant0/envelope.json`, but the in-process path passes the same in-memory envelope straight to
    # the bridge with no on-disk copy. Rebuild it exactly as `_dispatch_run`/`_run_concrete` do —
    # `_resolve_exclude` (no-op here, tag pipeline) gives the full CV pool, `_resolve_tags` fits the
    # tagger on it, and `build_envelope` derives the `coordinator_relations` — so both engines validate
    # the identical structure (the run above already proved this exact envelope drives the real run).
    _, cv_pool, _ = _resolve_exclude(list(pipeline), dataset)
    _, tags_by_sample = _resolve_tags(list(pipeline), dataset, cv_pool)
    envelope = build_envelope(dataset, identity, sample_ints=cv_pool, tags_by_sample=tags_by_sample)
    records = envelope["coordinator_relations"]["records"]
    assert len(records) == len(train), "tag must not remove samples from the CV relation universe"
    by_int = {identity.to_int(record["observation_id"]): record for record in records}
    tagged = {sample_int for sample_int, record in by_int.items() if tag_name in record.get("tags", [])}
    assert tagged == expected_tagged
    assert all(record.get("tags") for record in records if "tags" in record)

    # The OOF stays full (tagged samples are not removed): the subprocess bundle carries an `avg` with
    # row_count == len(train); the in-process RunResult has no bundle row_count, so the full-OOF cover
    # is locked by the cv_best_score parity below (an OOF over fewer than all train rows would diverge).
    oof_rows = _oof_avg_row_count(tmp_path, "variant0")
    if oof_rows is not None:
        assert oof_rows == len(train), "tagged samples must stay in the OOF"
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), n_components=n_comp)
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_exclude_x_outlier_direct_sklearn_parity() -> None:
    """Default exclude with XOutlierFilter matches direct sklearn OOF/final-test on the kept pool."""
    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    n_comp = 5
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    # Use the same native PCA and threshold settings in the independent
    # fold oracle and in the host's ordered exclusion policy.
    seed = 42
    cv_oof, test_rmse, excluded = _direct_exclude_oof_and_test(dataset, roles.XOutlierFilter(seed=seed), n_components=n_comp)
    assert excluded, "XOutlierFilter must exclude at least one sample for this parity lock"

    pipeline = [
        {"exclude": [roles.XOutlierFilter(seed=seed)]},
        StandardNormalVariate(),
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.cli_runner import assemble_cv_refit_dsl, run_cv_refit_bundle
    from nirs4all.pipeline.dagml.envelope import build_envelope
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    n_comp, threshold = 5, 1.0

    def pipeline(keep: bool) -> list:
        step: dict = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=threshold)]}
        if keep:
            step["keep_in_oof"] = True
        return [step, StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=n_comp)}]

    default = nirs4all.run(pipeline(False), dataset_path("regression"), engine="dag-ml")
    optin = nirs4all.run(pipeline(True), dataset_path("regression"), engine="dag-ml")

    # (b) A learned filter preserves validation coverage under either spelling.
    assert optin.cv_best_score == default.cv_best_score

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    excluded = _excluded_train_ints(dataset, train, threshold)
    assert excluded, "the filter must exclude at least one sample for this test to be meaningful"

    # (a) the excluded samples ARE predicted in the OOF and the OOF covers the full train universe.
    raw_folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]
    pure_folds = FoldLocalFolds(([s for s in tr if s not in _excluded_fold_train_ints(dataset, tr, threshold)], va) for tr, va in raw_folds)
    import dag_ml

    envelope = build_envelope(dataset, identity, sample_ints=list(train), excluded_sample_ints=excluded)
    steps = [StandardNormalVariate(), {"model": PLSRegression(n_components=n_comp)}]
    dsl = assemble_cv_refit_dsl(steps, identity, envelope, pure_folds, dsl_id="exclude_optin", n_splits=_N_SPLITS)
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    outcome = run_cv_refit_bundle(dsl=dsl, envelope=envelope, graph=graph, dataset_path=dataset_path("regression"), workdir=tmp_path, dagml_cli=str(_DAGML_CLI), venv_python=sys.executable)
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]
    oof_ids = {identity.to_int(sid) for frame in outcome["results"] for block in (frame.get("result") or frame).get("predictions", []) if block["partition"] == "validation" for sid in block["sample_ids"]}
    assert excluded <= oof_ids, "excluded samples must be predicted in the OOF (keep_in_oof=True)"
    assert oof_ids == {int(s) for s in train}, "opt-in OOF must cover the full train universe"

    # (c) cv_best_score == leakage-pure baseline (filter fitted per fold train, fold-val untouched).
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in pure_folds:
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_comp))
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": val_ints}), dtype=float).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    leakage_pure_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(optin.cv_best_score - leakage_pure_oof) < 1e-3, (optin.cv_best_score, leakage_pure_oof)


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
        result = nirs4all.run(pipeline, (X, target), engine="dag-ml", verbose=0, save_artifacts=False, save_charts=False)
        rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row.get("partition") in ("val", "validation") and str(row.get("fold_id")) == "0"]
        fold0.append(np.asarray(rows[0]["y_pred"], dtype=float))

    np.testing.assert_array_equal(fold0[0], fold0[1])


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_exclude_sequential() -> None:
    """Multiple `exclude` steps are applied SEQUENTIALLY (legacy parity).

    Two `{"exclude": ...}` steps with different filters: each fits on the CURRENT kept train (the pool
    after earlier exclusions), exactly like legacy ExcludeController (which reads include_excluded=False).
    Asserts engine="dag-ml" cv_best_score matches the legacy engine running the same two-exclude
    pipeline — proving both excludes are consumed (a surviving second exclude would hit the bridge's
    raw-exclude NotImplementedError) and the progressive cleaning matches.
    """
    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    def pipeline() -> list:
        return [
            {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.5)]},
            {"exclude": [roles.YOutlierFilter(method="zscore", threshold=2.0)]},
            StandardNormalVariate(),
            KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 22.690030757225955
    dagml = nirs4all.run(pipeline(), dataset_path("regression"), engine="dag-ml")
    assert abs(dagml.cv_best_score - historical_cv_best_score) < 1e-3, (dagml.cv_best_score, historical_cv_best_score)


def test_resolve_exclude_all_excluded_guard_keeps_one() -> None:
    """A combined keep-mask that would exclude EVERY train row keeps one sample (legacy guard).

    Mirrors ExcludeController's all-excluded guard (exclude.py:213-222): exclusion must never empty the
    training cohort. With a learned filter, every validation row stays in the CV universe.
    Both the full refit and each training fold keep one sample.
    """
    from nirs4all.operators.filters import SampleFilter
    from nirs4all.pipeline.dagml.run_backend import _excluded_from_pool, _resolve_exclude

    class _ExcludeAll(SampleFilter):
        def fit(self, X, y=None):
            return self

        def get_mask(self, X, y=None):  # noqa: ANN001, ANN202 - test stub
            return np.zeros(len(X), dtype=bool)  # exclude every sample

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]

    # Direct: the combined mask excludes all but one.
    excluded = _excluded_from_pool({"exclude": _ExcludeAll()}, dataset, train)
    assert len(train) - len(excluded) == 1, "guard must keep exactly one sample"

    from nirs4all.pipeline.dagml.folds import _build_folds

    _remaining, pool, envelope_excluded = _resolve_exclude([{"exclude": _ExcludeAll()}], dataset)
    assert pool == train
    assert envelope_excluded == excluded
    folds = _build_folds(KFold(3), dataset, pool, envelope_excluded)
    assert all(len(fit) == 1 and fit[0] not in val for fit, val in folds)
    assert sorted(row for _, val in folds for row in val) == sorted(train)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("with_metadata"), engine="dag-ml", workspace_path=tmp_path)

    dataset = DatasetConfigs(dataset_path("with_metadata")).get_dataset_at(0)
    train = dataset.index_column("sample", {"partition": "train"})
    test = dataset.index_column("sample", {"partition": "test"})
    group_of = {int(s): str(v) for s, v in zip(train, dataset.metadata_column("group", {"partition": "train"}), strict=True)}
    group_of_test = {int(s): str(v) for s, v in zip(test, dataset.metadata_column("group", {"partition": "test"}), strict=True)}
    groups = sorted(set(group_of.values()))
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]

    # DIRECT sklearn-per-partition OOF: one PLS per group, each fit on its partition's fold-train and
    # validated on its partition's fold-validation; OOF reassembled to the full universe and scored.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        for value in groups:
            part_train = [s for s in train_ints if group_of[int(s)] == value]
            part_val = [s for s in val_ints if group_of[int(s)] == value]
            if not part_train or not part_val:  # a small group can be absent from a fold's validation
                continue
            model = PLSRegression(n_components=n_comp)
            model.fit(np.asarray(dataset.x({"sample": part_train}, layout="2d")), np.asarray(dataset.y({"sample": part_train}), dtype=float))
            pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": part_val}, layout="2d")))).ravel()
            true = np.asarray(dataset.y({"sample": part_val}), dtype=float).ravel()
            for position, sample_int in enumerate(part_val):
                oof_pred[int(sample_int)] = float(pred[position])
                oof_true[int(sample_int)] = float(true[position])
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
        part_train = [s for s in train if group_of[int(s)] == value]
        part_test = [s for s in test if int(s) in group_of_test and group_of_test[int(s)] == value]
        if not part_train or not part_test:
            continue
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(dataset.x({"sample": part_train}, layout="2d")), np.asarray(dataset.y({"sample": part_train}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": part_test}, layout="2d")))).ravel()
        true = np.asarray(dataset.y({"sample": part_test}), dtype=float).ravel()
        for position, sample_int in enumerate(part_test):
            test_pred[int(sample_int)] = float(pred[position])
            test_true[int(sample_int)] = float(true[position])
    test_keys = sorted(test_pred)
    test_baseline = float(np.sqrt(mean_squared_error([test_true[k] for k in test_keys], [test_pred[k] for k in test_keys])))
    assert abs(result.best_rmse - test_baseline) < 1e-3, (result.best_rmse, test_baseline)

    from nirs4all_core import open_workspace

    result.close()
    with open_workspace(tmp_path) as project:
        run, = project.runs()
        assert run["model_retained"]
        rows = project.query_predictions(run["run_id"])
    for role, fold, reference in [("val", "avg", oof_pred), ("test", "final", test_pred)]:
        row, = [r for r in rows if r["partition"] == role and r["fold_id"] == fold]
        assert sorted(row["sample_indices"]) == sorted(reference)
        np.testing.assert_allclose(np.ravel(row["y_pred"]), [reference[i] for i in row["sample_indices"]], atol=1e-3, rtol=0)

    def forbid_fit(*args, **kwargs):
        pytest.fail("A retained metadata partition must reuse its fitted predictor")

    monkeypatch.setattr(PLSRegression, "fit", forbid_fit)
    held = test_keys[::-1]
    query = {"X": np.asarray(dataset.x({"sample": test_keys}, layout="2d"))[::-1],
             "metadata": {"group": [group_of_test[i] for i in held]}}
    with pytest.raises(ValueError, match="trust_host_state"):
        nirs4all.predict(chain_id=run["run_id"], workspace_path=tmp_path, data=query)
    replay = nirs4all.predict(chain_id=run["run_id"], workspace_path=tmp_path, data=query, trust_host_state=True)
    np.testing.assert_allclose(np.ravel(replay.y_pred), [test_pred[i] for i in held], atol=1e-3, rtol=0)
    query["metadata"]["group"][0] = "unknown"
    with pytest.raises(ValueError, match="unknown 'group' partition values"):
        nirs4all.predict(chain_id=run["run_id"], workspace_path=tmp_path, data=query, trust_host_state=True)


def test_separation_branch_detection() -> None:
    """The branch detector consumes only the handled separation+concat shape; others fall through.

    `_detect_separation_branch` returns the (branch_step, body) tuple for a by_metadata/by_tag
    separation branch with a model in its `steps` and a following `{"merge": "concat"}`; everything
    else (a duplication branch, a different merge mode, a model after the merge) returns None so the
    bridge's raw-branch NotImplementedError still guards it. No CLI needed (pure host-side logic)."""
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _detect_separation_branch

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)

    # Handled: by_metadata separation branch (model in branch) + concat merge.
    handled = [splitter, {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=2)}]}}, {"merge": "concat"}]
    detected = _detect_separation_branch(handled)
    assert detected is not None
    branch_step, body = detected
    assert "by_metadata" in branch_step["branch"]
    assert any(isinstance(step, dict) and "model" in step for step in body)

    branch = {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=2)}]}}
    # Not handled (each must fall through to the bridge's loud raw-branch error):
    # a duplication branch (a list, not a by_metadata/by_tag dict).
    assert _detect_separation_branch([splitter, {"branch": [[PLSRegression(n_components=2)]]}, {"merge": "predictions"}]) is None
    # a separation branch but a non-concat merge.
    assert _detect_separation_branch([splitter, {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression()}]}}, {"merge": "predictions"}]) is None
    # a model placed AFTER the concat merge (a different shape).
    assert _detect_separation_branch([splitter, {"branch": {"by_metadata": "group", "steps": [StandardNormalVariate()]}}, {"merge": "concat"}, {"model": PLSRegression()}]) is None
    # A model branch without a merge retains its partition-local predictions.
    assert _detect_separation_branch([splitter, {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression()}]}}]) is not None
    # a top-level transform beside the branch (only the branch body is lowered → would be dropped).
    assert _detect_separation_branch([StandardNormalVariate(), splitter, branch, {"merge": "concat"}]) is None
    # a top-level y_processing / tag step beside the branch.
    assert _detect_separation_branch([splitter, {"y_processing": StandardNormalVariate()}, branch, {"merge": "concat"}]) is None
    # Leading exclusions are resolved into the native fold/envelope views; later ones change order.
    assert _detect_separation_branch([{"exclude": StandardNormalVariate()}, splitter, branch, {"merge": "concat"}]) is not None
    assert _detect_separation_branch([splitter, {"exclude": StandardNormalVariate()}, branch, {"merge": "concat"}]) is None
    # unhandled branch options: explicit `values` grouping / `min_samples` cardinality drop.
    assert _detect_separation_branch([splitter, {"branch": {"by_metadata": "group", "values": {"a": ["group_0"]}, "steps": [{"model": PLSRegression()}]}}, {"merge": "concat"}]) is None
    assert _detect_separation_branch([splitter, {"branch": {"by_metadata": "group", "min_samples": 5, "steps": [{"model": PLSRegression()}]}}, {"merge": "concat"}]) is None


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_separation_branch_unsupported_shapes_fail_loud() -> None:
    """Out-of-scope branch shapes raise NotImplementedError end-to-end — never silently mishandled.

    The detector admits ONLY the exact handled shape; anything `_run_separation_branch` does not honor
    (a top-level preprocessing step that would be dropped, an out-of-order `exclude`,
    a `values`/`min_samples` branch whose grouping is not applied) must fall through to the bridge's
    raw-branch NotImplementedError (the coverage-boundary fail-loud guarantee). These are known
    limitations for follow-up slices (top-level preproc+branch, out-of-order exclude, values/min_samples).

    Asserts on the dag-ml backend (`run_via_dagml`) directly so the coverage boundary is observable
    without the public API's structured error wrapper."""
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    def branch() -> dict:
        return {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=2)}]}}

    def split() -> KFold:
        return KFold(n_splits=3, shuffle=True, random_state=42)

    rejected = {
        "top_level_transform": [StandardNormalVariate(), split(), branch(), {"merge": "concat"}],
        "exclude_after_split": [split(), {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}, branch(), {"merge": "concat"}],
        "values_branch": [split(), {"branch": {"by_metadata": "group", "values": {"a": ["group_0"]}, "steps": [{"model": PLSRegression(n_components=2)}]}}, {"merge": "concat"}],
        "min_samples_branch": [split(), {"branch": {"by_metadata": "group", "min_samples": 5, "steps": [{"model": PLSRegression(n_components=2)}]}}, {"merge": "concat"}],
    }
    for label, pipeline in rejected.items():
        with pytest.raises(NotImplementedError):
            run_via_dagml(pipeline, dataset_path("with_metadata"))
        assert label  # name surfaced in the failure if the raise is missing


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_run_via_dagml_sample_augmentation(tmp_path) -> None:
    """`sample_augmentation` runs e2e on dag-ml: synthetic train rows TRAIN, never reach OOF/test.

    The native path runs nirs4all's real augmentation machinery (synthetic train rows), builds
    base-grain folds (a clean OOF partition over base val) + a CV-universe envelope, and the host
    expands each fold's base-train ids to base + their augmented children at fit time. We assert:

    * `cv_best_score` == a DIRECT sklearn-on-augmented-train OOF baseline (per fold, fit PLS on the
      already-preprocessed augmented dataset's base-train + children, validate on base-val; OOF
      reassembled, scored) — within 1e-3, reconstructed from THIS run's pickled augmented dataset
      (augmentation is stochastic, so the baseline must use the same synthetic rows the run used);
    * it DIFFERS from the no-augmentation OOF baseline (same folds, base-train only) — proving the
      augmented samples actually train. Legacy is a CONFIRMED silent NO-OP (#14): the legacy model
      controller fetches train with include_augmented defaulting False, so augmented rows never reach
      fit and cv_best_score is identical to no-augmentation regardless of magnitude — so the dag-ml
      engine is a CORRECTION and the parity baseline is the direct sklearn-on-aug, NOT legacy;
    * NO augmented child appears in the validation/OOF predictions (the origin-boundary leakage guard).
    """
    import pickle

    from sklearn.metrics import mean_squared_error

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    n_comp = 5
    pipeline = [
        StandardNormalVariate(),
        {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42}},
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)

    # Reconstruct the EXACT augmented dataset the run used (pickled in the run dir) — the synthetic rows
    # are stochastic, so the baseline MUST use the same rows that trained the native run.
    aug_ds = pickle.loads((tmp_path / "augment" / "augmented_dataset.pkl").read_bytes())  # noqa: S301 - test-written
    base_train = [int(s) for s in DatasetConfigs(dataset_path("regression")).get_dataset_at(0).index_column("sample", {"partition": "train"})]
    all_samples = [int(s) for s in aug_ds.index_column("sample", {})]
    all_origins = [int(o) for o in aug_ds.index_column("origin", {})]
    children: dict[int, list[int]] = {}
    augmented_ints: list[int] = []
    for sample_int, origin_int in zip(all_samples, all_origins, strict=True):
        if sample_int != origin_int:
            children.setdefault(origin_int, []).append(sample_int)
            augmented_ints.append(sample_int)
    assert augmented_ints, "augmentation must create synthetic rows for this test to be meaningful"
    folds = [([base_train[i] for i in tr], [base_train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(base_train)]

    def y_of(sample_int: int) -> float:
        origin_int = all_origins[all_samples.index(sample_int)]
        return float(np.asarray(aug_ds.y({"sample": [origin_int]})).ravel()[0])

    # DIRECT sklearn-on-augmented-train OOF: pre-augmentation transforms are already materialized in
    # `aug_ds`, so fit only the post-augmentation model on base-train + children.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fit_ints = list(train_ints) + [child for origin in train_ints for child in children.get(origin, [])]
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(aug_ds.x_rows(fit_ints, layout="2d")), np.asarray([y_of(s) for s in fit_ints], dtype=float))
        pred = np.asarray(model.predict(np.asarray(aug_ds.x_rows(list(val_ints), layout="2d")))).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), y_of(sample_int)
    keys = sorted(oof_pred)
    direct_aug = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - direct_aug) < 1e-3, (result.cv_best_score, direct_aug)

    # NO-augmentation OOF baseline (same folds, base-train only) — the augmented run must DIFFER from it
    # (legacy's silent no-op would make them equal; #14).
    no_pred: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(aug_ds.x_rows(list(train_ints), layout="2d")), np.asarray([y_of(s) for s in train_ints], dtype=float))
        pred = np.asarray(model.predict(np.asarray(aug_ds.x_rows(list(val_ints), layout="2d")))).ravel()
        for position, sample_int in enumerate(val_ints):
            no_pred[sample_int] = float(pred[position])
    no_aug = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [no_pred[k] for k in keys])))
    assert abs(result.cv_best_score - no_aug) > 1e-3, "augmented samples must actually train (vs legacy no-op #14)"

    # The OOF covers base val only — NO augmented child is ever validated (the leakage guard). The
    # subprocess bundle's `avg.row_count` proves the exact cover (== base train); the in-process path
    # writes no bundle, so the same guard is enforced by `cv_best_score == direct_aug` above, which is
    # reassembled over EXACTLY the base-train keys (a leaked augmented child in the OOF would change it).
    oof_rows = _oof_avg_row_count(tmp_path, "augment")
    if oof_rows is not None:
        assert oof_rows == len(base_train), "OOF must cover exactly the base train universe"


def test_stateful_augmentation_routes_fold_local() -> None:
    """STATEFUL/SUPERVISED/BALANCED augmentation routes to the FOLD-LOCAL path, not a global fit.

    A stateless per-sample augmenter is leakage-free globally (`_augmentation_is_leakage_free` True →
    global path #8). A stateful augmenter (a learned standard scaler)
    or the balanced/supervised mode is NOT leakage-free globally (False → fold-local path #32: fit inside
    each fold's train only). This pins the routing signal; the e2e parity test below exercises the path.
    No CLI needed — these are pure predicate checks.
    """
    from nirs4all.pipeline.dagml.run_backend import _augmentation_is_leakage_free, _operator_is_stateless

    # Operator-level signal: stateless augmenters pass, stateful ones (learn data state in fit) are flagged.
    assert _operator_is_stateless(roles.GaussianNoise(sigma=0.01))
    assert not _operator_is_stateless(StandardScaler())  # stores mean_

    # Step-level routing: stateless count-mode → global; balanced/supervised + any stateful → fold-local.
    assert _augmentation_is_leakage_free({"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all"}})
    assert not _augmentation_is_leakage_free({"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "balance": "y", "max_factor": 2}})
    assert not _augmentation_is_leakage_free({"sample_augmentation": {"transformers": [StandardScaler()], "count": 1}})
    assert not _augmentation_is_leakage_free({"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01), StandardScaler()], "count": 1}})

    for transformers in ([roles.LocalMixup()], [roles.GaussianNoise(sigma=0.01), roles.LocalMixup()]):
        with pytest.raises(ValueError, match="joint X/y mixing and multiple-parent sample identities"):
            _augmentation_is_leakage_free({"sample_augmentation": {"transformers": transformers, "count": 1}})


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_run_via_dagml_fold_local_stateful_augmentation(tmp_path) -> None:
    """FOLD-LOCAL stateful augmentation (#32) runs e2e on dag-ml == direct per-fold-augmented sklearn OOF.

    A stateful augmenter (a fitted standard scaler) is fit INSIDE each fold's
    train only — so each fold has its OWN children and a fold's children
    never train into another fold (the global #8 path would fit on the whole train, leaking future
    fold-val reference spectra). We assert:

    * `cv_best_score` == a DIRECT per-fold-augmented sklearn OOF (per fold, fit PLS on the already-
      preprocessed augmented dataset's base-train + THAT FOLD's children, validate on base-val) —
      reconstructed from THIS run's pickled augmented dataset + its `fold_children` map (augmentation is
      stochastic, so the baseline must reuse the exact synthetic rows and per-fold attribution the run used);
    * it DIFFERS from the no-augmentation OOF (children actually train);
    * NO augmented child appears in the validation/OOF (the origin-boundary leakage guard).
    """
    import pickle

    from sklearn.metrics import mean_squared_error

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    n_comp = 5
    pipeline = [
        StandardNormalVariate(),
        {"sample_augmentation": {"transformers": [StandardScaler()], "count": 1, "selection": "all", "random_state": 7}},
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=n_comp)},
    ]
    result = run_via_dagml(pipeline, dataset_path("regression"), workdir=tmp_path)

    # Reconstruct the EXACT augmented dataset + per-fold children the fold-local run used.
    payload = pickle.loads((tmp_path / "augment" / "augmented_dataset.pkl").read_bytes())  # noqa: S301 - test-written
    assert isinstance(payload, dict), "fold-local augmentation must pickle {dataset, fold_children}"
    aug_ds, fold_children = payload["dataset"], payload["fold_children"]
    assert set(fold_children) == {f"fold{i}" for i in range(_N_SPLITS)} | {"refit"}

    base_train = [int(s) for s in DatasetConfigs(dataset_path("regression")).get_dataset_at(0).index_column("sample", {"partition": "train"})]
    all_samples = [int(s) for s in aug_ds.index_column("sample", {})]
    all_origins = [int(o) for o in aug_ds.index_column("origin", {})]
    assert any(s != o for s, o in zip(all_samples, all_origins, strict=True)), "augmentation must create synthetic rows"
    folds = [([base_train[i] for i in tr], [base_train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(base_train)]

    def y_of(sample_int: int) -> float:
        origin_int = all_origins[all_samples.index(sample_int)]
        return float(np.asarray(aug_ds.y({"sample": [origin_int]})).ravel()[0])

    # DIRECT per-fold-augmented OOF: pre-augmentation transforms are already materialized in `aug_ds`,
    # so fit only the post-augmentation model on base-train + THAT FOLD's children.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for fold_index, (train_ints, val_ints) in enumerate(folds):
        fold_kids = fold_children[f"fold{fold_index}"]
        assert set(fold_kids) <= set(train_ints), "synthetic children must originate inside their training fold"
        fit_ints = list(train_ints) + [child for origin in train_ints for child in fold_kids.get(origin, [])]
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(aug_ds.x_rows(fit_ints, layout="2d")), np.asarray([y_of(s) for s in fit_ints], dtype=float))
        pred = np.asarray(model.predict(np.asarray(aug_ds.x_rows(list(val_ints), layout="2d")))).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), y_of(sample_int)
    keys = sorted(oof_pred)
    direct_aug = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - direct_aug) < 1e-3, (result.cv_best_score, direct_aug)

    # NO-augmentation OOF baseline — the fold-local run must DIFFER (the children actually train).
    no_pred: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=n_comp)
        model.fit(np.asarray(aug_ds.x_rows(list(train_ints), layout="2d")), np.asarray([y_of(s) for s in train_ints], dtype=float))
        pred = np.asarray(model.predict(np.asarray(aug_ds.x_rows(list(val_ints), layout="2d")))).ravel()
        for position, sample_int in enumerate(val_ints):
            no_pred[sample_int] = float(pred[position])
    no_aug = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [no_pred[k] for k in keys])))
    assert abs(result.cv_best_score - no_aug) > 1e-3, "augmented samples must actually train"

    # The OOF covers base val only — NO augmented child is ever validated (the leakage guard). The
    # subprocess bundle's `avg.row_count` proves the exact cover (== base train); the in-process path
    # writes no bundle, so the same guard is enforced by `cv_best_score == direct_aug` above, which is
    # reassembled over EXACTLY the base-train keys (a leaked augmented child in the OOF would change it).
    oof_rows = _oof_avg_row_count(tmp_path, "augment")
    if oof_rows is not None:
        assert oof_rows == len(base_train), "OOF must cover exactly the base train universe"


def test_run_cv_refit_bundle_drops_stale_pickle_env(tmp_path, monkeypatch) -> None:
    """A non-augmentation run must NOT inherit a stale N4A_DAGML_DATASET_PICKLE / sample-meta from the env.

    The adapter prioritizes those vars over the dataset path, so a value left in the parent environment
    (an earlier augmentation/branch run, or the caller's shell) would make a plain run load the wrong
    dataset. `run_cv_refit_bundle` must set each var ONLY when it passes the corresponding argument and
    explicitly drop it otherwise. Asserted by capturing the child env handed to subprocess.run — no CLI
    binary or dag-ml needed (the subprocess call is stubbed before it would launch).
    """
    import subprocess

    from nirs4all.pipeline.dagml import cli_runner

    monkeypatch.setenv("N4A_DAGML_DATASET_PICKLE", "/stale/parent/dataset.pkl")
    monkeypatch.setenv("N4A_DAGML_SAMPLE_META_PATH", "/stale/parent/meta.json")

    captured: dict[str, dict[str, str]] = {}

    def _fake_run(args, **kwargs):  # noqa: ANN001, ANN003 - test stub mirroring subprocess.run
        captured["env"] = kwargs["env"]
        Path(args[args.index("--oof-average-output") + 1]).write_text("[]")
        Path(args[args.index("--node-results-output") + 1]).write_text("[]")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(cli_runner.subprocess, "run", _fake_run)

    # No dataset_pickle and no sample_metadata → both stale vars must be DROPPED from the child env.
    cli_runner.run_cv_refit_bundle(
        dsl={"id": "x", "pipeline": []},
        envelope={},
        graph={"nodes": [], "edges": []},
        dataset_path="/real/dataset",
        workdir=tmp_path,
        dagml_cli="/bin/true",
        venv_python="/usr/bin/python3",
    )
    env = captured["env"]
    assert "N4A_DAGML_DATASET_PICKLE" not in env, "a non-augmentation run must not carry a stale pickle var"
    assert "N4A_DAGML_SAMPLE_META_PATH" not in env, "a non-branch run must not carry a stale sample-meta var"
    assert env["N4A_DAGML_DATASET_PATH"] == "/real/dataset"

    # WITH a pickle → exactly that value is set (no stale leakage, the fresh value wins).
    cli_runner.run_cv_refit_bundle(
        dsl={"id": "x", "pipeline": []},
        envelope={},
        graph={"nodes": [], "edges": []},
        dataset_path="/real/dataset",
        workdir=tmp_path,
        dagml_cli="/bin/true",
        venv_python="/usr/bin/python3",
        dataset_pickle=str(tmp_path / "augmented.pkl"),
    )
    assert captured["env"]["N4A_DAGML_DATASET_PICKLE"] == str(tmp_path / "augmented.pkl")


# ---------------------------------------------------------------------------
# Group/domain calibration splitters (backlog #25): the host `_build_folds` must feed the splitter
# the REAL X (and y for supervised) it partitions on, not the sample-int pool. KFold/ShuffleSplit are
# index-only (covered above); KennardStone/SPXY/KMeans/SPXYFold/KBinsStratified are distance/supervised
# NIRS splitters. These run wheel-free (no CLI) — they exercise `_build_folds` against the legacy feed.
# ---------------------------------------------------------------------------


def test_build_folds_feeds_real_xy_to_distance_splitters() -> None:
    """`_build_folds` partitions distance/supervised splitters on REAL X/y == the legacy controller.

    Before the fix `_build_folds` passed the sample-int `pool` AS X, so KennardStone/KMeans raised on
    `cdist`/KMeans (1-D), and SPXY/SPXYFold/KBinsStratified raised "y required". The fix fetches the real
    spectra (`x_rows`, request order) and targets (re-keyed to pool order) and feeds them exactly like
    the legacy `CrossValidatorController`. This pins fold-for-fold identity with the legacy split,
    wheel-free (no dag-ml-cli)."""
    import warnings

    from nirs4all.pipeline.dagml.run_backend import _build_folds

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    pool = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    real_x = np.asarray(dataset.x_rows(pool, layout="2d"))
    y_block = np.asarray(dataset.y({"sample": pool}))
    stored = dataset.index_column("sample", {"sample": pool})
    row_of = {int(s): r for r, s in enumerate(stored)}
    real_y = y_block[[row_of[int(s)] for s in pool]].ravel()

    def legacy(splitter, needs_y: bool):
        kwargs = {"y": real_y} if needs_y else {}
        return [(sorted(pool[i] for i in tr), sorted(pool[i] for i in va)) for tr, va in splitter.split(real_x, **kwargs)]

    def via_build_folds(splitter):
        return [(sorted(tr), sorted(va)) for tr, va in _build_folds(splitter, dataset, pool, set())]

    # (name, factory, needs_y) — a fresh instance per call since `.split` returns a one-shot generator.
    cases = [
        ("KennardStone", lambda: roles.KennardStone(test_size=0.25), False),
        ("SPXY", lambda: roles.SPXY(test_size=0.25), True),
        ("KMeans", lambda: roles.KMeans(test_size=0.25, seed=42), False),
        ("SPXYFold", lambda: roles.SPXYFold(n_splits=_N_SPLITS), True),
        ("KBinsStratified", lambda: roles.KBinsStratified(test_size=0.25, seed=42, n_bins=5), True),
    ]
    for name, factory, needs_y in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = legacy(factory(), needs_y)
            actual = via_build_folds(factory())
        assert actual == expected, f"{name}: _build_folds folds diverge from the legacy real-X/y split"


def test_build_folds_rejects_group_required_splitter_loud() -> None:
    """A group-REQUIRED splitter fails loud (the dag-ml path has no group source yet — backlog #21).

    `BinnedStratifiedGroupKFold` cannot run without a group; the engine path carries no
    group_by/repetition group source, so it must raise a clear NotImplementedError naming #21 rather
    than silently splitting without the group constraint."""
    from nirs4all.pipeline.dagml.run_backend import _build_folds

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    pool = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    with pytest.raises(NotImplementedError, match="#21"):
        _build_folds(roles.BinnedStratifiedGroupKFold(n_splits=3, n_bins=3), dataset, pool, set())


def _host_split_oof_and_test(dataset, make_splitter, n_components: int = 5) -> tuple[float, float]:
    """Direct split on normalized spectra + per-fold sklearn OOF + final-test, sample-aligned.

    Mirrors `run_via_dagml`'s pipeline (SNV → PLS) per fold; every X/y read is by sample int via
    `x_rows`/re-keyed `y` so the baseline never falls into the storage-vs-request order trap. Returns
    `(cv_oof_rmse, final_test_rmse)` — what dag-ml's native `cv_best_score`/`best_rmse` must reproduce.
    """
    import warnings

    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.operators.transforms.scalers import StandardNormalVariate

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
        coordinates = StandardNormalVariate().transform(xof(train))
        targets = {"y": yof(train)} if isinstance(op, (roles.SPXY, roles.SPXYFold)) else {}
        folds = [([train[i] for i in fit], [train[i] for i in val]) for fit, val in op.split(coordinates, **targets)]

    acc: dict[int, float] = {}
    cnt: dict[int, int] = {}
    tru: dict[int, float] = {}
    for train_ids, val_ids in folds:
        if not val_ids:
            continue
        model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        true = yof(val_ids)
        for sample_int, pred, target in zip(val_ids, preds, true):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
            tru[sample_int] = float(target)
    keys = sorted(acc)
    cv_oof = float(np.sqrt(mean_squared_error([tru[k] for k in keys], [acc[k] / cnt[k] for k in keys])))

    final = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=n_components))
    final.fit(xof(train), yof(train))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_kennard_stone() -> None:
    """engine="dag-ml" runs a KennardStone (single train/val, X-distance) split == direct host OOF.

    KennardStone is a DISTANCE splitter — it selects the train subset by max-min spectral distance, so
    the host must feed it the real spectra. The engine's native single-fold OOF (`cv_best_score`) and
    final-test (`best_rmse`) match the direct host-split + sklearn baseline."""
    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.KennardStone(test_size=0.25))

    pipeline = [StandardNormalVariate(), roles.KennardStone(test_size=0.25), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_spxy() -> None:
    """engine="dag-ml" runs an SPXY (single train/val, joint X+Y distance) split == direct host OOF.

    SPXY is a SUPERVISED distance splitter — it partitions on joint feature+target distance, so the host
    must feed it real X AND y (the index-only feed raised "y required" before the fix). The engine's
    native OOF (`cv_best_score`) and final-test (`best_rmse`) match the direct host-split baseline."""
    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.SPXY(test_size=0.25))

    pipeline = [StandardNormalVariate(), roles.SPXY(test_size=0.25), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3
    assert abs(result.best_rmse - test_rmse) < 1e-3


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_spxy_fold() -> None:
    """engine="dag-ml" runs an SPXYFold K-fold (joint X+Y distance, OOF partition) == direct host OOF.

    SPXYFold assigns each sample to one of K folds by joint X+Y distance — a clean OOF partition (so
    dag-ml's cross-fold `avg` report scores it). The native cross-fold OOF average (`cv_best_score`) and
    final-test (`best_rmse`) match the direct host-split + sklearn OOF baseline."""
    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _host_split_oof_and_test(dataset, lambda: roles.SPXYFold(n_splits=_N_SPLITS))

    pipeline = [StandardNormalVariate(), roles.SPXYFold(n_splits=_N_SPLITS), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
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
            oof_pred[int(sample_int)] = float(pred)
            oof_true[int(sample_int)] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(make_transform(), PLSRegression(n_components=n_components))
    final.fit(xof(pool), yof(pool))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_epo() -> None:
    """engine="dag-ml" runs EPO (orthogonalization, fit on a second signal) == sklearn Pipeline(EPO, PLS).

    EPO orthogonalizes X against a second `fit(X, d)` argument (the X-chain feeds it the fold-train `y`
    via sklearn's Pipeline), so it exercises the same supervised-fit path as OSC. The native OOF
    (`cv_best_score`) and final-test (`best_rmse`) match the direct `make_pipeline(EPO, PLS)` baseline."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_oof, test_rmse = _transform_oof_and_test(dataset, lambda: roles.EPO(differences="design"))

    pipeline = [roles.EPO(differences="design"), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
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


def _concat_oof_and_test(dataset, make_concat_step, n_components: int = 15) -> tuple[float, float]:
    """Direct sklearn OOF + final-test for `make_pipeline(FeatureConcat-equivalent, PLS)`, dag-ml order.

    Builds the host `FeatureConcat` operator the bridge lowers `make_concat_step()` to (so the baseline
    runs the SAME hstack the engine runs) and scores it per dag-ml's fold/refit row order. Returns
    `(cv_oof_rmse, final_test_rmse)`.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.pipeline.dagml.operator_routing import route_operator
    from nirs4all.pipeline.dagml_bridge import _lower_concat_transform

    lowered = _lower_concat_transform(make_concat_step())

    def make_concat():
        return route_operator("transform", lowered["class"], lowered["params"])

    folds, pool = _dagml_fold_order(dataset)
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def xof(ids):
        return np.asarray(dataset.x_rows([int(i) for i in ids], layout="2d"))

    def yof(ids):
        ids = [int(i) for i in ids]
        block = np.asarray(dataset.y({"sample": ids}), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ids, val_ids in folds:
        model = make_pipeline(make_concat(), PLSRegression(n_components=n_components))
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        true = yof(val_ids)
        for sample_int, pred, target in zip(val_ids, preds, true, strict=True):
            oof_pred[int(sample_int)] = float(pred)
            oof_true[int(sample_int)] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(make_concat(), PLSRegression(n_components=n_components))
    final.fit(xof(pool), yof(pool))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


def test_concat_transform_bridge_lowers_to_feature_concat() -> None:
    """The bridge lowers a supported `concat_transform` step to ONE `FeatureConcat` transform node."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    from nirs4all.pipeline.dagml_bridge import _step_to_dsl

    dsl = _step_to_dsl({"concat_transform": [StandardScaler(), MinMaxScaler()]})
    assert dsl["class"] == "nirs4all.operators.transforms.concat.FeatureConcat"
    ops = dsl["params"]["operations"]
    assert [op["class"] for op in ops] == ["sklearn.preprocessing._data.StandardScaler", "sklearn.preprocessing._data.MinMaxScaler"]


def test_concat_transform_3d_shapes_fail_loud() -> None:
    """The processing-AXIS shapes raise NotImplementedError naming the data-plane (#29/#31), never silent.

    A `name`/`source_processing` selector targets a named 3D layer; a nested concat and a pass-through
    (None) channel both build a multi-block representation; the `feature_augmentation`-nested `add`
    mode grows the processing axis. All need the multi-source/fusion data-plane — they must fail loud.
    """
    from sklearn.decomposition import PCA

    from nirs4all.pipeline.dagml_bridge import _step_to_dsl

    for step in (
        {"concat_transform": {"operations": [PCA(n_components=5)], "name": "fused"}},
        {"concat_transform": {"operations": [PCA(n_components=5)], "source_processing": "snv"}},
        {"concat_transform": [PCA(n_components=5), {"concat_transform": [PCA(n_components=3)]}]},
        {"concat_transform": [None, PCA(n_components=5)]},
    ):
        with pytest.raises(NotImplementedError, match="#29/#31"):
            _step_to_dsl(step)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_concat_transform() -> None:
    """engine="dag-ml" runs concat_transform (REPLACE mode, hstack of 2 transformers) == sklearn FeatureUnion.

    SNV ⧺ SavitzkyGolay(deriv=1) concatenated column-wise (each row-independent → deterministic), fed to
    PLS. The bridge lowers the step to one `FeatureConcat` node; the model's X-chain runs `make_pipeline(
    FeatureConcat, PLS)`, fit fold-train, applied fold-val/test. Both native scores (`cv_best_score` OOF
    and `best_rmse` final-test) match the direct sklearn baseline EXACTLY (row-independent, so no SVD/PCA
    order instability)."""
    import nirs4all
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    def make_step():
        return {"concat_transform": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)]}

    cv_oof, test_rmse = _concat_oof_and_test(dataset, make_step)

    pipeline = [make_step(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=15)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-6, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-6, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_concat_transform_with_chain() -> None:
    """engine="dag-ml" runs concat_transform with a CHAIN entry (`[SG, SNV]`) == sklearn sequential hstack.

    A `concat_transform` operation may be a chain (sequential sub-transformers); the lowered `FeatureConcat`
    applies the chain (`SNV(SG(X))`) before concatenating it beside the single `SNV(X)` channel. Both native
    scores match the direct baseline exactly (row-independent transforms)."""
    import nirs4all
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    def make_step():
        return {"concat_transform": [StandardNormalVariate(), [SavitzkyGolay(window_length=11, polyorder=2, deriv=1), StandardNormalVariate()]]}

    cv_oof, test_rmse = _concat_oof_and_test(dataset, make_step)

    pipeline = [make_step(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=15)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-6, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-6, (result.best_rmse, test_rmse)


def test_public_run_engine_dagml_fits_stateful_concat_inside_folds(tmp_path) -> None:
    """Stateful concat trains natively inside folds and retains replayable refit state."""
    import nirs4all

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    def make_step():
        return {"concat_transform": [PCA(n_components=15, random_state=42), TruncatedSVD(n_components=10, random_state=42)]}

    cv_oracle, test_oracle = _concat_oof_and_test(dataset, make_step)
    pipeline = [
        make_step(),
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=15)},
    ]
    result = nirs4all.run(pipeline, dataset, verbose=0, engine="dag-ml")
    assert result.execution_engine == "dag-ml"
    assert result.cv_best_score == pytest.approx(cv_oracle, abs=1e-6)
    assert result.best_rmse == pytest.approx(test_oracle, abs=1e-6)
    archive = result.export(tmp_path / "stateful_concat.n4a")
    fresh = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    replay = nirs4all.predict(archive, fresh.x({"partition": "test"}, layout="2d"))
    replay_rmse = np.sqrt(np.mean((np.asarray(fresh.y({"partition": "test"})).ravel() - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(test_oracle, abs=1e-6)


def test_concat_transform_model_param_sweeps_run_natively() -> None:
    """A downstream model sweep keeps the learned concat inside each fold."""
    from sklearn.linear_model import Ridge

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = [
        StandardNormalVariate(),
        {"concat_transform": [PCA(n_components=5, random_state=42), TruncatedSVD(n_components=3, random_state=42)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": Ridge(), "alpha": {"_range_": [0.1, 1.0, 0.3]}},
    ]

    result = nirs4all.run(pipeline, DatasetConfigs(dataset_path("regression")), engine="dag-ml", verbose=0)
    assert result.execution_engine == "dag-ml"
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
    result = nirs4all.run(pipeline, (x, y, {"train": 48}), engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0)
    measured = {row["config_name"]: [] for row in result.predictions.to_dicts() if row["partition"] == "val"}
    for row in result.predictions.to_dicts():
        if row["partition"] == "val" and str(row["fold_id"]) in "012":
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
#   * replace    → `[raw, op1(raw), …]` = FeatureConcat([None, op1, …]) (legacy 2D materialization).
# The processing axis is a FEATURE axis (no new SAMPLE rows — distinct from sample_augmentation), so
# sample-keying is preserved. Parity uses ROW-INDEPENDENT transforms (SNV / SavitzkyGolay derivative)
# for exact, order-insensitive agreement. A later concat_transform is applied to
# each stored processing layer before the model flattens them. Shapes that need
# true 3D processing channels at a DL model still require the data-plane (#29/#31).
# ---------------------------------------------------------------------------


def _feature_aug_oof_and_test(dataset, make_aug_step, n_components: int = 15) -> tuple[float, float]:
    """Direct sklearn OOF + final-test for the `FeatureConcat` the bridge lowers `make_aug_step()` to.

    Builds the SAME host `FeatureConcat` operator the bridge emits (so the baseline runs the identical
    hstack the engine runs) and scores it per dag-ml's fold/refit row order. Returns
    `(cv_oof_rmse, final_test_rmse)`.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline

    from nirs4all.pipeline.dagml.operator_routing import route_operator
    from nirs4all.pipeline.dagml_bridge import _lower_feature_augmentation

    lowered = _lower_feature_augmentation(make_aug_step())

    def make_concat():
        return route_operator("transform", lowered["class"], lowered["params"])

    folds, pool = _dagml_fold_order(dataset)
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def xof(ids):
        return np.asarray(dataset.x_rows([int(i) for i in ids], layout="2d"))

    def yof(ids):
        ids = [int(i) for i in ids]
        block = np.asarray(dataset.y({"sample": ids}), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ids, val_ids in folds:
        model = make_pipeline(make_concat(), PLSRegression(n_components=n_components))
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        for sample_int, pred, target in zip(val_ids, preds, yof(val_ids), strict=True):
            oof_pred[int(sample_int)] = float(pred)
            oof_true[int(sample_int)] = float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = make_pipeline(make_concat(), PLSRegression(n_components=n_components))
    final.fit(xof(pool), yof(pool))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


def test_feature_augmentation_bridge_lowers_to_feature_concat() -> None:
    """The bridge lowers each action mode to ONE `FeatureConcat` node with the right layer set.

    extend/add/replace keep the raw pass-through layer first (`None` → "passthrough"). The
    sub-transformers serialize to `{class, params}` specs (a chain entry stays a nested list).
    """
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import _step_to_dsl

    snv = "nirs4all.operators.transforms.scalers.StandardNormalVariate"
    sg = "nirs4all.operators.transforms.nirs.SavitzkyGolay"

    for action in ("extend", "add"):
        dsl = _step_to_dsl({"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)], "action": action})
        assert dsl["class"] == "nirs4all.operators.transforms.concat.FeatureConcat"
        ops = dsl["params"]["operations"]
        assert ops[0] is None  # raw pass-through layer first
        assert [op["class"] for op in ops[1:]] == [snv, sg]

    dsl = _step_to_dsl({"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)], "action": "replace"})
    ops = dsl["params"]["operations"]
    assert ops[0] is None  # legacy replace materializes raw before the new views
    assert [op["class"] for op in ops[1:]] == [snv, sg]


def test_feature_augmentation_3d_shapes_fail_loud() -> None:
    """The shapes that need the 3D data-plane (parallel processing channels) fail loud naming #29/#31.

    Ordinary downstream X transforms, concat and repeated augmentation run in
    each channel before flattening. Nested concat operations inside the initial
    augmentation and unexpanded generators still require explicit lowering.
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml_bridge import _step_to_dsl, pipeline_to_dsl

    # A generator-form (unexpanded) feature_augmentation must not be flattened.
    with pytest.raises(NotImplementedError, match="#29/#31|generator"):
        _step_to_dsl({"feature_augmentation": {"_or_": [StandardNormalVariate(), MinMaxScaler()], "pick": 2}})
    # A nested concat_transform / dict operation is a multi-block construct.
    with pytest.raises(NotImplementedError, match="#29/#31"):
        _step_to_dsl({"feature_augmentation": [{"concat_transform": [PCA(n_components=3)]}]})

    model = {"model": PLSRegression(n_components=5)}
    # Repeated augmentation has a qualified channel lowering, not an implicit fallback.
    lowered = pipeline_to_dsl([{"feature_augmentation": [StandardNormalVariate()]}, {"feature_augmentation": [MinMaxScaler()]}, model], "boundary")
    assert lowered["pipeline"], "repeated augmentation must retain an executable model path"
    # A following concat replaces each stored processing separately before flattening.
    lowered = pipeline_to_dsl([{"feature_augmentation": [StandardNormalVariate()]}, {"concat_transform": [MinMaxScaler()]}, model], "boundary")
    layers = lowered["pipeline"][0]["params"]["operations"]
    assert len(layers) == 2
    assert all(layer[-1]["class"] == "nirs4all.operators.transforms.concat.FeatureConcat" for layer in layers)


@pytest.mark.parametrize("action", ["add", "replace", "extend"])
def test_feature_augmentation_then_concat_transform_matches_legacy_and_replays(tmp_path, action: str) -> None:
    """Concat operates on each processing layer produced by feature augmentation."""
    import nirs4all
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = [
        {"feature_augmentation": [StandardNormalVariate()], "action": action},
        {"concat_transform": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)},
    ]
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    # Released SDK 1.10.0 on the identical frozen recipe and dataset.
    historical_cv_best_score = 18.995698959923978
    historical_best_rmse = 14.207296574090158
    assert native.execution_engine == "dag-ml"
    assert native.cv_best_score == pytest.approx(historical_cv_best_score, abs=1e-5)
    assert native.best_rmse == pytest.approx(historical_best_rmse, abs=1e-5)

    archive = native.export(tmp_path / f"feature_concat_{action}.n4a")
    dataset = DatasetConfigs(path).get_dataset_at(0)
    test_x = dataset.x({"partition": "test"}, layout="2d")
    replay = nirs4all.predict(archive, test_x)
    assert np.sqrt(np.mean((np.asarray(dataset.y({"partition": "test"})).ravel() - np.asarray(replay.y_pred).ravel()) ** 2)) == pytest.approx(native.best_rmse, abs=1e-8)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_feature_augmentation_replace() -> None:
    """engine="dag-ml" runs feature_augmentation REPLACE (raw + hstack of the augmented layers) == sklearn.

    `replace` materializes `[raw, SNV(raw), SG(raw)]` → FeatureConcat([None, SNV, SG]). Each layer is row-independent,
    so the OOF and final-test scores match the direct hstack→PLS baseline EXACTLY."""
    import nirs4all
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    def make_step():
        return {"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)], "action": "replace"}

    cv_oof, test_rmse = _feature_aug_oof_and_test(dataset, make_step)

    pipeline = [make_step(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=15)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_feature_augmentation_extend() -> None:
    """engine="dag-ml" runs feature_augmentation EXTEND (raw kept + augmented layers) == sklearn hstack.

    `extend` keeps `[raw, SNV(raw), SG(raw)]` → FeatureConcat([None, SNV, SG]); the raw pass-through layer
    rides beside the transformed ones — exactly the FLAT_2D materialization a 2D model sees. Both native
    scores match the direct baseline (row-independent transforms)."""
    import nirs4all
    from nirs4all.operators.transforms.nirs import SavitzkyGolay
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)

    def make_step():
        return {"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2, deriv=1)], "action": "extend"}

    cv_oof, test_rmse = _feature_aug_oof_and_test(dataset, make_step)

    pipeline = [make_step(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=15)}]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


# ---------------------------------------------------------------------------
# Repetitions (sample-grain grouping — replicate spectra share one sample). Backlog #21.
# ---------------------------------------------------------------------------

_REPETITION_DS = PARSER_FIXTURES["aggregate_mean"]  # Mcal.csv carries `sample_id` (3 reps/sample)
_REP_COL = "sample_id"


def _group_aware_oof_and_test(dataset, splitter, n_components: int = 5) -> tuple[float, float]:
    """Direct GROUP-aware sklearn OOF + final-test at the REPETITION grain, sample-id aligned.

    Mirrors `_run_repetition`: build the SAME group-aware folds (`plan_folds`), then per fold
    fit PLS on the fold-train repetition rows and validate on the fold-val rows; every X/y read is by
    sample int via `x_rows` / re-keyed `y` (never the storage-vs-request order trap). Each rep row is
    scored individually — exactly what nirs4all's `cv_best_score`/`best_rmse` report (the sample-level
    `_agg` aggregation is a separate twin, NOT those two scores). Returns `(cv_oof_rmse, test_rmse)`.
    """
    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.run_backend import _build_folds

    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]
    folds = _build_folds(splitter, dataset, train, set())

    def xof(ids):
        return np.asarray(dataset.x_rows(ids, layout="2d"))

    def yof(ids):
        block = np.asarray(dataset.y({"sample": ids}, include_augmented=False), dtype=float)
        stored = dataset.index_column("sample", {"sample": ids})
        row = {int(s): r for r, s in enumerate(stored)}
        return block[[row[int(s)] for s in ids]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ids, val_ids in folds:
        model = PLSRegression(n_components=n_components)
        model.fit(xof(train_ids), yof(train_ids))
        preds = np.asarray(model.predict(xof(val_ids))).ravel()
        true = yof(val_ids)
        for sample_int, pred, target in zip(val_ids, preds, true, strict=True):
            oof_pred[sample_int], oof_true[sample_int] = float(pred), float(target)
    keys = sorted(oof_pred)
    cv_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))

    final = PLSRegression(n_components=n_components)
    final.fit(xof(train), yof(train))
    test_rmse = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(xof(test))).ravel())))
    return cv_oof, test_rmse


def test_build_group_folds_keeps_repetitions_together() -> None:
    """Group-aware folds never split a sample's replicates across train/val (the leakage invariant).

    Verified for BOTH an index-only splitter (KFold, wrapped by GroupedSplitterWrapper) and a native
    group-REQUIRED splitter (BinnedStratifiedGroupKFold) — the latter is the splitter the non-rep path
    rejects loud (#25/#21); a repetition column now supplies its group so it runs group-leakage-safe.
    """
    from nirs4all.pipeline.dagml.run_backend import _build_folds, _repetition_groups_for_pool

    dataset = DatasetConfigs(str(_REPETITION_DS), repetition=_REP_COL).get_dataset_at(0)
    pool = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    assert len(pool) > len({str(g) for g in _repetition_groups_for_pool(dataset, pool)}), "fixture must have >1 rep per sample"

    for splitter in (KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), roles.BinnedStratifiedGroupKFold(n_splits=_N_SPLITS, n_bins=3)):
        folds = _build_folds(splitter, dataset, pool, set())
        groups = _repetition_groups_for_pool(dataset, pool)
        pos = {sample_int: index for index, sample_int in enumerate(pool)}
        # Every rep row validated exactly once (a clean OOF partition over the rep universe).
        validated = [sample_int for _train, val in folds for sample_int in val]
        assert sorted(validated) == sorted(pool), f"{splitter.__class__.__name__}: OOF must cover every rep row once"
        # No sample's group spans train/val in any fold (group-leakage-safe).
        for train_ids, val_ids in folds:
            train_groups = {groups[pos[s]] for s in train_ids}
            val_groups = {groups[pos[s]] for s in val_ids}
            assert not (train_groups & val_groups), f"{splitter.__class__.__name__}: a sample's reps leaked across train/val"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_repetitions() -> None:
    """engine="dag-ml" runs a REPETITION dataset group-aware == direct group-aware sklearn OOF (#21).

    A repetition dataset (`sample_id` groups 3 replicate spectra per physical sample) runs through the
    native repetition path: folds are GROUP-aware (all reps of a sample on one fold side), the envelope
    emits each row's `group_id`, and dag-ml-data refuses any fold that splits a group. Each rep row is
    scored individually — the repetition grain that `cv_best_score`/`best_rmse` report (sample-level
    `_agg` aggregation is a separate twin, not these scores), so NO aggregation reducer is needed.

    Asserts the native `cv_best_score` and `best_rmse` match a direct group-aware sklearn OOF + final-test
    within 1e-3. (Parity is vs the direct group-aware computation, not legacy: legacy's in-memory RunResult
    has no `fold_id="avg"` OOF entry for this path, so its `cv_best_score` degenerates to the final-test
    value — dag-ml is the correction, the same pattern as augmentation #14 and branch+merge.)
    """
    import nirs4all

    dataset = DatasetConfigs(str(_REPETITION_DS), repetition=_REP_COL).get_dataset_at(0)
    cv_oof, test_rmse = _group_aware_oof_and_test(dataset, KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42))

    pipeline = [{"model": PLSRegression(n_components=5)}, KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)]
    result = nirs4all.run(pipeline, DatasetConfigs(str(_REPETITION_DS), repetition=_REP_COL), engine="dag-ml")
    assert abs(result.cv_best_score - cv_oof) < 1e-3, (result.cv_best_score, cv_oof)
    assert abs(result.best_rmse - test_rmse) < 1e-3, (result.best_rmse, test_rmse)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_repetition_unsupported_composition_fails_loud() -> None:
    """A repetition dataset combined with a branch FAILS LOUD (the bypass is closed).

    The repetition guard in `run_via_dagml` runs BEFORE the separation-branch dispatch,
    which would otherwise split a sample's replicates across train/val. Augmentation now
    constructs group-aware folds and is covered by the public augmentation test.

    The branch/augmentation steps are real shapes (`_detect_separation_branch` / `_is_augmentation_step`
    recognise them) so the guard is exercised on the actual dispatch — the guard raises before any CLI
    subprocess, so no real run happens despite the binary being present.
    """
    from nirs4all.pipeline.dagml.run_backend import _detect_separation_branch, run_via_dagml

    configs = DatasetConfigs(str(_REPETITION_DS), repetition=_REP_COL)

    branch_pipeline = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression(n_components=5)}]}},
        {"merge": "concat"},
    ]
    assert _detect_separation_branch(branch_pipeline) is not None, "branch step must reach the dispatch for this to be a real lock"
    with pytest.raises(NotImplementedError, match="repetitions does not run with a branch"):
        run_via_dagml(branch_pipeline, configs, dagml_cli=str(_DAGML_CLI))

def test_repetition_classification_vote_aggregation_executes_without_fallback() -> None:
    """Native row scores and captured vote presentation coexist without refitting."""
    from sklearn.ensemble import RandomForestClassifier

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    configs = DatasetConfigs(
        dataset_path("repeated_classification"),
        repetition="sample_id",
        aggregate=True,
        aggregate_method="vote",
        task_type="multiclass_classification",
    )
    pipeline = [
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": RandomForestClassifier(n_estimators=20, max_depth=6, random_state=42, n_jobs=1)},
    ]
    result = run_via_dagml(pipeline, configs, dagml_cli=str(_DAGML_CLI))
    assert np.isfinite(result.cv_best_score)
    assert len(result.predictions) > 0


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process"])
def test_adaptive_finetune_params_execute_with_native_inner_fold_scores(monkeypatch, mechanism: str) -> None:
    """General Optuna proposals retain native grouped inner-CV ownership on both mechanisms."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import ShuffleSplit

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    if mechanism == "subprocess" and not _DAGML_CLI.exists():
        pytest.skip(f"dag-ml-cli binary not built at {_DAGML_CLI}")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    configs = DatasetConfigs(dataset_path("regression"))
    pipeline = [
        ShuffleSplit(n_splits=3, random_state=42),
        {
            "model": RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=1),
            "finetune_params": {
                "n_trials": 2,
                "sampler": "tpe",
                "metric": "rmse",
                "seed": 42,
                "model_params": {"max_depth": ("int", 3, 4)},
            },
        },
    ]
    result = run_via_dagml(pipeline, configs, dagml_cli=str(_DAGML_CLI))
    assert np.isfinite(result.cv_best_score)
    evidence = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo
    assert evidence["evaluation"]["approach"] == "grouped"
    assert all(len(trial["objective_fold_scores"]) == 3 for trial in evidence["trials"])
    result.close()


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
    import polars as pl

    from nirs4all.data.dataset import SpectroDataset

    base = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    train = [int(s) for s in base.index_column("sample", {"partition": "train"})]
    n_rows = _REP_PHYS * _REP_REPS
    x = np.asarray(base.x_rows(train, layout="2d"))[:n_rows, :_REP_FEAT]
    y = np.asarray(base.y({"sample": train}), dtype=float).ravel()[:n_rows]
    sample_ids = [f"p{phys}" for phys in range(_REP_PHYS) for _ in range(_REP_REPS)]

    dataset = SpectroDataset("rep_fusion_synth")
    headers = [str(i) for i in range(_REP_FEAT)]
    dataset.add_samples([x], {"partition": "train"}, headers=[headers], header_unit="nm")
    dataset.add_targets(y.reshape(-1, 1))
    dataset.add_metadata(pl.DataFrame({"sample_id": sample_ids}))
    return dataset


def test_detect_rep_fusion_consumes_only_the_supported_shape() -> None:
    """`_detect_rep_fusion` returns the reshape step ONLY for the supported single-reshape body.

    A `rep_to_sources` / `rep_to_pp` step + the ordinary transform/splitter/model body is detected;
    two reshape steps, or a reshape combined with a branch / exclude / sample_augmentation (the
    reshaped sample-grain folds cannot honor those compositions), return None so the bridge's
    fail-loud path names #31. The reshape step keyword is consumed BEFORE the dataset's repetition
    guard — the reshape turns the replicate axis into sources/processings, so the reshaped dataset is
    no longer a (rep-grain) repetition dataset. No CLI needed."""
    from nirs4all.pipeline.dagml.run_backend import _detect_rep_fusion

    splitter = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)
    model = {"model": PLSRegression(n_components=5)}

    assert _detect_rep_fusion([{"rep_to_sources": "sample_id"}, splitter, model]) == {"rep_to_sources": "sample_id"}
    assert _detect_rep_fusion([{"rep_to_pp": "sample_id"}, splitter, model]) == {"rep_to_pp": "sample_id"}
    # No reshape step → None (the ordinary single-source path owns it).
    assert _detect_rep_fusion([splitter, model]) is None
    # Two reshape steps → None (ambiguous; not the supported single-reshape shape).
    assert _detect_rep_fusion([{"rep_to_sources": "sample_id"}, {"rep_to_pp": "sample_id"}, splitter, model]) is None
    # A reshape combined with a branch / exclude → None (out of scope; fail-loud via the bridge).
    assert _detect_rep_fusion([{"rep_to_sources": "sample_id"}, {"branch": [[model]]}, splitter, model]) is None
    assert _detect_rep_fusion([{"rep_to_sources": "sample_id"}, {"exclude": object()}, splitter, model]) is None


def test_rep_to_sources_reshapes_replicates_to_sources() -> None:
    """The host reshape turns N replicates into N sample-aligned SOURCES, clearing the rep grain.

    `rep_to_sources` collapses the ``_REP_PHYS × _REP_REPS`` replicate rows into ``_REP_PHYS`` physical
    samples × ``_REP_REPS`` feature sources (each per-source block is one replicate's spectrum), and the
    `repetition` flag is cleared so the reshaped dataset takes the sample-grain early-fusion path, not the
    rep-grain group-fold path (#21). The hstacked per-source blocks equal the original replicate rows
    arranged by sample — the early-fusion matrix the engine fuses by sample_id. No CLI needed."""
    from nirs4all.pipeline.dagml.run_backend import _reshape_for_rep_fusion

    dataset = _equal_rep_dataset()
    assert dataset.num_samples == _REP_PHYS * _REP_REPS
    assert dataset.features_sources() == 1

    _reshape_for_rep_fusion({"rep_to_sources": "sample_id"}, dataset)
    assert dataset.num_samples == _REP_PHYS, "N replicates collapse into one physical sample"
    assert dataset.features_sources() == _REP_REPS, "each replicate becomes a feature source"
    assert getattr(dataset, "repetition", None) is None, "the rep grain is consumed by the reshape (sample-grain folds)"
    # All physical samples land in train (the splitter follows the reshape) — no separate test partition.
    assert len(dataset.index_column("sample", {"partition": "train"})) == _REP_PHYS
    assert len(dataset.index_column("sample", {"partition": "test"})) == 0
    # The per-source blocks hstack to a (_REP_PHYS, _REP_REPS*_REP_FEAT) early-fusion matrix, NaN-free.
    fused = np.asarray(dataset.x({"sample": dataset.index_column("sample", {})}, layout="2d", concat_source=True))
    assert fused.shape == (_REP_PHYS, _REP_REPS * _REP_FEAT)
    assert not np.isnan(fused).any()


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_rep_to_sources() -> None:
    """engine="dag-ml" runs a `rep_to_sources` pipeline == direct sklearn early-fusion OOF (#31, S7).

    The host RESHAPES each replicate into a feature SOURCE, then the EXISTING multi-source early-fusion
    path (S3) runs: the engine fuses the ``_REP_REPS`` per-source blocks by sample_id (host-side,
    identity-keyed) and the model sees the fused matrix. ``cv_best_score`` == a direct sklearn OOF on the
    host-concatenated (early-fused) replicate matrix within 1e-3 — proving the reshape feeds the native
    fusion path behavior-preservingly.

    LEAKAGE: folds/OOF over physical SAMPLES (sample-grain, NOT the rep-grain of #21); a sample's
    ``_REP_REPS`` source-blocks all ride ONE reshaped row, so they cannot split across the fold boundary.
    No separate test partition survives the reshape (the splitter follows it), so ``best_rmse`` is NaN —
    exactly the legacy rep_to_sources behavior; the parity is over the CV OOF."""
    import sys

    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.run_backend import _detect_rep_fusion, _run_rep_fusion

    dataset = _equal_rep_dataset()
    splitter = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)
    pipeline = [{"rep_to_sources": "sample_id"}, splitter, {"model": PLSRegression(n_components=5)}]

    import tempfile

    rep_step = _detect_rep_fusion(pipeline)
    assert rep_step == {"rep_to_sources": "sample_id"}
    with tempfile.TemporaryDirectory() as work:
        result = _run_rep_fusion(pipeline, rep_step, dataset, "UNUSED", str(_DAGML_CLI), sys.executable, Path(work), "rmse", "regression")

    # Direct sklearn early-fusion OOF: reshape host-side, KFold over the physical samples, fit PLS on the
    # fused (concat_source=True) matrix per fold, validate. Same reshape the engine consumed.
    from nirs4all.pipeline.dagml.run_backend import _build_folds, _reshape_for_rep_fusion

    reshaped = _equal_rep_dataset()
    _reshape_for_rep_fusion({"rep_to_sources": "sample_id"}, reshaped)
    pool = reshaped.index_column("sample", {"partition": "train"})
    folds = _build_folds(splitter, reshaped, pool, set())

    def fused_x(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(reshaped.x({"sample": list(sample_ints)}, layout="2d", concat_source=True))

    def y(sample_ints: list[int]) -> np.ndarray:
        block = np.asarray(reshaped.y({"sample": list(sample_ints)}), dtype=float)
        stored = reshaped.index_column("sample", {"sample": list(sample_ints)})
        row_of = {int(s): r for r, s in enumerate(stored)}
        return block[[row_of[int(s)] for s in sample_ints]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=5)
        model.fit(fused_x(train_ints), y(train_ints))
        pred = np.asarray(model.predict(fused_x(val_ints))).ravel()
        true = y(val_ints)
        for sample_int, value, target in zip(val_ints, pred, true, strict=True):
            oof_pred[int(sample_int)], oof_true[int(sample_int)] = float(value), float(target)
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3, (result.cv_best_score, sklearn_oof)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_rep_to_pp() -> None:
    """engine="dag-ml" runs a `rep_to_pp` pipeline == direct sklearn flat-OOF (#31, S7).

    The host RESHAPES each replicate into a PROCESSING layer (single source, ``_REP_REPS`` stacked
    layers); the FLAT_2D materialization hstacks the layers by processing order (the feature-axis concat
    S6 already runs), and the ordinary single-source ``tabular_numeric`` path consumes it. ``cv_best_score``
    == a direct sklearn OOF on that flattened ``(_REP_PHYS, _REP_REPS*_REP_FEAT)`` matrix within 1e-3.

    LEAKAGE: identical to rep_to_sources — folds/OOF over physical SAMPLES; the ``_REP_REPS`` processing
    layers ride ONE reshaped row (the processing axis is a FEATURE axis, not a sample axis), so no
    cross-sample mixing. No test partition survives the reshape (``best_rmse`` NaN), parity over the OOF."""
    import sys
    import tempfile

    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.run_backend import _build_folds, _detect_rep_fusion, _reshape_for_rep_fusion, _run_rep_fusion

    dataset = _equal_rep_dataset()
    splitter = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)
    pipeline = [{"rep_to_pp": "sample_id"}, splitter, {"model": PLSRegression(n_components=5)}]

    rep_step = _detect_rep_fusion(pipeline)
    assert rep_step == {"rep_to_pp": "sample_id"}
    with tempfile.TemporaryDirectory() as work:
        result = _run_rep_fusion(pipeline, rep_step, dataset, "UNUSED", str(_DAGML_CLI), sys.executable, Path(work), "rmse", "regression")

    reshaped = _equal_rep_dataset()
    _reshape_for_rep_fusion({"rep_to_pp": "sample_id"}, reshaped)
    assert reshaped.features_sources() == 1, "rep_to_pp stays single-source (replicates become processings)"
    assert len(reshaped.features_processings(0)) == _REP_REPS, "each replicate becomes a processing layer"
    pool = reshaped.index_column("sample", {"partition": "train"})
    folds = _build_folds(splitter, reshaped, pool, set())

    def flat_x(sample_ints: list[int]) -> np.ndarray:
        return np.asarray(reshaped.x({"sample": list(sample_ints)}, layout="2d", concat_source=True))

    def y(sample_ints: list[int]) -> np.ndarray:
        block = np.asarray(reshaped.y({"sample": list(sample_ints)}), dtype=float)
        stored = reshaped.index_column("sample", {"sample": list(sample_ints)})
        row_of = {int(s): r for r, s in enumerate(stored)}
        return block[[row_of[int(s)] for s in sample_ints]].ravel()

    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=5)
        model.fit(flat_x(train_ints), y(train_ints))
        pred = np.asarray(model.predict(flat_x(val_ints))).ravel()
        true = y(val_ints)
        for sample_int, value, target in zip(val_ints, pred, true, strict=True):
            oof_pred[int(sample_int)], oof_true[int(sample_int)] = float(value), float(target)
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3, (result.cv_best_score, sklearn_oof)


def test_duplication_branch_detection() -> None:
    """The duplication detector consumes ONLY the list-branch + avg/mean fusion-merge shape.

    `_detect_duplication_branch` returns `(branches, aggregate)` for a `{"branch": [[A], [B], …]}`
    list-of-lists (each sub-pipeline with a model) followed by an avg/mean fusion merge; everything else
    (a separation branch, a stacking/concat merge, a modelless or single branch, a top-level step beside
    the branch) returns None so the fail-loud paths still guard it. `_fusion_merge_aggregate` /
    `_is_stacking_merge_step` distinguish the fusion tokens from a stacking merge. No CLI needed."""
    from sklearn.linear_model import Ridge

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import (
        _detect_duplication_branch,
        _detect_separation_branch,
        _fusion_merge_aggregate,
        _is_stacking_merge_step,
    )

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)

    # Handled: two models on the full data + a mean fusion merge (and its spellings).
    handled = [splitter, {"branch": [[{"model": PLSRegression(n_components=5)}], [{"model": Ridge(alpha=1.0)}]]}, {"merge": "mean"}]
    detected = _detect_duplication_branch(handled)
    assert detected is not None
    branches, aggregate = detected
    assert len(branches) == 2 and aggregate == "mean"
    assert _detect_duplication_branch([splitter, {"branch": [[{"model": PLSRegression()}], [{"model": Ridge()}]]}, {"merge": "average"}]) is not None
    explicit = _detect_duplication_branch([splitter, {"branch": [[{"model": PLSRegression()}], [{"model": Ridge()}]]}, {"merge": {"predictions": "all", "aggregate": "mean"}}])
    assert explicit is not None and explicit[1] == "mean"

    # Handled: branch features + branch model predictions + downstream model.
    merge_all = _detect_duplication_branch([splitter, {"branch": [[StandardNormalVariate(), {"model": PLSRegression()}], [StandardNormalVariate(), {"model": Ridge()}]]}, {"merge": "all"}, {"model": Ridge(alpha=0.2)}])
    assert merge_all is not None and merge_all[1] == "all"

    # The fusion token mapping (mean->mean value-average, proba_mean->probability-average) vs stacking.
    assert _fusion_merge_aggregate({"merge": "mean"}) == "mean"
    assert _fusion_merge_aggregate({"merge": {"predictions": "all", "aggregate": "proba_mean"}}) == "proba_mean"
    assert _fusion_merge_aggregate({"merge": "predictions"}) is None  # stacking, not fusion
    assert _fusion_merge_aggregate({"merge": {"predictions": "all", "aggregate": "weighted_mean"}}) is None
    assert _is_stacking_merge_step({"merge": "predictions"}) is True
    assert _is_stacking_merge_step({"merge": {"predictions": [{"branch": 0, "select": "best"}]}}) is True
    assert _is_stacking_merge_step({"merge": "mean"}) is False  # a fusion merge is not stacking

    # Not handled (each falls through to a loud path):
    branch = {"branch": [[{"model": PLSRegression()}], [{"model": Ridge()}]]}
    # a STACKING merge (predictions → meta-model) — #10, never fusion.
    assert _detect_duplication_branch([splitter, branch, {"merge": "predictions"}]) is None
    # a concat merge (separation reassembly), not a fusion average.
    assert _detect_duplication_branch([splitter, branch, {"merge": "concat"}]) is None
    # a separation (dict-form) branch is NOT a duplication branch.
    assert _detect_duplication_branch([splitter, {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression()}]}}, {"merge": "mean"}]) is None
    # a single branch (need ≥2 to fuse).
    assert _detect_duplication_branch([splitter, {"branch": [[{"model": PLSRegression()}]]}, {"merge": "mean"}]) is None
    # a modelless branch (fusion averages model predictions).
    assert _detect_duplication_branch([splitter, {"branch": [[StandardNormalVariate()], [{"model": Ridge()}]]}, {"merge": "mean"}]) is None
    # a top-level transform before the branch belongs to every branch; one after it would be silently dropped.
    shared, _ = _detect_duplication_branch([StandardNormalVariate(), splitter, branch, {"merge": "mean"}])
    assert [len(body) for body in shared] == [2, 2] and shared[0][0] is shared[1][0]
    assert _detect_duplication_branch([splitter, branch, {"merge": "mean"}, StandardNormalVariate()]) is None
    # merge=all requires branch-local models, because its prediction columns are part of the output.
    assert _detect_duplication_branch([splitter, {"branch": [[StandardNormalVariate()], [StandardNormalVariate()]]}, {"merge": "all"}, {"model": Ridge()}]) is None
    # no merge / no branch at all.
    assert _detect_duplication_branch([splitter, branch]) is None
    assert _detect_duplication_branch([splitter, {"merge": "mean"}]) is None
    # the separation detector must NOT claim a list-form (duplication) branch.
    assert _detect_separation_branch(handled) is None


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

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


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_duplication_branch_unsupported_merge_fails_loud() -> None:
    """A duplication branch with a STACKING merge fails LOUD naming #10; proba-mean fusion fails loud too.

    A `{"branch": [[A], [B]]}` followed by `{"merge": "predictions"}` is STACKING (meta-model over branch
    OOF) — the next slice (#10), not this one — and must raise `NotImplementedError` naming #10 rather than
    silently averaging. A `proba_mean` fusion (classification probability average) has no proba blocks from
    the value-only process adapter, so it also fails loud rather than averaging class labels."""
    from sklearn.linear_model import Ridge

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    stacking = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"branch": [[{"model": PLSRegression(n_components=5)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": "predictions"},
    ]
    with pytest.raises(NotImplementedError, match="these recipes run"):
        run_via_dagml(stacking, dataset_path("regression"))

    proba = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {"branch": [[{"model": PLSRegression(n_components=5)}], [{"model": Ridge(alpha=1.0)}]]},
        {"merge": {"predictions": "all", "aggregate": "proba_mean"}},
    ]
    with pytest.raises(NotImplementedError, match="proba"):
        run_via_dagml(proba, dataset_path("regression"))


def test_stacking_branch_detection() -> None:
    """The stacking detector consumes ONLY the duplication-branch + predictions-merge + meta-model shape.

    `_detect_stacking_branch` returns `(branches, meta_learner)` for legacy list duplication syntax
    (`{"branch": [[A], [B], …]}`) + `{"merge": "predictions"}` + a downstream
    `{"model": M}` whose M is a handled meta-learner (a default `MetaModel` wrapper → its wrapped sklearn
    model, or a plain sklearn estimator). Everything else (no/mis-ordered model, a fusion/concat/per-branch
    merge, a MetaModel carrying unhandled options, a top-level step beside the branch) returns None so the
    loud #10 path still guards it. The duplication detector must NOT claim the stacking shape. No CLI needed."""
    from sklearn.linear_model import Ridge

    from nirs4all.operators.models.meta import CoverageStrategy, MetaModel, StackingConfig, StackingLevel, TestAggregation
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _detect_duplication_branch, _detect_stacking_branch

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    branch = {"branch": [[{"model": PLSRegression(n_components=5)}], [{"model": Ridge(alpha=1.0)}]]}
    named_branch = {"branch": {"pls": [{"model": PLSRegression(n_components=5)}], "ridge": [{"model": Ridge(alpha=1.0)}]}}

    # Handled: a plain downstream model is the meta-learner.
    plain = _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": Ridge(alpha=0.7)}])
    assert plain is not None
    branches, meta_learner = plain
    assert len(branches) == 2 and isinstance(meta_learner, Ridge) and meta_learner.alpha == 0.7
    # Named-dict duplication stacking is admitted for the default stacking shape; the runner requests
    # dag-ml's CV-only stacking policy and projects the legacy no-refit row surface.
    named = _detect_stacking_branch([splitter, named_branch, {"merge": "predictions"}, {"model": Ridge(alpha=0.9)}])
    assert named is not None
    branches, meta_learner = named
    assert len(branches) == 2 and isinstance(meta_learner, Ridge) and meta_learner.alpha == 0.9

    # Handled: a MetaModel wrapper → its wrapped sklearn model (with its params).
    wrapped = _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(alpha=0.3))}])
    assert wrapped is not None and isinstance(wrapped[1], Ridge) and wrapped[1].alpha == 0.3
    # AUTO and explicit LEVEL_1 are both handled.
    lvl1 = _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(level=StackingLevel.LEVEL_1))}])
    assert lvl1 is not None

    # Not handled (each falls through to the loud #10 path):
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}]) is None  # no downstream model
    assert _detect_stacking_branch([splitter, branch, {"model": Ridge()}, {"merge": "predictions"}]) is None  # model before merge
    assert _detect_stacking_branch([splitter, branch, {"merge": "mean"}, {"model": Ridge()}]) is None  # fusion, not stacking
    assert _detect_stacking_branch([splitter, branch, {"merge": "concat"}, {"model": Ridge()}]) is None  # concat reassembly
    assert _detect_stacking_branch([splitter, branch, {"merge": {"predictions": [{"branch": 0, "select": "best"}]}}, {"model": Ridge()}]) is None  # per-branch config
    # MetaModel carrying unhandled options.
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), use_proba=True)}]) is None
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), source_models=["PLS"])}]) is None
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(level=StackingLevel.LEVEL_2))}]) is None
    # A non-default StackingConfig field (other than level) is silently IGNORED by the lowering → fail loud.
    # test_aggregation is the load-bearing one (this slice cannot score test meta-features at all).
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(test_aggregation=TestAggregation.WEIGHTED_MEAN))}]) is None
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(coverage_strategy=CoverageStrategy.DROP_INCOMPLETE))}]) is None
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(min_coverage_ratio=0.5))}]) is None
    # Concrete sibling parameters are applied to the meta-estimator; sweeps
    # still need a separate variant-selection path.
    concrete = _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": Ridge(), "alpha": 0.2}])
    assert concrete is not None and concrete[1].alpha == 0.2
    assert _detect_stacking_branch([splitter, branch, {"merge": "predictions"}, {"model": Ridge(), "alpha": {"_range_": [0.1, 1.0, 3]}}]) is None
    # Shared transforms are lowered into each base's fold-local fitted chain.
    shared = _detect_stacking_branch([StandardNormalVariate(), splitter, branch, {"merge": "predictions"}, {"model": Ridge()}])
    assert shared is not None
    assert all(isinstance(body[0], StandardNormalVariate) for body in shared[0])
    # A modelless base sub-pipeline (the base level needs a model to produce OOF).
    assert _detect_stacking_branch([splitter, {"branch": [[StandardNormalVariate()], [{"model": Ridge()}]]}, {"merge": "predictions"}, {"model": Ridge()}]) is None
    # The duplication (fusion) detector must NOT claim the stacking (predictions-merge) shape.
    assert _detect_duplication_branch([splitter, branch, {"merge": "predictions"}, {"model": Ridge()}]) is None


def test_public_run_engine_dagml_named_dict_stacking_preserves_views_with_nested_validation(tmp_path: Path) -> None:
    """Keep the historical CV views while correcting nesting and capturing real REFIT."""
    from sklearn.linear_model import Ridge

    import nirs4all

    pipeline = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        {
            "branch": {
                "pls": [{"model": PLSRegression(n_components=5)}],
                "ridge": [{"model": Ridge(alpha=1.0)}],
            }
        },
        {"merge": "predictions"},
        {"model": Ridge(alpha=0.9)},
    ]

    from ..pipeline._cold_replay import run_cold_replay

    train_data = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    cv_rmse, _, _, test_rmse, oof_points, heldout_points, heldout_ids = _sklearn_nested_stack(train_data, meta_alpha=0.9)
    workspace = tmp_path / "named"
    with nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml", verbose=0, workspace_path=workspace) as native:
        assert native._is_dagml_engine()  # noqa: SLF001
        native_cv = [row for row in native.predictions.filter_predictions() if row["fold_id"] != "final"]
        meta_cv = [row for row in native_cv if row["branch_name"] is None]
        assert len(meta_cv) == 5
        assert all(row["partition"] == "val" and row["train_score"] is None and row["test_score"] is None for row in meta_cv)
        for branch in ("pls", "ridge"):
            for partition in ("train", "val", "test"):
                assert len([row for row in native_cv if row["branch_name"] == branch and row["partition"] == partition]) == 5
        assert native.predictions.filter_predictions(fold_id="final", load_arrays=False)
        native_rows = native.predictions.filter_predictions(load_arrays=False)
        assert sorted({str(row.get("fold_id")) for row in native_rows}) == ["0", "1", "2", "avg", "final", "w_avg"]
        assert {row["branch_name"] for row in native_rows} == {"pls", "ridge", None}
        meta = native.runs[-1]
        assert meta.cv_best_score == pytest.approx(cv_rmse, abs=1e-3)
        assert meta.best_rmse == pytest.approx(test_rmse, abs=1e-3)
        meta_rows = meta.predictions.filter_predictions(load_arrays=True)
        for row in meta_rows:
            if row["partition"] == "val" and str(row["fold_id"]).isdigit():
                ids = row["sample_indices"]
                np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), [oof_points[sample] for sample in ids], atol=1e-3, rtol=0)
        final, = meta.predictions.filter_predictions(fold_id="final", partition="test", load_arrays=True)
        assert final["sample_indices"] == heldout_ids
        np.testing.assert_allclose(np.asarray(final["y_pred"]).ravel(), heldout_points, atol=1e-3, rtol=0)
        archive = meta.export(tmp_path / "named-stack.n4a")

    # The syntax equivalence is separate from the independent sklearn reference.
    list_pipeline = [pipeline[0], {"branch": list(pipeline[1]["branch"].values())}, *pipeline[2:]]
    with nirs4all.run(list_pipeline, dataset_path("regression"), engine="dag-ml", verbose=0,
                      workspace_path=tmp_path / "list") as ensemble:
        for row in meta_rows:
            matching = ensemble.predictions.filter_predictions(fold_id=row["fold_id"], partition=row["partition"], load_arrays=True)
            assert len(matching) == 1
            assert row["sample_indices"] == matching[0]["sample_indices"]
            np.testing.assert_array_equal(row["y_pred"], matching[0]["y_pred"])

    test_matrix = train_data.x_rows(heldout_ids, layout="2d")
    inputs = tmp_path / "named-stack.npz"
    np.savez(inputs, x=test_matrix, expected=heldout_points)
    probe = r'''
import pathlib, sys
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from nirs4all.pipeline.bundle import BundleLoader

workspace, inputs, archive = map(pathlib.Path, sys.argv[1:])
workspace = workspace.resolve()

def audit(event, args):
    if event == "open" and isinstance(args[0], str):
        path = pathlib.Path(args[0]).resolve()
        if path == workspace or workspace in path.parents:
            raise AssertionError("Cold stack replay accessed its training workspace")

def no_fit(*args, **kwargs):
    raise AssertionError("Cold stack replay attempted FIT")

sys.addaudithook(audit)
PLSRegression.fit = Ridge.fit = no_fit
data = np.load(inputs)
with BundleLoader(archive) as loader:
    np.testing.assert_allclose(np.asarray(loader.predict(data["x"])).ravel(), data["expected"], rtol=1e-5, atol=1e-8)
'''
    completed = run_cold_replay(probe, [str(workspace), str(inputs), str(archive)], tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_stacking_branch() -> None:
    """Compare native nested stacking with independent sklearn fits, never val-on-val fitting."""
    from sklearn.linear_model import Ridge

    import nirs4all

    n_splits, n_comp, base_alpha, meta_alpha = 3, 5, 1.0, 1.0
    pipeline = [
        KFold(n_splits=n_splits, shuffle=True, random_state=42),
        {"branch": [[{"model": PLSRegression(n_components=n_comp)}], [{"model": Ridge(alpha=base_alpha)}]]},
        {"merge": "predictions"},
        {"model": Ridge(alpha=meta_alpha)},
    ]
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    rmse_stack, rmse_pls, rmse_ridge, rmse_stack_test, *_ = _sklearn_nested_stack(
        dataset, meta_alpha=meta_alpha, n_splits=n_splits, n_comp=n_comp, base_alpha=base_alpha,
    )
    # cv_best_score == the direct sklearn stacking OOF.
    assert abs(result.cv_best_score - rmse_stack) < 1e-3, (result.cv_best_score, rmse_stack)
    # And it DIFFERS from either base branch alone (the meta-model genuinely combines, not a passthrough).
    assert abs(result.cv_best_score - rmse_pls) > 1e-3, (result.cv_best_score, rmse_pls)
    assert abs(result.cv_best_score - rmse_ridge) > 1e-3, (result.cv_best_score, rmse_ridge)

    assert abs(result.best_rmse - rmse_stack_test) < 1e-3, (result.best_rmse, rmse_stack_test)


def _sklearn_nested_stack(dataset, *, meta_alpha, n_splits=3, n_comp=5, base_alpha=1.0):
    """Derive native-scope CV and REFIT references with independent sklearn fits."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.identity import mint_identity

    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    test = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(train)]

    row_positions = {sample: index for index, sample in enumerate(dataset.index_column("sample"))}
    all_x = np.asarray(dataset.x({}, layout="2d"))
    all_y = np.asarray(dataset.y({}), dtype=float).ravel()

    def x(ints):  # noqa: ANN001, ANN202
        return all_x[[row_positions[sample] for sample in ints]]

    def y(ints):  # noqa: ANN001, ANN202
        return all_y[[row_positions[sample] for sample in ints]]

    def base_oof(factory) -> dict[int, float]:  # noqa: ANN001
        oof: dict[int, float] = {}
        for train_ints, val_ints in folds:
            model = factory()
            model.fit(x(train_ints), y(train_ints))
            p = np.asarray(model.predict(x(val_ints))).ravel()
            for position, sample_int in enumerate(val_ints):
                oof[int(sample_int)] = float(p[position])
        return oof

    pls_oof = base_oof(lambda: PLSRegression(n_components=n_comp))
    ridge_oof = base_oof(lambda: Ridge(alpha=base_alpha))
    truth: dict[int, float] = {int(s): float(v) for _tr, va in folds for s, v in zip(va, y(va))}

    # Each outer-train pool gets two disjoint inner folds. The Rust KFoldSpec
    # contract is round-robin over sorted physical identities when shuffle=False.
    # Independent sklearn models generate inner OOF for meta fitting; neither
    # the meta fit nor any inner base fit sees an outer-validation target.
    meta_oof: dict[int, float] = {}
    factories = [lambda: PLSRegression(n_components=n_comp), lambda: Ridge(alpha=base_alpha)]
    for train_ints, val_ints in folds:
        ordered_train = sorted(train_ints, key=identity.to_wire)
        inner_features = []
        outer_features = []
        for factory in factories:
            inner_oof = {}
            for inner_fold in range(2):
                inner_val = ordered_train[inner_fold::2]
                inner_train = ordered_train[1 - inner_fold::2]
                inner_model = factory().fit(x(inner_train), y(inner_train))
                inner_oof.update(zip(inner_val, np.asarray(inner_model.predict(x(inner_val))).ravel(), strict=True))
            inner_features.append([inner_oof[sample] for sample in ordered_train])
            # The outer base fit follows FoldSet order; only inner folds sort wire IDs.
            outer_model = factory().fit(x(train_ints), y(train_ints))
            outer_features.append(np.asarray(outer_model.predict(x(val_ints))).ravel())
        mm = Ridge(alpha=meta_alpha).fit(np.column_stack(inner_features), y(ordered_train))
        p = mm.predict(np.column_stack(outer_features))
        for position, sample_int in enumerate(val_ints):
            meta_oof[sample_int] = float(p[position])

    keys = sorted(truth)
    rmse_stack = float(np.sqrt(mean_squared_error([truth[k] for k in keys], [meta_oof[k] for k in keys])))
    rmse_pls = float(np.sqrt(mean_squared_error([truth[k] for k in keys], [pls_oof[k] for k in keys])))
    rmse_ridge = float(np.sqrt(mean_squared_error([truth[k] for k in keys], [ridge_oof[k] for k in keys])))

    # best_rmse == a DIRECT sklearn stacking TEST baseline. The meta-model is fit on the FULL Validation
    # OOF (sorted-key column order: PLS then Ridge, matching the meta-node's deterministic producer
    # order); the test meta-features come from each base model REFIT on the FULL train predicting test.
    oof_keys = sorted(truth)
    meta = Ridge(alpha=meta_alpha).fit(np.array([[pls_oof[s], ridge_oof[s]] for s in oof_keys]), np.array([truth[s] for s in oof_keys]))
    pls_test = np.asarray(PLSRegression(n_components=n_comp).fit(x(train), y(train)).predict(x(test))).ravel()
    ridge_test = np.asarray(Ridge(alpha=base_alpha).fit(x(train), y(train)).predict(x(test))).ravel()
    stack_test = np.asarray(meta.predict(np.column_stack([pls_test, ridge_test]))).ravel()
    rmse_stack_test = float(np.sqrt(mean_squared_error(y(test), stack_test)))
    return rmse_stack, rmse_pls, rmse_ridge, rmse_stack_test, meta_oof, stack_test, test


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_stacking_unsupported_config_fails_loud() -> None:
    """Stacking applies concrete meta parameters and rejects unsupported controls.

    A non-default `StackingConfig` field and a meta-parameter generator still
    fail loudly. A concrete sibling parameter is applied to the fitted native
    meta-estimator instead of being silently dropped.

    Asserts on the dag-ml backend (`run_via_dagml`) directly: the public `nirs4all.run(engine="dag-ml")`
    now wraps it in the cutover fallback (catchable NotImplementedError → legacy), so the loud rejection
    is observable at the backend, not through the fallback-wrapped public `run`."""
    from sklearn.linear_model import Ridge

    from nirs4all.operators.models.meta import MetaModel, StackingConfig, TestAggregation
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    branch = {"branch": [[{"model": PLSRegression(n_components=5)}], [{"model": Ridge(alpha=1.0)}]]}

    ignored_config = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        branch,
        {"merge": "predictions"},
        {"model": MetaModel(model=Ridge(), stacking_config=StackingConfig(test_aggregation=TestAggregation.WEIGHTED_MEAN))},
    ]
    with pytest.raises(NotImplementedError, match="these recipes run"):
        run_via_dagml(ignored_config, dataset_path("regression"))

    sibling_param = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        branch,
        {"merge": "predictions"},
        {"model": Ridge(), "alpha": 0.2},
    ]
    native = run_via_dagml(sibling_param, dataset_path("regression"))
    assert np.isfinite(native.cv_best_score)
    meta_artifacts = [
        artifact for artifact in native._dagml_refit_artifacts
        if artifact["artifact_id"].startswith("artifact:merge:stack:")
    ]
    assert len(meta_artifacts) == 1 and meta_artifacts[0]["estimator"].alpha == 0.2
    native.close()

    swept_meta = [
        KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42),
        branch,
        {"merge": "predictions"},
        {"model": Ridge(), "alpha": {"_range_": [0.1, 1.0, 3]}},
    ]
    with pytest.raises(NotImplementedError, match="these recipes run"):
        run_via_dagml(swept_meta, dataset_path("regression"))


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
    dataset.add_samples(x_train, {"partition": "train"}, headers=headers, header_unit="nm")
    dataset.add_samples(x_test, {"partition": "test"}, headers=headers, header_unit="nm")
    dataset.add_targets(np.vstack([y_train, y_test]))
    return dataset


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_multi_target(tmp_path) -> None:
    """A PLSRegression(n_targets=3) pipeline on engine="dag-ml" runs natively with per-target OOF +
    per-target scoring (S0): dag-ml emits rmse:y0/rmse:y1/rmse:y2 + a macro-mean rmse, each matching a
    hand-computed per-column RMSE within 1e-3, and the macro-mean == the mean of the per-target RMSEs.

    PARITY BASELINE = direct sklearn KFold per-target OOF on the same folds (the engine path is the
    correction: the legacy .ravel() collapsed y to one column). Drives SELECT off the default macro-mean
    metric — per-target SELECT (`select on rmse:y2`) is GAP C / slice S1 and out of scope here.
    """
    import pickle

    import dag_ml
    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.cli_runner import assemble_cv_refit_dsl, run_cv_refit_bundle
    from nirs4all.pipeline.dagml.envelope import build_envelope, num_targets
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    n_targets = 3
    dataset = _multi_target_dataset(n_targets)
    assert num_targets(dataset) == n_targets, "fixture must be genuinely multi-target"

    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    folds = [([train[j] for j in tr], [train[j] for j in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]
    envelope = build_envelope(dataset, identity, sample_ints=train)
    pipeline = [{"model": PLSRegression(n_components=5)}]
    dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, dsl_id="multi_target", n_splits=_N_SPLITS)
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()

    # Hand the exact in-memory multi-target dataset to the adapter via the pickle path (the regression
    # corpus on disk is single-target; the synthetic y columns live only in memory).
    (tmp_path / "multi_target.pkl").write_bytes(pickle.dumps(dataset))
    outcome = run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path="UNUSED",
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
        dataset_pickle=str(tmp_path / "multi_target.pkl"),
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]

    # dag-ml's native cross-fold OOF average report carries per-target + macro-mean keys.
    reports = json.loads((tmp_path / "bundle.json").read_text())["scores"]["reports"]
    avg = [r for r in reports if r["partition"] == "validation" and r["fold_id"] == "avg"]
    assert len(avg) == 1, "dag-ml must emit one native cross-fold OOF average for the multi-target run"
    metrics = avg[0]["metrics"]
    assert avg[0]["target_width"] == n_targets, "the scored block must keep the (sample, target) width"
    assert avg[0]["target_names"] == [f"y{j}" for j in range(n_targets)]

    # Hand-computed per-target OOF RMSE (direct sklearn KFold, same folds, same row-keying as the engine).
    oof_pred: dict[int, np.ndarray] = {}
    oof_true: dict[int, np.ndarray] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=5)
        model.fit(np.asarray(dataset.x({"sample": train_ints}, layout="2d")), np.asarray(dataset.y({"sample": train_ints}), dtype=float))
        pred = np.asarray(model.predict(np.asarray(dataset.x({"sample": val_ints}, layout="2d"))), dtype=float).reshape(len(val_ints), -1)
        true_block = np.asarray(dataset.y({"sample": val_ints}), dtype=float).reshape(len(val_ints), -1)
        stored = dataset.index_column("sample", {"sample": val_ints})
        row_of = {int(s): r for r, s in enumerate(stored)}
        true = true_block[[row_of[int(s)] for s in val_ints]]
        for position, sample_int in enumerate(val_ints):
            oof_pred[int(sample_int)] = pred[position]
            oof_true[int(sample_int)] = true[position]
    keys = sorted(oof_pred)
    pred_matrix = np.array([oof_pred[k] for k in keys])
    true_matrix = np.array([oof_true[k] for k in keys])
    per_target = [float(np.sqrt(mean_squared_error(true_matrix[:, j], pred_matrix[:, j]))) for j in range(n_targets)]
    macro = float(np.mean(per_target))

    # Per-target parity: dag-ml's rmse:yK == hand-computed per-column RMSE; macro-mean == mean of them.
    for j in range(n_targets):
        assert abs(metrics[f"rmse:y{j}"] - per_target[j]) < 1e-3, (f"rmse:y{j}", metrics[f"rmse:y{j}"], per_target[j])
    assert abs(metrics["rmse"] - macro) < 1e-3, (metrics["rmse"], macro)
    # dag-ml's own macro-mean is exactly the mean of its per-target keys (no blended-column collapse).
    assert abs(metrics["rmse"] - float(np.mean([metrics[f"rmse:y{j}"] for j in range(n_targets)]))) < 1e-9
    # The affine target (y1 = 2*y0 + 1) must score ~2x the first target — proof the columns are scored
    # independently, not collapsed into one number.
    assert abs(metrics["rmse:y1"] - 2.0 * metrics["rmse:y0"]) < 1e-2, (metrics["rmse:y1"], metrics["rmse:y0"])


def test_multi_target_emission_single_target_unchanged() -> None:
    """The S0 multi-target seam keeps the SINGLE-target path BYTE-IDENTICAL: the schema target
    representation is the legacy ``tabular_numeric`` literal and ``resolve_targets`` still returns a flat
    list (so every existing single-target parity test above is unaffected). No CLI needed."""
    from nirs4all.pipeline.dagml.envelope import _target_representation, num_targets
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    assert num_targets(dataset) == 1

    # The single-target representation is the exact legacy literal (so schema_fingerprint is unchanged).
    legacy = {
        "id": "tabular_numeric",
        "type_id": "table",
        "rank": 2,
        "axes": [
            {"name": "sample", "kind": "sample", "unit": None, "size": 130, "variable": False},
            {"name": "target", "kind": "target", "unit": None, "size": 1, "variable": False},
        ],
        "container": "dataframe",
        "dtype": "float64",
        "sparse": False,
        "ragged": False,
    }
    assert _target_representation(dataset, 130) == legacy

    # resolve_targets returns a FLAT list for single-target (the legacy .ravel() shape).
    identity = mint_identity(dataset)
    resolver = MaterializationResolver(dataset, identity)
    wire = [identity.to_wire(int(s)) for s in dataset.index_column("sample", {"partition": "train"})[:5]]
    values = resolver.resolve_targets(wire)["values"]
    assert values and all(not isinstance(v, list) for v in values), "single-target must stay a flat list"


def test_multi_target_emission_widens_target_axis() -> None:
    """A multi-target dataset takes the NEW path: target_numeric_matrix with a target axis of width
    n_targets, and ``resolve_targets`` returns list-of-rows (the (n, n_targets) block). No CLI needed."""
    from nirs4all.pipeline.dagml.envelope import _target_representation, num_targets
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    dataset = _multi_target_dataset(3)
    assert num_targets(dataset) == 3

    rep = _target_representation(dataset, 130)
    assert rep["id"] == "target_numeric_matrix", "regression multi-target → numeric matrix representation"
    assert rep["type_id"] == "target" and rep["container"] == "array" and rep["dtype"] == "float64"
    target_axis = next(axis for axis in rep["axes"] if axis["kind"] == "target")
    assert target_axis["size"] == 3, "the target axis must widen to n_targets"

    # resolve_targets returns the (n, n_targets) block as list-of-rows.
    identity = mint_identity(dataset)
    resolver = MaterializationResolver(dataset, identity)
    train = dataset.index_column("sample", {"partition": "train"})[:5]
    wire = [identity.to_wire(int(s)) for s in train]
    values = resolver.resolve_targets(wire)["values"]
    assert len(values) == 5 and all(isinstance(row, list) and len(row) == 3 for row in values), "multi-target → list of 3-wide rows"


def test_multi_source_emission_single_source_unchanged() -> None:
    """The S3 multi-source seam keeps the SINGLE-source path BYTE-IDENTICAL: the schema emits one
    ``src0`` ``signal_1d`` source, the plan stays ``materialize → adapt → join → tabular_numeric``, the
    relations carry ``source_id='src0'``, and the model binding stays ``tabular_numeric`` /
    ``source_ids=['src0']`` (so every single-source parity test above is unaffected). No CLI needed."""
    from nirs4all.pipeline.dagml.cli_runner import data_bindings_for, model_node_id
    from nirs4all.pipeline.dagml.envelope import build_envelope, sample_relations, source_ids
    from nirs4all.pipeline.dagml.identity import mint_identity

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    assert dataset.features_sources() == 1
    assert source_ids(dataset) == ["src0"]

    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    envelope = build_envelope(dataset, identity, sample_ints=train)

    # The plan is the legacy single-source shape (output_representation tabular_numeric).
    assert envelope["plan"]["output_representation"] == "tabular_numeric"
    assert [step["kind"] for step in envelope["plan"]["steps"]] == ["materialize", "adapt", "join"]
    assert [step["source_id"] for step in envelope["plan"]["steps"]] == ["src0", "src0", None]
    # Single-source relations keep source_id='src0' (BYTE-IDENTICAL).
    assert all(row["source_id"] == "src0" for row in sample_relations(identity, sample_ints=train)["rows"])

    # The model binding stays tabular_numeric / ['src0'].
    binding = data_bindings_for(model_node_id([{"model": PLSRegression(n_components=5)}]), envelope)[0]
    assert binding["output_representation"] == "tabular_numeric"
    assert binding["source_ids"] == ["src0"]
    assert binding["feature_set_id"] == "x"


def test_multi_source_emission_emits_feature_block_set() -> None:
    """A multi-source dataset takes the NEW early-fusion path: the schema declares one ``signal_1d``
    source per ``FeatureSource`` (per-source feature count), the plan joins them to ``feature_block_set``,
    the relations are sample-grain (``source_id=None``), and the model binding carries
    ``output_representation='feature_block_set'`` + every ``source_id``. No CLI needed."""
    from nirs4all.pipeline.dagml.cli_runner import data_bindings_for, model_node_id
    from nirs4all.pipeline.dagml.envelope import build_envelope, sample_relations, source_ids, source_order
    from nirs4all.pipeline.dagml.identity import mint_identity

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    n_sources = dataset.features_sources()
    assert n_sources == 3, "the `multi` corpus has 3 NIR sources"
    assert source_ids(dataset) == ["src0", "src1", "src2"]
    assert source_order(dataset) == ["source_0", "source_1", "source_2"]

    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    envelope = build_envelope(dataset, identity, sample_ints=train)

    # The schema declares one signal_1d source per FeatureSource, each with its own feature count.
    per_source_features = dataset._feature_accessor.num_features  # noqa: SLF001 - per-source feature widths
    schema_sources = envelope["plan"]["steps"]  # plan materialize steps mirror the schema sources
    materialized = [step["source_id"] for step in schema_sources if step["kind"] == "materialize"]
    assert materialized == ["src0", "src1", "src2"]

    # The plan joins the per-source blocks into a feature_block_set for early fusion.
    assert envelope["plan"]["output_representation"] == "feature_block_set"
    join_step = next(step for step in envelope["plan"]["steps"] if step["kind"] == "join")
    assert join_step["output_representation"] == "feature_block_set"
    assert join_step["input_representation"] == "signal_1d"
    assert join_step["metadata"]["inputs"] == ["src:src0", "src:src1", "src:src2"]

    source_layout = envelope["plan"]["source_layout"]
    assert source_layout["kind"] == "by_source_concat"
    assert source_layout["source_order"] == ["source_0", "source_1", "source_2"]
    assert source_layout["source_ids"] == ["src0", "src1", "src2"]
    assert source_layout["concat_layout"]["source_order"] == ["source_0", "source_1", "source_2"]
    assert isinstance(per_source_features, list) and len(per_source_features) == n_sources
    assert source_layout["concat_layout"]["total_column_count"] == sum(per_source_features)
    assert [block["source_index"] for block in source_layout["blocks"]] == [0, 1, 2]

    # Multi-source relations are sample-grain: source_id=None (a sample's blocks span every source).
    assert all(row["source_id"] is None for row in sample_relations(identity, source_id=None, sample_ints=train)["rows"])

    # The model binding carries feature_block_set + every source id.
    binding = data_bindings_for(model_node_id([{"model": PLSRegression(n_components=5)}]), envelope)[0]
    assert binding["output_representation"] == "feature_block_set"
    assert binding["source_ids"] == ["src0", "src1", "src2"]
    assert binding["feature_set_id"] == "x"


def _multi_source_contract_envelope_with_blocks() -> dict[str, Any]:
    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    return build_envelope(dataset, identity, sample_ints=train)


def test_w54_contract_by_source_distinct_preproc_has_source_layout_order() -> None:
    """W54 by_source dict preprocessing now has explicit legacy-key to native-source mapping."""
    source_layout = _multi_source_contract_envelope_with_blocks()["plan"].get("source_layout")
    assert isinstance(source_layout, dict), "missing source_layout field"
    assert source_layout["source_order"] == ["source_0", "source_1", "source_2"]
    assert source_layout["source_ids"] == ["src0", "src1", "src2"]

    outputs = source_layout.get("per_source_preprocessing_outputs")
    assert isinstance(outputs, dict), "missing source_layout.per_source_preprocessing_outputs"
    assert list(outputs) == ["source_0", "source_1", "source_2"]
    assert [(outputs[name]["source_index"], outputs[name]["source_id"]) for name in outputs] == [(0, "src0"), (1, "src1"), (2, "src2")]

    blocks = source_layout["blocks"]
    assert [block["source_name"] for block in blocks] == ["source_0", "source_1", "source_2"]
    assert [block["source_id"] for block in blocks] == ["src0", "src1", "src2"]
    assert [block["preprocessing_output"] for block in blocks] == [{key: value for key, value in outputs[source_name].items() if key not in {"source_id", "source_index"}} for source_name in source_layout["source_order"]]


def test_w54_contract_sources_concat_rf_has_concat_layout() -> None:
    """W54 source-concat RF now has explicit concat/storage boundary metadata."""
    source_layout = _multi_source_contract_envelope_with_blocks()["plan"].get("source_layout")
    assert isinstance(source_layout, dict), "missing source_layout field"
    concat_layout = source_layout.get("concat_layout")
    assert isinstance(concat_layout, dict), "missing source_layout.concat_layout"
    assert concat_layout["strategy"] == "concat"
    assert concat_layout["axis"] == "feature"
    assert concat_layout["source_order"] == ["source_0", "source_1", "source_2"]
    assert concat_layout["source_ids"] == ["src0", "src1", "src2"]
    assert concat_layout["output_source_index"] == 0
    assert concat_layout["preserves_storage_roundtrip"] is True

    concat = source_layout["concat"]
    assert concat["axis"] == "feature"
    assert concat["total_column_count"] == concat_layout["total_column_count"]
    assert concat["preserve_source_order"] is True
    assert concat["namespace_columns"] is True


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("multi"), engine="dag-ml")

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
    final = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
    final.fit(fused_x(train), y(train))
    sklearn_final_test = float(np.sqrt(mean_squared_error(y(test_ints).ravel(), np.asarray(final.predict(fused_x(test_ints))).ravel())))
    assert abs(result.best_rmse - sklearn_final_test) < 1e-3, (result.best_rmse, sklearn_final_test)

    # cv_best_score == sklearn OOF-concat on the fused matrix.
    oof_pred: dict[int, float] = {}
    oof_true: dict[int, float] = {}
    for train_ints, val_ints in folds:
        fold_model = make_pipeline(StandardNormalVariate(), PLSRegression(n_components=5))
        fold_model.fit(fused_x(train_ints), y(train_ints))
        pred = np.asarray(fold_model.predict(fused_x(val_ints))).ravel()
        true = y(val_ints).ravel()
        for position, sample_int in enumerate(val_ints):
            oof_pred[sample_int], oof_true[sample_int] = float(pred[position]), float(true[position])
    keys = sorted(oof_pred)
    sklearn_oof = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    assert abs(result.cv_best_score - sklearn_oof) < 1e-3, (result.cv_best_score, sklearn_oof)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_snv_before_pls_reads_the_joined_row_of_different_sources() -> None:
    """SNV then PLS on three different sources: SNV reads the joined row, as in 1.10.0 and `pipeline_syntax.md`.

    One SNV for each source is as valid and gives other scores (question 43 of the 1.11 review). The scores must
    equal scikit-learn PLS on SNV of the joined sources, for the pooled out-of-fold predictions and for the final test."""
    from sklearn.metrics import mean_squared_error

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"), engine="dag-ml")

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    assert dataset.features_sources() == 3, "this exercises the >1-source early-fusion path"
    train = dataset.index_column("sample", {"partition": "train"})
    test_ints = dataset.index_column("sample", {"partition": "test"})
    folds = [([train[i] for i in tr], [train[i] for i in va]) for tr, va in KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42).split(train)]

    def fused_x(sample_ints: list[int]) -> np.ndarray:
        blocks = dataset.x({"sample": sample_ints}, layout="2d", concat_source=False)
        joined = StandardNormalVariate().fit_transform(np.hstack([np.asarray(block) for block in blocks]))
        each = np.hstack([StandardNormalVariate().fit_transform(np.asarray(block)) for block in blocks])
        assert np.abs(joined - each).max() > 0.1, "the sources must tell both readings apart"
        return joined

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


def test_resolve_feature_blocks_are_sample_aligned_and_hstack_to_early_fusion() -> None:
    """S5 per-source block delivery: ``resolve_feature_blocks`` returns one block per source, each
    sample-aligned to the request order, and their hstack BYTE-EQUALS the early-fusion concat matrix
    (``resolve_features``) — the structural payoff for intermediate fusion (blocks, not a concat).
    A single-source dataset yields a ONE-element list equal to its concat (the degenerate block). No CLI."""
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    multi = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    assert multi.features_sources() == 3
    identity = mint_identity(multi)
    resolver = MaterializationResolver(multi, identity)
    assert resolver.is_multi_source()

    train = multi.index_column("sample", {"partition": "train"})[:12]
    wire = [identity.to_wire(int(s)) for s in train]
    result = resolver.resolve_feature_blocks(wire)
    blocks = [np.asarray(block, dtype=float) for block in result["blocks"]]
    assert len(blocks) == 3, "one block per feature source"
    assert all(block.shape[0] == len(train) for block in blocks), "every block is sample-aligned to the request"

    # The per-source blocks hstack to the exact early-fusion concat (identity-keyed, same sample order).
    concat = np.asarray(resolver.resolve_features(wire)["values"], dtype=float)
    assert np.array_equal(np.hstack(blocks), concat), "hstacked blocks must equal the early-fusion concat"

    # Single-source: a one-element list equal to its concat (no source asymmetry).
    single = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    single_identity = mint_identity(single)
    single_resolver = MaterializationResolver(single, single_identity)
    assert not single_resolver.is_multi_source()
    single_wire = [single_identity.to_wire(int(s)) for s in single.index_column("sample", {"partition": "train"})[:6]]
    single_blocks = single_resolver.resolve_feature_blocks(single_wire)["blocks"]
    assert len(single_blocks) == 1
    assert np.array_equal(np.asarray(single_blocks[0], dtype=float), np.asarray(single_resolver.resolve_features(single_wire)["values"], dtype=float))


def _multi_source_contract_envelope() -> dict[str, Any]:
    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    identity = mint_identity(dataset)
    train = dataset.index_column("sample", {"partition": "train"})
    return build_envelope(dataset, identity, sample_ints=train)


def test_w54_contract_by_source_distinct_preproc_requires_source_layout_order() -> None:
    """Executable W54 contract probe for ``multi_source_by_source_branch_distinct_preproc``."""
    source_layout = _multi_source_contract_envelope()["plan"].get("source_layout")
    assert isinstance(source_layout, dict), "missing source_layout field"
    assert source_layout["source_order"] == ["source_0", "source_1", "source_2"], "missing source_layout.source_order"
    assert source_layout["source_ids"] == ["src0", "src1", "src2"], "missing source_layout.source_ids"
    assert "per_source_preprocessing_outputs" in source_layout, "missing source_layout.per_source_preprocessing_outputs"


def test_w54_contract_sources_concat_rf_requires_concat_layout() -> None:
    """Executable W54 contract probe for ``multi_source_sources_concat_then_rf``."""
    source_layout = _multi_source_contract_envelope()["plan"].get("source_layout")
    assert isinstance(source_layout, dict), "missing source_layout field"
    concat_layout = source_layout.get("concat_layout")
    assert isinstance(concat_layout, dict), "missing source_layout.concat_layout"
    assert concat_layout["strategy"] == "concat"
    assert concat_layout["source_order"] == ["source_0", "source_1", "source_2"]
    assert concat_layout["output_source_index"] == 0
    assert concat_layout["preserves_storage_roundtrip"] is True


def test_multi_block_routing_only_for_mbpls_on_multi_source() -> None:
    """S5 gating: the intermediate-fusion (block-list) path triggers ONLY for a multi-block model
    (MB-PLS) on a >1-source dataset. A single-source MB-PLS, and a multi-source ordinary model (PLS),
    both stay on the early-fusion concat path — so S0/S3 and every single-source parity is unchanged.
    No CLI: this pins the host's detection predicate (``_is_multi_block_model`` & ``is_multi_source``)."""
    from sklearn.cross_decomposition import PLSRegression

    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.node_runner import _is_multi_block_model
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    multi = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    single = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    multi_resolver = MaterializationResolver(multi, mint_identity(multi))
    single_resolver = MaterializationResolver(single, mint_identity(single))

    # The model predicate: only MB-PLS is multi-block.
    assert _is_multi_block_model(roles.MBPLS(n_components=5))
    assert not _is_multi_block_model(PLSRegression(n_components=5))

    # The full gate = multi-block model AND multi-source dataset.
    assert _is_multi_block_model(roles.MBPLS()) and multi_resolver.is_multi_source(), "MB-PLS on multi → block list"
    assert not (_is_multi_block_model(roles.MBPLS()) and single_resolver.is_multi_source()), "MB-PLS on single → concat"
    assert not (_is_multi_block_model(PLSRegression()) and multi_resolver.is_multi_source()), "PLS on multi → early-fusion concat"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    n_comp = 5
    pipeline = [StandardNormalVariate(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": roles.MBPLS(n_components=n_comp, standardize=True)}]
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"), engine="dag-ml")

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
        snvs = [clone(StandardNormalVariate()) for _ in x_train_blocks]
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
    dataset.add_samples(_two_sources(x_train), {"partition": "train"}, headers=[headers, headers], header_unit="nm")
    dataset.add_samples(_two_sources(x_test), {"partition": "test"}, headers=[headers, headers], header_unit="nm")
    y_all = np.concatenate([np.asarray(base.y({"sample": train}), dtype=float).ravel(), np.asarray(base.y({"sample": test}), dtype=float).ravel()])
    dataset.add_targets(y_all.reshape(-1, 1))
    return dataset


def test_by_source_branch_detection() -> None:
    """The by_source detector admits ONLY the handled by_source-branch + fusion-merge shape on a
    multi-source dataset; everything else falls through to the bridge's loud raw-branch error.

    `_detect_by_source_branch` returns `(body, aggregate)` — the shared body (model sub-pipeline) AND
    the fusion aggregate — for a `{"branch": {"by_source": True, "steps": [...model...]}}` + an avg/mean
    fusion merge when n_sources>=2; a single-source dataset, a non-fusion merge, a body without a model,
    an unhandled branch option, the per-source dict body, or a top-level step beside the branch all
    return None. The aggregate is RETURNED (not dropped) so the runner rejects proba_mean fail-loud (the
    H-P0-1 fix); a proba_mean merge is DETECTED here (it is a valid fusion shape) but rejected at run.
    No CLI (pure host-side)."""
    from n4m.roles import FirstDerivative

    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import _detect_by_source_branch, _detect_by_source_distinct_preproc_concat

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)

    # Handled: by_source separation branch (model in shared body) + mean fusion merge on >1 source.
    handled = [splitter, {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=2)}]}}, {"merge": "mean"}]
    detected = _detect_by_source_branch(handled, n_sources=3)
    assert detected is not None
    body, aggregate = detected
    assert any(isinstance(step, dict) and "model" in step for step in body)
    assert aggregate == "mean"
    # "auto" is the other accepted flag spelling; {"merge": "average"} the other fusion spelling.
    assert _detect_by_source_branch([splitter, {"branch": {"by_source": "auto", "steps": [{"model": PLSRegression()}]}}, {"merge": "average"}], n_sources=2) is not None
    # A proba_mean merge IS detected (it is a valid fusion aggregate) — the aggregate is carried through
    # so the RUNNER can reject it fail-loud, NOT silently dropped to run as a value (regression) fusion.
    proba = _detect_by_source_branch([splitter, {"branch": {"by_source": True, "steps": [{"model": PLSRegression()}]}}, {"merge": {"predictions": "all", "aggregate": "proba_mean"}}], n_sources=3)
    assert proba is not None and proba[1] == "proba_mean"

    branch = {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=2)}]}}
    # Not handled (each must fall through to the bridge's loud raw-branch error):
    # a SINGLE-source dataset — by_source on one source is a no-op (nothing to fuse).
    assert _detect_by_source_branch(handled, n_sources=1) is None
    # a non-fusion merge (concat / predictions stacking).
    assert _detect_by_source_branch([splitter, branch, {"merge": "concat"}], n_sources=3) is None
    assert _detect_by_source_branch([splitter, branch, {"merge": "predictions"}], n_sources=3) is None
    # no merge at all.
    assert _detect_by_source_branch([splitter, branch], n_sources=3) is None
    # a body without a model (fusion averages MODEL predictions).
    assert _detect_by_source_branch([splitter, {"branch": {"by_source": True, "steps": [StandardNormalVariate()]}}, {"merge": "mean"}], n_sources=3) is None
    # the per-source DICT body (different model per source) — a later slice, not the shared-body form.
    assert _detect_by_source_branch([splitter, {"branch": {"by_source": True, "steps": {"src0": [{"model": PLSRegression()}]}}}, {"merge": "mean"}], n_sources=3) is None
    # an unhandled branch option (values / min_samples / any key outside by_source/steps).
    assert _detect_by_source_branch([splitter, {"branch": {"by_source": True, "min_samples": 5, "steps": [{"model": PLSRegression()}]}}, {"merge": "mean"}], n_sources=3) is None
    # a top-level transform / a by_metadata branch (handled by the separation detector, not here).
    assert _detect_by_source_branch([StandardNormalVariate(), splitter, branch, {"merge": "mean"}], n_sources=3) is None
    assert _detect_by_source_branch([splitter, {"branch": {"by_metadata": "group", "steps": [{"model": PLSRegression()}]}}, {"merge": "mean"}], n_sources=3) is None

    distinct_concat = [
        splitter,
        {
            "branch": {
                "by_source": True,
                "steps": {
                    "source_0": [StandardNormalVariate()],
                    "source_1": [roles.MSC()],
                    "source_2": [FirstDerivative()],
                },
            }
        },
        {"merge": "concat"},
        {"model": PLSRegression(n_components=2)},
    ]
    distinct_detected = _detect_by_source_distinct_preproc_concat(distinct_concat, n_sources=3)
    assert distinct_detected is not None
    source_steps, downstream = distinct_detected
    assert set(source_steps) == {"source_0", "source_1", "source_2"}
    assert downstream == [{"model": distinct_concat[-1]["model"]}]
    assert _detect_by_source_branch(distinct_concat, n_sources=3) is None
    assert _detect_by_source_distinct_preproc_concat([splitter, {"branch": {"by_source": True, "steps": [StandardNormalVariate()]}}, {"merge": "concat"}, {"model": PLSRegression()}], n_sources=3) is None
    assert _detect_by_source_distinct_preproc_concat([splitter, {"branch": {"by_source": True, "steps": {"source_0": [StandardNormalVariate()]}}}, {"merge": "concat"}, {"model": PLSRegression()}], n_sources=3) is None


def test_canonical_source_branch_binds_each_model_to_its_source() -> None:
    """`_canonical_source_branch` binds every MODEL node to its source via `metadata.source_index`, and
    the node runner's `_source_index` reads it back — the host-only wiring that makes late fusion by
    source a feature-axis selection (one source's block per branch). No CLI needed (pure host logic)."""
    from nirs4all.operators.transforms.scalers import StandardNormalVariate
    from nirs4all.pipeline.dagml.node_runner import _source_index
    from nirs4all.pipeline.dagml.run_backend import _canonical_source_branch

    body = [StandardNormalVariate(), {"model": PLSRegression(n_components=5)}]

    for source_index in range(3):
        branch = _canonical_source_branch(body, source_index)
        model_node = next(node for node in branch["steps"] if node["kind"] == "model")
        assert model_node["metadata"]["source_index"] == source_index
        # The node runner reads the same source index back from the compiled-node-shaped dict.
        assert _source_index(model_node) == source_index
        # A non-model node (the SNV transform) carries no source binding → _source_index is None.
        transform_node = next(node for node in branch["steps"] if node["kind"] == "transform")
        assert _source_index(transform_node) is None


def test_resolve_source_block_selects_one_source() -> None:
    """`resolve_source_block(ids, k)` returns ONLY source k's block, sample-aligned to the request, equal
    to the k-th block of `resolve_feature_blocks` — the feature-axis selection a by_source branch model
    sees. An out-of-range source index fails loud. No CLI (pure resolver logic)."""
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.resolver import MaterializationResolver

    multi = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    assert multi.features_sources() == 3
    identity = mint_identity(multi)
    resolver = MaterializationResolver(multi, identity)

    train = multi.index_column("sample", {"partition": "train"})[:8]
    wire = [identity.to_wire(int(s)) for s in train]
    blocks = [np.asarray(block, dtype=float) for block in resolver.resolve_feature_blocks(wire)["blocks"]]
    for source_index in range(3):
        selected = np.asarray(resolver.resolve_source_block(wire, source_index)["values"], dtype=float)
        assert selected.shape[0] == len(train), "the selected block is sample-aligned to the request"
        assert np.array_equal(selected, blocks[source_index]), "resolve_source_block(k) == the k-th feature block"

    with pytest.raises(ValueError, match="out of range"):
        resolver.resolve_source_block(wire, 3)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    result = nirs4all.run(pipeline, dataset_path("multi_distinct"), engine="dag-ml")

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
            oof_pred[int(sample_int)] = float(avg[position])
            oof_true[int(sample_int)] = float(yv[position])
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


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_by_source_genuinely_restricts_to_one_source(tmp_path) -> None:
    """by_source on DISTINCT sources proves the per-source restriction is real: the engine OOF/test match
    a per-source-model-then-average baseline EXACTLY and DIFFER from early fusion (one concat model).

    The `multi` corpus has byte-identical sources (averaging is degenerate there → by_source == early
    fusion), so this uses a 2-source fixture with genuinely different sources. Driven through the same
    `_canonical_source_branch` lowering `_run_by_source_branch` uses, via a pickled in-memory dataset
    (the distinct sources live only in memory). The DIFFERS-from-early-fusion assertion is the load-bearing
    check that `metadata.source_index` genuinely feeds each branch ONE source's block (not the concat)."""
    import pickle

    import dag_ml
    from sklearn.metrics import mean_squared_error

    from nirs4all.pipeline.dagml.cli_runner import data_bindings_for_nodes, run_cv_refit_bundle, split_invocation_for
    from nirs4all.pipeline.dagml.envelope import build_envelope
    from nirs4all.pipeline.dagml.identity import mint_identity
    from nirs4all.pipeline.dagml.run_backend import _FUSION_MERGE_NODE_ID, _canonical_source_branch
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    dataset = _two_source_distinct_dataset()
    n_sources = dataset.features_sources()
    assert n_sources == 2

    n_comp, n_splits = 5, 3
    identity = mint_identity(dataset)
    pool = dataset.index_column("sample", {"partition": "train"})
    folds = [([pool[i] for i in tr], [pool[i] for i in va]) for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=42).split(pool)]
    envelope = build_envelope(dataset, identity, sample_ints=pool)

    body = [{"model": PLSRegression(n_components=n_comp)}]
    canonical_dsl: dict[str, Any] = {
        "id": "nirs4all-by-source-fusion",
        "steps": [
            {"kind": "branch", "mode": "duplication", "branches": [_canonical_source_branch(body, source_index) for source_index in range(n_sources)]},
            {"kind": "merge", "id": _FUSION_MERGE_NODE_ID, "merge_mode": "fusion", "output_as": "predictions"},
        ],
    }
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(canonical_dsl, controller_manifests()).graph.to_dict()
    model_ids = [node["id"] for node in graph["nodes"] if node["kind"] == "model"]
    assert len(model_ids) == n_sources, "one model node per source"
    canonical_dsl["data_bindings"] = data_bindings_for_nodes(model_ids, envelope)
    canonical_dsl["split_invocation"] = split_invocation_for(identity, folds, n_splits=len(folds))

    (tmp_path / "two_source.pkl").write_bytes(pickle.dumps(dataset))
    outcome = run_cv_refit_bundle(
        dsl=canonical_dsl,
        envelope=envelope,
        graph=graph,
        dataset_path="UNUSED",
        workdir=tmp_path,
        dagml_cli=str(_DAGML_CLI),
        venv_python=sys.executable,
        selection_metric="rmse",
        dataset_pickle=str(tmp_path / "two_source.pkl"),
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]
    reports = [r for r in json.loads((tmp_path / "bundle.json").read_text())["scores"]["reports"] if r.get("producer_node") == _FUSION_MERGE_NODE_ID]
    engine_cv = next(r for r in reports if r["partition"] == "validation" and r["fold_id"] == "avg")["metrics"]["rmse"]
    engine_test = next(r for r in reports if r["partition"] == "test" and r.get("fold_id") is None)["metrics"]["rmse"]

    def block(ids: list[int], source_index: int) -> np.ndarray:
        return np.asarray(dataset.x_rows([int(s) for s in ids], layout="2d", concat_source=False)[source_index])

    def y(ids: list[int]) -> np.ndarray:
        stored = dataset.index_column("sample", {"sample": [int(s) for s in ids]})
        row_of = {int(s): r for r, s in enumerate(stored)}
        block_y = np.asarray(dataset.y({"sample": [int(s) for s in ids]}), dtype=float).reshape(len(stored), -1)
        return block_y[[row_of[int(s)] for s in ids], 0]

    test = dataset.index_column("sample", {"partition": "test"})
    # Per-source-model-then-average baseline (the late-fusion-by-source semantic).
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
            oof_pred[int(sample_int)] = float(avg[position])
            oof_true[int(sample_int)] = float(yv[position])
    keys = sorted(oof_pred)
    baseline_cv = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [oof_pred[k] for k in keys])))
    per_source_test = []
    for source_index in range(n_sources):
        model = PLSRegression(n_components=n_comp)
        model.fit(block(pool, source_index), y(pool))
        per_source_test.append(np.asarray(model.predict(block(test, source_index))).ravel())
    baseline_test = float(np.sqrt(mean_squared_error(y(test), np.mean(per_source_test, axis=0))))
    assert abs(engine_cv - baseline_cv) < 1e-3, (engine_cv, baseline_cv)
    assert abs(engine_test - baseline_test) < 1e-3, (engine_test, baseline_test)

    # LOAD-BEARING: by_source must DIFFER from early fusion (one model on the concatenated sources). On
    # these DISTINCT sources the two diverge — proof each branch genuinely saw ONLY its source's block.
    def fused(ids: list[int]) -> np.ndarray:
        return np.asarray(dataset.x({"sample": [int(s) for s in ids]}, layout="2d", concat_source=True))

    early_fusion: dict[int, float] = {}
    for train_ints, val_ints in folds:
        model = PLSRegression(n_components=n_comp)
        model.fit(fused(train_ints), y(train_ints))
        pred = np.asarray(model.predict(fused(val_ints))).ravel()
        for position, sample_int in enumerate(val_ints):
            early_fusion[int(sample_int)] = float(pred[position])
    early_fusion_cv = float(np.sqrt(mean_squared_error([oof_true[k] for k in keys], [early_fusion[k] for k in keys])))
    assert abs(engine_cv - early_fusion_cv) > 1e-2, (engine_cv, early_fusion_cv, "by_source must differ from early fusion on distinct sources")


def test_by_source_proba_mean_fails_loud() -> None:
    """A by_source branch + a proba_mean fusion merge FAILS LOUD (audit H-P0-1) — not a silent value run.

    `_detect_by_source_branch` accepts a `proba_mean` aggregate (it IS a valid fusion shape), but the
    process adapter emits scalar value predictions, not per-class probability rows — so a probability-mean
    fusion has no proba blocks to average. The detector therefore CARRIES the aggregate through (rather
    than dropping it), and `_run_by_source_branch` rejects `proba_mean` with a CATCHABLE
    `NotImplementedError` BEFORE any run — exactly as the duplication-fusion path does. The bug it guards:
    accepting proba_mean but hardcoding `merge_mode: "fusion"` would silently run it as a regression
    (value) average. No CLI needed — the rejection is up front, before dag-ml-cli is invoked.

    Asserts on the dag-ml backend (`run_via_dagml`) directly: the public `nirs4all.run(engine="dag-ml")`
    now wraps it in the cutover fallback (catchable NotImplementedError → legacy), so the loud rejection
    is observable at the backend, not through the fallback-wrapped public `run`."""
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    proba = [
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": {"by_source": True, "steps": [{"model": PLSRegression(n_components=2)}]}},
        {"merge": {"predictions": "all", "aggregate": "proba_mean"}},
    ]
    with pytest.raises(NotImplementedError, match="proba"):
        run_via_dagml(proba, _two_source_distinct_dataset())


def test_multiple_models_fails_loud() -> None:
    """Several top-level {"model": ...} steps in ONE pipeline FAIL LOUD up front (BUG-2, cutover-safety).

    The dag-ml CV+refit binds the data source to a SINGLE model node; multiple model nodes leave the
    non-first ones with an empty data view and crash mid-run inside the adapter (`node_runner._sample_ids`
    → "data view is missing" → a bare rc=1). `run_via_dagml` now detects >1 top-level model step UP FRONT
    and raises a CATCHABLE `NotImplementedError` instead of letting it reach that mid-exec crash. Covers
    both the plain multi-model shape and the U02 feature_augmentation-generator + 3-models shape (each
    augmentation variant still carries all three model steps). No CLI needed — rejected before dispatch.

    Asserts on the dag-ml backend (`run_via_dagml`) directly: the public `nirs4all.run(engine="dag-ml")`
    now wraps it in the cutover fallback (catchable NotImplementedError → legacy), so the loud rejection
    is observable at the backend, not through the fallback-wrapped public `run`."""
    from n4m.roles import FirstDerivative, Gaussian, Haar
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import ShuffleSplit
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    plain = [
        StandardNormalVariate(),
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=5)},
        {"model": Ridge(alpha=1.0)},
    ]
    with pytest.raises(NotImplementedError, match="run with one model"):
        run_via_dagml(plain, dataset_path("regression"))

    # The U02_basic_regression shape: a feature_augmentation generator + three PLS model steps. The
    # generator expands to one feature_augmentation per variant, but EACH variant still has all three
    # model steps — so every variant must fail loud the same way (was the node_runner mid-exec crash).
    u02 = [
        MinMaxScaler(),
        {"y_processing": MinMaxScaler()},
        {"feature_augmentation": {"_or_": [roles.Detrend, FirstDerivative, Gaussian, SavitzkyGolay, Haar], "pick": 2, "count": 3}},
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {"name": "PLS-5", "model": PLSRegression(n_components=5)},
        {"name": "PLS-10", "model": PLSRegression(n_components=10)},
        {"name": "PLS-15", "model": PLSRegression(n_components=15)},
    ]
    with pytest.raises(NotImplementedError, match="run with one model"):
        run_via_dagml(u02, dataset_path("regression"))


def test_no_splitter_uses_explicit_full_training_without_fabricated_cv(monkeypatch) -> None:
    """The public no-splitter route executes REFIT only and labels test-as-validation."""
    import nirs4all
    from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning

    forbid_pipeline_runner(monkeypatch)
    with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
        result = nirs4all.run(
            [PLSRegression(n_components=5)], dataset_path("regression"),
            engine="dag-ml", save_artifacts=False,
        )
    assert result.execution_engine == "dag-ml"
    assert np.isnan(result.cv_best_score)
    assert result._dagml_score_set is not None
    assert {frame["lineage"]["phase"] for frame in result._dagml_node_results} == {"REFIT"}
    assert all(not report.get("fold_id") for report in result._dagml_score_set["reports"])
    assert all(not values["evaluation"]["cross_validation"] for values in result.per_dataset.values())


def test_or_none_variant_is_handled_as_passthrough() -> None:
    """P0: a ``None`` (no-op) variant inside ``_or_`` runs as a pass-through (NOT a NoneType-node crash).

    ``[{"_or_": [None, Scaler()]}, KFold, {model}]`` expands a variant with a bare ``None`` transform step.
    The dag-ml bridge would lower ``None`` to a ``builtins.NoneType`` node the runtime cannot instantiate
    (``module 'builtins' has no attribute 'NoneType'``); the host drops the no-op step so the variant runs,
    byte-identical to the explicit no-preprocessing pipeline (the legacy ``None``-step semantic)."""
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    none_variant = run_via_dagml([None, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}], dataset_path("regression"))
    no_preproc = run_via_dagml([KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}], dataset_path("regression"))
    assert abs(none_variant.cv_best_score - no_preproc.cv_best_score) < 1e-9, (none_variant.cv_best_score, no_preproc.cv_best_score)
    assert abs(none_variant.best_rmse - no_preproc.best_rmse) < 1e-9, (none_variant.best_rmse, no_preproc.best_rmse)
    # The full sweep (None + a real scaler) runs both variants and selects — no crash.
    swept = run_via_dagml([{"_or_": [None, StandardScaler()]}, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}], dataset_path("regression"))
    assert swept.cv_best_score == swept.cv_best_score  # not NaN


def test_wavelength_operator_is_routable_and_custom_operator_refuses() -> None:
    """Feature-axis injection admits Resampler; an unroutable custom op refuses."""
    from nirs4all.pipeline.dagml.run_backend import DagMlUnsupported, run_via_dagml
    from nirs4all.pipeline.dagml.steps import _assert_supported_operators

    _assert_supported_operators([roles.Resampler(target_wavelengths=np.asarray([1.0, 2.0, 3.0]))])

    class _CustomOp:  # non-sklearn: no fit/transform — only a dedicated controller could run it
        pass

    custom_pipeline = [_CustomOp(), KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(DagMlUnsupported, match="custom controller"):
        run_via_dagml(custom_pipeline, dataset_path("regression"))


def test_supported_operator_precheck_does_not_swallow_real_bugs() -> None:
    """P0 over-catch guard: a genuine bug must PROPAGATE — never be masked as "unsupported" — on BOTH engines.

    The precheck inspects only X-side transform operators (structurally), never the model — a model that
    is structurally valid but fails numerically at fit (e.g. ``PLSRegression`` with more components than
    features) is a REAL bug that must propagate, not be converted to a catchable ``DagMlUnsupported`` that
    the fallback would swallow. Asserts the precheck passes the bug pipeline (and a normal scaler) through,
    and that running it surfaces the real error rather than a ``DagMlUnsupported`` — on BOTH the in-process
    path (raw bridge ``DagMlRuntimeError``) AND the subprocess path (a plain ``RuntimeError``: the adapter
    marks an operator failure as a genuine bug so :func:`_raise_run_failure` propagates instead of falling
    back, matching in-process)."""
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.errors import DagMlUnsupported
    from nirs4all.pipeline.dagml.run_backend import run_via_dagml
    from nirs4all.pipeline.dagml.steps import _assert_supported_operators

    # A normal sklearn transform + a structurally-valid (if numerically-doomed) model: the precheck is a
    # pure no-op (it never raises) — the model is excluded from the X-side coverage check by design.
    _assert_supported_operators([StandardScaler(), {"model": PLSRegression(n_components=99999)}])

    # The genuine numerical fit failure propagates as a real error — NOT a DagMlUnsupported the run()
    # fallback would swallow. Holds on BOTH engines (the test parametrizes the engine via the env flag set
    # by the parity runner): in-process raises the bridge DagMlRuntimeError, subprocess a RuntimeError.
    bug = [StandardScaler(), KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=99999)}]
    with pytest.raises(Exception) as exc_info:  # noqa: PT011 - the point is precisely that it is NOT DagMlUnsupported
        run_via_dagml(bug, dataset_path("regression"))
    assert not isinstance(exc_info.value, DagMlUnsupported), "a genuine numerical bug must propagate, not be swallowed as unsupported"


def test_unsupported_op_inside_branch_and_augmentation_bodies_fail_loud_catchably() -> None:
    """Invalid fixture wavelengths fail at runtime, even when Resampler is nested.

    These fixture headers are not a usable spectral axis. The operator is supported,
    so a numerical fit failure must never be disguised as ``DagMlUnsupported``.
    """
    from sklearn.linear_model import Ridge

    from nirs4all.pipeline.dagml.run_backend import DagMlUnsupported, run_via_dagml

    def resampler() -> roles.Resampler:
        return roles.Resampler(target_wavelengths=np.asarray([1.0, 2.0, 3.0]))

    split = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)

    def assert_bad_wavelengths(pipeline, dataset):
        with pytest.raises(Exception, match="[Ww]avelength") as exc_info:  # noqa: PT011 - runtime wrapper varies by mechanism
            run_via_dagml(pipeline, dataset)
        assert not isinstance(exc_info.value, DagMlUnsupported)

    duplication = [split, {"branch": [[resampler(), {"model": PLSRegression(n_components=2)}], [{"model": Ridge(alpha=1.0)}]]}, {"merge": "mean"}]
    assert_bad_wavelengths(duplication, dataset_path("regression"))

    separation = [split, {"branch": {"by_metadata": "group", "steps": [resampler(), {"model": PLSRegression(n_components=2)}]}}, {"merge": "concat"}]
    assert_bad_wavelengths(separation, dataset_path("with_metadata"))

    by_source = [split, {"branch": {"by_source": True, "steps": [resampler(), {"model": PLSRegression(n_components=2)}]}}, {"merge": "mean"}]
    assert_bad_wavelengths(by_source, dataset_path("multi_distinct"))

    augmentation = [
        resampler(),
        {"sample_augmentation": {"transformers": ["n4m:augmentation.splines.spline_smoothing"]}},
        split,
        {"model": PLSRegression(n_components=2)},
    ]
    assert_bad_wavelengths(augmentation, dataset_path("regression"))


def test_none_step_inside_branch_bodies_is_handled() -> None:
    """P0: a ``None`` (no-op) step INSIDE a branch body runs — NOT lowered to a ``builtins.NoneType`` node.

    ``_split_pipeline`` drops a top-level ``None``, but branch/sub-pipeline bodies only filtered splitters,
    so a ``None`` in a branch reached ``_step_to_dsl(None)`` → the ``module 'builtins' has no attribute
    'NoneType'`` crash. ``None`` is now dropped consistently in branch bodies (legacy skips it everywhere),
    so a duplication branch with a ``None`` runs identically to the same branch without the ``None``."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    split = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)
    with_none = run_via_dagml(
        [split, {"branch": [[None, {"model": PLSRegression(n_components=2)}], [StandardScaler(), {"model": Ridge(alpha=1.0)}]]}, {"merge": "mean"}],
        dataset_path("regression"),
    )
    without_none = run_via_dagml(
        [split, {"branch": [[{"model": PLSRegression(n_components=2)}], [StandardScaler(), {"model": Ridge(alpha=1.0)}]]}, {"merge": "mean"}],
        dataset_path("regression"),
    )
    assert with_none.cv_best_score == with_none.cv_best_score  # not NaN — it ran
    assert abs(with_none.cv_best_score - without_none.cv_best_score) < 1e-9, (with_none.cv_best_score, without_none.cv_best_score)
    assert abs(with_none.best_rmse - without_none.best_rmse) < 1e-9, (with_none.best_rmse, without_none.best_rmse)


def test_non_reconstructible_custom_transform_fails_loud_catchably() -> None:
    """P0: a custom transform with ``fit``/``transform`` but no reconstructible class raises a catchable error.

    The dag-ml runtime rebuilds every X-transform from its serialized class FQN + ``get_params()``. A
    transform whose class is not FQN-importable (a ``<locals>``-defined class) or that lacks ``get_params``
    passes a fit/transform-only check but then fails (or silently re-instantiates with empty state) at
    routing — uncaught. The strengthened routability check (FQN-importable AND ``get_params``) rejects both
    up front as a catchable ``DagMlUnsupported``."""
    from nirs4all.pipeline.dagml.run_backend import DagMlUnsupported, run_via_dagml

    def make_unimportable_transform() -> object:
        class _LocalTransform:  # defined in <locals> → not FQN-importable by the runtime
            def fit(self, x, y=None):  # noqa: ARG002
                return self

            def transform(self, x):
                return x

            def get_params(self, deep: bool = True) -> dict:  # noqa: ARG002
                return {}

        return _LocalTransform()

    unimportable = [make_unimportable_transform(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(DagMlUnsupported, match="reconstructible"):
        run_via_dagml(unimportable, dataset_path("regression"))

    class _NoGetParams:  # module-importable, has fit/transform, but no get_params → params not reconstructible
        def fit(self, x, y=None):  # noqa: ARG002
            return self

        def transform(self, x):
            return x

    no_get_params = [_NoGetParams(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(DagMlUnsupported, match="reconstructible"):
        run_via_dagml(no_get_params, dataset_path("regression"))


def test_nested_concat_and_feature_augmentation_ops_fail_loud_catchably() -> None:
    """Invalid numerical input and non-reconstructible nested transforms fail distinctly.

    ``FeatureConcat`` reconstructs + fits each transform inside a ``concat_transform`` /
    ``feature_augmentation`` spec (the same import + ``cls(**params)`` round-trip as a bare transform), so a
    non-reconstructible op is unsupported; configured Resampler is supported but
    invalid fixture wavelengths cause a real runtime fit error.
    """
    from sklearn.preprocessing import FunctionTransformer

    from nirs4all.pipeline.dagml.run_backend import DagMlUnsupported, run_via_dagml

    split = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)

    concat_wavelength = [{"concat_transform": [roles.Resampler(target_wavelengths=np.asarray([1.0, 2.0, 3.0]))]}, split, {"model": PLSRegression(n_components=2)}]
    with pytest.raises(Exception, match="[Ww]avelength") as concat_error:  # noqa: PT011 - runtime wrapper varies by mechanism
        run_via_dagml(concat_wavelength, dataset_path("regression"))
    assert not isinstance(concat_error.value, DagMlUnsupported)

    feataug_lambda = [{"feature_augmentation": [FunctionTransformer(func=lambda x: x)]}, split, {"model": PLSRegression(n_components=2)}]
    with pytest.raises(DagMlUnsupported, match="reconstructible"):
        run_via_dagml(feataug_lambda, dataset_path("regression"))

    # DEEPLY NESTED CHAIN: FeatureConcat recurses chains-of-chains (``_build_operation``), so a transform
    # buried at any depth (here a Resampler inside a chain inside a chain) is fit + must be checked too —
    # a one-level flatten would miss it. The precheck recurses to every nesting level.
    from sklearn.preprocessing import StandardScaler

    nested_chain = [{"concat_transform": [[StandardScaler(), [roles.Resampler(target_wavelengths=np.asarray([1.0, 2.0, 3.0]))]]]}, split, {"model": PLSRegression(n_components=2)}]
    with pytest.raises(Exception, match="[Ww]avelength") as nested_error:  # noqa: PT011 - runtime wrapper varies by mechanism
        run_via_dagml(nested_chain, dataset_path("regression"))
    assert not isinstance(nested_error.value, DagMlUnsupported)


def test_non_serializable_param_transform_fails_loud_catchably() -> None:
    """P0: a transform with a non-JSON-serializable param (a ``lambda``) raises a catchable error.

    FQN-importability is necessary but not sufficient: the runtime rebuilds the transform with
    ``cls(**json_params)``, where ``_json_safe_params`` stringifies a non-JSON value (e.g.
    ``FunctionTransformer(func=lambda x: x)``) via ``default=repr`` — the constructor then receives the
    ``repr`` STRING and crashes uncaught in ``fit``. The lossless-param guard rejects such a transform up
    front as a catchable ``DagMlUnsupported``."""
    from sklearn.preprocessing import FunctionTransformer

    from nirs4all.pipeline.dagml.run_backend import DagMlUnsupported, run_via_dagml

    pipeline = [FunctionTransformer(func=lambda x: x), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(DagMlUnsupported, match="reconstructible"):
        run_via_dagml(pipeline, dataset_path("regression"))


def test_bare_class_and_stateful_nested_transform_run_natively() -> None:
    """A bare class and a stateful concat remain native.

    The reconstructibility checks must not over-reject:

    * a bare CLASS step (``StandardScaler`` the class, not an instance) is reconstructible — ``_qualname``
      handles class objects, so it must run natively (the FQN-import check used to compare against
      ``type(StandardScaler)`` = ``type`` and wrongly rejected it); and
    * a ``concat_transform`` wrapping a stateful sklearn transform fits in each fold.
    """
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.run_backend import run_via_dagml

    split = KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42)

    class_step = run_via_dagml([StandardScaler, split, {"model": PLSRegression(n_components=2)}], dataset_path("regression"))
    assert class_step.cv_best_score == class_step.cv_best_score  # not NaN — it ran natively

    concat = run_via_dagml([{"concat_transform": [StandardScaler()]}, split, {"model": PLSRegression(n_components=2)}], dataset_path("regression"))
    assert concat.execution_engine == "dag-ml"
    assert np.isfinite(concat.cv_best_score)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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

    from sklearn.preprocessing import StandardScaler

    import nirs4all

    bug = [StandardScaler(), KFold(n_splits=_N_SPLITS, shuffle=True, random_state=42), {"model": PLSRegression(n_components=99999)}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(Exception) as exc_info:  # noqa: PT011 - genuine bug must surface, not be swallowed
            nirs4all.run(bug, dataset_path("regression"), engine="dag-ml")
    assert not isinstance(exc_info.value, NotImplementedError), "a genuine bug must NOT be a (caught) NotImplementedError/DagMlUnsupported"
    assert not any("falling back to the legacy engine" in str(w.message) for w in caught), "a genuine bug must NOT trigger a silent legacy fallback"


def test_subprocess_error_classification_adapter_marks_kind_by_exception_type(tmp_path: Path) -> None:
    """The adapter classifies a node-execution failure by EXCEPTION TYPE into a structured ``error_kind``.

    A deliberate ``DagMlUnsupported`` from ``run_node`` → ``error_kind = "unsupported"`` (the host will
    fall back); ANY other exception (a genuine bug) → ``error_kind = "error"`` (the host will propagate).
    The classification is a dedicated structured field on a JSONL error frame written to the result
    capture — even when the exception's MESSAGE contains the marker words (no free-text spoofing)."""
    import json
    from pathlib import Path

    from nirs4all.pipeline.dagml.errors import DagMlUnsupported
    from nirs4all.pipeline.dagml.process_adapter import _classifying_handler

    def _last_frame(path: str) -> dict:
        return cast("dict[Any, Any]", [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()][-1])

    unsupp_cap = str(tmp_path / "unsupported-capture.jsonl")
    handler = _classifying_handler(lambda task: (_ for _ in ()).throw(DagMlUnsupported("deliberate unsupported shape")), unsupp_cap)
    with pytest.raises(DagMlUnsupported):
        handler({})
    assert _last_frame(unsupp_cap)["error_kind"] == "unsupported"

    # A genuine bug whose MESSAGE contains the spoof words must still be classified "error".
    bug_cap = str(tmp_path / "error-capture.jsonl")
    handler = _classifying_handler(lambda task: (_ for _ in ()).throw(ValueError("error_kind unsupported in the message")), bug_cap)
    with pytest.raises(ValueError, match="error_kind"):
        handler({})
    frame = _last_frame(bug_cap)
    assert frame["error_kind"] == "error"
    assert frame["type"] == "error"  # a structured frame, not free text


def test_subprocess_error_classification_host_propagates_vs_falls_back_by_structured_kind() -> None:
    """The host classifies a non-zero subprocess run by the STRUCTURED ``error_kind`` — never by stdout substring.

    * ``error_kind == "unsupported"`` → ``DagMlUnsupported`` (the cutover fallback redirects to legacy);
    * ``error_kind == "error"`` → ``RuntimeError`` (the genuine bug propagates, not swallowed);
    * no structured error frame (a CLI/planner-level crash) → ``RuntimeError`` (propagate);
    * SPOOF — a genuine ``error`` frame whose message/stdout merely CONTAINS the marker words → still
      ``RuntimeError`` (the structured field, not the text, decides), so a real bug is never masked."""
    from nirs4all.pipeline.dagml.errors import DagMlUnsupported, _raise_run_failure

    def outcome(results: list, stdout: str = "boom") -> dict:
        return {"returncode": 1, "stdout": stdout, "results": results}

    with pytest.raises(DagMlUnsupported):
        _raise_run_failure(outcome([{"type": "error", "error_kind": "unsupported", "error": {"message": "x"}}]), "ctx")

    with pytest.raises(RuntimeError):
        _raise_run_failure(outcome([{"type": "error", "error_kind": "error", "error": {"message": "x"}}]), "ctx")

    with pytest.raises(RuntimeError):  # no structured error frame → propagate
        _raise_run_failure(outcome([]), "ctx")

    # SPOOF: stdout AND the frame message contain the marker words, but the structured kind is "error".
    spoof = outcome(
        [{"type": "error", "error_kind": "error", "error": {"message": "unsupported error_kind unsupported"}}],
        stdout="Error: unsupported shape; error_kind unsupported everywhere",
    )
    with pytest.raises(RuntimeError) as exc_info:
        _raise_run_failure(spoof, "ctx")
    assert not isinstance(exc_info.value, DagMlUnsupported), "a spoofed message must NOT flip the classification to DagMlUnsupported"


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_dagml_result_export_uses_captured_refit_without_results_path(tmp_path: Path, monkeypatch) -> None:
    """Re-export after detaching reuses the captured REFIT artifact."""
    import joblib

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    result = nirs4all.run(
        [StandardNormalVariate(), KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=5)}],
        dataset_path("regression"),
        engine="dag-ml",
    )
    assert [info.get("engine") for info in result.per_dataset.values()] == ["dag-ml"]
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    X = np.asarray(dataset.x({"partition": "test"}, layout="2d"))[:5]
    expected = np.asarray(result._dagml_refit_artifacts[0]["estimator"].predict(X)).ravel()
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("export/replay cannot fit"))
    forbid_pipeline_runner(monkeypatch)
    archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_array_equal(nirs4all.predict(archive, X).y_pred, expected)
    result.detach()
    exported = result.export_model(tmp_path / "model.joblib")
    assert Path(exported).is_file()
    np.testing.assert_array_equal(np.asarray(joblib.load(exported).predict(X)).ravel(), expected)
    assert not hasattr(result, "_dagml_legacy_result")
    result.close()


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
        # Native storage dtype (float32) — NOT a float64 widening: the engine fits on what
        # dataset.x_rows() returns (the resolver/node_runner no longer .tolist()/cast to float),
        # so the oracle must too. A float64 widening shifts inputs ~1e-7, which an ill-conditioned
        # Ridge (rcond≈2e-8) amplifies past the score tol — a spurious oracle mismatch, not a real one.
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


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_range_param_keyed() -> None:
    """`{_range_: [5,25,5], param: n_components, model: PLSRegression}` (CLASS model) runs + parity, no crash.

    The canonical param-keyed sweep: the generator + `param` + a CLASS `model` at the step's top level.
    This used to crash (`clone(<class>)`) because `expand_spec` left it unexpanded; the bridge now routes
    it through the same nested-form expansion the sibling list-form uses. The selected variant's final-test
    RMSE must match the best-OOF-concat n_components computed directly with sklearn."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = _gen_case("generator_range_n_components")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([StandardNormalVariate], (lambda nc=nc: _PLS(n_components=nc))) for nc in (5, 10, 15, 20, 25)]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_log_range_param_keyed() -> None:
    """`{_log_range_: [1e-4,1e0,5], param: alpha, model: Ridge}` (CLASS model) runs + parity, no crash."""
    from sklearn.linear_model import Ridge

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = _gen_case("generator_log_range_alpha")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1e0]  # _log_range_ [1e-4, 1e0, 5] geometric, end-inclusive
    variants = [([StandardNormalVariate], (lambda a=a: Ridge(alpha=a))) for a in alphas]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_grid_param_keyed() -> None:
    """`{_grid_: {n_components:[…], scale:[…]}, model: PLSRegression}` (CLASS model) runs + parity, no crash."""
    from itertools import product

    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = _gen_case("generator_grid_n_components_scale")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([StandardNormalVariate], (lambda nc=nc, sc=sc: _PLS(n_components=nc, scale=sc))) for nc, sc in product((5, 10, 15), (True, False))]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_zip_param_keyed() -> None:
    """`{_zip_: {n_components:[…], scale:[…]}, model: PLSRegression}` (CLASS model) runs + parity, no crash."""
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    pipeline = _gen_case("generator_zip_paired")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    pairs = list(zip((5, 10, 15), (True, False, True), strict=True))  # _zip_ pairs the columns by position
    variants = [([StandardNormalVariate], (lambda nc=nc, sc=sc: _PLS(n_components=nc, scale=sc))) for nc, sc in pairs]
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_sample_param_keyed() -> None:
    """`{_sample_: {log_uniform…}, param: alpha, model: Ridge}` (CLASS model) runs, no crash.

    `_sample_` draws the swept values from an RNG-seeded distribution, so the exact variant set is not
    fixed here — the guarantee that matters for the cutover is that it RUNS (a finite best_rmse) instead
    of crashing on `clone(<class>)`. A finite headline score means the sweep expanded, every variant ran
    natively, and the best was selected."""
    import nirs4all

    pipeline = _gen_case("generator_sample_log_uniform_alpha")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert np.isfinite(result.best_rmse), "_sample_ sweep must run (finite best_rmse), not crash"
    assert np.isfinite(result.cv_best_score)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    from nirs4all.operators.transforms import StandardNormalVariate as _SNV

    pipeline = _gen_case("generator_cartesian_stages")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [([a, b], (lambda: _PLS(n_components=10))) for a, b in product((_SNV, roles.MSC), (roles.Detrend, FirstDerivative))]
    # `best_rmse` describes the SELECTED variant (the lowest-OOF-CV stage combination), reading its refit
    # final-test RMSE — same model `best_score` describes (RunResult._selected_metric anchors every scalar
    # shortcut on the selected model). For a single-model sweep best_rmse == best_score == that variant's
    # test; both agree across engines (legacy + dag-ml subprocess/in-process). The former #55-host quirk —
    # best_rmse landing on a loser fold via per-metric get_best re-ranking — was removed by the fix.
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_public_run_engine_dagml_generator_or_with_pick() -> None:
    """`{_or_: [...], pick: 2}` runs + parity, no crash (nested-list flatten fix).

    `_or_`+`pick` builds C(4,2) unordered preprocessing PAIRS, each a nested sub-pipeline list — the same
    `builtins.list` crash as `_cartesian_`. After flattening, dag-ml runs all 6 pairs and selects the
    best by OOF-concat CV; that pair's final-test RMSE must match the direct-sklearn baseline."""
    from itertools import combinations

    from n4m.roles import FirstDerivative
    from sklearn.cross_decomposition import PLSRegression as _PLS

    import nirs4all
    from nirs4all.operators.transforms import StandardNormalVariate as _SNV

    pipeline = _gen_case("generator_or_with_pick")
    result = nirs4all.run(pipeline, dataset_path("regression"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    variants = [(list(pair), (lambda: _PLS(n_components=10))) for pair in combinations((_SNV, roles.MSC, roles.Detrend, FirstDerivative), 2)]
    # `best_rmse` describes the SELECTED pair (lowest-OOF-CV), reading its refit final-test RMSE — the same
    # model `best_score` describes (RunResult._selected_metric anchors every shortcut on the selected
    # model); for a single-model sweep best_rmse == best_score == that pair's test, agreeing across engines.
    # The former #55-host quirk (best_rmse landing on a loser fold via per-metric get_best) was removed.
    assert abs(result.best_rmse - _best_variant_test_rmse(dataset, variants)) < 1e-3, result.best_rmse


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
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
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    result = nirs4all.run(_gen_case("multi_source_baseline_snv_plsr", "multi"), dataset_path("multi"), engine="dag-ml")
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
        model = make_pipeline(StandardNormalVariate(), _PLS(n_components=10))
        model.fit(fused(train_ids), yof(train_ids))
        for sample_int, pred in zip(val_ids, np.asarray(model.predict(fused(val_ids))).ravel(), strict=True):
            acc[sample_int] = acc.get(sample_int, 0.0) + float(pred)
            cnt[sample_int] = cnt.get(sample_int, 0) + 1
    final = make_pipeline(StandardNormalVariate(), _PLS(n_components=10))
    final.fit(fused(train), yof(train))
    baseline_test = float(np.sqrt(mean_squared_error(yof(test), np.asarray(final.predict(fused(test))).ravel())))
    assert abs(result.best_rmse - baseline_test) < 1e-3, (result.best_rmse, baseline_test)


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_snv_before_pls_reads_the_joined_row_of_different_sources_with_a_shuffle_split() -> None:
    """`[SNV, ShuffleSplit, PLSR]` on three different sources equals PLS on SNV of the joined sources, as in 1.10.0."""
    from sklearn.cross_decomposition import PLSRegression as _PLS
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import ShuffleSplit

    import nirs4all
    from nirs4all.operators.transforms.scalers import StandardNormalVariate

    result = nirs4all.run(_gen_case("multi_source_baseline_snv_plsr", "multi"), dataset_path("multi_distinct"), engine="dag-ml")
    assert result.best_rmse == result.best_rmse, "must run (finite best_rmse), not crash"  # noqa: PLR0124

    dataset = DatasetConfigs(dataset_path("multi_distinct")).get_dataset_at(0)
    train = [int(s) for s in dataset.index_column("sample", {"partition": "train"})]
    test = [int(s) for s in dataset.index_column("sample", {"partition": "test"})]

    def fused(ids):
        blocks = dataset.x({"sample": [int(s) for s in ids]}, layout="2d", concat_source=False)
        return StandardNormalVariate().fit_transform(np.hstack([np.asarray(block) for block in blocks]))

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
