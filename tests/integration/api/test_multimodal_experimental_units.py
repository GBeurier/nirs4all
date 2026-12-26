"""Real native unit influence and scoring, independently compared to sklearn."""

from __future__ import annotations

import shutil
from collections import Counter
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dag_ml._dag_ml import DagMlRuntimeError
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
from tests._runner_guard import forbid_pipeline_runner


def _cohort(*, partial: bool = False, conflicting_truth: bool = False,
            target_mask_profile: str = "partial", grouped: bool = True,
            names: list[str] | None = None) -> MultimodalDataset:
    rng = np.random.default_rng(817)
    repeats = [1, 2, 3, 4] * 4
    units = np.repeat(np.arange(16), repeats)
    scan = np.concatenate([np.arange(count) for count in repeats])
    ids = [f"observation.{index:03d}" for index in range(len(units))]
    latent = rng.normal(size=(16, 3))
    nir = latent[units] + rng.normal(scale=.7, size=(len(units), 3))
    metadata = latent[units, :2] + rng.normal(scale=.5, size=(len(units), 2))
    y = latent[units] @ [2., -1.5, .7]
    if partial:
        y = np.column_stack([y, latent[units] @ [-.5, 2., 1.]])
    if conflicting_truth:
        y[2] += 10.  # The two observations of unit.01 now contradict.
    sources = {
        "nir": TensorSource(nir, ids, representation_id="signal_1d", presence_mask=scan != 2 if partial else None),
        "metadata": TensorSource(metadata, ids, representation_id="tabular_numeric", presence_mask=scan != 1 if partial else None),
    }
    target_mask = np.column_stack([scan != 1, scan != 2]) if partial else None
    if partial and target_mask_profile == "complete":
        target_mask = np.ones((len(units), 2), dtype=bool)
    elif partial and target_mask_profile == "all_masked":
        assert target_mask is not None
        target_mask[scan == 3] = False
    elif target_mask_profile != "partial":
        raise ValueError("unknown experimental-unit test target mask profile")
    return MultimodalDataset(
        sources, sample_ids=ids, y=y, task_type="regression", target_names=["a", "b"] if partial else ["a"],
        target_mask=target_mask,
        partitions=["train" if unit < 12 else "test" for unit in units],
        groups=[names[unit] for unit in units] if names else [f"split_batch.{unit // 2:02d}" for unit in units] if grouped else None,
        independent_unit_ids=[names[unit] if names else f"unit.{unit:02d}" for unit in units], repetition_ids=[f"scan.{index}" for index in scan],
        name="explicit_experimental_units",
    )


def _pipeline(*, split: bool = True, partial: bool = False) -> list[Any]:
    prefix: list[Any] = [GroupKFold(3)] if split else []
    if partial:
        return [*prefix, {"branch": {"by_source": True, "steps": {
            "nir": [StandardScaler(), Ridge(alpha=.2)],
            "metadata": [StandardScaler(), Ridge(alpha=.3)],
        }, "missing_source_policy": "zero_with_indicator", "target_policy": "per_target"}},
            {"merge": "predictions"}, Ridge(alpha=.4)]
    return [*prefix, {"model": MultimodalRegressor(
        {"nir": StandardScaler(), "metadata": StandardScaler()}, Ridge(alpha=.4))}]


class _Observer:
    def __init__(self) -> None:
        self.tasks: list[dict[str, Any]] = []
        self.results: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from nirs4all.pipeline.dagml import full_train, in_process_runner

        for module in (in_process_runner, full_train):
            original = module.run_node

            def observe(task: dict[str, Any], *args: Any, _original: Any = original, **kwargs: Any) -> Any:
                tracked = (task["phase"] in {"FIT_CV", "REFIT"}
                           and task["node_plan"]["controller_id"] in {"controller:nirs4all.model", "controller:nirs4all.meta_model"})
                if tracked:
                    self.tasks.append(deepcopy(task))
                result = _original(task, *args, **kwargs)
                if tracked:
                    self.results.append((deepcopy(task), deepcopy(result)))
                return result

            monkeypatch.setattr(module, "run_node", observe)


def _artifacts(result: Any) -> list[dict[str, Any]]:
    runs = getattr(result, "runs", None) or [result]
    return [artifact for run in runs for artifact in run._dagml_refit_artifacts]


def _weight_oracle(cohort: Any, ids: list[str], target: int | None = None) -> np.ndarray:
    """Test-only counting, independent of the native influence implementation."""
    positions = {sample: row for row, sample in enumerate(cohort.sample_ids)}
    units = [cohort.independent_unit_ids[positions[sample]] for sample in ids]
    active = np.ones(len(ids), dtype=bool) if target is None else cohort.target_mask[[positions[sample] for sample in ids], target]
    counts = Counter(unit for unit, observed in zip(units, active, strict=True) if observed)
    return np.asarray([1. / counts[unit] if observed else 0. for unit, observed in zip(units, active, strict=True)])


def _assert_native_scopes(cohort: Any, tasks: list[dict[str, Any]], *, partial: bool) -> None:
    assert tasks and any(task["phase"] == "REFIT" for task in tasks)
    positions = {sample: row for row, sample in enumerate(cohort.sample_ids)}
    for task in tasks:
        influence = task["fit_influence"]
        ids = influence["fit_sample_ids"]
        assert ids and len(ids) == len(set(ids))
        assert all(cohort.partitions[positions[sample]] == "train" for sample in ids)
        assert influence["independent_unit_ids"] == [cohort.independent_unit_ids[positions[sample]] for sample in ids]
        np.testing.assert_allclose(influence["row_weights"], _weight_oracle(cohort, ids), rtol=0, atol=0)
        if partial:
            assert influence["target_names"] == ["a", "b"]
            np.testing.assert_allclose(influence["target_row_weights"], np.column_stack([
                _weight_oracle(cohort, ids, target) for target in range(2)
            ]), rtol=0, atol=0)


@pytest.fixture(autouse=True)
def _native_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    forbid_pipeline_runner(monkeypatch)


def _reports(result: Any, partition: str, level: str = "group") -> list[dict[str, Any]]:
    """The reports of the final model for a partition."""
    reports = result.pipeline.to_dict()["results"]["score_set"]["reports"]
    return [report for report in reports if (report["partition"], report.get("fold_id"), report["level"]) == (partition, None, level)]


def _weighted_features(cohort: MultimodalDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scaled sources, the training rows and their weights, computed with scikit-learn."""
    rows = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    weights = _weight_oracle(cohort, [cohort.sample_ids[row] for row in rows])
    blocks = cohort.source_values(source_names=list(cohort.sources))
    return np.hstack([StandardScaler().fit(block[rows], sample_weight=weights).transform(block) for block in blocks]), rows, weights


def test_public_weighted_encoders_refit_native_group_scores_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = _cohort()
    truth = np.asarray(cohort.y)
    features, rows, weights = _weighted_features(cohort)
    expected = Ridge(alpha=.4).fit(features[rows], truth[rows], sample_weight=weights).predict(features)
    result = nirs4all.run(_pipeline(), cohort, save_charts=False, verbose=0, random_state=23, workspace_path=tmp_path / "training")
    report, = _reports(result, "test")
    assert report["grouping_key"] == {"kind": "relation_metadata", "key": "independent_unit_id"}
    assert report["row_count"] == 4
    units = np.asarray(cohort.independent_unit_ids)
    test_units = np.unique(units[np.asarray(cohort.partitions) == "test"])
    errors = [expected[units == unit].mean() - truth[units == unit][0] for unit in test_units]
    np.testing.assert_allclose(report["metrics"]["rmse"], np.sqrt(np.mean(np.square(errors))), rtol=1e-10, atol=1e-10)
    archive = result.export(tmp_path / "weighted.n4a")
    result.close()
    prediction = MultimodalDataset(cohort.sources, sample_ids=cohort.sample_ids, partitions=["predict"] * len(cohort),
                                  task_type="regression", target_names=["a"],
                                  independent_unit_ids=cohort.independent_unit_ids, repetition_ids=cohort.repetition_ids)
    # The file predicts after the training workspace is gone.
    shutil.rmtree(tmp_path / "training")

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a prediction attempted a fit")

    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    replay = nirs4all.predict(archive, prediction, verbose=0)
    np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), expected, rtol=1e-10, atol=1e-10)


def test_partial_late_targets_consume_native_source_target_intersection_weights(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    cohort, observer = _cohort(partial=True), _Observer()
    observer.install(monkeypatch)
    result = nirs4all.run(_pipeline(partial=True), cohort, engine="dag-ml", refit=True, save_artifacts=True,
                         save_charts=False, verbose=0, random_state=23, workspace_path=tmp_path / "partial")
    try:
        _assert_native_scopes(cohort, observer.tasks, partial=True)
        artifacts = {artifact["late_partial_refit_origin"]["source_name"]: artifact
                     for artifact in _artifacts(result) if artifact.get("late_partial_refit_origin")}
        assert set(artifacts) == {"nir", "metadata", None}
        positions = {sample: row for row, sample in enumerate(cohort.sample_ids)}
        for name, alpha in (("nir", .2), ("metadata", .3)):
            artifact, block = artifacts[name], cohort.source_values(source_names=[name])[0]
            influence = artifact["estimator"]._nirs4all_fit_influence
            ids = influence["fit_sample_ids"]
            rows = [positions[sample] for sample in ids]
            assert np.asarray(cohort.sources[name].presence_mask)[rows].all()
            for target in range(2):
                active = cohort.target_mask[rows, target]
                target_rows = np.asarray(rows)[active]
                weights = _weight_oracle(cohort, ids, target)[active]
                encoder = StandardScaler().fit(block[target_rows], sample_weight=weights)
                truth = np.asarray(cohort.y)
                head = Ridge(alpha=alpha).fit(encoder.transform(block[target_rows]), truth[target_rows, target], sample_weight=weights)
                actual = artifact["estimator"].predict(block[target_rows])[:, target]
                np.testing.assert_allclose(actual, head.predict(encoder.transform(block[target_rows])), rtol=1e-10, atol=1e-10)
        assert all(report.get("grouping_key") == {"kind": "relation_metadata", "key": "independent_unit_id"}
                   for report in result._dagml_score_set["reports"] if report["level"] == "group")
    finally:
        result.close()


@pytest.mark.parametrize("target_mask_profile", ["complete", "all_masked"])
def test_per_target_late_native_oof_weights_align_actual_observed_fit_rows(
    target_mask_profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real native scopes; independent weighted Ridge on genuine delivered OOF."""
    from nirs4all.pipeline.dagml.node_runner import _PerTargetLateEstimator

    cohort = _cohort(partial=True, target_mask_profile=target_mask_profile)
    observer = _Observer()
    observer.install(monkeypatch)
    records: list[dict[str, Any]] = []
    original_fit = _PerTargetLateEstimator.fit

    def observe_fit(self: Any, X: Any, y: Any, *, target_mask: Any, sample_weight: Any = None) -> Any:
        records.append({"task": deepcopy(observer.tasks[-1]), "estimator": self,
                        "X": np.array(X, copy=True), "y": np.array(y, copy=True),
                        "mask": np.array(target_mask, copy=True), "weights": np.array(sample_weight, copy=True)})
        return original_fit(self, X, y, target_mask=target_mask, sample_weight=sample_weight)

    monkeypatch.setattr(_PerTargetLateEstimator, "fit", observe_fit)
    result = nirs4all.run(_pipeline(partial=True), cohort, engine="dag-ml", refit=True, save_artifacts=True,
                         save_charts=False, verbose=0, random_state=23, workspace_path=tmp_path / target_mask_profile)
    try:
        _assert_native_scopes(cohort, observer.tasks, partial=True)
        meta_artifact = next(artifact for artifact in _artifacts(result)
                             if artifact["controller_id"] == "controller:nirs4all.meta_model")
        metadata = meta_artifact["late_partial_refit_origin"]["graph_node"]["metadata"]
        producers = metadata["prediction_source_order"]
        assert len(producers) == 2 and len(set(producers)) == 2
        positions = {sample: row for row, sample in enumerate(cohort.sample_ids)}
        meta_records = [record for record in records
                        if record["task"]["node_plan"]["controller_id"] == "controller:nirs4all.meta_model"]
        assert meta_records and {record["task"]["phase"] for record in meta_records} == {"FIT_CV", "REFIT"}
        for record in records:
            assert record["mask"].any(axis=1).all()
            assert record["X"].shape[0] == len(record["task"]["fit_influence"]["fit_sample_ids"])
            np.testing.assert_array_equal(record["weights"], record["task"]["fit_influence"]["target_row_weights"])
        for record in meta_records:
            task = record["task"]
            inputs = {spec["producer_node"]: spec for key, spec in task["prediction_inputs"].items()
                      if not key.endswith((":outer", ":test", ":refit", ":predict"))}
            assert set(inputs) == set(producers)
            universe = inputs[producers[0]]["sample_ids"]
            assert all(inputs[producer]["sample_ids"] == universe for producer in producers)
            rows = np.asarray([positions[sample] for sample in universe])
            observed = cohort.target_mask[rows].any(axis=1)
            fit_ids = [sample for sample, active in zip(universe, observed, strict=True) if active]
            assert task["fit_influence"]["fit_sample_ids"] == fit_ids
            columns = []
            for producer in producers:
                spec = inputs[producer]
                presence = np.asarray(spec["source_presence"], dtype=bool)
                validity = np.asarray(spec["feature_validity_masks"], dtype=bool)
                values = np.asarray(spec["values"])
                np.testing.assert_array_equal(validity, np.broadcast_to(presence[:, None], values.shape))
                columns.append(np.column_stack([values, presence.astype(float)]))
            full_features = np.column_stack(columns)
            np.testing.assert_array_equal(record["X"], full_features[observed])
            fit_rows = rows[observed]
            for target in range(2):
                active = cohort.target_mask[fit_rows, target]
                weights = _weight_oracle(cohort, fit_ids, target)
                truth = np.asarray(cohort.y)
                oracle = Ridge(alpha=.4).fit(full_features[observed][active], truth[fit_rows[active], target],
                                            sample_weight=weights[active])
                np.testing.assert_allclose(record["estimator"].predict(full_features)[:, target],
                                           oracle.predict(full_features), rtol=1e-10, atol=1e-10)
            if target_mask_profile == "complete":
                assert observed.all()
                np.testing.assert_array_equal(record["weights"], np.repeat(
                    np.asarray(task["fit_influence"]["row_weights"])[:, None], 2, axis=1))
        if target_mask_profile == "all_masked":
            refit_record = next(record for record in meta_records if record["task"]["phase"] == "REFIT")
            refit_inputs = refit_record["task"]["prediction_inputs"]
            full_train_ids = next(spec["sample_ids"] for key, spec in refit_inputs.items()
                                  if not key.endswith((":refit", ":test", ":outer", ":predict")))
            assert set(full_train_ids) - set(refit_record["task"]["fit_influence"]["fit_sample_ids"])
            # Missing labels affect FIT only. Native outer/Test delivery remains complete.
            for task, output in observer.results:
                if task["node_plan"]["controller_id"] != "controller:nirs4all.meta_model":
                    continue
                deliveries = [("outer", "validation"), ("test", "test")] if task["phase"] == "FIT_CV" else [("refit", "test")]
                for suffix, partition in deliveries:
                    specs = [spec for key, spec in task["prediction_inputs"].items() if key.endswith(":" + suffix)]
                    if specs:
                        block = next(block for block in output["predictions"] if block["partition"] == partition)
                        assert block["sample_ids"] == specs[0]["sample_ids"]
    finally:
        result.close()


def test_classifier_weighted_refit_preserves_full_vocabulary_and_native_unit_vote(tmp_path: Path) -> None:
    original = _cohort()
    labels = np.asarray(["healthy", "mild", "severe"])
    units = np.asarray(original.independent_unit_ids)
    y = labels[[int(unit.rsplit(".", 1)[1]) % 3 for unit in units]]
    cohort = MultimodalDataset(original.sources, sample_ids=original.sample_ids, y=y, task_type="classification",
        target_names=["diagnosis"], partitions=original.partitions, groups=original.groups,
        independent_unit_ids=original.independent_unit_ids, repetition_ids=original.repetition_ids)
    features, rows, weights = _weighted_features(cohort)
    codes = LabelEncoder().fit(y[rows]).transform(y)
    oracle = LogisticRegression(C=.4, max_iter=500).fit(features[rows], codes[rows], sample_weight=weights)
    model = MultimodalClassifier({"nir": StandardScaler(), "metadata": StandardScaler()}, LogisticRegression(C=.4, max_iter=500))
    with nirs4all.run([GroupKFold(3), {"model": model}], cohort, save_charts=False, verbose=0, random_state=23, workspace_path=tmp_path) as result:
        report, = _reports(result, "test")
        final = result.final
    test = np.flatnonzero(np.asarray(cohort.partitions) == "test")
    assert final is not None and final["sample_ids"] == [cohort.sample_ids[row] for row in test]
    np.testing.assert_allclose(final["y_proba"], oracle.predict_proba(features[test]), rtol=1e-10, atol=1e-10)
    expected, correct = oracle.predict(features), []
    for unit in np.unique(units[test]):
        votes = Counter(expected[units == unit])
        winner = min(votes, key=lambda label: (-votes[label], label))
        correct.append(winner == codes[units == unit][0])
    assert report["row_count"] == len(correct) == 4
    assert report["metrics"]["accuracy"] == np.mean(correct)


def test_ordinary_folds_keep_every_unit_whole(tmp_path: Path) -> None:
    """KFold over observations would cut units. The run keeps the observations of a unit in one fold."""
    cohort = _cohort(grouped=False)
    units = np.asarray(cohort.independent_unit_ids)
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    assert any(set(units[train[fit]]) & set(units[train[held_out]]) for fit, held_out in KFold(5).split(train))

    result = nirs4all.run([KFold(5), *_pipeline(split=False)], cohort, engine="dag-ml", save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path)
    try:
        rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] not in ("avg", "w_avg")]
        position = {sample: row for row, sample in enumerate(cohort.sample_ids)}
        held_out = [set(units[[position[sample] for sample in row["sample_ids"]]]) for row in rows]
        observations = [position[sample] for row in rows for sample in row["sample_ids"]]
    finally:
        result.close()
    assert len(held_out) == 5 and sorted(observations) == sorted(train)
    # Each unit is validated in exactly one fold, so it is never in training at the same time.
    assert sum(map(len, held_out)) == len(set().union(*held_out)) == len(set(units[train]))


def test_group_folds_follow_the_names_of_the_units(tmp_path: Path) -> None:
    """GroupKFold orders equal groups by name. Units declared as groups too must keep the folds of scikit-learn."""
    cohort = _cohort(names=[f"unit.{unit * 7 % 16:02d}" for unit in range(16)])
    units = np.asarray(cohort.independent_unit_ids)
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")

    result = nirs4all.run([GroupKFold(3), *_pipeline(split=False)], cohort, engine="dag-ml", save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path)
    try:
        rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] not in ("avg", "w_avg")]
        position = {sample: row for row, sample in enumerate(cohort.sample_ids)}
        folds = [sorted(position[sample] for sample in row["sample_ids"]) for row in rows]
    finally:
        result.close()
    expected = [sorted(train[held_out].tolist()) for _, held_out in GroupKFold(3).split(train, groups=units[train])]
    assert folds == expected


@pytest.mark.parametrize("metric", ["rmse", "mae"])
def test_tuning_scores_each_candidate_on_the_units(metric: str, tmp_path: Path) -> None:
    """A trial fits with one total weight per unit, and scores the mean prediction of each held-out unit."""
    cohort, values = _cohort(), [0.05, 3., 300.]
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    units, truth, groups = (np.asarray(column)[train] for column in (cohort.independent_unit_ids, np.ravel(cohort.y), cohort.groups))
    blocks = [block[train] for block in cohort.source_values(source_names=["nir", "metadata"])]
    weights = _weight_oracle(cohort, [cohort.sample_ids[row] for row in train])

    def score(alpha: float) -> float:
        folds = []
        for fit, held_out in GroupKFold(3).split(truth, groups=groups):
            encoders = [StandardScaler().fit(block[fit], sample_weight=weights[fit]) for block in blocks]
            encoded = np.hstack([encoder.transform(block) for encoder, block in zip(encoders, blocks, strict=True)])
            predicted = Ridge(alpha=alpha).fit(encoded[fit], truth[fit], sample_weight=weights[fit]).predict(encoded)
            errors = np.array([np.mean((predicted - truth)[held_out][units[held_out] == unit]) for unit in np.unique(units[held_out])])
            folds.append(np.sqrt(np.mean(errors ** 2)) if metric == "rmse" else np.mean(np.abs(errors)))
        return float(np.mean(folds))

    result = nirs4all.run(_pipeline(), cohort, engine="dag-ml", save_charts=False, verbose=0, random_state=0, workspace_path=tmp_path, tuning={
        "engine": "n4m", "sampler": "random", "seed": 3, "n_trials": 8, "metric": metric, "space": {"model__alpha": values},
    })
    try:
        search, = result.searches
        trials = {next(iter(trial["params"].values())): trial["score"] for trial in search["trials"]}
        best = result.tuning_best_params
    finally:
        result.close()
    assert set(trials) == set(values)
    assert trials == pytest.approx({alpha: score(alpha) for alpha in values}, rel=1e-9)
    assert list(best.values()) == [min(values, key=score)]


@pytest.mark.parametrize("case", ["unsupported_encoder", "conflicting_truth"])
def test_unit_contract_refusals_precede_all_numerical_fit(case: str, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = _cohort(conflicting_truth=case == "conflicting_truth")
    pipeline = _pipeline()
    if case == "unsupported_encoder":
        pipeline[-1]["model"].set_params(transformers={"nir": PCA(1), "metadata": StandardScaler()})
    fitted: list[str] = []
    for model in (Ridge, StandardScaler, PCA):
        original = model.fit

        @wraps(original)
        def observed(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            fitted.append(type(self).__name__)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(model, "fit", observed)
    with pytest.raises((ValueError, RuntimeError, DagMlRuntimeError), match="sample_weight|experimental|independent.unit|unit|truth"):
        nirs4all.run(pipeline, cohort, engine="dag-ml", save_artifacts=False,
                     save_charts=False, verbose=0, workspace_path=tmp_path / case)
    assert fitted == []


def test_copies_give_a_unit_no_more_weight(tmp_path: Path) -> None:
    """The copies of a scan share the weight of its unit, so exact copies change no score."""
    copies = {"sample_augmentation": {"transformers": [FunctionTransformer()], "count": 2}}
    scores = []
    for number, steps in enumerate(([], [copies])):
        with nirs4all.run([GroupKFold(3), *steps, *_pipeline(split=False)], _cohort(), save_charts=False, verbose=0,
                          workspace_path=tmp_path / str(number)) as result:
            scores.append([result.cv_best_score, result.best_score])
    np.testing.assert_allclose(scores[1], scores[0], rtol=1e-10)
