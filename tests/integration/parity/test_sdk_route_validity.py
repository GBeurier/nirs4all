"""Recompute Python SDK results from the raw data on routes with little independent evidence.

Each test builds a seeded cohort, calls the public API and compares every fold
model, out-of-fold value, score, winner, refit and new prediction with NumPy,
scikit-learn or Torch models that only see the raw arrays and the recipe.
``test_oracle_detects_deliberate_errors`` proves that the comparison fails when
a result is altered.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, TensorSource
from scipy.optimize import minimize_scalar
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor

torch = pytest.importorskip("torch")

Rows = np.ndarray
Predict = Callable[[Rows], np.ndarray]
Fit = Callable[[Rows], Predict]


# Independent evaluation -----------------------------------------------------


def _score(task: str, truth: np.ndarray, values: np.ndarray) -> float:
    if task == "classification":
        return float(balanced_accuracy_score(truth, values.argmax(1)))
    return float(np.sqrt(np.mean((values - truth.reshape(len(truth), -1)) ** 2, axis=0)).mean())


def _mean(outputs: list[np.ndarray]) -> np.ndarray:
    return np.mean(outputs, 0)


def _vote(outputs: list[np.ndarray]) -> np.ndarray:
    """Votes per class; ``argmax`` gives a tie to the smallest class."""
    return np.sum([np.eye(output.shape[1])[output.argmax(1)] for output in outputs], 0)


def _observe(result: Any) -> list[dict[str, Any]]:
    """Copy the public prediction rows into plain, mutable records."""
    # Models inside a branch, or before a merge, are additional outputs. Only the final model has no branch name.
    rows = []
    outputs = [run.predictions.filter_predictions() for run in getattr(result, "runs", None) or [result]]
    for row in (row for output in outputs for row in output if not row.get("branch_name")):
        index = np.asarray(row["sample_indices"], dtype=int)
        if not len(index):  # structural tuning reports its train and test averages as scores only
            assert row["partition"] != "val" and row["fold_id"] in ("avg", "w_avg")
            continue
        proba, labels = np.asarray(row["y_proba"], float), np.asarray(row["y_pred"], float).reshape(len(index), -1)
        rows.append({
            "variant": row["variant_id"], "partition": row["partition"], "fold": str(row["fold_id"]), "index": index, "labels": labels,
            "values": proba.reshape(len(index), -1) if proba.size else labels, "has_values": bool(proba.size) or row["task_type"] == "regression", "truth": np.asarray(row["y_true"], float).reshape(len(index), -1),
            "scores": {name: row[f"{name}_score"] for name in ("train", "val", "test")},
        })
    return rows


def _variants(rows: list[dict[str, Any]], folds: int) -> list[dict[tuple[str, str], dict[str, Any]]]:
    """Group the rows by variant. The one that has the final model comes first."""
    groups: dict[str, dict[tuple[str, str], dict[str, Any]]] = {row["variant"]: {} for row in rows if row["fold"] == "final"}
    for row in rows:
        if row["fold"] != "final":
            groups.setdefault(row["variant"], {})[row["partition"], row["fold"]] = row
    assert all(sum(p == "val" and f.removeprefix("fold").isdigit() for p, f in group) == folds for group in groups.values())
    return list(groups.values())


def _of_training_rows(model: Predict) -> Predict:
    """The final model of a stack reads predictions of models that did not see the row, so its training rows do too."""
    return getattr(model, "of_training_rows", model)


def _errors(
    rows: list[dict[str, Any]], y: np.ndarray, folds: list[tuple[Rows, Rows]], test: Rows, candidates: list[Fit],
    task: str = "regression", tol: float = 1e-8, copies: int = 0,
) -> set[str]:
    """Names of the properties where the SDK and the independent computation differ."""
    bad: set[str] = set()
    pool = np.sort(np.concatenate([held for _, held in folds]))
    y = np.concatenate([y, y]) if copies else y
    sign = -1.0 if task == "classification" else 1.0

    def same(row: dict[str, Any], members: Rows, expected: Predict, name: str) -> None:
        if sorted(row["index"].tolist()) != sorted(np.asarray(members).tolist()):
            bad.add(f"{name} rows")
            return
        want = expected(row["index"])
        # A Torch classifier returns labels without probabilities.
        if row["has_values"] and (row["values"].shape != want.shape or not np.allclose(row["values"], want, rtol=tol, atol=tol)):
            bad.add(name)
        if task == "classification" and not np.array_equal(row["labels"].ravel(), want.argmax(1)):
            bad.add(f"{name} labels")
        if not np.allclose(row["truth"], y[row["index"]].reshape(len(want), -1), rtol=1e-6):
            bad.add(f"{name} targets")

    evaluated = []
    for fit in candidates:
        models = [fit(train) for train, _ in folds]
        oof = np.concatenate([model(held) for model, (_, held) in zip(models, folds, strict=True)])
        order = np.concatenate([held for _, held in folds])
        evaluated.append((fit, models, oof[np.argsort(order)], [_score(task, y[held], model(held)) for model, (_, held) in zip(models, folds, strict=True)]))
    totals = [_score(task, y[pool], oof) for _, _, oof, _ in evaluated]

    # Match each reported variant with the candidate that has the nearest out-of-fold values.
    left, matched = list(range(len(candidates))), []
    for group in _variants(rows, len(folds)):
        if not left:
            return {"variants"}
        reported = group["val", "avg"]
        ordered = reported["values"][np.argsort(reported["index"])]
        choice = min(left, key=lambda i: float(np.abs(evaluated[i][2] - ordered).max()) if evaluated[i][2].shape == ordered.shape else np.inf)
        left.remove(choice)
        matched.append(choice)
        _, models, oof, scores = evaluated[choice]
        same(reported, pool, lambda index, oof=oof: oof[np.searchsorted(pool, index)], "oof")
        if abs(reported["scores"]["val"] - totals[choice]) > tol * 10:
            bad.add("oof score")
        for number, (train, held) in enumerate(folds):
            fold = f"fold{number}"
            same(group["val", fold], held, models[number], "validation")
            if abs(group["val", fold]["scores"]["val"] - scores[number]) > tol * 10:
                bad.add("fold score")
            for part, members, model in (("train", np.concatenate([train, train + copies]) if copies else train, _of_training_rows(models[number])), ("test", test, models[number])):
                if (part, fold) in group:
                    same(group[part, fold], members, model, part)
                    if abs(group[part, fold]["scores"][part] - _score(task, y[members], model(members))) > tol * 10:
                        bad.add(f"{part} score")
        if ("test", "avg") in group:
            average = _mean if group["test", "avg"]["has_values"] else _vote
            same(group["test", "avg"], test, lambda index, models=models, average=average: average([model(index) for model in models]), "test average")
    if left:
        bad.add("variants")
    # Exact ties follow the variant identifier, so any of the best candidates is valid.
    if sign * totals[matched[0]] > min(sign * total for total in totals) + 1e-12:
        bad.add("winner")
    refit = candidates[matched[0]](pool)
    for row in (row for row in rows if row["fold"] == "final"):
        members, model = (pool, _of_training_rows(refit)) if row["partition"] == "train" else (test, refit)
        same(row, members, model, f"refit {row['partition']}")
        if abs(row["scores"][row["partition"]] - _score(task, y[members], model(members))) > tol * 10:
            bad.add("refit score")
    return bad


# Cohorts --------------------------------------------------------------------


def _cohort(seed: int, task: str = "regression", *, sources: int = 3, masked: bool = False, targets: int = 1) -> dict[str, Any]:
    """Shuffled identities, unequal group sizes and sources with different widths and scales."""
    rng = np.random.default_rng(seed)
    n = 26
    blocks = [rng.normal(size=(n, width)) * scale + shift for width, scale, shift in ((6, 1.0, 0.0), (3, 20.0, 100.0), (4, 0.05, -1.0))[:sources]]
    signal = np.column_stack([block[:, 0] / block[:, 0].std() for block in blocks])
    y = signal @ rng.normal(size=(sources, targets)) + rng.normal(size=(n, targets)) * 0.4
    groups = rng.permutation(np.repeat(["a", "b", "c"], (5, 6, 9))).tolist() + ["t"] * 6
    present = [np.ones(n, bool) for _ in blocks]
    if masked:
        for mask in present[1:]:
            mask[rng.choice(20, 6, replace=False)] = mask[rng.choice(np.arange(20, 26), 2, replace=False)] = False
    y = (y[:, 0] > np.median(y[:, 0])).astype(int) if task == "classification" else y[:, 0] if targets == 1 else y
    return {"task": task, "blocks": blocks, "present": present, "y": y, "groups": groups, "ids": [f"s{i}" for i in rng.permutation(n)]}


def _dataset(case: dict[str, Any], order: Rows | None = None) -> MultimodalDataset:
    order = np.arange(len(case["ids"])) if order is None else order
    ids = [case["ids"][i] for i in order]
    y = case["y"][order]
    return MultimodalDataset(
        {f"source{i}": TensorSource(block[order], ids, representation_id="tabular_numeric", presence_mask=mask[order])
         for i, (block, mask) in enumerate(zip(case["blocks"], case["present"], strict=True))},
        sample_ids=ids, y=np.array(["low", "high"])[1 - y] if case["task"] == "classification" else y,
        groups=[case["groups"][i] for i in order], partitions=["test" if case["groups"][i] == "t" else "train" for i in order], task_type=case["task"],
    )


def _group_folds(case: dict[str, Any], labels: str = "abc") -> tuple[list[tuple[Rows, Rows]], Rows]:
    groups = np.array(case["groups"])
    pool = np.flatnonzero(groups != "t")
    return [(pool[groups[pool] != label], pool[groups[pool] == label]) for label in labels], np.flatnonzero(groups == "t")


def _early_fusion(case: dict[str, Any], alpha: float) -> Fit:
    """Scale each source on its present training rows; absent rows are zero with a zero indicator."""

    def fit(train: Rows) -> Predict:
        scalers = [StandardScaler().fit(block[train][mask[train]]) for block, mask in zip(case["blocks"], case["present"], strict=True)]
        indicators = not all(mask.all() for mask in case["present"])

        def features(rows: Rows) -> np.ndarray:
            parts = []
            for scaler, block, mask in zip(scalers, case["blocks"], case["present"], strict=True):
                parts.append(np.where(mask[rows, None], scaler.transform(block[rows]), 0.0))
                if indicators:
                    parts.append(mask[rows, None].astype(float))
            return np.hstack(parts)

        if case["task"] == "classification":
            return lambda rows, model=LogisticRegression(C=alpha).fit(features(train), case["y"][train]): model.predict_proba(features(rows))
        model = Ridge(alpha).fit(features(train), case["y"][train])
        return lambda rows: model.predict(features(rows)).reshape(len(rows), -1)

    return fit


def _options(workspace: Path) -> dict[str, Any]:
    return {"verbose": 0, "save_charts": False, "random_state": 5, "workspace_path": workspace}


def _run_early(case: dict[str, Any], values: list[float], workspace: Path, order: Rows | None = None) -> Any:
    encoders = {f"source{i}": StandardScaler() for i in range(len(case["blocks"]))}
    policy = {} if all(mask.all() for mask in case["present"]) else {"missing_source_policy": "zero_with_indicator"}
    if case["task"] == "classification":
        step: dict[str, Any] = {"model": MultimodalClassifier(encoders, model=LogisticRegression(), **policy), "_grid_": {"model__C": values}}
    else:
        step = {"model": MultimodalRegressor(encoders, model=Ridge(), **policy), "_grid_": {"model__alpha": values}}
    return nirs4all.run([LeaveOneGroupOut(), step], _dataset(case, order), **_options(workspace))


def _table(case: dict[str, Any], order: Rows | None = None) -> SpectroDataset:
    """The first source as an ordinary dataset; training rows keep their relative order."""
    order = np.arange(len(case["ids"])) if order is None else order
    held = np.array([case["groups"][i] == "t" for i in order])
    data = SpectroDataset("table")
    for part, rows in (("train", order[~held]), ("test", order[held])):
        data.add_samples(case["blocks"][0][rows], {"partition": part})
        data.add_targets(case["y"][rows])
    rows = np.concatenate([order[~held], order[held]])
    data.add_metadata(np.array([case["groups"][i] for i in rows], dtype=object)[:, None], headers=["batch"])
    return data


_SPLIT = {"split": LeaveOneGroupOut(), "group_by": "batch"}


def _network(outputs: int) -> Any:
    torch.manual_seed(3)
    return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Tanh(), torch.nn.Linear(5, outputs))


def _torch_fit(case: dict[str, Any]) -> Fit:
    """A plain training loop. The seed is set once per run: the folds, then the refit, share one random stream."""
    classes = case["task"] == "classification"
    x = torch.tensor(case["blocks"][0], dtype=torch.float32)
    folds, _ = _group_folds(case)
    fitted = {}
    template = _network(3 if classes else 1)
    torch.manual_seed(5)
    for train in [*(rows for rows, _ in folds), np.sort(np.concatenate([held for _, held in folds]))]:
        model = copy.deepcopy(template)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        y = torch.tensor(case["y"][train])
        batches = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x[train], y.long() if classes else y.float()[:, None]), batch_size=6, shuffle=True,
        )
        loss = torch.nn.CrossEntropyLoss() if classes else torch.nn.MSELoss()
        for _ in range(12):
            for inputs, targets in batches:
                optimizer.zero_grad()
                loss(model(inputs), targets).backward()
                optimizer.step()
        fitted[tuple(train)] = model

    def predict(train: Rows) -> Predict:
        def outputs(rows: Rows) -> np.ndarray:
            values = fitted[tuple(train)](x[rows]).detach().double()
            return (torch.softmax(values, dim=1) if classes else values).numpy()

        return outputs

    return predict


def _run_torch(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    classes = case["task"] == "classification"
    controls = {"epochs": 12, "batch_size": 6, "lr": 0.02, "device": "cpu", **({"loss": "CrossEntropyLoss"} if classes else {})}
    return nirs4all.run([_SPLIT, {"model": _network(3 if classes else 1), "train_params": controls}], _table(case, order), **_options(workspace))


# Routes ---------------------------------------------------------------------


@dataclass
class _Route:
    """One public route: how to run it and which direct fits it must equal."""

    build: Callable[[int], dict[str, Any]]
    run: Callable[..., Any]
    candidates: Callable[[dict[str, Any], Any, list[dict[str, Any]]], list[Fit]]
    tol: float = 1e-8
    folds: str = "abc"  # the group held out by each fold
    copies: bool = False  # each fold also reports the augmented copies of its training rows


def _three_classes(seed: int) -> dict[str, Any]:
    case = _cohort(seed, "classification", sources=1)
    return {**case, "y": np.digitize(case["blocks"][0][:, 0], [-0.4, 0.4])}


def _multimodal(task: str = "regression", **options: Any) -> _Route:
    values = [0.1, 3.0, 300.0]
    return _Route(
        lambda seed: _cohort(seed, task, **options),
        lambda case, path, order=None, single=False: _run_early(case, values[:1] if single else values, path, order),
        lambda case, result, rows: [_early_fusion(case, value) for value in values],
    )


def _run_multimodal_tuning(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    encoders = {f"source{i}": StandardScaler() for i in range(len(case["blocks"]))}
    model = MultimodalRegressor(encoders, model=Ridge(), missing_source_policy="zero_with_indicator")
    return nirs4all.run(
        [LeaveOneGroupOut(), {"model": model}], _dataset(case, order), **_options(workspace),
        tuning={"engine": "n4m", "sampler": "random", "seed": 3, "n_trials": 1 if single else 5, "space": {"model__alpha": [0.1, 3.0, 300.0]}},
    )


def _tuned_fusion(case: dict[str, Any], result: Any, rows: list[dict[str, Any]]) -> list[Fit]:
    """Recompute every trial: its value is the mean of the fold scores, and the lowest one wins."""
    folds, _ = _group_folds(case)
    trials = result.searches[0]["trials"]
    for trial in trials:
        fit = _early_fusion(case, trial["params"]["model__alpha"])
        scores = [_score("regression", case["y"][held], fit(train)(held)) for train, held in folds]
        np.testing.assert_allclose(trial["score"], np.mean(scores), rtol=1e-8)
    best = min(trials, key=lambda trial: trial["score"])
    assert result.tuning_best_params == best["params"] and result.tuning_best_value == best["score"]
    return [_early_fusion(case, best["params"]["model__alpha"])]


def _run_structural(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    # GroupKFold is the only accepted splitter. It holds out the largest group first.
    return nirs4all.run(
        [{"_or_": [None, StandardScaler()]}, {"split": GroupKFold(3), "group_by": "batch"}, {"model": {"_or_": [Ridge(), PLSRegression(scale=False)]}}],
        _table(case, order), **_options(workspace),
        tuning={
            "engine": "n4m", "sampler": "random", "seed": 17, "n_trials": 1 if single else 7, "metric": "rmse", "direction": "minimize",
            "space": {"model.alpha": {"type": "float", "low": 0.01, "high": 100.0, "log": True}, "model.n_components": {"type": "int", "low": 1, "high": 3}},
        },
    )


def _recipe(case: dict[str, Any], params: dict[str, Any], scaled: bool) -> Fit:
    x, y = case["blocks"][0], case["y"]

    def fit(train: Rows) -> Predict:
        scaler = StandardScaler(with_mean=scaled, with_std=scaled).fit(x[train])
        model = Ridge(params["model.alpha"]) if "model.alpha" in params else PLSRegression(params["model.n_components"], scale=False)
        model.fit(scaler.transform(x[train]), y[train])
        return lambda rows: model.predict(scaler.transform(x[rows])).reshape(len(rows), -1)

    return fit


def _structural_winner(case: dict[str, Any], result: Any, rows: list[dict[str, Any]]) -> list[Fit]:
    """Each trial value must equal one of the two recipes allowed by its active parameter."""
    folds, _ = _group_folds(case, "cba")
    recipes = []
    for trial in result.searches[0]["trials"]:
        assert len(trial["params"]) == 1
        options = [_recipe(case, trial["params"], scaled) for scaled in (False, True)]
        values = [np.mean([_score("regression", case["y"][held], fit(train)(held)) for train, held in folds]) for fit in options]
        nearest = int(np.argmin(np.abs(np.array(values) - trial["score"])))
        np.testing.assert_allclose(trial["score"], values[nearest], rtol=1e-6)
        recipes.append(options[nearest])
    values = [trial["score"] for trial in result.searches[0]["trials"]]
    assert result.tuning_best_value == min(values)
    return [recipes[int(np.argmin(values))]]


def _late_fusion(case: dict[str, Any]) -> Fit:
    """Meta-model on nested predictions. With two or three groups, every inner fold holds out one group."""
    classes = case["task"] == "classification"
    y, groups = case["y"], np.array(case["groups"])
    masked = not all(mask.all() for mask in case["present"])

    def base(source: int, train: Rows) -> Predict:
        block, mask = case["blocks"][source], case["present"][source]
        rows = train[mask[train]]
        scaler = StandardScaler().fit(block[rows])
        model = (LogisticRegression(C=[1.0, 0.1][source]) if classes else Ridge([1.0, 5.0][source])).fit(scaler.transform(block[rows]), y[rows])

        def predict(index: Rows) -> np.ndarray:
            inputs = scaler.transform(block[index])
            # The two probabilities add to one, so the final model reads one of them, as in scikit-learn.
            columns = model.predict_proba(inputs)[:, 1:] if classes else model.predict(inputs).reshape(len(index), -1)
            return np.hstack([np.where(mask[index, None], columns, 0.0), *([mask[index, None].astype(float)] if masked else [])])

        return predict

    def features(train: Rows, index: Rows) -> np.ndarray:
        return np.hstack([base(source, train)(index) for source in range(len(case["blocks"]))])

    def fit(train: Rows) -> Predict:
        held = [train[groups[train] == label] for label in np.unique(groups[train])]
        nested = np.vstack([features(np.setdiff1d(train, rows), rows) for rows in held])
        rows = np.concatenate(held)
        meta = (LogisticRegression() if classes else Ridge(0.5)).fit(nested, y[rows])
        output = meta.predict_proba if classes else lambda inputs: meta.predict(inputs).reshape(len(inputs), -1)

        def predict(index: Rows) -> np.ndarray:
            return output(features(train, index))

        predict.of_training_rows = lambda index: output(nested)[np.argsort(rows)][np.searchsorted(np.sort(rows), index)]
        return predict

    return fit


def _two_classes_in_every_fit(seed: int) -> dict[str, Any]:
    """A fit without both classes is refused, so skip the cohorts in which absent rows leave one class."""
    while True:
        case = _cohort(seed, "classification", sources=2, masked=True)
        groups, present = np.array(case["groups"]), case["present"][1]
        kept = [present & np.isin(groups, list(names)) for names in ("a", "b", "c")]
        if all(len(np.unique(case["y"][rows])) == 2 for rows in kept):
            return case
        seed += 1000


def _run_late(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    classes = case["task"] == "classification"
    bases = [LogisticRegression(), LogisticRegression(C=0.1)] if classes else [Ridge(1.0), Ridge(5.0)]
    policy = {} if all(mask.all() for mask in case["present"]) else {"missing_source_policy": "zero_with_indicator"}
    return nirs4all.run(
        [LeaveOneGroupOut(), {"branch": {"by_source": True, **policy, "steps": {f"source{i}": [StandardScaler(), model] for i, model in enumerate(bases)}}},
         {"merge": "predictions"}, LogisticRegression() if classes else Ridge(0.5)],
        _dataset(case, order), **_options(workspace),
    )


def _merged_branch(case: dict[str, Any]) -> Fit:
    """A model before the merge is an additional output; the final model reads the preprocessed features only."""
    x, y = case["blocks"][0], case["y"]
    snv = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)

    def fit(train: Rows) -> Predict:
        scaler = StandardScaler().fit(x[train])
        joined = np.hstack([snv, scaler.transform(x)])
        model = Ridge(0.5).fit(joined[train], y[train])
        return lambda rows: model.predict(joined[rows]).reshape(len(rows), -1)

    return fit


def _run_merged(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    return nirs4all.run(
        [_SPLIT, {"branch": [[roles.SNV()], [StandardScaler()]]}, {"model": PLSRegression(2)}, {"merge": "features"}, {"model": Ridge(0.5)}],
        _table(case, order), **_options(workspace),
    )


def _augmented(case: dict[str, Any]) -> Fit:
    """Each training row gets one copy after SNV, with the same target. Held-out rows are never copied."""
    original = case["blocks"][0]
    n = len(original)
    x = np.vstack([original, (original - original.mean(1, keepdims=True)) / original.std(1, keepdims=True)])  # copy of row i: n + i

    def fit(train: Rows) -> Predict:
        rows = np.concatenate([train, train + n])
        model = Ridge(0.5).fit(x[rows], case["y"][rows % n])
        return lambda index: model.predict(x[index]).reshape(len(index), -1)

    return fit


def _run_augmented(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    return nirs4all.run(
        [_SPLIT, {"sample_augmentation": {"transformers": [roles.SNV()], "count": 1, "selection": "all"}}, {"model": Ridge(0.5)}],
        _table(case, order), **_options(workspace),
    )


_DRAW = {"_sample_": {"distribution": "log_uniform", "from": 0.1, "to": 1000.0, "num": 4}, "param": "alpha", "model": Ridge}


def _run_sampled(case: dict[str, Any], workspace: Path, order: Rows | None = None, single: bool = False) -> Any:
    # Without a seed, every run draws other values. The seed makes the perturbed runs comparable.
    return nirs4all.run([_SPLIT, {**_DRAW, "_seed_": 7}], _table(case, order), **_options(workspace))


def _sampled(case: dict[str, Any], result: Any, rows: list[dict[str, Any]]) -> list[Fit]:
    """Recover each drawn alpha from the first fold only; the other folds, averages and refit then test it."""
    folds, _ = _group_folds(case)
    fits = []
    for group in _variants(rows, len(folds)):
        row = group["val", "fold0"]

        def gap(log_alpha: float, row: dict[str, Any] = row) -> float:
            return float(np.sum((_ridge(case, 10.0**log_alpha)(folds[0][0])(row["index"]) - row["values"]) ** 2))

        grid = np.linspace(-1.5, 3.5, 101)
        start = grid[int(np.argmin([gap(value) for value in grid]))]
        found = minimize_scalar(gap, bounds=(start - 0.06, start + 0.06), method="bounded", options={"xatol": 1e-10})
        assert -1 <= found.x <= 3  # inside the declared range
        fits.append(_ridge(case, 10.0**found.x))
    assert len(fits) == 4
    return fits


def _ridge(case: dict[str, Any], alpha: float) -> Fit:
    x, y = case["blocks"][0], case["y"]
    return lambda train: lambda rows, model=Ridge(alpha).fit(x[train], y[train]): model.predict(x[rows]).reshape(len(rows), -1)


ROUTES = {
    "three_sources": _multimodal(),
    "two_sources_with_absent_rows": _multimodal(sources=2, masked=True),
    "absent_rows_two_targets": _multimodal(masked=True, targets=2),
    "multimodal_classification": _multimodal("classification", masked=True),
    "multimodal_tuning": _Route(lambda seed: _cohort(seed, masked=True), _run_multimodal_tuning, _tuned_fusion),
    "structural_tuning": _Route(lambda seed: _cohort(seed, sources=1), _run_structural, _structural_winner, 1e-5, "cba"),
    "torch_regression": _Route(lambda seed: _cohort(seed, sources=1), _run_torch, lambda case, result, rows: [_torch_fit(case)], 1e-5),
    "torch_classification": _Route(_three_classes, _run_torch, lambda case, result, rows: [_torch_fit(case)], 1e-5),
    "late_fusion": _Route(lambda seed: _cohort(seed, sources=2), _run_late, lambda case, result, rows: [_late_fusion(case)]),
    "late_fusion_with_absent_rows": _Route(lambda seed: _cohort(seed, sources=2, masked=True), _run_late, lambda case, result, rows: [_late_fusion(case)]),
    "late_fusion_classification": _Route(lambda seed: _cohort(seed, "classification", sources=2), _run_late, lambda case, result, rows: [_late_fusion(case)]),
    "late_fusion_classification_with_absent_rows": _Route(
        _two_classes_in_every_fit, _run_late, lambda case, result, rows: [_late_fusion(case)]),
    "model_before_a_feature_merge": _Route(lambda seed: _cohort(seed, sources=1), _run_merged, lambda case, result, rows: [_merged_branch(case)], 1e-5),
    "sample_augmentation": _Route(lambda seed: _cohort(seed, sources=1), _run_augmented, lambda case, result, rows: [_augmented(case)], 1e-5, copies=True),
    "sampled_parameter": _Route(lambda seed: _cohort(seed, sources=1), _run_sampled, _sampled, 1e-4),
}


def _compare(route: _Route, case: dict[str, Any], result: Any, rows: list[dict[str, Any]], tol: float | None = None) -> set[str]:
    folds, test = _group_folds(case, route.folds)
    return _errors(rows, case["y"], folds, test, route.candidates(case, result, rows), case["task"], tol or route.tol, len(case["y"]) if route.copies else 0)


@pytest.mark.parametrize("name", ROUTES)
def test_folds_scores_winner_and_refit_match_direct_fits(name: str, tmp_path: Path) -> None:
    route = ROUTES[name]
    case = route.build(4)
    result = route.run(case, tmp_path / "ws")
    assert _compare(route, case, result, _observe(result)) == set()


def _with_extremes(case: dict[str, Any], rows: Rows) -> dict[str, Any]:
    blocks = [block.copy() for block in case["blocks"]]
    for block in blocks:
        block[rows] = 1e4 * (1 + np.add.outer(np.arange(len(rows)), np.arange(block.shape[1]) ** 2))
    y = case["y"].copy()
    y[rows] = y.max() - y[rows] if case["task"] == "classification" else 1e4
    return {**case, "blocks": blocks, "y": y}


@pytest.mark.parametrize("name", ROUTES)
def test_rows_outside_a_fit_never_change_it(name: str, tmp_path: Path) -> None:
    """Replace the test rows, then one validation fold, by extreme values: fits without them stay bit-identical."""
    route = ROUTES[name]
    case = route.build(4)
    folds, test = _group_folds(case, route.folds)
    reference = _observe(route.run(case, tmp_path / "reference"))
    changed = _observe(route.run(_with_extremes(case, test), tmp_path / "test"))
    assert [(row["partition"], row["fold"]) for row in reference] == [(row["partition"], row["fold"]) for row in changed]
    kept = [(before, after) for before, after in zip(reference, changed, strict=True) if before["partition"] != "test"]
    for before, after in kept:
        np.testing.assert_array_equal(before["values"], after["values"])
    assert name.startswith(("late_fusion", "model_before")) or any(row["fold"] == "final" for row, _ in kept)

    # One candidate, so that a different winner cannot hide a changed fit.
    searches = name.startswith(("three_sources", "two_sources", "absent_rows", "multimodal", "structural"))
    alone = _observe(route.run(case, tmp_path / "single", single=True)) if searches else reference
    altered = _observe(route.run(_with_extremes(case, folds[0][1]), tmp_path / "validation", single=True))
    first, second = ({(row["partition"], row["fold"]): row["values"] for row in rows} for rows in (alone, altered))
    if ("test", "fold0") in first:
        for part in ("train", "test"):
            np.testing.assert_array_equal(first[part, "fold0"], second[part, "fold0"])
        # The other folds train on the altered rows, so their models must change.
        assert any(not np.allclose(first[part, fold], second[part, fold]) for part in ("train", "test") for fold in ("fold1", "fold2"))
    else:  # a late fusion reports its fold models on validation rows only: alter the targets of fold 0 alone
        targets = {**case, "y": _with_extremes(case, folds[0][1])["y"]}
        third = {(row["partition"], row["fold"]): row["values"] for row in _observe(route.run(targets, tmp_path / "targets"))}
        np.testing.assert_array_equal(first["val", "fold0"], third["val", "fold0"])
        assert any(not np.allclose(first["val", fold], third["val", fold]) for fold in ("fold1", "fold2"))


@pytest.mark.parametrize("name", [name for name in ROUTES if not name.startswith("torch")])
def test_results_follow_the_samples_when_rows_are_shuffled(name: str, tmp_path: Path) -> None:
    """Torch is left out: the order of its training rows legitimately defines the mini-batches."""
    route = ROUTES[name]
    case = route.build(4)
    order = np.random.default_rng(11).permutation(len(case["ids"]))
    result = route.run(case, tmp_path / "ws", order)
    rows = _observe(result)
    held = np.array([case["groups"][i] == "t" for i in order])
    source = order if len(case["blocks"]) > 1 else np.concatenate([order[~held], order[held]])
    for row in rows:
        copy_of, position = np.divmod(row["index"], len(source))
        row["index"] = source[position] + copy_of * len(source)
    assert _compare(route, case, result, rows, max(route.tol, 1e-7)) == set()


_REPLAY = """
import json, sys
import numpy as np
import nirs4all
from nirs4all_io import MultimodalDataset, TensorSource

outputs = {}
for name in json.loads(sys.argv[2]):
    data = np.load(f"{sys.argv[1]}/{name}.npz")
    blocks = [data[key] for key in sorted(data.files) if key.startswith("x")]
    inputs = blocks[0]
    if len(blocks) > 1:
        ids = [f"new{i}" for i in range(len(inputs))]
        inputs = MultimodalDataset(
            {f"source{i}": TensorSource(block, ids, representation_id="tabular_numeric", presence_mask=data[f"mask{i}"]) for i, block in enumerate(blocks)},
            sample_ids=ids, partitions=["predict"] * len(ids),
        )
    outputs[name] = np.asarray(nirs4all.predict(f"{sys.argv[1]}/{name}.n4a", inputs).y_pred).tolist()
print("RESULT" + json.dumps(outputs))
"""


def test_archives_predict_unseen_rows_in_a_new_process(tmp_path: Path) -> None:
    expected, route_sources = {}, {}
    for name, route in ROUTES.items():
        case, new = route.build(4), route.build(5)
        with route.run(case, tmp_path / f"ws-{name}") as result:
            result.export(tmp_path / f"{name}.n4a")
            final = next(row for row in _observe(result) if (row["partition"], row["fold"]) == ("test", "final"))
            # Unseen rows follow the known ones in the same arrays; every fit still names its training rows.
            joined = {
                **case, "blocks": [np.vstack(pair) for pair in zip(case["blocks"], new["blocks"], strict=True)],
                "present": [np.concatenate(pair) for pair in zip(case["present"], new["present"], strict=True)],
            }
            pool = np.flatnonzero(np.array(case["groups"]) != "t")
            fits = route.candidates(joined, result, _observe(result))
            if name == "model_before_a_feature_merge":  # the archive holds the best output, here the PLS model of the second branch
                assert (result.best["model_name"], result.best["branch_name"]) == ("PLSRegression", "branch_1")
                fits = [_recipe(joined, {"model.n_components": 2}, scaled=True)]
            refits = [fit(pool) for fit in fits]
        distance = [np.abs((model(final["index"]) if final["has_values"] else model(final["index"]).argmax(1)[:, None]) - final["values"]).max() for model in refits]
        expected[name] = refits[int(np.argmin(distance))](np.arange(len(case["ids"]), len(case["ids"]) + len(new["ids"])))
        route_sources[name] = case["blocks"]
        np.savez(tmp_path / f"{name}.npz", **{f"x{i}": block for i, block in enumerate(new["blocks"])}, **{f"mask{i}": mask for i, mask in enumerate(new["present"])})
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", _REPLAY, str(tmp_path), json.dumps(list(ROUTES))], capture_output=True, text=True, timeout=110, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    replayed = json.loads(done.stdout.split("RESULT")[1])
    for name, want in expected.items():
        got = np.asarray(replayed[name])
        if ROUTES[name].build(4)["task"] == "classification":
            labels = np.array(["high", "low"])[want.argmax(1)] if len(route_sources[name]) > 1 else want.argmax(1)
            np.testing.assert_array_equal(got.ravel(), labels, err_msg=name)
        else:
            np.testing.assert_allclose(got.reshape(want.shape), want, rtol=max(ROUTES[name].tol, 1e-7), atol=1e-7, err_msg=name)


# Conformal intervals and tuning on explicit arrays -------------------------


def _radius(residuals: np.ndarray, coverage: float) -> float:
    """The k-th smallest absolute residual with k = ceil((n + 1) * coverage); no finite interval beyond n."""
    rank = math.ceil((len(residuals) + 1) * coverage - 1e-12)
    return float(np.sort(residuals)[rank - 1]) if rank <= len(residuals) else math.inf


def _intervals(result: Any, coverage: float) -> tuple[np.ndarray, np.ndarray]:
    block = result.intervals[coverage]
    return np.asarray(block.lower, float), np.asarray(block.upper, float)


def _names(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


def test_conformal_intervals_of_an_archived_model_use_held_out_residuals(tmp_path: Path) -> None:
    """Training, calibration and new samples are disjoint; ranks, radii and bounds are recomputed."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(120, 6)).astype(np.float32)  # the precision that a dataset stores
    y = x @ rng.normal(size=6) + rng.normal(size=120)
    training, calibration, new = np.arange(40), np.arange(40, 79), np.arange(79, 120)
    data = SpectroDataset("cohort")
    for part, rows in (("train", training), ("test", calibration)):
        data.add_samples(x[rows], {"partition": part})
        data.add_targets(y[rows])
    with nirs4all.run([StandardScaler(), KFold(3), {"model": Ridge(2.0)}], data, **_options(tmp_path / "ws")) as result:
        archive = result.export(tmp_path / "ridge.n4a")
    scaler = StandardScaler().fit(x[training])
    direct = Ridge(2.0).fit(scaler.transform(x[training]), y[training]).predict(scaler.transform(x))
    calibration_record = nirs4all.calibrate(archive, data, selector={"partition": "test"}, coverages=[0.5, 0.8, 0.9, 0.99], small_sample_policy="unbounded")
    calibrated = nirs4all.predict_calibrated(calibration_record, np.ravel(nirs4all.predict(archive, x[new]).y_pred), _names("n", len(new)))
    residuals = np.abs(y[calibration] - direct[calibration])
    for coverage in (0.5, 0.8, 0.9):
        lower, upper = _intervals(calibrated, coverage)
        np.testing.assert_allclose(upper, direct[new] + _radius(residuals, coverage), rtol=0, atol=1e-6)
        np.testing.assert_allclose(lower, direct[new] - _radius(residuals, coverage), rtol=0, atol=1e-6)
        # The number of calibration residuals inside the radius is exactly the rank.
        assert np.sum(residuals <= _radius(residuals, coverage)) == math.ceil(40 * coverage)
    lower, upper = _intervals(calibrated, 0.99)
    assert np.isneginf(lower).all() and np.isposinf(upper).all()  # 39 samples cannot support 99 %


def test_conformal_groups_joint_targets_order_and_overlap() -> None:
    rng = np.random.default_rng(3)
    truth, new = rng.normal(size=(30, 2)), rng.normal(size=(4, 2))
    predicted = truth + rng.normal(size=(30, 2)) * [1.0, 5.0]
    names, rows_new = _names("c", 30), _names("n", 4)
    residuals = np.abs(truth - predicted)

    record = nirs4all.calibrate_predictions(truth, predicted, names, coverages=0.8, multi_target_policy="joint_max", training_ids=())
    joint = nirs4all.predict_calibrated(record, new, rows_new)
    np.testing.assert_allclose(_intervals(joint, 0.8)[1], new + _radius(residuals.max(1), 0.8), rtol=1e-12)

    labels = np.array(["a"] * 12 + ["b"] * 18)
    order = rng.permutation(30)
    for rows in (np.arange(30), order):
        record = nirs4all.calibrate_predictions(
            truth[rows, 1], predicted[rows, 1], [f"c{i}" for i in rows], coverages=0.8, group_by="site", groups={"site": labels[rows]}, training_ids=())
        grouped = nirs4all.predict_calibrated(record, new[:, 1], rows_new, groups={"site": list("abab")})
        want = new[:, 1] + [_radius(residuals[labels == site, 1], 0.8) for site in "abab"]
        np.testing.assert_allclose(_intervals(grouped, 0.8)[1], want, rtol=1e-12)

    record = nirs4all.calibrate_predictions(truth[:, 0], predicted[:, 0], names, coverages=0.8, training_ids=())
    with pytest.raises(RuntimeError, match="used to calibrate: c7"):
        nirs4all.predict_calibrated(record, new[:, 0], ["n0", "c7", "n2", "n3"])


def _explicit_tuning(pipeline: list[Any], data: tuple[Any, ...], x: np.ndarray, y: np.ndarray, workspace: Path) -> Any:
    return nirs4all.run(
        pipeline, data, workspace_path=workspace,
        tuning={
            "engine": "n4m", "sampler": "random", "seed": 1, "n_trials": 6, "metric": "rmse", "direction": "minimize",
            "space": {"model.alpha": [0.01, 1.0, 100.0]}, "score_data": {"X": x[14:20], "y": y[14:20], "sample_ids": _names("score", 6)},
            "winner": {"X": x[20:], "y_true": y[20:], "score": 0.0, "sample_ids": _names("new", len(x) - 20)},
        },
    )


def _arrays() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(26, 6))
    return x, 2 * x[:, 0] - x[:, 3] + rng.normal(size=26) * 0.3


def test_tuning_on_explicit_arrays_scores_the_declared_cohort(tmp_path: Path) -> None:
    x, y = _arrays()
    result = _explicit_tuning([StandardScaler(), Ridge()], (x[:14], y[:14]), x, y, tmp_path)
    scaler = StandardScaler().fit(x[:14])

    def predict(alpha: float, rows: slice) -> np.ndarray:
        return Ridge(alpha).fit(scaler.transform(x[:14]), y[:14]).predict(scaler.transform(x[rows]))

    trials = result.searches[0]["trials"]
    assert len({trial["params"]["model.alpha"] for trial in trials}) > 1
    for trial in trials:
        np.testing.assert_allclose(trial["score"], np.sqrt(np.mean((predict(trial["params"]["model.alpha"], slice(14, 20)) - y[14:20]) ** 2)), rtol=1e-10)
    best = min(trials, key=lambda trial: trial["score"])
    assert result.tuning_best_value == best["score"] and result.tuning_best_params == best["params"]
    (row,) = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_allclose(np.ravel(row["y_pred"]), predict(best["params"]["model.alpha"], slice(20, None)), rtol=1e-10)


# The oracle itself ----------------------------------------------------------


@pytest.mark.parametrize("name", ["two_sources_with_absent_rows", "multimodal_classification"])
def test_oracle_detects_deliberate_errors(name: str, tmp_path: Path) -> None:
    """Each alteration of the reported rows is found, on the property that it breaks."""
    route = ROUTES[name]
    case = route.build(4)
    result = route.run(case, tmp_path)
    folds, test = _group_folds(case)
    rows = _observe(result)
    candidates = route.candidates(case, result, rows)
    assert _errors(rows, case["y"], folds, test, candidates, case["task"]) == set()

    def find(data: list[dict[str, Any]], part: str, fold: str) -> dict[str, Any]:
        return next(row for row in data if (row["partition"], row["fold"]) == (part, fold))

    def swap(row: dict[str, Any]) -> None:
        row["values"][[0, 1]] = row["values"][[1, 0]]

    def in_sample(data: list[dict[str, Any]]) -> None:
        row, final = find(data, "val", "fold0"), find(data, "train", "final")
        row["values"][0] = final["values"][final["index"] == row["index"][0]][0]

    def other_fold(data: list[dict[str, Any]]) -> None:
        find(data, "test", "fold0")["values"] = find(data, "test", "fold1")["values"].copy()

    def reverse_variants(data: list[dict[str, Any]]) -> None:
        best, *others = (group for group in _variants(data, len(folds)))
        for key in best:
            if key[0] == "val":
                rows_of_key = [best[key], others[0][key], others[1][key]]
                for row, value in zip(rows_of_key, [row["values"].copy() for row in reversed(rows_of_key)], strict=True):
                    row["values"] = value

    def drop_variant(data: list[dict[str, Any]]) -> None:
        lost = next(row["variant"] for row in data if row["variant"] != find(data, "test", "final")["variant"])
        data[:] = [row for row in data if row["variant"] != lost]

    alterations: dict[str, tuple[Callable[[list[dict[str, Any]]], Any], str]] = {
        "two validation rows exchanged": (lambda data: swap(find(data, "val", "fold0")), "validation"),
        "two out-of-fold rows exchanged": (lambda data: swap(find(data, "val", "avg")), "oof"),
        "in-sample value used as validation": (in_sample, "validation"),
        "wrong fold model": (other_fold, "test"),
        "one tiny change": (lambda data: find(data, "val", "fold1")["values"].__iadd__(1e-6), "validation"),
        "wrong sample identity": (lambda data: find(data, "val", "fold0")["index"].__setitem__(0, find(data, "val", "fold1")["index"][0]), "validation rows"),
        "score off by 1e-5": (lambda data: find(data, "val", "avg")["scores"].__setitem__("val", find(data, "val", "avg")["scores"]["val"] + 1e-5), "oof score"),
        "fold model instead of the refit": (lambda data: find(data, "test", "final").__setitem__("values", find(data, "test", "fold0")["values"][np.argsort(find(data, "test", "fold0")["index"])]), "refit test"),
        "wrong target": (lambda data: find(data, "val", "fold0")["truth"].__iadd__(1), "validation targets"),
        "average without one fold": (lambda data: find(data, "test", "avg").__setitem__("values", find(data, "test", "fold0")["values"].copy()), "test average"),
        "losing variant selected": (reverse_variants, "winner"),
        "variant missing": (drop_variant, "variants"),
    }
    for label, (alter, wanted) in alterations.items():
        altered = copy.deepcopy(rows)
        alter(altered)
        assert wanted in _errors(altered, case["y"], folds, test, candidates, case["task"]), label
