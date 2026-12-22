"""Balanced augmentation reaches its target inside each training scope, from that scope's own rows.

The augmenter is SNV, so each child equals ``SNV(parent)`` and the fitted matrix reveals the parent of every row.
Replaces 1.10.0 tests which asserted ``num_predictions >= 0``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.operators.transforms import StandardNormalVariate

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 40, 48


def _classes(y: np.ndarray) -> np.ndarray:
    return y


def _equal_width(count: int) -> Any:
    return lambda y: np.digitize(y, np.linspace(y.min(), y.max(), count + 1)[1:-1])


def _quantile(count: int) -> Any:
    return lambda y: np.digitize(y, np.quantile(y, np.linspace(0, 1, count + 1))[1:-1])


# Name: options, label of each training row, wanted size of a label from its size and the largest size.
CASES: dict[str, tuple[dict[str, Any], Any, Any]] = {
    "width-by-value": ({"target_size": 15, "bins": 5, "binning_strategy": "equal_width", "bin_balancing": "value"}, _equal_width(5), lambda n, top: 15),
    "width-by-sample": ({"target_size": 20, "bins": 5, "bin_balancing": "sample"}, _equal_width(5), lambda n, top: 20),
    "quantile": ({"target_size": 18, "bins": 4, "binning_strategy": "quantile"}, _quantile(4), lambda n, top: 18),
    "classes": ({"target_size": 20}, _classes, lambda n, top: 20),
    "class-factor": ({"max_factor": 2.0}, _classes, lambda n, top: min(2 * n, top)),
    "class-share": ({"ref_percentage": 0.8}, _classes, lambda n, top: int(0.8 * top)),
}


@pytest.mark.parametrize("fold_local", [False, True], ids=["before-the-splitter", "after-the-splitter"])
@pytest.mark.parametrize("name", CASES)
def test_balanced_children_come_from_the_training_rows_of_their_scope(name: str, fold_local: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    options, label, wanted = CASES[name]
    rng = np.random.default_rng(1)
    x = (rng.normal(size=(TOTAL, 12)) + 4).astype(np.float32)
    children = np.asarray(StandardNormalVariate().fit_transform(x))
    regression = label is not _classes
    if regression:
        values = np.exp(rng.normal(size=TOTAL))
        y = np.repeat(values[: TOTAL // 2], 2) if name == "width-by-value" else values  # Pairs share one value.
        y = np.r_[rng.permutation(y[:TRAIN]), y[TRAIN:]]
    else:
        y = np.r_[rng.permutation(np.repeat([0, 1, 2], [20, 12, 8])), np.zeros(TOTAL - TRAIN, dtype=int)]
    model = Ridge() if regression else DecisionTreeClassifier(random_state=0)
    fitted: list[tuple[np.ndarray, np.ndarray]] = []
    fit = type(model).fit

    def capture(self: Any, features: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
        fitted.append((np.array(features), np.ravel(target).copy()))
        return fit(self, features, target, *args, **kwargs)

    monkeypatch.setattr(type(model), "fit", capture)
    augment = {"sample_augmentation": {"transformers": [StandardNormalVariate()], "balance": "y", "selection": "random", "random_state": 42, **options}}
    folds = KFold(2)
    with nirs4all.run([folds, augment, model] if fold_local else [augment, folds, model], (x, y, {"train": TRAIN}), engine="dag-ml",
                      workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)

    scopes = [*(train for train, _ in folds.split(x[:TRAIN])), np.arange(TRAIN)]
    assert len(fitted) == len(scopes)
    for features, target in fitted:
        parents = []
        for spectrum in features:
            distances = np.abs(x - spectrum).max(axis=1), np.abs(children - spectrum).max(axis=1)
            is_child = bool(distances[1].min() < distances[0].min())
            assert distances[is_child].min() < 1e-4
            parents.append((is_child, int(distances[is_child].argmin())))
        np.testing.assert_allclose(target, y[[parent for _, parent in parents]], rtol=1e-6)
        base = sorted(parent for is_child, parent in parents if not is_child)
        scope, = [index for index, rows_in_scope in enumerate(scopes) if base == list(rows_in_scope)]
        scopes[scope] = np.array([-1])  # Each scope is fitted once.
        counts = Counter(parent for is_child, parent in parents if is_child)
        assert set(counts) <= set(base)
        labels = label(y[base])
        largest = max(Counter(labels.tolist()).values())
        for value in np.unique(labels):
            members = np.asarray(base)[labels == value]
            assert len(members) + sum(counts[index] for index in members) == max(len(members), wanted(len(members), largest))
            # The children are shared evenly: between samples, or first between distinct target values.
            shares = [counts[index] for index in members]
            if name == "width-by-value":
                shares = [sum(counts[index] for index in members[y[members] == level]) for level in np.unique(y[members])]
            assert max(shares) - min(shares) <= 1
    validation = {str(row["fold_id"]): sorted(row["sample_indices"]) for row in rows}
    for fold, (_, held_out) in enumerate(folds.split(x[:TRAIN])):
        assert validation[str(fold)] == list(held_out)  # Children are never scored.
