"""Command-line rankings, thresholds and statistics against independent scores."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.cli.commands import workspace as workspace_cli
from nirs4all.cli.main import main
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")

N_TRAIN = 36


def _train(project: Path, x: np.ndarray, y: np.ndarray, model: object) -> None:
    with nirs4all.run(
        [KFold(3), model], (x, y, {"train": N_TRAIN}), engine="dag-ml", workspace_path=project,
        save_artifacts=False, save_charts=False, verbose=0,
    ):
        pass


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch):
    log = Mock()
    monkeypatch.setattr(workspace_cli, "logger", log)

    def invoke(project: Path, *arguments: str) -> str:
        log.reset_mock()
        monkeypatch.setattr(sys, "argv", ["nirs4all", "workspace", *arguments, "--workspace", str(project)])
        main()
        return "\n".join(str(call.args[0]) for call in log.info.call_args_list)

    return invoke


def test_best_chain_follows_the_direction_of_its_own_metric(tmp_path: Path, cli) -> None:
    """Low RMSE and high balanced accuracy win; the two are never ranked together."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(48, 4)).astype(np.float32)
    regression = 3.0 * x[:, 0] + rng.normal(scale=0.1, size=48)
    spectra, classes = make_classification(n_samples=48, n_features=5, class_sep=2.0, random_state=4)
    project = tmp_path / "project"
    for alpha in (1e6, 1e-3):
        _train(project, x, regression, Ridge(alpha=alpha))
    for model in (DummyClassifier(strategy="most_frequent"), LogisticRegression()):
        _train(project, spectra.astype(np.float32), classes, model)

    ranked = {metric: cli(project, "query-best", "--evaluation-metric", metric) for metric in ("rmse", "balanced_accuracy")}
    assert "Ridge" not in ranked["balanced_accuracy"] and "Logistic" not in ranked["rmse"]
    assert ranked["balanced_accuracy"].index("LogisticRegression") < ranked["balanced_accuracy"].index("DummyClassifier")

    pooled, fold_means = [], []
    for alpha in (1e-3, 1e6):
        oof = np.empty(N_TRAIN)
        folds = []
        for fit, held_out in KFold(3).split(x[:N_TRAIN]):
            oof[held_out] = Ridge(alpha=alpha).fit(x[fit], regression[fit]).predict(x[held_out])
            folds.append(root_mean_squared_error(regression[held_out], oof[held_out]))
        pooled.append(root_mean_squared_error(regression[:N_TRAIN], oof))
        fold_means.append(np.mean(folds))
    assert pooled[0] < pooled[1]
    rows = [line.split() for line in ranked["rmse"].splitlines() if "Ridge" in line]
    # The ranking uses all out-of-fold rows together; the fold mean is shown next to it.
    assert [float(row[-3]) for row in rows] == pytest.approx(pooled, rel=1e-4)
    assert [float(row[-2]) for row in rows] == pytest.approx(fold_means, rel=1e-4)

    reversed_rows = [line.split() for line in cli(project, "query-best", "--evaluation-metric", "rmse", "--descending").splitlines() if "Ridge" in line]
    assert [row[-2] for row in reversed_rows] == [row[-2] for row in reversed(rows)]


def test_thresholds_and_statistics_use_the_requested_score(tmp_path: Path, cli) -> None:
    spectra, classes = make_classification(n_samples=48, n_features=5, flip_y=0.2, class_sep=0.8, random_state=4)
    spectra = spectra.astype(np.float32)
    project = tmp_path / "project"
    _train(project, spectra, classes, LogisticRegression())
    with WorkspaceStore.open_readonly(project) as store:
        rows = store.query_predictions().to_dicts()

    model = LogisticRegression().fit(spectra[:N_TRAIN], classes[:N_TRAIN])
    (final,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("test", "final")]
    assert final["test_score"] == pytest.approx(balanced_accuracy_score(classes[N_TRAIN:], model.predict(spectra[N_TRAIN:])))

    def kept(*options: str) -> int:
        return int(re.search(r"Found (\d+) predictions", cli(project, "filter", *options)).group(1))

    for column, option in (("train_score", "--train-score"), ("val_score", "--val-score"), ("test_score", "--test-score")):
        values = [row[column] for row in rows if row[column] is not None]
        threshold = sorted(set(values))[1]
        assert 0 < sum(value >= threshold for value in values) < len(rows)
        assert kept(option, repr(threshold)) == sum(value >= threshold for value in values)
        statistics = cli(project, "stats", "--metric", column)
        assert f"Score statistics for {column}" in statistics
        (line,) = [line for line in statistics.splitlines() if line.strip().startswith("balanced_accuracy")]
        count, mean, low, high = map(float, line.split()[1:])
        assert count == len(values)
        assert (mean, low, high) == pytest.approx((np.mean(values), min(values), max(values)), abs=1e-5)

    both = [row for row in rows if None not in (row["train_score"], row["val_score"]) and row["train_score"] >= 0.7 and row["val_score"] >= 0.7]
    assert kept("--train-score", "0.7", "--val-score", "0.7") == len(both)
