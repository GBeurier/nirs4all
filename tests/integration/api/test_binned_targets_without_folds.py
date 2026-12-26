"""Targets cut into bins train a classifier on the bins of the measured values."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import KBinsDiscretizer

import nirs4all

pytestmark = [pytest.mark.sklearn, pytest.mark.filterwarnings("ignore::nirs4all.pipeline.dagml.full_train.NoSplitEvaluationWarning")]

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 8))
Y = 2 * X[:, 0] + X[:, 3] + 0.1 + RNG.normal(0, 0.3, 60)
TARGETS = {
    "three bins": (Y, 3, "quantile"),
    "empty middle bins": (np.where(Y > 1, Y + 30, Y), 4, "uniform"),
    "integer targets": (np.round(30 + 4 * Y).astype(int), 3, "uniform"),
}


@pytest.mark.parametrize("save_artifacts", [True, False])
@pytest.mark.parametrize("case", TARGETS)
def test_stored_classes_and_probabilities_match_a_direct_fit(tmp_path: Path, case: str, save_artifacts: bool) -> None:
    y, bins, strategy = TARGETS[case]
    train, test = slice(0, 48), slice(48, 60)

    def discretizer() -> Any:
        return KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy=strategy)

    binning = discretizer().fit(np.asarray(y[train], dtype=float)[:, None])
    classes = np.ravel(binning.transform(np.asarray(y, dtype=float)[:, None]))
    reference = LogisticRegression().fit(X[train], classes[train])
    # As in scikit-learn, a bin without any row has no column, and the row names its classes. 1.10.0 gave it a column of zeros.
    probabilities = reference.predict_proba(X[test])

    data = {"train_x": X[train], "train_y": y[train], "test_x": X[test], "test_y": y[test]}
    workspace = tmp_path / "workspace"
    with nirs4all.run(
        [{"y_processing": discretizer()}, LogisticRegression()], data, workspace_path=workspace,
        save_artifacts=save_artifacts, save_charts=False, verbose=0,
    ) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        np.testing.assert_array_equal(np.ravel(row["y_true"]), classes[test])
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), reference.predict(X[test]))
        np.testing.assert_allclose(row["y_proba"], probabilities, atol=1e-5)
        assert [float(name) for name in row["class_names"]] == reference.classes_.tolist()
        if save_artifacts:
            archive = result.export(tmp_path / "model.n4a")
            np.testing.assert_array_equal(np.ravel(nirs4all.predict(archive, X[test]).y_pred), reference.predict(X[test]))


@pytest.mark.parametrize("save_artifacts", [True, False])
@pytest.mark.parametrize("integers", [False, True])
def test_declared_edges_apply_to_the_measured_values(tmp_path: Path, integers: bool, save_artifacts: bool) -> None:
    y = np.round(30 + 4 * Y).astype(int) if integers else 30 + 4 * Y
    edges = [25, 31, 36]
    classes = np.digitize(y, edges)
    data = {"train_x": X[:48], "train_y": y[:48], "test_x": X[48:], "test_y": y[48:]}
    with nirs4all.run(
        [{"y_processing": roles.RangeDiscretizer(edges=edges)}, KFold(3), LogisticRegression()], data,
        workspace_path=tmp_path / "workspace", refit=save_artifacts, save_artifacts=save_artifacts, save_charts=False, verbose=0,
    ) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        for fold, (train, validation) in enumerate(KFold(3).split(X[:48])):
            row, = [row for row in rows if row["fold_id"] == f"fold{fold}"]
            reference = LogisticRegression().fit(X[train], classes[train])
            np.testing.assert_array_equal(np.ravel(row["y_true"]), classes[validation])
            np.testing.assert_array_equal(np.ravel(row["y_pred"]), reference.predict(X[validation]))


def test_a_run_with_folds_stores_the_final_model_of_the_learned_bins(tmp_path: Path) -> None:
    def discretizer() -> Any:
        return KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform")

    data = {"train_x": X[:48], "train_y": Y[:48], "test_x": X[48:], "test_y": Y[48:]}
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    with nirs4all.run(
        [{"y_processing": discretizer()}, KFold(3), model], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "model.n4a")
    classes = np.ravel(discretizer().fit_transform(Y[:48, None]))
    reference = RandomForestClassifier(n_estimators=5, random_state=0).fit(X[:48], classes)
    np.testing.assert_array_equal(np.ravel(nirs4all.predict(archive, X[48:]).y_pred), reference.predict(X[48:]))
