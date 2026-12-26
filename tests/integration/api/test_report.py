"""`result.report()`: Core reads the rows of the Python engine. Each number is computed again here from the rows."""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.data import Predictions

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 12))
Y = 2 * X[:, 0] + 0.1 * RNG.normal(size=60)
DATA = {"train_x": X[:44], "train_y": Y[:44], "test_x": X[44:], "test_y": Y[44:]}
QUIET = {"verbose": 0, "save_charts": False}


def _rmse(rows):
    residuals = np.concatenate([np.ravel(row["y_true"]) - np.ravel(row["y_pred"]) for row in rows])
    return np.sqrt(np.mean(residuals**2))


def test_each_variant_has_its_scores_and_the_best_one_comes_first(tmp_path):
    recipe = [KFold(3), {"_or_": [None, roles.SNV()]}, {"model": Ridge()}]
    with nirs4all.run(recipe, DATA, workspace_path=tmp_path, **QUIET) as result:
        table = result.report()
        with Predictions.from_workspace(tmp_path) as stored:
            assert [row["cv_score"] for row in stored.report()] == [row["cv_score"] for row in table]
        rows = result.predictions.filter_predictions()

    assert [[step["name"] for step in row["steps"]] for row in table] == [[], ["snv"]]
    assert [row["refit"] for row in table] == [True, False]
    assert table[0]["cv_score"] < table[1]["cv_score"]
    assert table[0]["names"] == {
        "cv_score": "RMSECV", "cv_fold_mean": "MF_Val", "test_score": "RMSEP",
        "test_average": "Ens_Test", "test_weighted_average": "W_Ens_Test",
    }
    for entry, prefix in zip(table, ("", "snv"), strict=True):
        own = [row for row in rows if row["preprocessings"] == prefix]
        folds = [[row for row in own if row["partition"] == "val" and row["fold_id"] == str(fold)] for fold in range(3)]
        assert entry["cv_score"] == pytest.approx(_rmse(sum(folds, [])), rel=1e-12)
        assert entry["cv_fold_mean"] == pytest.approx(np.mean([_rmse(fold) for fold in folds]), rel=1e-12)
        assert entry["cv_score"] != pytest.approx(entry["cv_fold_mean"], rel=1e-3)
        for name, fold in (("test_score", "final"), ("test_average", "avg"), ("test_weighted_average", "w_avg")):
            test = [row for row in own if row["partition"] == "test" and row["fold_id"] == fold]
            assert entry[name] == (pytest.approx(_rmse(test), rel=1e-12) if test else None)
    statistics = {part["partition"]: part["statistics"] for part in table[0]["partitions"]}
    assert {name: values["sample_count"] for name, values in statistics.items()} == {"train": 44, "val": 44, "test": 16}
    assert statistics["test"]["mean"] == pytest.approx(Y[44:].mean())


def test_two_datasets_two_runs_and_the_words_of_machine_learning(tmp_path):
    other = {name: values * 2 if name.endswith("_x") else values for name, values in DATA.items()}
    data = [{**DATA, "name": "wheat"}, {**other, "name": "corn"}]
    for _ in range(2):
        with nirs4all.run([KFold(3), Ridge()], data, workspace_path=tmp_path, report_naming="ml", **QUIET) as result:
            table = result.report()
            assert result.report(naming="nirs")[0]["names"]["test_score"] == "RMSEP"
    assert [row["dataset"] for row in table] == ["corn", "wheat"]
    assert {row["names"]["test_score"] for row in table} == {"Test_Score"}
    with Predictions.from_workspace(tmp_path) as stored:
        rows = stored.report()
    assert [row["dataset"] for row in rows] == ["corn", "corn", "wheat", "wheat"]
    assert len({row["variant_id"] for row in rows}) == 4


def test_a_classifier_and_a_run_without_folds():
    codes = np.arange(60) % 3
    spectra = X + np.eye(12)[codes]
    data = {"train_x": spectra[:45], "train_y": codes[:45], "test_x": spectra[45:], "test_y": codes[45:]}
    with nirs4all.run([StratifiedKFold(3), LogisticRegression()], data, **QUIET) as result:
        (row,) = result.report()
        (pooled,) = result.predictions.filter_predictions(partition="val", fold_id="avg")
    assert (row["names"]["cv_score"], row["names"]["test_score"]) == ("CV_BalAcc", "Test_BalAcc")
    assert row["cv_score"] == pytest.approx(balanced_accuracy_score(np.ravel(pooled["y_true"]), np.ravel(pooled["y_pred"])))

    with pytest.warns(UserWarning, match="No splitter"), nirs4all.run([Ridge()], DATA, **QUIET) as result:
        (row,) = result.report()
        (test,) = result.predictions.filter_predictions(partition="test")
    assert (row["cv_score"], row["cv_basis"]) == (None, "none")
    assert row["test_score"] == pytest.approx(_rmse([test]), rel=1e-12)
