"""Groups and other keys passed with arrays reach the run, or a warning names them. Expected values come from scikit-learn."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, cross_val_predict

import nirs4all
from nirs4all.data import SpectroDataset

RNG = np.random.default_rng(3)
# 12 specimens with 3 shuffled rows each. The target is constant in a specimen.
SPECIMEN = np.repeat(np.arange(12), 3)[RNG.permutation(36)]
Y = (RNG.normal(size=12) * 10)[SPECIMEN]
X = np.column_stack([Y, RNG.normal(size=36) * 30, RNG.normal(size=36)]) + RNG.normal(size=(36, 3))
LABELS = np.array([f"s{number:02d}" for number in SPECIMEN])

FORMS = {
    "tuple": lambda groups: (X, Y, {"groups": groups}),
    "dict": lambda groups: {"X": X, "y": Y, "groups": groups},
}


def _run(splitter, dataset):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nirs4all.run([splitter, {"model": Ridge()}], dataset, verbose=0, save_charts=False)
    return result, [str(item.message) for item in caught if " not used" in str(item.message)]


def _rmsecv(splitter, groups=None, rows=slice(None)):
    predicted = cross_val_predict(Ridge(), X[rows], Y[rows], cv=splitter, groups=groups)
    return np.sqrt(np.mean((predicted - Y[rows]) ** 2))


@pytest.mark.parametrize("groups", [SPECIMEN, LABELS, LABELS.tolist()], ids=["integers", "text", "list"])
@pytest.mark.parametrize("splitter", [GroupKFold(3), LeaveOneGroupOut()], ids=["GroupKFold", "LeaveOneGroupOut"])
@pytest.mark.parametrize("form", FORMS)
def test_group_splitters_use_the_groups_of_the_dataset(form, splitter, groups):
    expected = _rmsecv(splitter, groups)
    assert expected != pytest.approx(_rmsecv(KFold(3)), rel=1e-2)

    result, unused = _run(splitter, FORMS[form](groups))
    named, _ = _run({"split": splitter, "group_by": "groups"}, FORMS[form](groups))

    assert result.cv_best_score == pytest.approx(expected, rel=1e-6)
    assert named.cv_best_score == pytest.approx(expected, rel=1e-6)
    assert unused == []


@pytest.mark.parametrize("form", FORMS)
def test_a_splitter_without_groups_keeps_its_folds_and_warns(form):
    splitter = KFold(3, shuffle=True, random_state=1)

    result, unused = _run(splitter, FORMS[form](LABELS))

    assert result.cv_best_score == pytest.approx(_rmsecv(splitter), rel=1e-6)
    assert len(unused) == 1
    assert "'groups'" in unused[0] and "KFold" in unused[0]
    assert "GroupKFold" in unused[0] and "group_by" in unused[0]


def test_groups_follow_the_rows_of_declared_partitions():
    held = np.isin(SPECIMEN, [2, 7])
    train, test = np.flatnonzero(~held)[::-1], np.flatnonzero(held)

    result, unused = _run(GroupKFold(3), (X, Y, {"test": test, "train": train, "groups": LABELS}))

    assert result.cv_best_score == pytest.approx(_rmsecv(GroupKFold(3), LABELS[train], train), rel=1e-6)
    expected_test = np.sqrt(np.mean((Ridge().fit(X[train], Y[train]).predict(X[test]) - Y[test]) ** 2))
    assert result.best_rmse == pytest.approx(expected_test, rel=1e-6)
    assert unused == []


@pytest.mark.parametrize("missing", [None, float("nan"), " "], ids=["None", "NaN", "blank"])
def test_rows_without_a_group_are_one_block_and_a_warning_counts_them(missing):
    groups = LABELS.astype(object)
    groups[[1, 9, 17]] = missing
    known = np.where(np.isin(np.arange(36), [1, 9, 17]), "train rows without groups", LABELS)
    with pytest.warns(UserWarning, match="3 of 36 training rows have no label in 'groups'"):
        result = nirs4all.run([GroupKFold(3), Ridge()], (X, Y, {"groups": groups}), verbose=0, save_charts=False)
    assert result.cv_best_score == pytest.approx(_rmsecv(GroupKFold(3), known), rel=1e-6)


def test_rows_without_a_specimen_name_are_not_one_specimen():
    """One in training and one in the test stopped the run: "An origin cannot cross partitions"."""
    data = SpectroDataset("scans")
    data.add_samples(X[:30], {"partition": "train"})
    data.add_samples(X[30:], {"partition": "test"})
    data.add_targets(Y)
    names = np.array([f"p{row // 2}" for row in range(36)], dtype=object)
    names[[4, 5, 20, 33]] = None
    data.add_metadata(pd.DataFrame({"specimen": names}))
    data.set_repetition("specimen")
    with pytest.warns(UserWarning, match="3 of 30 training rows have no label in 'specimen'"):
        result = nirs4all.run([KFold(3), Ridge()], data, verbose=0, save_charts=False)
    block = {4, 5, 20}
    held = [set(row["sample_indices"]) for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in ("fold0", "fold1", "fold2")]
    assert len(held) == 3 and all(block <= rows or not block & rows for rows in held)


def test_groups_need_one_label_for_each_row():
    for dataset in ((X, Y, {"groups": LABELS[:5]}), {"X": X, "y": Y, "groups": LABELS[:5]}):
        with pytest.raises(ValueError, match="36"):
            _run(GroupKFold(3), dataset)


def test_keys_that_no_run_reads_are_named_and_the_others_are_kept():
    dataset = {"X": X, "y": Y, "metadata": {"specimen": LABELS}, "sample_weight": np.ones(36), "wavelength": [1, 2, 3], "task_type": "regression"}

    result, unused = _run({"split": GroupKFold(3), "group_by": "specimen"}, dataset)

    # SDK 1.10.0 lost ``metadata`` as soon as another key stood beside it.
    assert result.cv_best_score == pytest.approx(_rmsecv(GroupKFold(3), LABELS), rel=1e-6)
    assert len(unused) == 1
    assert "'sample_weight', 'wavelength'" in unused[0]
    assert "'specimen'" not in unused[0] and "'task_type'" in unused[0]


@pytest.mark.parametrize("splitter", [GroupKFold(3), KFold(3)], ids=["GroupKFold", "KFold"])
def test_a_split_by_a_missing_column_is_refused_before_training(monkeypatch, splitter):
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))

    with pytest.raises(ValueError, match=r"'batch' not found\. Available: \['groups'\]"):
        _run({"split": splitter, "group_by": "batch"}, FORMS["dict"](LABELS))
