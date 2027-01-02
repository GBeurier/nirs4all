"""A recipe of transformations alone: its result is the spectra after the last step."""

import numpy as np
import pytest
from n4m import roles
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

X = np.random.default_rng(0).normal(size=(12, 30)) + 5
STEPS = [roles.SNV(), roles.SavitzkyGolay(window_length=5, polyorder=2)]


def rows(steps, data=X, **options):
    [run] = nirs4all.run(steps, data, verbose=0, save_artifacts=False, **options)
    [block] = run.blocks
    return block


def test_the_spectra_alone_go_through_the_steps():
    expected = X
    for step in STEPS:
        expected = step.fit(expected).transform(expected)
    for data in (X, (X,), {"X": X}, (X, X[:, 0])):
        block = rows(STEPS, data)
        np.testing.assert_allclose(block.values, expected, rtol=0, atol=1e-12)
        assert block.sample_ids == [f"s{row}" for row in range(12)]
        assert block.held_out is None


def test_an_operator_of_scikit_learn_runs_without_targets():
    np.testing.assert_allclose(rows([StandardScaler()]).values, StandardScaler().fit_transform(X), atol=1e-12)


def test_the_steps_learn_from_the_training_rows_only():
    block = rows([StandardScaler()], {"train_x": X[:9], "test_x": X[9:]})
    scaler = StandardScaler().fit(X[:9])
    np.testing.assert_allclose(block.values, scaler.transform(X[:9]), atol=1e-12)
    np.testing.assert_allclose(block.held_out.values, scaler.transform(X[9:]), atol=1e-12)


@pytest.mark.parametrize(
    ("steps", "text"),
    [
        ([KFold(3), Ridge()], "Ridge requires fit input y"),
        ([{"split": {"class": "n4m:splitters.spxy", "params": {"test_size": 0.25}}}, *STEPS], "spxy requires fit input y"),
        ([SelectKBest(f_regression, k=3)], "y"),
        ([{"_or_": STEPS}], "have no score to choose one"),
    ],
)
def test_only_a_step_that_reads_the_targets_needs_them(steps, text):
    with pytest.raises(ValueError, match=text):
        rows(steps)


def test_the_charts_of_the_steps_are_drawn(tmp_path):
    [run] = nirs4all.run([STEPS[0], "chart_2d"], X, verbose=0, workspace_path=tmp_path)
    assert run.blocks[0].values.shape == X.shape
    assert len(list(tmp_path.glob("charts/*/*.png"))) == 1
