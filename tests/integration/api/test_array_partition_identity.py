"""Tuple partition selectors must preserve the identity of each original row."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines


@pytest.mark.parametrize("partition", [
    {"train": 14, "test": 6},
    {"train": list(range(14)), "test": [-7, 14, 15]},
    {"train": np.arange(20) < 14, "test": np.arange(20) >= 13},
    {"train": slice(14), "test": slice(13, None)},
    {"train": [*range(14), -20], "test": slice(14, None)},
    {"train": 14, "test": [14, -6]},
])
def test_repeated_input_row_refused_before_cv(tmp_path: Path, partition: dict[str, Any]) -> None:
    x = np.random.default_rng(413).normal(size=(20, 7))
    with pytest.raises(ValueError, match="source row"):
        nirs4all.run([KFold(2), Ridge()], (x, x[:, 0], partition), workspace_path=tmp_path, save_charts=False, verbose=0)


def test_a_partition_that_is_a_word_is_refused_before_any_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(413).normal(size=(20, 7))
    nirs4all.run([KFold(2), Ridge()], (x, x[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0).close()
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    monkeypatch.setattr(Ridge, "fit", lambda *args, **options: pytest.fail("nothing must fit"))
    with pytest.raises(ValueError, match="Invalid partition spec for 'train': bad"):
        nirs4all.run([KFold(2), Ridge()], (x, x[:, 0], {"train": "bad"}), workspace_path=tmp_path, save_charts=False, verbose=0)
    assert {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")} == before


def test_the_targets_of_a_table_are_paired_by_position(tmp_path: Path) -> None:
    """The index of pandas names nothing: a shuffled one does not move the targets."""
    rng = np.random.default_rng(29)
    x, y, index = rng.normal(size=(20, 7)), rng.normal(size=20), rng.permutation(20)
    scores = []
    for form, (spectra, targets) in enumerate([(x, y), (x, pd.Series(y, index=index)), (x, pd.DataFrame({"y": y}, index=index))]):
        with nirs4all.run([KFold(2), Ridge()], (spectra, targets, {"train": 14}), workspace_path=tmp_path / str(form), save_charts=False, verbose=0) as result:
            scores.append((result.best.score(), result.best.score(partition="test")))
    expected = Ridge().fit(x[:14], y[:14]).predict(x[14:]) - y[14:]
    np.testing.assert_allclose(scores[0][1], np.sqrt(np.mean(expected**2)), rtol=1e-9)
    np.testing.assert_allclose(scores[1:], [scores[0]] * 2, rtol=1e-12)


def test_boolean_prefix_uses_only_the_unseen_suffix_for_scoring(tmp_path: Path) -> None:
    rng = np.random.default_rng(413)
    x, y = rng.normal(size=(20, 7)), rng.normal(size=20)
    mask = np.arange(20) < 14
    result = nirs4all.run(
        [StandardScaler(), KFold(2), Ridge(4.0)], (x, y, {"train": mask}),
        workspace_path=tmp_path, save_charts=False, verbose=0,
    )
    assert isinstance(result, nirs4all.Results)
    with result:
        test, = lines(result, partition="test", fold="refit")
        expected = make_pipeline(StandardScaler(), Ridge(4.0)).fit(x[mask], y[mask]).predict(x[~mask])
        np.testing.assert_allclose(np.ravel(test["measured"]), y[~mask])
        np.testing.assert_allclose(np.ravel(test["predicted"]), expected, rtol=0, atol=1e-6)
