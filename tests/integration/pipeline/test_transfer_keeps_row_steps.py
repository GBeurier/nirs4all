"""A retraining fits the model on the rows that the recipe would give it: same filters, same augmentation."""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml import native_results


class Shift(TransformerMixin, BaseEstimator):
    """A synthetic row is its origin plus 0.5, so the expected training rows are known."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X) + 0.5


def _data(seed: int, rows: int, outlier: int):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 6)).astype(np.float32)
    y = X @ np.arange(6.0) + rng.normal(size=rows)
    y[outlier] += 400
    return X, y


OLD, NEW = _data(1, 36, 5), _data(2, 27, 8)
EXCLUDE = {"exclude": roles.YOutlierFilter(method="iqr")}
AUGMENT = {"sample_augmentation": {"transformers": [Shift()], "count": 1}}
_low, _high = np.quantile(NEW[1], [0.25, 0.75])
KEPT = (NEW[1] >= _low - 1.5 * (_high - _low)) & (NEW[1] <= _high + 1.5 * (_high - _low))


@pytest.mark.parametrize("mode", ["transfer", "full"])
@pytest.mark.parametrize("source", ["archive", "prediction"])
@pytest.mark.parametrize("steps", [[EXCLUDE], [AUGMENT], [EXCLUDE, AUGMENT]], ids=["exclude", "augmentation", "both"])
@pytest.mark.parametrize("models", [Ridge(), {"_or_": [Ridge(1.0), Ridge(2.0)]}], ids=["one-model", "choice"])
def test_the_model_learns_from_the_rows_of_the_recipe(tmp_path, monkeypatch, steps, source, models, mode):
    monkeypatch.chdir(tmp_path)
    with nirs4all.run([*steps, StandardScaler(), KFold(3), {"model": models}], OLD, verbose=0, save_charts=False) as original:
        origin = original.export(tmp_path / "source.n4a")
        trust = {} if source == "archive" else {"trust_host_state": True}
        with nirs4all.retrain(origin if source == "archive" else original.best, NEW, mode=mode, verbose=0, save_charts=False, **trust) as result:
            fitted = result._dagml_refit_artifacts[0]["estimator"]
            alpha = next(value for name, value in fitted.get_params(deep=True).items() if name.rpartition("__")[2] == "alpha")
            predicted = np.ravel(nirs4all.predict(result.export(tmp_path / "new.n4a"), NEW[0], verbose=0).y_pred)

    # In transfer mode the scaler keeps the state of the original rows. The filter is fitted on the new targets.
    first = np.ones(len(OLD[1]), dtype=bool)
    if EXCLUDE in steps:
        low, high = np.quantile(OLD[1], [0.25, 0.75])
        first = (OLD[1] >= low - 1.5 * (high - low)) & (OLD[1] <= high + 1.5 * (high - low))
    rows = OLD[0][first]
    if AUGMENT in steps:
        rows = np.concatenate([rows, rows + 0.5])
    scaler = StandardScaler().fit(rows)
    kept = KEPT if EXCLUDE in steps else np.ones(len(KEPT), dtype=bool)
    assert not KEPT[8]
    x, y = NEW[0][kept], NEW[1][kept]
    if AUGMENT in steps:
        x, y = np.concatenate([x, x + 0.5]), np.concatenate([y, y])
    if mode == "full":
        scaler = StandardScaler().fit(x)
    expected = Ridge(alpha).fit(scaler.transform(x), y).predict(scaler.transform(NEW[0]))
    np.testing.assert_allclose(predicted, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("step", [{"exclude": roles.XOutlierFilter(method="mahalanobis")}, AUGMENT], ids=["exclude", "augmentation"])
def test_a_row_step_on_transformed_spectra_is_refused(tmp_path, step):
    with nirs4all.run([StandardScaler(), step, KFold(3), {"model": Ridge()}], OLD, verbose=0, save_charts=False, workspace_path=tmp_path / "w") as original:
        origin = original.export(tmp_path / "source.n4a")
        with pytest.raises(Exception, match="mode='full'.*StandardScaler.*retrain from the .n4a file"):
            nirs4all.retrain(original.best, NEW, mode="full", verbose=0, save_charts=False, trust_host_state=True)
    with pytest.raises(Exception, match="mode='transfer'.*StandardScaler"):
        nirs4all.retrain(origin, NEW, mode="transfer", verbose=0, save_charts=False)


def _weighted_run():
    data = {"X": OLD[0], "y": OLD[1], "metadata": {"w": np.arange(1.0, len(OLD[1]) + 1)}}
    model = {"model": roles.WeightedPLS(n_components=2), "fit_inputs": {"sample_weight": "w"}}
    return nirs4all.run([KFold(3), roles.MSC(), model], data, verbose=0, save_charts=False)


def test_a_retrain_that_would_forget_the_weight_column_is_refused(tmp_path, monkeypatch):
    """The captured model does not hold the declaration. The recipe of an archive does."""
    monkeypatch.chdir(tmp_path)
    weights = np.random.default_rng(3).permutation(len(NEW[1])) + 1.0
    new = {"X": NEW[0], "y": NEW[1], "metadata": {"w": weights}}
    with _weighted_run() as original:
        archive = original.export(tmp_path / "source.n4a")
        for origin, mode in ((original.best, "full"), (original.best, "transfer"), (archive, "transfer")):
            with pytest.raises(Exception, match=f"mode='{mode}' would train without the `fit_inputs` of the recipe"):
                nirs4all.retrain(origin, new, mode=mode, verbose=0, save_charts=False)
        nirs4all.retrain(archive, new, mode="transfer", new_model=Ridge(), verbose=0, save_charts=False).close()
    with nirs4all.retrain(archive, new, mode="full", verbose=0, save_charts=False) as result:
        predicted = np.ravel(nirs4all.predict(result.export(tmp_path / "again.n4a"), NEW[0], verbose=0).y_pred)
    x = roles.MSC().fit(NEW[0]).transform(NEW[0])
    np.testing.assert_allclose(predicted, np.ravel(roles.WeightedPLS(n_components=2).fit(x, NEW[1], sample_weight=weights).predict(x)), atol=1e-3)


def test_a_transfer_from_an_archive_without_the_record_says_that_all_weights_are_1(tmp_path, monkeypatch):
    """SDK 1.10.0 wrote the declaration in the recipe only."""
    monkeypatch.chdir(tmp_path)
    write = native_results._manifest_header
    monkeypatch.setattr(native_results, "_manifest_header", lambda *args, **kwargs: {key: value for key, value in write(*args, **kwargs).items() if key != "training_fit_inputs"})
    with _weighted_run() as original:
        archive = original.export(tmp_path / "source.n4a")
    with pytest.warns(UserWarning, match="new training uses sample weights 1"):
        nirs4all.retrain(archive, {"X": NEW[0], "y": NEW[1]}, mode="transfer", verbose=0, save_charts=False).close()
