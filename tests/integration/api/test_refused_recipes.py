"""A run refuses a wrong step before the first fit and names the mistake."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

import nirs4all

PLS = "sklearn.cross_decomposition.PLSRegression"
CLASS = '"{}".* is not a Methods operator'
PARAMETER = "unexpected keyword argument 'n_componentz'"


@pytest.mark.parametrize("step, message", [
    ({"_comment": "text"}, "Unknown step keyword"),
    ({"name": "scaling"}, "Unknown step keyword"),
    (PLS + "X", CLASS.format(PLS + "X")),
    ({"class": PLS + "X"}, CLASS.format(PLS + "X")),
    ({"model": {"class": PLS + "X", "params": {"n_components": {"_or_": [1, 2]}}}}, CLASS.format(PLS + "X")),
    ("SNV", CLASS.format("SNV")),
    ({"class": "SNV"}, CLASS.format("SNV")),
    ({"y_processing": "SNV"}, CLASS.format("SNV")),
    ({"class": PLS, "params": {"n_componentz": 3}}, PARAMETER),
    ({"model": {"class": PLS, "params": {"n_componentz": {"_range_": [1, 3]}}}}, PARAMETER),
    ({"model": {"class": PLS}, "n_componentz": 3}, PARAMETER),
    ({"model": {"class": PLS}, "_range_": [1, 3], "param": "n_componentz"}, PARAMETER),
])
def test_a_wrong_step_is_refused_before_any_fit(monkeypatch, step, message):
    monkeypatch.setattr(PLSRegression, "fit", lambda *_: pytest.fail("a model was trained"))
    x = np.random.default_rng(0).normal(size=(12, 4))
    recipe = [{"split": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}, step, {"model": PLS}]
    with pytest.raises(Exception, match=message):
        nirs4all.run(recipe, (x, x.sum(axis=1)), save_artifacts=False, save_charts=False, verbose=0)


@pytest.mark.parametrize("step, options, name", [
    ({"preprocessing": "sklearn.preprocessing.StandardScaler", "fit_on_all": True}, {}, "fit_on_all"),
    ({"exclude": {"class": "n4m:filters.y_outlier"}, "keep_in_oof": True}, {}, "keep_in_oof"),
    ({"model": PLS, "finetune_params": {"approach": "individual", "model_params": {"n_components": [1, 2]}}}, {}, "approach"),
    ("sklearn.preprocessing.StandardScaler", {"gpu_devices": [0]}, "gpu_devices"),
])
def test_an_option_that_is_gone_is_refused_by_its_name(step, options, name):
    x = np.random.default_rng(0).normal(size=(12, 4))
    recipe = [{"split": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}, step, *([] if "model" in step else [{"model": PLS}])]
    with pytest.raises((TypeError, ValueError), match=name):
        nirs4all.run(recipe, (x, x.sum(axis=1)), save_artifacts=False, verbose=0, **options)
