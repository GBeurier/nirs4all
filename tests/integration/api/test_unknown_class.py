"""Executable references retain dependency errors; parameter strings stay permissive."""
import sys
from types import ModuleType

import pytest

SPLIT = {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}
MODEL = {"model": {"class": "sklearn.linear_model.Ridge"}}


@pytest.mark.parametrize("name, wrap", [
    ("n4m.roles.SavitskyGolay", lambda name: [{"class": name}, SPLIT, MODEL]),
    ("sklern.preprocessing.StandardScaler", lambda name: [name, SPLIT, MODEL]),
    ("sklearn.model_selection.KFlod", lambda name: [{"class": name, "params": {"n_splits": 3}}, MODEL]),
    ("sklearn.linear_model.Rigde", lambda name: [SPLIT, {"model": {"class": name}}]),
    ("sklearn.linear_model.Rigde", lambda name: [SPLIT, {"branch": [[MODEL], [{"model": {"class": name}}]]}, {"merge": "predictions"}, MODEL]),
])
def test_the_message_names_a_class_that_does_not_exist(tmp_path, name, wrap):
    import numpy as np

    import nirs4all

    x = np.random.default_rng(0).normal(size=(24, 12))
    with pytest.raises(Exception, match=name.rsplit('.', 1)[1]):
        nirs4all.run(wrap(name), (x, x[:, 0]), verbose=0, workspace_path=tmp_path, save_charts=False)
