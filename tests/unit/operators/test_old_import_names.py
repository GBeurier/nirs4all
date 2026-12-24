"""Imports of 1.10 that still work in 1.11, with a warning."""

import pickle
import re
import warnings
import zipfile
from typing import Any

import numpy as np
import pytest
from joblib import Parallel, delayed
from n4m import roles
from n4m.model_selection import aom_search
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.operators import _removed_names
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component

TRANSFORMS, MODELS = "nirs4all.operators.transforms", "nirs4all.operators.models"
SNV, SavitzkyGolay, AOMPLSRegressor = (getattr(_removed_names, name) for name in ("SNV", "SavitzkyGolay", "AOMPLSRegressor"))
SAVGOL = {"window_length": 11, "polyorder": 3, "mode": "interp"}
AOM = {"max_components": 3, "cv": 3, "operators": _removed_names._AOM_BANK}
RNG = np.random.default_rng(0)
X = np.cumsum(RNG.normal(size=(45, 30)), axis=1)
Y = X[:, 5] - X[:, 20] + RNG.normal(size=45) * 0.3


@pytest.mark.parametrize("module,name,now", [
    ("nirs4all.operators", "StandardNormalVariate", "n4m.roles.SNV()"),
    (TRANSFORMS, "SNV", "n4m.roles.SNV()"),
    (TRANSFORMS + ".scalers", "StandardNormalVariate", "n4m.roles.SNV()"),
    ("nirs4all.operators.methods", "MethodsSNV", "n4m.roles.SNV()"),
    (TRANSFORMS + ".nirs", "SavitzkyGolay", "n4m.roles.SavitzkyGolay(window_length=11, polyorder=3, mode='interp')"),
    (TRANSFORMS, "IdentityTransformer", "sklearn.preprocessing.FunctionTransformer()"),
    (MODELS, "AOMPLSRegressor", "n4m.model_selection.aom_search.AOMPLSRegressor(max_components=3, cv=3, "),
    (MODELS + ".sklearn.pop_pls", "POPPLSRegressor", "n4m.model_selection.aom_search.POPPLSRegressor(max_components=3, cv=3, "),
])
def test_an_import_warns_once_and_names_the_line_of_the_user(module: str, name: str, now: str) -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        exec(compile(f"\n\nfrom {module} import {name}\n{name}()", "script.py", "exec"), found := {})  # noqa: S102
    assert [(item.category, item.filename, item.lineno) for item in record] == [(FutureWarning, "script.py", 3)]
    text = str(record[0].message)
    assert text.startswith(f"{module}.{name} left nirs4all in 1.11. Use {now}") and text.endswith("This name will stop in 1.12.")
    assert ("Keep the arguments that you wrote" in text) == ("(" in now and not now.endswith("()"))
    assert isinstance(found[name](), found[name])


@pytest.mark.parametrize("name,args,params,expected", [
    ("StandardNormalVariate", (1, True, False, 1), {"copy": False}, roles.SNV(with_std=False, ddof=1)),
    ("MethodsSNV", (True, False), {}, roles.SNV(with_std=False)),
    ("SavitzkyGolay", (), {}, roles.SavitzkyGolay(**SAVGOL)),
    ("SavitzkyGolay", (15, 2, 1), {"delta": 2.0}, roles.SavitzkyGolay(window_length=15, polyorder=2, deriv=1, delta=2.0, mode="interp")),
    ("IdentityTransformer", (np.log1p,), {}, FunctionTransformer(np.log1p)),
    ("AOMPLSRegressor", (), {"max_components": 5, "operators": None, "scale_x": True}, aom_search.AOMPLSRegressor(**{**AOM, "max_components": 5})),
    ("POPPLSRegressor", (), {}, aom_search.POPPLSRegressor(**AOM)),
])
def test_an_instance_is_the_one_of_n4m_with_the_values_of_1_10(name: str, args: tuple[Any, ...], params: dict[str, Any], expected: Any) -> None:
    given = getattr(_removed_names, name)(*args, **params)
    assert type(given) is type(expected) and given.get_params() == expected.get_params()
    assert serialize_component(given) == serialize_component(expected)
    assert clone(given).get_params() == expected.get_params()


def test_an_instance_works_outside_a_pipeline_and_a_class_in_other_processes() -> None:
    np.testing.assert_array_equal(SavitzkyGolay(7).set_params(deriv=1).fit(X).transform(X), roles.SavitzkyGolay(window_length=7, polyorder=3, deriv=1, mode="interp").fit_transform(X))
    assert pickle.loads(pickle.dumps(SNV)) is SNV
    for result in Parallel(n_jobs=2)(delayed(_fit_transform)(SNV) for _ in range(2)):
        np.testing.assert_array_equal(result, roles.SNV().fit_transform(X))


def _fit_transform(operator: type) -> Any:
    return operator().fit_transform(X)


def test_what_n4m_does_not_have_is_refused() -> None:
    with pytest.raises(ValueError, match=re.escape("SNV(axis=0) left nirs4all in 1.11. It has no replacement.")):
        SNV(0)
    with pytest.raises(TypeError, match="window"):
        SavitzkyGolay(window=5)
    with pytest.raises(TypeError, match="Mine cannot inherit from SNV. .* Use n4m.roles.SNV()"):
        type("Mine", (SNV,), {})


@pytest.mark.parametrize("old,now", [
    ([SNV, Ridge()], [roles.SNV(), Ridge()]),
    ([{"_or_": [None, SNV, SavitzkyGolay]}, Ridge()], [{"_or_": [None, roles.SNV(), roles.SavitzkyGolay(**SAVGOL)]}, Ridge()]),
    ([{"feature_augmentation": [SNV, SavitzkyGolay(15, 2)]}, Ridge()], [{"feature_augmentation": [roles.SNV(), roles.SavitzkyGolay(window_length=15, polyorder=2, mode="interp")]}, Ridge()]),
    ([{"class": SavitzkyGolay, "params": {"window_length": {"_or_": [7, 15]}}}, Ridge()],
     [{"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {**SAVGOL, "window_length": {"_or_": [7, 15]}}}, Ridge()]),
    ([{"model": AOMPLSRegressor, "model_params": {"max_components": 4}}], [aom_search.AOMPLSRegressor(**{**AOM, "max_components": 4})]),
    ([{"_range_": [2, 4], "param": "max_components", "model": AOMPLSRegressor}], [{"_range_": [2, 4], "param": "max_components", "model": aom_search.AOMPLSRegressor(**AOM)}]),
])
def test_a_class_in_a_recipe_gives_the_numbers_of_n4m(old: list[Any], now: list[Any]) -> None:
    values = []
    for recipe in ([KFold(3), *old], [KFold(3), *now]):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = nirs4all.run(recipe, (X, Y), verbose=0, save_charts=False, save_artifacts=False)
        assert not [item for item in record if "left nirs4all" in str(item.message)]
        rows = result.predictions.filter_predictions(load_arrays=True)
        values.append(sorted((row["model_name"], str(row["fold_id"]), row["partition"], np.asarray(row["y_pred"]).tolist()) for row in rows))
    assert values[0] == values[1]


@pytest.mark.parametrize("old,now", [
    ({"y_processing": SNV}, {"y_processing": roles.SNV()}),
    ({"class": SNV}, {"class": "n4m:preprocessing.scatter.snv", "params": {}}),
    ({"model": AOMPLSRegressor, "model_params": {"max_components": 4}}, {"model": {"class": aom_search.AOMPLSRegressor, "params": {**AOM, "max_components": 4}}}),
])
def test_pipeline_configs_name_the_method_of_n4m(old: Any, now: Any) -> None:
    assert PipelineConfigs([old]).steps == PipelineConfigs([now]).steps


def test_a_recipe_without_an_old_class_stays_the_same_object() -> None:
    recipe = [KFold(3), {"_or_": [roles.SNV(), Ridge]}, {"model": Ridge, "model_params": {"alpha": 2}}, (1, 2)]
    assert _removed_names.use_n4m(recipe) is recipe


def test_a_recipe_text_with_an_old_name_warns_as_before() -> None:
    path = TRANSFORMS + ".SNV"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert serialize_component([path]) == [path]
    with pytest.warns(UserWarning, match=re.escape(path + " left nirs4all in 1.11. Use n4m.roles.SNV(). This recipe is read")):
        deserialize_component([path])


def test_an_archive_and_a_workspace_name_the_method_of_n4m(tmp_path: Any) -> None:
    result = nirs4all.run([SNV, SavitzkyGolay(7), KFold(3), {"model": AOMPLSRegressor}], (X, Y), verbose=0, save_charts=False, workspace_path=tmp_path / "ws")
    result.export(tmp_path / "model.n4a")
    with zipfile.ZipFile(tmp_path / "model.n4a") as archive:
        content = b"".join(archive.read(name) for name in archive.namelist())
    assert b"SNV" in content or b"scatter.snv" in content
    for data in (content, *(path.read_bytes() for path in (tmp_path / "ws").rglob("*") if path.is_file())):
        assert b"_removed_names" not in data and b"nirs4all.operators.transforms" not in data
    final = result.predictions.filter_predictions(load_arrays=True, partition="train", fold_id="final")[0]
    np.testing.assert_allclose(nirs4all.predict(tmp_path / "model.n4a", X).y_pred.ravel(), np.asarray(final["y_pred"]).ravel())
