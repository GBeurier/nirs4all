"""Recipes and imports of 1.10 name classes that left nirs4all."""

import json
import re
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from n4m import roles
from n4m.model_selection import aom_search
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.operators._removed_names import REPLACEMENTS
from nirs4all.pipeline.config.component_serialization import deserialize_component

TRANSFORMS, MODELS = "nirs4all.operators.transforms.", "nirs4all.operators.models."
SAVGOL = "n4m.roles.SavitzkyGolay(window_length=11, polyorder=3, mode='interp')"
#: The defaults of the two AOM classes in 1.10. n4m has other ones since Methods 1.11.
AOM_BANK_1_10 = [
    "identity", ["detrend_poly", [1]], ["detrend_poly", [2]], ["savgol_smooth", [5, 2]], ["savgol_smooth", [7, 2]], ["savgol_derivative", [7, 2, 1]],
    ["savgol_derivative", [11, 2, 2]], ["norris_williams", [5, 5, 1]], ["finite_difference", [1]],
]
AOM_1_10 = f"n4m.model_selection.aom_search.AOMPLSRegressor(max_components=3, cv=3, operators={AOM_BANK_1_10})"
KFOLD = {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}
RIDGE = {"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": 1.0}}}


def _messages(record: list[warnings.WarningMessage]) -> list[str]:
    return [str(item.message) for item in record if "left nirs4all" in str(item.message)]


@pytest.mark.parametrize("path,params,now,expected", [
    (TRANSFORMS + "StandardNormalVariate", {}, "n4m.roles.SNV()", roles.SNV()),
    (TRANSFORMS + "scalers.StandardNormalVariate", {"ddof": 1, "axis": 1, "copy": False}, "n4m.roles.SNV()", roles.SNV(ddof=1)),
    (TRANSFORMS + "SNV", {}, "n4m.roles.SNV()", roles.SNV()),
    ("nirs4all.operators.methods.MethodsSNV", {"with_std": False}, "n4m.roles.SNV()", roles.SNV(with_std=False)),
    (TRANSFORMS + "nirs.SavitzkyGolay", {}, SAVGOL, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")),
    ("nirs4all.operators.SavitzkyGolay", {"window_length": 7, "deriv": 1}, SAVGOL, roles.SavitzkyGolay(window_length=7, polyorder=3, deriv=1, mode="interp")),
    (TRANSFORMS + "IdentityTransformer", {}, "sklearn.preprocessing.FunctionTransformer()", FunctionTransformer()),
    (MODELS + "AOMPLSRegressor", {"max_components": 4, "operators": None, "scale_x": False}, AOM_1_10, aom_search.AOMPLSRegressor(max_components=4, cv=3, operators=AOM_BANK_1_10)),
    (MODELS + "POPPLSRegressor", {}, AOM_1_10.replace("AOM", "POP"), aom_search.POPPLSRegressor(max_components=3, cv=3, operators=AOM_BANK_1_10)),
])
def test_an_old_class_is_read_as_its_replacement(path: str, params: dict[str, Any], now: str, expected: Any) -> None:
    for blob in ([{"class": path, "params": params}, {"instance": path, "params": params}] + ([] if params else [path, {"class": path}])):
        with pytest.warns(UserWarning, match=re.escape(f"{path} left nirs4all in 1.11. Use {now}.")):
            read = deserialize_component(blob)
        assert type(read) is type(expected)
        assert read.get_params() == expected.get_params()


@pytest.mark.parametrize("blob,message", [
    ({"class": TRANSFORMS + "SNV", "params": {"axis": 0}}, TRANSFORMS + "SNV(axis=0) left nirs4all in 1.11. It has no replacement."),
    ({"function": TRANSFORMS + "savgol"}, f"Use {SAVGOL}."),
    ("nirs4all.operators.methods.MethodsPLS", "Use n4m.roles.PLSRegression(scale_x=True)."),
    (MODELS + "AOMRidgePLS", "Use n4m.roles.AOMRidgePLSSuperblock(ridge_space='scores')."),
    ({"class": MODELS + "sklearn.aom_ridge.AOMRidgeRegressor", "params": {"alpha": 1.0}}, "Use n4m.roles.AOMRidgeSuperblock, or AOMRidgeGlobal"),
    (MODELS + "sklearn.AOMPLSAomlibRegressor", "Use n4m.model_selection.aom_search.AOMPLSRegressor(max_components=n_components"),
    (MODELS + "AOMPLSClassifier", "Use n4m.roles.AOMPLSDA."),
    (MODELS + "AOMRidgeBlender", "Use n4m.roles.AOMRidgeBlender for a fast blend, or for the same errors the stack in the migration guide"),
    (MODELS + "FastAOMPLSRidge", "Use n4m.roles.AOMPLS after a choice between no SNV and SNV"),
    (MODELS + "AOMLocalRidge", MODELS + "AOMLocalRidge left nirs4all in 1.11. It has no replacement."),
    (MODELS + "_aom_nirs.ridge.residual_tabpfn.AOMRidgeResidualTabPFN", "It has no replacement."),
])
def test_an_old_class_without_an_equal_is_refused(blob: Any, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        deserialize_component([{"model": blob}])


@pytest.mark.parametrize("module,names", [
    ("nirs4all.operators", "IdentityTransformer SavitzkyGolay StandardNormalVariate savgol"),
    ("nirs4all.operators.transforms", "IdentityTransformer SNV SavitzkyGolay StandardNormalVariate savgol"),
    ("nirs4all.operators.transforms.nirs", "SavitzkyGolay savgol"),
    ("nirs4all.operators.transforms.scalers", "StandardNormalVariate"),
    ("nirs4all.operators.methods", "MethodsSNV MethodsPLS"),
    ("nirs4all.operators.models.sklearn.aom_ridge", "AOMRidgePLS AOMRidgeBlender"),
    *((module, "AOMPLSRegressor POPPLSRegressor LinearSpectralOperator IdentityOperator SavitzkyGolayOperator DetrendProjectionOperator ComposedOperator "
       "NorrisWilliamsOperator FiniteDifferenceOperator WhittakerOperator default_operator_bank default_bank compact_bank extended_bank bank_by_name "
       "AOMPLSClassifier POPPLSClassifier AOMRidgeRegressor AOMRidgeClassifier AOMRidgeBlender AOMRidgeAutoSelector AOMRidgePLS AOMRidgePLSCV "
       "AOMMultiKernelRidge AOMKernelizer AOMMultiBranchMKL AOMLocalRidge FastAOMPLSRidge FastAOMConfig SingleChainPLSRidge HardAOMChainPLSRidge "
       "SoftAOMChainPLSRidge SparseMultiKernelRidge") for module in ("nirs4all.operators.models", "nirs4all.operators.models.sklearn")),
])
def test_the_import_of_an_old_name_says_what_to_write(module: str, names: str) -> None:
    for name in names.split():
        with pytest.raises(ImportError, match=re.escape(f"{module}.{name} left nirs4all in 1.11. ") + "(Use |It has no replacement)"):
            exec(f"from {module} import {name}", {})  # noqa: S102
    assert not hasattr(import_module(module), "a_name_that_never_existed")


def test_the_replacements_exist_in_n4m() -> None:
    for text in REPLACEMENTS.values():
        owner = aom_search if text.startswith("model_selection.aom_search.") else roles
        for name in re.findall(r"\b[A-Z]\w+", text.partition("(")[0]):
            assert hasattr(owner, name), name


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_a_stored_recipe_of_1_10_gives_the_numbers_of_the_rewritten_recipe(tmp_path: Path, suffix: str) -> None:
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(45, 30)), axis=1)
    y = X[:, 5] - X[:, 20] + rng.normal(size=45) * 0.3
    old = [{"_or_": [TRANSFORMS + "SNV", {"class": TRANSFORMS + "SavitzkyGolay", "params": {"window_length": {"_or_": [7, 11]}}}]}, KFOLD, RIDGE]
    savgol = {"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"window_length": {"_or_": [7, 11]}, "polyorder": 3, "mode": "interp"}}
    now = [{"_or_": ["n4m:preprocessing.scatter.snv", savgol]}, KFOLD, RIDGE]
    path = tmp_path / f"recipe.{suffix}"
    path.write_text(json.dumps({"pipeline": old}) if suffix == "json" else yaml.safe_dump({"pipeline": old}))
    values = []
    for recipe in (str(path), now):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("default")
            result = nirs4all.run(recipe, (X, y), verbose=0, save_charts=False, workspace_path=tmp_path / f"ws{len(values)}")
        assert len(_messages(record)) == (0 if values else 2), _messages(record)  # One for each old name.
        rows = result.predictions.filter_predictions(load_arrays=True)
        values.append([(row["fold_id"], row["partition"], np.asarray(row["y_pred"]).tolist()) for row in rows])
    assert values[0] == values[1]
