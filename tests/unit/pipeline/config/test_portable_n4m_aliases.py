"""The shared n4m recipe names resolve to Methods-backed Python operators."""

import json

import numpy as np
import pytest
from n4m import roles

from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
from nirs4all.pipeline.steps.parser import StepParser

try:
    import n4m  # noqa: F401
    import pls4all  # noqa: F401
except (ImportError, OSError, RuntimeError) as error:
    pytest.skip(f"Methods Python runtime is unavailable: {error}", allow_module_level=True)


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("n4m.KennardStone", "KennardStoneSplitter"),
        ("n4m.SNV", "SNV"),
        ("n4m.SavitzkyGolay", "SavitzkyGolay"),
        ("n4m.LSNV", "LSNV"),
        ("n4m.RNV", "RNV"),
        ("n4m.AreaNormalization", "AreaNormalization"),
        ("n4m.Detrend", "Detrend"),
        ("n4m.MSC", "MSC"),
        ("n4m.EMSC", "EMSC"),
        ("n4m.PLS", "PLSRegression"),
        ("n4m.PLSRegression", "PLSRegression"),
        ("n4m.SparsePLSDA", "SparsePLSDAClassifier"),
        ("n4m.Ridge", "Ridge"),
        ("n4m.RidgePLS", "RidgePLS"),
        ("n4m.RobustPLS", "NativeRobustPLSRegressor"),
        ("n4m.CPPLS", "CPPLSRegression"),
        ("n4m.SparseSIMPLS", "SparseSIMPLS"),
        ("n4m.ECR", "ECRegression"),
        ("n4m.ContinuumRegression", "NativeContinuumRegressionRegressor"),
        ("n4m.MIRPLS", "MIRPLSRegression"),
        ("n4m.FusedSparsePLS", "FusedSparsePLSRegression"),
        ("n4m.BaggingPLS", "BaggingPLSRegression"),
        ("n4m.BoostingPLS", "BoostingPLSRegression"),
        ("n4m.RandomSubspacePLS", "RandomSubspacePLSRegression"),
    ],
)
def test_portable_alias_resolves_with_methods(alias: str, expected: str) -> None:
    operator = StepParser().parse({"class": alias}).operator
    assert type(operator).__name__ == expected
    assert deserialize_component(alias).__class__.__name__ == expected


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("splitters.kennard_stone", "splitters.kennard_stone"),
        ("nirs4all.operators.splitters.KennardStoneSplitter", "splitters.kennard_stone"),
        ("nirs4all.operators.splitters.splitters.KennardStoneSplitter", "splitters.kennard_stone"),
        ("n4m.SPXY", "splitters.spxy"),
        ("splitters.spxy", "splitters.spxy"),
    ],
)
def test_core_splitter_ids_round_trip_as_methods_roles(name: str, method: str) -> None:
    params = {"test_size": 0.3}
    split = deserialize_component({"class": name, "params": params}, strict_imports=True)
    canonical = deserialize_component({"class": "n4m:" + method, "params": params}, strict_imports=True)
    assert type(split) is type(canonical)
    assert split.get_params()["test_size"] == params["test_size"]
    assert serialize_component(split) == serialize_component(canonical)


def test_portable_pls_preserves_native_r_scaling_defaults() -> None:
    default = StepParser().parse({"model": {"class": "n4m.PLS", "params": {"n_components": 3}}}).operator
    override = StepParser().parse(
        {"model": {"class": "n4m.PLS", "params": {"n_components": 3, "scale_y": False}}}
    ).operator
    assert default.solver == "simpls"
    assert default.scale_y is True
    assert override.scale_y is False


def test_affine_recipe_defaults() -> None:
    ridge_pls = StepParser().parse({"model": {"class": "n4m.RidgePLS"}}).operator
    robust = StepParser().parse({"model": {"class": "n4m.RobustPLS"}}).operator
    assert ridge_pls.ridge_lambda == 0.1
    assert ridge_pls.scale_x is True
    assert robust.max_irls_iter == 30
    assert robust.scale_x is False
    multiblock = StepParser().parse({"model": {"class": "n4m.MBPLS", "params": {
        "n_components": 2, "block_sizes": [4, 4, 4]}}}).operator
    assert multiblock.scale_x is False
    assert multiblock.scale_y is False


def test_group_sparse_alias_resolves_with_explicit_groups() -> None:
    operator = StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
        "n_components": 2, "group_assignment": [0, 0, 1, 1]}}}).operator
    assert type(operator).__name__ == "GroupSparsePLS"
    np.testing.assert_array_equal(operator.group_assignment, [0, 0, 1, 1])
    assert operator.keep_groups == 0
    assert operator.mode == "regression"
    assert operator.scale is True
    assert operator.max_iter == 500
    assert operator.tol == 1e-6


def test_group_sparse_string_alias_requires_groups() -> None:
    with pytest.raises(ValueError, match="group_assignment"):
        deserialize_component("n4m.GroupSparsePLS")


@pytest.mark.parametrize(("alias", "method"), [
    ("AomChainScores", "aom_pop.aom_chain_scores"),
    ("LinearRidgeGrid", "aom_pop.linear_ridge_grid"),
    ("ComponentwiseBoosting", "models.ensembles.componentwise_boosting"),
    ("MBPLSStandardizedSIMPLS", "models.multiblock.mb_pls_standardized_simpls"),
    ("KernelRosipalTrejo", "models.pls.kernel_rosipal_trejo"),
    ("AxisUnitConversion", "preprocessing.resampling.axis_unit_conversion"),
    ("CorrelationWeightedSNV", "preprocessing.scatter.correlation_weighted_snv"),
    ("FromKubelkaMunk", "preprocessing.signal_conversion.from_kubelka_munk"),
    ("ReflectanceFromReferences", "preprocessing.signal_conversion.reflectance_from_references"),
    ("SpliceCorrection", "preprocessing.signal_conversion.splice_correction"),
    ("EnplsFs", "selection.enpls_fs"),
    ("IntervalSelect", "selection.interval_select"),
    ("SPA", "selection.spa"),
    ("SwpaPLS", "selection.swpa_pls"),
])
def test_methods_aliases_roundtrip_through_canonical_ids(alias: str, method: str) -> None:
    operator = deserialize_component(f"n4m.{alias}")
    assert serialize_component(operator) == f"n4m:{method}"


def test_vsn_alias_resolves_declared_profile() -> None:
    with pytest.raises(ValueError, match="Ambiguous VSN alias"):
        deserialize_component("n4m.VSN")
    operator = deserialize_component({"class": "n4m.VSN", "params": {"eps": 1e-8}})
    assert serialize_component(operator) == {
        "class": "n4m:preprocessing.scatter.correlation_weighted_snv", "params": {"eps": 1e-8},
    }


def test_continuum_root_stop_resolves_owner_profile() -> None:
    from n4m.estimators.regression import latent
    from n4m.roles import ContinuumRegression

    role = deserialize_component({"class": "n4m.ContinuumRegression", "params": {"alpha": 0.4, "root_stop": "jico"}})
    assert isinstance(role, ContinuumRegression)
    assert role.alpha == 0.4
    assert role.root_stop == "jico"
    affine = deserialize_component({"class": "n4m.ContinuumRegression", "params": {"alpha": 0.4, "root_stop": "roundoff"}})
    assert affine.alpha == 0.4
    assert isinstance(affine, latent.ContinuumRegression)


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize(("groups", "expected"), [
    ([0] * 4 + [1] * 4 + [2] * 4,
     [1.108783208705676, 2.2083403112500473, 0.5477059626992258]),
    ([0, 1, 2] * 4,
     [1.510347550008371, 2.0966962707207273, 0.3054490590053399]),
])
def test_group_sparse_recipe_matches_held_out_reference(
        tmp_path, extension: str, groups: list[int], expected: list[float]) -> None:
    samples = np.arange(1, 22, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 9) + np.cos(samples + bands / 7) + samples * bands / 100
    y = 1.3 + 0.7 * X[:, 1] - 0.4 * X[:, 5]
    X_test = X[[1, 7, 16], :] + 0.031
    recipe = {"pipeline": [{"model": {"class": "n4m.GroupSparsePLS", "params": {
        "n_components": 2, "group_assignment": groups, "keep_groups": 1}}}]}
    path = tmp_path / f"group_sparse.{extension}"
    if extension == "json":
        path.write_text(json.dumps(recipe), encoding="utf-8")
    else:
        path.write_text("pipeline:\n  - model:\n      class: n4m.GroupSparsePLS\n"
                        "      params:\n        n_components: 2\n"
                        f"        group_assignment: {groups}\n"
                        "        keep_groups: 1\n", encoding="utf-8")
    operator = StepParser().parse(PipelineConfigs(str(path)).steps[0][0]).operator
    np.testing.assert_array_equal(operator.group_assignment, groups)
    np.testing.assert_allclose(operator.fit(X, y).predict(X_test),
                               expected, rtol=0, atol=1e-10)


def test_group_sparse_recipe_rejects_feature_width_mismatch() -> None:
    operator = StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
        "n_components": 2, "group_assignment": [0, 0, 1], "keep_groups": 1}}}).operator
    with pytest.raises(ValueError, match="group_assignment|feature"):
        operator.fit(np.ones((6, 4)), np.arange(6, dtype=float))


def test_group_sparse_recipe_rejects_unknown_parameter() -> None:
    with pytest.raises(ValueError, match="Invalid parameters"):
        StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
            "group_assignment": [0, 1], "unknown_native_parameter": 1}}})


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("n4m.Ridge", [1.119585507454503, 2.2247502591042467, 0.8880639379404299]),
        # NumPy on bands divided by their SD: PLS with 2 components on [X; sqrt(0.1) I] and [y - mean(y); 0].
        ("n4m.RidgePLS", [1.2145020937342106, 2.3674551871836544, 0.5515941605754373]),
        # chemometrics::prm(opt="l1m", fairct=4) of R chemometrics 1.4.4, limited to 5 iterations, with an L1 median
        # exact to rounding and each score less its own median (prm_l1m.R of nirs4all-methods, recycled=FALSE).
        ("n4m.RobustPLS", [1.289905544103506, 2.228203596765503, 0.5768445811401308]),
        ("n4m.CPPLS", [0.9908421322688001, 2.2185030364862115, 0.9364520576202219]),
        # The same bands. The sparsity 0.05 keeps all 8, so this is PLS on them: SIMPLS in NumPy.
        ("n4m.SparseSIMPLS", [1.2143693341803283, 2.373428054254558, 0.54873537654919]),
        ("n4m.ECR", [1.1953068770625324, 2.0055006340124004, 0.4704252881332379]),
        ("n4m.ContinuumRegression", [0.9908421322688001, 2.21850303648621, 0.9364520576202217]),
        # NumPy, with a the slopes of each band on y: mean(y) + (x - mean(X)) a / (a'a).
        ("n4m.MIRPLS", [1.1845211240196742, 2.2497917373556984, 0.2612891568719764]),
    ],
)
def test_affine_recipe_held_out_matches_reference(alias: str, expected: list[float]) -> None:
    samples = np.arange(1, 22, dtype=np.float64)[:, None]
    bands = np.arange(1, 9, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 9) + np.cos(samples + bands / 7) + samples * bands / 100
    y = 1.3 + 0.7 * X[:, 1] - 0.4 * X[:, 5]
    X_test = X[[1, 7, 16], :] + 0.031
    params = {} if alias == "n4m.Ridge" else {"n_components": 2}
    if alias == "n4m.RobustPLS":  # Later iterations multiply the rounding errors on these data: 1e-7 after 30.
        params["max_irls_iter"] = 5
    operator = StepParser().parse({"model": {"class": alias, "params": params}}).operator
    np.testing.assert_allclose(operator.fit(X, y).predict(X_test), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize(("alias", "params", "expected"), [
    ("n4m.FusedSparsePLS", {"l1_lambda": 0.05, "fusion_lambda": 0.05},
     [1.3369905146534617, 1.937675399275657, 0.7538427622119368]),
    ("n4m.BaggingPLS", {"n_estimators": 7, "seed": 13},
     [1.2961289972005698, 1.7973259318586303, 0.8363106132391349]),
    ("n4m.BoostingPLS", {"n_estimators": 7, "learning_rate": 0.3},
     [1.190830194241934, 2.206788158315018, 0.9303362422665358]),
    ("n4m.RandomSubspacePLS", {"n_estimators": 7,
                               "features_per_subspace": 5, "seed": 13},
     [1.345151428323905, 1.974056875914504, 0.90781371099851]),
])
def test_extra_affine_recipe_matches_held_out_reference(
        tmp_path, extension: str, alias: str,
        params: dict, expected: list[float]) -> None:
    samples = np.arange(1, 22, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 9) + np.cos(samples + bands / 7) + samples * bands / 100
    y = 1.3 + 0.7 * X[:, 1] - 0.4 * X[:, 5]
    X_test = X[[1, 7, 16], :] + 0.031
    recipe = {"pipeline": [{"model": {"class": alias,
                                      "params": {"n_components": 2, **params}}}]}
    path = tmp_path / f"extra_affine.{extension}"
    if extension == "json":
        path.write_text(json.dumps(recipe), encoding="utf-8")
    else:
        lines = ["pipeline:", "  - model:", f"      class: {alias}", "      params:",
                 "        n_components: 2"]
        lines.extend(f"        {key}: {value}" for key, value in params.items())
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = PipelineConfigs(str(path))
    operator = StepParser().parse(config.steps[0][0]).operator
    np.testing.assert_allclose(operator.fit(X, y).predict(X_test),
                               expected, rtol=0, atol=1e-10)


def test_extra_affine_recipe_rejects_unknown_parameter() -> None:
    with pytest.raises((TypeError, ValueError)):
        StepParser().parse({"model": {"class": "n4m.BaggingPLS",
                                       "params": {"unknown_native_parameter": 1}}})


@pytest.mark.parametrize("bad", [
    {},
    {"group_assignment": []},
    {"group_assignment": [0]},
    {"group_assignment": [0, -1]},
    {"group_assignment": [0, 2**31]},
    {"group_assignment": [0, 1.0]},
    {"group_assignment": [0, True]},
    {"group_assignment": "0,1"},
])
def test_group_sparse_recipe_rejects_invalid_groups(bad: dict) -> None:
    with pytest.raises(ValueError, match="group_assignment"):
        StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": bad}})


@pytest.mark.parametrize("bad", [-1, 1.0, 2**31, True, "1", []])
def test_group_sparse_owner_validates_keep_groups_at_fit(bad: object) -> None:
    model = StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
        "group_assignment": [0, 0, 1, 1], "keep_groups": bad}}}).operator
    with pytest.raises(ValueError, match="keep_groups"):
        model.fit(np.ones((8, 4)), np.arange(8.))


def test_group_sparse_owner_validates_mode_at_fit() -> None:
    model = StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
        "group_assignment": [0, 0, 1, 1], "mode": "other"}}}).operator
    with pytest.raises(ValueError, match="mode"):
        model.fit(np.ones((8, 4)), np.arange(8.))


@pytest.mark.parametrize("bad", [0, -1, 2**31, 2.0, True])
def test_group_sparse_recipe_rejects_invalid_components(bad: object) -> None:
    with pytest.raises(ValueError, match="n_components"):
        StepParser().parse({"model": {"class": "n4m.GroupSparsePLS", "params": {
            "n_components": bad, "group_assignment": [0, 1]}}})


@pytest.mark.parametrize("alias,params", [
    ("n4m.BaggingPLS", {"seed": 2**31}),
    ("n4m.RandomSubspacePLS", {"seed": 2**31}),
    ("n4m.BoostingPLS", {"learning_rate": 1.2}),
])
def test_extra_affine_recipe_rejects_out_of_shared_range(alias: str, params: dict) -> None:
    with pytest.raises(ValueError, match="seed|learning_rate"):
        StepParser().parse({"model": {"class": alias, "params": params}})


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize("multi_target", [False, True])
def test_npls_recipe_matches_held_out_reference(tmp_path, extension: str,
                                                multi_target: bool) -> None:
    samples = np.arange(1, 22, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 9) + np.cos(samples + bands / 7) + samples * bands / 100
    y = 1.3 + 0.7 * X[:, 1] - 0.4 * X[:, 5]
    y2 = 0.3 - 0.2 * X[:, 3] + 0.5 * X[:, 9]
    target = np.column_stack((y, y2)) if multi_target else y
    X_test = X[[1, 7, 16], :] + 0.031
    recipe = {"pipeline": [{"model": {"class": "n4m.NPLS", "params": {
        "n_components": 2, "mode_j": 3, "mode_k": 4}}}]}
    path = tmp_path / f"npls.{extension}"
    if extension == "json":
        path.write_text(json.dumps(recipe), encoding="utf-8")
    else:
        path.write_text("pipeline:\n  - model:\n      class: n4m.NPLS\n"
                        "      params:\n        n_components: 2\n        mode_j: 3\n"
                        "        mode_k: 4\n", encoding="utf-8")
    config = PipelineConfigs(str(path))
    operator = StepParser().parse(config.steps[0][0]).operator
    expected = ([[1.227494361274836, 0.28947162342351856],
                 [2.011143151863897, 0.27063676284030275],
                 [0.512734270581714, 1.1780398335612299]] if multi_target else
                [1.2426732097429567, 1.9393123710360909, 0.5941411189501])
    np.testing.assert_allclose(operator.fit(X, target).predict(X_test),
                               expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("extension", ["json", "yaml"])
def test_mbpls_recipe_matches_held_out_reference(tmp_path, extension: str) -> None:
    samples = np.arange(1, 22, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 9) + np.cos(samples + bands / 7) + samples * bands / 100
    y = 1.3 + 0.7 * X[:, 1] - 0.4 * X[:, 5]
    X_test = X[[1, 7, 16], :] + 0.031
    recipe = {"pipeline": [{"model": {"class": "n4m.MBPLS", "params": {
        "n_components": 2, "block_sizes": [4, 4, 4]}}}]}
    path = tmp_path / f"mbpls.{extension}"
    if extension == "json":
        path.write_text(json.dumps(recipe), encoding="utf-8")
    else:
        path.write_text("pipeline:\n  - model:\n      class: n4m.MBPLS\n"
                        "      params:\n        n_components: 2\n"
                        "        block_sizes: [4, 4, 4]\n", encoding="utf-8")
    operator = StepParser().parse(PipelineConfigs(str(path)).steps[0][0]).operator
    np.testing.assert_allclose(operator.fit(X, y).predict(X_test),
                               [1.3180900068662504, 2.0320860158822653,
                                0.7167127107358864], rtol=0, atol=1e-10)


@pytest.mark.parametrize("params", [
    {"n_components": 2, "mode_j": 3},
    {"n_components": 2, "mode_j": 3, "mode_k": 0},
    {"n_components": 2, "mode_j": 3.0, "mode_k": 4},
    {"n_components": 2, "mode_j": True, "mode_k": 4},
    {"n_components": 2, "mode_j": 3, "mode_k": 2**31},
])
def test_npls_recipe_requires_bounded_integer_modes(params: dict) -> None:
    with pytest.raises(ValueError, match="mode_j|mode_k"):
        StepParser().parse({"model": {"class": "n4m.NPLS", "params": params}})


def test_portable_json_envelope_reaches_executable_steps() -> None:
    config = PipelineConfigs(
        {"pipeline": [
            {"class": "n4m.LSNV", "params": {"window": 5}},
            {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
        ]}
    )
    parsed = [StepParser().parse(step).operator for step in config.steps[0]]
    assert type(parsed[0]).__name__ == "LSNV"
    assert type(parsed[1]).__name__ == "PLSRegression"
    assert parsed[1].scale_y is True


def test_unknown_portable_model_still_fails_strictly() -> None:
    with pytest.raises(ValueError, match="Could not deserialize component"):
        StepParser().parse({"model": {"class": "n4m.UnknownPortableModel"}})


@pytest.mark.parametrize("params, missing", [(None, "window_length, polyorder, mode"), ({"window_length": 7}, "polyorder, mode"), ({"window_length": 7, "polyorder": 2}, "mode")])
def test_an_incomplete_savitzky_golay_id_warns(params, missing):
    """The class that left nirs4all had other defaults than n4m."""
    name = "n4m:preprocessing.derivatives.savitzky_golay"
    with pytest.warns(UserWarning, match=f"has no {missing}: the defaults of n4m"):
        role = deserialize_component(name if params is None else {"class": name, "params": params})
    assert role.get_params() == roles.SavitzkyGolay(**(params or {})).get_params()


@pytest.mark.parametrize("role", [roles.SavitzkyGolay(), roles.SavitzkyGolay(window_length=11, mode="interp")])
def test_a_serialized_savitzky_golay_names_its_three_values(role, recwarn):
    recipe = serialize_component(role)
    assert {"window_length", "polyorder", "mode"} <= recipe["params"].keys()
    assert deserialize_component(recipe).get_params() == role.get_params()
    assert not recwarn.list
