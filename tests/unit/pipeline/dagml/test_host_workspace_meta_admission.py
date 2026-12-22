"""Verify that measured wrapper admission accounts for every executed model."""

from pathlib import Path

import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from nirs4all.operators.models.meta import CoverageStrategy, MetaModel, StackingConfig
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline, installation


class UnmeasuredRidge(Ridge):
    """Provide an otherwise sklearn-compatible estimator outside the inventory."""


def test_single_branch_admits_the_same_measured_transform_as_its_instance():
    spec = {"class": "sklearn.preprocessing.StandardScaler", "params": {"with_mean": False}}
    concrete = [{"branch": [[StandardScaler(with_mean=False)]]}, Ridge()]
    assert check_host_pipeline([{"branch": [[spec]]}, Ridge()]) == check_host_pipeline(concrete)


@pytest.mark.parametrize("spec", [
    {"class": "unmeasured_module.Example"},
    {"class": "sklearn.preprocessing.StandardScaler", "params": {"copy": "example.factory"}},
    {"class": "sklearn.preprocessing.StandardScaler", "params": {"copy": {"class": "example.factory"}}},
    {"class": "sklearn.linear_model.Ridge"},
    {"class": "sklearn.preprocessing.scale"},
])
def test_single_branch_refuses_unmeasured_or_executable_transform_spec(spec):
    with pytest.raises(ValueError, match="measured branch transformer"):
        check_host_pipeline([{"branch": [[spec]]}, Ridge()])


def test_measured_meta_and_residual_include_their_runtime_sources():
    meta = MetaModel(Ridge(), stacking_config=StackingConfig(coverage_strategy=CoverageStrategy.IMPUTE_ZERO))
    residual = ResidualModel(Ridge(), PLSRegression(n_components=2), gate=False)
    assert check_host_pipeline([Ridge(), meta]) == {"sdk-meta-model"}
    assert check_host_pipeline([residual]) == {"sdk-residual-model"}
    assert check_host_pipeline([{"residual": residual}]) == {"sdk-residual-model"}
    assert check_host_pipeline([{"residual": residual.get_params(deep=False)}]) == {"sdk-residual-model"}

    measured = installation({"sdk-meta-model", "sdk-residual-model"})
    sources = {c["id"]: Path(c["path"]).name for c in measured["components"]}
    assert sources["sdk-meta-model"] == "meta.py"
    assert sources["sdk-composite-run-paths"] == "run_paths.py"
    assert sources["sdk-residual-model"] == "residual.py"
    assert sources["sdk-residual-run"] == "residual_run.py"


@pytest.mark.parametrize("role", ["source", "meta", "base", "learner"])
def test_refuses_unmeasured_estimator_in_each_model_role(role):
    measured, unmeasured = Ridge(), UnmeasuredRidge()
    if role in {"source", "meta"}:
        recipe = [unmeasured, MetaModel(measured)] if role == "source" else [measured, MetaModel(unmeasured)]
    else:
        recipe = [{"residual": {
            "base": unmeasured if role == "base" else measured,
            "learner": unmeasured if role == "learner" else measured,
        }}]
    with pytest.raises(ValueError, match="requires a measured scikit-learn or Methods estimator"):
        check_host_pipeline(recipe)


@pytest.mark.parametrize("key", ["model_params", "train_params", "refit_params", "finetune_params"])
def test_refuses_an_estimator_installed_by_wrapper_controls(key):
    model = MetaModel(Ridge())
    with pytest.raises(ValueError, match="fixed components without nested estimators"):
        check_host_pipeline([{"model": model, key: {"model": Ridge(alpha=2)}}])


def test_wrapper_owns_its_controls_and_refuses_a_custom_selector():
    assert check_host_pipeline([{"model": MetaModel(Ridge()), "model_params": {"model__alpha": 2}}]) == {"sdk-meta-model"}
    with pytest.raises(ValueError, match="fixed components without nested estimators"):
        check_host_pipeline([ResidualModel(Ridge(), Ridge(), train_params={"estimator": Ridge()})])
    with pytest.raises(ValueError, match="custom selector"):
        check_host_pipeline([MetaModel(Ridge(), selector=object())])


def test_native_meta_selector_is_measured_and_refuses_custom_implementations():
    from nirs4all.operators.models.selection import DiversitySelector, ExplicitModelSelector, TopKByMetricSelector

    class CustomSelector(TopKByMetricSelector):
        pass

    for selector in (TopKByMetricSelector(2), ExplicitModelSelector(["Ridge"]), DiversitySelector()):
        providers = check_host_pipeline([Ridge(), MetaModel(Ridge(), selector=selector)])
        assert providers == {"sdk-meta-model", "sdk-meta-selector"}
        sources = {c["id"]: Path(c["path"]).name for c in installation(providers)["components"]}
        assert sources["sdk-meta-selector"] == "selection.py"
    with pytest.raises(ValueError, match="custom selector"):
        check_host_pipeline([MetaModel(Ridge(), selector=CustomSelector(1))])


def test_fit_on_all_checks_the_actual_transform_without_changing_its_scope():
    class UnmeasuredScaler(StandardScaler):
        pass

    preprocessing = {"preprocessing": StandardScaler(), "fit_on_all": True}
    providers = check_host_pipeline([preprocessing, ResidualModel(Ridge(), Ridge())])
    assert providers == {"sdk-fit-on-all", "sdk-residual-model"}
    sources = {c["id"]: Path(c["path"]).name for c in installation(providers)["components"]}
    assert sources["sdk-fit-on-all"] == "dagml_bridge.py"
    assert preprocessing["fit_on_all"] is True
    with pytest.raises(ValueError, match="requires transforms"):
        check_host_pipeline([{**preprocessing, "preprocessing": UnmeasuredScaler()}, Ridge()])
    with pytest.raises(ValueError, match="requires a concrete fit_on_all transform"):
        check_host_pipeline([{**preprocessing, "preprocessing": {"model": Ridge()}}, Ridge()])
    with pytest.raises(NotImplementedError, match="fit_on_all"):
        check_host_pipeline([{**preprocessing, "fit_on_all": False}, Ridge()])
