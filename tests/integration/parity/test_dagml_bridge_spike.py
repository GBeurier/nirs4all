"""dag-ml bridge spike: the nirs4all gate-zero pipeline lowers to a dag-ml graph.

Compile-only proof of the nirs4all → dag-ml DSL frontend (migration gap #1). The
whole module is skipped when dag-ml is not importable (a core dependency since the
ADR-17 cutover — only a broken/partial install would lack it), so it degrades to a
skip rather than erroring. Execution via host controllers is a later phase; here we
only assert the DSL lowers to a valid graph.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomTreesEmbedding, StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsTransformer, RadiusNeighborsTransformer

from nirs4all.pipeline.dagml.operator_routing import route_operator
from nirs4all.pipeline.dagml_bridge import (
    build_dagml_plan,
    compile_with_dagml,
    controller_manifests,
    pipeline_to_dsl,
)

from ._registry import get

pytestmark = [pytest.mark.parity]

pytest.importorskip("dag_ml", reason="dag-ml not importable (core dependency; broken install?)")


def test_vertical_slice_compiles_to_dagml_graph() -> None:
    """baseline_vertical_slice lowers to transform + y_transform + model nodes."""
    case = get("baseline_vertical_slice")
    artifact = compile_with_dagml(case.pipeline, dsl_id=case.name)

    graph = artifact.graph.to_dict()
    kinds = [node["kind"] for node in graph["nodes"]]
    assert "transform" in kinds, kinds
    assert "y_transform" in kinds, kinds
    assert "model" in kinds, kinds
    # The ShuffleSplit splitter is consumed into the campaign plan (a controller
    # call producing a FoldSet), never a graph node — dag-ml's invariant.
    assert "split" not in kinds and "splitter" not in kinds, kinds
    assert artifact.campaign_template is not None


def test_dsl_shape_for_vertical_slice() -> None:
    """The serialized DSL has the expected compat step objects (no dag-ml needed)."""
    case = get("baseline_vertical_slice")
    dsl = pipeline_to_dsl(case.pipeline, dsl_id=case.name)
    steps = dsl["pipeline"]
    assert dsl["id"] == case.name
    assert any("class" in s and "model" not in s and "y_processing" not in s for s in steps)
    assert any("y_processing" in s for s in steps)
    # The model is serialized by fully-qualified class name (like transforms), so any sklearn-style
    # estimator resolves by import rather than a hardcoded short-name table.
    assert any(isinstance(s.get("model"), str) and s["model"].endswith("PLSRegression") for s in steps)


def test_model_finetune_metadata_is_preserved_for_native_callback() -> None:
    """Model finetune/train controls ride as host metadata, not estimator params."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import ShuffleSplit

    dsl = pipeline_to_dsl(
        [
            ShuffleSplit(n_splits=3, random_state=42),
            {
                "model": RandomForestRegressor(random_state=42),
                "finetune_params": {
                    "approach": "single",
                    "sampler": "tpe",
                    "seed": 42,
                    "model_params": {"n_estimators": ("int", 10, 40)},
                },
                "train_params": {"verbose": 0},
            },
        ]
    )
    model_step = next(step for step in dsl["pipeline"] if "model" in step)
    assert "finetune_params" not in model_step["params"]
    assert "train_params" not in model_step["params"]
    assert model_step["metadata"]["nirs4all_finetune_params"]["model_params"]["n_estimators"] == ["int", 10, 40]
    assert model_step["metadata"]["nirs4all_finetune_model_param_order"] == ["n_estimators"]
    assert model_step["metadata"]["nirs4all_train_params"] == {"verbose": 0}


def test_unsupported_step_is_flagged() -> None:
    """Constructs the spike does not cover fail loudly, naming the keyword."""
    with pytest.raises(NotImplementedError):
        pipeline_to_dsl([{"branch": ["a", "b"]}])


def test_vertical_slice_controller_manifests_validate() -> None:
    """The node-kind manifests validate individually and as a list."""
    import dag_ml

    manifests = controller_manifests()
    # Two model-kind manifests cover the generic base-model catch-all and the
    # stacking meta-model. The latter binds via metadata.controller_id and
    # consumes OOF predictions. The other node kinds each have one controller.
    assert {(m["controller_id"], m["operator_kind"]) for m in manifests} == {
        ("controller:nirs4all.merge_concat", "prediction_join"),
        ("controller:nirs4all.prediction_feature_join", "prediction_join"),
        ("controller:nirs4all.feature_join", "feature_join"),
        ("controller:nirs4all.meta_model", "model"),
        ("controller:nirs4all.model", "model"),
        ("controller:nirs4all.residual_learner", "model"),
        ("controller:nirs4all.transform", "transform"),
        ("controller:nirs4all.y_transform", "y_transform"),
    }
    for manifest in manifests:
        dag_ml.ControllerManifest(manifest)  # raises on an invalid manifest
    dag_ml.ControllerManifests(manifests)  # raises on an invalid list / duplicate controller_id
    # A prediction/artifact output port forces the matching emits_* capability (both model controllers).
    for model in (m for m in manifests if m["operator_kind"] == "model"):
        assert {"emits_predictions", "emits_artifacts"} <= set(model["capabilities"])
    # The meta-model controller declares it consumes OOF (so the base→meta requires_oof edge is permitted).
    meta = next(m for m in manifests if m["controller_id"] == "controller:nirs4all.meta_model")
    assert "consumes_oof_predictions" in meta["capabilities"]
    base = next(m for m in manifests if m["controller_id"] == "controller:nirs4all.model")
    assert {port["name"] for port in base["input_ports"]} == {"x", "y"}
    model_port = base["data_requirements"]["ports"][0]
    assert model_port["multi_source"] is True
    assert "tabular_numeric" in model_port["accepted_representations"]
    assert "feature_block_set" in model_port["accepted_representations"]
    assert "table" in model_port["accepted_types"]
    assert "multi_block" in model_port["accepted_types"]
    assert base["data_requirements"]["default_fusion"]["mode"] == "concatenate_features"


def test_vertical_slice_builds_execution_plan() -> None:
    """baseline_vertical_slice lowers → compiles-with-controllers → builds a structured plan."""
    case = get("baseline_vertical_slice")
    plan = build_dagml_plan(case.pipeline, plan_id=f"plan:{case.name}", dsl_id=case.name)

    d = plan.to_dict()  # .json() is a method; introspect the parsed dict
    for key in (
        "id", "graph_plan", "campaign", "node_plans", "controller_manifests",
        "variants", "fold_set", "graph_fingerprint", "campaign_fingerprint", "controller_fingerprint",
    ):
        assert key in d, key
    assert d["id"] == f"plan:{case.name}"

    # The graph carries the three node kinds; the splitter is NOT a node.
    node_kinds = [n["kind"] for n in d["graph_plan"]["graph"]["nodes"]]
    assert "transform" in node_kinds and "y_transform" in node_kinds and "model" in node_kinds
    assert "split" not in node_kinds and "splitter" not in node_kinds

    # The ShuffleSplit rode into the campaign as a split_invocation, never an inner CV.
    assert d["campaign"].get("split_invocation") is not None
    assert d["campaign"].get("inner_cv") is None

    # Our manifests resolved onto the nodes by alias selector (binding actually fired):
    # the plan's controller-manifest map and each node_plan's controller_id agree.
    assert set(d["controller_manifests"]) == {
        "controller:nirs4all.transform",
        "controller:nirs4all.y_transform",
        "controller:nirs4all.model",
    }
    bound = {p["kind"]: p["controller_id"] for p in d["node_plans"].values()}
    assert bound == {
        "transform": "controller:nirs4all.transform",
        "y_transform": "controller:nirs4all.y_transform",
        "model": "controller:nirs4all.model",
    }

    # Fingerprints are non-empty determinism anchors.
    for fp in ("graph_fingerprint", "campaign_fingerprint", "controller_fingerprint"):
        assert isinstance(d[fp], str) and d[fp]


def test_bare_scaler_x_step_binds_as_transform_not_y_transform() -> None:
    """A bare sklearn scaler used as an X step is a transform, never a y_transform.

    Regression guard: generic scalers (MinMaxScaler/StandardScaler/RobustScaler)
    are X-transforms or y-transforms purely by DSL position (bare step vs the
    ``{"y_processing": ...}`` wrapper), not by class name. Binding by node kind
    (empty operator_selectors) must keep a bare X-scaler out of the y_transform
    role, otherwise it is silently disconnected from the model path.
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import ShuffleSplit
    from sklearn.preprocessing import MinMaxScaler

    plan = build_dagml_plan([MinMaxScaler(), ShuffleSplit(n_splits=3), {"model": PLSRegression(n_components=2)}])
    d = plan.to_dict()
    assert "y_transform" not in [n["kind"] for n in d["graph_plan"]["graph"]["nodes"]]
    bound = {p["kind"]: p["controller_id"] for p in d["node_plans"].values()}
    assert bound == {
        "transform": "controller:nirs4all.transform",
        "model": "controller:nirs4all.model",
    }


def test_multi_source_baseline_builds_data_requirement_plan() -> None:
    """The generic model manifest accepts source-concat bindings for the multi-source corpus."""
    from . import cases_multi_source  # noqa: F401 - registers multi-source cases

    case = get("multi_source_baseline_snv_plsr")
    plan = build_dagml_plan(case.pipeline, plan_id=f"plan:{case.name}", dsl_id=case.name)
    d = plan.to_dict()

    model_plans = [
        node_plan
        for node_plan in d["node_plans"].values()
        if node_plan["kind"] == "model" and node_plan["controller_id"] == "controller:nirs4all.model"
    ]
    assert model_plans
    model_manifest = d["controller_manifests"]["controller:nirs4all.model"]
    model_port = model_manifest["data_requirements"]["ports"][0]
    assert model_port["multi_source"] is True
    assert "feature_block_set" in model_port["accepted_representations"]
    assert model_manifest["data_requirements"]["default_fusion"]["mode"] == "concatenate_features"


@pytest.mark.parametrize("operator", [
    KNeighborsTransformer(n_neighbors=3, mode="connectivity"),
    RadiusNeighborsTransformer(radius=np.nextafter(2.5, np.inf), metric="cityblock"),
    RandomTreesEmbedding(n_estimators=5, max_depth=3, min_impurity_decrease=np.nextafter(0.1, np.inf), random_state=4),
])
@pytest.mark.parametrize("explicit", [False, True], ids=["bare", "explicit"])
def test_compiled_sklearn_transform_preserves_constructor(operator, explicit: bool) -> None:
    step = {"preprocessing": operator} if explicit else operator
    graph = compile_with_dagml([step, {"model": Ridge()}]).graph.to_dict()
    transform, model = graph["nodes"]
    assert (transform["kind"], model["kind"]) == ("transform", "model")

    restored = route_operator(transform["kind"], transform["operator"]["class"], transform["params"])
    assert type(restored) is type(operator)
    assert restored.get_params(deep=False) == operator.get_params(deep=False)


@pytest.mark.parametrize(("estimator", "precision_key", "precision"), [
    (StackingRegressor([("base", Ridge(alpha=np.nextafter(1.0, np.inf)))]), "alpha", np.nextafter(1.0, np.inf)),
    (StackingClassifier([("base", LogisticRegression(C=np.nextafter(1.0, np.inf)))]), "C", np.nextafter(1.0, np.inf)),
])
def test_unfitted_sklearn_stacking_compiles_as_model(estimator, precision_key: str, precision: float) -> None:
    # sklearn exposes predict conditionally on the unfitted instance when
    # final_estimator is left at its default. The class still declares the role.
    graph = compile_with_dagml([estimator]).graph.to_dict()
    (node,) = graph["nodes"]
    assert node["kind"] == "model"

    restored = route_operator(node["kind"], node["operator"]["class"], node["params"])
    assert type(restored) is type(estimator)
    assert restored.final_estimator is None
    assert [name for name, _ in restored.estimators] == ["base"]
    assert type(restored.estimators[0][1]) is type(estimator.estimators[0][1])
    assert restored.get_params()[f"base__{precision_key}"] == precision
