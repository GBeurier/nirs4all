#[path = "support/methods.rs"]
mod test_runtime;
use std::collections::BTreeMap;

use dag_ml_core::*;
use nirs4all::methods::{
    configure_facet_methods_runtime, inspect_methods_native_predictor_bytes_v1, MethodsRuntime,
};
use serde_json::json;
use sha2::Digest;

fn owner_proof<T: serde::Serialize>(
    id: &str,
    version: u32,
    value: &T,
    states: &FittedStates,
) -> FacetResult<ValidatedOwnerArtifact> {
    let states = states
        .values()
        .map(|state| (state.sha256().into(), state.clone()))
        .collect();
    let bytes = without_states(|| serde_json::to_vec(value)).unwrap();
    nirs4all::methods::validate_methods_facet_beside(
        &FacetContentType::new(id, version),
        &bytes,
        &states,
    )
    .map(Option::unwrap)
}

#[test]
fn actual_methods_inspector_reports_n4mm3_without_generic_dag_decoding() {
    if !crate::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB")
        .expect("optional native test requires an explicit actual Methods library");
    let runtime = MethodsRuntime::configure(&library).unwrap();
    let context = n4m::Context::new().unwrap();
    let mut config = n4m::Config::new().unwrap();
    config.set_n_components(1).unwrap();
    config.set_snv_savgol_pipeline(3, 2).unwrap();
    let x = [
        1.0, 1.5, 2.0, 2.5, 2.0, 3.0, 4.0, 5.0, 3.0, 5.0, 8.0, 13.0, 4.0, 7.0, 11.0, 16.0,
    ];
    let y = [1.0, 2.0, 3.0, 4.0];
    let state = n4m::Model::fit(
        &context,
        &config,
        n4m::MatrixRef::row_major(&x, 4, 4).unwrap(),
        n4m::MatrixRef::row_major(&y, 4, 1).unwrap(),
    )
    .unwrap()
    .export_n4mm()
    .unwrap();
    let owner = ControllerId::new(nirs4all::methods::METHODS_PLS_CONTROLLER_ID).unwrap();
    let descriptor = inspect_methods_native_predictor_bytes_v1(&owner, &state).unwrap();
    assert_eq!(descriptor.format_version, 3);
    assert_eq!(descriptor.dimensions.n_features, 4);
    assert_eq!(descriptor.dimensions.n_targets, 1);
    assert!(descriptor.pipeline.is_some());
    // These remain owner-runtime facts. Generic DAG never parses Methods bytes.
    assert!(nirs4all::methods::validate_methods_facet_beside(
        &FacetContentType::new("nirs4all-methods.n4mm", 3),
        &state,
        &StatesBeside::new()
    )
    .unwrap()
    .is_none());
    let mut corrupt = state;
    corrupt[0] ^= 0xff;
    assert!(inspect_methods_native_predictor_bytes_v1(&owner, &corrupt).is_err());

    // A configured process cannot switch libraries while the context exists.
    configure_facet_methods_runtime(runtime.library_path()).unwrap();
    for other in [
        std::env::current_exe().unwrap(),
        "/tmp/absent-facet-methods-runtime.so".into(),
    ] {
        assert!(matches!(
            configure_facet_methods_runtime(other),
            Err(FacetRefusal::RuntimeUnavailable { .. })
        ));
    }
}

const ROLE_OUTCOME: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/training_outcome.json");
const ROLE_PACKAGE: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/predictor_package.json");
const ROLE_CHILD: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/child_refit_v3.json");

fn role_source() -> (
    TrainingOutcome,
    PortablePredictorPackage,
    PortableRefitPackageV3,
) {
    (
        TrainingOutcome::from_json(ROLE_OUTCOME).unwrap(),
        PortablePredictorPackage::from_json(ROLE_PACKAGE).unwrap(),
        PortableRefitPackageV3::from_json(ROLE_CHILD).unwrap(),
    )
}

fn update_package_fingerprints(package: &mut PortablePredictorPackage) {
    let mut owner = TrainingOutcome::from_json(ROLE_OUTCOME).unwrap();
    owner.execution_bundle = package.execution_bundle.clone();
    package.training_outcome.execution_bundle_fingerprint =
        owner.execution_bundle_fingerprint().unwrap();
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    package.validate().unwrap();
}

#[test]
fn actual_role_pipeline_closure_resolves_exact_members_and_refuses_mutations() {
    let (outcome, package, _) = role_source();
    let mut export =
        build_training_artifact_facets_from_bytes(ROLE_OUTCOME.as_bytes(), ROLE_PACKAGE.as_bytes())
            .unwrap();
    export.validate().unwrap();
    assert_eq!(
        export.context.owner_proofs["model"]
            .complete_json()
            .unwrap(),
        ROLE_PACKAGE.as_bytes()
    );
    let artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap();
    let proof = &export.context.owner_proofs["model"];
    let opaque = inspect_facet_model_states(proof).unwrap();
    assert!(!opaque.is_empty());
    assert!(opaque.iter().all(|item| item.native_descriptor.is_none()));
    let inventory = validate_facet_state_members(artifact, proof, &export.members).unwrap();
    assert!(!inventory.is_empty());
    for state in &inventory {
        assert!(state
            .member_path
            .ends_with(&format!("/{}.bin", state.sha256)));
        assert_eq!(
            export.members[&state.member_path],
            package.execution_bundle.raw_artifact_payloads[&state.artifact_id]
        );
        assert_eq!(
            state.sha256,
            format!(
                "{:x}",
                sha2::Sha256::digest(&export.members[&state.member_path])
            )
        );
    }
    assert_eq!(
        export.members[&inventory[0].member_path],
        include_bytes!(
            "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
        )
    );
    let wrapper: serde_json::Value =
        serde_json::from_slice(&export.members[&inventory[0].member_path]).unwrap();
    let opaque_state: Vec<u8> = serde_json::from_value(wrapper["states"][0].clone()).unwrap();
    assert_eq!(
        opaque_state,
        include_bytes!(
            "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.state_0.n4me"
        )
    );
    let state = export.members.get_mut(&inventory[0].member_path).unwrap();
    let mut bytes = state.to_vec();
    bytes[0] ^= 1;
    *state = bytes.into();
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        validate_facet_state_members(artifact, proof, &export.members),
        Err(FacetRefusal::Mismatch { .. })
    ));
    // This exercises the declarative recipe check after the ordinary owner
    // package structural validator accepts the re-fingerprinted candidate.
    let mut changed = package;
    let id = changed.execution_bundle.refit_artifacts[0]
        .artifact
        .id
        .clone();
    let mut wrapper: serde_json::Value =
        serde_json::from_slice(&changed.execution_bundle.raw_artifact_payloads[&id]).unwrap();
    wrapper["steps"][0]["params"]["n_components"] = json!(2);
    let bytes = serde_json::to_vec(&wrapper).unwrap();
    let raw = format!("{:x}", sha2::Sha256::digest(&bytes));
    let artifact = &mut changed.execution_bundle.refit_artifacts[0].artifact;
    artifact.content_fingerprint = Some(raw.clone());
    artifact.size_bytes = Some(bytes.len() as u64);
    artifact.uri = Some(format!("artifacts/{raw}.json"));
    changed
        .execution_bundle
        .raw_artifact_payloads
        .insert(id, bytes.into());
    update_package_fingerprints(&mut changed);
    assert!(matches!(
        owner_proof(
            FACET_PREDICTOR_PACKAGE,
            2,
            &changed,
            &changed.execution_bundle.raw_artifact_payloads
        ),
        Err(FacetRefusal::OwnerValidation { .. })
    ));
    outcome.validate().unwrap();
}

#[test]
fn same_sha_states_deduplicate_within_facet_and_resolve_by_artifact_id() {
    let (_, mut package, _) = role_source();
    let original = package.execution_bundle.refit_artifacts[0].clone();
    let mut duplicate = original.clone();
    duplicate.artifact.id = ArtifactId::new("artifact:role:duplicate-state-reference").unwrap();
    let bytes = package.execution_bundle.raw_artifact_payloads[&original.artifact.id].clone();
    package
        .execution_bundle
        .raw_artifact_payloads
        .insert(duplicate.artifact.id.clone(), bytes.clone());
    package
        .execution_bundle
        .refit_artifacts
        .push(duplicate.clone());
    package.artifact_bindings.push(PackageArtifactBinding {
        artifact_id: duplicate.artifact.id,
        load_mode: ArtifactLoadMode::NativePortable,
    });
    package
        .artifact_bindings
        .sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
    update_package_fingerprints(&mut package);
    let proof = proof_for_package(&package);
    let expected = expected_facet_state_members("model", &proof).unwrap();
    assert_eq!(expected.len(), 2);
    assert_eq!(expected[0].member_path, expected[1].member_path);
    let cross_facet = expected_facet_state_members("full_refit", &proof).unwrap();
    assert_ne!(expected[0].member_path, cross_facet[0].member_path);
    let mut reordered = package.clone();
    reordered.execution_bundle.raw_artifact_payloads = package
        .execution_bundle
        .raw_artifact_payloads
        .iter()
        .rev()
        .map(|(id, bytes)| (id.clone(), bytes.clone()))
        .collect();
    update_package_fingerprints(&mut reordered);
    let reordered = proof_for_package(&reordered);
    assert_eq!(
        expected,
        expected_facet_state_members("model", &reordered).unwrap()
    );
    // The same validated package raw map is emitted by the training builder.
    let mut outcome = TrainingOutcome::from_json(ROLE_OUTCOME).unwrap();
    outcome.execution_bundle = package.execution_bundle.clone();
    for lineage in outcome
        .lineage
        .iter_mut()
        .filter(|lineage| lineage.phase == Phase::Refit)
    {
        lineage.artifact_refs = outcome
            .execution_bundle
            .refit_artifacts
            .iter()
            .filter(|record| record.node_id == lineage.node_id)
            .map(|record| record.artifact.clone())
            .collect();
    }
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
    outcome.validate().unwrap();
    let package = outcome
        .to_portable_predictor_package(
            "package:deduplicated-role",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let export = build_training_artifact_facets(&outcome, &package).unwrap();
    let artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap();
    let ArtifactFacetStorage::Embedded { member_paths, .. } = &artifact.storage else {
        panic!("expected embedded model")
    };
    assert_eq!(member_paths.len(), 2); // root plus one physical state member
    validate_facet_state_members(
        artifact,
        &export.context.owner_proofs["model"],
        &export.members,
    )
    .unwrap();
}

fn proof_for_package(package: &PortablePredictorPackage) -> ValidatedOwnerArtifact {
    owner_proof(
        FACET_PREDICTOR_PACKAGE,
        package.schema_version,
        package,
        &package.execution_bundle.raw_artifact_payloads,
    )
    .unwrap()
}

#[test]
fn native_role_capture_exactly_matches_direct_owner_producer_and_validates_members() {
    const GRAPH: &[u8] =
        include_bytes!("fixtures/methods/artifact_facets/native_role/capture/facets.json");
    const INVENTORY: &[u8] =
        include_bytes!("fixtures/methods/artifact_facets/native_role/capture/inventory.json");
    let mut fresh =
        build_training_artifact_facets_from_bytes(ROLE_OUTCOME.as_bytes(), ROLE_PACKAGE.as_bytes())
            .unwrap();
    fresh.validate().unwrap();
    assert_eq!(serde_json::to_vec_pretty(&fresh.graph).unwrap(), GRAPH);
    let committed_graph =
        ArtifactFacetGraph::from_json(std::str::from_utf8(GRAPH).unwrap()).unwrap();
    let committed_members: BTreeMap<String, StateBytes> = [
        (
            "dagml/facets/9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4/states/6b30609253276c3da627257ada78ad1ee1eaa8ffff70515fc491c30e9d666905.bin",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/facets/9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4/states/6b30609253276c3da627257ada78ad1ee1eaa8ffff70515fc491c30e9d666905.bin").as_slice(),
        ),
        (
            "dagml/model.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/model.json").as_slice(),
        ),
        (
            "dagml/plan.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/plan.json").as_slice(),
        ),
        (
            "dagml/prediction.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/prediction.json").as_slice(),
        ),
        (
            "dagml/recipe.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/recipe.json").as_slice(),
        ),
        (
            "dagml/result.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/result.json").as_slice(),
        ),
        (
            "dagml/run.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/run.json").as_slice(),
        ),
        (
            "dagml/score.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/score.json").as_slice(),
        ),
    ]
    .into_iter()
    .map(|(path, bytes)| (path.into(), bytes.to_vec().into()))
    .collect();
    assert_eq!(fresh.members, committed_members);
    let inventory = fresh
        .members
        .iter()
        .map(|(path, bytes)| {
            (
                path,
                json!({"byte_length": bytes.len(), "sha256": format!("{:x}", sha2::Sha256::digest(bytes))}),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(serde_json::to_vec_pretty(&inventory).unwrap(), INVENTORY);

    // Stored links.json is diagnostic only. Recreate validation using live
    // owner proofs and every exact committed member, never a stored verdict.
    fresh.graph = committed_graph;
    fresh.members = committed_members;
    fresh.validate().unwrap();
    for artifact in &fresh.graph.artifacts {
        if matches!(artifact.storage, ArtifactFacetStorage::Embedded { .. }) {
            let proof = &fresh.context.owner_proofs[&artifact.id];
            let states = validate_facet_members(artifact, proof, &fresh.members).unwrap();
            if artifact.kind == ArtifactFacetKind::Model {
                assert_eq!(states.len(), 1);
                assert_eq!(
                    fresh.members[&states[0].member_path],
                    include_bytes!(
                        "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
                    )
                );
            } else {
                assert!(states.is_empty());
            }
        }
    }
}
// Immutable run02 capture from the public synthetic parity oracle; see provenance.json.
const JS_ROLE_V2_INITIAL: &[u8] =
    include_bytes!("fixtures/methods/artifact_facets/js_role_v2/initial_refit.json");

fn js_role_v2_source() -> (InitialFullRefitPackage, serde_json::Value) {
    let package =
        InitialFullRefitPackage::from_json(std::str::from_utf8(JS_ROLE_V2_INITIAL).unwrap())
            .unwrap();
    let id = &package.artifacts[0].record.artifact.id;
    let wrapper = serde_json::from_slice(&package.raw_artifact_payloads[id]).unwrap();
    (package, wrapper)
}

// Negative copies bind transport bytes and use the existing owner plan/package
// fingerprint APIs. The original capture and opaque state bytes are never fitted.
fn reseal_js_role_v2_candidate(
    package: &mut InitialFullRefitPackage,
    wrapper: &mut serde_json::Value,
    rebuild_plan: bool,
) {
    if rebuild_plan {
        let plan = &package.effective_plan;
        let mut registry = ControllerRegistry::new();
        for manifest in plan.controller_manifests.values() {
            registry.register(manifest.clone()).unwrap();
        }
        let rebuilt = build_execution_plan(
            plan.id.clone(),
            plan.graph_plan.graph.clone(),
            plan.campaign.clone(),
            &registry,
        )
        .unwrap();
        let node = &rebuilt.node_plans[&package.artifacts[0].record.node_id];
        let record = &mut package.artifacts[0].record;
        record.controller_id = node.controller_id.clone();
        record.artifact.controller_id = node.controller_id.clone();
        record.params_fingerprint = node.params_fingerprint.clone();
        wrapper["params_fingerprint"] = json!(node.params_fingerprint);
        package.effective_plan_fingerprint =
            parse_typed_json(&serde_json::to_string(&rebuilt).unwrap())
                .unwrap()
                .fingerprint()
                .unwrap();
        package.effective_plan = rebuilt;
    }
    let bytes = serde_json::to_vec(wrapper).unwrap();
    let raw = format!("{:x}", sha2::Sha256::digest(&bytes));
    let artifact = &mut package.artifacts[0].record.artifact;
    artifact.content_fingerprint = Some(raw.clone());
    artifact.size_bytes = Some(bytes.len() as u64);
    artifact.uri = Some(format!("artifacts/{raw}.json"));
    package
        .raw_artifact_payloads
        .insert(artifact.id.clone(), bytes.into());
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    package.validate().unwrap();
}

#[test]
fn genuine_js_v2_initial_refit_facets_preserve_bytes_and_bind_recipe() {
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(JS_ROLE_V2_INITIAL)),
        "e99dfe823b9836d2b81443beb0721ea977c935a587014047dd946ecd03538d24"
    );
    let (package, wrapper) = js_role_v2_source();
    let validated = owner_proof(
        FACET_INITIAL_REFIT,
        package.schema_version,
        &package,
        &package.raw_artifact_payloads,
    )
    .unwrap();
    assert_eq!(
        validated.complete_json().unwrap().as_ref(),
        JS_ROLE_V2_INITIAL
    );
    assert_eq!(
        validated.identity().fingerprint,
        "f5fb20d47d7d6bc0596d4ae695e05e5066627b1fb951d9922c82d2bb0c8c7d4c"
    );
    assert_eq!(package.package_id, "package:web-holdout");
    assert_eq!(package.run_id.as_str(), "run:web-holdout-refit");
    assert_eq!(package.variant_id.as_str(), "variant:base");
    assert_eq!(
        package
            .training_sample_ids
            .iter()
            .map(|id| id.as_str())
            .collect::<Vec<_>>(),
        [
            "p3", "p20", "p12", "p27", "p8", "p30", "p15", "p25", "p33", "p37", "p0", "p17", "p6",
            "p10", "p23", "p28", "p26", "p29", "p11", "p31", "p4", "p14", "p32", "p13", "p39",
            "p22", "p35", "p1",
        ]
    );
    let source_s = package
        .training_envelope
        .relation_fingerprint
        .as_deref()
        .unwrap();
    let canonical_c = package.training_relations.fingerprint().unwrap();
    assert_eq!(
        source_s,
        "2395c9d0ee44f21670136244ec9fcd4aac321755d83b67e2575d5176b234a257"
    );
    assert_eq!(
        canonical_c,
        "10404fec25008afabeff39ca5e7ba036bff93eecbcf0a4635bcbdf9ed93b8179"
    );
    assert_ne!(source_s, canonical_c);
    assert_eq!(
        package.training_envelope.coordinator_relations.as_ref(),
        Some(&package.training_relations)
    );
    let record = &package.artifacts[0].record;
    let node = &package.effective_plan.node_plans[&record.node_id];
    let base = &node.params["pipeline_steps_v1"];
    assert_eq!(base[2]["params"]["n_components"], json!(2));
    assert_eq!(node.params["n_components"], json!(6));
    assert_eq!(wrapper["steps"][2]["params"]["n_components"], json!(6));
    assert_eq!(wrapper["steps"][0], base[0]);
    assert_eq!(wrapper["steps"][1], base[1]);
    let mut selected = base.clone();
    selected[2]["params"]["n_components"] = json!(6);
    assert_eq!(wrapper["steps"], selected);
    let raw = &package.raw_artifact_payloads[&record.artifact.id];
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(raw)),
        "2953f40d1e132f225a10baef73842649eed82d57560bff329cfb6313f49485e9"
    );
    let export = build_initial_refit_artifact_facets(&package).unwrap();
    export.validate().unwrap();
    let exported: InitialFullRefitPackage = serde_json::from_slice(
        &export.context.owner_proofs["full_refit"]
            .complete_json()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(exported, package);
    let full_refit = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "full_refit")
        .unwrap();
    let members = validate_facet_state_members(
        full_refit,
        &export.context.owner_proofs["full_refit"],
        &export.members,
    )
    .unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(&export.members[&members[0].member_path], raw);
    assert_eq!(
        export.context.owner_proofs["full_refit"].identity(),
        validated.identity()
    );
}

#[test]
fn js_v2_role_facets_refuse_profile_and_recipe_mismatches() {
    for (case, expected) in [
        ("v2-under-v1-plugin", "unknown field"),
        (
            "v1-schema-under-v2-plugin",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        ("v1-wrapper-under-v2-plugin", "missing field"),
        (
            "unknown-plugin-version",
            "trusted Methods RolePipeline RAW codec",
        ),
        ("other-host-v2", "trusted Methods RolePipeline RAW codec"),
        ("wrong-controller", "trusted Methods RolePipeline RAW codec"),
        (
            "wrong-node-version",
            "exact effective WASM 1.1.0 controller",
        ),
        (
            "wrong-wrapper-version",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        (
            "wrong-profile",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        ("unknown-wrapper-field", "unknown field"),
        (
            "missing-node-recipe",
            "requires explicit node.params.pipeline_steps_v1",
        ),
        (
            "operator-only-recipe",
            "requires explicit node.params.pipeline_steps_v1",
        ),
        ("empty-node-recipe", "needs a nonempty recipe"),
        (
            "conflicting-operator-recipe",
            "operator.steps differs from its base",
        ),
        (
            "saved-selected-param",
            "saved recipe differs from its effective graph",
        ),
        (
            "saved-preprocessing-param",
            "saved recipe differs from its effective graph",
        ),
        ("ambiguous-step", "steps need one nonempty class/methodId"),
        ("null-step-params", "steps need one nonempty class/methodId"),
        (
            "nested-reserved-key",
            "steps need one nonempty class/methodId",
        ),
    ] {
        let (mut package, mut wrapper) = js_role_v2_source();
        let mut rebuild_plan = false;
        match case {
            "v2-under-v1-plugin" => {
                package.artifacts[0].record.artifact.plugin_version = Some("1.0.0".into());
            }
            "v1-schema-under-v2-plugin" => {
                wrapper["schema"] = json!("dagml.methods.regression.v1");
            }
            "v1-wrapper-under-v2-plugin" => {
                wrapper["schema"] = json!("dagml.methods.regression.v1");
                let fields = wrapper.as_object_mut().unwrap();
                fields.remove("controller_version");
                fields.remove("recipe_profile");
            }
            "unknown-plugin-version" => {
                package.artifacts[0].record.artifact.plugin_version = Some("1.2.0".into());
            }
            "other-host-v2" => {
                package.artifacts[0].record.artifact.plugin =
                    Some("dagml.methods.native.regression".into());
            }
            "wrong-controller" | "wrong-node-version" => {
                let manifests = &mut package.effective_plan.controller_manifests;
                let id = package.artifacts[0].record.controller_id.clone();
                let mut manifest = manifests.remove(&id).unwrap();
                if case == "wrong-controller" {
                    manifest.controller_id = ControllerId::new("controller:other").unwrap();
                } else {
                    manifest.controller_version = "1.0.0".into();
                }
                manifests.insert(manifest.controller_id.clone(), manifest);
                rebuild_plan = true;
            }
            "wrong-wrapper-version" => wrapper["controller_version"] = json!("1.0.0"),
            "wrong-profile" => wrapper["recipe_profile"] = json!("other"),
            "unknown-wrapper-field" => wrapper["unknown"] = json!(true),
            "missing-node-recipe"
            | "operator-only-recipe"
            | "empty-node-recipe"
            | "conflicting-operator-recipe" => {
                let node = &mut package.effective_plan.graph_plan.graph.nodes[0];
                let base = node.params["pipeline_steps_v1"].clone();
                match case {
                    "missing-node-recipe" => {
                        node.params.remove("pipeline_steps_v1");
                    }
                    "operator-only-recipe" => {
                        node.operator.as_mut().unwrap()["steps"] = base;
                        node.params.remove("pipeline_steps_v1");
                    }
                    "empty-node-recipe" => {
                        node.params.insert("pipeline_steps_v1".into(), json!([]));
                    }
                    "conflicting-operator-recipe" => {
                        node.operator.as_mut().unwrap()["steps"] = base;
                        node.operator.as_mut().unwrap()["steps"][2]["params"]["n_components"] =
                            json!(6);
                    }
                    _ => unreachable!(),
                }
                rebuild_plan = true;
            }
            "saved-selected-param" => wrapper["steps"][2]["params"]["n_components"] = json!(2),
            "saved-preprocessing-param" => wrapper["steps"][1]["params"]["deriv"] = json!(1),
            "ambiguous-step" => {
                wrapper["steps"][0]["class"] = json!("n4m:preprocessing.scatter.snv");
            }
            "null-step-params" => wrapper["steps"][0]["params"] = serde_json::Value::Null,
            "nested-reserved-key" => {
                wrapper["steps"][0]["params"]["pipeline_steps_v1"] = json!([]);
            }
            _ => unreachable!(),
        }
        reseal_js_role_v2_candidate(&mut package, &mut wrapper, rebuild_plan);
        let refusal = owner_proof(
            FACET_INITIAL_REFIT,
            package.schema_version,
            &package,
            &package.raw_artifact_payloads,
        )
        .unwrap_err()
        .to_string();
        assert!(refusal.contains(expected), "{case}: {refusal}");
    }
}

#[test]
fn js_v2_role_facets_keep_state_inventory_opaque_and_bounded() {
    let (package, wrapper) = js_role_v2_source();
    let states: Vec<Vec<u8>> = serde_json::from_value(wrapper["states"].clone()).unwrap();
    assert_eq!(
        states.iter().map(Vec::len).collect::<Vec<_>>(),
        [202, 308, 5329]
    );
    for (state, sha) in states.iter().zip([
        "3465c352ca03eb6260debef987d0fb5e1f2e4d9b52c44618acc12d4ff3411ff1",
        "2eba4a3e1257fa268d06ce15a18dec0d4ea6d515954c47d94bdfa3c2aefec2f1",
        "79c5fe6d80c6b722f7cb44f22d66edc274d3f70dbecf46c7010eb68b5a16f5b1",
    ]) {
        assert!(state.starts_with(b"N4ME"));
        assert_eq!(format!("{:x}", sha2::Sha256::digest(state)), sha);
    }
    let validated = owner_proof(
        FACET_INITIAL_REFIT,
        package.schema_version,
        &package,
        &package.raw_artifact_payloads,
    )
    .unwrap();
    let inspection = inspect_facet_model_states(&validated).unwrap();
    assert_eq!(inspection.len(), 1);
    assert!(inspection.iter().all(|state| {
        state.verdict.status == FacetSemanticStatus::Unverified && state.native_descriptor.is_none()
    }));
    for case in ["empty-buffer", "missing-buffer", "extra-buffer", "non-n4me"] {
        let (mut package, mut wrapper) = js_role_v2_source();
        let states = wrapper["states"].as_array_mut().unwrap();
        match case {
            "empty-buffer" => states[0] = json!([]),
            "missing-buffer" => {
                states.pop();
            }
            "extra-buffer" => states.push(states[0].clone()),
            "non-n4me" => states[0][0] = json!(0),
            _ => unreachable!(),
        }
        reseal_js_role_v2_candidate(&mut package, &mut wrapper, false);
        let refusal = owner_proof(
            FACET_INITIAL_REFIT,
            package.schema_version,
            &package,
            &package.raw_artifact_payloads,
        )
        .unwrap_err()
        .to_string();
        assert!(
            refusal.contains("complete native recipe and state sequence"),
            "{case}: {refusal}"
        );
    }
}

fn add_model_reference(
    export: &mut ArtifactFacetExport,
    id: &str,
    package: &PortablePredictorPackage,
) {
    let proof = proof_for_package(package);
    let mut artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap()
        .clone();
    artifact.id = id.into();
    artifact.identity = proof.identity().clone();
    artifact.storage = ArtifactFacetStorage::Reference {
        root_sha256: Some(proof.raw_sha256().into()),
    };
    export.graph.artifacts.push(artifact);
    export.context.owner_proofs.insert(id.into(), proof);
}

fn refit_verdict(export: &ArtifactFacetExport) -> FacetSemanticStatus {
    let edge = export
        .graph
        .links
        .iter()
        .find(|edge| edge.relation == ArtifactFacetRelation::RefitOf)
        .unwrap();
    inspect_artifact_facet_links(&export.graph, &export.context)
        .unwrap()
        .into_iter()
        .find(|v| v.link_id == edge.id)
        .unwrap()
        .verdict
        .status
}

#[test]
fn actual_owner_child_refit_preserves_distinct_target_and_source_scope() {
    let (parent, package, child) = role_source();
    let export = build_refit_artifact_facets(&child, &parent, &package).unwrap();
    export.validate().unwrap();
    let child_proof = owner_proof(
        FACET_REFIT_V3,
        3,
        &child,
        &child.outcome.execution_bundle.raw_artifact_payloads,
    )
    .unwrap();
    assert_eq!(child_proof.complete_json().unwrap(), ROLE_CHILD.as_bytes());
    assert_eq!(refit_verdict(&export), FacetSemanticStatus::Validated);
    assert_ne!(
        parent.training_request_fingerprint,
        child.outcome.target_training_request.request_fingerprint
    );
    assert_ne!(parent.data_identities, child.outcome.data_identities);
    assert!(export
        .graph
        .links
        .iter()
        .filter(|link| link.relation == ArtifactFacetRelation::Evaluates)
        .all(|link| link.target_artifact == "result"));
    assert!(!child
        .outcome
        .execution_bundle
        .raw_artifact_payloads
        .is_empty());
    let mut wrong_parent = parent.clone();
    wrong_parent.outcome_id.push_str("-another-owner-outcome");
    wrong_parent.outcome_fingerprint = wrong_parent.compute_fingerprint().unwrap();
    wrong_parent.validate().unwrap();
    assert!(matches!(
        build_refit_artifact_facets(&child, &wrong_parent, &package),
        Err(FacetRefusal::Mismatch { .. })
    ));
    let mut wrong = export;
    replace_proof(
        &mut wrong,
        "evidence",
        owner_proof(
            FACET_TRAINING_OUTCOME,
            2,
            &wrong_parent,
            &wrong_parent.execution_bundle.raw_artifact_payloads,
        )
        .unwrap(),
    );
    assert_eq!(refit_verdict(&wrong), FacetSemanticStatus::Mismatch);
    assert!(matches!(
        wrong.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[test]
fn refit_requires_declared_exact_parent_package_without_fabricated_ambiguity() {
    let (parent, package, child) = role_source();
    let mut export = build_refit_artifact_facets(&child, &parent, &package).unwrap();
    let mut alias = package.clone();
    alias.package_id.push_str("-another-export-id");
    alias.package_fingerprint = alias.compute_fingerprint().unwrap();
    alias.validate().unwrap();
    assert_ne!(alias.package_fingerprint, package.package_fingerprint);
    assert_eq!(alias.training_outcome, package.training_outcome);
    add_model_reference(&mut export, "other_export", &alias);
    export.graph.links.push(ArtifactFacetLink {
        id: "other-export-evidence".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::EvidenceFor,
        source_artifact: "evidence".into(),
        target_artifact: "other_export".into(),
    });
    assert_eq!(refit_verdict(&export), FacetSemanticStatus::Validated);
    export.graph.links.retain(|link| {
        !(link.relation == ArtifactFacetRelation::EvidenceFor && link.target_artifact == "model")
    });
    // The exact package proof remains valid and present but is unlinked.
    assert!(export.context.owner_proofs.contains_key("model"));
    assert_eq!(refit_verdict(&export), FacetSemanticStatus::Unverified);
    export
        .graph
        .links
        .retain(|link| link.relation != ArtifactFacetRelation::EvidenceFor);
    assert_eq!(refit_verdict(&export), FacetSemanticStatus::Unverified);
    // A genuinely different validated parent package is conflicting declared
    // evidence, not a fake same-hash/different-identity ambiguity.
    let mut foreign = parent.clone();
    foreign.outcome_id.push_str("-foreign");
    foreign.outcome_fingerprint = foreign.compute_fingerprint().unwrap();
    foreign.validate().unwrap();
    let foreign = foreign
        .to_portable_predictor_package(
            "package:foreign-role",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    add_model_reference(&mut export, "foreign_model", &foreign);
    export.graph.links.push(ArtifactFacetLink {
        id: "conflicting-evidence".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::EvidenceFor,
        source_artifact: "evidence".into(),
        target_artifact: "foreign_model".into(),
    });
    assert!(matches!(
        validate_artifact_facet_links(&export.graph, &export.context),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[test]
fn initial_full_refit_cannot_claim_an_actual_cv_parent() {
    let initial =
        InitialFullRefitPackage::from_json(std::str::from_utf8(INITIAL).unwrap()).unwrap();
    let mut export = build_initial_refit_artifact_facets(&initial).unwrap();
    let parent = TrainingOutcome::from_json(ROLE_OUTCOME).unwrap();
    let parent = owner_proof(
        FACET_TRAINING_OUTCOME,
        2,
        &parent,
        &parent.execution_bundle.raw_artifact_payloads,
    )
    .unwrap();
    export.graph.artifacts.push(ArtifactFacet {
        id: "evidence".into(),
        kind: ArtifactFacetKind::TrainingEvidence,
        owner: parent.identity().owner.clone(),
        content_type: parent.content_type().clone(),
        identity: parent.identity().clone(),
        storage: ArtifactFacetStorage::Reference {
            root_sha256: Some(parent.raw_sha256().into()),
        },
        requirements: None,
    });
    export
        .context
        .owner_proofs
        .insert("evidence".into(), parent);
    export.graph.links.push(ArtifactFacetLink {
        id: "invalid-initial-parent".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::RefitOf,
        source_artifact: "full_refit".into(),
        target_artifact: "evidence".into(),
    });
    assert_eq!(refit_verdict(&export), FacetSemanticStatus::Mismatch);
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

fn genuine_role_export() -> ArtifactFacetExport {
    build_training_artifact_facets_from_bytes(ROLE_OUTCOME.as_bytes(), ROLE_PACKAGE.as_bytes())
        .unwrap()
}

fn append_physical_member(export: &mut ArtifactFacetExport, id: &str, path: &str, bytes: Vec<u8>) {
    let artifact = export
        .graph
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.id == id)
        .unwrap();
    let ArtifactFacetStorage::Embedded { member_paths, .. } = &mut artifact.storage else {
        panic!("expected embedded owner facet")
    };
    member_paths.push(path.into());
    assert!(export.members.insert(path.into(), bytes.into()).is_none());
}

#[test]
fn every_genuine_proven_non_state_facet_refuses_smuggled_support_members() {
    for id in ["result", "score", "recipe", "bundle", "plan", "prediction"] {
        let mut export = genuine_role_export();
        export.validate().unwrap();
        let artifact = export.graph.artifacts.iter().find(|a| a.id == id).unwrap();
        assert!(validate_facet_members(
            artifact,
            &export.context.owner_proofs[id],
            &export.members
        )
        .unwrap()
        .is_empty());
        append_physical_member(
            &mut export,
            id,
            &format!("smuggled/{id}.bin"),
            b"not owner bytes".to_vec(),
        );
        let artifact = export.graph.artifacts.iter().find(|a| a.id == id).unwrap();
        assert!(
            matches!(
                validate_facet_members(artifact, &export.context.owner_proofs[id], &export.members),
                Err(FacetRefusal::Mismatch { .. })
            ),
            "reader accepted {id}"
        );
        assert!(
            matches!(export.validate(), Err(FacetRefusal::Mismatch { .. })),
            "export accepted {id}"
        );
    }
}

#[test]
fn actual_model_wrapper_cannot_supply_raw_closure_to_result_attachment_or_run() {
    let mut export = genuine_role_export();
    let model = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap();
    let expected = validate_facet_members(
        model,
        &export.context.owner_proofs["model"],
        &export.members,
    )
    .unwrap();
    assert!(!expected.is_empty());
    let raw = export.members[&expected[0].member_path].clone();
    assert_eq!(
        raw,
        include_bytes!(
            "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
        )
    );
    let wrong = format!(
        "dagml/facets/{}/states/{}.bin",
        "0".repeat(64),
        "f".repeat(64)
    );
    append_physical_member(&mut export, "result", &wrong, raw.to_vec());
    let result = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "result")
        .unwrap();
    for kind in [
        ArtifactFacetKind::Result,
        ArtifactFacetKind::Attachment,
        ArtifactFacetKind::Run,
    ] {
        let mut descriptor = result.clone();
        descriptor.kind = kind;
        // Outcome legitimately supports Result and Run; Attachment is storage
        // only. None may claim external states merely because its body has raw.
        assert!(matches!(
            validate_facet_members(
                &descriptor,
                &export.context.owner_proofs["result"],
                &export.members
            ),
            Err(FacetRefusal::Mismatch { .. })
        ));
        assert!(matches!(
            validate_facet_state_members(
                &descriptor,
                &export.context.owner_proofs["result"],
                &export.members
            ),
            Err(FacetRefusal::Mismatch { .. })
        ));
        let ArtifactFacetStorage::Embedded {
            root_member,
            member_paths,
        } = &mut descriptor.storage
        else {
            unreachable!()
        };
        *member_paths = vec![root_member.clone()];
        assert!(validate_facet_members(
            &descriptor,
            &export.context.owner_proofs["result"],
            &export.members
        )
        .unwrap()
        .is_empty());
    }
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
    // Descriptor/proof agreement is checked before physical closure, including
    // when the root bytes themselves would otherwise be acceptable.
    let mut wrong_descriptor = result.clone();
    wrong_descriptor.content_type.version += 1;
    assert!(matches!(
        validate_facet_members(
            &wrong_descriptor,
            &export.context.owner_proofs["result"],
            &BTreeMap::new()
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[test]
fn opaque_unproven_embedded_content_does_not_become_owner_proof() {
    let mut export = genuine_role_export();
    let mut opaque = reference("future-attachment", ArtifactFacetKind::Attachment);
    opaque.storage = ArtifactFacetStorage::Embedded {
        root_member: "future/root.bin".into(),
        member_paths: vec!["future/root.bin".into(), "future/support.bin".into()],
    };
    export.graph.artifacts.push(opaque);
    export
        .members
        .insert("future/root.bin".into(), vec![1].into());
    export
        .members
        .insert("future/support.bin".into(), vec![2].into());
    export.validate().unwrap(); // physical storage only; no owner proof exists
    assert!(matches!(
        require_facet_operation(
            "inspect",
            "future-attachment",
            &[],
            &export.graph,
            &export.context
        ),
        Err(FacetRefusal::UnresolvedOwnerContent { .. })
    ));
    export.context.owner_proofs.remove("model");
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::UnresolvedOwnerContent { .. })
    ));
}

fn assert_cross_run_mismatch(mut export: ArtifactFacetExport, source: &str, target: &str) {
    let id = "adversarial-produced-by";
    export.graph.links.push(ArtifactFacetLink {
        id: id.into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::ProducedBy,
        source_artifact: source.into(),
        target_artifact: target.into(),
    });
    let report = inspect_artifact_facet_links(&export.graph, &export.context).unwrap();
    assert_eq!(
        report
            .iter()
            .find(|link| link.link_id == id)
            .unwrap()
            .verdict
            .status,
        FacetSemanticStatus::Mismatch,
        "{source} -> {target}"
    );
    assert!(matches!(
        validate_artifact_facet_links(&export.graph, &export.context),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[test]
fn live_parent_and_child_proofs_refuse_cross_run_producer_claims() {
    let (parent, package, child) = role_source();
    assert_ne!(parent.run_id, child.outcome.run_id);
    for source in ["score", "model", "result", "prediction", "evidence"] {
        let export = build_refit_artifact_facets(&child, &parent, &package).unwrap();
        export.validate().unwrap();
        assert_cross_run_mismatch(export, source, "refit_run");
    }
    let export = build_refit_artifact_facets(&child, &parent, &package).unwrap();
    assert_cross_run_mismatch(export, "full_refit", "run");
}

fn child_export_with_initial_references() -> ArtifactFacetExport {
    let (parent, package, child) = role_source();
    let initial =
        InitialFullRefitPackage::from_json(std::str::from_utf8(INITIAL).unwrap()).unwrap();
    assert_ne!(initial.run_id, parent.run_id);
    assert_ne!(initial.run_id, child.outcome.run_id);
    let initial = build_initial_refit_artifact_facets(&initial).unwrap();
    initial.validate().unwrap();
    let mut export = build_refit_artifact_facets(&child, &parent, &package).unwrap();
    for (source_id, id) in [
        ("run", "initial_run"),
        ("full_refit", "initial_refit"),
        ("model", "initial_model"),
    ] {
        let proof = initial.context.owner_proofs[source_id].clone();
        let mut artifact = initial
            .graph
            .artifacts
            .iter()
            .find(|a| a.id == source_id)
            .unwrap()
            .clone();
        artifact.id = id.into();
        artifact.storage = ArtifactFacetStorage::Reference {
            root_sha256: Some(proof.raw_sha256().into()),
        };
        export.graph.artifacts.push(artifact);
        export.context.owner_proofs.insert(id.into(), proof);
    }
    export
}

#[test]
fn genuine_initial_refit_run_accepts_its_package_and_refuses_foreign_sources() {
    for source in ["initial_refit", "initial_model"] {
        let mut export = child_export_with_initial_references();
        export.graph.links.push(ArtifactFacetLink {
            id: "same-initial-package".into(),
            owner: "dag-ml".into(),
            relation: ArtifactFacetRelation::ProducedBy,
            source_artifact: source.into(),
            target_artifact: "initial_run".into(),
        });
        let report = export.validate().unwrap();
        assert_eq!(
            report
                .iter()
                .find(|link| link.link_id == "same-initial-package")
                .unwrap()
                .verdict
                .status,
            FacetSemanticStatus::Validated
        );
    }
    for source in [
        "score",
        "model",
        "result",
        "prediction",
        "evidence",
        "full_refit",
    ] {
        assert_cross_run_mismatch(
            child_export_with_initial_references(),
            source,
            "initial_run",
        );
    }
    for (source, target) in [
        ("initial_refit", "run"),
        ("initial_model", "run"),
        ("initial_refit", "refit_run"),
        ("initial_model", "refit_run"),
    ] {
        assert_cross_run_mismatch(child_export_with_initial_references(), source, target);
    }
}

#[test]
fn reference_candidate_root_sha_disagreement_is_a_typed_mismatch() {
    let mut export = genuine_role_export();
    let mut candidate = reference("dataset", ArtifactFacetKind::Dataset);
    candidate.storage = ArtifactFacetStorage::Reference {
        root_sha256: Some("a".repeat(64)),
    };
    export.graph.artifacts.push(candidate);
    export
        .context
        .external_bytes
        .insert("dataset".into(), b"candidate".to_vec());
    assert!(matches!(
        inspect_artifact_facet_links(&export.graph, &export.context),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        validate_artifact_facet_links(&export.graph, &export.context),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[test]
fn declared_content_version_disagreement_is_structural() {
    let (_, package, _) = role_source();
    assert_eq!(package.schema_version, 2);
    assert!(matches!(
        owner_proof(
            FACET_PREDICTOR_PACKAGE,
            1,
            &package,
            &package.execution_bundle.raw_artifact_payloads
        ),
        Err(FacetRefusal::InvalidStructure { .. })
    ));
}

#[test]
fn refit_packages_cannot_be_produced_by_cv_bundle_but_matching_score_is_unverified() {
    for source in ["full_refit", "initial_refit"] {
        let mut export = child_export_with_initial_references();
        export
            .graph
            .artifacts
            .iter_mut()
            .find(|artifact| artifact.id == "bundle")
            .unwrap()
            .kind = ArtifactFacetKind::Run;
        export.validate().unwrap();
        assert_cross_run_mismatch(export, source, "bundle");
    }

    let mut export = child_export_with_initial_references();
    export
        .graph
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.id == "bundle")
        .unwrap()
        .kind = ArtifactFacetKind::Run;
    export.graph.links.push(ArtifactFacetLink {
        id: "matching-score-by-cv-bundle".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::ProducedBy,
        source_artifact: "score".into(),
        target_artifact: "bundle".into(),
    });
    let report = inspect_artifact_facet_links(&export.graph, &export.context).unwrap();
    assert_eq!(
        report
            .iter()
            .find(|link| link.link_id == "matching-score-by-cv-bundle")
            .unwrap()
            .verdict
            .status,
        FacetSemanticStatus::Unverified
    );
    validate_artifact_facet_links(&export.graph, &export.context).unwrap();
    export.validate().unwrap();
}

#[test]
fn entrypoint_root_requirement_is_independent_and_full_refit_is_predictable() {
    let mut graph = combined_graph();
    graph.links.clear();
    let contract = FacetDatasetContract {
        owner: "nirs4all-io",
        content_types: &[("nirs4all.dataset.v1", 1)],
    };
    let root = graph
        .artifacts
        .iter_mut()
        .find(|a| a.id == "model")
        .unwrap();
    root.kind = ArtifactFacetKind::FullRefit;
    root.requirements = Some(FacetRequirementReference {
        artifact_id: "result".into(),
    });
    let input = vec!["dataset".into()];
    assert!(resolve_facet_entrypoint(
        "dag-ml", "predict", "model", &input, None, &graph, &contract
    )
    .is_ok());
    assert!(matches!(
        resolve_facet_entrypoint(
            "dag-ml",
            "calibrate-external",
            "model",
            &[],
            Some("result"),
            &graph,
            &contract
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        resolve_facet_entrypoint(
            "dag-ml",
            "predict",
            "model",
            &["score".into()],
            None,
            &graph,
            &contract
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

// Immutable run02 capture from the public synthetic parity oracle; see provenance.json.

const INITIAL: &[u8] = include_bytes!("fixtures/methods/artifact_facets/initial_refit.json");
fn replace_proof(export: &mut ArtifactFacetExport, id: &str, proof: ValidatedOwnerArtifact) {
    let artifact = export
        .graph
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.id == id)
        .unwrap();
    artifact.identity = proof.identity().clone();
    artifact.content_type = proof.content_type().clone();
    if let ArtifactFacetStorage::Embedded { root_member, .. } = &artifact.storage {
        export
            .members
            .insert(root_member.clone(), proof.original_bytes().to_vec().into());
    } else {
        artifact.storage = ArtifactFacetStorage::Reference {
            root_sha256: Some(proof.raw_sha256().into()),
        };
    }
    export.context.owner_proofs.insert(id.into(), proof);
}
fn reference(id: &str, kind: ArtifactFacetKind) -> ArtifactFacet {
    ArtifactFacet {
        id: id.into(),
        kind,
        owner: "external-owner".into(),
        content_type: FacetContentType::new("owner.contract", 1),
        identity: OwnerIdentity {
            owner: "external-owner".into(),
            schema: "owner.contract".into(),
            schema_version: 1,
            fingerprint_profile: "owner-semantic-v1".into(),
            fingerprint: "semantic-content".into(),
        },
        storage: ArtifactFacetStorage::Reference { root_sha256: None },
        requirements: None,
    }
}
fn combined_graph() -> ArtifactFacetGraph {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/methods/artifact_facets/combined-manifest.json"
    ))
    .unwrap();
    serde_json::from_value(json!({"artifacts": manifest["artifacts"], "links": manifest["links"]}))
        .unwrap()
}
