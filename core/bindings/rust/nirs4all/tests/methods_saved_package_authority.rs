//! Owner authority controls over the saved b1 and V3 packages.
use dag_ml_core::*;
use std::collections::BTreeMap;

const PACKAGE: &str = include_str!("fixtures/methods/artifact_facets_b1/outputs/ppc.before.json");
const OUTCOME: &str =
    include_str!("fixtures/methods/artifact_facets_b1/outputs/training_outcome.before.json");
const REQUEST: &str =
    include_str!("fixtures/methods/artifact_facets_b1/outputs/replay_request.json");
const ENVELOPES: &str =
    include_str!("fixtures/methods/artifact_facets_b1/outputs/replay_envelope.json");
const CHILD: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/child_refit_v3.json");
const TARGET_RELATIONS: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/target_relations.json");

fn inputs() -> (
    PortablePredictorPackage,
    TrainingReplayRequest,
    BTreeMap<String, ExternalDataPlanEnvelope>,
) {
    (
        PortablePredictorPackage::from_json(PACKAGE).unwrap(),
        TrainingReplayRequest::from_json(REQUEST).unwrap(),
        serde_json::from_str(ENVELOPES).unwrap(),
    )
}

fn unrelated() -> SampleRelationSet {
    SampleRelationSet {
        records: vec![SampleRelation::new(
            ObservationId::new("observation:authority:unrelated").unwrap(),
            SampleId::new("sample:authority:unrelated").unwrap(),
        )],
    }
}

fn wrong_set(envelope: &mut ExternalDataPlanEnvelope, matching_string: bool) {
    let relations = unrelated();
    if matching_string {
        envelope.relation_fingerprint = Some(relations.fingerprint().unwrap());
    }
    envelope.coordinator_relations = Some(relations);
    envelope.validate().unwrap();
}

#[test]
fn b1_identity_closure_and_fingerprint_precedence() {
    let (package, _, envelopes) = inputs();
    let relations = envelopes
        .values()
        .next()
        .unwrap()
        .coordinator_relations
        .as_ref()
        .unwrap();
    assert_eq!(relations.records.len(), 40);
    package
        .training_influence
        .validate_identity_closure(relations)
        .unwrap();
    let error = package
        .training_influence
        .validate_identity_closure(&unrelated())
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("relation fingerprint does not match"));
}

#[test]
fn stale_influence_origins_groups_and_samples_are_refused_with_bound_hash() {
    let (package, _, envelopes) = inputs();
    let relations = envelopes
        .values()
        .next()
        .unwrap()
        .coordinator_relations
        .as_ref()
        .unwrap();
    for field in ["origin", "group", "sample"] {
        let mut manifest = package.training_influence.clone();
        let entry = &mut manifest.entries[0];
        match field {
            "origin" => {
                entry.origin_sample_ids = vec![SampleId::new("sample:stale:origin").unwrap()]
            }
            "group" => entry.group_ids = vec![GroupId::new("group:stale").unwrap()],
            _ => {
                entry.physical_sample_ids = vec![SampleId::new("sample:stale:physical").unwrap()];
            }
        }
        manifest.manifest_fingerprint = manifest.compute_fingerprint().unwrap();
        manifest.validate().unwrap();
        let error = manifest
            .validate_identity_closure(relations)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(match field {
                "origin" => "origin closure",
                "group" => "group closure",
                _ => "absent from relation set",
            }),
            "{field}: {error}"
        );
    }
}

#[test]
fn identity_and_projection_agree_on_stale_child_closure() {
    let child = PortableRefitPackageV3::from_json(CHILD).unwrap();
    let relations: SampleRelationSet = serde_json::from_str(TARGET_RELATIONS).unwrap();
    let request = &child.outcome.target_training_request;
    let projection = request.project().unwrap();
    let manifest = &child.outcome.training_influence;
    manifest.validate_identity_closure(&relations).unwrap();
    manifest
        .validate_for_projection(&projection, request, &relations)
        .unwrap();
    for field in ["origin", "group", "sample"] {
        let mut stale = manifest.clone();
        let mut test_relations = relations.clone();
        let mut test_request = request.clone();
        match field {
            "origin" => {
                stale.entries[0].origin_sample_ids =
                    vec![SampleId::new("sample:stale:origin").unwrap()]
            }
            "group" => stale.entries[0].group_ids = vec![GroupId::new("group:stale").unwrap()],
            _ => {
                // Preserve the projection's scope so both validators reach identity closure.
                let missing_sample = &stale.entries[0].physical_sample_ids[0];
                test_relations
                    .records
                    .retain(|relation| &relation.sample_id != missing_sample);
                let fingerprint = test_relations.fingerprint().unwrap();
                stale.relation_fingerprint = fingerprint.clone();
                for identity in &mut test_request.data_identities {
                    identity.relation_fingerprint = fingerprint.clone();
                    identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
                    identity.validate().unwrap();
                }
                test_request.request_fingerprint = test_request.compute_fingerprint().unwrap();
            }
        }
        stale.manifest_fingerprint = stale.compute_fingerprint().unwrap();
        stale.validate().unwrap();
        let expected = DagMlError::CampaignValidation(format!(
            "training influence `{}` {}",
            stale.entries[0].scope_id,
            match field {
                "origin" => "origin closure does not match relation set",
                "group" => "group closure does not match relation set",
                _ => "contains physical samples absent from relation set",
            }
        ))
        .to_string();
        assert_eq!(
            stale
                .validate_identity_closure(&test_relations)
                .unwrap_err()
                .to_string(),
            expected,
            "{field} identity closure"
        );
        assert_eq!(
            stale
                .validate_for_projection(&projection, &test_request, &test_relations)
                .unwrap_err()
                .to_string(),
            expected,
            "{field} projection closure"
        );
    }
}

#[test]
fn loaded_and_facet_admission_refuse_unbound_training_relations() {
    struct Cohort(BTreeMap<String, ExternalDataPlanEnvelope>);
    impl FacetReplayCohort for Cohort {
        fn envelopes(&self) -> &BTreeMap<String, ExternalDataPlanEnvelope> {
            &self.0
        }
    }
    let (package, request, envelopes) = inputs();
    preflight_loaded_predictor_replay(&package, &request, &envelopes).unwrap();
    let export =
        build_training_artifact_facets_from_bytes(OUTCOME.as_bytes(), PACKAGE.as_bytes()).unwrap();
    for matching_string in [true, false] {
        let mut bad = envelopes.clone();
        for envelope in bad.values_mut() {
            wrong_set(envelope, matching_string);
        }
        for phase in [Phase::Predict, Phase::Explain] {
            let mut current = request.clone();
            current.phase = phase;
            current.request_fingerprint = current.compute_fingerprint().unwrap();
            let error = preflight_loaded_predictor_replay(&package, &current, &bad).unwrap_err();
            assert!(error
                .to_string()
                .contains("external_test training relations do not match owner authority"));
        }
        let refusal = match admit_facet_predict(
            &export.graph,
            &export.context,
            &export.members,
            "model",
            FacetPredictRequest::Replay(request.clone()),
            Cohort(bad),
        ) {
            Ok(_) => panic!("facet admitted unbound training relations"),
            Err(refusal) => refusal,
        };
        assert!(
            matches!(&refusal, FacetRefusal::OwnerValidation { source, .. }
            if source.to_string().contains("external_test training relations do not match owner authority"))
        );
    }
    for fingerprint in [None, Some("a".repeat(64))] {
        let mut bad = envelopes.clone();
        for envelope in bad.values_mut() {
            envelope.relation_fingerprint = fingerprint.clone();
        }
        let refusal = match admit_facet_predict(
            &export.graph,
            &export.context,
            &export.members,
            "model",
            FacetPredictRequest::Replay(request.clone()),
            Cohort(bad.clone()),
        ) {
            Ok(_) => panic!("facet admitted an unbound fingerprint"),
            Err(refusal) => refusal,
        };
        assert!(
            matches!(&refusal, FacetRefusal::OwnerValidation { source, .. }
            if source.to_string().contains("external_test training relations do not match owner authority"))
        );
        let mut explain = request.clone();
        explain.phase = Phase::Explain;
        explain.request_fingerprint = explain.compute_fingerprint().unwrap();
        assert!(matches!(
            admit_facet_predict(
                &export.graph,
                &export.context,
                &export.members,
                "model",
                FacetPredictRequest::Replay(explain),
                Cohort(bad),
            ),
            Err(FacetRefusal::UnsupportedOperation { .. })
        ));
    }
}

#[test]
fn missing_or_wrong_authority_is_refused_and_non_external_roles_remain_unchanged() {
    let (package, request, envelopes) = inputs();
    let original = envelopes.values().next().unwrap();
    let expected = original.relation_fingerprint.as_deref().unwrap();
    let folds = package.effective_plan.fold_set.as_ref();
    original
        .validate_external_test_training_authority(Some(expected), Some(expected), folds)
        .unwrap();
    assert!(original
        .validate_external_test_training_authority(None, Some(expected), folds)
        .is_err());
    let mut bad = original.clone();
    bad.coordinator_relations = None;
    assert!(bad
        .validate_external_test_training_authority(Some(expected), Some(expected), folds)
        .is_err());
    let mut missing_map = envelopes.clone();
    *missing_map.values_mut().next().unwrap() = bad;
    assert!(preflight_loaded_predictor_replay(&package, &request, &missing_map).is_err());
    for fingerprint in [None, Some("a".repeat(64))] {
        let mut bad = original.clone();
        bad.relation_fingerprint = fingerprint;
        assert!(bad
            .validate_external_test_training_authority(Some(expected), Some(expected), folds)
            .is_err());
        let mut bad_map = envelopes.clone();
        *bad_map.values_mut().next().unwrap() = bad;
        assert!(
            preflight_loaded_predictor_replay(&package, &request, &bad_map)
                .unwrap_err()
                .to_string()
                .contains("external_test training relations do not match owner authority")
        );
    }
    let mut v1 = envelopes.clone();
    for envelope in v1.values_mut() {
        envelope.schema_version = 1;
        envelope.predict_cohort = None;
    }
    preflight_loaded_predictor_replay(&package, &request, &v1).unwrap();
    let mut inference = envelopes.clone();
    for envelope in inference.values_mut() {
        let cohort = envelope.predict_cohort.as_mut().unwrap();
        cohort.role = PredictCohortRole::Inference;
        cohort.target_content_fingerprint = None;
        cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
        envelope.target_content_fingerprint = None;
        envelope.coordinator_relations = Some(cohort.relations.clone());
        envelope.relation_fingerprint = Some(cohort.relations.fingerprint().unwrap());
    }
    preflight_loaded_predictor_replay(&package, &request, &inference).unwrap();
}

#[test]
fn cv_fold_sample_origin_and_target_missing_are_refused() {
    let (package, request, envelopes) = inputs();
    let original = envelopes.values().next().unwrap();
    let expected = original.relation_fingerprint.as_deref().unwrap();
    let mut folds = package.effective_plan.fold_set.clone().unwrap();
    let mut cohort = original.predict_cohort.clone().unwrap();
    let missing = cohort.physical_sample_ids[0].clone();
    folds.target_missing_sample_ids.push(missing);
    folds.validate().unwrap();
    let mut envelope = original.clone();
    assert!(envelope
        .validate_external_test_training_authority(Some(expected), Some(expected), Some(&folds))
        .unwrap_err()
        .to_string()
        .contains("target-missing"));
    folds.target_missing_sample_ids.clear();
    for origin in [false, true] {
        let mut relations = unrelated();
        if origin {
            relations.records[0].origin_sample_id = Some(folds.sample_ids[0].clone());
        } else {
            relations.records[0].sample_id = folds.sample_ids[0].clone();
        }
        cohort = PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            relations,
            cohort.target_names.clone(),
            cohort.data_content_fingerprint.clone(),
            cohort.target_content_fingerprint.clone(),
        )
        .unwrap();
        envelope.predict_cohort = Some(cohort.clone());
        assert_eq!(
            envelope
                .validate_external_test_training_authority(
                    Some(expected),
                    Some(expected),
                    Some(&folds)
                )
                .unwrap_err()
                .to_string(),
            DagMlError::CampaignValidation(format!(
                "external_test predict cohort overlaps CV fold sample or origin `{}`",
                folds.sample_ids[0]
            ))
            .to_string()
        );
        // The real replay path first performs generic envelope validation;
        // the genuine b1 relation universe already contains this fold ID.
        let mut replay_envelopes = envelopes.clone();
        *replay_envelopes.values_mut().next().unwrap() = envelope.clone();
        for phase in [Phase::Predict, Phase::Explain] {
            let mut current = request.clone();
            current.phase = phase;
            current.request_fingerprint = current.compute_fingerprint().unwrap();
            let error = preflight_loaded_predictor_replay(&package, &current, &replay_envelopes)
                .unwrap_err()
                .to_string();
            assert_eq!(
                error,
                DagMlError::CampaignValidation(format!(
                    "external_test predict cohort overlaps CV relation identity closure `{}`",
                    folds.sample_ids[0]
                ))
                .to_string(),
                "{phase:?}"
            );
        }
    }
}

#[test]
fn v3_actual_child_runtime_requirements_equal_target_relation() {
    let child = PortableRefitPackageV3::from_json(CHILD).unwrap();
    let bundle = child.outcome.to_runtime_replay_bundle().unwrap();
    assert!(!bundle.data_requirements.is_empty());
    for requirement in &bundle.data_requirements {
        assert_eq!(
            requirement.relation_fingerprint.as_deref(),
            Some(
                child
                    .outcome
                    .provenance
                    .target_relation_fingerprint
                    .as_str()
            )
        );
    }
    let (_, mut request, prototype) = inputs();
    let relations: SampleRelationSet = serde_json::from_str(TARGET_RELATIONS).unwrap();
    let template = prototype.values().next().unwrap();
    let envelopes: BTreeMap<_, _> = bundle
        .data_requirements
        .iter()
        .map(|requirement| {
            let mut envelope = template.clone();
            envelope.schema_fingerprint = requirement.schema_fingerprint.clone();
            envelope.plan_fingerprint = requirement.plan_fingerprint.clone();
            envelope.relation_fingerprint = Some(relations.fingerprint().unwrap());
            envelope.coordinator_relations = Some(relations.clone());
            (requirement.key(), envelope)
        })
        .collect();
    request.source_outcome_fingerprint = child.outcome.outcome_fingerprint.clone();
    request.data_envelope_keys = envelopes.keys().cloned().collect();
    request.output_binding_ids = child
        .outcome
        .output_bindings
        .iter()
        .map(|binding| binding.binding_id.clone())
        .collect();
    request.output_binding_ids.sort();
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    preflight_loaded_portable_refit_replay_v3(&child, &request, &envelopes).unwrap();
    for mutation in 0..4 {
        let mut bad = envelopes.clone();
        for envelope in bad.values_mut() {
            match mutation {
                0 => wrong_set(envelope, true),
                1 => wrong_set(envelope, false),
                2 => envelope.relation_fingerprint = None,
                _ => envelope.relation_fingerprint = Some("a".repeat(64)),
            }
        }
        for phase in [Phase::Predict, Phase::Explain] {
            let mut current = request.clone();
            current.phase = phase;
            current.request_fingerprint = current.compute_fingerprint().unwrap();
            let error =
                preflight_loaded_portable_refit_replay_v3(&child, &current, &bad).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("external_test training relations do not match owner authority"),
                "mutation {mutation}, {phase:?}: {error}"
            );
        }
    }
}

#[test]
fn attached_and_loaded_execution_refuse_before_callbacks() {
    use std::collections::BTreeSet;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    struct Controller {
        id: ControllerId,
        calls: Arc<AtomicUsize>,
    }
    impl RuntimeController for Controller {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }
        fn invoke(&self, _: &NodeTask) -> Result<NodeResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("unexpected callback".into()))
        }
        fn hydrate_artifact_payload(
            &self,
            _: &ArtifactMaterializationRequest,
            _: &StateBytes,
        ) -> Result<HandleRef> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("unexpected callback".into()))
        }
    }
    struct Provider(Arc<AtomicUsize>);
    impl RuntimeDataProvider for Provider {
        fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("unexpected callback".into()))
        }
        fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("unexpected callback".into()))
        }
    }
    struct Store(Arc<AtomicUsize>);
    impl RuntimeArtifactStore for Store {
        fn materialize(&self, _: &ArtifactMaterializationRequest) -> Result<HandleRef> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("unexpected callback".into()))
        }
    }
    let source = TrainingOutcome::from_json(OUTCOME).unwrap();
    let (package, request, original_envelopes) = inputs();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut controllers = RuntimeControllerRegistry::new();
    for id in package
        .effective_plan
        .node_plans
        .values()
        .map(|node| node.controller_id.clone())
        .collect::<BTreeSet<_>>()
    {
        controllers
            .register(Box::new(Controller {
                id,
                calls: calls.clone(),
            }))
            .unwrap();
    }
    let provider = Provider(calls.clone());
    let store = Store(calls.clone());
    let loaded = LoadedPredictor::<HandleRef>::new(package, BTreeMap::new()).unwrap();
    for mutation in 0..4 {
        let mut envelopes = original_envelopes.clone();
        for envelope in envelopes.values_mut() {
            match mutation {
                0 => wrong_set(envelope, true),
                1 => wrong_set(envelope, false),
                2 => envelope.relation_fingerprint = None,
                _ => envelope.relation_fingerprint = Some("a".repeat(64)),
            }
            envelope.validate().unwrap();
        }
        for phase in [Phase::Predict, Phase::Explain] {
            let mut current = request.clone();
            current.phase = phase;
            current.request_fingerprint = current.compute_fingerprint().unwrap();
            if phase == Phase::Predict {
                // The saved b1 outcome declares only PREDICT replayable.
                let attached = execute_attached_training_replay(AttachedTrainingReplayInput {
                    source: &source,
                    request: &current,
                    outcome_id: "outcome:authority:attached".into(),
                    run_id: RunId::new("run:authority:attached").unwrap(),
                    controllers: &controllers,
                    data_provider: &provider,
                    artifact_store: &store,
                    data_envelopes: &envelopes,
                    warnings: Vec::new(),
                    diagnostics: BTreeMap::new(),
                })
                .unwrap_err();
                assert!(attached
                    .to_string()
                    .contains("external_test training relations do not match owner authority"));
            }
            let detached = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
                predictor: &loaded,
                request: &current,
                outcome_id: "outcome:authority:loaded".into(),
                run_id: RunId::new("run:authority:loaded").unwrap(),
                controllers: &controllers,
                data_provider: &provider,
                data_envelopes: &envelopes,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .unwrap_err();
            assert!(detached
                .to_string()
                .contains("external_test training relations do not match owner authority"));
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
    }

    // This saved producer artifact really declares EXPLAIN. Its producer is a
    // synthetic host; the callback traps below only measure refusal timing.
    let explain_source = TrainingOutcome::from_json(include_str!(
        "fixtures/methods/multi_output_target_claims/explain/outcome.json"
    ))
    .unwrap();
    assert!(explain_source.replayable_phases.contains(&Phase::Explain));
    let mut explain_request: TrainingReplayRequest = serde_json::from_str(include_str!(
        "fixtures/methods/multi_output_target_claims/shared/request.json"
    ))
    .unwrap();
    explain_request.source_outcome_fingerprint = explain_source.outcome_fingerprint.clone();
    explain_request.phase = Phase::Explain;
    explain_request.request_fingerprint = explain_request.compute_fingerprint().unwrap();
    let mut explain_envelopes: BTreeMap<String, ExternalDataPlanEnvelope> = serde_json::from_str(
        include_str!("fixtures/methods/multi_output_target_claims/shared/envelopes.json"),
    )
    .unwrap();
    for envelope in explain_envelopes.values_mut() {
        let old = envelope.predict_cohort.take().unwrap();
        envelope.predict_cohort = Some(
            PredictCohort::from_relations(
                PredictCohortRole::ExternalTest,
                old.relations,
                vec!["protein".into(), "fat".into()],
                old.data_content_fingerprint,
                Some("d".repeat(64)),
            )
            .unwrap(),
        );
        let relations: SampleRelationSet = serde_json::from_str(include_str!(
            "fixtures/methods/multi_output_target_claims/shared/training-relations.json"
        ))
        .unwrap();
        let requirement = explain_source
            .execution_bundle
            .data_requirements
            .iter()
            .find(|requirement| requirement.key() == explain_request.data_envelope_keys[0])
            .unwrap();
        assert_eq!(
            Some(relations.fingerprint().unwrap()),
            requirement.relation_fingerprint
        );
        envelope.relation_fingerprint = requirement.relation_fingerprint.clone();
        envelope.coordinator_relations = Some(relations);
        envelope.validate().unwrap();
    }
    let explain_package = PortablePredictorPackage::from_json(include_str!(
        "fixtures/methods/multi_output_target_claims/explain/package.json"
    ))
    .unwrap();
    preflight_loaded_predictor_replay(&explain_package, &explain_request, &explain_envelopes)
        .unwrap();
    let mut explain_controllers = RuntimeControllerRegistry::new();
    for id in explain_source
        .effective_plan
        .node_plans
        .values()
        .map(|node| node.controller_id.clone())
        .collect::<BTreeSet<_>>()
    {
        explain_controllers
            .register(Box::new(Controller {
                id,
                calls: calls.clone(),
            }))
            .unwrap();
    }
    for mutation in 0..4 {
        let mut bad = explain_envelopes.clone();
        for envelope in bad.values_mut() {
            match mutation {
                0 => wrong_set(envelope, true),
                1 => wrong_set(envelope, false),
                2 => envelope.relation_fingerprint = None,
                _ => envelope.relation_fingerprint = Some("a".repeat(64)),
            }
            envelope.validate().unwrap();
        }
        let error = execute_attached_training_replay(AttachedTrainingReplayInput {
            source: &explain_source,
            request: &explain_request,
            outcome_id: "outcome:authority:explain".into(),
            run_id: RunId::new("run:authority:explain").unwrap(),
            controllers: &explain_controllers,
            data_provider: &provider,
            artifact_store: &store,
            data_envelopes: &bad,
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        })
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("external_test training relations do not match owner authority"));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
    let child = PortableRefitPackageV3::from_json(CHILD).unwrap();
    let bundle = child.outcome.to_runtime_replay_bundle().unwrap();
    let (_, mut child_request, prototype) = inputs();
    let child_envelopes: BTreeMap<_, _> = bundle
        .data_requirements
        .iter()
        .map(|requirement| {
            let mut envelope = prototype.values().next().unwrap().clone();
            envelope.schema_fingerprint = requirement.schema_fingerprint.clone();
            envelope.plan_fingerprint = requirement.plan_fingerprint.clone();
            let relations: SampleRelationSet = serde_json::from_str(TARGET_RELATIONS).unwrap();
            assert_eq!(
                Some(relations.fingerprint().unwrap()),
                requirement.relation_fingerprint
            );
            envelope.relation_fingerprint = requirement.relation_fingerprint.clone();
            envelope.coordinator_relations = Some(relations);
            envelope.validate().unwrap();
            (requirement.key(), envelope)
        })
        .collect();
    child_request.source_outcome_fingerprint = child.outcome.outcome_fingerprint.clone();
    child_request.data_envelope_keys = child_envelopes.keys().cloned().collect();
    child_request.output_binding_ids = child
        .outcome
        .output_bindings
        .iter()
        .map(|binding| binding.binding_id.clone())
        .collect();
    child_request.output_binding_ids.sort();
    child_request.request_fingerprint = child_request.compute_fingerprint().unwrap();
    preflight_loaded_portable_refit_replay_v3(&child, &child_request, &child_envelopes).unwrap();
    let mut child_controllers = RuntimeControllerRegistry::new();
    for id in child
        .outcome
        .effective_plan
        .node_plans
        .values()
        .map(|node| node.controller_id.clone())
        .collect::<BTreeSet<_>>()
    {
        child_controllers
            .register(Box::new(Controller {
                id,
                calls: calls.clone(),
            }))
            .unwrap();
    }
    for mutation in 0..4 {
        let mut bad = child_envelopes.clone();
        for envelope in bad.values_mut() {
            match mutation {
                0 => wrong_set(envelope, true),
                1 => wrong_set(envelope, false),
                2 => envelope.relation_fingerprint = None,
                _ => envelope.relation_fingerprint = Some("a".repeat(64)),
            }
            envelope.validate().unwrap();
        }
        for phase in [Phase::Predict, Phase::Explain] {
            child_request.phase = phase;
            child_request.request_fingerprint = child_request.compute_fingerprint().unwrap();
            let error = execute_loaded_portable_refit_replay_v3(LoadedPortableRefitReplayInputV3 {
                package: &child,
                request: &child_request,
                outcome_id: "outcome:authority:child".into(),
                run_id: RunId::new("run:authority:child").unwrap(),
                controllers: &child_controllers,
                data_provider: &provider,
                data_envelopes: &bad,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .unwrap_err();
            assert!(error
                .to_string()
                .contains("external_test training relations do not match owner authority"));
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
    }
}

#[test]
fn absent_b1_requirement_is_refused_by_owner_before_replay_authority() {
    let (mut package, request, envelopes) = inputs();
    package.execution_bundle.data_requirements[0].relation_fingerprint = None;
    // This is an invalid package, not a successful construction of a replayable
    // owner artifact with no requirement fingerprint. Compare the actual
    // preflight refusal with the owner's own validation, including its ordering.
    let owner_error = package.validate().unwrap_err().to_string();
    let replay_error = preflight_loaded_predictor_replay(&package, &request, &envelopes)
        .unwrap_err()
        .to_string();
    assert_eq!(replay_error, owner_error);
}

#[test]
fn editing_b1_folds_is_not_a_valid_target_missing_owner_artifact() {
    let (mut package, request, envelopes) = inputs();
    let id = envelopes
        .values()
        .next()
        .unwrap()
        .predict_cohort
        .as_ref()
        .unwrap()
        .physical_sample_ids[0]
        .clone();
    let folds = package.effective_plan.fold_set.as_mut().unwrap();
    assert!(folds.target_missing_sample_ids.is_empty());
    folds.target_missing_sample_ids.push(id);
    folds.validate().unwrap();
    // The saved plan/outcome is fingerprint-bound. A valid target-missing
    // replay needs a newly produced owner package, not this edited package.
    let owner_error = package.validate().unwrap_err().to_string();
    let replay_error = preflight_loaded_predictor_replay(&package, &request, &envelopes)
        .unwrap_err()
        .to_string();
    assert_eq!(replay_error, owner_error);
}
