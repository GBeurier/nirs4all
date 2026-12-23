#[path = "../../../rust/nirs4all/tests/support/methods.rs"]
mod methods_support;

use super::*;
use dag_ml_core::*;
use nirs4all::methods::{
    build_native_predictor_facets, methods_estimator_host_controller_specs,
    methods_native_controller_ids, METHODS_NATIVE_REGRESSION_CONTROLLER, METHODS_PLS_CONTROLLER_ID,
    METHODS_RIDGE_CONTROLLER_ID,
};
const REQUEST_FIXTURE: &str = include_str!("training_request_refit.v1.json");
#[test]
fn portable_methods_lanes_allow_only_native_methods_controllers() {
    let native = methods_native_controller_ids()
        .into_iter()
        .map(|id| id.as_str().to_string())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        native,
        BTreeSet::from(
            [
                METHODS_NATIVE_REGRESSION_CONTROLLER,
                METHODS_PLS_CONTROLLER_ID,
                METHODS_RIDGE_CONTROLLER_ID,
                "controller:n4m.transformer",
                "controller:n4m.selector",
                "controller:n4m.regressor",
                "controller:n4m.classifier",
                "controller:n4m.sample_filter",
                "controller:n4m.augmenter",
            ]
            .map(str::to_string)
        )
    );
    // PLAN-only splitters and host controllers cannot replay a prediction.
    for refused in ["controller:n4m.splitter", "controller:test.host"] {
        assert!(!native.contains(refused), "{refused}");
    }
}

#[test]
fn methods_training_views_follow_scheduler_identities_not_host_positions() {
    let dataset = NumericView {
        y_validity_masks: Some(vec![vec![false], vec![true], vec![true]]),
        sample_ids: vec![
            SampleId::new("sample:a").unwrap(),
            SampleId::new("sample:b").unwrap(),
            SampleId::new("sample:c").unwrap(),
        ],
        x: NumericMatrix {
            values: vec![1.0, 2.0, 3.0],
            rows: 3,
            cols: 1,
        },
        y: Some(NumericMatrix {
            values: vec![10.0, 20.0, 30.0],
            rows: 3,
            cols: 1,
        }),
        target_names: vec!["protein".to_string()],
    };
    let indices = dataset
        .sample_ids
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let selected_ids = ["sample:c", "sample:a"].map(|id| SampleId::new(id).unwrap());
    let selected = SelectedRows::resolve(&dataset, &indices, Some(&selected_ids), "test")
        .unwrap()
        .materialize();
    assert_eq!(selected.sample_ids, selected_ids);
    assert_eq!(
        selected.y_validity_masks,
        Some(vec![vec![true], vec![false]])
    );
    assert_eq!(selected.x.values, vec![3.0, 1.0]);
    assert_eq!(selected.y.unwrap().values, vec![30.0, 10.0]);

    let absent = [SampleId::new("sample:absent").unwrap()];
    let error = SelectedRows::resolve(&dataset, &indices, Some(&absent), "test")
        .err()
        .unwrap();
    assert!(error.to_string().contains("absent from its attested input"));
}

#[test]
fn strict_methods_terminal_public_native_types_reject_object_new_and_rebinding() {
    Python::initialize();
    Python::attach(|py| {
        let object = py.import("builtins").unwrap().getattr("object").unwrap();
        let object_new = object.getattr("__new__").unwrap();
        assert!(
            object_new
                .call1((py.get_type::<MethodsTerminalPredictionReceipt>(),))
                .is_err(),
            "object.__new__ must not construct a public terminal receipt"
        );
        assert!(
            object_new
                .call1((py.get_type::<MethodsTerminalPredictionResult>(),))
                .is_err(),
            "object.__new__ must not construct a public terminal result"
        );

        let receipt = Py::new(
            py,
            MethodsTerminalPredictionReceipt {
                json: r#"{"schema_version":1}"#.to_string(),
                terminal_run_id: "run:strict.methods:methods-terminal-predict".to_string(),
                receipt_fingerprint: "f".repeat(64),
            },
        )
        .unwrap();
        assert!(
            object
                .getattr("__setattr__")
                .unwrap()
                .call1((
                    receipt.bind(py),
                    "terminal_run_id",
                    "run:forged:methods-terminal-predict",
                ))
                .is_err(),
            "object.__setattr__ must not rebind a public terminal receipt"
        );
    });
}

#[test]
fn strict_methods_terminal_preflight_rejects_v2_ids_port_and_labels_before_runtime() {
    let fixture = strict_methods_terminal_fixture();
    Python::initialize();
    Python::attach(|_| {
        parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect("the bounded one-node PLS fixture preflights without libn4m");

        let mut pipeline_request: TrainingRequest =
            serde_json::from_str(&fixture.request_json).unwrap();
        pipeline_request.graph.nodes[0].params.insert(
            "pipeline".to_string(),
            serde_json::json!({
                "schema_version": 1,
                "pipeline_type": "n4m.snv_savgol_smooth.v1",
                "savgol_window": 3,
                "savgol_poly_degree": 2,
            }),
        );
        pipeline_request.request_fingerprint = "0".repeat(64);
        pipeline_request.request_fingerprint = pipeline_request.compute_fingerprint().unwrap();
        parse_strict_methods_terminal_facade_inputs(
            &serde_json::to_string(&pipeline_request).unwrap(),
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect("the exact native SNV -> SG smooth -> PLS block preflights");

        pipeline_request.graph.nodes[0]
            .params
            .get_mut("pipeline")
            .unwrap()["savgol_window"] = serde_json::json!(4);
        pipeline_request.request_fingerprint = "0".repeat(64);
        pipeline_request.request_fingerprint = pipeline_request.compute_fingerprint().unwrap();
        let error = parse_strict_methods_terminal_facade_inputs(
            &serde_json::to_string(&pipeline_request).unwrap(),
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("the strict facade refuses an unsupported native pipeline block");
        assert!(error.to_string().contains("parameters outside native PLS"));

        let mut bad_ids: serde_json::Value =
            serde_json::from_str(&fixture.predict_input_json).unwrap();
        bad_ids["sample_ids"][0] = serde_json::json!("sample:substituted");
        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &serde_json::to_string(&bad_ids).unwrap(),
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("PREDICT rows must carry the exact V2 cohort IDs");
        assert!(error.to_string().contains("non-matching IDs"));

        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            r#"{"node_id":"model:base","port":"probability"}"#,
            "[]",
            "{}",
        )
        .expect_err("only the native PLS oof terminal port is accepted");
        assert!(error.to_string().contains("terminal port"));

        let mut v1: serde_json::Value =
            serde_json::from_str(&fixture.predict_envelope_json).unwrap();
        v1["schema_version"] = serde_json::json!(1);
        v1.as_object_mut().unwrap().remove("predict_cohort");
        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &serde_json::to_string(&v1).unwrap(),
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("terminal PREDICT requires the separately attested V2 cohort");
        assert!(error
            .to_string()
            .contains("requires external data-plan envelope V2"));

        let mut labels: serde_json::Value =
            serde_json::from_str(&fixture.predict_input_json).unwrap();
        labels["y"] = serde_json::json!([[1.0], [2.0]]);
        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &serde_json::to_string(&labels).unwrap(),
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("the X-only boundary must reject a y payload");
        assert!(error.to_string().contains("unknown field `y`"));

        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            r#"["caller metadata is outside the strict facade"]"#,
            "{}",
        )
        .expect_err("caller diagnostics must not widen the closed facade");
        assert!(error
            .to_string()
            .contains("warnings or diagnostics metadata"));

        let mut external_oof: TrainingRequest =
            serde_json::from_str(&fixture.request_json).unwrap();
        external_oof.options.selection.stacking_fit_contract =
            Some(dag_ml_core::StackingFitContract {
                meta_training_features: dag_ml_core::MetaTrainingFeatures::Oof,
                inference_features: dag_ml_core::InferenceFeatures::RefitBasePredictions,
                selection_protocol: dag_ml_core::SelectionProtocol::Nested,
                meta_row_domain: dag_ml_core::MetaRowDomain::Sample,
                final_reduction_id: None,
                unsafe_allow_reuse_oof: false,
            });
        external_oof.request_fingerprint = "0".repeat(64);
        external_oof.request_fingerprint = external_oof.compute_fingerprint().unwrap();
        let error = parse_strict_methods_terminal_facade_inputs(
            &serde_json::to_string(&external_oof).unwrap(),
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("external OOF stacking requirements must not enter native CV");
        assert!(error.to_string().contains("non-internal-OOF selection"));

        let mut callback_capability: TrainingRequest =
            serde_json::from_str(&fixture.request_json).unwrap();
        callback_capability.controller_manifests[0]
            .capabilities
            .insert(ControllerCapability::NeedsPythonGil);
        callback_capability.request_fingerprint = "0".repeat(64);
        callback_capability.request_fingerprint =
            callback_capability.compute_fingerprint().unwrap();
        let error = parse_strict_methods_terminal_facade_inputs(
            &serde_json::to_string(&callback_capability).unwrap(),
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("a callback/GIL controller capability must not enter native CV");
        assert!(error.to_string().contains("callback/GIL"));

        let mut cohort_metadata = fixture.predict_envelope.clone();
        let cohort = cohort_metadata.predict_cohort.as_mut().unwrap();
        cohort.relations.records[0]
            .metadata
            .insert("site".to_string(), serde_json::json!("lab-a"));
        cohort.relation_fingerprint = cohort.relations.fingerprint().unwrap();
        cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
        cohort_metadata.validate().unwrap();
        let error = parse_strict_methods_terminal_facade_inputs(
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &serde_json::to_string(&cohort_metadata).unwrap(),
            &fixture.predict_input_json,
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect_err("a valid V2 cohort must still reject metadata before native execution");
        assert!(error
            .to_string()
            .contains("PREDICT cohort relation metadata"));
    });
}

#[test]
fn strict_methods_terminal_identity_and_width_refuse_before_native_runtime() {
    let fixture = strict_methods_terminal_fixture();
    let missing_library = "/strict-methods-sentinel/no-libn4m.so";
    Python::initialize();
    Python::attach(|py| {
        let invoke = |outcome_id: &str,
                      run_id: &str,
                      bundle_id: &str,
                      package_id: &str,
                      predict_envelope_json: &str,
                      predict_input_json: &str| {
            execute_methods_cv_refit_terminal_predict_json(
                py,
                &fixture.request_json,
                &fixture.training_envelopes_json,
                &fixture.relations_json,
                &fixture.influence_json,
                &fixture.methods_inputs_json,
                predict_envelope_json,
                predict_input_json,
                missing_library,
                outcome_id,
                run_id,
                bundle_id,
                package_id,
                &fixture.selector_json,
                "[]",
                "{}",
            )
            .expect_err("hostile preflight input must stop before libn4m configuration")
            .to_string()
        };
        let assert_no_native = |error: &str| {
            assert!(
                !error.contains("libn4m") && !error.contains("strict-methods-sentinel"),
                "preflight must fail before native runtime configuration, got: {error}"
            );
        };

        let error = invoke(
            "outcome:strict.methods",
            "run/invalid",
            "bundle:strict.methods",
            "package:strict.methods",
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
        );
        assert!(error.contains("identifier"));
        assert_no_native(&error);

        let error = invoke(
            "outcome:strict.methods",
            "run:strict.methods",
            "bundle/invalid",
            "package:strict.methods",
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
        );
        assert!(error.contains("identifier"));
        assert_no_native(&error);

        let error = invoke(
            "outcome/invalid",
            "run:strict.methods",
            "bundle:strict.methods",
            "package:strict.methods",
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
        );
        assert!(error.contains("outcome_id"));
        assert_no_native(&error);

        let error = invoke(
            "outcome:strict.methods",
            "run:strict.methods",
            "bundle:strict.methods",
            "package/invalid",
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
        );
        assert!(error.contains("package_id"));
        assert_no_native(&error);

        let derived_too_long_run_id = "r".repeat(128);
        let error = invoke(
            "outcome:strict.methods",
            &derived_too_long_run_id,
            "bundle:strict.methods",
            "package:strict.methods",
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
        );
        assert!(error.contains("longer than 128 bytes"));
        assert_no_native(&error);

        let mut wide_predict_input = fixture.predict_input.clone();
        wide_predict_input["x"] = serde_json::json!([[5.0, 0.0, 9.0], [6.0, 1.0, 8.0]]);
        let wide_matrix = NumericMatrix {
            values: vec![5.0, 0.0, 9.0, 6.0, 1.0, 8.0],
            rows: 2,
            cols: 3,
        };
        let wide_fingerprint = numeric_predict_feature_content_fingerprint(&wide_matrix).unwrap();
        let mut wide_predict_envelope = fixture.predict_envelope.clone();
        wide_predict_envelope.data_content_fingerprint = Some(wide_fingerprint.clone());
        let cohort = wide_predict_envelope.predict_cohort.as_mut().unwrap();
        cohort.data_content_fingerprint = wide_fingerprint;
        cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
        wide_predict_envelope.validate().unwrap();
        let error = invoke(
            "outcome:strict.methods",
            "run:strict.methods",
            "bundle:strict.methods",
            "package:strict.methods",
            &serde_json::to_string(&wide_predict_envelope).unwrap(),
            &serde_json::to_string(&wide_predict_input).unwrap(),
        );
        assert!(error.contains("feature-width compatibility"));
        assert_no_native(&error);
    });
}

/// The W1 no-callback Methods lane trains, selects and refits an n4m
/// role chain (SNV -> CPPLS) through the manifest-derived role
/// controllers, capturing one durable N4ME state per fitted node.
#[test]
fn methods_training_runs_n4m_role_chain_with_n4me_refit_states() {
    if !methods_support::available() {
        return;
    }
    let library_path = std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap();
    let runtime = runtime_from_source(std::path::Path::new(&library_path)).unwrap();
    let registry = dag_ml_core::derive_host_controller_registry(
        &methods_estimator_host_controller_specs(&runtime).unwrap(),
    )
    .unwrap();

    let mut request: TrainingRequest = serde_json::from_str(REQUEST_FIXTURE).unwrap();
    request.campaign.generation = GenerationSpec::default();
    for node in &mut request.graph.nodes {
        let (method_id, extra) = match node.id.as_str() {
            "transform:snv" => ("preprocessing.scatter.snv", None),
            _ => (
                "models.pls.cppls",
                Some(("n_components", serde_json::json!(1))),
            ),
        };
        node.operator = Some(serde_json::json!({"ref": format!("n4m:{method_id}")}));
        node.params = BTreeMap::from([("method_id".to_string(), serde_json::json!(method_id))]);
        node.params
            .extend(extra.map(|(name, value)| (name.to_string(), value)));
    }
    for shape in request.campaign.shape_plans.values_mut() {
        shape.augmentation_policy.sample_scope = dag_ml_core::AugmentationScope::None;
        shape.augmentation_policy.feature_scope = dag_ml_core::AugmentationScope::None;
    }
    // The chain head reads the data binding; the model reads its output.
    let mut bindings = request
        .campaign
        .data_bindings
        .remove(&NodeId::new("model:base").unwrap())
        .unwrap();
    bindings[0].node_id = NodeId::new("transform:snv").unwrap();
    bindings[0].view_policy.include_augmented_train = false;
    request
        .campaign
        .data_bindings
        .insert(NodeId::new("transform:snv").unwrap(), bindings);
    request.controller_manifests = ["controller:n4m.regressor", "controller:n4m.transformer"]
        .into_iter()
        .map(|id| {
            registry
                .get(&dag_ml_core::ControllerId::new(id).unwrap())
                .unwrap()
                .clone()
        })
        .collect();
    request.options.scheduler.kind = dag_ml_core::TrainingSchedulerKind::Sequential;
    request.options.scheduler.backend = None;
    request.options.scheduler.workers = 1;
    request.options.selection.required_metric_level = Some(PredictionLevel::Sample);
    request.options.selection.evaluation_scope = Some(EvaluationScope::Oof);
    request.options.resources.cpu_threads = 1;
    request.options.resources.memory_bytes = None;
    request.options.resources.wall_time_ms = None;
    request.options.artifacts.cv_artifacts = CvArtifactRetention::Discard;
    request.options.artifacts.prediction_caches = dag_ml_core::PredictionCacheRetention::Discard;
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::PortableRequired;

    let relations = SampleRelationSet {
        records: (1..=4)
            .map(|index| {
                SampleRelation::new(
                    ObservationId::new(format!("observation:{index}")).unwrap(),
                    sample(&format!("sample:{index}")),
                )
            })
            .collect(),
    };
    let binding = request
        .campaign
        .data_bindings
        .values_mut()
        .next()
        .unwrap()
        .first_mut()
        .unwrap();
    binding.relation_fingerprint = Some(relations.fingerprint().unwrap());
    let envelope = envelope(binding, &request.data_identities[0], relations.clone());
    request.data_identities =
        vec![TrainingDataIdentity::from_binding_envelope(binding, &envelope).unwrap()];
    request.request_fingerprint = "0".repeat(64);
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let projection = request.project().unwrap();
    let influence = influence_manifest(&request, &projection, &relations);
    let methods_inputs = serde_json::json!({
        "transform:snv.x": {
            "sample_ids": ["sample:1", "sample:2", "sample:3", "sample:4"],
            "x": [
                [1.0, 0.2, 0.7, 0.1], [2.0, 1.1, 0.3, 0.9],
                [3.0, 0.4, 1.8, 0.2], [4.0, 1.7, 0.6, 1.4]
            ],
            "y": [[1.0], [2.0], [3.0], [4.0]],
            "target_names": ["protein"]
        }
    });

    Python::initialize();
    Python::attach(|py| {
        let result = execute_methods_training_json(
            py,
            &serde_json::to_string(&request).unwrap(),
            &serde_json::to_string(&BTreeMap::from([("transform:snv.x".to_string(), envelope)]))
                .unwrap(),
            &serde_json::to_string(&relations).unwrap(),
            &serde_json::to_string(&influence).unwrap(),
            &methods_inputs.to_string(),
            &library_path.to_string_lossy(),
            "outcome:n4m.roles",
            "run:n4m.roles",
            "bundle:n4m.roles",
            "[]",
            "{}",
        )
        .expect("an n4m role chain trains natively without a Python callback");
        let bundle = &result.outcome.execution_bundle;
        let records = bundle
            .refit_artifacts
            .iter()
            .map(|record| {
                (
                    record.node_id.as_str(),
                    record.controller_id.as_str(),
                    record.artifact.kind.as_str(),
                )
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(
            records,
            BTreeSet::from([
                ("model:base", "controller:n4m.regressor", "n4m_estimator"),
                (
                    "transform:snv",
                    "controller:n4m.transformer",
                    "n4m_estimator"
                ),
            ])
        );
        for record in &bundle.refit_artifacts {
            assert!(bundle
                .raw_artifact_payloads
                .contains_key(&record.artifact.id));
        }
        result
            .outcome
            .to_portable_predictor_package(
                "package:n4m.roles",
                FittedArtifactMode::PortableRequired,
                ArtifactLoadMode::NativePortable,
            )
            .expect("N4ME states make the role chain a native portable package");
    });
}

#[test]
fn strict_methods_terminal_facade_reuses_refit_artifact_and_exports_replayable_v2() {
    if !methods_support::available() {
        return;
    }
    let library_path = std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap();
    let fixture = strict_methods_terminal_fixture();
    Python::initialize();
    Python::attach(|py| {
        let native_result = execute_methods_cv_refit_terminal_predict_json(
            py,
            &fixture.request_json,
            &fixture.training_envelopes_json,
            &fixture.relations_json,
            &fixture.influence_json,
            &fixture.methods_inputs_json,
            &fixture.predict_envelope_json,
            &fixture.predict_input_json,
            &library_path.to_string_lossy(),
            "outcome:strict.methods",
            "run:strict.methods",
            "bundle:strict.methods",
            "package:strict.methods",
            &fixture.selector_json,
            "[]",
            "{}",
        )
        .expect("native PLS CV/REFIT/terminal-PREDICT succeeds without a Python callback");
        let (terminal_prediction_json, sealed_receipt, package_json, training_result) = {
            let result = native_result.bind(py).borrow();
            (
                result.terminal_prediction_json.clone(),
                result.terminal_receipt.clone_ref(py),
                result.portable_predictor_package_json.clone(),
                result.training_result.clone_ref(py),
            )
        };
        let prediction: serde_json::Value =
            serde_json::from_str(&terminal_prediction_json).unwrap();
        let receipt_json = sealed_receipt.bind(py).borrow().json.clone();
        let receipt: serde_json::Value = serde_json::from_str(&receipt_json).unwrap();
        assert_eq!(prediction["partition"], "final");
        assert_eq!(
            prediction["sample_ids"],
            serde_json::json!(["sample:predict:1", "sample:predict:2"])
        );
        assert_eq!(prediction["target_names"], serde_json::json!(["protein"]));
        assert_eq!(receipt["terminal_node_id"], "model:base");
        assert_eq!(receipt["terminal_port"], "oof");
        assert_eq!(
            receipt["terminal_run_id"],
            "run:strict.methods:methods-terminal-predict"
        );
        assert_eq!(
            sealed_receipt.bind(py).borrow().terminal_run_id,
            "run:strict.methods:methods-terminal-predict"
        );
        assert_eq!(
            sealed_receipt.bind(py).borrow().receipt_fingerprint,
            receipt["receipt_fingerprint"].as_str().unwrap()
        );
        assert_eq!(receipt["refit_artifacts"].as_array().unwrap().len(), 1);

        let receipt_snapshot_value = sealed_receipt.bind(py).call_method0("to_dict").unwrap();
        let receipt_snapshot = receipt_snapshot_value
            .cast::<pyo3::types::PyDict>()
            .unwrap();
        receipt_snapshot
            .set_item("terminal_run_id", "run:forged:methods-terminal-predict")
            .unwrap();
        assert_eq!(
            sealed_receipt.bind(py).borrow().terminal_run_id,
            "run:strict.methods:methods-terminal-predict",
            "a mutable receipt snapshot is explicitly non-attesting"
        );

        let mut mutated_receipt = receipt.clone();
        mutated_receipt["terminal_run_id"] =
            serde_json::json!("run:forged:methods-terminal-predict");
        let error = parse_strict_methods_terminal_receipt_json(
            &serde_json::to_string(&mutated_receipt).unwrap(),
        )
        .expect_err("a changed terminal RunId must invalidate the sealed receipt");
        assert!(error.to_string().contains("fingerprint"));
        let mut extended_receipt = receipt.clone();
        extended_receipt["unattested"] = serde_json::json!(true);
        let error = parse_strict_methods_terminal_receipt_json(
            &serde_json::to_string(&extended_receipt).unwrap(),
        )
        .expect_err("a receipt with an extra field cannot enter the closed schema");
        assert!(error.to_string().contains("closed schema"));

        let object = py.import("builtins").unwrap().getattr("object").unwrap();
        let set_attribute = object.getattr("__setattr__").unwrap();
        let forged_receipt = Py::new(
            py,
            MethodsTerminalPredictionReceipt {
                json: receipt_json.clone(),
                terminal_run_id: "run:forged:methods-terminal-predict".to_string(),
                receipt_fingerprint: "0".repeat(64),
            },
        )
        .unwrap();
        assert!(
            set_attribute
                .call1((
                    native_result.bind(py),
                    "terminal_receipt",
                    forged_receipt.bind(py),
                ))
                .is_err(),
            "object.__setattr__ must not rebind a frozen native terminal result"
        );
        assert!(
            set_attribute
                .call1((
                    sealed_receipt.bind(py),
                    "terminal_run_id",
                    "run:forged:methods-terminal-predict",
                ))
                .is_err(),
            "object.__setattr__ must not mutate a frozen native receipt"
        );

        let package = PortablePredictorPackage::from_json(&package_json).unwrap();
        assert_eq!(
            package.schema_version,
            PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION
        );
        assert!(package.conformal_calibration.is_none());
        assert!(package.conformal_calibration_replay.is_none());
        assert!(package
            .artifact_bindings
            .iter()
            .all(|binding| { binding.load_mode == dag_ml_core::ArtifactLoadMode::NativePortable }));
        let refit_artifact_ids = package
            .execution_bundle
            .refit_artifacts
            .iter()
            .map(|record| record.artifact.id.clone())
            .collect::<BTreeSet<_>>();
        assert_eq!(
            package
                .execution_bundle
                .raw_artifact_payloads
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>(),
            refit_artifact_ids,
            "the terminal facade may hydrate only the Package V2 refit artifact"
        );
        assert!(package
            .execution_bundle
            .raw_artifact_payloads
            .values()
            .all(|payload| !payload.is_empty()));

        // The strict terminal facade leaves CV OOF cache payloads
        // ephemeral. Native facets preserve that absence and the exact
        // terminal outcome/package without persisting the sealed receipt.
        let source_outcome = training_result.bind(py).borrow().outcome.clone();
        let source_outcome_json = serialize_json(&source_outcome).unwrap();
        let source_outcome_fingerprint = source_outcome.outcome_fingerprint.clone();
        let source_package_fingerprint = package.package_fingerprint.clone();
        assert!(source_outcome.portable_prediction_caches.is_none());
        assert!(source_outcome
            .execution_bundle
            .prediction_requirements
            .is_empty());
        assert!(source_outcome.execution_bundle.prediction_caches.is_empty());
        assert!(source_outcome
            .effective_plan
            .graph_plan
            .graph
            .edges
            .iter()
            .all(|edge| !edge.contract.requires_oof));

        let facets =
            build_native_predictor_facets(source_outcome_json.as_bytes(), package_json.as_bytes())
                .expect("strict terminal facets prove absence of retained OOF caches");
        let facets_again =
            build_native_predictor_facets(source_outcome_json.as_bytes(), package_json.as_bytes())
                .expect("strict terminal facet assembly is deterministic");
        assert_eq!(facets.graph, facets_again.graph);
        assert_eq!(facets.members, facets_again.members);
        facets.validate().unwrap();
        assert_eq!(
            facets.members["dagml/result.json"],
            source_outcome_json.as_bytes()
        );
        assert_eq!(facets.members["dagml/model.json"], package_json.as_bytes());
        let reloaded_outcome = TrainingOutcome::from_json(
            std::str::from_utf8(&facets.members["dagml/result.json"]).unwrap(),
        )
        .unwrap();
        assert!(reloaded_outcome.portable_prediction_caches.is_none());
        assert_eq!(
            reloaded_outcome.outcome_fingerprint,
            source_outcome_fingerprint
        );
        assert!(!facets.members.contains_key("dagml/prediction.json"));
        assert!(!facets
            .graph
            .artifacts
            .iter()
            .any(|artifact| artifact.kind == dag_ml_core::ArtifactFacetKind::Prediction));
        assert!(facets.members.keys().all(|path| !path.contains("receipt")));
        assert!(!serde_json::to_string(&facets.graph)
            .unwrap()
            .contains("terminal_receipt"));
        assert_eq!(
            source_outcome.outcome_fingerprint,
            source_outcome_fingerprint
        );
        assert_eq!(package.package_fingerprint, source_package_fingerprint);
        let native_package_json = std::str::from_utf8(&facets.members["dagml/model.json"])
            .unwrap()
            .to_owned();

        let dag_ml = py
            .import("dag_ml")
            .expect("the installed public Python facade imports for the ABI gate");
        let public_training_result = native_result
            .bind(py)
            .getattr("training_result")
            .expect("terminal result exposes the public TrainingResult facade");
        let public_training_result_type = dag_ml.getattr("TrainingResult").unwrap();
        assert!(
            public_training_result
                .getattr("__class__")
                .unwrap()
                .is(&public_training_result_type),
            "terminal result must expose dag_ml.TrainingResult, not _dag_ml.TrainingResult"
        );
        assert_eq!(
            public_training_result
                .getattr("outcome_fingerprint")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            source_outcome_fingerprint
        );
        assert!(public_training_result.getattr("outcome").is_ok());
        assert!(public_training_result.getattr("execution_bundle").is_ok());
        assert!(public_training_result
            .getattr("score_set")
            .unwrap()
            .is_instance_of::<pyo3::types::PyDict>());
        assert!(public_training_result
            .getattr("is_attached")
            .unwrap()
            .extract::<bool>()
            .unwrap());
        object
            .getattr("__setattr__")
            .unwrap()
            .call1((public_training_result, "_native", py.None()))
            .expect("the ordinary TrainingResult view may not alter the terminal result");
        assert_eq!(
            native_result
                .bind(py)
                .getattr("training_result")
                .unwrap()
                .getattr("outcome_fingerprint")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            source_outcome_fingerprint,
            "mutating a detached public TrainingResult view cannot rebind native terminal state"
        );
        assert!(training_result.bind(py).borrow().is_attached().unwrap());
        assert!(training_result.bind(py).borrow().detach().unwrap());
        assert!(!training_result.bind(py).borrow().is_attached().unwrap());

        let mut replay_request = TrainingReplayRequest {
            schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
            request_id: "replay:strict.methods".to_string(),
            source_outcome_fingerprint,
            phase: Phase::Predict,
            data_envelope_keys: vec!["model:base.x".to_string()],
            output_binding_ids: package
                .output_bindings
                .iter()
                .map(|binding| binding.binding_id.clone())
                .collect(),
            request_fingerprint: "0".repeat(64),
        };
        replay_request.request_fingerprint = replay_request.compute_fingerprint().unwrap();
        let replay = execute_loaded_methods_predictor_replay_json(
            py,
            &native_package_json,
            &serde_json::to_string(&replay_request).unwrap(),
            &serde_json::to_string(&BTreeMap::from([(
                "model:base.x".to_string(),
                fixture.predict_envelope,
            )]))
            .unwrap(),
            &serde_json::to_string(&serde_json::json!({
                "model:base.x": fixture.predict_input,
            }))
            .unwrap(),
            &library_path.to_string_lossy(),
            "outcome:strict.methods.replay",
            "run:strict.methods.replay",
            "[]",
            "{}",
        )
        .expect("the Archive V2 Package member replays after TrainingResult cleanup");
        let replay = serde_json::from_str::<dag_ml_core::TrainingReplayOutcome>(&replay).unwrap();
        assert_eq!(replay.phase, Phase::Predict);
        assert!(!replay.outputs.is_empty());
    });
}

#[test]
fn methods_hpo_controller_identity_is_required_and_canonical_before_registration() {
    let absent = BTreeMap::new();
    assert!(methods_hpo_controller_id(&absent).unwrap().is_none());

    let valid = BTreeMap::from([(
        "native_hpo_operation".to_string(),
        serde_json::json!({"study": {"controller_id": "controller:methods.hpo"}}),
    )]);
    assert_eq!(
        methods_hpo_controller_id(&valid).unwrap().unwrap().as_str(),
        "controller:methods.hpo"
    );

    for descriptor in [
        serde_json::json!({}),
        serde_json::json!({"study": {}}),
        serde_json::json!({"study": {"controller_id": "not canonical"}}),
    ] {
        let metadata = BTreeMap::from([("native_hpo_operation".to_string(), descriptor)]);
        assert!(
            methods_hpo_controller_id(&metadata).is_err(),
            "partial or non-canonical Methods HPO descriptor must fail before registration"
        );
    }
}

struct StrictMethodsTerminalFixture {
    request_json: String,
    training_envelopes_json: String,
    relations_json: String,
    influence_json: String,
    methods_inputs_json: String,
    predict_envelope_json: String,
    predict_input_json: String,
    selector_json: String,
    predict_envelope: ExternalDataPlanEnvelope,
    predict_input: serde_json::Value,
}

/// Build the smallest contract accepted by the strict facade.  The helper
/// deliberately starts from the public W1 fixture so request, identity and
/// influence signing stays exercised; it then removes every optional lane
/// the facade refuses (transform, group, generator, metadata and OOF
/// cache) rather than relying on an ad-hoc test-only schema.
fn strict_methods_terminal_fixture() -> StrictMethodsTerminalFixture {
    let mut request: TrainingRequest = serde_json::from_str(REQUEST_FIXTURE).unwrap();
    request
        .graph
        .nodes
        .retain(|node| node.id.as_str() == "model:base");
    request.graph.edges.clear();
    request.graph.metadata.clear();
    let graph_node = request.graph.nodes.first_mut().unwrap();
    graph_node.operator = Some(serde_json::json!({"type": "PLSRegression"}));
    graph_node.params = BTreeMap::from([("n_components".to_string(), serde_json::json!(1))]);
    graph_node.metadata.clear();
    graph_node.seed_label = None;

    request.campaign.generation = GenerationSpec::default();
    request
        .campaign
        .shape_plans
        .retain(|node_id, _| node_id.as_str() == "model:base");
    let shape = request.campaign.shape_plans.values_mut().next().unwrap();
    shape.augmentation_policy.sample_scope = dag_ml_core::AugmentationScope::None;
    shape.augmentation_policy.feature_scope = dag_ml_core::AugmentationScope::None;
    shape.augmentation_policy.unsafe_flags.clear();
    shape.selection_policy.scope = dag_ml_core::FeatureSelectionScope::None;
    shape.selection_policy.allow_schema_mismatch_on_join = false;
    request
        .campaign
        .data_bindings
        .retain(|node_id, _| node_id.as_str() == "model:base");
    let binding = request
        .campaign
        .data_bindings
        .values_mut()
        .next()
        .unwrap()
        .first_mut()
        .unwrap();
    binding.metadata.clear();
    binding.view_policy.include_augmented_train = false;
    binding.view_policy.include_augmented_validation = false;
    binding.view_policy.include_excluded = false;
    binding.view_policy.unsafe_flags.clear();
    request.campaign.branch_view_plans.clear();
    request.campaign.inner_cv = None;
    request.campaign.metadata.clear();
    request.campaign.leakage_policy.split_unit = dag_ml_core::SplitUnit::Sample;
    request.campaign.leakage_policy.require_group_ids = false;
    request.campaign.leakage_policy.unsafe_flags.clear();
    let split = request.campaign.split_invocation.as_mut().unwrap();
    split.controller_id = None;
    split.leakage_policy.split_unit = dag_ml_core::SplitUnit::Sample;
    split.leakage_policy.require_group_ids = false;
    split.leakage_policy.unsafe_flags.clear();
    split.params = BTreeMap::from([
        ("kind".to_string(), serde_json::json!("kfold")),
        ("n_splits".to_string(), serde_json::json!(2)),
        ("shuffle".to_string(), serde_json::json!(false)),
    ]);
    split.fold_set.as_mut().unwrap().sample_groups.clear();

    request
        .controller_manifests
        .retain(|manifest| manifest.operator_kind == NodeKind::Model);
    let manifest = request.controller_manifests.first_mut().unwrap();
    manifest.controller_id = dag_ml_core::ControllerId::new(METHODS_PLS_CONTROLLER_ID).unwrap();
    manifest.controller_version = "libn4m:strict-test".to_string();
    manifest.capabilities = BTreeSet::from([
        ControllerCapability::Deterministic,
        ControllerCapability::ThreadSafe,
        ControllerCapability::ProcessSafe,
        ControllerCapability::UsesCoreRng,
        ControllerCapability::EmitsPredictions,
        ControllerCapability::EmitsArtifacts,
        ControllerCapability::Stateful,
    ]);

    request.options.scheduler.kind = dag_ml_core::TrainingSchedulerKind::Sequential;
    request.options.scheduler.backend = None;
    request.options.scheduler.workers = 1;
    request.options.selection.required_metric_level = Some(PredictionLevel::Sample);
    request.options.selection.evaluation_scope = Some(EvaluationScope::Oof);
    request.options.selection.require_finite = true;
    request.options.resources.cpu_threads = 1;
    request.options.resources.gpu_devices.clear();
    request.options.resources.memory_bytes = None;
    request.options.resources.wall_time_ms = None;
    request.options.artifacts.cv_artifacts = CvArtifactRetention::Discard;
    request.options.artifacts.prediction_caches = dag_ml_core::PredictionCacheRetention::Discard;
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::PortableRequired;

    let relations = SampleRelationSet {
        records: (1..=4)
            .map(|index| {
                SampleRelation::new(
                    ObservationId::new(format!("observation:{index}")).unwrap(),
                    sample(&format!("sample:{index}")),
                )
            })
            .collect(),
    };
    let relation_fingerprint = relations.fingerprint().unwrap();
    let binding = request
        .campaign
        .data_bindings
        .values_mut()
        .next()
        .unwrap()
        .first_mut()
        .unwrap();
    binding.relation_fingerprint = Some(relation_fingerprint);
    let envelope = envelope(binding, &request.data_identities[0], relations.clone());
    request.data_identities =
        vec![TrainingDataIdentity::from_binding_envelope(binding, &envelope).unwrap()];
    request.request_fingerprint = "0".repeat(64);
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let projection = request.project().unwrap();
    let influence = influence_manifest(&request, &projection, &relations);

    let methods_inputs = serde_json::json!({
        "model:base.x": {
            "sample_ids": ["sample:1", "sample:2", "sample:3", "sample:4"],
            "x": [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]],
            "y": [[1.0], [2.0], [3.0], [4.0]],
            "target_names": ["protein"]
        }
    });
    let predict_dataset = NumericView {
        y_validity_masks: None,
        sample_ids: vec![
            SampleId::new("sample:predict:1").unwrap(),
            SampleId::new("sample:predict:2").unwrap(),
        ],
        x: NumericMatrix {
            values: vec![5.0, 0.0, 6.0, 1.0],
            rows: 2,
            cols: 2,
        },
        y: None,
        target_names: vec!["protein".to_string()],
    };
    let predict_fingerprint =
        numeric_predict_feature_content_fingerprint(&predict_dataset.x).unwrap();
    let predict_relations = SampleRelationSet {
        records: vec![
            SampleRelation::new(
                ObservationId::new("observation:predict:1").unwrap(),
                SampleId::new("sample:predict:1").unwrap(),
            ),
            SampleRelation::new(
                ObservationId::new("observation:predict:2").unwrap(),
                SampleId::new("sample:predict:2").unwrap(),
            ),
        ],
    };
    let mut predict_envelope = envelope.clone();
    predict_envelope.schema_version = EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
    predict_envelope.data_content_fingerprint = Some(predict_fingerprint.clone());
    predict_envelope.target_content_fingerprint = None;
    predict_envelope.predict_cohort = Some(
        PredictCohort::from_relations(
            PredictCohortRole::Inference,
            predict_relations,
            vec!["protein".to_string()],
            predict_fingerprint,
            None,
        )
        .unwrap(),
    );
    predict_envelope.validate().unwrap();
    let predict_input = serde_json::json!({
        "sample_ids": ["sample:predict:1", "sample:predict:2"],
        "x": [[5.0, 0.0], [6.0, 1.0]],
        "target_names": ["protein"]
    });

    StrictMethodsTerminalFixture {
        request_json: serde_json::to_string(&request).unwrap(),
        training_envelopes_json: serde_json::to_string(&BTreeMap::from([(
            "model:base.x".to_string(),
            envelope,
        )]))
        .unwrap(),
        relations_json: serde_json::to_string(&relations).unwrap(),
        influence_json: serde_json::to_string(&influence).unwrap(),
        methods_inputs_json: serde_json::to_string(&methods_inputs).unwrap(),
        predict_envelope_json: serde_json::to_string(&predict_envelope).unwrap(),
        predict_input_json: serde_json::to_string(&predict_input).unwrap(),
        selector_json: serde_json::to_string(
            &TerminalPredictionSelector::new(NodeId::new("model:base").unwrap(), "oof").unwrap(),
        )
        .unwrap(),
        predict_envelope,
        predict_input,
    }
}

fn envelope(
    binding: &DataBinding,
    identity: &TrainingDataIdentity,
    relations: SampleRelationSet,
) -> ExternalDataPlanEnvelope {
    ExternalDataPlanEnvelope {
        schema_version: 1,
        schema_fingerprint: binding.schema_fingerprint.clone(),
        plan_fingerprint: binding.plan_fingerprint.clone(),
        relation_fingerprint: binding.relation_fingerprint.clone(),
        data_content_fingerprint: Some(identity.data_content_fingerprint.clone()),
        target_content_fingerprint: Some(identity.target_content_fingerprint.clone()),
        coordinator_relations: Some(relations),
        predict_cohort: None,
    }
}

fn influence_manifest(
    request: &TrainingRequest,
    projection: &TrainingContractProjection,
    relations: &SampleRelationSet,
) -> TrainingInfluenceManifest {
    let all = projection
        .plan
        .fold_set
        .as_ref()
        .unwrap()
        .sample_ids
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut coordinates = Vec::new();
    for node_id in &projection.predictor_node_ids {
        let node_plan = &projection.plan.node_plans[node_id];
        if matches!(
            node_plan.fit_scope,
            ControllerFitScope::Stateless | ControllerFitScope::InferenceOnly
        ) {
            continue;
        }
        let kind = if node_plan
            .controller_capabilities
            .contains(&ControllerCapability::TrainsAggregation)
        {
            TrainingInfluenceKind::TrainedMetaAggregation
        } else if node_plan.kind == NodeKind::Model {
            TrainingInfluenceKind::ModelFit
        } else if node_plan.kind == NodeKind::Tuner {
            TrainingInfluenceKind::HpoSelection
        } else {
            TrainingInfluenceKind::TransformFit
        };
        if node_plan.supported_phases.contains(&Phase::FitCv) {
            for fold in &projection.plan.fold_set.as_ref().unwrap().folds {
                coordinates.push((
                    kind,
                    format!("fit_cv:{}", fold.fold_id),
                    Some(node_id.clone()),
                    fold.train_sample_ids
                        .iter()
                        .cloned()
                        .collect::<BTreeSet<_>>(),
                ));
            }
        }
        if request.options.refit && node_plan.supported_phases.contains(&Phase::Refit) {
            coordinates.push((
                kind,
                "refit:full".to_string(),
                Some(node_id.clone()),
                all.clone(),
            ));
        }
    }
    coordinates.push((
        TrainingInfluenceKind::HpoSelection,
        format!("select:{}", request.options.selection.id),
        None,
        all,
    ));
    let mut entries = coordinates
        .into_iter()
        .map(
            |(kind, scope_id, node_id, samples)| TrainingInfluenceEntry {
                kind,
                scope_id,
                node_id,
                physical_sample_ids: samples.iter().cloned().collect(),
                origin_sample_ids: Vec::new(),
                group_ids: relations
                    .records
                    .iter()
                    .filter(|relation| samples.contains(&relation.sample_id))
                    .filter_map(|relation| relation.group_id.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
            },
        )
        .collect::<Vec<_>>();
    entries.sort_by(|left, right| {
        (&left.kind, &left.scope_id, &left.node_id).cmp(&(
            &right.kind,
            &right.scope_id,
            &right.node_id,
        ))
    });
    let mut manifest = TrainingInfluenceManifest {
        schema_version: TRAINING_INFLUENCE_MANIFEST_SCHEMA_VERSION,
        relation_fingerprint: relations.fingerprint().unwrap(),
        entries,
        manifest_fingerprint: "0".repeat(64),
    };
    manifest.manifest_fingerprint = manifest.compute_fingerprint().unwrap();
    manifest
}

fn sample(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}
