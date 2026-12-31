//! Owner authority controls over the saved b1 and V3 packages.
#[path = "support/methods.rs"]
mod test_runtime;
use dag_ml_core::*;
use nirs4all::methods::{
    execute_loaded_methods_predictor_replay, MethodsPortablePredictorReplayInput, MethodsRuntime,
};
use std::collections::BTreeMap;

const PACKAGE: &str = include_str!("fixtures/methods/artifact_facets_b1/outputs/ppc.before.json");
const REQUEST: &str =
    include_str!("fixtures/methods/artifact_facets_b1/outputs/replay_request.json");
const ENVELOPES: &str =
    include_str!("fixtures/methods/artifact_facets_b1/outputs/replay_envelope.json");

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

mod native_owner_replay {
    use super::*;

    fn runtime() -> MethodsRuntime {
        let library = std::env::var("NIRS4ALL_METHODS_LIB").expect("owner library path required");
        MethodsRuntime::configure(&library).unwrap()
    }

    // The b1 producer projects the IO matrix's f32 cells to f64. These are
    // the same frozen identity-keyed rows; no prediction values are fabricated.
    fn dataset(input: &str, targets: Vec<String>) -> NumericView {
        let value: serde_json::Value = serde_json::from_str(input).unwrap();
        let source = &value["dataset"]["sources"][0];
        assert_eq!(source["name"].as_str(), Some("spectra"));
        assert_eq!(source["array"]["dtype"].as_str(), Some("float32"));
        let ids: Vec<SampleId> = source["sample_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| SampleId::new(id.as_str().unwrap()).unwrap())
            .collect();
        let rows = source["array"]["values"].as_array().unwrap();
        assert_eq!(rows.len(), ids.len());
        let cols = rows[0].as_array().unwrap().len();
        let values = rows
            .iter()
            .flat_map(|row| {
                let row = row.as_array().unwrap();
                assert_eq!(row.len(), cols);
                row.iter().map(|v| f64::from(v.as_f64().unwrap() as f32))
            })
            .collect();
        let dataset = NumericView {
            sample_ids: ids,
            x: NumericMatrix {
                rows: rows.len(),
                cols,
                values,
            },
            y: None,
            target_names: targets,
            y_validity_masks: None,
        };
        dataset.validate("b1 frozen input", false).unwrap();
        dataset
    }

    #[test]
    fn b1_native_replay_matches_frozen_outcome_bytes() {
        if !crate::test_runtime::available() {
            return;
        }
        let (package, request, envelopes) = inputs();
        let data = dataset(
            include_str!("fixtures/methods/artifact_facets_b1/inputs/calibration_dataset.json"),
            package.output_bindings[0].target_names.clone(),
        );
        let key = request.data_envelope_keys[0].clone();
        let cohort = envelopes[&key].predict_cohort.as_ref().unwrap();
        assert_eq!(data.sample_ids, cohort.physical_sample_ids);
        let methods_inputs = BTreeMap::from([(key, data)]);
        let outcome =
            execute_loaded_methods_predictor_replay(MethodsPortablePredictorReplayInput {
                package: &package,
                request: &request,
                data_envelopes: &envelopes,
                methods_inputs: &methods_inputs,
                runtime: runtime(),
                outcome_id: "outcome:b1.calibration.fixture.predict".into(),
                run_id: RunId::new("run:b1.calibration.fixture.predict").unwrap(),
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .unwrap();
        outcome
            .validate_against_package(&package, &request)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&outcome).unwrap().as_slice(),
            &include_bytes!("fixtures/methods/artifact_facets_b1/outputs/calibration_replay.json")
                [..]
        );
    }

    #[test]
    fn inference_overlapping_training_identities_executes_native_replay() {
        if !crate::test_runtime::available() {
            return;
        }
        let (package, request, mut envelopes) = inputs();
        let data = dataset(
            include_str!("fixtures/methods/artifact_facets_b1/inputs/source_dataset.json"),
            package.output_bindings[0].target_names.clone(),
        );
        let key = request.data_envelope_keys[0].clone();
        let envelope = envelopes.get_mut(&key).unwrap();
        let relations = envelope.coordinator_relations.clone().unwrap();
        let folds = package.effective_plan.fold_set.as_ref().unwrap();
        assert!(data
            .sample_ids
            .iter()
            .any(|id| folds.sample_ids.contains(id)));
        let fingerprint = package.data_identities[0].data_content_fingerprint.clone();
        let cohort = PredictCohort::from_relations(
            PredictCohortRole::Inference,
            relations.clone(),
            data.target_names.clone(),
            fingerprint.clone(),
            None,
        )
        .unwrap();
        assert_eq!(data.sample_ids, cohort.physical_sample_ids);
        envelope.data_content_fingerprint = Some(fingerprint);
        envelope.target_content_fingerprint = None;
        envelope.relation_fingerprint = Some(relations.fingerprint().unwrap());
        envelope.coordinator_relations = Some(relations);
        envelope.predict_cohort = Some(cohort);
        envelope.validate().unwrap();
        preflight_loaded_predictor_replay(&package, &request, &envelopes).unwrap();
        let methods_inputs = BTreeMap::from([(key, data.clone())]);
        let outcome =
            execute_loaded_methods_predictor_replay(MethodsPortablePredictorReplayInput {
                package: &package,
                request: &request,
                data_envelopes: &envelopes,
                methods_inputs: &methods_inputs,
                runtime: runtime(),
                outcome_id: "outcome:authority:inference".into(),
                run_id: RunId::new("run:authority:inference").unwrap(),
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })
            .unwrap();
        outcome
            .validate_against_package(&package, &request)
            .unwrap();
        assert_eq!(
            outcome.outputs[0].predictions[0].sample_ids,
            data.sample_ids
        );
    }
}
