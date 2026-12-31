use crate::{native_action_test_data as data, DatasetPackage, DatasetPackageMethodsProvider};
use dag_ml_core::Phase;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn package(record: &Value) -> DatasetPackage {
    nirs4all_io_crate::core::public_dataset::masked_matrix_dataset_package(record, "spectra")
        .unwrap()
        .0
}

#[test]
fn mixed_training_facts_preserve_io_order_masks_and_fold_provenance() {
    use crate::n4a_owner_portable::native_linear_facts;
    use sha2::{Digest, Sha256};
    let record = data::interleaved_record();
    let dataset =
        nirs4all_io_crate::core::public_dataset::masked_matrix_dataset_package(&record, "nir")
            .unwrap()
            .0;
    let recipe = serde_json::from_value(data::recipe_value(false)).unwrap();
    let facts = native_linear_facts(&dataset, "nir", &recipe).unwrap();
    let expected = data::training_cohort(&record);
    let expected_ids: Vec<String> =
        serde_json::from_value(expected["dataset"]["sample_ids"].clone()).unwrap();
    assert_eq!(facts.input_sample_ids.as_ref().unwrap(), &expected_ids);
    assert_eq!(expected_ids.len(), 32);
    assert_eq!(expected_ids[5], "sample-002");
    assert_eq!(record["dataset"]["sample_ids"][5], "sample-035");
    assert_eq!(facts.relations.records.len(), 32);
    assert!(facts.relations.records.iter().all(|r| {
        expected_ids.contains(&r.sample_id.to_string())
            && r.tags.iter().any(|tag| tag == "partition:train")
    }));
    let provider =
        DatasetPackageMethodsProvider::for_product_pipeline(&dataset, "nir", false).unwrap();
    let full = provider.provider.envelope();
    assert_eq!(
        full.coordinator_relations.as_ref().unwrap().records.len(),
        40
    );
    assert_eq!(
        facts.envelope.data_content_fingerprint,
        full.data_content_fingerprint
    );
    assert_eq!(
        facts.envelope.relation_fingerprint.as_ref().unwrap(),
        &facts.relations.fingerprint().unwrap()
    );
    let masks: BTreeMap<_, _> = expected_ids.iter().map(|id| (id, vec![true])).collect();
    let identity = serde_json::to_vec(&json!({
        "target_content_fingerprint":full.target_content_fingerprint,
        "target_names":provider.provider.target_names(), "observed_by_sample":masks,
    }))
    .unwrap();
    assert_eq!(
        facts.envelope.target_content_fingerprint,
        Some(format!("{:x}", Sha256::digest(identity)))
    );
    assert_eq!(facts.declared_folds.len(), 4);
    let mapping: BTreeMap<_, _> = facts
        .relations
        .records
        .iter()
        .map(|r| (r.observation_id.as_str(), r.sample_id.as_str()))
        .collect();
    for ((train, validation), provenance) in
        facts.declared_folds.iter().zip(&dataset.fold_provenance)
    {
        assert_eq!((train.len(), validation.len()), (24, 8));
        for (indices, observations) in [
            (train, &provenance.train_observation_ids),
            (validation, &provenance.validation_observation_ids),
        ] {
            assert_eq!(
                indices
                    .iter()
                    .map(|i| expected_ids[*i as usize].as_str())
                    .collect::<Vec<_>>(),
                observations
                    .iter()
                    .map(|id| mapping[id.as_str()])
                    .collect::<Vec<_>>()
            );
        }
    }
    // The complete-target legacy constructor remains full-record and unchanged.
    let all_train = package(&data::record("train", 18, true, true));
    let legacy = DatasetPackageMethodsProvider::new(&all_train, "spectra").unwrap();
    let scoped =
        DatasetPackageMethodsProvider::for_product_pipeline(&all_train, "spectra", false).unwrap();
    // Both hold the relations in the caller's row order.
    assert_eq!(
        json!(scoped
            .relations()
            .records
            .iter()
            .map(|r| r.sample_id.to_string())
            .collect::<Vec<_>>()),
        all_train.audits[0]["input_sample_ids"]
    );
    assert_eq!(
        serde_json::to_vec(legacy.relations()).unwrap(),
        serde_json::to_vec(scoped.relations()).unwrap()
    );
    assert_eq!(
        serde_json::to_vec(legacy.external_envelope()).unwrap(),
        serde_json::to_vec(scoped.external_envelope()).unwrap()
    );

    let mut prediction_rows = record.clone();
    prediction_rows["dataset"]["partitions"]["dtype"] = json!("<U7");
    for partition in prediction_rows["dataset"]["partitions"]["values"]
        .as_array_mut()
        .unwrap()
    {
        if *partition == "test" {
            *partition = json!("predict");
        }
    }
    let prediction_package =
        nirs4all_io_crate::core::public_dataset::masked_matrix_dataset_package(
            &prediction_rows,
            "nir",
        )
        .unwrap()
        .0;
    assert_eq!(
        native_linear_facts(&prediction_package, "nir", &recipe)
            .unwrap()
            .input_sample_ids,
        facts.input_sample_ids
    );
    let mut no_train = record.clone();
    no_train["dataset"]["partitions"]["values"] = json!(vec!["test"; 40]);
    no_train["fold_ids"] = json!(vec![Value::Null; 40]);
    let no_train =
        nirs4all_io_crate::core::public_dataset::masked_matrix_dataset_package(&no_train, "nir")
            .unwrap()
            .0;
    assert!(native_linear_facts(&no_train, "nir", &recipe)
        .unwrap_err()
        .contains("at least one train"));

    let mut wrong_order = dataset.clone();
    wrong_order.audits[0]["input_sample_ids"]
        .as_array_mut()
        .unwrap()
        .swap(0, 6);
    assert!(native_linear_facts(&wrong_order, "nir", &recipe)
        .unwrap_err()
        .contains("fold provenance"));
    let mut wrong_provenance = dataset.clone();
    wrong_provenance.fold_provenance[0].train_observation_ids[0] = "sample-035".into();
    assert_eq!(
        native_linear_facts(&wrong_provenance, "nir", &recipe).unwrap_err(),
        "Whole-dataset owner record does not correspond to materialized package"
    );
    let mut wrong_mask = dataset.clone();
    wrong_mask.audits[0]["input_sample_ids"][5] = json!("unknown-heldout");
    // Owner mismatch or identity validation may refuse before Core's train filtering.
    assert!(native_linear_facts(&wrong_mask, "nir", &recipe).is_err());
}

#[test]
fn mixed_training_execution_views_and_influence_exclude_heldout() {
    use crate::n4a_owner_portable::native_linear_facts;
    let library = std::path::PathBuf::from(
        std::env::var_os("N4M_LIBRARY_PATH").expect("controller runtime required"),
    );
    let recipe = serde_json::from_value(data::recipe_value(false)).unwrap();
    let (dataset, request) = super::native_pipeline_export_training_request(
        &data::interleaved_record(),
        "nir",
        &recipe,
        &library,
    )
    .unwrap();
    let facts = native_linear_facts(&dataset, "nir", &recipe).unwrap();
    let expected = facts.input_sample_ids.unwrap();
    let projection = request.project().unwrap();
    let folds = projection.plan.fold_set.as_ref().unwrap();
    assert_eq!(
        folds
            .sample_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(folds.folds.len(), 4);
    for (fold, (train, validation)) in folds.folds.iter().zip(&dataset.folds) {
        assert_eq!(
            fold.train_sample_ids
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            train
                .iter()
                .map(|i| expected[*i as usize].clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            fold.validation_sample_ids
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            validation
                .iter()
                .map(|i| expected[*i as usize].clone())
                .collect::<Vec<_>>()
        );
    }
    let audit = &request.campaign.metadata["native_pipeline_training_relations"];
    assert_eq!(audit["relations"], json!(facts.relations));
    let provider =
        DatasetPackageMethodsProvider::for_product_pipeline(&dataset, "nir", false).unwrap();
    let outcome = crate::package_training::execute_ranked_training(
        &provider,
        &request,
        (
            "outcome:mixed-views",
            dag_ml_core::RunId::new("run:mixed-views").unwrap(),
            dag_ml_core::BundleId::new("bundle:mixed-views").unwrap(),
        ),
        &library,
        &mut dag_ml_core::InMemoryArtifactStore::new(),
        1,
    )
    .unwrap()
    .0;
    outcome
        .training_influence
        .validate_identity_closure(provider.relations())
        .unwrap();
    let influence = serde_json::to_string(&outcome.training_influence).unwrap();
    for i in 32..40 {
        assert!(!influence.contains(&format!("sample-{i:03}")));
    }
    let views = provider.training_views.lock().unwrap();
    assert!(!views.is_empty());
    let mut saw_fit = false;
    let mut saw_validation = false;
    let mut saw_refit = false;
    for (phase, view) in views.iter() {
        let ids = view.sample_ids.as_ref().expect("explicit scheduled IDs");
        assert!(ids.iter().all(|id| expected.contains(&id.to_string())));
        if *phase == Phase::FitCv {
            saw_fit |= ids.len() == 24;
            saw_validation |= ids.len() == 8;
            assert!(folds
                .folds
                .iter()
                .any(|f| ids == &f.train_sample_ids || ids == &f.validation_sample_ids));
        }
        if *phase == Phase::Refit {
            saw_refit = true;
            assert_eq!(
                ids.iter().map(ToString::to_string).collect::<Vec<_>>(),
                expected
            );
        }
    }
    assert!(saw_fit && saw_validation && saw_refit);
}

#[test]
fn mixed_fold_provenance_maps_distinct_observation_ids_to_samples() {
    use crate::n4a_owner_portable::native_linear_facts;
    use nirs4all_io_crate::core::materialize::{assemble_in_memory, InMemorySource, SourcePayload};
    use nirs4all_io_crate::core::spec::DatasetSpec;

    // Public Dataset v1/v2 assigns the same observation and sample IDs. Use
    // IO's actual DatasetSpec assembler to produce distinct identities without
    // modifying a package attached to an immutable public owner record.
    let record = data::interleaved_record();
    let raw = &record["dataset"];
    let rows = raw["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(row, id)| {
            json!({
                "sid":id, "oid":format!("observation-{}", id.as_str().unwrap()),
                "set":raw["partitions"]["values"][row], "fold":record["fold_ids"][row],
                "x0":raw["sources"][0]["array"]["values"][row][0],
                "x1":raw["sources"][0]["array"]["values"][row][1],
                "x2":raw["sources"][0]["array"]["values"][row][2],
                "response":raw["y"]["values"][row][0],
            })
        })
        .collect();
    let spec = DatasetSpec::from_value(&json!({
        "name":"distinct-observation-cohort", "task_type":"regression",
        "sample_index":{"by":"id", "key":"sid", "observation_id":"oid"},
        "sources":[{"id":"nir", "role":"mixed", "input":"cohort.json", "columns":[
            {"role":"features", "select":["x0","x1","x2"]},
            {"role":"targets", "select":["response"]},
            {"role":"metadata", "select":["sid","oid","set","fold"]}
        ]}],
        "partitions":{"by":"column", "column":"set",
            "train_values":["train"], "test_values":["test"]},
        "folds":{"column":"fold"}
    }))
    .unwrap();
    let assembled = assemble_in_memory(
        &spec,
        &[InMemorySource {
            name: "cohort.json".into(),
            payload: SourcePayload::Rows(rows),
        }],
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    let package = DatasetPackage::from_assembled(&assembled).unwrap();
    assert_eq!(package.audits, assembled.audits);
    let provider =
        DatasetPackageMethodsProvider::for_product_pipeline(&package, "nir", false).unwrap();
    assert_eq!(
        provider
            .provider
            .envelope()
            .coordinator_relations
            .as_ref()
            .unwrap()
            .records
            .len(),
        40
    );
    assert_eq!(provider.relations().records.len(), 32);
    assert!(provider
        .relations()
        .records
        .iter()
        .all(|r| r.observation_id.as_str() != r.sample_id.as_str()));
    let expected = data::training_cohort(&record);
    let ids: Vec<String> =
        serde_json::from_value(expected["dataset"]["sample_ids"].clone()).unwrap();
    assert_eq!(ids[5], "sample-002");
    let mapping: BTreeMap<_, _> = provider
        .relations()
        .records
        .iter()
        .map(|r| (r.observation_id.as_str(), r.sample_id.as_str()))
        .collect();
    assert_eq!(package.folds.len(), 4);
    assert_eq!(package.fold_provenance.len(), 4);
    for ((train, validation), provenance) in package.folds.iter().zip(&package.fold_provenance) {
        assert_eq!((train.len(), validation.len()), (24, 8));
        for (indices, observations) in [
            (train, &provenance.train_observation_ids),
            (validation, &provenance.validation_observation_ids),
        ] {
            assert_eq!(
                indices
                    .iter()
                    .map(|i| ids[*i as usize].as_str())
                    .collect::<Vec<_>>(),
                observations
                    .iter()
                    .map(|id| mapping[id.as_str()])
                    .collect::<Vec<_>>()
            );
        }
    }
    // This assembly profile does not emit the public-record input-order audit.
    // Keep the native boundary refusal: no audit is invented to certify it.
    assert!(package
        .audits
        .iter()
        .all(|audit| audit.get("input_sample_ids").is_none()));
    let recipe = serde_json::from_value(data::recipe_value(false)).unwrap();
    assert_eq!(
        native_linear_facts(&package, "nir", &recipe).unwrap_err(),
        "Mixed native folds require IO input sample order"
    );
}
