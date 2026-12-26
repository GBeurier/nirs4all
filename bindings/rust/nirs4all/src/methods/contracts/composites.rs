//! Methods wrapper integrity at the Core facet boundary.
use super::role_payload;
use dag_ml_core::artifact_facets::*;
use dag_ml_core::facet_refusal::error;
use dag_ml_core::{ExecutionPlan, StateBytes, StatesBeside};
pub(super) fn validate_record_composite(
    record: &dag_ml_core::RefitArtifactRecord,
    bytes: Option<&StateBytes>,
    plan: &ExecutionPlan,
) -> FacetResult<()> {
    let needs_wrapper = matches!(
        record.artifact.kind.as_str(),
        "methods_role_pipeline"
            | "methods_multimodal_pipeline"
            | "methods_role_classifier_pipeline"
            | "methods_multimodal_classifier_pipeline"
    );
    if needs_wrapper {
        let bytes =
            bytes.ok_or_else(|| error("owner composite has no complete raw wrapper bytes"))?;
        match record.artifact.kind.as_str() {
            "methods_role_pipeline" => {
                role_payload::validate_role_payload(record, bytes)?;
                role_payload::validate_methods_role_pipeline_recipe(record, bytes, plan)?;
            }
            "methods_multimodal_pipeline" => {
                super::validate_methods_multimodal_pipeline_payload(record, bytes)?;
                super::validate_methods_multimodal_pipeline_recipe(record, bytes, plan)?;
            }
            _ => super::validate_methods_classifier_payload(record, bytes, plan)?,
        }
    }
    Ok(())
}

/// Validate owner wrappers after DAG-ML has proved the generic facet and references.
pub fn validate_methods_facet_bytes(
    content_type: &FacetContentType,
    bytes: &[u8],
) -> FacetResult<Option<ValidatedOwnerArtifact>> {
    validate_methods_facet_beside(content_type, bytes, &StatesBeside::new())
}

/// [`validate_methods_facet_bytes`] of a content whose fitted states are other members.
pub fn validate_methods_facet_beside(
    content_type: &FacetContentType,
    bytes: &[u8],
    states: &StatesBeside,
) -> FacetResult<Option<ValidatedOwnerArtifact>> {
    let Some(proof) = validate_owner_facet_beside(content_type, bytes, states)? else {
        return Ok(None);
    };
    let model = if let Some(outcome) = proof.training_outcome() {
        Some((
            &outcome.effective_plan,
            &outcome.execution_bundle.refit_artifacts,
            &outcome.execution_bundle.raw_artifact_payloads,
        ))
    } else if let Some(package) = proof.predictor_package() {
        Some((
            &package.effective_plan,
            &package.execution_bundle.refit_artifacts,
            &package.execution_bundle.raw_artifact_payloads,
        ))
    } else {
        proof.refit_package().map(|value| {
            (
                &value.outcome.effective_plan,
                &value.outcome.execution_bundle.refit_artifacts,
                &value.outcome.execution_bundle.raw_artifact_payloads,
            )
        })
    };
    if let Some((plan, records, raw)) = model {
        for record in records {
            validate_record_composite(record, raw.get(&record.artifact.id), plan)?;
        }
    }
    if let Some(value) = proof.initial_refit_package() {
        for artifact in &value.artifacts {
            validate_record_composite(
                &artifact.record,
                value
                    .raw_artifact_payloads
                    .get(&artifact.record.artifact.id),
                &value.effective_plan,
            )?;
        }
    }
    Ok(Some(proof))
}

#[cfg(test)]
mod wrapper_limits_tests {
    use super::*;
    use dag_ml_core::{RefitArtifactRecord, TrainingOutcome};
    use serde_json::{json, Value};

    const RAW: &[u8] = include_bytes!(
        "../../../tests/fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
    );

    fn fixture() -> (RefitArtifactRecord, ExecutionPlan) {
        let outcome: TrainingOutcome = serde_json::from_str(include_str!(
            "../../../tests/fixtures/methods/artifact_facets/native_role/training_outcome.json"
        ))
        .unwrap();
        (
            outcome.execution_bundle.refit_artifacts[0].clone(),
            outcome.effective_plan,
        )
    }

    fn bind_bytes(record: &mut RefitArtifactRecord, bytes: &[u8]) {
        let digest = facet_sha256(bytes);
        record.artifact.uri = Some(format!("artifacts/{digest}.json"));
        record.artifact.content_fingerprint = Some(digest);
        record.artifact.size_bytes = Some(bytes.len() as u64);
    }

    #[test]
    fn more_than_four_million_nodes_reach_closed_wrapper_validation_through_facets() {
        let (mut record, plan) = fixture();
        // Deliberately invalid closed envelope, not fabricated fitted state.
        let mut bytes = Vec::with_capacity(8_000_100);
        bytes.extend_from_slice(b"{\"oversized_probe\":[");
        for _ in 0..4_000_000 {
            bytes.extend_from_slice(b"0,");
        }
        bytes.extend_from_slice(b"0]}");
        bind_bytes(&mut record, &bytes);
        let error =
            validate_record_composite(&record, Some(&bytes.clone().into()), &plan).unwrap_err();
        assert!(error
            .to_string()
            .contains("unknown field `oversized_probe`"));
    }

    #[test]
    fn long_names_preserve_genuine_state_and_composite_recipe_binding() {
        let (mut record, plan) = fixture();
        let mut saved: Value = serde_json::from_slice(RAW).unwrap();
        saved["target_names"][0] = json!("t".repeat(4097));
        saved["feature_names"][0] = json!("f".repeat(4097));
        let bytes = serde_json::to_vec(&saved).unwrap();
        bind_bytes(&mut record, &bytes);
        validate_record_composite(&record, Some(&bytes.clone().into()), &plan).unwrap();
        saved["feature_names"][1] = saved["feature_names"][0].clone();
        let bytes = serde_json::to_vec(&saved).unwrap();
        bind_bytes(&mut record, &bytes);
        assert!(validate_record_composite(&record, Some(&bytes.clone().into()), &plan).is_err());
    }

    #[test]
    fn large_declarations_still_require_the_exact_selected_recipe() {
        for large_steps in [true, false] {
            let (mut record, plan) = fixture();
            let mut saved: Value = serde_json::from_slice(RAW).unwrap();
            // These are intentionally invalid recipes using unchanged genuine
            // state bytes. They must reach signed recipe refusal, never import.
            if large_steps {
                saved["steps"] = json!(vec![saved["steps"][0].clone(); 257]);
                saved["states"] = json!(vec![saved["states"][0].clone(); 257]);
            } else {
                for index in 0..257 {
                    saved["steps"][0]["params"][format!("extra_{index}")] = json!(index);
                }
            }
            let bytes = serde_json::to_vec(&saved).unwrap();
            bind_bytes(&mut record, &bytes);
            let error =
                validate_record_composite(&record, Some(&bytes.clone().into()), &plan).unwrap_err();
            assert!(error.to_string().contains(
                "native PLS RAW recipe differs from the validated effective REFIT phase"
            ));
        }
    }

    #[test]
    fn strict_tcv1_and_n4me_identity_guards_remain_on_the_composite_path() {
        let (mut record, plan) = fixture();
        let raw = std::str::from_utf8(RAW).unwrap();
        for invalid in [
            format!("{{\"schema\":null,{}", &raw[1..]),
            "{\"probe\":18446744073709551616}".into(),
            "{\"probe\":1e999}".into(),
            format!("{}0{}", "[".repeat(129), "]".repeat(129)),
        ] {
            let bytes = invalid.into_bytes();
            bind_bytes(&mut record, &bytes);
            let error =
                validate_record_composite(&record, Some(&bytes.clone().into()), &plan).unwrap_err();
            assert!(error.to_string().contains("outside strict TCV1"));
        }
        for mutation in ["state_count", "prefix", "id", "empty_names"] {
            let mut saved: Value = serde_json::from_slice(RAW).unwrap();
            match mutation {
                "state_count" => saved["states"] = json!([]),
                "prefix" => saved["states"][0][0] = json!(0),
                "id" => saved["steps"][0]["methodId"] = json!("m".repeat(257)),
                "empty_names" => saved["feature_names"] = json!([]),
                _ => unreachable!(),
            }
            let bytes = serde_json::to_vec(&saved).unwrap();
            bind_bytes(&mut record, &bytes);
            assert!(
                validate_record_composite(&record, Some(&bytes.clone().into()), &plan).is_err()
            );
        }
    }

    #[test]
    #[ignore = "explicit 128 MiB materialized-input regression; genuine opaque state unchanged"]
    fn wrapper_above_128_mib_keeps_composite_and_byte_identity_checks() {
        let (mut record, plan) = fixture();
        let mut bytes = Vec::with_capacity(128 * 1024 * 1024 + 1);
        bytes.extend_from_slice(RAW);
        bytes.resize(128 * 1024 * 1024 + 1, b' ');
        bind_bytes(&mut record, &bytes);
        validate_record_composite(&record, Some(&bytes.clone().into()), &plan).unwrap();
        record.artifact.size_bytes = Some(bytes.len() as u64 - 1);
        assert!(validate_record_composite(&record, Some(&bytes.clone().into()), &plan).is_err());
    }
}
