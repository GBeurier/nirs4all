use dag_ml_core::{HpoCheckpointArtifact, HpoError, HpoResult, HPO_CHECKPOINT_SCHEMA_VERSION};
pub const N4MOPT_ARTIFACT_KIND: &str = "n4m_optimizer_checkpoint";
pub const N4MOPT_FORMAT: &str = "N4MOPT";
pub const METHODS_ABI_MAJOR: u32 = 2;
pub const METHODS_RUNTIME_ABI_MINOR: u32 = 24;
pub const METHODS_PLS_N4MM_MIN_ABI_MINOR: u32 = 0;
pub const METHODS_PIPELINE_N4MM_MIN_ABI_MINOR: u32 = 5;
/// N4MM v3 records component resolution and requires the Methods 2.20 reader.
pub const METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR: u32 = 20;
pub const METHODS_N4MOPT_MIN_ABI_MINOR: u32 = 2;
pub const METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR: u32 = 3;
pub const METHODS_N4ME_MIN_ABI_MINOR: u32 = 13;

pub const NATIVE_PREDICTOR_FORMAT_N4MM: &str = "N4MM";
pub const NATIVE_PREDICTOR_METHODS_PLS_OWNER: &str = "controller:methods.pls";
pub const NATIVE_PREDICTOR_METHODS_RIDGE_OWNER: &str = "controller:methods.ridge";
pub const NATIVE_PREDICTOR_ALGORITHM_PLS: i32 = 0;
pub const NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR: i32 = 11;
pub const NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1: &str = "n4m.snv_savgol_smooth.v1";
pub const NATIVE_ESTIMATOR_FORMAT_N4ME: &str = "N4ME";
pub const NATIVE_ESTIMATOR_ARTIFACT_KIND: &str = "n4m_estimator";

fn validate_methods_pipeline(
    pipeline: &dag_ml_core::NativePredictorPipelineV1,
) -> dag_ml_core::Result<()> {
    use dag_ml_core::DagMlError;
    if pipeline.pipeline_type != NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1
        || pipeline.schema_version != 1
        || pipeline.operator_count != 2
    {
        return Err(DagMlError::RuntimeValidation(
            "native predictor pipeline has an unsupported type or schema".to_string(),
        ));
    }
    if !(3..=501).contains(&pipeline.savgol_window)
        || pipeline.savgol_window % 2 == 0
        || pipeline.savgol_poly_degree < 0
        || pipeline.savgol_poly_degree >= pipeline.savgol_window
    {
        return Err(DagMlError::RuntimeValidation(
            "native predictor pipeline has invalid Savitzky-Golay parameters".to_string(),
        ));
    }
    Ok(())
}

/// Validate declared predictor metadata even on archive paths without a live runtime.
pub(crate) fn validate_methods_predictor_descriptor(
    descriptor: &dag_ml_core::NativePredictorDescriptorV1,
) -> dag_ml_core::Result<()> {
    use dag_ml_core::{
        DagMlError, NATIVE_PREDICTOR_CAPABILITY_AFFINE, NATIVE_PREDICTOR_CAPABILITY_PIPELINE,
        NATIVE_PREDICTOR_CAPABILITY_PREDICT,
    };
    if descriptor.format != NATIVE_PREDICTOR_FORMAT_N4MM {
        return Err(DagMlError::RuntimeValidation(format!(
            "native predictor descriptor has unsupported format `{}:{}`",
            descriptor.format, descriptor.format_version
        )));
    }
    let required_predict = descriptor.capabilities & NATIVE_PREDICTOR_CAPABILITY_PREDICT != 0;
    let has_pipeline_capability =
        descriptor.capabilities & NATIVE_PREDICTOR_CAPABILITY_PIPELINE != 0;
    let product_supported = match descriptor.owner_controller.as_str() {
        NATIVE_PREDICTOR_METHODS_PLS_OWNER => {
            descriptor.storage_algorithm == NATIVE_PREDICTOR_ALGORITHM_PLS
                && required_predict
                && descriptor.dimensions.n_components > 0
                && match &descriptor.pipeline {
                    None => matches!(descriptor.format_version, 1 | 3) && !has_pipeline_capability,
                    Some(pipeline) => {
                        matches!(descriptor.format_version, 2 | 3)
                            && has_pipeline_capability
                            && validate_methods_pipeline(pipeline).is_ok()
                            && pipeline.raw_n_features == descriptor.dimensions.n_features
                            && pipeline.model_n_features == descriptor.dimensions.n_features
                    }
                }
                && (descriptor.format_version != 3
                    || (descriptor.writer_abi.major == super::METHODS_ABI_MAJOR
                        && descriptor.writer_abi.minor
                            >= super::METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR))
        }
        NATIVE_PREDICTOR_METHODS_RIDGE_OWNER => {
            descriptor.storage_algorithm == NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR
                && required_predict
                && descriptor.capabilities & NATIVE_PREDICTOR_CAPABILITY_AFFINE != 0
                && descriptor.dimensions.n_components == 0
                && descriptor.format_version == 1
                && !has_pipeline_capability
                && descriptor.pipeline.is_none()
        }
        _ => false,
    };
    if !product_supported {
        return Err(DagMlError::RuntimeValidation(format!(
                "native predictor storage algorithm {} with capabilities {:#x} and {} component(s) is not product-supported by `{}`",
                descriptor.storage_algorithm,
                descriptor.capabilities,
                descriptor.dimensions.n_components,
                descriptor.owner_controller
            )));
    }

    Ok(())
}

pub(crate) fn validate_methods_estimator_descriptor(
    descriptor: &dag_ml_core::NativeEstimatorDescriptorV1,
) -> dag_ml_core::Result<()> {
    use dag_ml_core::DagMlError;
    if descriptor.format != NATIVE_ESTIMATOR_FORMAT_N4ME {
        return Err(DagMlError::RuntimeValidation(format!(
            "unsupported native estimator descriptor `{}` schema_version {} format `{}`",
            descriptor.descriptor_type, descriptor.schema_version, descriptor.format
        )));
    }
    let owner_role =
        super::controller_specs::n4m_role_from_controller_id(descriptor.owner_controller.as_str());
    // A regressor also holds the states of the steps on its target.
    let holds = |role| {
        descriptor.roles.contains(&role)
            || (role == super::controller_specs::N4mRole::Regressor
                && descriptor
                    .roles
                    .contains(&super::controller_specs::N4mRole::Transformer))
    };
    if !owner_role.is_some_and(holds) {
        return Err(DagMlError::RuntimeValidation(format!(
            "native estimator `{}` with roles {:?} cannot be owned by `{}` in this version",
            descriptor.method_id, descriptor.roles, descriptor.owner_controller
        )));
    }

    Ok(())
}

/// Methods checks for a structurally validated artifact, including older
/// predictors that predate embedded descriptors.
pub fn validate_methods_artifact(artifact: &dag_ml_core::ArtifactRef) -> dag_ml_core::Result<()> {
    use dag_ml_core::DagMlError;
    if let Some(descriptor) = &artifact.native_predictor_descriptor {
        if artifact.kind != "n4m_model" {
            return Err(DagMlError::RuntimeValidation(format!(
                "artifact `{}` does not match its native predictor descriptor",
                artifact.id
            )));
        }
        validate_methods_predictor_descriptor(descriptor)?;
    }
    if (artifact.kind == NATIVE_ESTIMATOR_ARTIFACT_KIND)
        != artifact.native_estimator_descriptor.is_some()
    {
        return Err(DagMlError::RuntimeValidation(format!(
                "artifact `{}` must carry a native estimator descriptor exactly when its kind is `{NATIVE_ESTIMATOR_ARTIFACT_KIND}`",
                artifact.id
            )));
    }

    if let Some(descriptor) = &artifact.native_estimator_descriptor {
        validate_methods_estimator_descriptor(descriptor)?;
    }
    Ok(())
}

/// Resolve the minimum Methods ABI encoded by an N4MM reference.
///
/// Historical PLS references predate the explicit ABI fields and are known to
/// require only ABI 2.0. Imported-linear/Ridge first appeared in ABI 2.3, so
/// an unversioned Ridge reference is ambiguous and is refused fail-closed.
pub fn methods_n4mm_abi_requirement(
    artifact: &dag_ml_core::runtime::ArtifactRef,
) -> dag_ml_core::Result<(u32, u32)> {
    if artifact.kind != "n4m_model"
        || artifact.backend != Some(dag_ml_core::runtime::ArtifactBackend::Raw)
    {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "native Methods artifact `{}` must be a raw n4m_model",
            artifact.id
        )));
    }
    let expected_minor = match artifact.controller_id.as_str() {
        METHODS_PLS_CONTROLLER_ID => Some(
            if artifact
                .native_predictor_descriptor
                .as_ref()
                .is_some_and(|descriptor| descriptor.format_version == 3)
            {
                METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR
            } else if artifact
                .native_predictor_descriptor
                .as_ref()
                .is_some_and(|descriptor| descriptor.pipeline.is_some())
            {
                METHODS_PIPELINE_N4MM_MIN_ABI_MINOR
            } else {
                METHODS_PLS_N4MM_MIN_ABI_MINOR
            },
        ),
        METHODS_RIDGE_CONTROLLER_ID => Some(METHODS_IMPORTED_LINEAR_N4MM_MIN_ABI_MINOR),
        _ => None,
    };
    match (artifact.abi_major, artifact.abi_min_minor, expected_minor) {
        (Some(METHODS_ABI_MAJOR), Some(minor), Some(expected)) if minor == expected => {
            Ok((METHODS_ABI_MAJOR, minor))
        }
        (Some(METHODS_ABI_MAJOR), Some(minor), None) => Ok((METHODS_ABI_MAJOR, minor)),
        (None, None, Some(METHODS_PLS_N4MM_MIN_ABI_MINOR)) => {
            Ok((METHODS_ABI_MAJOR, METHODS_PLS_N4MM_MIN_ABI_MINOR))
        }
        (None, None, _) => Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "native Methods artifact `{}` requires an explicit ABI minimum for controller `{}`",
            artifact.id, artifact.controller_id
        ))),
        (major, minor, expected) => Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "native Methods artifact `{}` declares ABI {:?}.{:?}; controller `{}` requires exactly {}.{}",
            artifact.id,
            major,
            minor,
            artifact.controller_id,
            METHODS_ABI_MAJOR,
            expected.unwrap_or_default()
        ))),
    }
}

pub fn validate_methods_abi_compatibility(
    runtime_major: u32,
    runtime_minor: u32,
    required_major: u32,
    required_min_minor: u32,
) -> dag_ml_core::Result<()> {
    if runtime_major != required_major || runtime_minor < required_min_minor {
        return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
            "Methods runtime ABI {runtime_major}.{runtime_minor} cannot consume payload requiring {required_major}.{required_min_minor}+"
        )));
    }
    Ok(())
}

pub(crate) fn validate_methods_checkpoint(checkpoint: &HpoCheckpointArtifact) -> HpoResult<()> {
    if checkpoint.schema_version != HPO_CHECKPOINT_SCHEMA_VERSION
        || checkpoint.artifact_kind != N4MOPT_ARTIFACT_KIND
        || checkpoint.format != N4MOPT_FORMAT
        || checkpoint.abi_major != METHODS_ABI_MAJOR
        || checkpoint.abi_min_minor != METHODS_N4MOPT_MIN_ABI_MINOR
    {
        return Err(HpoError::InvalidCheckpoint {
            reason: "checkpoint schema, kind, or format is invalid".to_string(),
        });
    }
    Ok(())
}

/// Stable controller identity for the only portable numerical model admitted
/// to the first Methods HPO route.  Other model classes stay host/plugin-owned
/// and are rejected during HPO preflight rather than being silently evaluated
/// by a fixture or a replacement implementation.
pub const METHODS_PLS_CONTROLLER_ID: &str = NATIVE_PREDICTOR_METHODS_PLS_OWNER;

/// Stable controller identity for the native, prediction-input-only Ridge
/// meta-model used by the R2 nested-stacking route.  This is deliberately
/// separate from [`METHODS_PLS_CONTROLLER_ID`]: Methods HPO V1 remains PLS
/// only, while Ridge consumes scheduler-attested OOF prediction inputs rather
/// than an arbitrary raw feature matrix.
pub const METHODS_RIDGE_CONTROLLER_ID: &str = NATIVE_PREDICTOR_METHODS_RIDGE_OWNER;

/// Read a Methods optimizer reference after checking its portable envelope.
pub fn validate_methods_checkpoint_reference(
    reference: &dag_ml_core::HpoCheckpointReference,
) -> dag_ml_core::HpoResult<()> {
    reference.validate()?;
    if reference.abi_major != METHODS_ABI_MAJOR
        || reference.abi_min_minor != METHODS_N4MOPT_MIN_ABI_MINOR
    {
        return Err(HpoError::InvalidCheckpoint {
                reason: format!(
                    "checkpoint reference must declare Methods ABI {METHODS_ABI_MAJOR}.{METHODS_N4MOPT_MIN_ABI_MINOR}+ on both envelope and artifact"
                ),
            });
    }
    if reference.artifact.kind != N4MOPT_ARTIFACT_KIND {
        return Err(HpoError::InvalidCheckpoint {
            reason: "checkpoint reference must be a raw Methods-owned N4MOPT artifact".to_string(),
        });
    }
    Ok(())
}

/// Read a signed predictor and check its owner-specific execution evidence.
pub fn read_methods_predictor_package(
    json: &str,
) -> dag_ml_core::Result<dag_ml_core::PortablePredictorPackage> {
    let package = dag_ml_core::PortablePredictorPackage::from_json(json)?;
    validate_methods_bundle_controls(&package.execution_bundle)?;
    Ok(package)
}

/// Owner checks applied to a structurally validated archive on read and export.
pub(crate) fn validate_methods_bundle_controls(
    bundle: &dag_ml_core::ExecutionBundle,
) -> dag_ml_core::Result<()> {
    for record in &bundle.refit_artifacts {
        validate_methods_artifact(&record.artifact)?;
    }
    if let Some(state) = &bundle.native_hpo_resume_state {
        validate_methods_checkpoint(&state.checkpoint)
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
    }
    if let Some(state) = &bundle.native_fold_hpo_state {
        super::phase_controls::validate_methods_fold_studies(state)?;
    }
    Ok(())
}

#[cfg(test)]
mod native_predictor_descriptor_tests {
    use super::*;
    use dag_ml_core::{
        ControllerId, NativePredictorDescriptorV1, NativePredictorDimensionsV1,
        NativePredictorPipelineV1, NativePredictorWriterAbiV1, NATIVE_PREDICTOR_CAPABILITY_AFFINE,
        NATIVE_PREDICTOR_CAPABILITY_PIPELINE, NATIVE_PREDICTOR_CAPABILITY_PREDICT,
        NATIVE_PREDICTOR_CAPABILITY_TRANSFORM, NATIVE_PREDICTOR_DESCRIPTOR_SCHEMA_VERSION_V1,
        NATIVE_PREDICTOR_DESCRIPTOR_TYPE_V1, NATIVE_PREDICTOR_PIPELINE_FINGERPRINT_FNV1A64_V1,
    };

    fn signed_descriptor(
        owner: &str,
        algorithm: i32,
        capabilities: u64,
        n_components: i32,
    ) -> NativePredictorDescriptorV1 {
        let mut descriptor = NativePredictorDescriptorV1 {
            descriptor_type: NATIVE_PREDICTOR_DESCRIPTOR_TYPE_V1.to_string(),
            schema_version: NATIVE_PREDICTOR_DESCRIPTOR_SCHEMA_VERSION_V1,
            artifact_sha256: "a".repeat(64),
            owner_controller: ControllerId::new(owner).unwrap(),
            format: NATIVE_PREDICTOR_FORMAT_N4MM.to_string(),
            format_version: 1,
            writer_abi: NativePredictorWriterAbiV1 {
                major: 2,
                minor: 4,
                patch: 0,
            },
            storage_algorithm: algorithm,
            capabilities,
            dimensions: NativePredictorDimensionsV1 {
                training_samples: 8,
                n_features: 3,
                n_targets: 1,
                n_components,
            },
            pipeline: None,
            descriptor_fingerprint: String::new(),
        };
        descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
        descriptor
    }

    #[test]
    fn pure_descriptor_validation_rejects_controller_algorithm_capability_and_dimension_spoofs() {
        validate_methods_predictor_descriptor(&signed_descriptor(
            NATIVE_PREDICTOR_METHODS_PLS_OWNER,
            NATIVE_PREDICTOR_ALGORITHM_PLS,
            NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_TRANSFORM,
            1,
        ))
        .unwrap();
        validate_methods_predictor_descriptor(&signed_descriptor(
            NATIVE_PREDICTOR_METHODS_RIDGE_OWNER,
            NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR,
            NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_AFFINE,
            0,
        ))
        .unwrap();

        let invalid = [
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_RIDGE_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_PLS,
                NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_TRANSFORM,
                1,
            ),
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_PLS_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR,
                NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_AFFINE,
                0,
            ),
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_PLS_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_PLS,
                NATIVE_PREDICTOR_CAPABILITY_TRANSFORM,
                1,
            ),
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_RIDGE_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR,
                NATIVE_PREDICTOR_CAPABILITY_PREDICT,
                0,
            ),
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_PLS_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_PLS,
                NATIVE_PREDICTOR_CAPABILITY_PREDICT,
                0,
            ),
            signed_descriptor(
                NATIVE_PREDICTOR_METHODS_RIDGE_OWNER,
                NATIVE_PREDICTOR_ALGORITHM_IMPORTED_LINEAR,
                NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_AFFINE,
                1,
            ),
        ];
        for descriptor in invalid {
            assert!(validate_methods_predictor_descriptor(&descriptor)
                .unwrap_err()
                .to_string()
                .contains("not product-supported"));
        }
    }

    #[test]
    fn pipeline_descriptor_is_additive_and_keeps_historical_json_shape() {
        let historical = signed_descriptor(
            NATIVE_PREDICTOR_METHODS_PLS_OWNER,
            NATIVE_PREDICTOR_ALGORITHM_PLS,
            NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_TRANSFORM,
            1,
        );
        assert!(serde_json::to_value(&historical)
            .unwrap()
            .get("pipeline")
            .is_none());
        assert_eq!(
            historical.descriptor_fingerprint,
            historical.compute_fingerprint().unwrap()
        );

        let mut pipeline = historical;
        pipeline.format_version = 2;
        pipeline.capabilities |= NATIVE_PREDICTOR_CAPABILITY_PIPELINE;
        pipeline.pipeline = Some(NativePredictorPipelineV1 {
            pipeline_type: NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1.to_string(),
            schema_version: 1,
            operator_count: 2,
            raw_n_features: 3,
            model_n_features: 3,
            fingerprint_algorithm: NATIVE_PREDICTOR_PIPELINE_FINGERPRINT_FNV1A64_V1.to_string(),
            native_fingerprint: "0123456789abcdef".to_string(),
            savgol_window: 3,
            savgol_poly_degree: 2,
        });
        pipeline.descriptor_fingerprint = pipeline.compute_fingerprint().unwrap();
        pipeline.validate().unwrap();
        validate_methods_predictor_descriptor(&pipeline).unwrap();

        let mut missing_capability = pipeline.clone();
        missing_capability.capabilities &= !NATIVE_PREDICTOR_CAPABILITY_PIPELINE;
        missing_capability.descriptor_fingerprint =
            missing_capability.compute_fingerprint().unwrap();
        assert!(validate_methods_predictor_descriptor(&missing_capability).is_err());

        let mut wrong_format = pipeline;
        wrong_format.format_version = 1;
        wrong_format.descriptor_fingerprint = wrong_format.compute_fingerprint().unwrap();
        assert!(validate_methods_predictor_descriptor(&wrong_format).is_err());
    }

    #[test]
    fn component_resolution_v3_keeps_pls_pipeline_and_abi_guards() {
        let mut descriptor = signed_descriptor(
            NATIVE_PREDICTOR_METHODS_PLS_OWNER,
            NATIVE_PREDICTOR_ALGORITHM_PLS,
            NATIVE_PREDICTOR_CAPABILITY_PREDICT | NATIVE_PREDICTOR_CAPABILITY_TRANSFORM,
            1,
        );
        descriptor.format_version = 3;
        descriptor.writer_abi.minor = super::METHODS_COMPONENT_RESOLUTION_N4MM_MIN_ABI_MINOR;
        descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
        descriptor.validate().unwrap();
        validate_methods_predictor_descriptor(&descriptor).unwrap();
        let plain = descriptor.clone();

        descriptor.capabilities |= NATIVE_PREDICTOR_CAPABILITY_PIPELINE;
        descriptor.pipeline = Some(NativePredictorPipelineV1 {
            pipeline_type: NATIVE_PREDICTOR_PIPELINE_TYPE_SNV_SAVGOL_V1.to_string(),
            schema_version: 1,
            operator_count: 2,
            raw_n_features: 3,
            model_n_features: 3,
            fingerprint_algorithm: NATIVE_PREDICTOR_PIPELINE_FINGERPRINT_FNV1A64_V1.to_string(),
            native_fingerprint: "0123456789abcdef".to_string(),
            savgol_window: 3,
            savgol_poly_degree: 2,
        });
        descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
        descriptor.validate().unwrap();
        validate_methods_predictor_descriptor(&descriptor).unwrap();

        let mut missing_pipeline = descriptor.clone();
        missing_pipeline.pipeline = None;
        let mut missing_capability = descriptor.clone();
        missing_capability.capabilities &= !NATIVE_PREDICTOR_CAPABILITY_PIPELINE;
        let mut old_reader = plain.clone();
        old_reader.writer_abi.minor -= 1;
        let mut wrong_owner = plain.clone();
        wrong_owner.owner_controller =
            ControllerId::new(NATIVE_PREDICTOR_METHODS_RIDGE_OWNER).unwrap();
        let mut future = plain.clone();
        future.format_version = 4;
        let mut wrong_dimensions = descriptor;
        wrong_dimensions.pipeline.as_mut().unwrap().model_n_features = 4;
        for mut invalid in [
            missing_pipeline,
            missing_capability,
            old_reader,
            wrong_owner,
            future,
            wrong_dimensions,
        ] {
            invalid.descriptor_fingerprint = invalid.compute_fingerprint().unwrap();
            assert!(validate_methods_predictor_descriptor(&invalid).is_err());
        }
        let mut tampered = plain;
        tampered.dimensions.n_features += 1;
        assert!(tampered.validate().is_err());
    }

    #[test]
    fn missing_estimator_metadata_and_wrong_predictor_kind_are_refused_by_owner() {
        let mut artifact: dag_ml_core::ArtifactRef = serde_json::from_value(serde_json::json!({
            "id":"a:missing", "controller_id":"controller:n4m.regressor", "kind":NATIVE_ESTIMATOR_ARTIFACT_KIND
        })).unwrap();
        artifact.validate().unwrap();
        assert!(validate_methods_artifact(&artifact)
            .unwrap_err()
            .to_string()
            .contains("must carry a native estimator descriptor"));
        let descriptor = signed_descriptor(
            NATIVE_PREDICTOR_METHODS_PLS_OWNER,
            NATIVE_PREDICTOR_ALGORITHM_PLS,
            NATIVE_PREDICTOR_CAPABILITY_PREDICT,
            1,
        );
        artifact.controller_id = descriptor.owner_controller.clone();
        artifact.kind = "foreign".into();
        artifact.backend = Some(dag_ml_core::ArtifactBackend::Raw);
        artifact.content_fingerprint = Some(descriptor.artifact_sha256.clone());
        artifact.abi_major = Some(2);
        artifact.abi_min_minor = Some(0);
        artifact.native_predictor_descriptor = Some(descriptor);
        artifact.validate().unwrap();
        assert!(validate_methods_artifact(&artifact)
            .unwrap_err()
            .to_string()
            .contains("does not match its native predictor descriptor"));
    }
}
