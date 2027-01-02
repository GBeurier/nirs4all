pub const METHODS_ABI_MAJOR: u32 = 2;
pub const METHODS_RUNTIME_ABI_MINOR: u32 = 24;
pub const METHODS_N4ME_MIN_ABI_MINOR: u32 = 13;

pub const NATIVE_ESTIMATOR_FORMAT_N4ME: &str = "N4ME";
pub const NATIVE_ESTIMATOR_ARTIFACT_KIND: &str = "n4m_estimator";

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

/// Methods checks for a structurally validated artifact.
pub fn validate_methods_artifact(artifact: &dag_ml_core::ArtifactRef) -> dag_ml_core::Result<()> {
    use dag_ml_core::DagMlError;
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

/// Owner checks applied to a structurally validated archive on read and export.
pub(crate) fn validate_methods_bundle_controls(
    bundle: &dag_ml_core::ExecutionBundle,
) -> dag_ml_core::Result<()> {
    for record in &bundle.refit_artifacts {
        validate_methods_artifact(&record.artifact)?;
    }
    Ok(())
}
