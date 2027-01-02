//! Strict native scientific closure, independent of physical containers.
use dag_ml_core::artifact_facets::*;
use dag_ml_core::facet_refusal::*;
use dag_ml_core::{ArtifactBackend, FittedArtifactMode};
use dag_ml_core::{ArtifactLoadMode, FittedStates, PortablePredictorPackage, TrainingOutcome};
use std::collections::BTreeSet;

fn native_path(path: &str, extension: &str) -> bool {
    state_path(path, "methods/", extension)
}

fn state_path(path: &str, folder: &str, extension: &str) -> bool {
    path.starts_with(folder)
        && path.ends_with(extension)
        && !path.contains('\\')
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Validate the common raw/identity/coverage boundary and each supported family.
/// Opaque N4ME state is inspected by Methods at execution admission.
fn native_records(
    records: &[dag_ml_core::RefitArtifactRecord],
    raw_artifact_payloads: &FittedStates,
) -> FacetResult<()> {
    let mut ids = BTreeSet::new();
    let mut uris = BTreeSet::new();
    for record in records {
        let artifact = &record.artifact;
        artifact.validate_portable()?;
        crate::methods_contracts::validate_methods_artifact(artifact)?;
        if !ids.insert(&artifact.id) {
            return Err(mismatch("duplicate native refit artifact ID"));
        }
        let bytes = raw_artifact_payloads
            .get(&artifact.id)
            .ok_or_else(|| invalid_payload("missing native raw artifact payload"))?;
        let uri = artifact
            .uri
            .as_deref()
            .ok_or_else(|| invalid_payload("native artifact requires a portable URI"))?;
        if !uris.insert(uri) {
            return Err(mismatch("native artifact URIs must be unique"));
        }
        if artifact.backend != Some(ArtifactBackend::Raw)
            || artifact.size_bytes != Some(bytes.len() as u64)
            || artifact.content_fingerprint.as_deref() != Some(bytes.sha256())
        {
            return Err(mismatch("native raw payload, size or fingerprint mismatch"));
        }
        match artifact.kind.as_str() {
            crate::methods_contracts::NATIVE_ESTIMATOR_ARTIFACT_KIND => {
                if artifact.plugin.is_some()
                    || artifact.plugin_version.is_some()
                    || artifact.abi_major != Some(crate::methods_contracts::METHODS_ABI_MAJOR)
                    || artifact.abi_min_minor
                        != Some(crate::methods_contracts::METHODS_N4ME_MIN_ABI_MINOR)
                    || !native_path(uri, ".n4me")
                    || !bytes.starts_with(b"N4ME")
                {
                    return Err(invalid_payload("N4ME requires plugin-free raw state, safe methods/*.n4me URI and exact Methods ABI 2.13"));
                }
            }
            // Core does not read these bytes: the host that `plugin` names loads them.
            crate::methods::host::HOST_ESTIMATOR_ARTIFACT_KIND => {
                let operator = artifact.plugin.as_deref();
                if !operator.is_some_and(|operator| operator.contains(':'))
                    || artifact.abi_major.is_some()
                    || !state_path(uri, "host/", ".state")
                {
                    return Err(invalid_payload("a model of a host requires the operator with its language and a safe host/*.state URI"));
                }
            }
            _ => {
                return Err(unsupported_payload(format!(
                    "unsupported native artifact family `{}`",
                    artifact.kind
                )))
            }
        }
    }
    if ids.is_empty() || ids != raw_artifact_payloads.keys().collect::<BTreeSet<_>>() {
        return Err(mismatch(
            "native raw states must exactly cover all refit artifacts",
        ));
    }
    Ok(())
}

pub(crate) fn native_predictor(
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> FacetResult<()> {
    if package.fitted_artifact_mode != FittedArtifactMode::PortableRequired
        || package
            .artifact_bindings
            .iter()
            .any(|binding| binding.load_mode != ArtifactLoadMode::NativePortable)
    {
        return Err(invalid_payload(
            "native predictor refuses host-sidecar artifacts",
        ));
    }
    if let Some(caches) = &outcome.portable_prediction_caches {
        caches.validate_against_bundle(&outcome.execution_bundle)?;
    } else {
        let bundle = &outcome.execution_bundle;
        if !bundle.prediction_requirements.is_empty()
            || !bundle.prediction_caches.is_empty()
            || outcome
                .effective_plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
        {
            return Err(invalid_payload(
                "absent prediction caches require proof of no OOF cache dependency",
            ));
        }
    }
    native_records(
        &package.execution_bundle.refit_artifacts,
        &package.execution_bundle.raw_artifact_payloads,
    )?;
    let records = package
        .execution_bundle
        .refit_artifacts
        .iter()
        .map(|record| &record.artifact.id)
        .collect::<BTreeSet<_>>();
    let bindings = package
        .artifact_bindings
        .iter()
        .map(|binding| &binding.artifact_id)
        .collect::<BTreeSet<_>>();
    if records != bindings || bindings.len() != package.artifact_bindings.len() {
        return Err(mismatch(
            "native bindings must exactly cover all refit artifacts",
        ));
    }
    Ok(())
}
