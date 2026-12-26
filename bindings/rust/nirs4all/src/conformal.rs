//! Thin public calibration over DAG-ML's authenticated replay and kernels.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::methods::MethodsPlsController;
use dag_ml_core::{
    calibrate_attached_training_replay_with_derived_context, execute_attached_training_replay,
    ArtifactLoadMode, AttachedTrainingReplayInput, ConformalMultiTargetPolicy,
    ConformalSmallSamplePolicy, FittedArtifactMode, InMemoryArtifactStore, Phase,
    PortablePredictorPackage, RunId, RuntimeControllerRegistry, TrainingReplayRequest,
    TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
};
use serde_json::{json, Value};

pub use crate::conformal_rows::{
    calibrate_predictions, conformal_request, ConformalOptions, ConformalRows,
    PredictionCalibration,
};
use crate::conformal_rows::{ConformalRequest, PREDICTION_CALIBRATION_SCHEMA};
use crate::io_training::{DatasetPackage, DatasetPackageMethodsProvider};
use crate::n4a::{ArtifactKind, N4aManifest, N4aMember, N4aMemoryBudget};
use crate::n4a_file::{
    open_n4a_file, write_n4a_file, N4aStreamBase, N4aStreamInput, N4aStreamRequest,
};
use crate::n4a_native_package::LoadedNativePackage;
use crate::n4a_owner_portable::validate_independent_record;
use crate::native_methods_replay::configure_methods_runtime_for_source;

/// Structured cohorts retain IO schema/physical identity; positional inputs
/// explicitly supply only matrix columns and sample identities.
pub enum UncertaintyCohortInput<'a> {
    Dataset {
        record: &'a Value,
        source_id: Option<&'a str>,
    },
    Positional {
        x: &'a [Vec<f64>],
        sample_ids: &'a [String],
    },
}

pub struct ResolvedUncertaintyCohort {
    pub sample_ids: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub source_id: String,
    pub diagnostics: BTreeMap<String, Value>,
    pub dataset_package: Option<DatasetPackage>,
    /// What the user has to know about the bands of the rows.
    pub warnings: Vec<String>,
}

fn uncertainty_package(archive: &LoadedNativePackage) -> Result<PortablePredictorPackage, String> {
    archive
        .predictor_package()
        .cloned()
        .map_err(|e| e.to_string())
}

/// Resolve one independent cohort before native uncertainty replay and sealing.
pub fn resolve_uncertainty_cohort(
    archive: &LoadedNativePackage,
    input: UncertaintyCohortInput<'_>,
) -> Result<ResolvedUncertaintyCohort, String> {
    let pkg = uncertainty_package(archive)?;
    let bindings: Vec<_> = pkg
        .template
        .campaign
        .data_bindings
        .values()
        .flatten()
        .collect();
    let [binding] = bindings.as_slice() else {
        return Err("uncertainty requires one source binding".into());
    };
    let [source_id] = binding.source_ids.as_slice() else {
        return Err("uncertainty requires one selected source".into());
    };
    let [output] = pkg.output_bindings.as_slice() else {
        return Err("uncertainty requires one output".into());
    };
    if output.target_names.len() != 1 {
        return Err("uncertainty requires one numeric target".into());
    }
    let source_id = source_id.to_string();
    let mut warnings = Vec::new();
    let (sample_ids, x, relations, dataset_package, diagnostics) = match input {
        UncertaintyCohortInput::Dataset {
            record,
            source_id: requested,
        } => {
            if requested.is_some_and(|requested| requested != source_id) {
                return Err("uncertainty source differs from the frozen predictor".into());
            }
            let mut normalized =
                nirs4all_io_crate::core::public_dataset::normalize_dataset(record)?;
            validate_independent_record(&normalized)?;
            let expected = pkg
                .template
                .campaign
                .metadata
                .get("raw_source_schema")
                .ok_or("structured uncertainty requires an archived input schema")?;
            let sources = normalized["dataset"]["sources"].as_array_mut();
            for source in sources.into_iter().flatten() {
                if source["name"] == source_id {
                    use nirs4all_io_crate::core::bands::take_training_bands;
                    warnings.extend(take_training_bands(source, expected)?);
                }
            }
            let raw = &normalized["dataset"];
            let schema = nirs4all_io_crate::core::public_dataset::public_source_schema(
                &normalized,
                &source_id,
            )?;
            if nirs4all_io_crate::core::public_dataset::canonical_content_bytes(&schema)?
                != nirs4all_io_crate::core::public_dataset::canonical_content_bytes(expected)?
            {
                return Err("uncertainty source schema differs from the frozen predictor".into());
            }
            // IO enforces numeric rank-2, complete presence and storage limits.
            let dataset = nirs4all_io_crate::core::public_dataset::dense_dataset_package(
                &normalized,
                &source_id,
            )?;
            let provider =
                nirs4all_io_dagml::PackageProvider::from_package_source(&dataset, &source_id)
                    .map_err(|e| e.to_string())?;
            let relations = crate::io_training::convert_relations(
                provider
                    .envelope()
                    .coordinator_relations
                    .as_ref()
                    .ok_or("uncertainty requires IO sample relations")?,
            )?;
            let source = raw["sources"]
                .as_array()
                .ok_or("uncertainty sources missing")?
                .iter()
                .find(|source| source["name"] == source_id)
                .ok_or("uncertainty source missing")?;
            let ids: Vec<String> =
                serde_json::from_value(raw["sample_ids"].clone()).map_err(|e| e.to_string())?;
            let x: Vec<Vec<f64>> = serde_json::from_value(source["array"]["values"].clone())
                .map_err(|e| e.to_string())?;
            (
                ids,
                x,
                relations,
                Some(dataset),
                BTreeMap::from([
                    (
                        "uncertainty_input_contract".into(),
                        json!("nirs4all.dataset.v1"),
                    ),
                    (
                        "uncertainty_schema_validation".into(),
                        json!("io_source_schema"),
                    ),
                    (
                        "uncertainty_physical_identity_validation".into(),
                        json!("independent_physical_samples"),
                    ),
                ]),
            )
        }
        UncertaintyCohortInput::Positional { x, sample_ids } => {
            let relations =
                serde_json::from_value(json!({"records": sample_ids.iter().map(|id| json!({
                "observation_id": id, "sample_id": id, "source_id": source_id,
                "group_id": null, "origin_sample_id": null, "is_augmented": false,
            })).collect::<Vec<_>>()}))
                .map_err(|e| e.to_string())?;
            (
                sample_ids.to_vec(),
                x.to_vec(),
                relations,
                None,
                BTreeMap::from([
                    ("uncertainty_input_contract".into(), json!("positional_matrix")),
                    ("uncertainty_schema_validation".into(), json!("unavailable")),
                    ("uncertainty_physical_identity_validation".into(), json!("sample_ids_only")),
                    ("uncertainty_limitations".into(), json!("Column order, axes and units are caller responsibilities; undeclared groups, origins and experimental units cannot be checked")),
                ]),
            )
        }
    };
    if x.is_empty()
        || x[0].is_empty()
        || x.len() != sample_ids.len()
        || x.iter()
            .any(|row| row.len() != x[0].len() || row.iter().any(|v| !v.is_finite()))
    {
        return Err("uncertainty requires a finite rectangular X aligned to identities".into());
    }
    dag_ml_core::public_robustness::validate_independent_uncertainty_cohort(&pkg, &relations)
        .map_err(|e| e.to_string())?;
    Ok(ResolvedUncertaintyCohort {
        sample_ids,
        x,
        source_id,
        diagnostics,
        dataset_package,
        warnings,
    })
}

/// Calibrate the archived winner on a distinct target-bound IO cohort; no FIT.
pub struct CalibrateArchiveRequest<'a> {
    pub model_archive: &'a Path,
    pub calibration_record: &'a Value,
    pub source_id: Option<&'a str>,
    pub methods_library_path: &'a Path,
    pub archive_path: &'a Path,
    pub run_id: &'a str,
    pub coverages: Vec<f64>,
    pub small_sample_policy: ConformalSmallSamplePolicy,
}

pub fn calibrate_archive(input: CalibrateArchiveRequest<'_>) -> Result<Value, String> {
    calibrate_archive_selected(input, None, crate::n4a::N4aMemoryBudget::host_allocator())
}

/// Select the declared calibration operation and authorize its working memory.
pub fn calibrate_archive_selected(
    input: CalibrateArchiveRequest<'_>,
    entrypoint: Option<&str>,
    budget: crate::n4a::N4aMemoryBudget,
) -> Result<Value, String> {
    crate::workflow::preflight_workflow_archive_path(input.archive_path)?;
    let base = crate::n4a_file::open_n4a_file(input.model_archive, budget)
        .map_err(|e| crate::n4a_native_package::native_package_transport_error(e).to_string())?;
    calibrate_archive_from_file(input, &base, entrypoint, budget)
}

/// Keep the immutable source handle through closure validation and carry/write.
pub fn calibrate_archive_from_file(
    input: CalibrateArchiveRequest<'_>,
    base: &crate::n4a_file::N4aFile,
    entrypoint: Option<&str>,
    budget: crate::n4a::N4aMemoryBudget,
) -> Result<Value, String> {
    let archive = crate::n4a_native_package::read_native_package_from_file(
        base,
        entrypoint,
        "calibrate-external",
        budget,
    )
    .map_err(|e| e.to_string())?;
    let pkg = archive
        .predictor_package()
        .map_err(|e| e.to_string())?
        .clone();
    let mut training = archive
        .training_outcome()
        .map_err(|e| e.to_string())?
        .clone();
    if crate::methods_contracts::is_browser_role_package(&pkg) {
        return Err(crate::methods_contracts::BROWSER_ROLE_REFUSAL.into());
    }
    if training.outcome_fingerprint != pkg.training_outcome.outcome_fingerprint {
        return Err("training outcome differs from archived package".into());
    }
    if pkg.conformal_calibration.is_some() {
        return Err(
            "archive is already calibrated; calibrate the original frozen predictor".into(),
        );
    }
    let cohort = resolve_uncertainty_cohort(
        &archive,
        UncertaintyCohortInput::Dataset {
            record: input.calibration_record,
            source_id: input.source_id,
        },
    )?;
    let calibration_dataset = cohort
        .dataset_package
        .as_ref()
        .ok_or("calibration requires an IO dataset")?;
    let [requirement] = training.execution_bundle.data_requirements.as_slice() else {
        return Err("calibration supports one data requirement".into());
    };
    let [binding] = training.outputs.as_slice() else {
        return Err("calibration supports one output binding".into());
    };
    let binding_id = binding.binding.binding_id.clone();
    let mut provider = DatasetPackageMethodsProvider::new(calibration_dataset, &cohort.source_id)?;
    if provider.relations().records.iter().any(|record| {
        record
            .group_id
            .as_ref()
            .is_some_and(|id| id.as_str() != record.sample_id.as_str())
            || record
                .origin_sample_id
                .as_ref()
                .is_some_and(|id| id != &record.sample_id)
            || record.is_augmented
    }) {
        return Err("this calibration of one record requires independent physical samples; for repeated scans, groups or other units, use calibrate_predictions on the predicted rows".into());
    }
    provider.bind_replay_requirement(requirement)?;
    let envelopes = BTreeMap::from([(requirement.key(), provider.external_envelope().clone())]);
    let mut request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: format!("calibrate:{}", input.run_id),
        source_outcome_fingerprint: training.outcome_fingerprint.clone(),
        phase: Phase::Predict,
        data_envelope_keys: vec![requirement.key()],
        output_binding_ids: vec![binding_id.clone()],
        request_fingerprint: String::new(),
    };
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    let runtime = configure_methods_runtime_for_source(input.methods_library_path)
        .map_err(|e| e.to_string())?;
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MethodsPlsController::new(runtime.clone())))
        .map_err(|e| e.to_string())?;
    if pkg.execution_bundle.native_hpo_resume_state.is_some() {
        controllers
            .register(Box::new(
                crate::methods::MethodsNativeRegressionController::new(runtime),
            ))
            .map_err(|e| e.to_string())?;
    }
    let artifacts = InMemoryArtifactStore::new();
    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &training,
        request: &request,
        outcome_id: format!("outcome:{}", input.run_id),
        run_id: RunId::new(input.run_id).map_err(|e| e.to_string())?,
        controllers: &controllers,
        data_provider: &provider,
        artifact_store: &artifacts,
        data_envelopes: &envelopes,
        warnings: cohort.warnings,
        diagnostics: cohort.diagnostics,
    })
    .map_err(|e| e.to_string())?;
    let truth = provider.conformal_truth(&replay, &binding_id)?;
    let calibration = calibrate_attached_training_replay_with_derived_context(
        &mut training,
        &replay,
        &binding_id,
        provider.relations(),
        truth,
        input.coverages,
        ConformalMultiTargetPolicy::Marginal,
        input.small_sample_policy,
    )
    .map_err(|e| e.to_string())?;
    let package = training
        .to_portable_predictor_package(
            format!("package:{}", input.run_id),
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .map_err(|e| e.to_string())?;
    let reference = crate::n4a_native_package::write_calibrated_native_package_file(
        input.archive_path,
        base,
        &archive,
        &serde_json::to_vec(&training).map_err(|e| e.to_string())?,
        &serde_json::to_vec(&package).map_err(|e| e.to_string())?,
        &format!("archive:{}", input.run_id),
        budget,
    )
    .map_err(|e| e.to_string())?;
    Ok(
        json!({"schema": "nirs4all.calibrated.v1", "calibration": calibration,
        "calibration_replay": replay, "archive_sha256": reference.archive_sha256(),
        "model_archive": input.archive_path, "training_outcome": training}),
    )
}

pub(crate) const CALIBRATION_MEMBER: &str = "conformal/calibration.json";

/// Identity of each model of a file: a calibration belongs to these models only.
fn model_identities(manifest: &N4aManifest) -> BTreeMap<String, String> {
    let models = manifest.artifacts.iter();
    let models = models.filter(|a| matches!(a.kind, ArtifactKind::Model | ArtifactKind::FullRefit));
    models
        .map(|a| (a.id.clone(), a.identity.fingerprint.clone()))
        .collect()
}

/// Whether equal names mean equal samples in the training rows and in these rows.
///
/// A host numbers the rows that have no name: `s12`, or `<content hash>.s12`. Such a number
/// means something in the same dataset only, which the hash proves and `s12` alone does not.
fn same_naming(training: &BTreeSet<String>, rows: &[String]) -> bool {
    fn dataset(name: &str) -> Option<&str> {
        let (hash, number) = name.rsplit_once('.').unwrap_or(("", name));
        let digits = number.strip_prefix('s').unwrap_or_default();
        let numbered = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
        let hash = hash.strip_prefix("n4a.").unwrap_or(hash);
        let hashed = hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit());
        match numbered {
            true if name == number => None,
            true if hashed => Some(hash),
            _ => Some(""),
        }
    }
    let known = training.iter().map(|name| dataset(name));
    let known = known.collect::<Option<BTreeSet<_>>>();
    known.is_some_and(|known| {
        rows.iter().all(|name| match dataset(name) {
            Some(hash) => known.contains(hash),
            None => known.contains(""),
        })
    })
}

/// Calibrate the model of a `.n4a` from its predictions, and write a new file that holds
/// both. The training samples and groups that a native model records are added to the ones
/// of `options`.
pub fn calibrate_n4a_predictions(
    source: &Path,
    rows: &ConformalRows,
    mut options: ConformalOptions,
    destination: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let file = open_n4a_file(source, budget).map_err(|e| e.to_string())?;
    // A file of a host model has no native owner proof: its training samples stay unknown.
    let snapshot = crate::n4a_owner::owner_snapshot(&file, budget).ok();
    let proofs = snapshot
        .iter()
        .flat_map(|s| s.context.owner_proofs.values());
    for proof in proofs {
        let (mut samples, mut groups) = (BTreeSet::new(), BTreeSet::new());
        if let Some(package) = proof.predictor_package() {
            for entry in &package.training_influence.entries {
                samples.extend(entry.physical_sample_ids.iter().map(ToString::to_string));
                samples.extend(entry.origin_sample_ids.iter().map(ToString::to_string));
                groups.extend(entry.group_ids.iter().map(ToString::to_string));
            }
        }
        if let Some(package) = proof.initial_refit_package() {
            for record in &package.training_relations.records {
                samples.insert(record.sample_id.to_string());
                samples.extend(record.origin_sample_id.iter().map(ToString::to_string));
                groups.extend(record.group_id.iter().map(ToString::to_string));
            }
        }
        let mut names = rows
            .sample_ids
            .iter()
            .chain(rows.origin_ids.iter().flatten());
        let seen = names.any(|name| samples.contains(name));
        // Without a shared name, "none" needs names that mean the same thing on both sides.
        if seen || !samples.is_empty() && same_naming(&samples, &rows.sample_ids) {
            let known = options.training_ids.get_or_insert_with(BTreeSet::new);
            known.extend(samples);
        }
        if !groups.is_empty() {
            let known = options.training_unit_ids.get_or_insert_with(BTreeSet::new);
            known.extend(groups);
        }
    }
    let mut manifest = file.metadata().manifest().clone();
    let mut calibration = calibrate_predictions(rows, &options)?;
    calibration.models = model_identities(&manifest);
    if calibration.models.is_empty() {
        return Err("the file holds no model to calibrate".into());
    }
    let bytes = serde_json::to_vec(&calibration).map_err(|e| e.to_string())?;
    let sha256 = crate::archive_codec::sha256(&bytes);
    let artifact = json!({
        "id": "conformal-calibration", "kind": "attachment", "owner": "nirs4all-core",
        "content_type": {"id": PREDICTION_CALIBRATION_SCHEMA, "version": 1},
        "identity": {"owner": "nirs4all-core", "schema": PREDICTION_CALIBRATION_SCHEMA,
            "schema_version": 1, "fingerprint_profile": "sha256", "fingerprint": sha256},
        "storage": {"kind": "embedded", "root_member": CALIBRATION_MEMBER,
            "member_paths": [CALIBRATION_MEMBER]},
        "requirements": null,
    });
    let artifact = serde_json::from_value(artifact).map_err(|e| e.to_string())?;
    manifest.artifacts.push(artifact);
    manifest.members.push(N4aMember {
        path: CALIBRATION_MEMBER.into(),
        byte_length: bytes.len() as u64,
        sha256,
    });
    let member = N4aStreamInput {
        path: CALIBRATION_MEMBER,
        source: &bytes,
    };
    let request = N4aStreamRequest {
        manifest,
        members: vec![member],
        base: Some(N4aStreamBase::File(&file)),
    };
    write_n4a_file(destination, request, budget).map_err(|e| e.to_string())?;
    Ok(calibration)
}

/// Read the calibration of a `.n4a`, for the models that it was made with.
pub fn load_n4a_calibration(
    path: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let file = open_n4a_file(path, budget).map_err(|e| e.to_string())?;
    let bytes = file
        .read_member(CALIBRATION_MEMBER, budget)
        .map_err(|e| format!("the file has no readable calibration of predictions: {e}"))?;
    let value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let calibration = PredictionCalibration::from_value(value)?;
    if calibration.models != model_identities(file.metadata().manifest()) {
        return Err("the models of the file changed after their calibration".into());
    }
    Ok(calibration)
}

/// [`conformal_request`] with a `.n4a`: `options` calibrate its model and write both to
/// `destination`, and rows alone receive the calibration that `archive` holds.
pub fn conformal_archive_request(
    request: &str,
    archive: &Path,
    destination: Option<&Path>,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let request: ConformalRequest = serde_json::from_str(request).map_err(|e| e.to_string())?;
    let rows = &request.rows;
    match (request.options, request.calibration, destination) {
        (Some(options), None, Some(destination)) => {
            calibrate_n4a_predictions(archive, rows, options, destination, budget)
                .map(|calibration| json!(calibration))
        }
        (None, None, None) => load_n4a_calibration(archive, budget)?.apply(rows),
        _ => Err("with an archive, give options and a destination, or rows alone".into()),
    }
}

pub use crate::conformal_json::{
    calibrate_workflow_replay_json, calibrated_prediction_json, conformal_metrics_json,
};
