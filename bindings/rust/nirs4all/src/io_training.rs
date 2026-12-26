//! Typed IO `DatasetPackage` to DAG-ML/Methods training composition.
//!
//! IO remains the authority for package materialization and numeric buffers;
//! DAG-ML remains the authority for folds, training, selection and replay.
//! This module only adapts their public provider contracts inside the portable
//! aggregate.

use std::collections::BTreeMap;
use std::path::Path;

use crate::methods::MethodsPlsController;
use dag_ml_core::{
    calibrate_attached_training_replay_with_derived_context, execute_attached_training_replay,
    ArtifactLoadMode, AttachedTrainingReplayInput, BundleId, ConformalCalibration,
    ConformalMultiTargetPolicy, ConformalSmallSamplePolicy, FittedArtifactMode,
    InMemoryArtifactStore, Phase, RunId, RuntimeControllerRegistry, TrainingExecutionInput,
    TrainingInfluenceManifest, TrainingOutcome, TrainingReplayOutcome, TrainingReplayRequest,
    TrainingRequest, TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
};
pub use nirs4all_io_dagml::DatasetPackage;

use crate::n4a::N4aMemoryBudget;
use crate::n4a_native_package::{write_native_package_file, NativePackageReference};
pub use crate::n4a_owner_portable::io_package_provider::DatasetPackageMethodsProvider;
pub(crate) use crate::n4a_owner_portable::io_package_provider::{
    convert_relations, validate_disjoint_calibration_relations,
};
use crate::native_methods_replay::configure_methods_runtime_for_source;

/// Closed PLS profiles exposed by the aggregate's canonical request builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalPlsProfile {
    /// PLS over the raw numeric spectrum matrix. Current ABI 2.20 writes N4MM 3;
    /// historical N4MM 1 archives remain readable.
    Raw,
    /// Native SNV → Savitzky-Golay → PLS over raw caller input. Current ABI
    /// 2.20 writes N4MM 3 with an attested pipeline; historical format 2 reads remain.
    SnvSavitzkyGolay,
}

/// Build the aggregate's bounded single-source PLS training request.
///
/// The provider remains authoritative for source, schema, relation and target
/// identities. The request contains one `pls` node with one component, either
/// raw or with the fixed native SNV + SG(window=5, degree=2) pipeline, and a
/// deterministic two-fold sample split. Declared folds and augmented, excluded,
/// origin-linked, duplicate or undersized cohorts are refused instead of being
/// silently reshaped into this narrow profile.
pub fn canonical_pls_training_request(
    provider: &DatasetPackageMethodsProvider,
    profile: CanonicalPlsProfile,
) -> Result<TrainingRequest, String> {
    if provider.declares_folds {
        return Err("canonical PLS makes its own two folds; use native_pipeline_training_request for declared folds".into());
    }
    base_regression_training_request(provider, profile, false)
}

pub(crate) fn base_regression_training_request(
    provider: &DatasetPackageMethodsProvider,
    profile: CanonicalPlsProfile,
    allow_origin_relations: bool,
) -> Result<TrainingRequest, String> {
    use crate::methods_contracts::RegressionData;

    if !allow_origin_relations
        && provider
            .relations()
            .records
            .iter()
            .any(|r| r.origin_sample_id.is_some())
    {
        return Err("canonical PLS requires unaugmented, included, origin-free samples".into());
    }
    let node_params = match profile {
        CanonicalPlsProfile::Raw => serde_json::json!({"n_components": 1}),
        CanonicalPlsProfile::SnvSavitzkyGolay => serde_json::json!({
            "n_components": 1,
            "pipeline": {
                "schema_version": 1,
                "pipeline_type": "n4m.snv_savgol_smooth.v1",
                "savgol_window": 5,
                "savgol_poly_degree": 2
            }
        }),
    };
    let mut request = crate::methods_contracts::base_regression_training_request(
        RegressionData {
            envelope: provider.external_envelope(),
            relations: provider.relations(),
            feature_set_id: provider.provider.feature_set_id(),
            source_id: provider.source_id(),
            target_names: provider.provider.target_names(),
        },
        false,
        node_params,
    )?;
    request.request_fingerprint = request
        .compute_fingerprint()
        .map_err(|error| error.to_string())?;
    request.validate().map_err(|error| error.to_string())?;
    Ok(request)
}

/// Closed input for native Methods training from an IO `DatasetPackage`.
pub struct DatasetPackageMethodsArchiveV2Request<'a> {
    pub dataset: &'a DatasetPackage,
    pub source_id: &'a str,
    pub training_request: &'a TrainingRequest,
    pub outcome_id: &'a str,
    pub run_id: RunId,
    pub bundle_id: BundleId,
    pub package_id: &'a str,
    pub archive_id: &'a str,
    pub archive_path: &'a Path,
    pub methods_library_path: &'a Path,
}

/// Native training evidence and the persisted Archive V2 identity.
pub struct DatasetPackageMethodsArchiveV2Outcome {
    pub training: TrainingOutcome,
    pub archive: NativePackageReference,
}

/// Closed input for native Methods training plus held-out conformal
/// calibration from two explicitly distinct IO packages.
pub struct DatasetPackageMethodsConformalArchiveV2Request<'a> {
    pub training_dataset: &'a DatasetPackage,
    pub training_source_id: &'a str,
    pub calibration_dataset: &'a DatasetPackage,
    pub calibration_source_id: &'a str,
    pub training_request: &'a TrainingRequest,
    pub coverages: Vec<f64>,
    pub multi_target_policy: ConformalMultiTargetPolicy,
    pub small_sample_policy: ConformalSmallSamplePolicy,
    pub outcome_id: &'a str,
    pub training_run_id: RunId,
    pub calibration_run_id: RunId,
    pub calibration_replay_request_id: &'a str,
    pub calibration_replay_outcome_id: &'a str,
    pub bundle_id: BundleId,
    pub package_id: &'a str,
    pub archive_id: &'a str,
    pub archive_path: &'a Path,
    pub methods_library_path: &'a Path,
}

/// Calibrated native training evidence and its persisted Archive V2 identity.
pub struct DatasetPackageMethodsConformalArchiveV2Outcome {
    pub training: TrainingOutcome,
    pub calibration: ConformalCalibration,
    pub calibration_replay: TrainingReplayOutcome,
    pub archive: NativePackageReference,
}

#[allow(clippy::too_many_arguments)]
#[path = "package_training.rs"]
mod package_training;
pub(crate) use package_training::{
    execute_dataset_package_methods_training, execute_ranked_training,
};

/// Train one package, replay a target-bound held-out package, delegate all
/// conformal derivation to DAG-ML, and persist the resulting Package V2.
/// Core only enforces aggregate identity, source and target-order boundaries.
pub fn train_dataset_package_methods_conformal_archive_v2(
    input: DatasetPackageMethodsConformalArchiveV2Request<'_>,
) -> Result<DatasetPackageMethodsConformalArchiveV2Outcome, String> {
    let training_provider =
        DatasetPackageMethodsProvider::new(input.training_dataset, input.training_source_id)?;
    let mut calibration_provider =
        DatasetPackageMethodsProvider::new(input.calibration_dataset, input.calibration_source_id)?;
    validate_disjoint_calibration_relations(
        training_provider.relations(),
        calibration_provider.relations(),
    )?;
    if training_provider.provider.target_names() != calibration_provider.provider.target_names() {
        return Err(
            "Core conformal calibration target order differs from training targets".to_string(),
        );
    }

    let mut artifacts = InMemoryArtifactStore::new();
    let mut training = execute_dataset_package_methods_training(
        &training_provider,
        input.training_request,
        input.outcome_id,
        input.training_run_id,
        input.bundle_id,
        input.methods_library_path,
        &mut artifacts,
    )?;
    let [requirement] = training.execution_bundle.data_requirements.as_slice() else {
        return Err(format!(
            "Core conformal Methods replay requires exactly one data requirement, got {}",
            training.execution_bundle.data_requirements.len()
        ));
    };
    let [binding] = training.outputs.as_slice() else {
        return Err(format!(
            "Core conformal Methods replay requires exactly one output binding, got {}",
            training.outputs.len()
        ));
    };
    if binding.binding.target_names != calibration_provider.provider.target_names() {
        return Err(
            "Core conformal calibration target order differs from signed training output"
                .to_string(),
        );
    }
    calibration_provider.bind_replay_requirement(requirement)?;
    let requirement_key = requirement.key();
    let data_envelopes = BTreeMap::from([(
        requirement_key.clone(),
        calibration_provider.external_envelope().clone(),
    )]);
    let mut replay_request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: input.calibration_replay_request_id.to_string(),
        source_outcome_fingerprint: training.outcome_fingerprint.clone(),
        phase: Phase::Predict,
        data_envelope_keys: vec![requirement_key],
        output_binding_ids: vec![binding.binding.binding_id.clone()],
        request_fingerprint: String::new(),
    };
    replay_request.request_fingerprint = replay_request
        .compute_fingerprint()
        .map_err(|error| error.to_string())?;
    replay_request
        .validate()
        .map_err(|error| error.to_string())?;
    let runtime = configure_methods_runtime_for_source(input.methods_library_path)
        .map_err(|error| error.to_string())?;
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MethodsPlsController::new(runtime)))
        .map_err(|error| error.to_string())?;
    let calibration_replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &training,
        request: &replay_request,
        outcome_id: input.calibration_replay_outcome_id.to_string(),
        run_id: input.calibration_run_id,
        controllers: &controllers,
        data_provider: &calibration_provider,
        artifact_store: &artifacts,
        data_envelopes: &data_envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .map_err(|error| error.to_string())?;
    let binding_id = binding.binding.binding_id.clone();
    let truth = calibration_provider.conformal_truth(&calibration_replay, &binding_id)?;
    let calibration = calibrate_attached_training_replay_with_derived_context(
        &mut training,
        &calibration_replay,
        &binding_id,
        calibration_provider.relations(),
        truth,
        input.coverages,
        input.multi_target_policy,
        input.small_sample_policy,
    )
    .map_err(|error| error.to_string())?;
    let package = training
        .to_portable_predictor_package(
            input.package_id,
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .map_err(|error| error.to_string())?;
    let archive = write_native_package_file(
        input.archive_path,
        Some(&serde_json::to_vec(&training).map_err(|error| error.to_string())?),
        &serde_json::to_vec(&package).map_err(|error| error.to_string())?,
        input.archive_id,
        N4aMemoryBudget::host_allocator(),
    )
    .map_err(|error| error.to_string())?;
    calibration_provider.release_all();
    training_provider.release_all();
    Ok(DatasetPackageMethodsConformalArchiveV2Outcome {
        training,
        calibration,
        calibration_replay,
        archive,
    })
}

/// Execute the selected IO package source through DAG-ML's typed training
/// operation and Methods controller, then persist the portable Package V2 as a
/// Core Archive V2. No Python, `SpectroDataset`, fallback or JSON round-trip is
/// involved.
pub fn train_dataset_package_methods_archive_v2(
    input: DatasetPackageMethodsArchiveV2Request<'_>,
) -> Result<DatasetPackageMethodsArchiveV2Outcome, String> {
    let provider = DatasetPackageMethodsProvider::new(input.dataset, input.source_id)?;
    let mut artifacts = InMemoryArtifactStore::new();
    let training = execute_dataset_package_methods_training(
        &provider,
        input.training_request,
        input.outcome_id,
        input.run_id,
        input.bundle_id,
        input.methods_library_path,
        &mut artifacts,
    )?;
    let package = training
        .to_portable_predictor_package(
            input.package_id,
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .map_err(|error| error.to_string())?;
    let archive = write_native_package_file(
        input.archive_path,
        Some(&serde_json::to_vec(&training).map_err(|error| error.to_string())?),
        &serde_json::to_vec(&package).map_err(|error| error.to_string())?,
        input.archive_id,
        N4aMemoryBudget::host_allocator(),
    )
    .map_err(|error| error.to_string())?;
    provider.release_all();
    Ok(DatasetPackageMethodsArchiveV2Outcome { training, archive })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use dag_ml_core::{
        DataBinding, GraphSpec, RunId, TrainingDataIdentity, TrainingRequest,
        TRAINING_REQUEST_SCHEMA_VERSION,
    };
    use nirs4all_io_crate::core::materialize::{
        AssembledDataset, Cell, Column, FoldProvenance, Frame, IdentityProvenance, Matrix,
        PartitionBlock,
    };
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::{
        predict_methods_archive_v2_matrix,
        predict_methods_archive_v2_matrix_conformal_presentation_v2,
        preflight_methods_archive_v2_library, MethodsArchiveMatrixPredictRequest,
    };

    fn matrix(rows: usize, columns: usize, values: &[f32]) -> Matrix {
        Matrix::new(
            values.iter().copied().map(f64::from).collect(),
            rows,
            columns,
        )
    }

    #[test]
    fn canonical_training_refuses_nontrain_and_missing_partition_authority() {
        let mut dataset = numeric_multi_source_package();
        dataset.folds.clear();
        let mut provider = DatasetPackageMethodsProvider::new(&dataset, "spectra").unwrap();
        canonical_pls_training_request(&provider, CanonicalPlsProfile::Raw).unwrap();
        for tags in [
            vec!["partition:test".into()],
            vec!["partition:predict".into()],
            vec![],
            vec!["partition:train".into(), "partition:test".into()],
        ] {
            provider.relations.records[0].tags = tags;
            let error =
                canonical_pls_training_request(&provider, CanonicalPlsProfile::Raw).unwrap_err();
            assert!(error.contains("only train partition"), "{error}");
        }
    }

    fn numeric_multi_source_package() -> DatasetPackage {
        let block = PartitionBlock {
            n_samples: 8,
            source_ids: vec!["spectra".into(), "markers".into()],
            x: vec![
                matrix(
                    8,
                    3,
                    &[
                        1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, 4.0, 8.0, 12.0, 5.0, 10.0,
                        15.0, 6.0, 12.0, 18.0, 7.0, 14.0, 21.0, 8.0, 16.0, 24.0,
                    ],
                ),
                matrix(
                    8,
                    2,
                    &[
                        0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,
                        0.0,
                    ],
                ),
            ],
            feature_headers: vec![
                vec!["1000".into(), "1010".into(), "1020".into()],
                vec!["marker_a".into(), "marker_b".into()],
            ],
            header_units: vec!["nm".into(), "category".into()],
            signal_types: vec![Some("absorbance".into()), None],
            processings: vec![vec![], vec![]],
            y: Some(matrix(8, 1, &[3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0])),
            y_headers: vec!["protein".into()],
            y_categorical: Default::default(),
            metadata: Some(Frame::from_columns(
                vec![
                    Column::from_cells(
                        "sample_id",
                        (1..=8)
                            .map(|index| Cell::Str(format!("sample.{index}")))
                            .collect(),
                    ),
                    Column::from_cells(
                        "observation_id",
                        (1..=8)
                            .map(|index| Cell::Str(format!("observation.{index}")))
                            .collect(),
                    ),
                    Column::from_cells(
                        "group_id",
                        (1..=8)
                            .map(|index| {
                                Cell::Str(if index <= 4 { "batch.a" } else { "batch.b" }.into())
                            })
                            .collect(),
                    ),
                ],
                "text",
            )),
            weights: None,
            weights_header: None,
            ..Default::default()
        };
        let mut assembled = AssembledDataset {
            findings: Default::default(),
            name: "data002-multi-source".into(),
            task_type: "regression".into(),
            signal_type: "absorbance".into(),
            n_sources: 2,
            blocks: Default::default(),
            folds: vec![
                (vec![4, 5, 6, 7], vec![0, 1, 2, 3]),
                (vec![0, 1, 2, 3], vec![4, 5, 6, 7]),
            ],
            fold_provenance: vec![
                FoldProvenance {
                    train_observation_ids: (5..=8)
                        .map(|index| format!("observation.{index}"))
                        .collect(),
                    validation_observation_ids: (1..=4)
                        .map(|index| format!("observation.{index}"))
                        .collect(),
                },
                FoldProvenance {
                    train_observation_ids: (1..=4)
                        .map(|index| format!("observation.{index}"))
                        .collect(),
                    validation_observation_ids: (5..=8)
                        .map(|index| format!("observation.{index}"))
                        .collect(),
                },
            ],
            repetition: None,
            identity: IdentityProvenance {
                source_ids: vec!["spectra".into(), "markers".into()],
                sample_id: Some("sample_id".into()),
                observation_id: Some("observation_id".into()),
                repetition_id: None,
                group_id: Some("group_id".into()),
            },
            aggregate: None,
            warnings: vec![],
            audits: vec![],
        };
        assembled.blocks.insert("train".to_string(), block);
        DatasetPackage::from_assembled(&assembled).expect("valid multi-source fixture package")
    }

    fn numeric_multi_target_package(identity_prefix: &str, target_offset: f32) -> DatasetPackage {
        let mut assembled = numeric_multi_source_package().to_assembled();
        assembled.name = format!("conformal-{identity_prefix}");
        let block = assembled.blocks.get_mut("train").unwrap();
        block.y = Some(matrix(
            8,
            2,
            &[
                3.0 + target_offset,
                1.5 + target_offset,
                5.0 + target_offset,
                2.5 + target_offset,
                7.0 + target_offset,
                3.5 + target_offset,
                9.0 + target_offset,
                4.5 + target_offset,
                11.0 + target_offset,
                5.5 + target_offset,
                13.0 + target_offset,
                6.5 + target_offset,
                15.0 + target_offset,
                7.5 + target_offset,
                17.0 + target_offset,
                8.5 + target_offset,
            ],
        ));
        block.y_headers = vec!["protein".into(), "moisture".into()];
        block.metadata = Some(Frame::from_columns(
            vec![
                Column::from_cells(
                    "sample_id",
                    (1..=8)
                        .map(|index| {
                            Cell::Str(if identity_prefix.is_empty() {
                                format!("sample.{index}")
                            } else {
                                format!("{identity_prefix}.sample.{index}")
                            })
                        })
                        .collect(),
                ),
                Column::from_cells(
                    "observation_id",
                    (1..=8)
                        .map(|index| {
                            Cell::Str(if identity_prefix.is_empty() {
                                format!("observation.{index}")
                            } else {
                                format!("{identity_prefix}.observation.{index}")
                            })
                        })
                        .collect(),
                ),
                Column::from_cells(
                    "group_id",
                    (1..=8)
                        .map(|index| {
                            let group = if index <= 4 { "batch.a" } else { "batch.b" };
                            Cell::Str(if identity_prefix.is_empty() {
                                group.to_string()
                            } else {
                                format!("{identity_prefix}.{group}")
                            })
                        })
                        .collect(),
                ),
            ],
            "text",
        ));
        assembled.fold_provenance = vec![
            FoldProvenance {
                train_observation_ids: (5..=8)
                    .map(|index| {
                        if identity_prefix.is_empty() {
                            format!("observation.{index}")
                        } else {
                            format!("{identity_prefix}.observation.{index}")
                        }
                    })
                    .collect(),
                validation_observation_ids: (1..=4)
                    .map(|index| {
                        if identity_prefix.is_empty() {
                            format!("observation.{index}")
                        } else {
                            format!("{identity_prefix}.observation.{index}")
                        }
                    })
                    .collect(),
            },
            FoldProvenance {
                train_observation_ids: (1..=4)
                    .map(|index| {
                        if identity_prefix.is_empty() {
                            format!("observation.{index}")
                        } else {
                            format!("{identity_prefix}.observation.{index}")
                        }
                    })
                    .collect(),
                validation_observation_ids: (5..=8)
                    .map(|index| {
                        if identity_prefix.is_empty() {
                            format!("observation.{index}")
                        } else {
                            format!("{identity_prefix}.observation.{index}")
                        }
                    })
                    .collect(),
            },
        ];
        DatasetPackage::from_assembled(&assembled).expect("valid multi-target fixture package")
    }

    fn training_request(provider: &DatasetPackageMethodsProvider) -> TrainingRequest {
        let envelope = provider.external_envelope();
        let relation_fingerprint = envelope.relation_fingerprint.clone().unwrap();
        let binding: DataBinding = serde_json::from_value(serde_json::json!({
            "node_id": "model:pls",
            "input_name": "x",
            "request_id": "io:data002:spectra",
            "schema_fingerprint": envelope.schema_fingerprint,
            "plan_fingerprint": envelope.plan_fingerprint,
            "relation_fingerprint": relation_fingerprint,
            "output_representation": "tabular_numeric",
            "feature_set_id": "spectra",
            "source_ids": ["spectra"],
            "require_relations": true,
            "view_policy": {
                "fit_partition": "fold_train",
                "predict_partition": "fold_validation",
                "include_augmented_train": false,
                "include_augmented_validation": false,
                "include_excluded": false,
                "require_sample_ids": true
            },
            "metadata": {}
        }))
        .unwrap();
        let identity = TrainingDataIdentity::from_binding_envelope(&binding, envelope).unwrap();
        let graph: GraphSpec = serde_json::from_value(serde_json::json!({
            "id": "data002-methods-pls",
            "interface": {
                "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": "selected IO numeric source"}],
                "outputs": [{"name": "prediction", "kind": "prediction", "representation": null, "cardinality": "one", "description": "PLS prediction"}]
            },
            "nodes": [{
                "id": "model:pls",
                "kind": "model",
                "operator": "pls",
                "params": {"n_components": 1},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
                    "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]
                },
                "metadata": {},
                "seed_label": null
            }],
            "edges": [],
            "search_space_fingerprint": null,
            "metadata": {}
        }))
        .unwrap();
        let campaign = serde_json::from_value(serde_json::json!({
            "id": "campaign:data002",
            "root_seed": 91,
            "leakage_policy": {
                "split_unit": "group",
                "forbid_origin_cross_fold": true,
                "allow_observation_split_with_shared_target": false,
                "require_group_ids": true,
                "unsafe_flags": []
            },
            "aggregation_policy": {
                "aggregation_level": "sample",
                "method": "mean",
                "weights": "none",
                "emit_parallel_metrics": true,
                "selection_metric_level": "sample",
                "store_raw_predictions": true,
                "store_aggregated_predictions": true
            },
            "split_invocation": {
                "id": "io:folds",
                "controller_id": null,
                "leakage_policy": {
                    "split_unit": "group",
                    "forbid_origin_cross_fold": true,
                    "allow_observation_split_with_shared_target": false,
                    "require_group_ids": true,
                    "unsafe_flags": []
                },
                "params": {"kind": "precomputed"},
                "fold_set": {
                    "id": "io:folds",
                    "sample_ids": ["sample.1", "sample.2", "sample.3", "sample.4", "sample.5", "sample.6", "sample.7", "sample.8"],
                    "folds": [
                        {"fold_id": "io.fold.0", "train_sample_ids": ["sample.5", "sample.6", "sample.7", "sample.8"], "validation_sample_ids": ["sample.1", "sample.2", "sample.3", "sample.4"], "metadata": {}},
                        {"fold_id": "io.fold.1", "train_sample_ids": ["sample.1", "sample.2", "sample.3", "sample.4"], "validation_sample_ids": ["sample.5", "sample.6", "sample.7", "sample.8"], "metadata": {}}
                    ],
                    "sample_groups": {
                        "sample.1": "batch.a", "sample.2": "batch.a", "sample.3": "batch.a", "sample.4": "batch.a",
                        "sample.5": "batch.b", "sample.6": "batch.b", "sample.7": "batch.b", "sample.8": "batch.b"
                    }
                }
            },
            "generation": {"strategy": "none", "dimensions": [], "max_variants": 1},
            "shape_plans": {
                "model:pls": {
                    "node_id": "model:pls",
                    "input_granularity": "sample",
                    "target_granularity": "sample",
                    "fit_rows": "fold_train",
                    "predict_rows": "fold_validation",
                    "feature_namespace": "spectra",
                    "feature_schema_fingerprint": null,
                    "target_space": "raw",
                    "aggregation_policy": {
                        "aggregation_level": "sample", "method": "mean", "weights": "none",
                        "emit_parallel_metrics": true, "selection_metric_level": "sample",
                        "store_raw_predictions": true, "store_aggregated_predictions": true
                    },
                    "augmentation_policy": {
                        "sample_scope": "train_only", "feature_scope": "train_only",
                        "require_origin_id": true, "inherit_group": true, "inherit_target": true
                    },
                    "selection_policy": {"scope": "none", "store_masks": true, "allow_schema_mismatch_on_join": false}
                }
            },
            "data_bindings": {"model:pls": [binding]},
            "metadata": {}
        }))
        .unwrap();
        let manifests = serde_json::from_value(serde_json::json!([{
            "controller_id": "controller:methods.pls",
            "controller_version": "libn4m-2.5",
            "operator_kind": "model",
            "priority": 0,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
            "output_ports": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}],
            "data_requirements": null,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "emits_artifacts", "stateful", "supports_portable_full_refit"],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable"
        }]))
        .unwrap();
        let target_names = provider.provider.target_names().to_vec();
        let target_units = vec![None::<String>; target_names.len()];
        let class_labels = vec![Vec::<String>::new(); target_names.len()];
        let options = serde_json::from_value(serde_json::json!({
            "refit": true,
            "refit_strategy": "refit_one",
            "seed": 91,
            "selection": {
                "id": "selection:rmse",
                "metric": {"name": "rmse", "objective": "minimize"},
                "required_metric_level": "sample",
                "require_finite": true,
                "evaluation_scope": "oof"
            },
            "selection_output_id": "output:prediction",
            "outputs": [{
                "output_id": "output:prediction", "node_id": "model:pls", "port_name": "oof",
                "prediction_level": "sample", "unit_level": "physical_sample",
                "prediction_kind": "regression_point", "target_names": target_names,
                "target_units": target_units, "class_labels": class_labels, "output_order": "target_order", "target_space": "raw"
            }],
            "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
            "resources": {"cpu_threads": 1, "memory_bytes": null, "gpu_devices": [], "wall_time_ms": null},
            "artifacts": {"cv_artifacts": "discard", "prediction_caches": "retain", "fitted_artifacts": "portable_required"}
        }))
        .unwrap();
        let mut request = TrainingRequest {
            schema_version: TRAINING_REQUEST_SCHEMA_VERSION,
            request_id: "training:data002".into(),
            plan_id: "plan:data002".into(),
            graph,
            campaign,
            controller_manifests: manifests,
            data_identities: vec![identity],
            parameter_patches: vec![],
            patch_policies: vec![],
            influence_requirements: vec![],
            training_losses: vec![],
            options,
            request_fingerprint: "0".repeat(64),
        };
        request.request_fingerprint = request.compute_fingerprint().unwrap();
        request
    }

    fn sha256(path: &Path) -> String {
        let bytes = std::fs::read(path).unwrap();
        format!("{:x}", Sha256::digest(bytes))
    }

    fn assert_fresh_prediction(archive_path: &Path, library: &Path) {
        let archive =
            crate::n4a_native_package::load_native_predictor_package(archive_path).unwrap();
        let predicted = predict_methods_archive_v2_matrix(
            &archive,
            MethodsArchiveMatrixPredictRequest {
                sample_ids: vec!["fresh:1".into(), "fresh:2".into()],
                x: vec![vec![9.0, 18.0, 27.0], vec![10.0, 20.0, 30.0]],
                expected_target_names: vec!["protein".into()],
                methods_library_path: library.to_path_buf(),
                methods_library_sha256: sha256(library),
                request_id: "predict:data002".into(),
                outcome_id: "outcome:data002:fresh".into(),
                run_id: RunId::new("run:data002:fresh").unwrap(),
                warnings: vec![],
                diagnostics: BTreeMap::new(),
            },
        )
        .unwrap();
        let values = &predicted.outputs[0].predictions[0].values;
        assert!((values[0][0] - 19.0).abs() < 1.0e-8);
        assert!((values[1][0] - 21.0).abs() < 1.0e-8);
    }

    fn assert_fresh_conformal_presentation(archive_path: &Path, library: &Path) {
        let archive =
            crate::n4a_native_package::load_native_predictor_package(archive_path).unwrap();
        let presentation = predict_methods_archive_v2_matrix_conformal_presentation_v2(
            &archive,
            MethodsArchiveMatrixPredictRequest {
                sample_ids: vec!["fresh:1".into(), "fresh:2".into()],
                x: vec![vec![9.0, 18.0, 27.0], vec![10.0, 20.0, 30.0]],
                expected_target_names: vec!["protein".into(), "moisture".into()],
                methods_library_path: library.to_path_buf(),
                methods_library_sha256: sha256(library),
                request_id: "predict:conformal.v2".into(),
                outcome_id: "outcome:conformal.v2.fresh".into(),
                run_id: RunId::new("run:conformal.v2.fresh").unwrap(),
                warnings: vec![],
                diagnostics: BTreeMap::new(),
            },
        )
        .unwrap();
        assert_eq!(presentation.target_names, ["protein", "moisture"]);
        assert_eq!(presentation.sample_ids.len(), 2);
        assert_eq!(presentation.interval_block.intervals.len(), 1);

        let package_json = archive.portable_predictor_package().unwrap();
        let package_json = std::str::from_utf8(&package_json).unwrap();
        let package = dag_ml_core::PortablePredictorPackage::from_json(package_json).unwrap();
        let descriptors = package
            .execution_bundle
            .refit_artifacts
            .iter()
            .filter_map(|record| record.artifact.native_predictor_descriptor.clone())
            .collect::<Vec<_>>();
        let mut tampered = serde_json::to_value(&presentation).unwrap();
        tampered["target_names"] = serde_json::json!(["moisture", "protein"]);
        let tampered = serde_json::to_string(&tampered).unwrap();
        assert!(dag_ml_core::ConformalPresentationV2::from_json_for_package(
            &tampered,
            &package,
            &descriptors,
        )
        .is_err());
    }

    #[test]
    fn numeric_package_provider_trains_archives_and_fresh_predicts() {
        let library = PathBuf::from(
            std::env::var_os("N4M_LIBRARY_PATH").expect("N4M_LIBRARY_PATH must name libn4m"),
        );
        let library_sha256 = sha256(&library);
        preflight_methods_archive_v2_library(&library, &library_sha256).unwrap();
        let package = numeric_multi_source_package();
        let provider = DatasetPackageMethodsProvider::new(&package, "spectra").unwrap();
        assert_eq!(provider.source_id(), "spectra");
        assert_eq!(provider.external_envelope().plan_fingerprint.len(), 64);
        assert_eq!(provider.relations().records.len(), 8);
        assert!(provider.relations().records.iter().all(|relation| {
            relation.source_id.as_deref() == Some("spectra")
                && relation.group_id.is_some()
                && relation.target_id.is_some()
        }));
        let request = training_request(&provider);
        drop(provider);

        let directory = tempfile::tempdir().unwrap();
        let archive_path = directory.path().join("data002.n4a");
        let trained =
            train_dataset_package_methods_archive_v2(DatasetPackageMethodsArchiveV2Request {
                dataset: &package,
                source_id: "spectra",
                training_request: &request,
                outcome_id: "outcome:data002",
                run_id: RunId::new("run:data002:train").unwrap(),
                bundle_id: BundleId::new("bundle:data002").unwrap(),
                package_id: "predictor:data002",
                archive_id: "archive:data002",
                archive_path: &archive_path,
                methods_library_path: &library,
            })
            .unwrap();
        assert_eq!(trained.training.execution_bundle.data_requirements.len(), 1);
        assert_eq!(trained.training.execution_bundle.refit_artifacts.len(), 1);

        assert_fresh_prediction(&archive_path, &library);

        let mut unsupported = package.to_assembled();
        unsupported.blocks.get_mut("train").unwrap().processings[0]
            .push(("snv".into(), matrix(8, 3, &[0.0; 24])));
        let unsupported = DatasetPackage::from_assembled(&unsupported)
            .expect("valid package fixture with unsupported processing");
        assert!(DatasetPackageMethodsProvider::new(&unsupported, "spectra")
            .err()
            .unwrap()
            .contains("processing"));
    }

    #[test]
    fn numeric_packages_train_calibrate_archive_and_present_multi_target() {
        let library = PathBuf::from(
            std::env::var_os("N4M_LIBRARY_PATH").expect("N4M_LIBRARY_PATH must name libn4m"),
        );
        let library_sha256 = sha256(&library);
        preflight_methods_archive_v2_library(&library, &library_sha256).unwrap();
        let training_package = numeric_multi_target_package("", 0.0);
        let calibration_package = numeric_multi_target_package("calibration", 0.25);
        let provider = DatasetPackageMethodsProvider::new(&training_package, "spectra").unwrap();
        let request = training_request(&provider);
        drop(provider);
        let directory = tempfile::tempdir().unwrap();
        let archive_path = directory.path().join("conformal-v2.n4a");
        let produced = train_dataset_package_methods_conformal_archive_v2(
            DatasetPackageMethodsConformalArchiveV2Request {
                training_dataset: &training_package,
                training_source_id: "spectra",
                calibration_dataset: &calibration_package,
                calibration_source_id: "spectra",
                training_request: &request,
                coverages: vec![0.75],
                multi_target_policy: ConformalMultiTargetPolicy::Marginal,
                small_sample_policy: ConformalSmallSamplePolicy::Error,
                outcome_id: "outcome:conformal.v2",
                training_run_id: RunId::new("run:conformal.v2.train").unwrap(),
                calibration_run_id: RunId::new("run:conformal.v2.calibrate").unwrap(),
                calibration_replay_request_id: "request:conformal.v2.calibrate",
                calibration_replay_outcome_id: "outcome:conformal.v2.calibrate",
                bundle_id: BundleId::new("bundle:conformal.v2").unwrap(),
                package_id: "predictor:conformal.v2",
                archive_id: "archive:conformal.v2",
                archive_path: &archive_path,
                methods_library_path: &library,
            },
        )
        .unwrap();
        assert_eq!(produced.calibration.target_names, ["protein", "moisture"]);
        assert_eq!(produced.calibration_replay.input_data_identities.len(), 1);
        assert!(produced.calibration_replay.input_data_identities[0]
            .target_content_fingerprint
            .is_some());
        assert_eq!(
            produced.training.conformal_calibration.as_ref(),
            Some(&produced.calibration)
        );
        drop(produced);
        assert_fresh_conformal_presentation(&archive_path, &library);

        let overlap_path = directory.path().join("overlap.n4a");
        let overlap = match train_dataset_package_methods_conformal_archive_v2(
            DatasetPackageMethodsConformalArchiveV2Request {
                training_dataset: &training_package,
                training_source_id: "spectra",
                calibration_dataset: &training_package,
                calibration_source_id: "spectra",
                training_request: &request,
                coverages: vec![0.75],
                multi_target_policy: ConformalMultiTargetPolicy::Marginal,
                small_sample_policy: ConformalSmallSamplePolicy::Error,
                outcome_id: "outcome:conformal.overlap",
                training_run_id: RunId::new("run:conformal.overlap.train").unwrap(),
                calibration_run_id: RunId::new("run:conformal.overlap.calibrate").unwrap(),
                calibration_replay_request_id: "request:conformal.overlap.calibrate",
                calibration_replay_outcome_id: "outcome:conformal.overlap.calibrate",
                bundle_id: BundleId::new("bundle:conformal.overlap").unwrap(),
                package_id: "predictor:conformal.overlap",
                archive_id: "archive:conformal.overlap",
                archive_path: &overlap_path,
                methods_library_path: &library,
            },
        ) {
            Ok(_) => panic!("overlapping calibration package was accepted"),
            Err(error) => error,
        };
        assert!(overlap.contains("overlaps training"), "{overlap}");
        assert!(!overlap_path.exists());

        let mut missing_ids = calibration_package.to_assembled();
        missing_ids.identity.sample_id = None;
        let missing_ids = DatasetPackage::from_assembled(&missing_ids)
            .expect("valid package fixture without sample identity");
        let error = DatasetPackageMethodsProvider::new(&missing_ids, "spectra")
            .err()
            .expect("missing sample ids must be refused");
        assert!(error.contains("sample"), "{error}");
    }
}
