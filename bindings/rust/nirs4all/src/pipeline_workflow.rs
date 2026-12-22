//! Product recipes compose the live native Methods catalog into DAG nodes.
//! Numerics, execution, leakage validation and portable state belong upstream.
//! DAG assembles the request; this module supplies the native manifests.
#[path = "pipeline_result.rs"]
mod pipeline_result;
#[path = "stack_recipe.rs"]
mod stack_recipe;
pub use pipeline_result::*;
#[cfg(not(target_arch = "wasm32"))]
pub use stack_recipe::export_stack_affine;
pub use stack_recipe::{run_stack, StackKind, StackRecipe};

use std::collections::BTreeMap;
use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use dag_ml_core::artifact_facets::{build_training_artifact_facets, ArtifactFacetExport};
use dag_ml_core::{ControllerManifest, PortablePredictorPackage, TrainingOutcome, TrainingRequest};
use serde_json::Value;

#[cfg(not(target_arch = "wasm32"))]
pub use crate::n4a_owner_portable::NativePipelineProducerError;
pub use crate::native_pipeline_contract::{
    validate_pipeline, NativePipelineRecipe, NativePipelineStep,
};

use crate::io_training::{DatasetPackage, DatasetPackageMethodsProvider};
use crate::n4a_owner_portable::io_package_provider::bind_reference_source;
#[cfg(not(target_arch = "wasm32"))]
use crate::n4a_owner_portable::{
    canonical_export_training_request, check_training_retention, provider_linear_facts,
};

/// Execute a ranked selection pipeline from its JSON recipe, using the
/// registered host controller for the owner fits. DAG validates and schedules
/// every stage against the recipe's calibration FoldSet.
pub fn run_staged_selection_pipeline(
    recipe: &str,
    invoke: impl FnMut(
        dag_ml_core::StagedSelectionTask<'_>,
    ) -> dag_ml_core::Result<dag_ml_core::StagedSelectionResult>,
) -> dag_ml_core::Result<dag_ml_core::StagedSelectionOutcome> {
    let request = crate::methods_contracts::parse_staged_selection_request(recipe)?;
    dag_ml_core::execute_staged_selection(&request, invoke)
}

/// Complete native producer output before container composition. DAG builds
/// every scientific facet/link and retains the exact fitted-state payloads.
#[cfg(not(target_arch = "wasm32"))]
pub struct NativePipelineTrainingExport {
    pub dataset: DatasetPackage,
    pub request: TrainingRequest,
    pub training: TrainingOutcome,
    pub package: PortablePredictorPackage,
    pub facets: ArtifactFacetExport,
}

/// Live native catalog manifests, as the DAG request assembler requires them.
/// Types recipe parameters by their Methods declarations, so identity never
/// depends on how a host encoded a number.
pub(crate) fn type_native_recipe(
    library: &Path,
    recipe: &mut NativePipelineRecipe,
) -> Result<(), String> {
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let json = n4m::roles::manifest_json().map_err(|e| e.to_string())?;
    let manifest = crate::methods::N4mManifest::from_json(&json).map_err(|e| e.to_string())?;
    recipe.type_params(&manifest)
}

fn native_controller_manifests(
    library: &Path,
    recipe: &mut NativePipelineRecipe,
    targets: &[String],
) -> Result<Vec<ControllerManifest>, String> {
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let json = n4m::roles::manifest_json().map_err(|e| e.to_string())?;
    let manifest = crate::methods::N4mManifest::from_json(&json).map_err(|e| e.to_string())?;
    recipe.type_params(&manifest)?;
    recipe.admit(&manifest, targets)?;
    let specs = manifest
        .host_controller_specs()
        .map_err(|e| e.to_string())?;
    specs
        .iter()
        .map(|s| s.derive())
        .collect::<dag_ml_core::Result<Vec<_>>>()
        .map_err(|e| e.to_string())
}

/// PLAN resolves the native splitter once, before request fingerprinting.
/// The returned controller registry owns the handles used by data operations.
fn prepare_operation(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
    recipe: &NativePipelineRecipe,
    library: &Path,
    names: Option<Vec<String>>,
) -> Result<
    (
        dag_ml_core::RuntimeControllerRegistry,
        crate::methods::FeatureStore,
    ),
    String,
> {
    use dag_ml_core as dag;
    let mut controllers = dag::RuntimeControllerRegistry::new();
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let operands = request
        .campaign
        .data_bindings
        .values()
        .flatten()
        .map(|b| {
            (
                dag::data_binding_requirement_key(&b.node_id, &b.input_name),
                provider.operands.clone(),
            )
        })
        .collect();
    let store = crate::methods::register_feature_store(&mut controllers, runtime, operands, names)
        .map_err(|e| e.to_string())?;
    if recipe.splitter().is_some() {
        *request =
            dag::materialize_training_split(request, provider.relations(), provider, &controllers)
                .map_err(|e| e.to_string())?;
        if let Some(split) = &mut request.campaign.split_invocation {
            if split
                .fold_set
                .as_ref()
                .is_some_and(|folds| folds.folds.len() == 1)
            {
                split.refit_scope = dag::plan::RefitScope::HoldoutTrain;
            }
        }
    }
    Ok((controllers, store))
}

/// Construct a fingerprint-bound, catalog-resolved training request for a linear native
/// pipeline. Each fitted transform executes separately inside every CV fold.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_pipeline_training_request(
    dataset: &DatasetPackage,
    source_id: &str,
    recipe: &NativePipelineRecipe,
    library: &Path,
) -> Result<TrainingRequest, String> {
    let provider = DatasetPackageMethodsProvider::for_product_pipeline(
        dataset,
        source_id,
        recipe.steps.last().is_some_and(|s| s.role == "classifier"),
    )?;
    provider_training_request(dataset, &provider, recipe, library)
}

#[cfg(not(target_arch = "wasm32"))]
fn provider_training_request(
    dataset: &DatasetPackage,
    provider: &DatasetPackageMethodsProvider,
    recipe: &NativePipelineRecipe,
    library: &Path,
) -> Result<TrainingRequest, String> {
    let facts = provider_linear_facts(dataset, provider)?;
    let mut recipe = recipe.clone();
    let manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
    let recipe = &recipe;
    let mut request = crate::methods_contracts::lower_native_pipeline(&facts, recipe, &manifests)?;
    if recipe.splitter().is_some() {
        prepare_operation(&mut request, provider, recipe, library, None)?;
    }
    crate::methods_contracts::validate_model_request(request, recipe)
}

/// Prepare the canonical single-source CV producer using IO's public record
/// projection. This separate path never changes the legacy transport request.
/// The returned package is the same package whose provider attests training.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_pipeline_export_training_request(
    dataset_record: &Value,
    source_id: &str,
    recipe: &NativePipelineRecipe,
    library: &Path,
) -> Result<(DatasetPackage, TrainingRequest), String> {
    let (dataset, _, request) = canonical_export_training_request(
        dataset_record,
        source_id,
        recipe,
        |dataset, provider| provider_training_request(dataset, provider, recipe, library),
    )?;
    Ok((dataset, request))
}

/// Train through the existing DAG/Methods execution and build its complete
/// owner facet closure. Container entrypoints and IO anchors are composed by
/// the native action module; this function does not invent dataset links.
#[cfg(not(target_arch = "wasm32"))]
pub fn train_native_pipeline_for_export(
    dataset_record: &Value,
    source_id: &str,
    recipe: &NativePipelineRecipe,
    library: &Path,
    run_id: &str,
) -> Result<NativePipelineTrainingExport, NativePipelineProducerError> {
    let (dataset, provider, request) = canonical_export_training_request(
        dataset_record,
        source_id,
        recipe,
        |dataset, provider| provider_training_request(dataset, provider, recipe, library),
    )
    .map_err(NativePipelineProducerError::Training)?;
    let (training, package) = execute_provider_training(&provider, library, run_id, &request)
        .map_err(NativePipelineProducerError::Training)?;
    check_training_retention(&request, &training, &package)?;
    let facets = build_training_artifact_facets(&training, &package)
        .map_err(NativePipelineProducerError::Owner)?;
    Ok(NativePipelineTrainingExport {
        dataset,
        request,
        training,
        package,
        facets,
    })
}

fn execute_provider_training(
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
    run_id: &str,
    request: &TrainingRequest,
) -> Result<(TrainingOutcome, PortablePredictorPackage), String> {
    let mut artifacts = dag_ml_core::InMemoryArtifactStore::new();
    let training = crate::io_training::execute_dataset_package_methods_training(
        provider,
        request,
        &format!("outcome:{run_id}"),
        dag_ml_core::RunId::new(run_id).map_err(|e| e.to_string())?,
        dag_ml_core::BundleId::new(format!("bundle:{run_id}")).map_err(|e| e.to_string())?,
        library,
        &mut artifacts,
    )?;
    let package = training
        .to_portable_predictor_package(
            format!("package:{run_id}"),
            dag_ml_core::FittedArtifactMode::PortableRequired,
            dag_ml_core::ArtifactLoadMode::NativePortable,
        )
        .map_err(|e| e.to_string())?;
    Ok((training, package))
}

/// Train a portable native pipeline with CV/OOF selection or run a fixed
/// data operation. Explicit prediction_names select unscored predictions
/// when response columns and predicted quantities have different semantics.
/// The JSON transport is a DAG Package V2, distinct from a Core .n4a archive.
pub fn run_pipeline(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    if record.get("stack").is_some() {
        return run_stack(record, source_id, library, run_id);
    }
    run_pipeline_with_contract(record, source_id, library, run_id, None)
}

pub(crate) fn run_pipeline_with_contract(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
    contract: Option<&Value>,
) -> Result<Value, String> {
    let run = execute_native(record, source_id, library, run_id, contract)?;
    serde_json::to_value(run).map_err(|e| e.to_string())
}

/// Execute an IO dataset and a catalog recipe, preserving the typed
/// analytical entries, row identities, masks and native training results.
pub fn run_pipeline_typed(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<NativePipelineRun, String> {
    execute_native(record, source_id, library, run_id, None)
}

fn execute_native(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
    contract: Option<&Value>,
) -> Result<NativePipelineRun, String> {
    if record.as_object().is_none_or(|o| {
        o.len()
            != 2 + usize::from(o.contains_key("operands"))
                + usize::from(o.contains_key("prediction_names"))
            || !o.contains_key("dataset")
            || !o.contains_key("pipeline")
    }) {
        return Err("pipeline-run requires dataset and pipeline, with optional operands".into());
    }
    let mut recipe: NativePipelineRecipe =
        serde_json::from_value(record["pipeline"].clone()).map_err(|e| e.to_string())?;
    let (dataset, _) = nirs4all_io_core::public_dataset::masked_matrix_dataset_package(
        &record["dataset"],
        source_id,
    )?;
    let supplied: Option<crate::methods::MethodsDatasetOperands> = record
        .get("operands")
        .map(serde::Deserialize::deserialize)
        .transpose()
        .map_err(|e: serde_json::Error| e.to_string())?;
    if let Some(supplied) = &supplied {
        recipe.refuse_unused_operands(supplied)?;
    }
    let supplied = bind_reference_source(
        &dataset,
        &record["dataset"],
        source_id,
        &recipe,
        supplied,
    )?;
    let provider = DatasetPackageMethodsProvider::for_operation(
        &dataset,
        source_id,
        recipe
            .has_model()
            .then(|| recipe.steps.last().is_some_and(|s| s.role == "classifier")),
        true,
        supplied,
    )?;
    let provider = if recipe.has_model() && record.get("prediction_names").is_none() {
        provider.with_test_cohort(false)?
    } else {
        provider
    };
    let facts = crate::n4a_owner_portable::provider_linear_facts(&dataset, &provider)?;
    let manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
    let mut request = crate::methods_contracts::lower_native_pipeline(&facts, &recipe, &manifests)?;
    #[cfg(target_arch = "wasm32")]
    crate::bridge::browser_options(&mut request, facts.declared_folds.is_empty())?;
    let names: Option<Vec<String>> = record
        .get("prediction_names")
        .map(serde::Deserialize::deserialize)
        .transpose()
        .map_err(|e: serde_json::Error| e.to_string())?;
    if let Some(names) = &names {
        if !recipe.has_model()
            || names.is_empty()
            || names.iter().any(|name| name.trim().is_empty())
            || names
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != names.len()
            || recipe.candidates.len() != 1
            || !recipe.candidates[0].is_empty()
            || recipe
                .steps
                .last()
                .is_some_and(|s| s.role == "classifier" && names != &facts.target_names)
        {
            return Err(
                "unscored predictions require unique output names and one fixed model".into(),
            );
        }
    }
    let standalone = !recipe.has_model() || names.is_some();
    if recipe.splitter().is_some() || standalone {
        let (controllers, store) =
            prepare_operation(&mut request, &provider, &recipe, library, names)?;
        if standalone {
            let blocks = store
                .run_data(&request, &controllers, &provider, run_id, &recipe)
                .map_err(|e| e.to_string())?;
            return Ok(NativePipelineRun::Operation {
                schema_version: 1,
                config: PipelineConfig {
                    source_id: source_id.into(),
                    pipeline: recipe,
                },
                split: request.campaign.split_invocation.map(Box::new),
                blocks,
            });
        }
    }
    let mut request = crate::methods_contracts::validate_model_request(request, &recipe)?;
    if let Some(contract) = contract {
        request
            .campaign
            .metadata
            .insert("native_multimodal_contract".into(), contract.clone());
        request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
        request.validate().map_err(|e| e.to_string())?;
    }
    let (training, package) = execute_provider_training(&provider, library, run_id, &request)?;
    Ok(NativePipelineRun::Predictor {
        schema_version: 1,
        config: PipelineConfig {
            source_id: source_id.into(),
            pipeline: recipe,
        },
        training_outcome: Box::new(training),
        package: Box::new(package),
    })
}

/// Cold, target-free replay is executed entirely by native DAG controllers.
pub fn predict_pipeline(record: &Value, library: &Path, run_id: &str) -> Result<Value, String> {
    let keys = ["model", "sample_ids", "x"];
    if record
        .as_object()
        .is_none_or(|o| o.len() != keys.len() || keys.iter().any(|k| !o.contains_key(*k)))
    {
        return Err("pipeline-predict requires model, sample_ids and x".into());
    }
    let package = validate_pipeline(&record["model"])?;
    let sample_ids: Vec<String> =
        serde_json::from_value(record["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let x: Vec<Vec<f64>> =
        serde_json::from_value(record["x"].clone()).map_err(|e| e.to_string())?;
    let binding = package
        .output_bindings
        .first()
        .ok_or("missing pipeline output")?;
    let mut composition = crate::native_methods_replay::compose_methods_matrix_predict(
        &package,
        crate::MethodsArchiveMatrixPredictRequest {
            sample_ids,
            x,
            expected_target_names: binding.target_names.clone(),
            methods_library_path: library.to_path_buf(),
            methods_library_sha256: String::new(),
            request_id: format!("predict:{run_id}"),
            outcome_id: format!("outcome:{run_id}"),
            run_id: dag_ml_core::RunId::new(run_id).map_err(|e| e.to_string())?,
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        },
        true,
    )
    .map_err(|e| e.to_string())?;
    if let Some(names) = package
        .template
        .campaign
        .metadata
        .get("native_pipeline_target_names")
    {
        let names: Vec<String> =
            serde_json::from_value(names.clone()).map_err(|e| e.to_string())?;
        for rows in composition.input.methods_inputs.values_mut() {
            rows.target_names = names.clone();
        }
    }
    let replay =
        crate::native_methods_replay::replay_methods_predictor_package(&package, composition.input)
            .map_err(|e| e.to_string())?;
    serde_json::to_value(replay).map_err(|e| e.to_string())
}

#[cfg(test)]
#[path = "../tests/fixtures/n4a_native_actions_v1/request_transition.rs"]
mod request_transition;

#[cfg(test)]
mod staged_selection_tests {
    use dag_ml_core::{
        ControllerId, HandleKind, HandleRef, StagedScore, StagedSelectionResult,
        StagedSelectionTask,
    };
    use serde_json::json;

    fn recipe() -> String {
        json!({
            "schema_version": 1,
            "fold_set": {
                "id": "staged-calibration",
                "sample_ids": ["sample:a", "sample:b"],
                "folds": [
                    {"fold_id": "fold:0", "train_sample_ids": ["sample:b"], "validation_sample_ids": ["sample:a"]},
                    {"fold_id": "fold:1", "train_sample_ids": ["sample:a"], "validation_sample_ids": ["sample:b"]}
                ]
            },
            "bank": [
                {"id": "r0", "group": "ridge", "params": {"alpha": 0.125}},
                {"id": "r1", "group": "ridge", "params": {"alpha": 1}}
            ],
            "screens": [
                {"id": "a", "candidates": ["r0", "r1"], "batch_size": 2, "top_k": 2, "per_group_top_k": 2, "policy": {}}
            ],
            "refit_top_k": 1, "refit_per_group_top_k": 1, "exact_batch_size": 2
        })
        .to_string()
    }

    #[test]
    fn the_recipe_runs_through_the_dag_staged_coordinator() {
        let mut refits = Vec::new();
        let outcome = super::run_staged_selection_pipeline(&recipe(), |task| match task {
            StagedSelectionTask::Plan {
                fold_set_fingerprint,
                ..
            } => Ok(StagedSelectionResult::Ready {
                fold_set_fingerprint: fold_set_fingerprint.into(),
            }),
            StagedSelectionTask::Screen {
                fold_set_fingerprint,
                candidates,
                ..
            }
            | StagedSelectionTask::ExactScore {
                fold_set_fingerprint,
                candidates,
            } => Ok(StagedSelectionResult::Scores {
                fold_set_fingerprint: fold_set_fingerprint.into(),
                scores: candidates
                    .iter()
                    .map(|candidate| StagedScore {
                        candidate_id: candidate.id.clone(),
                        loss: if candidate.id == "r1" { 0.5 } else { 1.0 },
                    })
                    .collect(),
            }),
            StagedSelectionTask::Refit {
                fold_set_fingerprint,
                candidate,
            } => {
                refits.push(candidate.id.clone());
                Ok(StagedSelectionResult::Fitted {
                    fold_set_fingerprint: fold_set_fingerprint.into(),
                    candidate_id: candidate.id.clone(),
                    model: HandleRef {
                        handle: 1,
                        kind: HandleKind::Model,
                        owner_controller: ControllerId::new("controller:core.test").unwrap(),
                    },
                })
            }
        })
        .unwrap();
        assert_eq!(outcome.winner.candidate_id, "r1");
        assert_eq!(refits, ["r1"]);
    }

    #[test]
    fn dag_refuses_an_invalid_recipe_before_any_task() {
        let mut recipe: serde_json::Value = serde_json::from_str(&recipe()).unwrap();
        recipe["screens"][0]["candidates"] = json!(["r0", "unknown"]);
        let error = super::run_staged_selection_pipeline(&recipe.to_string(), |_| {
            panic!("no task may run for an invalid recipe")
        })
        .unwrap_err();
        assert!(!error.to_string().is_empty());
    }
}

#[cfg(test)]
mod operand_tests {
    use super::*;
    use serde_json::json;

    fn run(steps: Value, operands: Value, mut data: Value) -> Result<Value, String> {
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        data["dataset"]["sources"][0]["feature_names"] =
            json!(["f0", "f1", "f2", "f3", "f4", "f5", "f6"]);
        run_pipeline(
            &json!({"dataset":data,"operands":operands,"pipeline":{"steps":steps,"candidates":[{}]}}),
            "spectra",
            Path::new(&library),
            "operand-test",
        )
    }

    #[test]
    fn mask_precedes_weight_projection_and_named_response_is_the_scored_target() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let mut data = crate::test_fixture::dense_training_record();
        let y = data["dataset"]["y"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|y| json!([42, y]))
            .collect::<Vec<_>>();
        let validity = (0..12).map(|i| [true, i != 4]).collect::<Vec<_>>();
        data["dataset"]["y"] = json!({"dtype":"float64","shape":[12,2],"values":y});
        data["dataset"]["target_names"] = json!(["other", "response"]);
        data["dataset"]["target_mask"] = json!({"dtype":"bool","shape":[12,2],"values":validity});
        let weights = (0..12)
            .rev()
            .filter(|i| *i != 4)
            .map(|i| (format!("s{i}"), json!(1 + i)))
            .collect::<BTreeMap<_, _>>();
        let mut operands = json!({"metadata":{"w":weights}});
        let steps = json!([{"method_id":"models.regularized.weighted_pls","role":"regressor","fit_inputs":{"y":{"target":"response"},"sample_weight":{"metadata":"w"}}}]);
        let record = run(steps.clone(), operands.clone(), data.clone()).unwrap();
        validate_pipeline(&record).unwrap();
        assert_eq!(
            record["package"]["output_bindings"][0]["target_names"],
            json!(["response"])
        );
        operands["metadata"]["w"]
            .as_object_mut()
            .unwrap()
            .remove("s3");
        let failure = run(steps, operands, data).unwrap_err();
        assert!(
            failure.contains("missing requested operand for sample s3"),
            "{failure}"
        );
    }

    fn ridge() -> Value {
        json!([{"method_id":"preprocessing.scaling.standard_scale","role":"transformer"},
            {"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":0.5}}])
    }

    #[test]
    fn an_operand_no_step_reads_is_refused_before_any_fit() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let data = crate::test_fixture::dense_training_record();
        let weights = (0..12)
            .map(|i| (format!("s{i}"), json!(1 + i)))
            .collect::<BTreeMap<_, _>>();
        let axis =
            json!({"unit":"nm","coordinates":{"f0":1,"f1":2,"f2":3,"f3":4,"f4":5,"f5":6,"f6":7}});
        let failure = run(
            ridge(),
            json!({"metadata":{"weight":weights,"batch":weights},"feature_groups":{"f0":1},"axis":axis}),
            data.clone(),
        )
        .unwrap_err();
        assert!(
            failure.contains(
                "operands metadata.batch, metadata.weight, feature_groups, axis; reference them"
            ),
            "{failure}"
        );
        // A column that one candidate alone reads is in use.
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        run_pipeline(
            &json!({"dataset":data,"operands":{"metadata":{"w":weights}},"pipeline":{
                "steps":[{"method_id":"models.regularized.weighted_pls","role":"regressor"}],
                "candidates":[{"fit_inputs_v1":{"sample_weight":{"metadata":"w"}}}]}}),
            "spectra",
            Path::new(&library),
            "candidate-operand",
        )
        .unwrap();
        let base = json!({"method_id":"models.regularized.ridge","role":"regressor"});
        let failure = run_pipeline(
            &json!({"dataset":data,"operands":{"metadata":{"weight":weights}},
                "stack":{"method_id":"aom_pop.linear_ridge_stack","bases":[base,base],
                    "inner_folds":2,"ridge_lambda":1}}),
            "spectra",
            Path::new(&library),
            "stack-operand",
        )
        .unwrap_err();
        assert!(failure.contains("operands metadata.weight;"), "{failure}");
    }

    /// Rows 1 and 7 are the declared test rows, row 4 waits for a prediction.
    /// Lexicographic order (s0, s1, s10, s11, s2...) differs from row order.
    #[test]
    fn results_name_the_caller_rows_and_score_the_declared_test_rows() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let mut data = crate::test_fixture::dense_training_record();
        let mut partitions = ["train"; 12];
        (partitions[1], partitions[7], partitions[4]) = ("test", "test", "predict");
        data["dataset"]["partitions"]["values"] = json!(partitions);
        data["dataset"]["partitions"]["dtype"] = json!("<U7");
        let outcome = |data: &Value| {
            let record = run(ridge(), json!({}), data.clone()).unwrap();
            validate_pipeline(&record).unwrap();
            record
        };
        let record = outcome(&data);
        let training: TrainingOutcome =
            serde_json::from_value(record["training_outcome"].clone()).unwrap();
        assert_eq!(
            training.warnings,
            ["not predicted during training: 1 rows of the `predict` partition"]
        );
        let truth = data["dataset"]["y"]["values"].as_array().unwrap();
        let rows =
            crate::result_projection::project_training_predictions(&training, "d", "regression")
                .unwrap();
        assert!(rows.iter().any(|row| row["partition"] == "test"));
        for row in &rows {
            let ids = row["sample_ids"].as_array().unwrap();
            for (i, id) in ids.iter().enumerate() {
                let position = row["sample_indices"][i].as_u64().unwrap() as usize;
                assert_eq!(data["dataset"]["sample_ids"][position], *id);
                assert_eq!(row["partition"] == "test", partitions[position] == "test");
                if row["y_true_shape"] != json!([]) {
                    assert_eq!(row["y_true"][i].as_f64(), truth[position].as_f64());
                }
            }
        }

        // The refit's test score is the error of its own predictions.
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let x = &data["dataset"]["sources"][0]["array"]["values"];
        let replay = predict_pipeline(
            &json!({"model":record,"sample_ids":["a","b"],"x":[x[1],x[7]]}),
            Path::new(&library),
            "test-rows",
        )
        .unwrap();
        let predicted = &replay["outputs"][0]["predictions"][0]["values"];
        let error =
            |i: usize, row: usize| predicted[i][0].as_f64().unwrap() - truth[row].as_f64().unwrap();
        let rmse = ((error(0, 1).powi(2) + error(1, 7).powi(2)) / 2.).sqrt();
        let report = training
            .score_set
            .reports
            .iter()
            .find(|r| r.partition == dag_ml_core::PredictionPartition::Test && r.fold_id.is_none())
            .unwrap();
        assert_eq!(report.row_count, 2);
        assert!((report.metrics["rmse"] - rmse).abs() < 1e-12 * rmse.max(1.));

        // Test rows reach no fit, fold or selection.
        data["dataset"]["y"]["values"][7] = json!(4096);
        data["dataset"]["sources"][0]["array"]["values"][1][0] = json!(-512);
        let changed = outcome(&data);
        for path in [
            "/training_outcome/oof_averages",
            "/training_outcome/selected_variant_id",
            "/package/execution_bundle/raw_artifact_payloads",
        ] {
            assert!(record.pointer(path).is_some());
            assert_eq!(record.pointer(path), changed.pointer(path), "{path}");
        }
    }

    /// IO lists relations by sorted ID. A split depends on the caller's row
    /// order alone, so renaming the samples must not move a row.
    #[test]
    fn every_splitter_and_the_default_folds_see_the_caller_row_order() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let folds = |splitter: Option<&str>, names: &[String], grouped: bool| {
            let mut data = crate::test_fixture::dense_training_record();
            data["origin_ids"] = json!(names);
            data["dataset"]["sample_ids"] = json!(names);
            data["dataset"]["sources"][0]["sample_ids"] = json!(names);
            // Rows are not already sorted along an axis or by target.
            let order = [7, 2, 10, 0, 5, 11, 3, 8, 1, 9, 6, 4];
            for path in ["/dataset/y/values", "/dataset/sources/0/array/values"] {
                let values = data.pointer_mut(path).unwrap();
                *values = json!(order.map(|i| values[i].clone()));
            }
            if grouped {
                data["dataset"]["groups"] = json!({"dtype":"<U2","shape":[12],
                    "values":(0..12).map(|i| format!("g{}", (i * 5 % 12) / 2)).collect::<Vec<_>>()});
            }
            let mut steps = ridge();
            if let Some(method) = splitter {
                let mut split = json!({"method_id":method,"role":"splitter"});
                if method.contains("fold") {
                    split["params"]["n_splits"] = json!(3);
                }
                if method.contains("bin") {
                    split["params"]["n_bins"] = json!(2);
                }
                if grouped {
                    split["fit_inputs"] = json!({"groups":{"relations":true}});
                }
                steps.as_array_mut().unwrap().insert(0, split);
            }
            let record = run(steps, json!({}), data).unwrap();
            let folds = &record["training_outcome"]["effective_plan"]["fold_set"]["folds"];
            let rows = |ids: &Value| {
                ids.as_array()
                    .unwrap()
                    .iter()
                    .map(|id| names.iter().position(|name| id == name).unwrap())
                    .collect::<std::collections::BTreeSet<_>>()
            };
            folds
                .as_array()
                .unwrap()
                .iter()
                .map(|fold| {
                    (
                        rows(&fold["train_sample_ids"]),
                        rows(&fold["validation_sample_ids"]),
                    )
                })
                .collect::<Vec<_>>()
        };
        let sorted = (0..12).map(|i| format!("s{i:02}")).collect::<Vec<_>>();
        let shuffled = (0..12)
            .map(|i| format!("s{:02}", (i * 5 + 3) % 12))
            .collect::<Vec<_>>();
        let json = {
            let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
            let _runtime =
                crate::methods::configure_methods_runtime_for_source(Path::new(&library)).unwrap();
            n4m::roles::manifest_json().unwrap()
        };
        let manifest = crate::methods::N4mManifest::from_json(&json).unwrap();
        let splitters = manifest
            .methods
            .iter()
            .filter(|method| method.roles.contains(&crate::methods::N4mRole::Splitter))
            .collect::<Vec<_>>();
        assert!(splitters.len() >= 9);
        for method in splitters {
            let grouped = method.inputs["groups"] == "required";
            assert_eq!(
                folds(Some(&method.method_id), &sorted, grouped),
                folds(Some(&method.method_id), &shuffled, grouped),
                "{}",
                method.method_id
            );
        }
        assert_eq!(folds(None, &sorted, false), folds(None, &shuffled, false));
    }

    #[test]
    fn whole_double_candidates_share_one_identity_whatever_the_host_token() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let record = |alpha: Value| {
            let steps = json!([
                {"method_id":"preprocessing.scaling.standard_scale","role":"transformer"},
                {"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":1}}]);
            run_pipeline(
                &json!({"dataset":crate::test_fixture::dense_training_record(),
                    "pipeline":{"steps":steps,"candidates":[{"alpha":0.25},{"alpha":alpha}]}}),
                "spectra",
                Path::new(&library),
                "typed-params",
            )
            .unwrap()
        };
        let (integer, binary64) = (record(json!(4)), record(json!(4.0)));
        validate_pipeline(&integer).unwrap();
        let identity = |r: &Value| {
            (
                r["package"]["training_request_fingerprint"].clone(),
                r["training_outcome"]["effective_plan_fingerprint"].clone(),
                r["training_outcome"]["effective_plan"]["variants"][1]["variant_id"].clone(),
            )
        };
        assert_eq!(identity(&integer), identity(&binary64));
        assert_eq!(integer["config"], binary64["config"]);
        assert!(integer["config"]["pipeline"]["candidates"][1]["alpha"].is_f64());
        assert!(integer["config"]["pipeline"]["steps"][1]["params"]["alpha"].is_f64());
    }

    #[test]
    fn stack_bases_are_signed_and_echoed_with_typed_params() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let base = |alpha: Value| json!({"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":alpha}});
        let record = run_pipeline(
            &json!({"dataset":crate::test_fixture::dense_training_record(),
                "stack":{"method_id":"aom_pop.linear_ridge_stack","bases":[base(json!(1)),base(json!(4))],
                    "inner_folds":2,"ridge_lambda":1}}),
            "spectra",
            Path::new(&library),
            "typed-stack",
        )
        .unwrap();
        validate_pipeline(&record).unwrap();
        assert!(record["config"]["stack"]["bases"][1]["params"]["alpha"].is_f64());
    }

    #[test]
    fn selector_projects_identified_features_and_projection_invalidates_them() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let data = crate::test_fixture::dense_training_record();
        let groups = json!({"feature_groups":{"f0":0,"f1":1,"f2":2,"f3":3,"f4":4,"f5":5,"f6":6}});
        let mut steps = json!([{"method_id":"selection.variable_select","role":"selector","params":{"top_k":4}},
            {"method_id":"models.sparse.group_sparse_pls","role":"regressor","params":{"keep_groups":[2]},"fit_inputs":{"feature_groups":{"source":true}}}]);
        let model = run(steps.clone(), groups.clone(), data.clone()).unwrap();
        validate_pipeline(&model).unwrap();
        steps[0] = json!({"method_id":"models.pls.pls_regression","role":"transformer","params":{"n_components":3}});
        let failure = run(steps, groups, data).unwrap_err();
        assert!(failure.contains("invalidated"), "{failure}");
    }

    #[test]
    fn defaults_conditions_and_dual_roles_are_checked_for_each_candidate() {
        let manifest=crate::methods::N4mManifest::from_json(&json!({"abi":"2.29","methods":[{
            "method_id":"dual","kind":"estimator","roles":["transformer","regressor"],"node_kinds":["transform","model"],
            "params":[{"name":"mode","type":"enum","choices":["supervised","free"],"default":"supervised"},{"name":"seed","type":"int","default":null},{"name":"indices","type":"int_array","default":[]}],
            "inputs":{"y":"optional","axis":"none"},"required_when":[{"parameter":"mode","values":["supervised"],"input":"y"}]
        }]}).to_string()).unwrap();
        let mut recipe:NativePipelineRecipe=serde_json::from_value(json!({"steps":[{"method_id":"dual","role":"regressor"}],"candidates":[{"mode":"free"},{}]})).unwrap();
        assert!(recipe
            .admit(&manifest, &[])
            .unwrap_err()
            .contains("requires fit input y"));
        recipe.candidates.pop();
        recipe.admit(&manifest, &[]).unwrap();
        let values = manifest.methods[0]
            .resolve(&BTreeMap::from([(
                "indices".into(),
                json!([9007199254740993_i64]),
            )]))
            .unwrap();
        assert!(!values.contains_key("seed"));
        let typed = manifest.methods[0].typed_params(&BTreeMap::from([
            ("seed".into(), json!(4.0)),
            ("indices".into(), json!([2.0, 9007199254740993_i64])),
            ("mode".into(), json!("free")),
        ]));
        assert!(typed["seed"].is_i64() && typed["seed"] == 4);
        assert!(typed["indices"][0].is_i64());
        assert_eq!(typed["indices"][1], 9007199254740993_i64);
        assert_eq!(
            manifest.methods[0].typed_params(&BTreeMap::from([("seed".into(), json!(2.5))]))
                ["seed"],
            json!(2.5),
            "an inexact integer is left for resolve to refuse"
        );
        assert!(manifest.methods[0]
            .resolve(&BTreeMap::from([("seed".into(), json!(2.5))]))
            .is_err());

        assert_eq!(values["indices"][0], 9007199254740993_i64);
        recipe.steps[0].role = "classifier".into();
        assert!(recipe.admit(&manifest, &[]).is_err());
        recipe.steps[0].role = "transformer".into();
        recipe.steps[0]
            .fit_inputs
            .insert("axis".into(), json!({"source":true}));
        assert!(recipe.admit(&manifest, &[]).is_err());
    }
}
