//! Product recipes compose the live native Methods catalog into DAG nodes.
//! Numerics, execution, leakage validation and portable state belong upstream.
//! DAG assembles the request; this module supplies the native manifests.
#[path = "dsl_aggregation.rs"]
pub(crate) mod dsl_aggregation;
#[path = "dsl_columns.rs"]
mod dsl_columns;
#[path = "dsl_cut_target.rs"]
pub(crate) mod dsl_cut_target;
#[path = "dsl_metadata_filter.rs"]
mod dsl_metadata_filter;
#[path = "dsl_more_rows.rs"]
mod dsl_more_rows;
#[path = "dsl_pipeline.rs"]
pub(crate) mod dsl_pipeline;
pub use dsl_pipeline::pipeline_columns;
#[path = "dsl_repetitions.rs"]
pub(crate) mod dsl_repetitions;
#[path = "dsl_roles.rs"]
mod dsl_roles;
#[path = "dsl_rows.rs"]
pub(crate) mod dsl_rows;
#[path = "dsl_search.rs"]
pub(crate) mod dsl_search;
#[path = "dsl_series.rs"]
pub(crate) mod dsl_series;
#[path = "dsl_sources.rs"]
pub(crate) mod dsl_sources;
#[path = "dsl_task.rs"]
pub(crate) mod dsl_task;
#[path = "dsl_transfer.rs"]
mod dsl_transfer;
#[path = "dsl_units.rs"]
mod dsl_units;
#[path = "fitted_pipeline.rs"]
mod fitted_pipeline;
#[path = "pipeline_explain.rs"]
mod pipeline_explain;
#[path = "pipeline_result.rs"]
mod pipeline_result;
#[path = "pipeline_steps.rs"]
pub(crate) mod pipeline_steps;
#[path = "stack_recipe.rs"]
mod stack_recipe;
#[path = "training_dataset.rs"]
mod training_dataset;
use crate::conformal_rows::RowIdentity;
#[cfg(not(target_arch = "wasm32"))]
pub use dsl_transfer::transfer_choice;
pub(crate) use fitted_pipeline::FittedPipeline;
use nirs4all_io_core::public_dataset::{unnamed_rows, NUMBERED, UNNAMED_TARGETS};
pub use pipeline_explain::explain;
pub(crate) use pipeline_explain::explanation_summary;
pub use pipeline_result::*;
pub use pipeline_steps::{transform, transform_pipeline_matrix, STEP_ROWS_SCHEMA};
#[cfg(not(target_arch = "wasm32"))]
pub use stack_recipe::export_stack_affine;
pub use stack_recipe::{run_stack, StackKind, StackRecipe};
pub use training_dataset::trained_on;
pub(crate) use training_dataset::{parent_of_plan, unnamed_of_plan};

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::artifact_facets::{build_training_artifact_facets, ArtifactFacetExport};
use dag_ml_core::{
    ControllerManifest, GraphSpec, PortablePredictorPackage, TrainingOutcome, TrainingRequest,
};
use serde::Deserialize;
use serde_json::Value;

pub use crate::n4a_owner_portable::NativePipelineProducerError;
pub use crate::native_pipeline_contract::{
    validate_pipeline, NativePipelineRecipe, NativePipelineStep,
};

use crate::run_options::{with_options, RUN_OPTIONS};
use crate::runs::RunError;
use crate::written_recipe::{is_native, RECIPE_OPTIONS};

use crate::n4a_owner_portable::io_package_provider::{bind_reference_source, listed_folds};
use crate::n4a_owner_portable::{
    canonical_export_training_request, check_training_retention, provider_linear_facts,
    UnscoredRetrain, CLASS_LABELS_METADATA, PREDICTION_NAMES_METADATA, TRANSFER_OF_METADATA,
};
use crate::{DatasetPackage, DatasetPackageMethodsProvider};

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

/// The request names a split controller that has not dealt the folds yet.
fn needs_split(request: &TrainingRequest) -> bool {
    request
        .campaign
        .split_invocation
        .as_ref()
        .is_some_and(|split| split.controller_id.is_some() && split.fold_set.is_none())
}

/// The operands of the dataset, for each data input of the request.
fn operand_bindings(
    request: &TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
) -> crate::methods::MethodsOperandBindings {
    let bindings = request.campaign.data_bindings.values().flatten();
    bindings
        .map(|b| {
            (
                dag_ml_core::data_binding_requirement_key(&b.node_id, &b.input_name),
                provider.operands.clone(),
            )
        })
        .collect()
}

/// PLAN resolves the native splitter once, before request fingerprinting.
/// The returned controller registry owns the handles used by data operations.
fn prepare_operation(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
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
    let operands = operand_bindings(request, provider);
    let metadata = &request.campaign.metadata;
    let graph = metadata.contains_key(dag::DSL_TRAINING_RECIPE_METADATA_KEY);
    let store = crate::methods::register_host_feature_store(
        &mut controllers,
        runtime,
        operands,
        names,
        None,
        graph.then_some(&request.graph),
    )
    .map_err(|e| e.to_string())?;
    if needs_split(request) {
        *request =
            dag::materialize_training_split(request, provider.relations(), provider, &controllers)
                .map_err(|e| e.to_string())?;
        if let Some(split) = &mut request.campaign.split_invocation {
            // A list of steps keeps the held-out rows of a single split out of the final model.
            // A DSL recipe refits on all rows, as with a fold list, unless it declares the scope.
            let folds = split.fold_set.as_ref();
            if !graph && folds.is_some_and(|folds| folds.folds.len() == 1) {
                split.refit_scope = dag::plan::RefitScope::HoldoutTrain;
            }
        }
    }
    Ok((controllers, store))
}

/// Give the class of each training row to stratified folds of DAG-ML. A regression has none, and
/// DAG-ML then says which folds to write.
fn give_split_classes(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
) -> Result<(), String> {
    let Some(output) = request.options.outputs.first() else {
        return Ok(());
    };
    if !dag_ml_core::split_reads_classes(request)
        || output.prediction_kind == dag_ml_core::PredictionKind::RegressionPoint
    {
        return Ok(());
    }
    let [target] = output.target_names.as_slice() else {
        return Err("`stratified_kfold` shares out the classes of one target, and this run learns several: write `kfold`".into());
    };
    let classes = provider.classes(target)?;
    dag_ml_core::set_sample_classes(request, &classes).map_err(|error| error.to_string())
}

/// Run the splitter of the request, when it has one.
fn split_rows(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
) -> Result<bool, String> {
    if !needs_split(request) {
        return Ok(false);
    }
    give_split_classes(request, provider)?;
    let seed = request.campaign.root_seed.unwrap_or_default();
    if let Some(split) = &mut request.campaign.split_invocation {
        let hosted = |id: Option<&Value>| {
            let id = id.and_then(Value::as_str);
            id.is_some_and(|id| id.contains(':'))
        };
        let steps = split.params.get_mut(dag_ml_core::SPLIT_STEPS_PARAM);
        for step in steps.and_then(Value::as_array_mut).into_iter().flatten() {
            if hosted(step["params"].get("method_id")) {
                step["params"][crate::methods::host::HOST_SEED_PARAM] = seed.into();
            }
        }
        if hosted(split.params.get("method_id")) {
            let params = &mut split.params;
            params.insert(crate::methods::host::HOST_SEED_PARAM.into(), seed.into());
        }
    }
    prepare_operation(request, provider, library, None)?;
    Ok(true)
}

/// Keep the training rows that the final model of a run of this request learns from, for a
/// fit without folds.
fn with_learned_rows(
    provider: DatasetPackageMethodsProvider,
    facts: &mut crate::methods::NativeLinearPipelineFacts,
    request: Result<TrainingRequest, String>,
    library: &Path,
) -> Result<DatasetPackageMethodsProvider, String> {
    let rows = request.and_then(|mut request| {
        split_rows(&mut request, &provider, library)?;
        let split = request.campaign.split_invocation;
        Ok(split.and_then(|split| split.refit_sample_ids()))
    });
    let provider = provider.with_learned_rows(rows)?;
    facts.declared_folds.clear();
    facts.declared_fold_ids.clear();
    facts.envelope = provider.external_envelope().clone();
    facts.relations = provider.relations().clone();
    let kept = facts.relations.records.iter();
    let kept = kept
        .map(|row| row.sample_id.as_str())
        .collect::<BTreeSet<_>>();
    if let Some(ids) = &mut facts.input_sample_ids {
        ids.retain(|id| kept.contains(id.as_str()));
    }
    Ok(provider)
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

fn provider_training_request(
    dataset: &DatasetPackage,
    provider: &DatasetPackageMethodsProvider,
    recipe: &NativePipelineRecipe,
    library: &Path,
) -> Result<TrainingRequest, String> {
    let facts = provider_linear_facts(dataset, provider)?;
    let mut recipe = recipe.clone();
    if recipe.has_model() {
        dsl_units::weigh_recipe(library, provider, &mut recipe.steps)?;
    }
    let manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
    let recipe = &recipe;
    let mut request = crate::methods_contracts::lower_native_pipeline(&facts, recipe, &manifests)?;
    if recipe.has_model() {
        dsl_units::count_once(&mut request, provider)?;
    }
    if recipe.splitter().is_some() {
        prepare_operation(&mut request, provider, library, None)?;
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

/// Fit one fixed model on every training row, without folds, score or selection.
/// `prediction_names` names its outputs, as in [`run`]: the response
/// columns (time and event of a survival model) are not what it predicts.
/// The folds of the record serve out-of-fold predictions, which this omits.
/// A `retrain` takes any number of rows, repetitions and a classifier. It learns from the
/// rows of the final model of a run. Its outputs are the targets of the model, unless the
/// saved model had names of its own.
/// Returns the package, and what the fit did not use.
pub(crate) fn fit_unscored_pipeline(
    record: &Value,
    source_id: &str,
    recipe: &NativePipelineRecipe,
    prediction_names: Option<&[String]>,
    retrain: Option<UnscoredRetrain>,
    library: &Path,
    run_id: &str,
) -> Result<(dag_ml_core::InitialFullRefitPackage, Vec<String>), String> {
    if retrain.is_none()
        && (recipe.splitter().is_some()
            || recipe.steps.last().is_none_or(|s| s.role != "regressor"))
    {
        return Err("an unscored archive requires one regressor and no splitter".into());
    }
    let (dataset, _) =
        nirs4all_io_core::public_dataset::masked_matrix_dataset_package(record, source_id)?;
    let mut provider =
        DatasetPackageMethodsProvider::for_recipe(&dataset, record, source_id, recipe)?;
    let mut facts = provider_linear_facts(&dataset, &provider)?;
    if let Some(names) = prediction_names {
        check_prediction_names(names, recipe, &facts.target_names)?;
    }
    let mut recipe = recipe.clone();
    if retrain.is_some() {
        facts.declared_folds.clear();
        if recipe.splitter().is_some() {
            let mut run = recipe.clone();
            let manifests = native_controller_manifests(library, &mut run, &facts.target_names)?;
            let run = crate::methods_contracts::lower_pipeline(&facts, &run, &manifests, false);
            provider = with_learned_rows(provider, &mut facts, run, library)?;
            recipe.steps.remove(0);
        }
    }
    dsl_units::weigh_recipe(library, &provider, &mut recipe.steps)?;
    let manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
    let mut request =
        crate::methods_contracts::lower_pipeline(&facts, &recipe, &manifests, retrain.is_some())?;
    dsl_units::count_once(&mut request, &provider)?;
    request.campaign.split_invocation = None;
    let schema = crate::n4a_owner_portable::raw_source_schema(&dataset, source_id)?;
    let names = match prediction_names {
        Some(names) => names.to_vec(),
        None => request.options.outputs[0].target_names.clone(),
    };
    let metadata = &mut request.campaign.metadata;
    metadata.insert("raw_source_schema".into(), schema);
    let unnamed = unnamed_rows(record);
    metadata.insert(NUMBERED.into(), serde_json::json!(unnamed));
    if record["dataset"][UNNAMED_TARGETS] == true {
        metadata.insert(UNNAMED_TARGETS.into(), serde_json::json!(true));
    }
    let package = fit_without_folds(
        request,
        &provider,
        names,
        retrain.unwrap_or_default(),
        library,
        run_id,
    )?;
    Ok((package, provider.unused_input_warnings()))
}

/// Fit every step of the request once on the training rows, apart from those that a
/// transfer keeps.
fn fit_without_folds(
    mut request: TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
    names: Vec<String>,
    retrain: UnscoredRetrain,
    library: &Path,
    run_id: &str,
) -> Result<dag_ml_core::InitialFullRefitPackage, String> {
    use dag_ml_core as dag;
    let metadata = &mut request.campaign.metadata;
    metadata.insert(PREDICTION_NAMES_METADATA.into(), serde_json::json!(names));
    let classes = request.options.outputs[0].class_labels.clone();
    if classes.iter().any(|names| !names.is_empty()) {
        metadata.insert(CLASS_LABELS_METADATA.into(), serde_json::json!(classes));
    }
    let UnscoredRetrain { transfer_of, kept } = retrain;
    if let Some(source) = transfer_of {
        metadata.insert(TRANSFER_OF_METADATA.into(), source.into());
    }
    let (controllers, store) = prepare_operation(&mut request, provider, library, Some(names))?;
    store.keep(kept);
    let rows = store.bind_rows(&provider.run_relations());
    rows.map_err(|e| e.to_string())?;
    let fit = || -> dag::Result<dag::InitialFullRefitPackage> {
        let mut registry = dag::ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let root_seed = request.campaign.root_seed;
        let plan = dag::build_execution_plan(
            &request.plan_id,
            request.graph.clone(),
            request.campaign.clone(),
            &registry,
        )?;
        let samples = provider.relations().records.iter();
        let execution = dag::execute_initial_full_refit(dag::InitialFullRefitExecutionInput {
            package_id: format!("package:{run_id}"),
            run_id: dag::RunId::new(run_id)?,
            plan: &plan,
            training_envelope: provider.external_envelope(),
            training_sample_ids: &samples.map(|r| r.sample_id.clone()).collect::<Vec<_>>(),
            controllers: &controllers,
            data_provider: provider,
            root_seed,
            resource_limits: None,
            scheduler: dag::InitialRefitScheduler::Sequential,
        })?;
        Ok(execution.package)
    };
    fit().map_err(|e| e.to_string())
}

fn check_prediction_names(
    names: &[String],
    recipe: &NativePipelineRecipe,
    targets: &[String],
) -> Result<(), String> {
    let unique = names.iter().collect::<std::collections::BTreeSet<_>>();
    if !recipe.has_model()
        || names.is_empty()
        || names.iter().any(|name| name.trim().is_empty())
        || unique.len() != names.len()
        || recipe.candidates.len() != 1
        || !recipe.candidates[0].is_empty()
        || recipe
            .steps
            .last()
            .is_some_and(|s| s.role == "classifier" && names != targets)
    {
        return Err("unscored predictions require unique output names and one fixed model".into());
    }
    Ok(())
}

fn execute_provider_training(
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
    run_id: &str,
    request: &TrainingRequest,
) -> Result<(TrainingOutcome, PortablePredictorPackage), String> {
    let (training, _) = execute_ranked_training(provider, library, run_id, request, 1)?;
    let package = predictor_package(&training, format!("package:{run_id}"))?;
    Ok((training, package))
}

/// The training of the winner, and the refits of the pipelines ranked second to `top_k`-th
/// and of the best variant of each model that a recipe writes.
fn execute_ranked_training(
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
    run_id: &str,
    request: &TrainingRequest,
    top_k: usize,
) -> Result<(TrainingOutcome, Vec<dag_ml_core::RankedTraining>), RunError> {
    let outcome = format!("outcome:{run_id}");
    let run = dag_ml_core::RunId::new(run_id).map_err(|e| e.to_string())?;
    let bundle = dag_ml_core::BundleId::new(format!("bundle:{run_id}"));
    let ids = (outcome.as_str(), run, bundle.map_err(|e| e.to_string())?);
    let mut artifacts = dag_ml_core::InMemoryArtifactStore::new();
    crate::package_training::execute_ranked_training(
        provider,
        request,
        ids,
        library,
        &mut artifacts,
        top_k,
    )
}

fn predictor_package(
    training: &TrainingOutcome,
    id: String,
) -> Result<PortablePredictorPackage, String> {
    training
        .to_portable_predictor_package(
            id,
            dag_ml_core::FittedArtifactMode::PortableRequired,
            dag_ml_core::ArtifactLoadMode::NativePortable,
        )
        .map_err(|e| e.to_string())
}

/// Train a portable native pipeline with CV/OOF selection or run a fixed
/// data operation. Explicit prediction_names select unscored predictions
/// when response columns and predicted quantities have different semantics.
/// The JSON transport is a DAG Package V2, distinct from a Core .n4a archive.
/// An empty `source_id` is the only source of the dataset; a DSL recipe then reads
/// every source.
///
/// `pipelines` and `datasets` in place of `pipeline` and `dataset` run each recipe on each
/// dataset, see [`crate::runs`]. With `datasets`, `pipeline` can be a recipe or a list of
/// recipes. It gives the record of one run when there is only one pair.
///
/// `n_jobs` is the number of workers of the cross-validation, and `checkpoint` the file that
/// keeps its finished folds: a run that stopped goes on from there. `workspace` is the folder
/// of a workspace, which keeps each run, also a failed one. None changes a score.
pub fn run(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, RunError> {
    if record.get("retrain_of").is_some() {
        let mut request = record.clone();
        let model = request
            .as_object_mut()
            .unwrap()
            .remove("retrain_of")
            .unwrap();
        return rerun(request, model, source_id, library, run_id);
    }
    with_options(record, || run_record(record, source_id, library, run_id))
}

fn run_record(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, RunError> {
    if record.get("pipelines").is_some() || record.get("datasets").is_some() {
        return crate::runs::run_pairs(record, source_id, library, run_id);
    }
    let dsl = record.get("stack").is_none() && !is_native(&record["pipeline"]);
    for name in ["workspace", "results_path"] {
        if !dsl && record.get(name).is_some_and(|path| !path.is_null()) {
            return Err(format!("`{name}` keeps the runs of a recipe in the DAG-ML DSL").into());
        }
    }
    if !dsl {
        let recipe = record.get("stack").unwrap_or(&record["pipeline"]);
        crate::written_recipe::read(recipe, record)?;
    }
    if record.get("stack").is_some() || record["pipeline"].get("bases").is_some() {
        return Ok(run_stack(
            record,
            &named_source(record, source_id)?,
            library,
            run_id,
        )?);
    }
    if dsl {
        let run = dsl_pipeline::run_dsl_pipeline(record, source_id, library, run_id)?;
        return Ok(match crate::read_run::inner_output(&record["retrain_of"]) {
            Some(node) => crate::read_run::with_output(&run, node)?,
            None => run,
        });
    }
    let source_id = &named_source(record, source_id)?;
    Ok(run_pipeline_with_contract(
        record, source_id, library, run_id, None,
    )?)
}

/// Refuse a field that a recipe with `candidates` or `bases` does not read. The dataset says
/// `repetition` for every recipe, and with it the `aggregate` of the same column.
fn check_fields(record: &Value, known: &[&str]) -> Result<(), String> {
    let fields = record.as_object().ok_or("a run is an object")?;
    let recipes = ["pipeline", "stack"];
    if !fields.contains_key("dataset")
        || recipes
            .iter()
            .filter(|name| fields.contains_key(**name))
            .count()
            != 1
    {
        return Err("a run has a `dataset`, and a `pipeline` or a `stack`".into());
    }
    let of_every_run = ["dataset", "charts", "repetition"];
    let is_known = |name: &str| {
        let lists: [&[&str]; 5] = [
            &of_every_run,
            &recipes,
            known,
            &RUN_OPTIONS,
            &RECIPE_OPTIONS,
        ];
        lists.iter().any(|list| list.contains(&name))
            || name == "aggregate"
                && record["repetition"].is_string()
                && fields[name]["column"] == record["repetition"]
    };
    match fields
        .iter()
        .find(|(name, value)| !value.is_null() && !is_known(name))
    {
        None => Ok(()),
        Some((name, _)) => Err(format!(
            "`{name}` is for a recipe that is a list of steps: this one has `candidates` or `bases`"
        )),
    }
}

/// The source of a recipe that reads one.
fn named_source(record: &Value, source_id: &str) -> Result<String, String> {
    let sources = record["dataset"]["dataset"]["sources"].as_array();
    match (source_id, sources.map(Vec::as_slice)) {
        ("", Some([source])) => Ok(source["name"].as_str().unwrap_or_default().into()),
        ("", _) => Err("this recipe reads one source; name it with `source_id`".into()),
        _ => Ok(source_id.into()),
    }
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

/// Train the saved recipe again with the folds, operands and seed of this request.
pub fn retrain(mut request: Value, library: &Path, run_id: &str) -> Result<Value, String> {
    use crate::n4a_owner_native::RetrainMode;
    let fields = request
        .as_object_mut()
        .ok_or("retraining needs a model and a dataset")?;
    let model = fields.remove("model").ok_or("retraining needs a model")?;
    let mode = fields.remove("mode").unwrap_or_else(|| "full".into());
    let replacement = fields
        .remove("new_model")
        .filter(|value| !value.is_null())
        .map(|value| value.to_string());
    let mode = RetrainMode::parse(
        mode.as_str().unwrap_or_default(),
        replacement.as_deref(),
        crate::n4a::N4aMemoryBudget::host_allocator(),
    )
    .map_err(|error| error.to_string())?;
    if !matches!(mode, RetrainMode::Full) {
        return Err("retrain fits every step again; a transfer needs a .n4a file".into());
    }
    let multimodal = model["schema"] == "nirs4all.native-multimodal.v1";
    for name in fields.keys() {
        match name.as_str() {
            "dataset" => (),
            "operands" | "random_state" | "folds" | "repetition" | "aggregate" | "row_numbers"
                if !multimodal => {}
            _ => return Err(format!("retrain does not take `{name}`")),
        }
    }
    if multimodal {
        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::multimodal_workflow::validate_multimodal(&model)?;
            let config = &model["config"];
            request["pipeline"] = config["pipeline"].clone();
            request["source_policies"] = config["source_policies"].clone();
            return crate::multimodal_workflow::run_multimodal(&request, library, run_id);
        }
        #[cfg(target_arch = "wasm32")]
        return Err("a page does not run native-multimodal-retrain".into());
    }
    rerun(request, model, "", library, run_id).map_err(String::from)
}

fn rerun(
    mut request: Value,
    model: Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<Value, RunError> {
    let package = validate_pipeline(&model)?;
    let config = &model["config"];
    let metadata = &package.template.campaign.metadata;
    let (dataset, warnings) = dsl_sources::retraining_rows(config, metadata, &request["dataset"])?;
    request["dataset"] = dataset;
    let key = if config.get("stack").is_some() {
        "stack"
    } else {
        "pipeline"
    };
    request[key] = config[key].clone();
    let source = if source_id.is_empty() {
        config["source_id"]
            .as_str()
            .ok_or("Invalid native source ID")?
    } else {
        source_id
    };
    let source = source.to_owned();
    if key == "pipeline" && !is_native(&config[key])
        || crate::read_run::inner_output(&model).is_some()
    {
        request["retrain_of"] = model;
    }
    let mut run = with_options(&request, || run_record(&request, &source, library, run_id))?;
    if let Some(found) = run
        .pointer_mut("/results/manifest/run/warnings")
        .and_then(Value::as_array_mut)
    {
        found.extend(warnings.into_iter().map(Value::from));
    }
    Ok(run)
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
    check_fields(record, &["operands", "prediction_names", "folds"])?;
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
    let unused = match &supplied {
        Some(supplied) => recipe.unused_operands(supplied)?,
        None => Vec::new(),
    };
    let supplied =
        bind_reference_source(&dataset, &record["dataset"], source_id, &recipe, supplied)?;
    let provider = DatasetPackageMethodsProvider::for_operation(
        &dataset,
        source_id,
        recipe
            .has_model()
            .then(|| recipe.steps.last().is_some_and(|s| s.role == "classifier")),
        true,
        supplied,
    )?
    .refuse_copies()?
    .with_unused_operands(&unused)
    .with_folds(listed_folds(record.get("folds"))?)?;
    let facts = crate::n4a_owner_portable::provider_linear_facts(&dataset, &provider)?;
    if recipe.has_model() {
        dsl_units::weigh_recipe(library, &provider, &mut recipe.steps)?;
    }
    let manifests = native_controller_manifests(library, &mut recipe, &facts.target_names)?;
    let mut request = crate::methods_contracts::lower_native_pipeline(&facts, &recipe, &manifests)?;
    if recipe.has_model() {
        dsl_units::count_once(&mut request, &provider)?;
    }
    let names: Option<Vec<String>> = record
        .get("prediction_names")
        .map(serde::Deserialize::deserialize)
        .transpose()
        .map_err(|e: serde_json::Error| e.to_string())?;
    if let Some(names) = &names {
        check_prediction_names(names, &recipe, &facts.target_names)?;
    }
    if record["dataset"]["dataset"][UNNAMED_TARGETS] == true {
        request
            .campaign
            .metadata
            .insert(UNNAMED_TARGETS.into(), true.into());
    }
    let standalone = !recipe.has_model() || names.is_some();
    if recipe.splitter().is_some() || standalone {
        let (controllers, store) = prepare_operation(&mut request, &provider, library, names)?;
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
        schema_version: crate::run_states::RUN_RECORD_VERSION,
        config: PipelineConfig {
            source_id: source_id.into(),
            pipeline: recipe,
        },
        states: training.execution_bundle.states(),
        training_outcome: Box::new(training),
        package: Box::new(package),
    })
}

/// What goes beside the numbers of a prediction of classes. `class_labels` holds the
/// classes in the order of the probability columns. When the model learned text classes
/// these are their names, by class number, and `labels` has the one of each of
/// `sample_ids`. With several targets, `class_labels` has one list for each of them, and
/// `labels` one list for each row. `classes` has the names of each target.
pub(crate) fn class_names(
    replay: &Value,
    sample_ids: &[String],
    classes: &[Vec<String>],
) -> Result<serde_json::Map<String, Value>, String> {
    let mut names = serde_json::Map::new();
    if classes.iter().all(Vec::is_empty) {
        let numbers = &replay["classification_probabilities"][0]["class_labels"];
        if let Some(numbers) = numbers.as_array() {
            let whole = |number: &Value| match number.as_f64() {
                Some(value) if value.fract() == 0.0 => serde_json::json!(value as i64),
                _ => number.clone(),
            };
            let classes = numbers.iter().map(whole).collect();
            names.insert("class_labels".into(), Value::Array(classes));
        }
        return Ok(names);
    }
    let output = &replay["outputs"][0];
    let block = output
        .get("prediction")
        .unwrap_or(&output["predictions"][0]);
    let rows = |key: &str| block[key].as_array().into_iter().flatten();
    let ids = rows("sample_ids").map(Value::as_str);
    let numbers: BTreeMap<_, _> = ids.zip(rows("values")).collect();
    let label = |id: &String| {
        let row = numbers.get(&Some(id.as_str()))?.as_array()?;
        let label =
            |(number, names): (&Value, &Vec<String>)| names.get(number.as_f64()? as usize).cloned();
        let labels = row.iter().zip(classes).map(label);
        labels.collect::<Option<Vec<_>>>()
    };
    let labels: Option<Vec<_>> = sample_ids.iter().map(label).collect();
    let labels = labels.ok_or("a prediction has a class without a name")?;
    let labels = match classes {
        [_] => serde_json::json!(labels.concat()),
        _ => serde_json::json!(labels),
    };
    names.insert("labels".into(), labels);
    names.insert("class_labels".into(), listed_classes(classes));
    Ok(names)
}

/// The names of the classes: one list, or one for each target when there are several.
pub(crate) fn listed_classes(classes: &[Vec<String>]) -> Value {
    match classes {
        [only] => serde_json::json!(only),
        several => serde_json::json!(several),
    }
}

/// The values that a host presents alongside the full replay. Each multimodal target was
/// predicted on the same rows, in the order of the input.
pub(crate) fn prediction_columns(answer: &mut Value) {
    let targets = answer["target_results"].as_array();
    let parts: Vec<_> = match targets {
        Some(results) => results.iter().map(|one| &one["replay"]).collect(),
        None => vec![&*answer],
    };
    let first = parts[0];
    let block = |i: usize| {
        let output = &parts[i]["outputs"][0];
        output
            .get("prediction")
            .unwrap_or(&output["predictions"][0])
    };
    let ids = &block(0)["sample_ids"];
    let mut fields = serde_json::Map::new();
    fields.insert("sample_ids".into(), ids.clone());
    if let Some(results) = targets {
        fields.insert(
            "target_names".into(),
            results
                .iter()
                .map(|one| one["target_name"].clone())
                .collect(),
        );
        for key in ["row_identity", "unnamed_matrix"] {
            fields.insert(key.into(), first[key].clone());
        }
    } else {
        fields.insert("target_names".into(), block(0)["target_names"].clone());
    }
    let one = parts.len() == 1;
    let column = |i: usize, row: usize, labels: bool| {
        if labels && parts[i].get("labels").is_some() {
            return parts[i]["labels"][row].clone();
        }
        let values = &block(i)["values"][row];
        match values.as_array().map(Vec::as_slice) {
            Some([value]) => value.clone(),
            _ => values.clone(),
        }
    };
    for (name, labels) in [("raw_values", false), ("y_pred", true)] {
        let rows = 0..ids.as_array().map_or(0, Vec::len);
        let values = rows.map(|row| {
            if one {
                column(0, row, labels)
            } else {
                (0..parts.len()).map(|i| column(i, row, labels)).collect()
            }
        });
        fields.insert(name.into(), values.collect());
    }
    for (name, path) in [
        ("class_names", "/class_labels"),
        ("y_proba", "/classification_probabilities/0/values"),
    ] {
        if one {
            if let Some(value) = first.pointer(path) {
                fields.insert(name.into(), value.clone());
            }
        } else if parts.iter().any(|part| part.pointer(path).is_some()) {
            let values = parts
                .iter()
                .map(|part| part.pointer(path).cloned().unwrap_or_default());
            fields.insert(name.into(), values.collect());
        }
    }
    answer.as_object_mut().unwrap().extend(fields);
}

/// Cold, target-free replay is executed entirely by native DAG controllers. A
/// recipe with a branch by metadata needs its column in `metadata`; the other
/// columns are not read. A `dataset` holds the rows with their sources and metadata;
/// a model of several sources needs it.
pub fn predict(record: &Value, library: &Path, run_id: &str) -> Result<Value, String> {
    runtime_for_series(record, library)?;
    let rows = read_rows(record, "predict", &[], None)?;
    answer_rows(record, rows, library, run_id)
}

/// The predictions of the `rows` of a request, with what tells these rows from others.
fn answer_rows(
    record: &Value,
    rows: dsl_sources::NewRows,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    let identity = RowIdentity::of_new_rows(record, rows.x.rows);
    let mut answer =
        FittedPipeline::open(&record["model"], library, run_id)?.answer(rows, run_id)?;
    identity.write_to(&mut answer);
    prediction_columns(&mut answer);
    answer["model_name"] = crate::read_run::model_name(&record["model"]).into();
    Ok(answer)
}

/// [`predict`] for a host that has the rows as a matrix, whatever `x` holds.
pub fn predict_pipeline_matrix(
    record: &Value,
    x: dag_ml_core::NumericMatrix,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    if record.get("mask").is_some() {
        return pipeline_explain::predict_masks(record, x, library, run_id);
    }
    let rows = read_rows(record, "predict", &[], Some(x))?;
    answer_rows(record, rows, library, run_id)
}

/// Methods summarizes the series of `dataset` before a model reads them, so its runtime comes
/// first.
fn runtime_for_series(record: &Value, library: &Path) -> Result<(), String> {
    let source = record["model"]["config"]["source_id"].as_str();
    if dsl_series::has_series(&record["dataset"], source.unwrap_or_default()) {
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(crate) fn invalid_rows(record: &Value, message: &str) -> String {
    if record.get("dataset").is_some() && record.get("sample_ids").is_some() {
        "give the names of the rows in `data` or in `sample_ids`, not in both".into()
    } else {
        message.into()
    }
}

/// The rows that a request of `command` gives to its model, beside its `optional` keys.
fn read_rows(
    record: &Value,
    command: &str,
    optional: &[&str],
    x: Option<dag_ml_core::NumericMatrix>,
) -> Result<dsl_sources::NewRows, String> {
    let from_dataset = record.get("dataset").is_some();
    let known = match from_dataset {
        true => &["model", "dataset"][..],
        false => &["model", "x", "sample_ids", "metadata"],
    };
    if record.as_object().is_none_or(|fields| {
        let is_known = |name: &str| known.contains(&name) || optional.contains(&name);
        known[..2].iter().any(|name| !fields.contains_key(*name))
            || !fields.keys().all(|name| is_known(name))
    }) {
        return Err(invalid_rows(record, &format!(
            "{command} requires model and dataset, or model and x, and then accepts sample_ids and metadata"
        )));
    }
    let config = &record["model"]["config"];
    let template = &record["model"]["package"]["template"];
    let config = match config["sources"].is_array() {
        true => {
            let graph = GraphSpec::deserialize(&template["graph"]).map_err(|e| e.to_string())?;
            &dsl_sources::with_unread(config.clone(), &graph)
        }
        false => config,
    };
    let signed = &template["campaign"]["metadata"]["raw_source_schema"];
    if from_dataset {
        dsl_sources::new_rows(config, signed, &record["dataset"])
    } else {
        let x = match x {
            Some(x) => x,
            None => dsl_sources::read_matrix(&record["x"])?,
        };
        let sample_ids = dsl_sources::names_of_new_rows(record, x.rows);
        let sample_ids = Vec::deserialize(&sample_ids).map_err(|e| e.to_string())?;
        let metadata = record.get("metadata").cloned().unwrap_or_default();
        let numbered_rows = dsl_sources::given_names(record, x.rows).is_none();
        let rows = dsl_sources::matrix_rows(config, signed, sample_ids, x, metadata)?;
        Ok(dsl_sources::NewRows {
            numbered_rows,
            ..rows
        })
    }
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
        Ok(crate::pipeline_workflow::run(
            &json!({"dataset":data,"operands":operands,"pipeline":{"steps":steps,"candidates":[{}]}}),
            "spectra",
            Path::new(&library),
            "operand-test",
        )?)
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

    /// The reference is the same whether the caller builds the paired domain or
    /// names the second source, whose rows come in another order.
    #[test]
    fn a_second_source_of_the_record_is_the_paired_reference() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let two_sources = |channels: usize| {
            let mut data = crate::test_fixture::dense_training_record();
            let mut reference = data["dataset"]["sources"][0].clone();
            reference["name"] = json!("standards");
            let rows = data["dataset"]["sources"][0]["array"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.as_array().unwrap()[..channels]
                        .iter()
                        .enumerate()
                        .map(|(j, v)| 1.1 * v.as_f64().unwrap() + ((i * j) as f64).cos() * 0.05)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let reversed = rows.iter().rev().collect::<Vec<_>>();
            reference["array"] = json!({"dtype":"float64","shape":[12,channels],"values":reversed});
            let ids = reference["sample_ids"].as_array_mut().unwrap();
            ids.reverse();
            data["dataset"]["sources"]
                .as_array_mut()
                .unwrap()
                .push(reference);
            (data, rows)
        };
        let steps = |method: &str, fit_inputs: Value| {
            json!([{"method_id":method,"role":"transformer","fit_inputs":fit_inputs},
                {"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":0.5}}])
        };
        let averages = |record: &Value| record["training_outcome"]["oof_averages"].clone();
        let direct = "preprocessing.transfer.direct_standardization";
        let (data, rows) = two_sources(7);
        let named = run(
            steps(direct, json!({"target_source":1})),
            json!({}),
            data.clone(),
        )
        .unwrap();
        validate_pipeline(&named).unwrap();
        let features = ["f0", "f1", "f2", "f3", "f4", "f5", "f6"];
        let table = rows
            .iter()
            .enumerate()
            .map(|(i, row)| (format!("s{i}"), row))
            .collect::<BTreeMap<_, _>>();
        let supplied = run(
            steps(direct, json!({"target_domain":"standards"})),
            json!({"domains":{"standards":{"mode":"paired","feature_ids":features,"rows":table}}}),
            crate::test_fixture::dense_training_record(),
        )
        .unwrap();
        assert_eq!(averages(&named), averages(&supplied));
        let mut reference = data.clone();
        reference["dataset"]["sources"]
            .as_array_mut()
            .unwrap()
            .remove(0);
        let request = json!({"model": named, "dataset": reference});
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let failure = crate::pipeline_workflow::predict(&request, Path::new(&library), "predict")
            .unwrap_err();
        assert!(failure.contains("it has \"standards\""), "{failure}");

        for (fit_inputs, message) in [
            (json!({"target_source":0}), "target_source 0 is `spectra`"),
            (json!({"target_source":2}), "target_source must be 0 or 1"),
            (json!({"target_source":true}), "expected usize"),
            (json!({"target_source":"standards"}), "expected usize"),
            (
                json!({"target_source":1,"target_domain":"x"}),
                "either target_domain or target_source",
            ),
        ] {
            let failure = run(steps(direct, fit_inputs), json!({}), data.clone()).unwrap_err();
            assert!(failure.contains(message), "{failure}");
        }
        let failure = run(
            steps(direct, json!({"target_source":1})),
            json!({}),
            crate::test_fixture::dense_training_record(),
        )
        .unwrap_err();
        assert!(failure.contains("exactly two sources"), "{failure}");
        let snv = "preprocessing.scatter.snv";
        assert!(run(steps(snv, json!({"target_source":1})), json!({}), data).is_err());
    }

    /// A splitter, a sample filter and a selector read the classes 1, 2, 10 as 0, 1, 2.
    #[test]
    fn each_target_has_the_names_of_its_classes() {
        let replay = json!({"outputs": [{"predictions": [{
            "sample_ids": ["b", "a"], "values": [[2.0, 0.0], [1.0, 1.0]]
        }]}]});
        let names = |names: &[&str]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
        let classes = [names(&["oat", "rye", "wheat"]), names(&["dry", "wet"])];
        let answer = super::class_names(&replay, &names(&["a", "b"]), &classes).unwrap();
        assert_eq!(answer["labels"], json!([["rye", "wet"], ["wheat", "dry"]]));
        assert_eq!(answer["class_labels"], json!(classes));
    }

    #[test]
    fn class_labels_do_not_change_the_supervised_steps() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let outcome = |labels: [i64; 3]| {
            let mut data = crate::test_fixture::dense_training_record();
            let y = (0..12).map(|i| labels[i * 7 % 12 / 4]).collect::<Vec<_>>();
            data["dataset"]["task_type"] = json!("classification");
            data["dataset"]["y"] = json!({"dtype":"int64","shape":[12],"values":y});
            let steps = json!([
                {"method_id":"splitters.spxy_fold","role":"splitter","params":{"n_splits":3}},
                {"method_id":"filters.y_outlier","role":"sample_filter","params":{"method":"zscore","threshold":1.3}},
                {"method_id":"filters.correlation","role":"selector","params":{"top_k":2}},
                {"method_id":"models.classification.pls_logistic","role":"classifier","params":{"n_components":1}}]);
            let mut record = run(steps, json!({}), data).unwrap();
            let folds = record["training_outcome"]["effective_plan"]["fold_set"]["folds"].take();
            let mut classes = record["training_outcome"]["oof_averages"][0]
                ["classification_probabilities"]
                .take();
            assert_eq!(classes["class_labels"], json!(labels.map(|v| v as f64)));
            (
                folds,
                classes["sample_ids"].take(),
                classes["values"].take(),
            )
        };
        let expected = outcome([0, 1, 2]);
        assert_eq!(expected.1.as_array().unwrap().len(), 12);
        assert_eq!(outcome([1, 2, 10]), expected);
    }

    /// The names of the training rows come first, and a name that only a test row or a
    /// masked cell has is not a class. The numbers are those of the classes 0, 1, 2.
    #[test]
    fn text_classes_give_the_numbers_of_their_codes_and_their_names() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let names = ["Avoine", "bl\u{e9}", "\u{e9}peautre"];
        let steps = json!([{"method_id":"models.classification.pls_logistic","role":"classifier","params":{"n_components":1}}]);
        let fit = |y: Value| {
            let mut data = crate::test_fixture::dense_training_record();
            data["dataset"]["task_type"] = json!("classification");
            data["dataset"]["y"] = y;
            data["dataset"]["partitions"]["values"][11] = json!("test");
            data["dataset"]["target_mask"] = json!({"dtype":"bool","shape":[12],
                "values":(0..12).map(|i| i != 5).collect::<Vec<_>>()});
            run(steps.clone(), json!({}), data).unwrap()
        };
        let code = |i: usize| i * 7 % 12 / 4;
        let codes = (0..12).map(code).collect::<Vec<_>>();
        let mut text = codes.iter().map(|code| names[*code]).collect::<Vec<_>>();
        (text[5], text[11]) = ("masked", "Aaa");
        let numbers = fit(json!({"dtype":"int64","shape":[12],"values":codes}));
        let named = fit(json!({"dtype":"<U8","shape":[12],"values":text}));
        let averages = |record: &Value| {
            let block = &record["training_outcome"]["oof_averages"][0];
            (
                block["predictions"]["values"].clone(),
                block["classification_probabilities"].clone(),
            )
        };
        assert_eq!(averages(&named), averages(&numbers));
        let binding =
            |record: &Value| record["package"]["output_bindings"][0]["class_labels"].clone();
        assert_eq!(binding(&named), json!([names]));
        assert_eq!(binding(&numbers), json!([[]]));

        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let predict = |model: &Value| {
            let x = crate::test_fixture::dense_training_record();
            let x = &x["dataset"]["sources"][0]["array"]["values"];
            let query = json!({"model":model,"sample_ids":["q1","q0"],"x":[x[9],x[0]]});
            crate::pipeline_workflow::predict(&query, Path::new(&library), "names").unwrap()
        };
        let (answer, plain) = (predict(&named), predict(&numbers));
        let block = |answer: &Value| answer["outputs"][0]["predictions"][0]["values"].clone();
        assert_eq!(block(&answer), block(&plain));
        let found: Vec<Vec<f64>> = serde_json::from_value(block(&answer)).unwrap();
        let labels = found.iter().map(|row| names[row[0] as usize]);
        assert_eq!(answer["labels"], json!(labels.collect::<Vec<_>>()));
        assert_eq!(answer["class_labels"], json!(names));
        assert!(plain.get("labels").is_none());
        assert_eq!(plain["class_labels"], json!([0, 1, 2]));

        let source = &answer["source_training_outcome"]["outcome_fingerprint"];
        assert_eq!(*source, named["training_outcome"]["outcome_fingerprint"]);
        let x = crate::test_fixture::dense_training_record();
        let x = &x["dataset"]["sources"][0]["array"]["values"];
        let query = json!({"model":named,"sample_ids":["q1","q0"],"x":[x[9],x[0]]});
        let rows = read_rows(&query, "test", &[], None).unwrap();
        let mut model = FittedPipeline::open(&named, Path::new(&library), "names").unwrap();
        let replay = model.replay(rows, "names").unwrap();
        assert_eq!(json!(replay.outputs), answer["outputs"]);
        let refusal = crate::n4a_owner_portable::io_package_provider::refuse_text_classes(
            &replay.outputs[0].binding,
        );
        assert_eq!(
            refusal.unwrap_err(),
            "Conformal intervals need a regression model"
        );
    }

    fn ridge() -> Value {
        json!([{"method_id":"preprocessing.scaling.standard_scale","role":"transformer"},
            {"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":0.5}}])
    }

    #[test]
    fn an_operand_no_step_reads_changes_nothing_and_is_reported() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let data = crate::test_fixture::dense_training_record();
        let weights = (0..12)
            .map(|i| (format!("s{i}"), json!(1 + i)))
            .collect::<BTreeMap<_, _>>();
        let axis =
            json!({"unit":"nm","coordinates":{"f0":1,"f1":2,"f2":3,"f3":4,"f4":5,"f5":6,"f6":7}});
        let plain = run(ridge(), json!({}), data.clone()).unwrap();
        let record = run(
            ridge(),
            json!({"metadata":{"weight":weights,"batch":weights},"feature_groups":{"f0":1},"axis":axis}),
            data.clone(),
        )
        .unwrap();
        assert_eq!(plain["training_outcome"]["warnings"], json!([]));
        assert_eq!(
            record["training_outcome"]["warnings"],
            json!(["not used by any pipeline step: operands metadata.batch, metadata.weight, feature_groups, axis"])
        );
        assert!(!plain["states"].as_object().unwrap().is_empty());
        assert_eq!(plain["states"], record["states"]);

        // A column that one candidate alone reads is in use.
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let warnings = |record: Value, run_id: &str| {
            let run =
                crate::pipeline_workflow::run(&record, "spectra", Path::new(&library), run_id)
                    .unwrap();
            serde_json::to_value(run).unwrap()["training_outcome"]["warnings"].clone()
        };
        assert_eq!(
            warnings(
                json!({"dataset":data,"operands":{"metadata":{"w":weights}},"pipeline":{
                    "steps":[{"method_id":"models.regularized.weighted_pls","role":"regressor"}],
                    "candidates":[{"fit_inputs_v1":{"sample_weight":{"metadata":"w"}}}]}}),
                "candidate-operand"
            ),
            json!([])
        );
        let base = json!({"method_id":"models.regularized.ridge","role":"regressor"});
        assert_eq!(
            warnings(
                json!({"dataset":data,"operands":{"metadata":{"weight":weights}},
                    "stack":{"method_id":"aom_pop.linear_ridge_stack","bases":[base,base],
                        "inner_folds":2,"ridge_lambda":1}}),
                "stack-operand"
            ),
            json!(["not used by any pipeline step: operands metadata.weight"])
        );
    }

    /// IO keeps the identity of every row for each handle. A handle for each fold of each
    /// candidate took 10 GB for 200 candidates on 500 rows.
    #[test]
    fn more_candidates_need_no_more_handles_of_the_same_rows() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let library = Path::new(&library);
        let data = crate::test_fixture::dense_training_record();
        let handles = |alphas: &[f64]| {
            let candidates = alphas.iter().map(|alpha| json!({"alpha": alpha}));
            let recipe = json!({"steps": ridge(), "candidates": candidates.collect::<Vec<_>>()});
            let recipe: NativePipelineRecipe = serde_json::from_value(recipe).unwrap();
            let assembled = canonical_export_training_request(
                &data,
                "spectra",
                &recipe,
                |dataset, provider| provider_training_request(dataset, provider, &recipe, library),
            );
            let (_, provider, request) = assembled.unwrap();
            let (outcome, _) =
                execute_provider_training(&provider, library, "handles", &request).unwrap();
            assert_eq!(outcome.effective_plan.variants.len(), alphas.len());
            provider.views()
        };
        let two = handles(&[0.1, 1.0]);
        assert!(!two.is_empty());
        assert_eq!(handles(&[0.1, 0.5, 1.0, 5.0, 10.0]), two);
    }

    /// Rows 1 and 7 are the declared test rows, row 4 waits for a prediction.
    /// Lexicographic order (s0, s1, s10, s11, s2...) differs from row order.
    #[test]
    fn results_name_the_caller_rows_and_report_the_unused_ones() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let mut data = crate::test_fixture::dense_training_record();
        let mut partitions = ["train"; 12];
        (partitions[1], partitions[7], partitions[4]) = ("test", "test", "predict");
        data["dataset"]["partitions"]["values"] = json!(partitions);
        data["dataset"]["partitions"]["dtype"] = json!("<U7");
        let record = run(ridge(), json!({}), data.clone()).unwrap();
        validate_pipeline(&record).unwrap();
        let training: TrainingOutcome =
            serde_json::from_value(record["training_outcome"].clone()).unwrap();
        assert_eq!(
            training.warnings,
            [
                "not predicted during training: 1 rows of the `predict` partition",
                "not predicted during training: 2 rows of the `test` partition"
            ]
        );
        // `sample_indices` number the training rows as the caller ordered them.
        let trained = (0..12)
            .filter(|row| partitions[*row] == "train")
            .collect::<Vec<_>>();
        let truth = &data["dataset"]["y"]["values"];
        let rows =
            crate::result_projection::project_training_predictions(&training, "d", "regression")
                .unwrap();
        assert!(!rows.is_empty());
        for row in &rows {
            for (i, id) in row["sample_ids"].as_array().unwrap().iter().enumerate() {
                let position = trained[row["sample_indices"][i].as_u64().unwrap() as usize];
                assert_eq!(data["dataset"]["sample_ids"][position], *id);
                if row["y_true_shape"] != json!([]) {
                    assert_eq!(row["y_true"][i].as_f64(), truth[position].as_f64());
                }
            }
        }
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
            crate::pipeline_workflow::run(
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
        let record = crate::pipeline_workflow::run(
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
