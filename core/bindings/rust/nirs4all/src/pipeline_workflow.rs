//! Product recipes compose the live native Methods catalog into DAG nodes.
//! Numerics, execution, leakage validation and portable state belong upstream.
//! DAG assembles the request; this module supplies the native manifests.
#[path = "dsl_aggregation.rs"]
pub(crate) mod dsl_aggregation;
#[path = "dsl_columns.rs"]
mod dsl_columns;
#[path = "dsl_compile.rs"]
mod dsl_compile;
#[path = "dsl_cut_target.rs"]
pub(crate) mod dsl_cut_target;
#[path = "dsl_dataset_rules.rs"]
mod dsl_dataset_rules;
#[path = "dsl_metadata_filter.rs"]
mod dsl_metadata_filter;
#[path = "dsl_more_rows.rs"]
mod dsl_more_rows;
#[path = "dsl_operators.rs"]
pub(crate) mod dsl_operators;
#[path = "dsl_pipeline.rs"]
pub(crate) mod dsl_pipeline;
pub use dsl_pipeline::pipeline_columns;
pub(crate) use dsl_sources::training_columns;
#[path = "dsl_repetitions.rs"]
pub(crate) mod dsl_repetitions;
#[path = "dsl_results.rs"]
mod dsl_results;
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
pub(crate) mod dsl_transfer;
#[path = "dsl_units.rs"]
mod dsl_units;
#[path = "dsl_unscored.rs"]
pub(crate) mod dsl_unscored;
#[path = "fitted_pipeline.rs"]
mod fitted_pipeline;
#[path = "fold_answers.rs"]
pub(crate) mod fold_answers;
#[path = "pipeline_explain.rs"]
mod pipeline_explain;
#[path = "pipeline_steps.rs"]
pub(crate) mod pipeline_steps;
#[path = "training_dataset.rs"]
pub(crate) mod training_dataset;
#[cfg(not(target_arch = "wasm32"))]
pub use dsl_transfer::transfer_choice;
pub(crate) use fitted_pipeline::FittedPipeline;
pub use pipeline_explain::explain;
pub(crate) use pipeline_explain::explanation_summary;
pub use pipeline_steps::{transform, STEP_ROWS_SCHEMA};
pub use training_dataset::trained_on;
pub(crate) use training_dataset::{
    is_number, of_model, parent_of_plan, samples_of_plan, unnamed_of_plan, PARENT, UNNAMED_TARGETS,
};

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{
    ControllerManifest, DslTrainingRecipe, ExecutionPlan, NodeId, PortablePredictorPackage,
    TrainingOutcome, TrainingRequest,
};
use nirs4all_io_core::dataset::CheckedDataset;
use serde::Deserialize;
use serde_json::{json, Map, Value};

pub use crate::n4a_owner_portable::NativePipelineProducerError;

use crate::conformal_rows::RowIdentity;
use crate::n4a_owner_portable::io_package_provider::RunProvider;
use crate::n4a_owner_portable::{
    UnscoredRetrain, CLASS_LABELS_METADATA, PREDICTION_NAMES_METADATA, TRANSFER_OF_METADATA,
};
use crate::request::Request;
use crate::run_options::with_options;
use crate::run_output::RunOutput;
use crate::runs::RunError;
use crate::trained::Trained;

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
    provider: &RunProvider,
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
    provider: &RunProvider,
    library: &Path,
    names: Option<Vec<String>>,
) -> Result<
    (
        dag_ml_core::RuntimeControllerRegistry,
        crate::methods::FeatureStore,
    ),
    RunError,
> {
    use dag_ml_core as dag;
    let mut controllers = dag::RuntimeControllerRegistry::new();
    crate::methods::host_metric::register(&mut controllers).map_err(|e| e.to_string())?;
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let operands = operand_bindings(request, provider);
    let store = crate::methods::register_host_feature_store(
        &mut controllers,
        runtime,
        operands,
        names,
        None,
        Some(&request.graph),
    )
    .map_err(|e| e.to_string())?;
    if needs_split(request) {
        *request =
            dag::materialize_training_split(request, provider.relations(), provider, &controllers)?;
    }
    Ok((controllers, store))
}

/// Fit the steps of a recipe without a model once, on the training rows.
fn fit_steps(
    request: &mut TrainingRequest,
    provider: &RunProvider,
    library: &Path,
    run_id: &str,
) -> Result<(dag_ml_core::VariantId, Vec<dag_ml_core::LineageRecord>), String> {
    use dag_ml_core as dag;
    let (controllers, store) = prepare_operation(request, provider, library, None)?;
    if let Some(shown) = &provider.shown {
        store.show(shown);
    }
    let rows = store.bind_rows(&provider.run_relations());
    rows.map_err(|e| e.to_string())?;
    let fit = || -> dag::Result<(dag::VariantId, Vec<dag::LineageRecord>)> {
        let mut registry = dag::ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let (graph, campaign) = (request.graph.clone(), request.campaign.clone());
        let plan = dag::build_execution_plan(&request.plan_id, graph, campaign, &registry)?;
        let root_seed = request.campaign.root_seed;
        let mut context = dag::RunContext::new(dag::RunId::new(run_id)?, root_seed);
        let variant = plan.variants[0].variant_id.clone();
        context.variant_id = Some(variant.clone());
        let mut artifacts = dag::InMemoryArtifactStore::new();
        let results = dag::SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                &plan,
                &controllers,
                provider,
                &mut artifacts,
                &mut context,
                dag::Phase::Refit,
            )?;
        let mut failed = results
            .iter()
            .flat_map(|step| &step.rows_without_prediction);
        if let Some((id, reason)) = failed.next() {
            return Err(dag::DagMlError::RuntimeValidation(format!(
                "cannot transform `{id}`: {reason}"
            )));
        }
        Ok((
            variant,
            results.into_iter().map(|step| step.lineage).collect(),
        ))
    };
    fit().map_err(|e| e.to_string())
}

/// Give the class of each training row to stratified folds of DAG-ML. A regression has none, and
/// DAG-ML then says which folds to write.
fn give_split_classes(request: &mut TrainingRequest, provider: &RunProvider) -> Result<(), String> {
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
    provider: &RunProvider,
    library: &Path,
) -> Result<bool, RunError> {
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
    provider: RunProvider,
    facts: &mut crate::methods::TrainingFacts,
    mut request: TrainingRequest,
    library: &Path,
) -> Result<RunProvider, String> {
    let rows = split_rows(&mut request, &provider, library).map(|_| {
        let split = request.campaign.split_invocation.as_ref();
        split.and_then(|split| split.refit_sample_ids())
    });
    let provider = provider.with_learned_rows(rows.map_err(String::from))?;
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

/// Fit every step of the request once on the training rows, apart from those that a
/// transfer keeps.
fn fit_without_folds(
    mut request: TrainingRequest,
    provider: &RunProvider,
    names: Vec<String>,
    retrain: UnscoredRetrain,
    library: &Path,
    run_id: &str,
) -> Result<dag_ml_core::InitialFullRefitExecution, String> {
    use dag_ml_core as dag;
    let metadata = &mut request.campaign.metadata;
    metadata.insert(PREDICTION_NAMES_METADATA.into(), json!(names));
    let classes = request.options.outputs[0].class_labels.clone();
    if classes.iter().any(|names| !names.is_empty()) {
        metadata.insert(CLASS_LABELS_METADATA.into(), json!(classes));
    }
    let UnscoredRetrain { transfer_of, kept } = retrain;
    if let Some(source) = transfer_of {
        metadata.insert(TRANSFER_OF_METADATA.into(), source.into());
    }
    let (controllers, store) = prepare_operation(&mut request, provider, library, Some(names))?;
    store.keep(kept);
    let rows = store.bind_rows(&provider.run_relations());
    rows.map_err(|e| e.to_string())?;
    let fit = || -> dag::Result<dag::InitialFullRefitExecution> {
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
        dag::execute_initial_full_refit(dag::InitialFullRefitExecutionInput {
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
        })
    };
    fit().map_err(|e| e.to_string())
}

/// The training of the winner, and the other refits that `refit` chooses, with the one
/// of the best variant of each model that a recipe writes.
fn execute_ranked_training(
    provider: &RunProvider,
    library: &Path,
    run_id: &str,
    request: &TrainingRequest,
    refit: &[dag_ml_core::cv_refit::RefitCriterion],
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
        refit,
    )
}

fn predictor_package(
    training: &mut TrainingOutcome,
    id: String,
) -> Result<PortablePredictorPackage, String> {
    training
        .sign_with_package(
            id,
            dag_ml_core::FittedArtifactMode::PortableRequired,
            dag_ml_core::ArtifactLoadMode::NativePortable,
        )
        .map_err(|e| e.to_string())
}

/// Run a recipe on a dataset: the cross-validation, the selection of the best pipeline and its
/// refit. `prediction_names` names the outputs of a model that no target measures: the run then
/// has predictions and no score. An empty `source_id` reads every source of the dataset.
///
/// `pipelines` and `datasets` in place of `pipeline` and `dataset` run each recipe on each
/// dataset, see [`crate::runs`]. With `datasets`, `pipeline` can be a recipe or a list of
/// recipes.
///
/// `n_jobs` is the number of workers of the cross-validation, and `checkpoint` the file that
/// keeps its finished folds: a run that stopped goes on from there. `workspace` is the folder
/// of a workspace, which keeps each run, also a failed one. None changes a score.
pub fn run(
    request: &Request,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let fields = &request.fields;
    with_options(fields, || {
        if fields.get("pipelines").is_some() || fields.get("datasets").is_some() {
            return crate::runs::run_pairs(request, source_id, library, run_id);
        }
        run_one(request, None, source_id, library, run_id)
    })
}

/// Run the recipe of a request on its dataset. `first` is the model that this run trains again.
fn run_one(
    request: &Request,
    first: Option<&Trained>,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let written = crate::written_recipe::read(&request.fields["pipeline"], &request.fields)?;
    let (run, store) =
        dsl_pipeline::run_recipe(request, written, first, source_id, library, run_id)?;
    Ok(RunOutput {
        runs: vec![run],
        stores: vec![Arc::new(store)],
        ..RunOutput::default()
    })
}

/// Train the recipe of `model` again, or this model alone with the mode `model`, with the dataset,
/// the operands and the seed of this request.
pub fn retrain(
    model: &Trained,
    mut request: Request,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, String> {
    use crate::n4a_owner_native::RetrainMode;
    let fields = request.fields.as_object_mut();
    let fields = fields.ok_or("retraining needs a model and a dataset")?;
    let mode = fields.remove("mode").unwrap_or_else(|| "full".into());
    let replacement = fields.remove("new_model");
    let replacement = replacement.filter(|value| !value.is_null());
    let mode = RetrainMode::parse(
        mode.as_str().unwrap_or_default(),
        replacement.map(|value| value.to_string()).as_deref(),
        crate::n4a::N4aMemoryBudget::host_allocator(),
    )
    .map_err(|error| error.to_string())?;
    if matches!(mode, RetrainMode::Transfer { .. }) {
        return Err("retrain fits every step again; a transfer needs a .n4a file".into());
    }
    let known = ["dataset", "operands", "random_state"];
    if let Some(name) = fields.keys().find(|name| !known.contains(&name.as_str())) {
        return Err(format!("retrain does not take `{name}`"));
    }
    let alone = matches!(mode, RetrainMode::Model);
    run_again(model, request, alone, library, run_id).map_err(String::from)
}

/// The recipe of the model of `plan` alone, or of `base`, a model that the last one reads.
pub(crate) fn recipe_of_model(
    recipe: &Value,
    plan: &ExecutionPlan,
    base: Option<&NodeId>,
) -> Result<Value, String> {
    let recipe = DslTrainingRecipe::deserialize(recipe).map_err(|e| e.to_string())?;
    let recipe = recipe.of_trained_model(plan, base);
    Ok(json!(recipe.map_err(|e| e.to_string())?))
}

fn run_again(
    model: &Trained,
    mut request: Request,
    alone: bool,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let package = model.package()?;
    let bundle = &package.execution_bundle;
    let states = bundle.refit_artifacts.iter();
    let states = states.map(|own| (own, &bundle.raw_artifact_payloads[&own.artifact.id]));
    let graph = &package.effective_plan.graph_plan.graph;
    crate::n4a_owner_native::keep_trained(graph, &states.collect::<Vec<_>>());
    let (config, campaign) = (&model.config, &package.effective_plan.campaign);
    // The node of a model that the last one reads, when the user holds this one.
    let base = match package.run_output_bindings.is_empty() {
        true => None,
        false => Some(&package.output_bindings[0].node_id),
    };
    let recipe = match alone {
        true => recipe_of_model(&config["pipeline"], &package.effective_plan, base)?,
        false => config["pipeline"].clone(),
    };
    let (pipeline, told) = match campaign.is_without_samples() {
        true => {
            let rows = request.dataset("dataset")?;
            recipe_of_file(campaign, of_model(model)?.as_deref(), &recipe, rows, rows)?
        }
        false => (recipe, Vec::new()),
    };
    request.fields["pipeline"] = pipeline;
    let source = config["source_id"].as_str().ok_or("Invalid source ID")?;
    let mut run = with_options(&request.fields, || {
        run_one(&request, Some(model), source, library, run_id)
    })?;
    // The model answers with one of its parts, and so does the new one.
    if let Some(base) = base.filter(|_| !alone) {
        answer_with(&mut run, base)?;
    }
    tell(&mut run, told);
    Ok(run)
}

/// The run answers with its model `node`, which the chosen one reads.
pub(crate) fn answer_with(run: &mut RunOutput, node: &NodeId) -> Result<(), String> {
    let store = Arc::make_mut(&mut run.stores[0]);
    let Some(selection) = &mut store.selection else {
        return Ok(());
    };
    // Without a refit, nothing answers.
    let Some(whole) = selection.effective else {
        return Ok(());
    };
    let variant = &store.models[whole as usize].variant;
    let mut models = store.models.iter().zip(0..);
    let own = models.find(|(one, _)| one.node == node.as_str() && one.variant == *variant);
    let (_, at) = own.ok_or_else(|| format!("the new run has no model `{node}`"))?;
    (selection.chosen, selection.effective) = (Some(at), Some(at));
    Ok(())
}

/// The recipe of a model file for a new training, and what the training tells: the file does not
/// name the samples of the first data. `first` is the fingerprint of these data, when it is known,
/// `given` is the dataset of the user, and `rows` the one that the model reads.
pub(crate) fn recipe_of_file(
    campaign: &dag_ml_core::CampaignSpec,
    first: Option<&str>,
    recipe: &Value,
    given: &CheckedDataset,
    rows: &CheckedDataset,
) -> Result<(Value, Vec<String>), String> {
    let written = DslTrainingRecipe::deserialize(recipe).map_err(|e| e.to_string())?;
    if written
        .tuning
        .is_some_and(|tuning| tuning.intervals().is_some())
    {
        return Err("the rows that calibrated and scored the trials of `tuning` belong to the first data. Run the recipe on the new data with its own `calibration_data` and `score_data`, or retrain with the mode `transfer`, which keeps the parameters".into());
    }
    let first = dsl_rows::first_rows(&Value::Null, &json!(campaign.metadata), first, given);
    let (recipe, other_folds) = dsl_rows::recipe_for_rows(recipe, rows, Some(&first))?;
    let mut told = campaign.left_out_with_samples();
    told.extend(other_folds);
    Ok((recipe, told))
}

/// Write these warnings in the results of a run.
pub(crate) fn tell(run: &mut RunOutput, warnings: Vec<String>) {
    for store in &mut run.stores {
        let told = &mut Arc::make_mut(store).run.warnings;
        told.extend(warnings.iter().cloned());
    }
}

/// Prepare the rows and split of one run, before any model learns.
pub(crate) fn recipe_chart(
    folds: bool,
    item: &Request,
    pipeline: &Value,
    seed: Option<u64>,
    library: &Path,
) -> Result<crate::charts::Chart, String> {
    let options = json!({"random_state": seed});
    let written = crate::written_recipe::read(pipeline, &options)?;
    dsl_pipeline::recipe_chart(folds, item, written, library).map_err(|error| error.to_string())
}

/// What goes beside the numbers of a prediction of classes. `class_labels` holds the
/// classes in the order of the probability columns. When the model learned text classes
/// these are their names, by class number, and `labels` has the one of each of
/// `sample_ids`. With several targets, `class_labels` has one list for each of them, and
/// `labels` one list for each row. `classes` has the names of each target. `numbers` are those of
/// the classes of a model without names, the only ones when it gives no probabilities.
pub(crate) fn class_names(
    replay: &Value,
    sample_ids: &[String],
    classes: &[Vec<String>],
    numbers: Option<&Value>,
) -> Result<Map<String, Value>, String> {
    let mut names = Map::new();
    if classes.iter().all(Vec::is_empty) {
        let given = &replay["classification_probabilities"][0]["class_labels"];
        let learned = numbers.and_then(Value::as_array);
        let learned = learned.and_then(|targets| match &targets[..] {
            [only] => only.as_array(),
            _ => None,
        });
        if let Some(numbers) = given.as_array().or(learned) {
            let whole = |number: &Value| match number.as_f64() {
                Some(value) if value.fract() == 0.0 => json!(value as i64),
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
        [_] => json!(labels.concat()),
        _ => json!(labels),
    };
    names.insert("labels".into(), labels);
    names.insert("class_labels".into(), listed_classes(classes));
    Ok(names)
}

/// The names of the classes: one list, or one for each target when there are several.
pub(crate) fn listed_classes(classes: &[Vec<String>]) -> Value {
    match classes {
        [only] => json!(only),
        several => json!(several),
    }
}

/// The values that a host presents alongside the full replay, in the order of the input.
pub(crate) fn prediction_columns(answer: &mut Value) {
    let output = &answer["outputs"][0];
    let block = output
        .get("prediction")
        .unwrap_or(&output["predictions"][0]);
    let values = block["values"].as_array().into_iter().flatten();
    let raw: Value = values
        .map(|row| match row.as_array().map(Vec::as_slice) {
            Some([value]) => value.clone(),
            _ => row.clone(),
        })
        .collect();
    let mut fields = Map::new();
    fields.insert("sample_ids".into(), block["sample_ids"].clone());
    fields.insert("target_names".into(), block["target_names"].clone());
    let labels = answer.get("labels").unwrap_or(&raw).clone();
    fields.insert("raw_values".into(), raw);
    fields.insert("y_pred".into(), labels);
    for (name, path) in [
        ("class_names", "/class_labels"),
        ("y_proba", "/classification_probabilities/0/values"),
    ] {
        if let Some(value) = answer.pointer(path) {
            fields.insert(name.into(), value.clone());
        }
    }
    answer.as_object_mut().unwrap().extend(fields);
}

/// The predictions of `model` for new rows, whose targets nobody reads. A recipe with a branch by
/// metadata needs its column in `metadata`; the other columns are not read. A `dataset` holds the
/// rows with their sources and metadata; a model of several sources needs it. `predictor` names
/// who answers, see [`fold_answers`]. With `mask`, the rows are those of a host that explains the
/// model.
pub fn predict(
    model: &Trained,
    request: &Request,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    if let (Some(mask), Some(rows)) = (request.fields.get("mask"), &request.rows) {
        return pipeline_explain::predict_masks(model, mask, rows.x.clone(), library, run_id);
    }
    let dataset = request.datasets.given(&request.fields["dataset"])?;
    runtime_for_series(model, dataset, library)?;
    let rows = read_rows(model, request, "predict", &["predictor"])?;
    let identity = RowIdentity::of_new_rows(request);
    let predictor = asked_predictor(&request.fields)?;
    let mut fitted = FittedPipeline::open_for(model, predictor, library, run_id)?;
    let mut answer = fitted.answer(rows, run_id)?;
    identity.write_to(&mut answer);
    prediction_columns(&mut answer);
    answer["model_name"] = model.name().into();
    Ok(answer)
}

/// The `predictor` of a request.
pub(crate) fn asked_predictor(fields: &Value) -> Result<Option<&str>, String> {
    match &fields["predictor"] {
        Value::Null => Ok(None),
        Value::String(name) => Ok(Some(name)),
        _ => Err(
            "`predictor` is `refit`, `average`, `weighted_average` or the name of a fold".into(),
        ),
    }
}

/// Methods summarizes the series of `dataset` before a model reads them, so its runtime comes
/// first.
fn runtime_for_series(
    model: &Trained,
    dataset: Option<&CheckedDataset>,
    library: &Path,
) -> Result<(), String> {
    let source = model.config["source_id"].as_str().unwrap_or_default();
    if dataset.is_some_and(|dataset| dsl_series::has_series(dataset, source)) {
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(crate) fn invalid_rows(fields: &Value, message: &str) -> String {
    if fields.get("dataset").is_some() && fields.get("sample_ids").is_some() {
        "give the names of the rows in `data` or in `sample_ids`, not in both".into()
    } else {
        message.into()
    }
}

/// The rows that a request of `command` gives to `model`, beside its `optional` keys: a `dataset`,
/// or a matrix.
fn read_rows(
    model: &Trained,
    request: &Request,
    command: &str,
    optional: &[&str],
) -> Result<dsl_sources::NewRows, String> {
    let fields = &request.fields;
    let dataset = request.datasets.given(&fields["dataset"])?;
    let is_known = |name: &String| {
        let name = name.as_str();
        name == "dataset" && request.rows.is_none() || optional.contains(&name)
    };
    let given = dataset.is_some() || request.rows.is_some();
    let names = fields.as_object().map(Map::keys);
    if !given || names.is_none_or(|mut names| !names.all(is_known)) {
        return Err(invalid_rows(fields, &format!(
            "{command} requires model and dataset, or model and x, and then accepts sample_ids and metadata"
        )));
    }
    let template = &model.package()?.template;
    let config = match model.config["sources"].is_array() {
        true => {
            let config = Value::clone(&model.config);
            &dsl_sources::with_unread(config, &template.graph)
        }
        false => &*model.config,
    };
    let signed = template.campaign.metadata.get("raw_source_schema");
    let signed = signed.unwrap_or(&Value::Null);
    if let Some(dataset) = dataset {
        return dsl_sources::new_rows(config, signed, dataset);
    }
    let given = request.rows.as_ref().ok_or("the rows have no matrix")?;
    let (x, metadata) = (given.x.clone(), given.metadata.clone());
    let rows = dsl_sources::matrix_rows(config, signed, given.names(), x, metadata)?;
    Ok(dsl_sources::NewRows {
        numbered_rows: given.names.is_none(),
        ..rows
    })
}
