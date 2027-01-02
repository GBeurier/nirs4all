//! The `.n4a` of a model of a DSL recipe: written from its run without the samples that trained it,
//! read back as a model that predicts, and trained again on new data.
use std::collections::BTreeSet;
use std::sync::Arc;

use super::*;
use crate::methods_contracts::READ_SOURCES;
use crate::n4a::{open_owned_n4a_bytes, N4aMemberBytes};
use crate::pipeline_workflow::dsl_pipeline::{
    fit_dsl_pipeline, DslFit, CLASS_VALUES, LEARNED_TASK,
};
use crate::pipeline_workflow::dsl_repetitions::sources_before;
use crate::pipeline_workflow::dsl_rows::{recipe_for_rows, EXCLUDED_ROWS};
use crate::pipeline_workflow::dsl_unscored::OUTPUTS;
use crate::pipeline_workflow::{recipe_of_file, recipe_of_model, run, tell};
use crate::request::Request;
use crate::run_store::{RANDOM_STATE, TRANSFER_CHOICE};
use crate::trained::{Fitted, Trained};
use dag_ml_core::{
    DslExcludeStep, DslTrainingRecipe, ExecutionPlan, GraphSpec, HostRecord,
    InitialFullRefitPackage, NodeKind, SampleId, StateBytes, DSL_TRAINING_RECIPE_SCHEMA,
};
use nirs4all_io_core::dataset::{Dataset, Source};
use serde::Deserialize;
use serde_json::{json, Map, Value};

fn untrained(error: impl std::fmt::Display) -> NativeActionError {
    NativeActionError::Producer(NativePipelineProducerError::Training(error.to_string()))
}

/// What the campaign keeps in a file: what a prediction or a new training reads. The other entries
/// name the samples of the training, or are digests of their values.
const KEPT_METADATA: &[&str] = &[
    CLASS_VALUES,
    "native_pipeline_target_names",
    "raw_source_schema",
    UNNAMED_TARGETS,
    LEARNED_TASK,
    CUT_POINTS,
    CUT_TARGETS,
    RANDOM_STATE,
    TRANSFER_CHOICE,
    READ_SOURCES,
    OUTPUTS,
    PREDICTION_NAMES_METADATA,
    CLASS_LABELS_METADATA,
    TRANSFER_OF_METADATA,
];

/// The steps of a recipe.
fn steps_of(dsl: &mut Value) -> Option<&mut Vec<Value>> {
    let steps = match dsl {
        Value::Object(fields) => {
            let mut keys = ["pipeline", "steps"].into_iter();
            let key = keys.find(|key| fields.contains_key(*key))?;
            fields.get_mut(key)?
        }
        steps => steps,
    };
    steps.as_array_mut()
}

/// Whether a parameter of this step is one of these names.
fn names_one(step: &Value, names: &BTreeSet<&str>) -> bool {
    match step {
        Value::String(text) => names.contains(text.as_str()),
        Value::Number(number) => names.contains(number.to_string().as_str()),
        Value::Array(items) => items.iter().any(|item| names_one(item, names)),
        Value::Object(fields) => fields.values().any(|value| names_one(value, names)),
        _ => false,
    }
}

/// The recipe for the file of a model, and what left it with the samples that it named. `trained`
/// are those of the training.
fn recipe_for_file(
    recipe: &Value,
    plan: &ExecutionPlan,
    trained: &[SampleId],
) -> ActionResult<(DslTrainingRecipe, Vec<String>)> {
    let recipe = DslTrainingRecipe::deserialize(recipe).map_err(untrained)?;
    let (mut recipe, mut notes) = recipe.without_samples()?;
    let excluded = plan.campaign.metadata.get(EXCLUDED_ROWS);
    let excluded = excluded.and_then(Value::as_object).into_iter().flatten();
    let names = excluded.map(|(name, _)| name.as_str());
    let names = names.chain(trained.iter().map(SampleId::as_str));
    let names = names.collect::<BTreeSet<_>>();
    let in_graph = |step: &DslExcludeStep| {
        let mut nodes = plan.graph_plan.graph.nodes.iter();
        let reference = step
            .filters
            .first()
            .map(|(reference, _)| reference.as_str());
        nodes.any(|node| node.operator.as_ref().and_then(Value::as_str) == reference)
    };
    // A step of the graph filters inside each fold, and the fitted model has it.
    let steps = recipe.host_needs()?.excludes.into_iter();
    let steps = steps.filter(|step| names_one(&step.step, &names) && !in_graph(step));
    let steps = steps.map(|step| step.step).collect::<Vec<_>>();
    if !steps.is_empty() {
        let mut dsl = json!(recipe.dsl);
        for step in steps_of(&mut dsl).into_iter().flatten() {
            if steps.contains(step) {
                // An empty step keeps the place of the others.
                *step = Value::Null;
            }
        }
        recipe.dsl = serde_json::from_value(dsl).map_err(untrained)?;
        notes.push("an `exclude` of the recipe names samples of the first data, and the file of the model does not have it: take these samples out of the dataset before a new training, if it has them".into());
    }
    Ok((recipe, notes))
}

/// The archive of a fit without folds.
pub(crate) fn unscored_archive(
    package: &InitialFullRefitPackage,
    recipe: &Value,
    id: &str,
) -> ActionResult<OwnedN4a> {
    let plan = &package.effective_plan;
    let (recipe, notes) = recipe_for_file(recipe, plan, &package.training_sample_ids)?;
    let package = package.without_samples(HostRecord {
        metadata_keys: KEPT_METADATA,
        recipe: Some((&recipe, &notes)),
    })?;
    compose(
        build_initial_refit_artifact_facets(&package)?,
        id,
        N4aMemoryBudget::host_allocator(),
        vec![recipe_member(&recipe)?],
    )
}

/// The archive of the model of a run: its recipe, its fitted states, its outputs and its scores. It
/// names no sample of the training and has none of their values.
pub fn recipe_archive(model: &Trained, budget: N4aMemoryBudget) -> ActionResult<OwnedN4a> {
    if let Some(Fitted::File(file)) = &model.fitted {
        return Ok(open_owned_n4a_bytes(file.to_vec().into(), budget)?);
    }
    let package = model.package().map_err(untrained)?;
    let plan = &package.effective_plan;
    let trained = plan.fold_set.as_ref();
    let trained = trained.map_or(&[][..], |folds| &folds.sample_ids);
    let (recipe, notes) = recipe_for_file(&model.config["pipeline"], plan, trained)?;
    let package = package.without_samples(HostRecord {
        metadata_keys: KEPT_METADATA,
        recipe: Some((&recipe, &notes)),
    })?;
    compose(
        build_model_artifact_facets(&package)?,
        &format!("archive:{}", run_of(&package)),
        budget,
        vec![recipe_member(&recipe)?],
    )
}

/// The recipe as the user wrote it, beside the signed one.
fn recipe_member(
    recipe: &DslTrainingRecipe,
) -> ActionResult<(N4aArtifact, &'static str, StateBytes)> {
    let bytes = serde_json::to_vec(recipe).map_err(untrained)?;
    let bytes = StateBytes::from(bytes);
    let schema = DSL_TRAINING_RECIPE_SCHEMA;
    let paths = vec![RECIPE_MEMBER.into()];
    let artifact = attachment("recipe-as-written", schema, paths, bytes.sha256());
    Ok((artifact, RECIPE_MEMBER, bytes))
}

/// Members that Core owns. The first one is the root.
pub(crate) fn attachment(id: &str, schema: &str, paths: Vec<String>, sha256: &str) -> N4aArtifact {
    N4aArtifact {
        id: id.into(),
        kind: ArtifactKind::Attachment,
        owner: "nirs4all-core".into(),
        content_type: ContentType {
            id: schema.into(),
            version: 1,
        },
        identity: crate::n4a::OwnerIdentity {
            owner: "nirs4all-core".into(),
            schema: schema.into(),
            schema_version: 1,
            fingerprint_profile: "sha256".into(),
            fingerprint: sha256.into(),
        },
        storage: N4aStorage::Embedded {
            root_member: paths[0].clone(),
            member_paths: paths,
        },
        requirements: None,
    }
}

/// The model of this archive, for the functions that predict, explain and train with the model of a
/// run.
pub fn recipe_record<C: N4aMemberBytes>(container: &C) -> ActionResult<Trained> {
    let stored = read_stored_training(container, container.metadata().memory_budget())?;
    let campaign = &stored.fit.scored()?.template.campaign;
    let (_, source_id) = stored.recipe.bindings(campaign)?;
    let config = Arc::new(stored.recipe.config(campaign, source_id));
    let StoredFit::Scored(package) = stored.fit else {
        unreachable!("a fit without folds is refused above")
    };
    Ok(Trained {
        config,
        outcome: None,
        fitted: Some(Fitted::Package(Arc::new(*package))),
        dataset_id: None,
    })
}

/// The pipeline of the winner, with its model or `new_model`.
fn winning_recipe(
    stored: &StoredTraining,
    new_model: Option<&Value>,
) -> Result<DslTrainingRecipe, String> {
    let recipe = recipe_of_model(&stored.recipe.0, stored.fit.plan(), None)?;
    let mut recipe = DslTrainingRecipe::deserialize(&recipe).map_err(|e| e.to_string())?;
    let mut dsl = serde_json::to_value(&recipe.dsl).map_err(|e| e.to_string())?;
    if let Some(model) = new_model {
        // An operator alone is the model, as at the end of a recipe.
        let model = match model {
            Value::Object(step) if step.contains_key("model") => model.clone(),
            Value::Object(step) if step.contains_key("class") => json!({"model": model}),
            Value::String(_) => json!({"model": model}),
            _ => return Err(NEW_MODEL.into()),
        };
        let last = steps_of(&mut dsl).and_then(|steps| steps.last_mut());
        // A trained recipe ends in its model, which can be an operator without the key `model`.
        let is_model = |step: &Value| {
            step.is_string() || ["model", "class"].iter().any(|key| step.get(key).is_some())
        };
        let last = last.filter(|step| is_model(step));
        *last.ok_or("new_model replaces the model at the end of the recipe, and this recipe ends with another step")? = model;
    }
    recipe.dsl = serde_json::from_value(dsl).map_err(|e| e.to_string())?;
    Ok(recipe)
}

/// The states of the stored winner for the nodes of `graph`, which is its pipeline alone:
/// the transformers and the steps on the target. The filters and the augmenters learn from
/// the new rows.
fn kept_states(stored: &StoredTraining, graph: &GraphSpec) -> Result<UnscoredRetrain, String> {
    let models = |graph: &GraphSpec| {
        let nodes = graph.nodes.iter();
        nodes.filter(|n| n.kind == NodeKind::Model).count()
    };
    if models(graph) > 1 {
        if models(&stored.fit.plan().graph_plan.graph) == 1 {
            return Err(NEW_MODEL.into());
        }
        return Err("a transfer fits one model, and this recipe has several that learn from each other or share the rows: use mode full".into());
    }
    let nodes = &stored.fit.plan().graph_plan.graph.nodes;
    let mut kept = crate::methods::KeptStates::new();
    for (record, state) in stored.fit.states() {
        let at = nodes.iter().position(|node| node.id == record.node_id);
        let pair = at.and_then(|at| Some((&nodes[at], graph.nodes.get(at)?)));
        let pair = pair.filter(|_| nodes.len() == graph.nodes.len());
        let Some((old, new)) = pair.filter(|(old, new)| old.kind == new.kind) else {
            return Err(format!(
                "the step of `{}` is not in the recipe",
                record.node_id
            ));
        };
        let on_target = crate::methods::target_state_index(&record.artifact);
        match (&old.kind, on_target) {
            // The parameters of the graph, or those that the training chose.
            (NodeKind::Transform, _)
                if old.operator != new.operator
                    || ![&old.params, &stored.fit.plan().node_plans[&old.id].params]
                        .contains(&&new.params) =>
            {
                return Err(format!("the step `{}` differs from the stored one", new.id));
            }
            (NodeKind::Transform, _) => kept.entry(new.id.clone()).or_default().push(state.clone()),
            (_, Some(step)) => {
                let states = kept.entry(new.id.clone()).or_default();
                let none = StateBytes::from(Vec::new());
                states.resize(states.len().max(step + 1), none);
                states[step] = state.clone();
            }
            _ => {}
        }
    }
    Ok(UnscoredRetrain {
        transfer_of: Some(stored.fit.fingerprint().to_owned()),
        kept,
    })
}

/// The new rows with the sources of the model, by name and in its order.
fn trained_sources(
    stored: &StoredTraining,
    given: &CheckedDataset,
) -> Result<CheckedDataset, String> {
    let config = stored.config();
    let Some(trained) = config["sources"].as_array() else {
        return Ok(given.clone());
    };
    let wanted = match sources_before(&config) {
        Some(names) => names,
        None if config["repetitions"].is_null() => {
            let names = trained.iter().filter_map(|one| one["name"].as_str());
            names.map(str::to_owned).collect()
        }
        None if !stored.source_id.is_empty() || given.sources.len() == 1 => {
            return Ok(given.clone());
        }
        None => {
            return Err(format!(
                "the model reads the repetitions of 1 source, and the dataset has {}: give the same source",
                given.sources.len()
            ));
        }
    };
    let as_trained = |sources: &[Source]| {
        let names = sources.iter().map(|source| &*source.name);
        names.eq(wanted.iter().map(String::as_str))
    };
    if as_trained(&given.sources) {
        return Ok(given.clone());
    }
    let kept = |sources: &[Source]| {
        let kept = wanted.iter().map(|name| {
            let source = sources.iter().find(|source| *source.name == **name);
            source.cloned().ok_or_else(|| {
                format!(
                    "the model reads the source {name:?}, and the dataset has none with this name"
                )
            })
        });
        kept.collect::<Result<Vec<_>, _>>()
    };
    let same = |sources: &[Source]| {
        let names = |sources: &[Source]| Vec::from_iter(sources.iter().map(|one| one.name.clone()));
        names(sources) == names(&given.sources)
    };
    let mut rows = Dataset::clone(given);
    // The rows apart have the same sources, or those of another instrument.
    for domain in rows.domains.values_mut() {
        if same(&domain.sources) {
            domain.sources = kept(&domain.sources)?;
        }
    }
    rows.sources = kept(&given.sources)?;
    given.changed(rows)
}

/// Fit the pipeline of the winner once on every new row, without folds and scores. `rows`
/// have the sources of the model.
fn refit(
    stored: &StoredTraining,
    rows: &CheckedDataset,
    request: &NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let new_model = match &request.mode {
        RetrainMode::Transfer { new_model } => new_model.as_ref(),
        RetrainMode::Full | RetrainMode::Model => None,
    };
    let recipe = winning_recipe(stored, new_model).map_err(NativeActionError::Record)?;
    let recipe = seeded(&json!(recipe), request.random_state).map_err(untrained)?;
    let (recipe, _) = recipe_for_rows(&recipe, rows, None).map_err(untrained)?;
    let transfer = matches!(request.mode, RetrainMode::Transfer { .. });
    let keep = |graph: &GraphSpec| match transfer {
        true => kept_states(stored, graph),
        false => Ok(UnscoredRetrain::default()),
    };
    let mut fields = Map::from_iter([("pipeline".to_owned(), recipe)]);
    if let Some(names) = stored.fit.plan().campaign.metadata.get(OUTPUTS) {
        fields.insert("prediction_names".into(), names.clone());
    }
    let fit = fit_dsl_pipeline(
        &Request::on(fields, rows),
        &stored.source_id,
        request.runtime.library,
        request.run_id,
        Some(&keep),
    );
    let DslFit::Unscored(package, recipe, mut warnings) = fit.map_err(untrained)? else {
        unreachable!("a fit without folds has no score")
    };
    warnings.extend(stored.fit.plan().campaign.left_out_with_samples());
    let recipe = serde_json::to_value(recipe).map_err(untrained)?;
    Ok(NativeRetrained {
        container: Some(unscored_archive(&package, &recipe, request.container_id)?),
        source_id: stored.source_id.clone(),
        run: None,
        warnings,
    })
}

/// The recipe with another seed.
fn seeded(recipe: &Value, seed: Option<u64>) -> Result<Value, String> {
    match seed {
        Some(seed) => {
            let given = json!({"random_state": seed});
            Ok(crate::written_recipe::read(recipe, &given)?.record)
        }
        None => Ok(recipe.clone()),
    }
}

/// Full: run the stored recipe again, so folds, selection and refit see the new rows only.
/// Model: run the recipe of this model alone in the same way.
/// A transfer, or a model without folds, gives one fit of the winner.
pub(super) fn retrain(
    stored: &StoredTraining,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let recipe = &stored.recipe.0;
    let given = request.record;
    let rows = trained_sources(stored, given).map_err(NativeActionError::Record)?;
    let graph = &stored.fit.plan().graph_plan.graph;
    crate::n4a_owner_native::keep_trained(graph, &stored.fit.states());
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    if !matches!(
        (&stored.fit, &request.mode),
        (StoredFit::Scored(_), RetrainMode::Full | RetrainMode::Model)
    ) {
        return refit(stored, &rows, &request);
    }
    let base = stored.inner_output.as_ref();
    let alone = matches!(request.mode, RetrainMode::Model);
    // A seed can draw the variants, so the one of the first training finds the model.
    let recipe = match alone {
        true => recipe_of_model(recipe, stored.fit.plan(), base).map_err(untrained)?,
        false => recipe.clone(),
    };
    let recipe = seeded(&recipe, request.random_state).map_err(untrained)?;
    let campaign = &stored.fit.plan().campaign;
    let (recipe, told) =
        recipe_of_file(campaign, None, &recipe, given, &rows).map_err(untrained)?;
    let fields = Map::from_iter([("pipeline".to_owned(), recipe)]);
    let mut run = run(
        &Request::on(fields, &rows),
        &stored.source_id,
        request.runtime.library,
        request.run_id,
    )
    .map_err(untrained)?;
    tell(&mut run, told);
    if let Some(node) = base.filter(|_| !alone) {
        let model = &mut run.runs[0].models[0];
        *model = model.with_output(node).map_err(untrained)?;
    }
    let warnings = run.stores.iter().flat_map(|store| &store.run.warnings);
    Ok(NativeRetrained {
        container: None,
        source_id: stored.source_id.clone(),
        warnings: warnings.cloned().collect(),
        run: Some(run),
    })
}
