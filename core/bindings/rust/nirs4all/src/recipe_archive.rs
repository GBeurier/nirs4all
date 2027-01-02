//! The `.n4a` of a run of a DSL recipe: written from the record of the run, read back as
//! that record, and trained again on new data.
use std::borrow::Cow;

use super::*;
use crate::n4a::N4aMemberBytes;
use crate::native_pipeline_contract::{validate_parts, validate_run, DSL_PIPELINE_SCHEMA};
use crate::pipeline_workflow::dsl_pipeline::{fit_dsl_pipeline, DslFit};
use crate::pipeline_workflow::dsl_repetitions::sources_before;
use crate::pipeline_workflow::dsl_rows::{first_rows, recipe_for_rows};
use crate::pipeline_workflow::run;
use dag_ml_core::{DslTrainingRecipe, GraphSpec, NodeKind, StateBytes, DSL_TRAINING_RECIPE_SCHEMA};
use nirs4all_io_core::source_scans::joined_record;
use serde::{Deserialize, Serializer};
use serde_json::{json, Value};

fn untrained(error: impl std::fmt::Display) -> NativeActionError {
    NativeActionError::Producer(NativePipelineProducerError::Training(error.to_string()))
}

/// The signed parts of a record supplied by the caller.
pub(crate) fn proofs(
    record: &Value,
) -> ActionResult<(ValidatedOwnerArtifact, ValidatedOwnerArtifact)> {
    if record["schema"] != DSL_PIPELINE_SCHEMA {
        return Err(unsupported("only a run has this archive"));
    }
    crate::native_pipeline_contract::validate_envelope(record).map_err(untrained)?;
    let states = crate::run_states::read(record).map_err(untrained)?;
    let (result, model) =
        training_proofs_from_record(&record["training_outcome"], &record["package"], &states)
            .map_err(untrained)?;
    validate_parts(
        record,
        result.training_outcome().unwrap(),
        model.predictor_package().unwrap(),
    )
    .map_err(untrained)?;
    Ok((result, model))
}

/// The archive of a fit without folds.
pub(crate) fn unscored_archive(
    package: &dag_ml_core::InitialFullRefitPackage,
    recipe: &Value,
    id: &str,
) -> ActionResult<OwnedN4a> {
    compose(
        build_initial_refit_artifact_facets(package)?,
        id,
        N4aMemoryBudget::host_allocator(),
        attachments(recipe, None)?,
    )
}

/// The archive of a run. It holds no row of the dataset beyond the predictions of the run.
pub fn recipe_archive(record: &Value, budget: N4aMemoryBudget) -> ActionResult<OwnedN4a> {
    let unscored = crate::pipeline_workflow::dsl_unscored::archive_of(record);
    if let Some(bytes) = unscored.map_err(untrained)? {
        return Ok(crate::n4a::open_owned_n4a_bytes(bytes.into(), budget)?);
    }
    archive_from_proofs(record, proofs(record)?, budget)
}

pub(crate) fn archive_from_proofs(
    record: &Value,
    (outcome, package): (ValidatedOwnerArtifact, ValidatedOwnerArtifact),
    budget: N4aMemoryBudget,
) -> ActionResult<OwnedN4a> {
    let id = format!("archive:{}", outcome.training_outcome().unwrap().run_id);
    let facets = build_training_proofs(outcome, package)?;
    compose(
        facets,
        &id,
        budget,
        attachments(&record["config"]["pipeline"], record.get("other_refits"))?,
    )
}

const REFITS_MEMBER: &str = "other_refits.json";

/// Keep the recipe and any other final models beside the selected model.
fn attachments(
    recipe: &Value,
    others: Option<&Value>,
) -> ActionResult<Vec<(N4aArtifact, &'static str, StateBytes)>> {
    let mut attachments = vec![(
        "recipe-as-written",
        DSL_TRAINING_RECIPE_SCHEMA,
        RECIPE_MEMBER,
        serde_json::to_vec(recipe).map_err(untrained)?,
    )];
    if let Some(others) = others {
        let Some(models) = others.as_array() else {
            return Err(untrained(Vec::<Value>::deserialize(others).unwrap_err()));
        };
        let mut bytes = vec![b'['];
        for (i, model) in models.iter().enumerate() {
            if i != 0 {
                bytes.push(b',');
            }
            // Only the states need to change form. Borrow both large signed fields.
            let mut fields = json!({"states": model["states"]});
            if let Some(nested) = model.get("other_refits") {
                fields["other_refits"] = nested.clone();
            }
            let fields = crate::run_states::complete(fields).map_err(untrained)?;
            let record = model.as_object().unwrap().iter();
            serde_json::Serializer::new(&mut bytes)
                .collect_map(record.map(|(k, v)| (k, fields.get(k).unwrap_or(v))))
                .map_err(untrained)?;
        }
        bytes.push(b']');
        attachments.push((
            "other-refits",
            "nirs4all.other-refits.v1",
            REFITS_MEMBER,
            bytes,
        ));
    }
    attachments
        .into_iter()
        .map(|(id, schema, path, bytes)| {
            let bytes = StateBytes::from(bytes);
            let sha256 = bytes.sha256();
            let artifact = json!({
                "id": id, "kind": "attachment", "owner": "nirs4all-core",
                "content_type": {"id": schema, "version": 1},
                "identity": {"owner": "nirs4all-core", "schema": schema,
                    "schema_version": 1, "fingerprint_profile": "sha256", "fingerprint": sha256},
                "storage": {"kind": "embedded", "root_member": path, "member_paths": [path]},
                "requirements": null,
            });
            Ok((
                serde_json::from_value(artifact).map_err(untrained)?,
                path,
                bytes,
            ))
        })
        .collect()
}

/// The record of the run that made this archive, without its result rows.
pub fn recipe_record<C: N4aMemberBytes>(container: &C) -> ActionResult<Value> {
    let stored = read_stored_training(container, container.metadata().memory_budget())?;
    let (outcome, package) = stored.fit.scored()?;
    let (_, source_id) = stored.recipe.bindings(&package.template.campaign)?;
    let mut record = stored.recipe.record(package, outcome, source_id);
    validate_parts(&record, outcome, package).map_err(untrained)?;
    if container.metadata().member_digest(REFITS_MEMBER).is_some() {
        let models: Vec<Value> =
            serde_json::from_slice(&container.member_bytes(REFITS_MEMBER)?).map_err(untrained)?;
        // A pipeline whose refit failed has its cross-validation only.
        for model in models.iter().filter(|model| !model["package"].is_null()) {
            validate_run(model).map_err(untrained)?;
        }
        record["other_refits"] = Value::Array(models);
    }
    Ok(record)
}

/// The pipeline of the winner, with its model or `new_model`.
fn winning_recipe(
    stored: &StoredTraining,
    recipe: &Value,
    new_model: Option<&Value>,
) -> Result<DslTrainingRecipe, String> {
    let recipe = DslTrainingRecipe::deserialize(recipe).map_err(|e| e.to_string())?;
    let trained = &stored.fit.plan().graph_plan.graph;
    let trained = DslTrainingRecipe::trained_pipeline(trained);
    let recipe = trained.and_then(|index| recipe.pipeline(index));
    let mut recipe = recipe.map_err(|e| e.to_string())?;
    let mut dsl = serde_json::to_value(&recipe.dsl).map_err(|e| e.to_string())?;
    if let Some(model) = new_model {
        // An operator alone is the model, as at the end of a recipe.
        let model = match model {
            Value::Object(step) if step.contains_key("model") => model.clone(),
            Value::Object(step) if step.contains_key("class") => json!({"model": model}),
            Value::String(_) => json!({"model": model}),
            _ => return Err(NEW_MODEL.into()),
        };
        let steps = match &mut dsl {
            Value::Object(fields) => ["pipeline", "steps"]
                .into_iter()
                .find_map(|key| fields.get(key).map(|_| key))
                .and_then(|key| fields.get_mut(key)),
            steps => Some(steps),
        };
        let last = steps.and_then(|steps| steps.as_array_mut()?.last_mut());
        // A trained recipe ends in its model, which can be an operator without the key `model`.
        let is_model = |step: &Value| {
            step.is_string() || ["model", "class"].iter().any(|key| step.get(key).is_some())
        };
        let last = last.filter(|step| is_model(step));
        *last.ok_or("new_model replaces the model at the end of the recipe, and this recipe ends with another step")? = model;
        recipe.tuning = None;
    } else if recipe.host_needs().map_err(|e| e.to_string())?.searches {
        return Err("a transfer fits a model with fixed parameters, and this recipe searches them: give new_model with the parameters to use, or use mode full to search again".into());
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
            (NodeKind::Transform, _)
                if (&old.operator, &old.params) != (&new.operator, &new.params) =>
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
fn trained_sources<'a>(
    stored: &StoredTraining,
    value: &'a Value,
) -> Result<Cow<'a, Value>, String> {
    let config = stored.config();
    let Some(trained) = config["sources"].as_array() else {
        return Ok(Cow::Borrowed(value));
    };
    let given = value["dataset"]["sources"].as_array();
    let given = given.ok_or("the dataset has no source")?;
    let names = |sources: &[Value]| Vec::from_iter(sources.iter().map(|s| s["name"].clone()));
    let wanted = match sources_before(&config) {
        Some(names) => names.into_iter().map(Value::from).collect(),
        None if config["repetitions"].is_null() => names(trained),
        None if !stored.source_id.is_empty() || given.len() == 1 => {
            return Ok(Cow::Borrowed(value));
        }
        None => {
            return Err(format!(
                "the model reads the repetitions of 1 source, and the dataset has {}: give the same source",
                given.len()
            ));
        }
    };
    if names(given) == wanted {
        return Ok(Cow::Borrowed(value));
    }
    let kept = wanted.into_iter().map(|name| {
        let source = given.iter().find(|source| source["name"] == name);
        source.cloned().ok_or_else(|| {
            format!("the model reads the source {name}, and the dataset has none with this name")
        })
    });
    let kept = kept.collect::<Result<Vec<_>, _>>()?;
    let mut value = value.clone();
    value["dataset"]["sources"] = json!(kept);
    Ok(Cow::Owned(value))
}

/// Fit the pipeline of the winner once on every new row, without folds and scores. `rows`
/// have the sources of the model.
fn refit(
    stored: &StoredTraining,
    recipe: &Value,
    rows: &Value,
    request: &NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let new_model = match &request.mode {
        RetrainMode::Transfer { new_model } => new_model.as_ref(),
        RetrainMode::Full => None,
    };
    let recipe = winning_recipe(stored, recipe, new_model).map_err(NativeActionError::Record)?;
    let (recipe, _) = recipe_for_rows(&json!(recipe), rows, None).map_err(untrained)?;
    let transfer = matches!(request.mode, RetrainMode::Transfer { .. });
    let keep = |graph: &GraphSpec| match transfer {
        true => kept_states(stored, graph),
        false => Ok(UnscoredRetrain::default()),
    };
    let mut record = json!({"dataset": rows, "pipeline": recipe});
    let outputs = crate::pipeline_workflow::dsl_unscored::OUTPUTS;
    if let Some(names) = stored.fit.plan().campaign.metadata.get(outputs) {
        record["prediction_names"] = names.clone();
    }
    let fit = fit_dsl_pipeline(
        &record,
        &stored.source_id,
        request.runtime.library,
        request.run_id,
        Some(&keep),
    );
    let DslFit::Unscored(package, recipe, warnings) = fit.map_err(untrained)? else {
        unreachable!("a fit without folds has no score")
    };
    let recipe = serde_json::to_value(recipe).map_err(untrained)?;
    Ok(NativeRetrained {
        container: unscored_archive(&package, &recipe, request.container_id)?,
        source_id: stored.source_id.clone(),
        outcome: None,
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
/// A transfer, or a model without folds, gives one fit of the winner.
pub(super) fn retrain(
    stored: &StoredTraining,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let recipe = &stored.recipe.0;
    let value = decode_record(request.record, request.memory_budget)?;
    normalized_record(&value)?;
    let rows = trained_sources(stored, &value).map_err(NativeActionError::Record)?;
    let graph = &stored.fit.plan().graph_plan.graph;
    crate::n4a_owner_native::keep_trained(graph, &stored.fit.states());
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    if !matches!(
        (&stored.fit, &request.mode),
        (StoredFit::Scored { .. }, RetrainMode::Full)
    ) {
        let recipe = seeded(recipe, request.random_state).map_err(untrained)?;
        return refit(stored, &recipe, &rows, &request);
    }
    let recipe = &seeded(recipe, request.random_state).map_err(untrained)?;
    let written = DslTrainingRecipe::deserialize(recipe).map_err(untrained)?;
    let tuning = written.tuning.as_ref();
    if tuning.is_some_and(|tuning| tuning.intervals().is_some()) {
        let detail = "the rows that calibrated and scored the trials of `tuning` belong to the first data. Run the recipe on the new data with its own `calibration_data` and `score_data`, or retrain with the mode `transfer`, which keeps the parameters";
        return Err(untrained(detail));
    }
    let (written, scored) = written.for_other_rows();
    let recipe = match scored {
        0 => recipe.clone(),
        _ => json!(written),
    };
    let plan = stored.fit.plan();
    let known = json!(plan.campaign.metadata);
    let first = first_rows(&json!(plan.fold_set), &known, &value);
    let joined = joined_record(&rows).map_err(untrained)?;
    let read = joined.as_ref().map_or(&*rows, |(rows, _)| rows);
    let (recipe, other_folds) = recipe_for_rows(&recipe, read, Some(&first)).map_err(untrained)?;
    let recipe = &recipe;
    let run = run(
        &json!({"dataset": rows, "pipeline": recipe}),
        &stored.source_id,
        request.runtime.library,
        request.run_id,
    )
    .map_err(untrained)?;
    let run = match &stored.inner_output {
        Some(node) => crate::read_run::with_output(&run, node.as_str()).map_err(untrained)?,
        None => run,
    };
    let (outcome, package) = validate_run(&run).map_err(untrained)?;
    let facets = build_training_artifact_facets(&outcome, &package)?;
    let container = compose(
        facets,
        request.container_id,
        request.memory_budget,
        attachments(recipe, run.get("other_refits"))?,
    )?;
    let mut warnings = outcome.warnings.clone();
    warnings.extend(other_folds);
    if scored > 0 {
        warnings.push(format!("the {scored} rows that scored the trials belong to the first data: the search scores on folds of the new rows"));
    }
    Ok(NativeRetrained {
        container,
        source_id: stored.source_id.clone(),
        warnings,
        outcome: Some(outcome),
    })
}
