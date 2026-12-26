//! The `.n4a` of a run of a DSL recipe: written from the record of the run, read back as
//! that record, and trained again on new data.
use super::*;
use crate::n4a::{write_n4a_owned, N4aMember, N4aMemberBytes, N4aMemberInput, N4aWriteRequest};
use crate::n4a_native_package::read_native_package;
use crate::native_pipeline_contract::{validate_pipeline, DSL_PIPELINE_SCHEMA};
use crate::pipeline_workflow::run_pipeline;
use dag_ml_core::{PortablePredictorPackage, DSL_TRAINING_RECIPE_SCHEMA};
use serde::Deserialize;
use serde_json::{json, Value};

fn untrained(error: impl std::fmt::Display) -> NativeActionError {
    NativeActionError::Producer(NativePipelineProducerError::Training(error.to_string()))
}

/// The members of the archive: the outcome with its scores, the recipe, and one member for
/// each fitted state, of Methods or of a host.
fn facets(record: &Value) -> ActionResult<(TrainingOutcome, ArtifactFacetExport)> {
    if record["schema"] != DSL_PIPELINE_SCHEMA {
        return Err(unsupported(
            "only the run of a DAG-ML recipe has this archive; n4a-produce writes the one of `steps` with `candidates`",
        ));
    }
    let package: PortablePredictorPackage = validate_pipeline(record).map_err(untrained)?;
    let outcome = TrainingOutcome::deserialize(&record["training_outcome"]).map_err(untrained)?;
    let facets = build_training_artifact_facets(&outcome, &package)?;
    Ok((outcome, facets))
}

/// The archive of a run. It holds no row of the dataset beyond the predictions of the run.
pub fn recipe_archive(record: &Value, budget: N4aMemoryBudget) -> ActionResult<OwnedN4a> {
    let (outcome, facets) = facets(record)?;
    let id = format!("archive:{}", outcome.run_id);
    let archive = seal_model_facets(&[], &Value::Null, facets, &id, false, budget)?;
    with_recipe(archive, &record["config"]["pipeline"], budget)
}

/// Add the recipe as the user wrote it.
fn with_recipe(
    archive: OwnedN4a,
    recipe: &Value,
    budget: N4aMemoryBudget,
) -> ActionResult<OwnedN4a> {
    let bytes = serde_json::to_vec(recipe).map_err(untrained)?;
    let sha256 = crate::archive_codec::sha256(&bytes);
    let mut manifest = archive.manifest().clone();
    let artifact = json!({
        "id": "recipe-as-written", "kind": "attachment", "owner": "nirs4all-core",
        "content_type": {"id": DSL_TRAINING_RECIPE_SCHEMA, "version": 1},
        "identity": {"owner": "nirs4all-core", "schema": DSL_TRAINING_RECIPE_SCHEMA,
            "schema_version": 1, "fingerprint_profile": "sha256", "fingerprint": sha256},
        "storage": {"kind": "embedded", "root_member": RECIPE_MEMBER,
            "member_paths": [RECIPE_MEMBER]},
        "requirements": null,
    });
    let artifact = serde_json::from_value(artifact).map_err(untrained)?;
    manifest.artifacts.push(artifact);
    manifest.members.push(N4aMember {
        path: RECIPE_MEMBER.into(),
        byte_length: bytes.len() as u64,
        sha256,
    });
    let stored = archive
        .manifest()
        .members
        .iter()
        .map(|member| N4aMemberInput {
            path: &member.path,
            bytes: archive
                .member(&member.path)
                .expect("a member of the archive")
                .bytes,
        });
    let added = N4aMemberInput {
        path: RECIPE_MEMBER,
        bytes: &bytes,
    };
    let members = stored.chain([added]).collect();
    Ok(write_n4a_owned(
        N4aWriteRequest { manifest, members },
        budget,
    )?)
}

/// The record of the run that made this archive, without its result rows.
pub fn recipe_record<C: N4aMemberBytes>(container: &C) -> ActionResult<Value> {
    let archive = read_native_package(container, None)?;
    let package = archive.predictor_package()?;
    let campaign = &package.template.campaign;
    let recipe = StoredRecipe::of(campaign)?;
    let recipe = match recipe {
        StoredRecipe::Dsl(_) => recipe.as_written(Some(&container.member_bytes(RECIPE_MEMBER)?))?,
        StoredRecipe::Linear(_) => recipe,
    };
    let (_, source_id) = recipe.bindings(campaign)?;
    let record = recipe.record(package, archive.training_outcome()?, source_id);
    validate_pipeline(&record).map_err(untrained)?;
    Ok(record)
}

/// Run the stored recipe again: folds, selection and refit see the new rows only.
pub(super) fn retrain(
    stored: &StoredTraining,
    request: NativeRetrainRequest<'_>,
) -> ActionResult<NativeRetrained> {
    let StoredRecipe::Dsl(recipe) = &stored.recipe else {
        unreachable!("the caller has the linear recipes")
    };
    if !matches!(request.mode, RetrainMode::Full) {
        return Err(NativeActionError::Record(
            "a transfer keeps the fitted steps of a recipe with `steps` and `candidates` only; use mode full for a DAG-ML recipe".into(),
        ));
    }
    let value = decode_record(request.record, request.memory_budget)?;
    normalized_record(&value)?;
    configure_attested_methods_runtime(request.runtime.library, request.runtime.expected_sha256)?;
    let run = run_pipeline(
        &json!({"dataset": value, "pipeline": recipe}),
        &stored.source_id,
        request.runtime.library,
        request.run_id,
    )
    .map_err(untrained)?;
    let (outcome, facets) = facets(&run)?;
    let container = seal_model_facets(
        request.record,
        &value,
        facets,
        request.container_id,
        request.embed_training_record,
        request.memory_budget,
    )?;
    let container = with_recipe(container, recipe, request.memory_budget)?;
    Ok(NativeRetrained {
        container,
        source_id: stored.source_id.clone(),
        warnings: outcome.warnings.clone(),
        outcome: Some(outcome),
    })
}
