//! The named recipes of a workspace. A recipe keeps the text that its author wrote, so the
//! same recipe runs in every language.
#[cfg(test)]
#[path = "recipes_tests.rs"]
mod tests;

use super::{
    catalog_layout, experiment, identifier, insert_entry, is_experiment, lookup, lookup_optional,
    publication, Result,
};
use crate::multimodal_workflow::SourcePolicy;
use crate::native_pipeline_contract::NativePipelineRecipe;
use dag_ml_core::{DslTrainingRecipe, DSL_TRAINING_RECIPE_SCHEMA};
use rusqlite::{params, Connection, Transaction};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

const KIND: &str = "recipe";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Save {
    recipe_id: String,
    /// The recipe. Without it, the one of `from_run`.
    pipeline: Option<Value>,
    /// The sources of a multimodal run, which `append` compares with this recipe.
    source_policies: Option<Vec<SourcePolicy>>,
    from_run: Option<String>,
    category: Option<String>,
    description: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    /// Take the place of the recipe that has this name.
    #[serde(default)]
    replace: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Find {
    category: Option<String>,
    /// A recipe with one of these tags.
    #[serde(default)]
    tags: Vec<String>,
    /// A part of the name, the description, the category or a tag, in any case.
    text: Option<String>,
}

fn unknown(recipe_id: &str) -> String {
    format!("unknown_entry: the workspace has no recipe `{recipe_id}`")
}

/// The recipe in the form that every language runs. A list of steps, or a mapping with the
/// list `pipeline`, gets its schema.
fn checked(pipeline: Value) -> Result<Value> {
    let refused = |error: &dyn std::fmt::Display| format!("invalid_recipe: {error}");
    let pipeline = match pipeline {
        dsl if dsl.is_array() || (dsl["schema"].is_null() && dsl["pipeline"].is_array()) => {
            json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": dsl})
        }
        pipeline => pipeline,
    };
    if pipeline["schema"] == DSL_TRAINING_RECIPE_SCHEMA {
        DslTrainingRecipe::deserialize(&pipeline).map_err(|error| refused(&error))?;
        return Ok(pipeline);
    }
    if pipeline.get("schema").is_none() && pipeline.get("steps").is_some() {
        NativePipelineRecipe::deserialize(&pipeline).map_err(|error| refused(&error))?;
        return Ok(pipeline);
    }
    Err(refused(&"write a list of steps, or a mapping with the list `pipeline`").into())
}

/// The recipe that a stored run executed.
fn recipe_of_run(db: &Connection, root: &Path, run_id: &str) -> Result<Value> {
    let entry = lookup(db, run_id, "run")
        .map_err(|_| format!("unknown_entry: the workspace has no run `{run_id}`"))?;
    let mut recipe = Value::Null;
    if is_experiment(&entry)? {
        let mut results = experiment::native_results(root, &entry)?;
        recipe = results.manifest["run"]["recipe"].take();
    }
    if recipe.is_null() {
        return Err(format!("missing_recipe: the run `{run_id}` was saved without one").into());
    }
    Ok(recipe)
}

impl Save {
    pub(super) fn publish(
        self,
        db: &mut Connection,
        root: &Path,
        expected: Option<i64>,
    ) -> Result<(i64, Value)> {
        identifier(&self.recipe_id)?;
        let pipeline = match (self.pipeline, &self.from_run) {
            (Some(pipeline), _) => pipeline,
            (None, Some(run_id)) => recipe_of_run(db, root, run_id)?,
            (None, None) => {
                return Err("give the recipe as `pipeline`, or a run as `from_run`".into())
            }
        };
        let mut entry = json!({"recipe_id": self.recipe_id});
        if let Some(policies) = self.source_policies {
            entry["pipeline"] = json!(NativePipelineRecipe::deserialize(pipeline)?);
            entry["source_policies"] = json!(policies);
        } else {
            entry["pipeline"] = checked(pipeline)?;
        }
        let texts = [
            ("from_run", self.from_run),
            ("category", self.category),
            ("description", self.description),
        ];
        for (name, text) in texts {
            if let Some(text) = text {
                entry[name] = text.into();
            }
        }
        if !self.tags.is_empty() {
            entry["tags"] = json!(self.tags);
        }
        let (tx, next) = publication(db, root, expected)?;
        if let Some(stored) = lookup_optional(&tx, &self.recipe_id, KIND)? {
            if stored != entry {
                if !self.replace {
                    let id = self.recipe_id;
                    return Err(format!(
                        "identity_conflict: the workspace has another recipe `{id}`. Choose \
                         another name, or set `replace`"
                    )
                    .into());
                }
                retire(&tx, &self.recipe_id, next)?;
            }
        }
        let revision = insert_entry(&tx, next, &self.recipe_id, KIND, entry.clone())?;
        tx.commit()?;
        Ok((revision, entry))
    }
}

/// Free the name of a recipe. Its row leaves a mark, which keeps the revision counting up.
fn retire(tx: &Transaction<'_>, recipe_id: &str, revision: i64) -> Result<()> {
    if catalog_layout(tx)? == 1 {
        return Err("recipe_removal_requires_joint_publication_layout".into());
    }
    let user =
        "SELECT id FROM entries WHERE kind='run' AND json_extract(metadata,'$.recipe_id')=?1";
    if let Some(run) = tx.prepare(user)?.query([recipe_id])?.next()? {
        let run: String = run.get(0)?;
        return Err(
            format!("recipe_in_use: the run `{run}` names the recipe `{recipe_id}`").into(),
        );
    }
    tx.execute(
        "UPDATE entries SET revision=?1, id=?2, kind='removed_recipe', metadata=?3 WHERE id=?4",
        params![
            revision,
            format!("recipe/{recipe_id}/{revision}"),
            json!({"recipe_id": recipe_id, "removed_revision": revision}).to_string(),
            recipe_id
        ],
    )?;
    Ok(())
}

pub(super) fn remove(
    db: &mut Connection,
    root: &Path,
    recipe_id: &str,
    expected: Option<i64>,
) -> Result<i64> {
    let (tx, next) = publication(db, root, expected)?;
    lookup_optional(&tx, recipe_id, KIND)?.ok_or_else(|| unknown(recipe_id))?;
    retire(&tx, recipe_id, next)?;
    tx.commit()?;
    Ok(next)
}

pub(super) fn read(db: &Connection, recipe_id: &str) -> Result<Value> {
    Ok(lookup_optional(db, recipe_id, KIND)?.ok_or_else(|| unknown(recipe_id))?)
}

impl Find {
    /// What names and describes each recipe, without the recipe.
    pub(super) fn read(&self, db: &Connection) -> Result<Value> {
        let mut found = super::list(db)?.recipes;
        found.retain(|recipe| self.accepts(recipe));
        for recipe in &mut found {
            let fields = recipe.as_object_mut().ok_or("invalid_reference")?;
            fields.retain(|name, _| name != "pipeline" && name != "source_policies");
        }
        Ok(found.into())
    }

    fn accepts(&self, recipe: &Value) -> bool {
        let tags = || recipe["tags"].as_array().into_iter().flatten();
        let category = self.category.as_ref();
        let texts = ["recipe_id", "category", "description"].map(|name| &recipe[name]);
        let mut texts = texts.into_iter().chain(tags()).filter_map(Value::as_str);
        category.is_none_or(|category| recipe["category"] == **category)
            && (self.tags.is_empty() || tags().any(|tag| self.tags.iter().any(|own| tag == own)))
            && self.text.as_ref().is_none_or(|text| {
                let text = text.to_lowercase();
                texts.any(|own| own.to_lowercase().contains(&text))
            })
    }
}
