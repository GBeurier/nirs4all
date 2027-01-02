//! The commands that change a workspace or copy something out of it, and the named recipes.
use super::*;

fn absolute(values: &Values, key: &str) -> Result<Value> {
    Ok(json!(std::path::absolute(required(values, key)?)?))
}

impl Workspace<'_> {
    pub(super) fn change(&self, command: &str, values: &Values) -> Result<Value> {
        let id = |key: &str| text_option(values, key);
        let operation = match command {
            "workspace-recipes" => json!({
                "name": "find_recipes", "category": text(values, "category")?,
                "tags": text(values, "tag")?.into_iter().collect::<Vec<_>>(),
                "text": text(values, "text")?,
            }),
            "workspace-recipe" => json!({"name": "read_recipe", "recipe_id": id("recipe-id")?}),
            "workspace-recipe-save" => save_recipe(values)?,
            "workspace-recipe-remove" => {
                json!({"name": "remove_recipe", "recipe_id": id("recipe-id")?})
            }
            "workspace-export-model" => json!({
                "name": "export_model", "run": id("run-id")?, "model": text(values, "model")?,
                "destination": absolute(values, "destination")?,
            }),
            "workspace-import" => {
                json!({"name": "add", "results": absolute(values, "input")?,
                    "project": text(values, "project")?})
            }
            "workspace-remove-run" => return self.remove_run(id("run-id")?),
            "workspace-remove-predictions" => json!({
                "name": "remove_predictions", "run": id("run-id")?,
                "models": listed(id("models")?), "dry_run": flag(values, "dry-run")?,
            }),
            "workspace-merge" => json!({
                "name": "merge", "source": absolute(values, "input")?,
                "dataset": text(values, "dataset")?,
            }),
            _ => json!({"name": "backup", "path": absolute(values, "destination")?}),
        };
        Ok(call(self.root, None, operation)?["result"].take())
    }

    /// A removal names the revision that the person sees.
    fn remove_run(&self, run_id: &str) -> Result<Value> {
        let known = self.entries("runs").chain(self.entries("failed_runs"));
        if !known.into_iter().any(|run| run["run_id"] == run_id) {
            return Err(format!("the workspace has no run `{run_id}`").into());
        }
        let request = json!({
            "schema": SCHEMA, "expected_revision": self.revision,
            "operation": {
                "name": "remove_run", "run": run_id,
                "workspace_id": self.receipt["workspace_id"],
            },
        });
        let mut removed = native_workspace::execute(self.root, &request.to_string(), None)?;
        Ok(removed["result"].take())
    }
}

/// The names of a list with commas.
fn listed(names: &str) -> Vec<&str> {
    names.split(',').map(str::trim).collect()
}

fn flag(values: &Values, key: &str) -> Result<bool> {
    match text(values, key)? {
        None | Some("false") => Ok(false),
        Some("true") => Ok(true),
        Some(_) => Err(format!("--{key} takes `true` or `false`").into()),
    }
}

fn save_recipe(values: &Values) -> Result<Value> {
    let mut operation = json!({
        "name": "save_recipe", "recipe_id": text_option(values, "recipe-id")?,
        "from_run": text(values, "from-run")?, "category": text(values, "category")?,
        "description": text(values, "description")?, "replace": flag(values, "replace")?,
    });
    if let Some(input) = values.get("input") {
        operation["recipe"] = document(Path::new(input))?;
    }
    if let Some(tags) = text(values, "tags")? {
        operation["tags"] = json!(listed(tags));
    }
    Ok(operation)
}
