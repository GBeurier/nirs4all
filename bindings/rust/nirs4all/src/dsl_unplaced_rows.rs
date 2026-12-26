//! The rows of a dataset that take no part in a run: no branch by metadata takes them, or a
//! splitter cannot place them because their target is unknown. DAG-ML says which cells have
//! no branch; here are the rows that have them.
use super::*;
use dag_ml_core::{CellText, DslTrainingRecipe};

/// The rows that an `exclude` on the metadata removed, by sample ID with the reason, in the
/// metadata of the campaign.
pub(crate) const EXCLUDED_ROWS: &str = "excluded_rows";

/// The reason of each row without a branch, by sample ID.
#[derive(Default)]
pub(crate) struct UnplacedRows {
    /// They train and validate nothing.
    pub training: BTreeMap<String, String>,
    /// They have no prediction, and the test scores leave them out.
    pub test: BTreeMap<String, String>,
}

/// The training rows without a value for a target, by sample ID. Without folds, a fit leaves out a
/// row without any target by itself, but a model of several targets needs all of them.
pub(super) fn unmeasured_rows(
    record: &Value,
    folds: bool,
) -> impl Iterator<Item = (String, String)> + '_ {
    let data = &record["dataset"];
    let ids = data["sample_ids"].as_array().into_iter().flatten();
    let masks = data["target_mask"]["values"].as_array();
    let masks = masks.into_iter().flatten();
    let parts = data["partitions"]["values"].as_array();
    let rows = ids.zip(masks).enumerate();
    rows.filter_map(move |(row, (id, mask))| {
        let copied = !record["copy_of"][row].is_null();
        let trains = parts.is_none_or(|parts| parts[row] == "train") && !copied;
        let several = matches!(mask, Value::Array(cells) if cells.len() > 1);
        let reason = match mask {
            Value::Array(cells) if cells.contains(&Value::Bool(true)) => {
                "without a value for one of the targets"
            }
            _ => "without a target",
        };
        let unknown = match mask {
            Value::Array(cells) => cells.contains(&Value::Bool(false)),
            mask => *mask == Value::Bool(false),
        };
        (trains && unknown && (folds || several))
            .then(|| (id.as_str().unwrap_or_default().into(), reason.into()))
    })
}

/// Whether `key` has a value somewhere in the recipe.
fn has(dsl: &Value, key: &str) -> bool {
    match dsl {
        Value::Object(fields) => fields.iter().any(|(name, value)| match name == key {
            true => !value.is_null(),
            false => has(value, key),
        }),
        Value::Array(items) => items.iter().any(|item| has(item, key)),
        _ => false,
    }
}

pub(crate) fn unplaced_rows(
    record: &Value,
    recipe: &DslTrainingRecipe,
    dsl: &Value,
) -> UnplacedRows {
    // A fold validates the rows that a splitter puts in it.
    let folds = has(dsl, "split") || has(dsl, "split_invocation");
    let mut found = UnplacedRows::default();
    found.training.extend(unmeasured_rows(record, folds));
    if !has(dsl, "by_metadata") {
        return found;
    }
    // The compiler refuses a recipe that cannot be read, and names the step.
    let branches = recipe.metadata_branches().ok();
    let data = &record["dataset"];
    let ids = data["sample_ids"].as_array().into_iter().flatten();
    let ids = ids.map(|id| id.as_str().unwrap_or_default());
    let parts = data["partitions"]["values"].as_array();
    let copied = |row: usize| !record["copy_of"][row].is_null();
    let trains = |row: usize| parts.is_none_or(|parts| parts[row] == "train") && !copied(row);
    let tests = |row: usize| parts.is_some_and(|parts| parts[row] == "test");
    let rows = ids.enumerate().collect::<Vec<_>>();
    for branch in branches.into_iter().flatten() {
        let Some(cells) = data["metadata"][&branch.column].as_array() else {
            continue;
        };
        let rows = rows.iter().zip(cells);
        let trained = rows.clone().filter(|((row, _), _)| trains(*row));
        let mut counts = BTreeMap::new();
        for value in trained.filter_map(|(_, cell)| cell.cell_text()) {
            *counts.entry(value).or_insert(0) += 1;
        }
        for ((row, id), cell) in rows {
            let list = match (trains(*row), tests(*row)) {
                (true, _) => &mut found.training,
                (_, true) => &mut found.test,
                _ => continue,
            };
            if let Some(reason) = branch.leaves_out(cell, &counts) {
                list.entry(id.to_string()).or_insert(reason);
            }
        }
    }
    found
}
