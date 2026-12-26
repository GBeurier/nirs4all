//! The rows of a dataset that no branch by metadata takes. DAG-ML says which cells have no
//! branch; here are the rows that have them.
use super::dsl_pipeline::written;
use super::*;
use crate::methods_contracts::FailedRows;
use dag_ml_core::{CellText, DslTrainingRecipe};
use std::collections::BTreeSet;

/// The reason of each row without a branch, by sample ID.
#[derive(Default)]
pub(super) struct UnplacedRows {
    /// They train and validate nothing.
    pub training: BTreeMap<String, String>,
    /// They have no prediction, and the test scores leave them out.
    pub test: FailedRows,
}

pub(super) fn unplaced_rows(record: &Value, pipeline: &Value) -> UnplacedRows {
    let mut found = UnplacedRows::default();
    if written(&pipeline["dsl"], "by_metadata").is_empty() {
        return found;
    }
    // The compiler refuses a recipe that cannot be read, and names the step.
    let recipe = serde_json::from_value::<DslTrainingRecipe>(pipeline.clone());
    let branches = recipe.ok().and_then(|one| one.metadata_branches().ok());
    let data = &record["dataset"];
    let ids = data["sample_ids"].as_array().into_iter().flatten();
    let ids = ids.map(|id| id.as_str().unwrap_or_default());
    let parts = data["partitions"]["values"].as_array();
    let trains = |row: usize| parts.is_none_or(|parts| parts[row] == "train");
    let tests = |row: usize| parts.is_some_and(|parts| parts[row] == "test");
    let rows = ids.enumerate().collect::<Vec<_>>();
    for branch in branches.into_iter().flatten() {
        let Some(cells) = data["metadata"][&branch.column].as_array() else {
            continue;
        };
        let rows = rows.iter().zip(cells);
        let trained = rows.clone().filter(|((row, _), _)| trains(*row));
        let trained = trained.filter_map(|(_, cell)| cell.cell_text());
        let trained = trained.collect::<BTreeSet<_>>();
        for ((row, id), cell) in rows {
            let list = match (trains(*row), tests(*row)) {
                (true, _) => &mut found.training,
                (_, true) => &mut found.test,
                _ => continue,
            };
            if let Some(reason) = branch.leaves_out(cell, &trained) {
                list.entry(id.to_string()).or_insert(reason);
            }
        }
    }
    found
}
