//! An `exclude` whose filters read only the metadata is a rule of the user on the rows of the
//! run, not something that a fold learns: its rows leave the run before the folds.
use super::*;
use crate::methods::host::{self, HostAction, HostRows, HostRun};
use dag_ml_core::{DslExcludeStep, NumericMatrix, SampleId};

const FILTER: &str = "sample_filter";

/// Whether every filter of the step reads the metadata alone.
fn reads_metadata_only(step: &DslExcludeStep) -> Result<bool, String> {
    for (reference, params) in &step.filters {
        let Some(filter) = host::describe_step(reference, FILTER, params)? else {
            return Ok(false);
        };
        let need = |input: &str| filter.inputs.get(input).map_or("", String::as_str);
        if need("x") != "none" || need("y") != "none" || need("metadata") != "required" {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Add the training rows that such a step removes to `left_out`, by sample ID with the reason.
/// None: the step has a filter that reads the spectra or the target.
pub(super) fn leave_out(
    step: &DslExcludeStep,
    record: &Value,
    left_out: &mut BTreeMap<String, String>,
) -> Result<bool, String> {
    if !reads_metadata_only(step)? {
        return Ok(false);
    }
    let data = &record["dataset"];
    let ids = data["sample_ids"].as_array().into_iter().flatten();
    let ids = ids.map(|id| id.as_str().unwrap_or_default());
    let parts = data["partitions"]["values"].as_array();
    // A copy follows the row that it copies.
    let copied = |row: &usize| !record["copy_of"][*row].is_null();
    let trains = |row: &usize| parts.is_none_or(|parts| parts[*row] == "train") && !copied(row);
    let (rows, ids): (Vec<_>, Vec<_>) = ids.enumerate().filter(|(row, _)| trains(row)).unzip();
    let sample_ids = ids.iter().map(|id| SampleId::new(*id));
    let sample_ids = sample_ids
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let columns = data["metadata"].as_object().into_iter().flatten();
    let columns = columns.filter_map(|(name, cells)| {
        let cells = cells.as_array()?;
        let cells = rows.iter().map(|row| &cells[*row]);
        Some((name.as_str(), cells.collect::<Vec<_>>()))
    });
    let metadata = columns.collect::<BTreeMap<_, _>>();
    let no_columns = NumericMatrix {
        rows: rows.len(),
        cols: 0,
        values: Vec::new(),
    };
    let asked = || HostRows {
        x: Some(&no_columns),
        sample_ids: &sample_ids,
        metadata: metadata.clone(),
        ..HostRows::default()
    };
    let mut keep = Vec::new();
    for (reference, params) in &step.filters {
        let filter = HostRun::fit(reference, FILTER, params, asked())?;
        let mask = filter.ask(HostAction::Mask, asked())?;
        let mask = mask.values.iter().map(|keep| *keep != 0.0);
        let mask = mask.collect::<Vec<_>>();
        if mask.len() != rows.len() {
            return Err(format!(
                "`{reference}` must return one true or false for each of the {} rows",
                rows.len()
            ));
        }
        match keep.is_empty() {
            true => keep = mask,
            false => step.mode.join(&mut keep, &mask),
        }
    }
    for (id, _) in ids.iter().zip(keep).filter(|(_, keep)| !keep) {
        let reason = "that `exclude` removes by their metadata";
        left_out.entry(id.to_string()).or_insert(reason.into());
    }
    Ok(true)
}
