//! An `exclude` whose filters read only the metadata is a rule of the user on the rows of the
//! run, not something that a fold learns: its rows leave the run before the folds.
use super::*;
use crate::methods::host::{self, HostAction, HostRows, HostRun};
use dag_ml_core::{DslExcludeStep, NumericMatrix, SampleId};
use nirs4all_io_core::dataset::CheckedDataset;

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

/// Why these rows leave the run.
pub(super) const REASON: &str = "that `exclude` removes by their metadata";

/// The training rows that each of these steps removes, by sample ID. A step with a filter that
/// reads the spectra or the target is not in the answer.
pub(super) fn excluded_rows(
    steps: &[DslExcludeStep],
    data: &CheckedDataset,
    tuning: Option<&dag_ml_core::DslTuningOptions>,
) -> Result<Vec<(Value, BTreeSet<String>)>, String> {
    // IO joins these rows to the training partition until DAG-ML makes the fold.
    let held = tuning
        .into_iter()
        .flat_map(|search| {
            search
                .score_sample_ids
                .iter()
                .chain(&search.calibration_sample_ids)
        })
        .map(SampleId::as_str);
    let held = data.rows.places(held);
    let held = held.into_iter().collect::<BTreeSet<_>>();
    // A copy follows the row that it copies.
    let mut rows = data.rows.of_partition("train");
    rows.retain(|row| data.rows.copied(*row as usize).is_none() && !held.contains(row));
    let mut found = Vec::new();
    for step in steps {
        if reads_metadata_only(step)? {
            found.push((step.step.clone(), removed(step, data, &rows)?));
        }
    }
    Ok(found)
}

/// The names of those of `rows` that the filters of the step remove.
fn removed(
    step: &DslExcludeStep,
    data: &CheckedDataset,
    rows: &[u32],
) -> Result<BTreeSet<String>, String> {
    let names = rows
        .iter()
        .map(|row| data.rows.names[*row as usize].clone());
    let sample_ids = names.collect::<Vec<SampleId>>();
    let columns = data.metadata.iter();
    let columns = columns.map(|(name, cells)| (name.as_str(), cells.at(rows)));
    let metadata = columns.collect::<BTreeMap<_, _>>();
    let no_columns = NumericMatrix {
        rows: rows.len(),
        cols: 0,
        values: Vec::new().into(),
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
    let removed = sample_ids.iter().zip(keep).filter(|(_, keep)| !keep);
    Ok(removed.map(|(id, _)| id.to_string()).collect())
}
