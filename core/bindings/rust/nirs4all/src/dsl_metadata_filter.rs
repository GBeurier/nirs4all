//! An `exclude` whose filters read only the metadata is a rule of the user on the rows of the
//! run, not something that a fold learns: its rows leave the run before the folds.
use super::dsl_rows::rows_of;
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

/// Why these rows leave the run.
pub(super) const REASON: &str = "that `exclude` removes by their metadata";

/// The training rows that each of these steps removes, by sample ID. A step with a filter that
/// reads the spectra or the target is not in the answer.
pub(super) fn excluded_rows(
    steps: &[DslExcludeStep],
    record: &Value,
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
        .map(SampleId::as_str)
        .collect();
    let mut found = Vec::new();
    for step in steps {
        if reads_metadata_only(step)? {
            found.push((step.step.clone(), removed(step, record, &held)?));
        }
    }
    Ok(found)
}

fn removed(
    step: &DslExcludeStep,
    record: &Value,
    held: &BTreeSet<&str>,
) -> Result<BTreeSet<String>, String> {
    let data = &record["dataset"];
    // A copy follows the row that it copies.
    let every = rows_of(record, &[]);
    let ids = every.ids.iter().copied().enumerate();
    let (rows, ids): (Vec<_>, Vec<_>) = ids
        .filter(|(row, id)| every.trains(*row) && !held.contains(id))
        .unzip();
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
    let removed = ids.iter().zip(keep).filter(|(_, keep)| !keep);
    Ok(removed.map(|(id, _)| id.to_string()).collect())
}
