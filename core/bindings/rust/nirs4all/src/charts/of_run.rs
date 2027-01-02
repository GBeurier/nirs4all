//! The charts of the rows and of the steps of a run, from its results alone.
use dag_ml_results::store::{Labels, Model, RowRole, RunStore};
use serde_json::{json, Value};

use super::data::{self, Samples};
use super::{diagram, Chart, Result};
use crate::ask::Results;

/// The names in [`dag_ml_results::store::RunHeader::extra`] of what only a chart reads.
pub(crate) const GRAPH: &str = "graph";
pub(crate) const REMOVED_ROWS: &str = "removed_rows";

/// `pipeline_diagram` shows the steps of `model`. `folds` and `targets` show the rows of its run.
pub(crate) fn chart(name: &str, store: &RunStore, model: &Model) -> Result<Chart> {
    match name {
        "pipeline_diagram" => diagram::pipeline(store, model),
        "folds" => data::folds(samples(store)?, &folds(store)),
        _ => data::targets(samples(store)?, &folds(store), false),
    }
}

/// The run that a chart of one run shows: that of `dataset`, or the best one.
pub(super) fn run_of<'a>(results: &'a Results, dataset: Option<&str>) -> Result<&'a RunStore> {
    let own = |store: &&RunStore| dataset.is_none_or(|name| store.run.dataset == name);
    let mut stores = results.stores.iter().map(|store| &**store).filter(own);
    let first = stores.next().ok_or_else(|| match dataset {
        Some(name) => format!("no run of this result is on the dataset `{name}`"),
        None => "this result has no run".into(),
    })?;
    if stores.next().is_none() {
        return Ok(first);
    }
    let call = results.call.as_ref();
    let call = call.ok_or("this chart shows one run: name its dataset, or filter the result")?;
    let chosen = |store: &&RunStore| store.models.iter().any(|model| model.id == call.chosen);
    let mut stores = results.stores.iter().map(|store| &**store);
    stores
        .find(chosen)
        .ok_or_else(|| "this result has no best run".into())
}

/// The folds with the names of their rows.
pub(super) fn folds(store: &RunStore) -> Value {
    let names = |rows: &[u32]| {
        let names = rows.iter().map(|row| &store.samples.names[*row as usize]);
        names.cloned().collect::<Vec<_>>()
    };
    let folds = store.folds.iter().map(|fold| {
        json!({"fold_id": fold.name, "train_sample_ids": names(&fold.learned),
            "validation_sample_ids": names(&fold.predicted)})
    });
    folds.collect()
}

/// The rows of the dataset, coloured by the first target.
fn samples(store: &RunStore) -> Result<Samples> {
    store.need(dag_ml_results::files::Part::Samples)?;
    store.need(dag_ml_results::files::Part::Measured)?;
    let samples = &store.samples;
    let target = samples.targets.first();
    let target = target.ok_or("this chart needs a dataset with targets")?;
    let added = samples.origin.as_ref().map(|origin| &origin.codes);
    let rows = 0..samples.names.len();
    let rows = rows.filter(|row| added.is_none_or(|added| added[*row] == Labels::NONE));
    let rows = rows.collect::<Vec<_>>();
    let width = samples.targets.len();
    let mask = samples.mask.as_deref();
    let value = |row: &usize| match mask.is_none_or(|mask| mask[row * width]) {
        true => samples.measured.values()[row * width],
        false => f64::NAN,
    };
    let partition = |row: &usize| match samples.role[*row] {
        // A held-out row is in the validation of its fold.
        RowRole::Train | RowRole::Validation => "train",
        RowRole::Test => "test",
        RowRole::Unused => "",
    };
    Ok(Samples::of_run(
        rows.iter().map(|row| samples.names[*row].clone()).collect(),
        rows.iter().map(value).collect(),
        target.classes.clone().unwrap_or_default(),
        rows.iter().map(|row| partition(row).into()).collect(),
        target.name.clone(),
    ))
}
