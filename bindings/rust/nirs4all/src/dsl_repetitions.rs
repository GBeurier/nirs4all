//! `rep_to_sources` and `rep_to_pp`: DAG-ML names the step, and IO puts the scans of each
//! sample side by side before the training or the prediction.
use dag_ml_core::repetition_step;
use nirs4all_io_core::public_dataset as io;
use nirs4all_io_core::repetitions::{first_scan_name, reshape_repetitions, Repetitions};
use serde_json::{json, Value};

/// The step of the recipe `dsl`, as the training facts name it.
pub(crate) fn applied_step(dsl: &Value) -> Option<Value> {
    repetition_step(dsl).map(|(step, options)| json!({ step: options }))
}

/// The names that the sources of a training had before the step, in their order. The scans of a
/// source are beside each other in `config`. None without the step, and for a model of one source,
/// whose scans do not keep its name.
pub(crate) fn sources_before(config: &Value) -> Option<Vec<String>> {
    let count = config["repetitions"].as_u64()? as usize;
    let trained = config["sources"].as_array()?;
    let (step, options) = repetition_step(&config["pipeline"]["dsl"])?;
    let scan = first_scan_name(step, options, count).ok()?;
    let name = |first: &Value| {
        let name = first["name"].as_str()?.strip_suffix(&scan)?;
        name.strip_suffix('_').map(str::to_owned)
    };
    let several = trained.len() > count;
    several.then(|| trained.iter().step_by(count).map(name).collect())?
}

/// The dataset with one row for each sample, when the recipe has the step. An empty
/// `source_id` keeps every source. A fitted model gives its number of scans in `trained`.
pub(crate) fn one_row_per_sample(
    dataset: &Value,
    dsl: &Value,
    source_id: &str,
    trained: Option<usize>,
) -> Result<Option<Repetitions>, String> {
    let Some((step, options)) = repetition_step(dsl) else {
        return Ok(None);
    };
    let mut record = io::normalize_dataset(dataset)?;
    if let (false, Some(sources)) = (
        source_id.is_empty(),
        record["dataset"]["sources"].as_array_mut(),
    ) {
        sources.retain(|source| source["name"] == source_id);
        if sources.is_empty() {
            return Err(format!("the dataset has no source `{source_id}`"));
        }
    }
    reshape_repetitions(&record, step, options, trained).map(Some)
}
