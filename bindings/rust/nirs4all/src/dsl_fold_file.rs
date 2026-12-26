//! A `split` that lists its folds, or names a file with them that IO reads. The folds are
//! numbers of rows of the dataset, counted from 0, and name its training rows.
use super::*;
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_crate::materialize::{fold_file_format, parse_fold_file};
use serde::Deserialize;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// Training and validation rows of each fold.
pub(super) type FileFolds = Vec<(Vec<i64>, Vec<i64>)>;

/// The browser has no files: the recipe or the dataset gives the folds.
#[cfg(target_arch = "wasm32")]
fn folds_of_file(_: &str) -> Result<Option<FileFolds>, String> {
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
fn folds_of_file(path: &str) -> Result<Option<FileFolds>, String> {
    let path = Path::new(path);
    if fold_file_format(path).is_none() {
        return Ok(None);
    }
    let folds = parse_fold_file(path, "auto");
    folds.map(Some).map_err(|e| e.to_string())
}

/// One fold of `{"split": {"folds": [...]}}`, as the JSON fold file writes it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListedFold {
    train: Vec<i64>,
    val: Vec<i64>,
}

/// The folds that the splitter step of the recipe declares, in a file or in a list.
pub(super) fn fold_file(step: Option<&Value>) -> Result<Option<FileFolds>, String> {
    let split = step.map_or(&Value::Null, |step| &step["split"]);
    match (split.as_str(), split.get("folds")) {
        (Some(path), _) => folds_of_file(path),
        (_, Some(folds)) => {
            let folds = Vec::<ListedFold>::deserialize(folds);
            let folds = folds.map_err(|e| format!("the `folds` of `split`: {e}"))?;
            Ok(Some(
                folds.into_iter().map(|one| (one.train, one.val)).collect(),
            ))
        }
        _ => Ok(None),
    }
}

/// The names of the training rows, by their number in the dataset.
fn training_rows(record: &Value) -> BTreeMap<i64, &str> {
    let ids = record["sample_ids"].as_array().into_iter().flatten();
    let parts = record["partitions"]["values"].as_array();
    let rows = (0..).zip(ids.zip(parts.into_iter().flatten()));
    let rows = rows.filter(|(_, (_, part))| *part == "train");
    rows.filter_map(|(row, (id, _))| Some((row, id.as_str()?)))
        .collect()
}

/// Leave out a few numbers that are no training row, as those of samples that were removed
/// since the file was written: at most one in ten of the numbers. More are refused, because
/// these folds are then those of other data. The answer is a warning.
pub(super) fn keep_known_rows(
    folds: &mut FileFolds,
    record: &Value,
) -> Result<Option<String>, String> {
    let rows = training_rows(record);
    let named = folds
        .iter()
        .flat_map(|(train, held)| train.iter().chain(held));
    let named = named.copied().collect::<BTreeSet<_>>();
    let unknown = named.iter().filter(|row| !rows.contains_key(row));
    let unknown = unknown.collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(None);
    }
    let first = unknown.iter().take(5).map(|row| row.to_string());
    let first = first.collect::<Vec<_>>().join(", ");
    let more = if unknown.len() > 5 { ", ..." } else { "" };
    let text = format!(
        "the folds of the recipe name {} of {} rows that are not training rows of the dataset: {first}{more}. A row has its number in the dataset, counted from 0, and the dataset has {} training rows",
        unknown.len(),
        named.len(),
        rows.len()
    );
    if unknown.len() * 10 > named.len() {
        return Err(text);
    }
    for part in folds.iter_mut().flat_map(|(train, held)| [train, held]) {
        part.retain(|row| rows.contains_key(row));
    }
    Ok(Some(format!("{text}. The run leaves them out")))
}

/// The folds by sample ID, as a request lists them. A row that is not in `trained`, for
/// example without a target, stays out.
pub(super) fn named_folds(
    folds: &FileFolds,
    record: &Value,
    trained: Option<&BTreeSet<&str>>,
) -> Value {
    let rows = training_rows(record);
    let named = |numbers: &[i64]| {
        let found = numbers.iter().filter_map(|row| rows.get(row).copied());
        found
            .filter(|id| trained.is_none_or(|trained| trained.contains(id)))
            .collect::<Vec<_>>()
    };
    let folds = folds.iter().enumerate().map(|(fold, (train, validation))| {
        json!({
            "fold_id": format!("fold{fold}"),
            "train_sample_ids": named(train),
            "validation_sample_ids": named(validation),
        })
    });
    folds.collect()
}
