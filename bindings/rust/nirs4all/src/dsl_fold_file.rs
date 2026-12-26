//! A `split` that lists its folds, or names a file with them that IO reads. The folds are
//! numbers of training rows.
use super::*;
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_crate::materialize::{fold_file_format, parse_fold_file};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeSet;

/// Training and validation rows of each fold.
pub(super) type FileFolds = Vec<(Vec<i64>, Vec<i64>)>;

/// The steps of a recipe that is a list, or has the list in `pipeline`.
pub(super) fn steps(dsl: &mut Value) -> Option<&mut Vec<Value>> {
    if dsl.is_array() {
        return dsl.as_array_mut();
    }
    dsl.get_mut("pipeline")?.as_array_mut()
}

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

/// Take the folds that the recipe declares. An empty step keeps the place of the others.
pub(super) fn take_folds(dsl: &mut Value) -> Result<Option<FileFolds>, String> {
    for step in steps(dsl).into_iter().flatten() {
        let split = step.get("split").unwrap_or(&Value::Null);
        let folds = match (split.as_str(), split.get("folds")) {
            (Some(path), _) => folds_of_file(path)?,
            (_, Some(folds)) => {
                let folds = Vec::<ListedFold>::deserialize(folds);
                let folds = folds.map_err(|e| format!("the `folds` of `split`: {e}"))?;
                Some(folds.into_iter().map(|one| (one.train, one.val)).collect())
            }
            _ => None,
        };
        if folds.is_some() {
            *step = Value::Null;
            return Ok(folds);
        }
    }
    Ok(None)
}

/// Remove the splitter of the recipe, whose folds are known.
pub(super) fn take_splitter(dsl: &mut Value) {
    for step in steps(dsl).into_iter().flatten() {
        if step.get("split").is_some() {
            *step = Value::Null;
        }
    }
    if let Some(split) = dsl.get_mut("split_invocation") {
        *split = Value::Null;
    }
}

/// The folds by sample ID, as a request lists them. A row that is not in `trained`, for
/// example without a target, stays out.
pub(super) fn named_folds(
    folds: &FileFolds,
    record: &Value,
    trained: Option<&BTreeSet<&str>>,
) -> Result<Value, String> {
    let ids = record["sample_ids"].as_array().into_iter().flatten();
    let parts = record["partitions"]["values"].as_array();
    let rows = ids.zip(parts.into_iter().flatten());
    let rows = rows.filter(|(_, part)| *part == "train");
    let rows = rows.filter_map(|(id, _)| id.as_str()).collect::<Vec<_>>();
    let named = |numbers: &[i64]| -> Result<Vec<&str>, String> {
        let row = |number: &i64| {
            let found = usize::try_from(*number).ok().and_then(|row| rows.get(row));
            found.copied().ok_or_else(|| {
                format!(
                    "the folds of the recipe name the training row {number}, and the dataset has {} \
                     training rows, counted from 0",
                    rows.len()
                )
            })
        };
        let found = numbers.iter().map(row).collect::<Result<Vec<_>, _>>()?;
        Ok(found
            .into_iter()
            .filter(|id| trained.is_none_or(|trained| trained.contains(id)))
            .collect())
    };
    let folds = folds.iter().enumerate().map(|(fold, (train, validation))| {
        Ok(json!({
            "fold_id": format!("fold{fold}"),
            "train_sample_ids": named(train)?,
            "validation_sample_ids": named(validation)?,
        }))
    });
    folds.collect()
}
