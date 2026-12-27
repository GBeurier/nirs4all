//! The rows of a dataset record, as DAG-ML reads them to decide on its folds. DAG-ML decides, and
//! IO writes the record.
use std::borrow::Cow;
use std::collections::BTreeSet;

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    DeclaredValidation, DslDatasetRows, DslHostNeeds, DslListedFolds, DslTrainingRecipe,
    FoldAssignment, FoldSet, HeldOutRows, UnplacedRows, ValidationRows,
};
use nirs4all_io_core::fold_rows::{declared_folds, hold_out, leave_out_folds};
use nirs4all_io_core::public_dataset::is_row_number;
use nirs4all_io_core::training_record::{leave_out_partition, partitions, rename_partition};
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_crate::materialize::{fold_file_format, parse_fold_file};
use serde::Deserialize;
use serde_json::{json, Value};

/// The rows that an `exclude` on the metadata removed, by sample ID with the reason, in the
/// metadata of the campaign.
pub(crate) const EXCLUDED_ROWS: &str = "excluded_rows";

/// The rows of a record. `group_columns` are the metadata columns that give its groups.
pub(crate) fn rows_of<'a>(record: &'a Value, group_columns: &'a [String]) -> DslDatasetRows<'a> {
    let data = &record["dataset"];
    let list = |values: &'a Value| values.as_array().into_iter().flatten();
    let known = |mask: &Value| match mask {
        Value::Array(cells) => {
            let missing = cells.iter().filter(|cell| **cell == false).count();
            (cells.len() - missing, cells.len())
        }
        mask => (usize::from(*mask != false), 1),
    };
    DslDatasetRows {
        ids: list(&data["sample_ids"])
            .map(|id| id.as_str().unwrap_or_default())
            .collect(),
        partitions: partitions(record).collect(),
        groups: list(&data["groups"]["values"])
            .map(Value::to_string)
            .collect(),
        group_columns,
        samples: list(&record["origin_ids"]).map(Value::as_str).collect(),
        copies: list(&record["copy_of"])
            .map(|copied| !copied.is_null())
            .collect(),
        targets: list(&data["target_mask"]["values"]).map(known).collect(),
    }
}

pub(crate) fn unplaced_rows(
    record: &Value,
    recipe: &DslTrainingRecipe,
) -> Result<UnplacedRows, String> {
    let cells = |column: &str| {
        let cells = record["dataset"]["metadata"][column].as_array();
        cells.map(Vec::as_slice)
    };
    let unplaced = recipe.unplaced_rows(&rows_of(record, &[]), &cells);
    unplaced.map_err(|e| e.to_string())
}

/// The dataset that the recipe trains on: the rows that it keeps for the validation (partition
/// `val`) and the folds that it declares, as the recipe reads them. `folds` and `refit_scope` are
/// those of the request.
pub(super) fn read_validation<'a>(
    needs: &DslHostNeeds,
    record: &'a Value,
    folds: &mut Option<Vec<FoldAssignment>>,
    refit_scope: &mut Option<RefitScope>,
    warnings: &mut Vec<String>,
) -> Result<Cow<'a, Value>, String> {
    if refit_scope.is_some() && folds.is_none() {
        return Err("`refit_scope` belongs beside `folds`".into());
    }
    let count = |part: &str| partitions(record).filter(|value| *value == part).count();
    let labels = declared_folds(record).len();
    let declared = DeclaredValidation {
        folds: folds.as_ref().map_or(labels, Vec::len),
        rows: count("val"),
        test_rows: count("test"),
    };
    let choice = needs.validation(declared);
    let mut given = Cow::Borrowed(record);
    if !choice.uses_folds {
        (*folds, *refit_scope) = (None, None);
        if labels > 0 {
            leave_out_folds(given.to_mut());
        }
    }
    warnings.extend(choice.warnings);
    if declared.rows == 0 {
        return Ok(given);
    }
    match choice.rows {
        ValidationRows::Holdout => {
            let fold = rows_of(record, &[]).holdout("val");
            *folds = Some(vec![fold.map_err(|e| e.to_string())?]);
            *refit_scope = Some(RefitScope::HoldoutTrain);
            rename_partition(given.to_mut(), "val", "train");
        }
        ValidationRows::Test => rename_partition(given.to_mut(), "val", "test"),
        ValidationRows::Unused => leave_out_partition(given.to_mut(), "val"),
    }
    Ok(given)
}

/// The rows that the first of two splitters holds out become test rows. Gives what the user reads.
pub(super) fn hold_out_split(record: &mut Value, folds: &FoldSet) -> Result<Vec<String>, String> {
    let held = rows_of(record, &[]).held_out_by_splitter(folds)?;
    Ok(write_held_out(record, held))
}

/// The same for the validation rows of the only fold of a file.
pub(super) fn hold_out_fold(
    record: &mut Value,
    fold: &FoldAssignment,
) -> Result<Vec<String>, String> {
    let held = rows_of(record, &[]).held_out_by_file(fold)?;
    Ok(write_held_out(record, held))
}

fn write_held_out(record: &mut Value, held: HeldOutRows) -> Vec<String> {
    hold_out(record, &held.test, &held.unused);
    held.notices
}

/// The browser has no files: the recipe or the dataset gives the folds.
#[cfg(target_arch = "wasm32")]
fn folds_of_file(_: &str) -> Result<Option<DslListedFolds>, String> {
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
fn folds_of_file(path: &str) -> Result<Option<DslListedFolds>, String> {
    let path = std::path::Path::new(path);
    if fold_file_format(path).is_none() {
        return Ok(None);
    }
    let folds = parse_fold_file(path, "auto");
    folds
        .map(|folds| Some(DslListedFolds(folds)))
        .map_err(|e| e.to_string())
}

/// The recipe of a model file for the rows of a new training. Listed folds name the rows of the first
/// one, whose fold set is `first`: they leave when the new model has no folds, and also when they
/// name other rows than `rows` or when their file is gone, with a warning. The new rows then get
/// folds of their own.
pub(crate) fn recipe_for_rows(
    recipe: &Value,
    rows: &Value,
    first: &Value,
    with_folds: bool,
) -> Result<(Value, Option<String>), String> {
    let written = DslTrainingRecipe::deserialize(recipe).map_err(|e| e.to_string())?;
    let split = written.host_needs().map_err(|e| e.to_string())?.split;
    let known = match listed_folds_of(split.as_ref()) {
        Ok(None) => return Ok((recipe.clone(), None)),
        Ok(Some(mut folds)) => {
            let known = folds.keep_known_rows(&rows_of(rows, &[]));
            known.and_then(|_| check_same_samples(&folds, first, rows))
        }
        Err(reason) => Err(reason),
    };
    if with_folds && known.is_ok() {
        return Ok((recipe.clone(), None));
    }
    let left = written.without_fold_split().map_err(|e| e.to_string())?;
    let warning = known.err().filter(|_| with_folds).map(|reason| {
        format!(
            "{reason}. These folds belong to the first data: the new rows get folds of their own"
        )
    });
    Ok((json!(left), warning))
}

/// Refuse rows whose samples are not where the listed folds had them in the training whose fold set is
/// `first`: a fold lists numbers of rows, and the same samples can have another order. A sample is known
/// by its name or by its group. The number of a row is no name.
fn check_same_samples(listed: &DslListedFolds, first: &Value, rows: &Value) -> Result<(), String> {
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        value => value.to_string(),
    };
    let named = |name: &Value| {
        let name = Some(name).filter(|name| !name.is_null()).map(text);
        name.filter(|name| !is_row_number(name))
    };
    let groups = &first["sample_groups"];
    let names = |ids: &Value| {
        let ids = ids.as_array().into_iter().flatten();
        let both = ids.flat_map(|id| [id, &groups[id.as_str().unwrap_or_default()]]);
        both.filter_map(named).collect::<BTreeSet<_>>()
    };
    let all = names(&first["sample_ids"]);
    let folds = first["folds"].as_array().map_or(&[][..], Vec::as_slice);
    // One fold can also keep test rows apart: the training then has folds of its own.
    let places = match (listed.0.as_slice(), folds.len()) {
        (listed, count) if listed.len() == count => {
            let folds = folds
                .iter()
                .map(|fold| names(&fold["validation_sample_ids"]));
            listed.iter().map(|(_, held)| held).zip(folds).collect()
        }
        ([(train, _)], _) => vec![(train, all.clone())],
        _ => Vec::new(),
    };
    let data = &rows["dataset"];
    let columns = [
        &data["sample_ids"],
        &data["groups"]["values"],
        &rows["origin_ids"],
    ];
    let (mut same, mut moved, mut other) = (0, 0, BTreeSet::new());
    for (numbers, held) in &places {
        for number in *numbers {
            let row = usize::try_from(*number).unwrap_or(usize::MAX);
            let now = columns.iter().filter_map(|column| named(&column[row]));
            let now = now.collect::<Vec<_>>();
            match now.first() {
                None => {}
                Some(_) if now.iter().any(|name| held.contains(name)) => same += 1,
                Some(_) if now.iter().any(|name| all.contains(name)) => moved += 1,
                Some(name) => _ = other.insert(name.clone()),
            }
        }
    }
    if moved > 0 {
        return Err("the dataset has the samples of the listed folds in another order, and these folds are numbers of rows".into());
    }
    if all.is_empty() || other.len() <= same {
        return Ok(());
    }
    let shown = Vec::from_iter(other.iter().take(5).map(String::as_str)).join(", ");
    let more = if other.len() > 5 { ", ..." } else { "" };
    Err(format!(
        "the dataset has other samples than those that the listed folds were written for ({shown}{more})"
    ))
}

/// The folds that the splitter step of the recipe declares, in a file or in a list.
pub(super) fn listed_folds_of(step: Option<&Value>) -> Result<Option<DslListedFolds>, String> {
    let Some(step) = step else {
        return Ok(None);
    };
    match step["split"].as_str() {
        Some(path) => folds_of_file(path),
        None => DslListedFolds::of_step(step),
    }
}
