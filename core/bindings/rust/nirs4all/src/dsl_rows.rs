//! The rows of a dataset record, as DAG-ML reads them to decide on its folds. DAG-ML decides, and
//! IO writes the record.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    DeclaredValidation, DslDatasetRows, DslHostNeeds, DslListedFolds, DslTrainingRecipe,
    FoldAssignment, FoldSet, HeldOutRows, UnplacedRows, ValidationRows,
};
use nirs4all_io_core::fold_rows::{declared_folds, hold_out, leave_out_folds};
use nirs4all_io_core::public_dataset::{metadata_text, unnamed_rows, NUMBERED};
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

/// The group that the user gave to each row.
pub(crate) fn group_of_rows(record: &Value) -> BTreeMap<String, String> {
    let data = &record["dataset"];
    let list = |values: &Value| values.as_array().cloned().unwrap_or_default();
    let rows = list(&data["sample_ids"]).into_iter();
    let rows = rows.zip(list(&data["groups"]["values"]));
    let rows = rows.filter_map(|(id, group)| Some((id.as_str()?.into(), metadata_text(&group)?)));
    rows.collect()
}

/// Whether nobody named a row of this record.
pub(crate) fn are_numbered(record: &Value) -> bool {
    let unnamed = unnamed_rows(record);
    let names = record["dataset"]["sample_ids"].as_array();
    let is_number = |name: &Value| name.as_str().is_some_and(|name| unnamed.contains(name));
    names.is_some_and(|names| names.iter().all(is_number))
}

/// The target that the `fit_inputs` of a model name.
fn fitted_target(dsl: &Value) -> Option<&str> {
    match dsl {
        Value::Object(fields) => {
            let named = fields.get("fit_inputs").and_then(|inputs| {
                let mut read = ["y", "labels"]
                    .iter()
                    .map(|input| &inputs[*input]["target"]);
                read.find_map(Value::as_str)
            });
            named.or_else(|| fields.values().find_map(fitted_target))
        }
        Value::Array(items) => items.iter().find_map(fitted_target),
        _ => None,
    }
}

/// `excluded` are the training rows that an `exclude` removed before, with the reason: they
/// count in no group.
pub(crate) fn unplaced_rows(
    record: &Value,
    recipe: &DslTrainingRecipe,
    excluded: &BTreeMap<String, String>,
) -> Result<UnplacedRows, String> {
    let cells = |column: &str| {
        let cells = record["dataset"]["metadata"][column].as_array();
        cells.map(Vec::as_slice)
    };
    let mut rows = rows_of(record, &[]);
    rows.partitions.resize(rows.ids.len(), "train");
    for (id, partition) in rows.ids.iter().zip(&mut rows.partitions) {
        if excluded.contains_key(*id) {
            *partition = "excluded";
        }
    }
    let data = &record["dataset"];
    let names = data["target_names"].as_array().into_iter().flatten();
    let dsl = serde_json::to_value(&recipe.dsl).map_err(|e| e.to_string())?;
    let position = fitted_target(&dsl).and_then(|read| names.clone().position(|name| name == read));
    if let (Some(column), Some(mask)) = (position, data["target_mask"]["values"].as_array()) {
        // The models read one of the targets, and a row without another one still teaches them.
        let known = mask
            .iter()
            .map(|row| (usize::from(row[column] != false), 1));
        rows.targets = known.collect();
    }
    let unplaced = recipe.unplaced_rows(&rows, &cells);
    let mut unplaced = unplaced.map_err(|e| e.to_string())?;
    unplaced.training.extend(excluded.clone());
    Ok(unplaced)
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
fn folds_of_file(_: &str, _: &Value) -> Result<Option<Listed>, String> {
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
fn folds_of_file(path: &str, record: &Value) -> Result<Option<Listed>, String> {
    let path = std::path::Path::new(path);
    if fold_file_format(path).is_none() {
        return Ok(None);
    }
    let file = parse_fold_file(path, "auto").map_err(|e| e.to_string())?;
    match &file.samples {
        Some(samples) if !are_numbered(record) => {
            DslListedFolds::of_samples(&file.folds, &samples.names, &rows_of(record, &[])).map(Some)
        }
        _ => {
            let folds = file.by_row_number().map_err(|e| e.to_string())?;
            Ok(Some((DslListedFolds(folds), None)))
        }
    }
}

/// The recipe of a model file for the rows of a new training. Listed folds name the rows of the first
/// one, see [`first_rows`]: they leave when the new model has no folds and gives no `first`, and also
/// when they name other rows than `rows` or when their file is gone, with a warning. The new rows
/// then get folds of their own.
pub(crate) fn recipe_for_rows(
    recipe: &Value,
    rows: &Value,
    first: Option<&Value>,
) -> Result<(Value, Option<String>), String> {
    let written = DslTrainingRecipe::deserialize(recipe).map_err(|e| e.to_string())?;
    let split = written.host_needs().map_err(|e| e.to_string())?.split;
    let known = match (listed_folds_of(split.as_ref(), rows), first) {
        (Ok(None), _) => return Ok((recipe.clone(), None)),
        (_, None) => None,
        (Err(reason), _) => Some(reason),
        (Ok(Some((mut folds, _))), Some(first)) => {
            let known = folds.keep_known_rows(&rows_of(rows, &[]));
            let known = known.and_then(|_| match first["same"] {
                Value::Bool(true) => Ok(()),
                _ => check_same_samples(&folds, first, rows),
            });
            match known {
                Ok(()) => return Ok((recipe.clone(), None)),
                Err(reason) => Some(reason),
            }
        }
    };
    let left = written.without_fold_split().map_err(|e| e.to_string())?;
    let warning = known.map(|reason| {
        format!(
            "{reason}. These folds belong to the first data: the new rows get folds of their own"
        )
    });
    Ok((json!(left), warning))
}

/// What a new training on `dataset` has to know of the first one: its folds, whether it had the
/// `same` dataset, and which of its names nobody gave. `known` is the metadata of its campaign.
pub(crate) fn first_rows(folds: &Value, known: &Value, dataset: &Value) -> Value {
    let given = super::training_dataset::identity(dataset, None);
    let same = given.is_some_and(|(key, given)| known[key] == given);
    json!({"folds": folds, "same": same, NUMBERED: known[NUMBERED]})
}

/// Refuse rows that are not the samples that the listed folds had in the `first` training: a fold
/// lists numbers of rows. A sample is known by its name, else by its group, else by its origin: the
/// name of a sample can be the one of another group. A name that nobody gave says nothing.
fn check_same_samples(listed: &DslListedFolds, first: &Value, rows: &Value) -> Result<(), String> {
    let unnamed = first[NUMBERED].as_array().into_iter().flatten();
    let unnamed = unnamed.filter_map(Value::as_str).collect::<BTreeSet<_>>();
    let numbers = unnamed_rows(rows);
    let first = &first["folds"];
    if first["sample_ids"].as_array().is_none_or(Vec::is_empty) {
        return Err("the listed folds are numbers of rows, and the file of a model does not name the samples that trained it".into());
    }
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        value => value.to_string(),
    };
    let given = |name: &Value| Some(name).filter(|name| !name.is_null()).map(text);
    let groups = &first["sample_groups"];
    // The samples, then their groups, which are their origins in a training without groups.
    let names = |ids: &Value| {
        let ids = || {
            ids.as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
        };
        let named = |id: &&str| !unnamed.contains(id);
        // Without a group and an origin, the group of a row is its own name.
        let group = |id: &str| given(&groups[id]).filter(|group| named(&id) || group != id);
        let samples = ids().filter(named).map(String::from);
        let samples = samples.collect::<BTreeSet<_>>();
        [samples, ids().filter_map(group).collect()]
    };
    let all = names(&first["sample_ids"]);
    let folds = first["folds"].as_array().map_or(&[][..], Vec::as_slice);
    // The rows of a part of a fold, and the names that this part had. A single fold can keep test
    // rows apart instead: the training did not see them, and has folds of its own.
    let mut places = Vec::new();
    match listed.0.as_slice() {
        listed if listed.len() == folds.len() => {
            for ((train, held), fold) in listed.iter().zip(folds) {
                places.push((train, Some(names(&fold["train_sample_ids"]))));
                places.push((held, Some(names(&fold["validation_sample_ids"]))));
            }
        }
        [(train, apart)] => places = vec![(train, Some(all.clone())), (apart, None)],
        _ => return Err("the first training has other folds than the listed ones".into()),
    }
    let data = &rows["dataset"];
    let named =
        |column: &Value, row: usize| given(&column[row]).filter(|name| !numbers.contains(name));
    let names_at = |row: usize| {
        let origin = named(&rows["origin_ids"], row);
        [
            (0, named(&data["sample_ids"], row)),
            (1, given(&data["groups"]["values"][row])),
            (1, origin.clone()),
            (0, origin),
        ]
    };
    let (mut unnamed, mut moved, mut other) = (0, false, BTreeSet::new());
    for (numbers, part) in &places {
        for number in *numbers {
            let row = usize::try_from(*number).unwrap_or(usize::MAX);
            let now = names_at(row).into_iter();
            let now = now.filter_map(|(kind, name)| Some((kind, name?)));
            let now = now.collect::<Vec<(usize, _)>>();
            let known = now.iter().find(|(kind, name)| all[*kind].contains(name));
            match (now.first(), part, known) {
                (None, ..) => unnamed += 1,
                (_, Some(part), Some((kind, name))) if part[*kind].contains(name) => {}
                (_, _, Some(_)) => moved = true,
                (Some((_, name)), Some(_), None) => _ = other.insert(name.clone()),
                (_, None, None) => {}
            }
        }
    }
    if moved {
        return Err("the dataset has the samples of the listed folds in another order, and these folds are numbers of rows".into());
    }
    if unnamed > 0 {
        return Err("the listed folds are numbers of rows, and the rows have no names that show whether they are the same samples (`sample_ids`)".into());
    }
    if other.is_empty() {
        return Ok(());
    }
    let shown = Vec::from_iter(other.iter().take(5).map(String::as_str)).join(", ");
    let more = if other.len() > 5 { ", ..." } else { "" };
    Err(format!(
        "the dataset has other samples than those that the listed folds were written for ({shown}{more})"
    ))
}

/// Folds by row number, and a warning about names that the dataset does not have.
type Listed = (DslListedFolds, Option<String>);

/// The folds that the splitter step of the recipe declares, in a list or in a file, which can name
/// the samples of the `record`.
pub(super) fn listed_folds_of(
    step: Option<&Value>,
    record: &Value,
) -> Result<Option<Listed>, String> {
    let Some(step) = step else {
        return Ok(None);
    };
    match step["split"].as_str() {
        Some(path) => folds_of_file(path, record),
        None => Ok(DslListedFolds::of_step(step)?.map(|folds| (folds, None))),
    }
}
