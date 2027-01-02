//! The rows of a dataset, as DAG-ML reads them to decide on its folds. DAG-ML decides, and IO
//! changes the dataset.
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    DeclaredValidation, DslDatasetRows, DslHostNeeds, DslListedFolds, DslTrainingRecipe,
    FoldAssignment, FoldSet, HeldOutRows, UnplacedRows, ValidationRows,
};
use dag_ml_data_crate::{Codes, NONE};
use nirs4all_io_core::dataset::{CheckedDataset, Column, SampleName};
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_crate::materialize::{fold_file_format, parse_fold_file};
use serde::Deserialize;
use serde_json::{json, Value};

use super::training_dataset::NUMBERED;

/// The rows that an `exclude` on the metadata removed, by sample ID with the reason, in the
/// metadata of the campaign.
pub(crate) const EXCLUDED_ROWS: &str = "excluded_rows";

/// The rows of a dataset. `group_columns` are the metadata columns that give its groups.
pub(crate) fn rows_of<'a>(
    data: &'a CheckedDataset,
    group_columns: &'a [String],
) -> DslDatasetRows<'a> {
    let rows = &data.rows;
    let every = 0..rows.len();
    let groups = rows.groups.as_ref().map(Column::texts);
    let group = |row: usize| Some(groups.as_ref()?.text(row).unwrap_or_default().to_owned());
    let copies = rows.copies.iter().flat_map(|copies| copies.iter());
    let targets = data.target.iter().flat_map(|target| {
        let known = target.known().into_iter();
        known.map(move |known| (known, target.columns.len()))
    });
    DslDatasetRows {
        ids: rows.names.iter().map(SampleName::as_str).collect(),
        partitions: every.clone().map(|row| rows.partition(row)).collect(),
        groups: every.clone().filter_map(group).collect(),
        group_columns,
        samples: every.map(|row| Some(rows.origin(row))).collect(),
        copies: copies.map(|copied| *copied != NONE).collect(),
        targets: targets.collect(),
    }
}

/// The codes at these places, and none at [`NONE`].
pub(super) fn codes_at(codes: &Codes, places: &[u32]) -> Codes {
    let code = |place: &u32| codes.rows().get(*place as usize).copied();
    let rows = places.iter().map(|place| code(place).unwrap_or(NONE));
    let words = codes.words().iter().cloned();
    Codes::new(words, rows.collect::<Vec<_>>()).expect("the words are those of a column")
}

/// The group that `grouped` gives to each row of `rows`, which come from it: a rule can have removed
/// or joined rows since. None when it has no groups.
pub(crate) fn group_of_rows(grouped: &CheckedDataset, rows: &CheckedDataset) -> Option<Codes> {
    let groups = grouped.rows.groups.as_ref()?.texts();
    let names = rows.rows.names.iter().map(SampleName::as_str);
    Some(codes_at(&groups, &grouped.rows.places(names)))
}

/// Whether nobody named a row of this dataset.
pub(crate) fn are_numbered(data: &CheckedDataset) -> bool {
    data.rows.unnamed_rows().len() == data.len()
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
    data: &CheckedDataset,
    recipe: &DslTrainingRecipe,
    excluded: &BTreeMap<String, String>,
) -> Result<UnplacedRows, String> {
    // DAG-ML asks for the cells of the few columns that make branches.
    let columns = data.metadata.iter();
    let columns = columns.map(|(name, cells)| (name.as_str(), (cells, OnceCell::new())));
    let columns = columns.collect::<BTreeMap<_, (_, OnceCell<Vec<Value>>)>>();
    let cells = |column: &str| {
        let (cells, made) = columns.get(column)?;
        let made = made.get_or_init(|| cells.cells().map(|cell| cell.json()).collect());
        Some(made.as_slice())
    };
    let mut rows = rows_of(data, &[]);
    if !excluded.is_empty() {
        let places = data.rows.places(excluded.keys().map(String::as_str));
        for place in places.into_iter().filter(|place| *place != NONE) {
            rows.partitions[place as usize] = "excluded";
        }
    }
    if let Some(target) = &data.target {
        let dsl = serde_json::to_value(&recipe.dsl).map_err(|e| e.to_string())?;
        let read = fitted_target(&dsl)
            .and_then(|read| target.names.iter().position(|name| **name == *read));
        if let Some(cells) = read.and_then(|at| target.columns.get(at)) {
            // The models read one of the targets, and a row without another one still teaches them.
            let known = (0..cells.len()).map(|row| (usize::from(cells.has(row)), 1));
            rows.targets = known.collect();
        }
    }
    let unplaced = recipe.unplaced_rows(&rows, &cells);
    let mut unplaced = unplaced.map_err(|e| e.to_string())?;
    unplaced.training.extend(excluded.clone());
    Ok(unplaced)
}

/// The dataset that the recipe trains on: the rows that it keeps for the validation (partition
/// `val`) and the folds that it declares, as the recipe reads them. `folds` and `refit_scope` are
/// those of the request.
pub(super) fn read_validation(
    needs: &DslHostNeeds,
    data: &CheckedDataset,
    folds: &mut Option<Vec<FoldAssignment>>,
    refit_scope: &mut Option<RefitScope>,
    warnings: &mut Vec<String>,
) -> Result<CheckedDataset, String> {
    if refit_scope.is_some() && folds.is_none() {
        return Err("`refit_scope` belongs beside `folds`".into());
    }
    let count = |part: &str| data.rows.of_partition(part).len();
    let labels = data.rows.folds.iter().flat_map(|folds| folds.rows());
    let labels = labels.filter(|label| **label != NONE);
    let labels = labels.collect::<BTreeSet<_>>().len();
    let declared = DeclaredValidation {
        folds: folds.as_ref().map_or(labels, Vec::len),
        rows: count("val"),
        test_rows: count("test"),
    };
    let choice = needs.validation(declared);
    let mut given = data.clone();
    if !choice.uses_folds {
        (*folds, *refit_scope) = (None, None);
        if labels > 0 || !data.listed_folds.is_empty() {
            given = given.without_folds()?;
        }
    }
    warnings.extend(choice.warnings);
    if declared.rows == 0 {
        return Ok(given);
    }
    match choice.rows {
        ValidationRows::Holdout => {
            let fold = rows_of(data, &[]).holdout("val");
            *folds = Some(vec![fold.map_err(|e| e.to_string())?]);
            *refit_scope = Some(RefitScope::HoldoutTrain);
            given.with_partition("val", "train")
        }
        ValidationRows::Test => given.with_partition("val", "test"),
        ValidationRows::Unused => given.without_partition("val"),
    }
}

/// The rows that the first of two splitters holds out become test rows. Gives what the user reads.
pub(super) fn hold_out_split(
    data: &CheckedDataset,
    folds: &FoldSet,
) -> Result<(CheckedDataset, Vec<String>), String> {
    write_held_out(data, rows_of(data, &[]).held_out_by_splitter(folds)?)
}

/// The same for the validation rows of the only fold of a file.
pub(super) fn hold_out_fold(
    data: &CheckedDataset,
    fold: &FoldAssignment,
) -> Result<(CheckedDataset, Vec<String>), String> {
    write_held_out(data, rows_of(data, &[]).held_out_by_file(fold)?)
}

fn write_held_out(
    data: &CheckedDataset,
    held: HeldOutRows,
) -> Result<(CheckedDataset, Vec<String>), String> {
    let [test, unused] =
        [&held.test, &held.unused].map(|names| data.rows.places(names.iter().map(String::as_str)));
    Ok((data.hold_out(&test, &unused)?, held.notices))
}

/// The browser has no files: the recipe or the dataset gives the folds.
#[cfg(target_arch = "wasm32")]
fn folds_of_file(_: &str, _: &CheckedDataset) -> Result<Option<Listed>, String> {
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
fn folds_of_file(path: &str, data: &CheckedDataset) -> Result<Option<Listed>, String> {
    let path = std::path::Path::new(path);
    if fold_file_format(path).is_none() {
        return Ok(None);
    }
    let file = parse_fold_file(path, "auto").map_err(|e| e.to_string())?;
    match &file.samples {
        Some(samples) if !are_numbered(data) => {
            DslListedFolds::of_samples(&file.folds, &samples.names, &rows_of(data, &[])).map(Some)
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
    rows: &CheckedDataset,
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
/// `same` dataset, and which of its names nobody gave. `known` is the metadata of its campaign, and
/// `digest` the fingerprint of its dataset.
pub(crate) fn first_rows(
    folds: &Value,
    known: &Value,
    digest: Option<&str>,
    dataset: &CheckedDataset,
) -> Value {
    let same = digest.is_some_and(|digest| {
        super::training_dataset::identity(dataset).1["fingerprint"] == digest
    });
    json!({"folds": folds, "same": same, NUMBERED: known[NUMBERED]})
}

/// Refuse rows that are not the samples that the listed folds had in the `first` training: a fold
/// lists numbers of rows. A sample is known by its name, else by its group, else by its origin: the
/// name of a sample can be the one of another group. A name that nobody gave says nothing.
fn check_same_samples(
    listed: &DslListedFolds,
    first: &Value,
    rows: &CheckedDataset,
) -> Result<(), String> {
    let unnamed = first[NUMBERED].as_array().into_iter().flatten();
    let unnamed = unnamed.filter_map(Value::as_str).collect::<BTreeSet<_>>();
    let first = &first["folds"];
    if first["sample_ids"].as_array().is_none_or(Vec::is_empty) {
        return Err("the listed folds are numbers of rows, and the file of a model does not name the samples that trained it. With the part `identity` in its `contents`, it knows the same dataset".into());
    }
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
        let group = |id: &str| {
            let group = groups[id]
                .as_str()
                .filter(|group| named(&id) || *group != id);
            group.map(str::to_owned)
        };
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
    let rows = &rows.rows;
    let numbers = rows.unnamed_rows().into_iter();
    let numbers = numbers.map(|row| rows.names[row as usize].as_str());
    let numbers = numbers.collect::<BTreeSet<_>>();
    let named = |name: &str| (!numbers.contains(name)).then(|| name.to_owned());
    // The text of a group in a training, which writes a number as JSON does.
    let group = |row: usize| match rows.groups.as_ref()? {
        groups @ Column::Numbers(..) => Some(groups.cell(row).json().to_string()),
        groups => groups.cell(row).text(),
    };
    let names_at = |row: usize| {
        let origin = named(rows.origin(row));
        [
            (0, named(rows.names[row].as_str())),
            (1, group(row)),
            (1, origin.clone()),
            (0, origin),
        ]
    };
    let (mut unnamed, mut moved, mut other) = (0, false, BTreeSet::new());
    for (numbers, part) in &places {
        for number in *numbers {
            // The folds kept the numbers of training rows only.
            let now = names_at(*number as usize).into_iter();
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
/// the samples of the dataset.
pub(super) fn listed_folds_of(
    step: Option<&Value>,
    data: &CheckedDataset,
) -> Result<Option<Listed>, String> {
    let Some(step) = step else {
        return Ok(None);
    };
    match step["split"].as_str() {
        Some(path) => folds_of_file(path, data),
        None => Ok(DslListedFolds::of_step(step)?.map(|folds| (folds, None))),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use dag_ml_core::{FoldId, SampleId};
    use nirs4all_io_core::dataset::{
        sample_names, Axis, Dataset, ListedFold, NamesFrom, Representation, Rows, Source, Target,
        Values,
    };

    /// Texts, where an empty one is a row without text.
    pub(in crate::pipeline_workflow) fn codes(cells: &[&str]) -> Codes {
        Codes::of(cells.iter().map(|cell| (!cell.is_empty()).then_some(*cell)))
    }

    /// Rows with the numbers 0, 1, 2 and so on, in a source `x` of one column.
    pub(in crate::pipeline_workflow) fn rows(names: &[&str], partitions: &[&str]) -> Dataset {
        let numbers = (0..names.len()).map(|row| row as f64).collect::<Vec<_>>();
        let numbers = dag_ml_core::Matrix::new(numbers, names.len()).unwrap();
        let source = Source::new(
            "x",
            Representation::NumericTable,
            Values::Numbers(numbers.into()),
            [Axis::new("feature", 1)],
        );
        let names = sample_names(names.iter().copied()).unwrap();
        Dataset::new("test", Rows::new(names, codes(partitions)), vec![source])
    }

    /// Targets with the names `y0`, `y1` and so on.
    pub(in crate::pipeline_workflow) fn target(columns: Vec<Column>) -> Option<Target> {
        let names = (0..columns.len()).map(|column| format!("y{column}").into());
        Some(Target {
            names: names.collect(),
            columns,
            names_from: NamesFrom::User,
        })
    }

    fn names(data: &CheckedDataset, partition: &str) -> Vec<String> {
        let rows = data.rows.of_partition(partition).into_iter();
        let names = rows.map(|row| data.rows.names[row as usize].to_string());
        names.collect()
    }

    fn fold(train: &[&str], validation: &[&str]) -> FoldAssignment {
        let ids = |ids: &[&str]| ids.iter().map(|id| SampleId::new(*id).unwrap()).collect();
        FoldAssignment {
            fold_id: FoldId::new("fold0").unwrap(),
            train_sample_ids: ids(train),
            validation_sample_ids: ids(validation),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn the_rows_have_their_labels_and_their_known_targets() {
        let mut data = rows(&["a", "b", "c"], &["train", "train", "test"]);
        data.rows.origins = Some(codes(&["leaf", "b", "c"]));
        data.rows.groups = Some(Column::Numbers(vec![1.0, 2.0, 2.0].into(), true));
        data.target = target(vec![
            Column::of_numbers(vec![1.0, f64::NAN, 2.0]),
            Column::of_numbers(vec![3.0, 4.0, 5.0]),
        ]);
        let data = data.check().unwrap();
        let found = rows_of(&data, &[]);
        assert_eq!(found.ids, ["a", "b", "c"]);
        assert_eq!(found.partitions, ["train", "train", "test"]);
        assert_eq!(found.groups, ["1", "2", "2"]);
        assert_eq!(found.samples, [Some("leaf"), Some("b"), Some("c")]);
        assert_eq!(found.targets, [(2, 2), (1, 2), (2, 2)]);
        assert!(found.copies.is_empty() && !are_numbered(&data));
    }

    #[test]
    fn a_row_without_the_target_that_the_model_reads_teaches_nothing() {
        let mut data = rows(&["a", "b", "c", "d"], &["train"; 4]);
        data.target = target(vec![
            Column::of_numbers(vec![1.0, f64::NAN, 2.0, 3.0]),
            Column::of_numbers(vec![f64::NAN, 4.0, 5.0, 6.0]),
        ]);
        data.metadata
            .insert("site".into(), Column::Text(codes(&["A", "A", "A", ""])));
        let data = data.check().unwrap();
        let left = |fit_inputs: Value, excluded: &BTreeMap<String, String>| {
            let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": [
                {"branch": {"by_metadata": "site", "steps": [{"class": "lib.Scaler"}]}},
                {"merge": "features"},
                {"model": "lib.Ridge", "fit_inputs": fit_inputs}
            ]}});
            let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
            unplaced_rows(&data, &recipe, excluded).unwrap().training
        };
        let of = |rows: &[(&str, &str)]| {
            let rows = rows.iter();
            rows.map(|(row, why)| (row.to_string(), why.to_string()))
                .collect::<BTreeMap<_, _>>()
        };
        let one = "without a value for one of the targets";
        let site = ("d", "without a `site`");
        let none = BTreeMap::new();
        assert_eq!(left(json!({}), &none), of(&[("a", one), ("b", one), site]));
        let first = json!({"y": {"target": "y0"}});
        let alone = ("b", "without a target");
        assert_eq!(left(first.clone(), &none), of(&[alone, site]));
        let excluded = of(&[("c", "removed")]);
        assert_eq!(left(first, &excluded), of(&[alone, ("c", "removed"), site]));
    }

    #[test]
    fn the_rows_of_the_validation_are_on_one_side() {
        let given = rows(&["a", "b", "c", "d"], &["train", "val", "test", "train"]);
        let given = given.check().unwrap();
        let read = |splits: bool, data: &CheckedDataset| {
            let needs = DslHostNeeds {
                splits,
                ..DslHostNeeds::default()
            };
            let (mut folds, mut scope) = (None, None);
            let found = read_validation(&needs, data, &mut folds, &mut scope, &mut vec![]);
            (found.unwrap(), folds, scope)
        };
        let (kept, folds, scope) = read(false, &given);
        assert_eq!(names(&kept, "train"), ["a", "b", "d"]);
        assert_eq!(folds, Some(vec![fold(&["a", "d"], &["b"])]));
        assert_eq!(scope, Some(RefitScope::HoldoutTrain));
        let (left, folds, _) = read(true, &given);
        assert_eq!((left.len(), folds), (3, None));
        assert_eq!(names(&left, "test"), ["c"]);
        let untested = given.without_partition("test").unwrap();
        assert_eq!(names(&read(true, &untested).0, "test"), ["b"]);
    }

    #[test]
    fn a_held_out_row_is_in_no_fold_and_teaches_nothing() {
        let mut data = rows(&["a", "b", "c", "d", "e"], &["train"; 5]);
        data.listed_folds = vec![ListedFold {
            id: "f".into(),
            repetition: 0,
            train: [0, 1, 3].into(),
            validation: [2, 4].into(),
        }];
        let data = data.check().unwrap();
        let (held, told) = hold_out_fold(&data, &fold(&["a", "b"], &["c", "d"])).unwrap();
        assert_eq!(names(&held, "test"), ["c", "d"]);
        assert_eq!(names(&held, "train"), ["a", "b"]);
        let listed = &held.listed_folds[0];
        assert_eq!(
            (&*listed.train, &*listed.validation),
            (&[0, 1][..], &[][..])
        );
        assert!(told[0].starts_with("2 of the 5 training rows are the test rows"));
        assert!(told[1].starts_with("1 training rows are not used"));
    }

    #[test]
    fn the_groups_follow_the_names_of_the_rows() {
        let mut data = rows(&["a", "b", "c"], &["train"; 3]);
        data.rows.groups = Some(Column::Numbers(vec![1.0, 2.0, 2.0].into(), false));
        let data = data.check().unwrap();
        let later = rows(&["c", "new", "a"], &["train"; 3]).check().unwrap();
        let found = group_of_rows(&data, &later).unwrap();
        let found = (0..3).map(|row| found.text(row)).collect::<Vec<_>>();
        assert_eq!(found, [Some("2"), None, Some("1")]);
        assert!(group_of_rows(&later, &data).is_none());
    }

    #[test]
    fn listed_folds_are_for_the_samples_of_the_first_training() {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
            {"split": {"folds": [{"train": [0, 1], "val": [2]}]}}, {"model": "lib.Ridge"}]});
        let first = json!({"same": false, "folds": {
            "sample_ids": ["a", "b", "c"], "sample_groups": {"a": "g", "b": "g", "c": "2.0"},
            "folds": [{"train_sample_ids": ["a", "b"], "validation_sample_ids": ["c"]}]}});
        let told = |data: Dataset| {
            let data = data.check().unwrap();
            recipe_for_rows(&recipe, &data, Some(&first)).unwrap().1
        };
        assert_eq!(told(rows(&["b", "a", "c"], &["train"; 3])), None);
        // Nobody named these rows, and their groups are those of the first ones.
        let mut numbered = rows(&["s0", "s1", "s2"], &["train"; 3]);
        numbered.rows.unnamed = nirs4all_io_core::dataset::Unnamed::All;
        let without = told(numbered.clone()).unwrap();
        assert!(without.contains("the rows have no names"), "{without}");
        numbered.rows.groups = Some(Column::Text(codes(&["g", "g", "2.0"])));
        assert_eq!(told(numbered), None);
        let moved = told(rows(&["c", "a", "b"], &["train"; 3])).unwrap();
        assert!(moved.contains("in another order"), "{moved}");
        let other = told(rows(&["a", "b", "z"], &["train"; 3])).unwrap();
        assert!(
            other.contains("other samples than those") && other.contains("(z)"),
            "{other}"
        );
    }
}
