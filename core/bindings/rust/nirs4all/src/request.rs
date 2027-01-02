//! What a language asks: fields, and the datasets that they name. A field has a dataset by its
//! number, `{"frame": 0}`, so no text holds a number of the user.
use std::sync::Arc;

use dag_ml_core::NumericMatrix;
use dag_ml_data_crate::frame::Order;
use dag_ml_data_crate::Numbers;
use indexmap::IndexMap;
use nirs4all_io_core::dataset::{row_names, typed_columns, Built, CheckedDataset, Column, Dataset};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::dataset_read::{dataset_of_frame, Given as GivenFrame};
use crate::pipeline_workflow::dsl_sources::{
    checked_metadata, metadata_columns, names_in, numbers_of_new_rows, read_matrix,
};

/// The member of a field that is the number of a dataset.
const FRAME: &str = "frame";

/// The datasets of a request. A clone shares them.
#[derive(Clone, Debug, Default)]
pub struct Datasets(Arc<[Option<Given>]>);

#[derive(Clone, Debug)]
struct Given {
    dataset: CheckedDataset,
    /// What IO told when it read the written form, such as the seed of drawn scans. A language that
    /// makes its dataset before the call tells this by itself.
    told: Vec<String>,
}

impl From<CheckedDataset> for Given {
    fn from(dataset: CheckedDataset) -> Self {
        Self {
            dataset,
            told: Vec::new(),
        }
    }
}

impl Datasets {
    fn at(&self, field: &Value) -> Option<&Given> {
        self.0.get(field[FRAME].as_u64()? as usize)?.as_ref()
    }

    /// The dataset that `field` names.
    ///
    /// # Errors
    /// When it names none.
    pub(crate) fn of(&self, field: &Value) -> Result<&CheckedDataset, String> {
        let found = self.at(field).map(|given| &given.dataset);
        found.ok_or_else(|| "give a dataset, as `nirs4all.dataset(...)` makes it".into())
    }

    /// The dataset that `field` names, or none for a field that is absent or null.
    pub(crate) fn given(&self, field: &Value) -> Result<Option<&CheckedDataset>, String> {
        (!field.is_null()).then(|| self.of(field)).transpose()
    }

    /// What IO told when it read the dataset that `field` names.
    pub(crate) fn told(&self, field: &Value) -> &[String] {
        self.at(field).map_or(&[], |given| &given.told)
    }
}

/// New rows for a model without a dataset: their matrix, and what the user says of each row.
#[derive(Clone, Debug)]
pub struct PlainRows {
    pub x: NumericMatrix,
    /// None when nobody named the rows.
    pub names: Option<Vec<String>>,
    pub metadata: IndexMap<String, Column>,
}

impl PlainRows {
    /// The column `sample_id` of `metadata` names the rows that have no other names.
    fn new(
        x: NumericMatrix,
        names: Option<Vec<String>>,
        metadata: IndexMap<String, Column>,
    ) -> Self {
        let names = names.or_else(|| names_in(&metadata, x.rows));
        Self { x, names, metadata }
    }

    /// Take the list of rows `x`, with `sample_ids` and `metadata`, out of the fields of a call. The
    /// fields keep them beside a `dataset`, and the call refuses them.
    fn written(fields: &mut Value) -> Result<Option<Self>, String> {
        let fields = fields.as_object_mut();
        let Some(fields) = fields.filter(|own| !own.contains_key("dataset")) else {
            return Ok(None);
        };
        let Some(x) = fields.shift_remove("x") else {
            return Ok(None);
        };
        if !x.is_array() {
            return Err("`x` is a list of rows".into());
        }
        let x = read_matrix(&x)?;
        let names = fields.shift_remove("sample_ids").unwrap_or_default();
        let names = Option::<Vec<String>>::deserialize(names);
        let names =
            names.map_err(|_| "`sample_ids` is a list with one name for each row".to_string())?;
        let metadata = fields.shift_remove("metadata").unwrap_or_default();
        let metadata = metadata_columns(&metadata, x.rows)?;
        Ok(Some(Self::new(x, names, metadata)))
    }

    /// The array `x` of a frame, with the columns `row.name` and `metadata.<name>` of its table
    /// `rows`. An array in column order becomes one in row order, and the numbers of another one
    /// stay where they are.
    fn of_frame((frame, mut lent): GivenFrame<'_>) -> Result<Self, String> {
        let one = "the frame of `x` has one array, `x`, and at most one table, `rows`";
        let mut arrays = frame.arrays.into_iter();
        let (Some(array), None) = (arrays.next(), arrays.next()) else {
            return Err(one.into());
        };
        let is_rows = frame.tables.iter().all(|table| table.name == "rows");
        if array.name != "x" || !is_rows || frame.tables.len() > 1 || lent.len() > 1 {
            return Err(one.into());
        }
        let [rows, cols] = array.shape[..] else {
            return Err(format!(
                "the array `x` has {} axes: it has rows and columns",
                array.shape.len()
            ));
        };
        let own = || Some(Numbers::from(array.numbers?.into_owned()));
        let numbers = lent.pop().flatten().or_else(own);
        let mut values = numbers.ok_or("the array `x` has no numbers")?;
        if Some(values.len()) != rows.checked_mul(cols) {
            return Err(format!(
                "the array `x` has not the numbers of its shape [{rows}, {cols}]"
            ));
        }
        if array.order == Order::Column {
            let row = |row| (0..cols).map(move |col| col * rows + row);
            let cells = (0..rows).flat_map(row).map(|at| values[at]);
            values = cells.collect::<Vec<_>>().into();
        }
        let (mut names, mut metadata) = (None, IndexMap::new());
        for (name, cells) in typed_columns(frame.tables)? {
            if cells.len() != rows {
                return Err(format!(
                    "the column `{name}` has {} cells, and `x` has {rows} rows",
                    cells.len()
                ));
            }
            match name.split_once('.') {
                Some(("row", "name")) => {
                    let read = row_names(&cells)?;
                    let read = (0..rows).map(|row| Some(read.text(row)?.to_owned()));
                    let read = read.collect::<Option<Vec<_>>>();
                    names = Some(read.ok_or("`row.name` has a name for each row")?);
                }
                Some(("metadata", label)) => {
                    metadata.insert(label.to_owned(), cells);
                }
                _ => return Err(format!("the rows of `x` have the columns `row.name` and `metadata.<name>`, and no `{name}`")),
            }
        }
        let x = NumericMatrix { values, rows, cols };
        Ok(Self::new(x, names, checked_metadata(metadata, rows)?))
    }

    /// The names of the rows: `predict:1`, `predict:2`... when nobody named them.
    pub(crate) fn names(&self) -> Vec<String> {
        let names = self.names.clone();
        names.unwrap_or_else(|| numbers_of_new_rows(self.x.rows))
    }
}

/// The fields of a call, with its datasets and its new rows.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub fields: Value,
    pub datasets: Datasets,
    /// The rows of a call that gives a matrix and no dataset. No field names them.
    pub rows: Option<PlainRows>,
}

impl Request {
    /// `datasets` are those that `fields` names by their numbers. A dataset in its written form can
    /// also be in `fields`, and new rows as a list `x` with `sample_ids` and `metadata`.
    ///
    /// # Errors
    /// When a written dataset or a written row is wrong.
    pub fn new(mut fields: Value, datasets: Vec<CheckedDataset>) -> Result<Self, String> {
        let rows = PlainRows::written(&mut fields)?;
        let datasets = datasets.into_iter().map(|one| Some(one.into()));
        Self::read(fields, datasets.collect(), rows)
    }

    fn read(
        mut fields: Value,
        mut all: Vec<Option<Given>>,
        rows: Option<PlainRows>,
    ) -> Result<Self, String> {
        read_written(&mut fields, &mut all)?;
        Ok(Self {
            fields,
            datasets: Datasets(all.into()),
            rows,
        })
    }

    /// The fields of a call, with the frames that they name by their numbers. The frame of a field
    /// `x` has new rows: an array `x`, in the order that it says also when it is lent, and, when the
    /// user gives them, a table `rows` with `row.name` and `metadata.<name>`. Every other frame is a
    /// dataset. The second value has the warnings of the datasets.
    ///
    /// # Errors
    /// When a frame is wrong, and for `sample_ids` or `metadata` beside the frame of `x`.
    pub fn of_frames(
        mut fields: Value,
        frames: Vec<GivenFrame<'_>>,
    ) -> Result<(Self, Vec<String>), String> {
        let of_x = fields["x"][FRAME].as_u64().map(|number| number as usize);
        let mut rows = None;
        if of_x.is_none() {
            rows = PlainRows::written(&mut fields)?;
        } else if let Some(fields) = fields.as_object_mut() {
            let beside = ["sample_ids", "metadata"];
            if let Some(name) = beside.iter().find(|name| fields.contains_key(**name)) {
                return Err(format!(
                    "`{name}` is in the frame of `x`, in its table `rows`: leave it out"
                ));
            }
            fields.shift_remove("x");
        }
        let (mut datasets, mut warnings) = (Vec::with_capacity(frames.len()), Vec::new());
        for (number, frame) in frames.into_iter().enumerate() {
            if Some(number) == of_x {
                rows = Some(PlainRows::of_frame(frame)?);
                datasets.push(None);
                continue;
            }
            let built = dataset_of_frame(frame)?;
            warnings.extend(built.warnings);
            datasets.push(Some(built.dataset.check()?.into()));
        }
        if let Some(number) = of_x.filter(|_| rows.is_none()) {
            return Err(format!(
                "`x` names the frame {number}, and the call has {}",
                datasets.len()
            ));
        }
        Ok((Self::read(fields, datasets, rows)?, warnings))
    }

    /// Put `dataset` in the field `name`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn add(&mut self, name: &str, dataset: CheckedDataset) {
        let all = self.datasets.0.iter().cloned();
        self.fields[name] = json!({FRAME: self.datasets.0.len()});
        self.datasets = Datasets(all.chain([Some(dataset.into())]).collect());
    }

    /// The fields of a JSON text, whose datasets are in their written form.
    ///
    /// # Errors
    /// Those of [`Self::new`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn of_json(fields: Value) -> Result<Self, String> {
        Self::new(fields, Vec::new())
    }

    /// A call with the rows of `x`, which nobody named.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn of_rows(x: NumericMatrix) -> Self {
        Self {
            fields: json!({}),
            datasets: Datasets::default(),
            rows: Some(PlainRows::new(x, None, IndexMap::new())),
        }
    }

    /// Another call on `dataset`, in the field `dataset`.
    pub(crate) fn on(mut fields: Map<String, Value>, dataset: &CheckedDataset) -> Self {
        fields.insert("dataset".into(), json!({FRAME: 0}));
        Self {
            fields: fields.into(),
            datasets: Datasets(Arc::new([Some(dataset.clone().into())])),
            rows: None,
        }
    }

    /// The dataset of the field `name`.
    ///
    /// # Errors
    /// When the field names none.
    pub(crate) fn dataset(&self, name: &str) -> Result<&CheckedDataset, String> {
        self.datasets.of(&self.fields[name])
    }
}

/// Put a number in place of each written dataset, and take with it what lies beside it for a run.
fn read_written(value: &mut Value, all: &mut Vec<Option<Given>>) -> Result<(), String> {
    match value {
        Value::Array(items) => items.iter_mut().try_for_each(|item| read_record(item, all)),
        Value::Object(fields) => {
            if fields.get("dataset").is_some_and(is_written) {
                if fields.get("folds") == Some(&json!([])) {
                    return Err("`folds` lists no folds".into());
                }
                let item = Value::Object(std::mem::take(fields));
                all.push(checked(Dataset::from_item(&item)?)?);
                let Value::Object(own) = item else {
                    unreachable!("made of fields");
                };
                *fields = own;
                // The dataset has them now.
                for taken in ["folds", "repetition", "aggregate", "signals"] {
                    fields.remove(taken);
                }
                if let Some(operands) = fields.get_mut("operands").and_then(Value::as_object_mut) {
                    operands.remove("domains");
                }
                fields.insert("dataset".into(), json!({FRAME: all.len() - 1}));
            }
            fields
                .values_mut()
                .try_for_each(|field| read_record(field, all))
        }
        _ => Ok(()),
    }
}

/// The same for a value that can be a written dataset itself, with nothing beside it.
fn read_record(value: &mut Value, all: &mut Vec<Option<Given>>) -> Result<(), String> {
    if !is_written(value) {
        return read_written(value, all);
    }
    all.push(checked(Dataset::from_record(value)?)?);
    *value = json!({FRAME: all.len() - 1});
    Ok(())
}

fn checked(built: Built) -> Result<Option<Given>, String> {
    Ok(Some(Given {
        dataset: built.dataset.check()?,
        told: built.warnings,
    }))
}

fn is_written(value: &Value) -> bool {
    let schema = value["schema"].as_str().unwrap_or_default();
    schema.starts_with("nirs4all.dataset.") && value["dataset"].is_object()
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
