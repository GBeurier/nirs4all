//! The sources of a DSL pipeline. IO joins them by sample into one matrix; DAG-ML lets each
//! step read its source alone, and the model file keeps the schema of each one.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::NumericMatrix;
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use super::dsl_repetitions::one_row_per_sample;
use crate::methods::SourceColumns;
use crate::methods_contracts::N4mManifestMethod;

/// The one source of the joined matrix.
pub(crate) const JOINED: &str = "native_features";

/// The features that a pipeline reads.
pub(crate) struct Features<'a> {
    pub dataset: Cow<'a, Value>,
    pub source_id: String,
    /// Empty for one source.
    pub columns: Vec<SourceColumns>,
    /// The schema of each joined source, for the model file.
    pub schemas: Vec<Value>,
}

impl<'a> Features<'a> {
    /// The source `name`, or every source for an empty name.
    pub(crate) fn of(dataset: &'a Value, name: &str) -> Result<Self, String> {
        let one = |source_id: String, dataset| Self {
            dataset,
            source_id,
            columns: Vec::new(),
            schemas: Vec::new(),
        };
        if !name.is_empty() {
            return Ok(one(name.into(), Cow::Borrowed(dataset)));
        }
        let name = |source: &Value| source["name"].as_str().unwrap_or_default().to_owned();
        if let Some([source]) = dataset["dataset"]["sources"].as_array().map(Vec::as_slice) {
            return Ok(one(name(source), Cow::Borrowed(dataset)));
        }
        let record = io::normalize_dataset(dataset)?;
        let sources = record["dataset"]["sources"].as_array();
        let sources = sources.ok_or("the dataset has no source")?;
        if sources.iter().any(|source| source["name"] == JOINED) {
            return Err(format!(
                "the source name `{JOINED}` is reserved; rename the source"
            ));
        }
        let mut columns = Vec::with_capacity(sources.len());
        let mut schemas = Vec::with_capacity(sources.len());
        for source in sources {
            columns.push(SourceColumns {
                name: name(source),
                columns: io::source_width(source)?,
                axis: axis(source),
            });
            schemas.push(io::public_source_schema(&record, &name(source))?);
        }
        Ok(Self {
            dataset: Cow::Owned(io::join_sources(&record)?),
            source_id: JOINED.into(),
            columns,
            schemas,
        })
    }
}

/// A parameter of the method that is a list of numbers can have one list for each source, as the
/// wavelengths of a resampler: the step keeps the list of the source that it reads.
pub(super) fn take_own_lists(
    method: &N4mManifestMethod,
    params: &mut BTreeMap<String, Value>,
    source: Option<(usize, usize)>,
) -> Result<(), String> {
    for (name, value) in params {
        let kind = method.param(name).map(|param| param.param_type.as_str());
        let lists = match (kind, &*value) {
            (Some("double_array" | "int_array"), Value::Array(lists)) => lists,
            _ => continue,
        };
        if lists.is_empty() || !lists.iter().all(Value::is_array) {
            continue;
        }
        let refused = match source {
            Some((index, count)) if count == lists.len() => {
                *value = lists[index].clone();
                continue;
            }
            Some((_, 1)) => "the dataset has one source: write one list".to_string(),
            Some((_, count)) => {
                format!("the dataset has {count} sources: write one list for each one, or one for all")
            }
            None => "the step reads all the sources joined: write one list, or put the step before the merge of the sources".into(),
        };
        return Err(format!(
            "`{name}` of `{}` has {} lists, and {refused}",
            method.method_id,
            lists.len()
        ));
    }
    Ok(())
}

fn axis(source: &Value) -> Option<Arc<(String, Vec<f64>)>> {
    let axis = source["axes"].get(1)?.as_str()?;
    let unit = source["axis_units"][axis].as_str()?;
    let coordinates = source["axis_coordinates"][axis].as_array()?;
    let coordinates = coordinates.iter().map(Value::as_f64);
    Some(Arc::new((unit.into(), coordinates.collect::<Option<_>>()?)))
}

/// What the columns of new rows are, for an explanation. Empty when only numbers were given.
#[derive(Clone, Default)]
pub(crate) struct Columns {
    pub names: Vec<String>,
    /// The unit and the coordinates of one source.
    pub axis: Option<Arc<(String, Vec<f64>)>>,
    /// The first column of each source.
    pub starts: Vec<usize>,
}

/// New rows for a stored model.
#[derive(Clone)]
pub(crate) struct NewRows {
    pub sample_ids: Vec<String>,
    pub x: NumericMatrix,
    pub metadata: Value,
    pub warnings: Vec<String>,
    pub columns: Columns,
}

/// The numbers of a matrix that JSON gives as a list of rows.
pub(crate) fn read_matrix(rows: &Value) -> Result<NumericMatrix, String> {
    let rows = rows.as_array().ok_or("the matrix is a list of rows")?;
    let mut x = NumericMatrix {
        values: Vec::new(),
        rows: rows.len(),
        cols: 0,
    };
    for row in rows {
        let row = Vec::<f64>::deserialize(row).map_err(|e| e.to_string())?;
        if x.values.is_empty() {
            x.cols = row.len();
            x.values.reserve_exact(x.rows * x.cols);
        }
        if row.len() != x.cols || x.cols == 0 {
            return Err("the rows of the matrix need the same columns, and at least one".into());
        }
        x.values.extend(row);
    }
    Ok(x)
}

/// The rows of `dataset`, with the sources that the model of `config` read, in its order.
pub(crate) fn new_rows(config: &Value, dataset: &Value) -> Result<NewRows, String> {
    let count = config["repetitions"].as_u64().map(|count| count as usize);
    let source_id = config["source_id"].as_str().unwrap_or_default();
    let reshaped = match count {
        Some(_) => one_row_per_sample(dataset, &config["pipeline"]["dsl"], source_id, count)?,
        None => None,
    };
    let warnings = reshaped.as_ref().map(|new| new.warnings.clone());
    let dataset = reshaped.as_ref().map_or(dataset, |new| &new.record);
    let mut record = io::normalize_dataset(dataset)?;
    let given = record["dataset"]["sources"].take();
    let given = given.as_array().ok_or("the dataset has no source")?;
    let find = |name: &Value| given.iter().find(|source| source["name"] == *name);
    let trained = config["sources"].as_array();
    let mut sources = Vec::new();
    if let Some(trained) = trained {
        for schema in trained {
            let name = &schema["name"];
            let source = find(name).ok_or_else(|| {
                format!(
                    "the model reads the source {name}, and the dataset has none with this name"
                )
            })?;
            let (columns, expected) = (io::source_width(source)?, &schema["shape"][1]);
            if json!(columns) != *expected {
                return Err(format!(
                    "the source {name} has {columns} columns; the model was trained on {expected}"
                ));
            }
            sources.push(source.clone());
        }
    } else {
        let name = &config["source_id"];
        let only = given.first().filter(|_| given.len() == 1);
        let source = find(name).or(only).ok_or_else(|| {
            format!("the model reads the source {name}, and the dataset has none with this name")
        })?;
        sources.push(source.clone());
    }
    record["dataset"]["sources"] = json!(sources);
    for schema in trained.into_iter().flatten() {
        let name = schema["name"].as_str().unwrap_or_default();
        let current = io::public_source_schema(&record, name)?;
        for (key, what) in [
            ("feature_names", "names of the columns"),
            ("axis_units", "units"),
            ("axis_coordinates", "coordinates"),
        ] {
            let written = |value: &Value| {
                !value.is_null() && value.as_object().is_none_or(|fields| !fields.is_empty())
            };
            let (new, old) = (&current[key], &schema[key]);
            if written(new) && written(old) && new != old {
                return Err(format!(
                    "the {what} of the source `{name}` differ from those of the training"
                ));
            }
        }
    }
    let mut columns = Columns {
        axis: sources
            .first()
            .filter(|_| sources.len() == 1)
            .and_then(axis),
        ..Columns::default()
    };
    let mut start = 0;
    for source in &sources {
        columns.starts.push(start);
        start += io::source_width(source)?;
    }
    let joined = io::join_sources(&record)?;
    let raw = &joined["dataset"];
    let names = raw["sources"][0]["feature_names"]
        .as_array()
        .into_iter()
        .flatten();
    // IO puts the name of the source before the one of the column.
    let own = |name: &str| match sources.as_slice() {
        [source] => {
            let source = source["name"].as_str().unwrap_or_default();
            let own = name
                .strip_prefix(source)
                .and_then(|name| name.strip_prefix(':'));
            own.unwrap_or(name).to_owned()
        }
        _ => name.to_owned(),
    };
    columns.names = match &columns.axis {
        // Columns without a name have the one of their position.
        Some(axis) if sources[0]["feature_names"].is_null() => {
            axis.1.iter().map(f64::to_string).collect()
        }
        _ => names.filter_map(Value::as_str).map(own).collect(),
    };
    let read = |value: &Value| value.clone();
    Ok(NewRows {
        sample_ids: serde_json::from_value(read(&raw["sample_ids"])).map_err(|e| e.to_string())?,
        x: read_matrix(&raw["sources"][0]["array"]["values"])?,
        metadata: read(&raw["metadata"]),
        warnings: warnings.unwrap_or_default(),
        columns,
    })
}
