//! The sources of a DSL pipeline. IO joins them by sample into one matrix; DAG-ML lets each
//! step read its source alone, and the model file keeps the schema of each one.
use std::borrow::Cow;
use std::sync::Arc;

use nirs4all_io_core::public_dataset as io;
use serde_json::{json, Value};

use super::dsl_repetitions::one_row_per_sample;
use crate::methods::SourceColumns;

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
        let record = io::normalize_dataset(dataset)?;
        let sources = record["dataset"]["sources"].as_array();
        let sources = sources.ok_or("the dataset has no source")?;
        let name = |source: &Value| source["name"].as_str().unwrap_or_default().to_owned();
        if let [source] = sources.as_slice() {
            return Ok(one(name(source), Cow::Borrowed(dataset)));
        }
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

fn axis(source: &Value) -> Option<Arc<(String, Vec<f64>)>> {
    let axis = source["axes"].get(1)?.as_str()?;
    let unit = source["axis_units"][axis].as_str()?;
    let coordinates = source["axis_coordinates"][axis].as_array()?;
    let coordinates = coordinates.iter().map(Value::as_f64);
    Some(Arc::new((unit.into(), coordinates.collect::<Option<_>>()?)))
}

/// What the columns of new rows are, for an explanation. Empty when only numbers were given.
#[derive(Default)]
pub(crate) struct Columns {
    pub names: Vec<String>,
    /// The unit and the coordinates of one source.
    pub axis: Option<Arc<(String, Vec<f64>)>>,
    /// The first column of each source.
    pub starts: Vec<usize>,
}

/// New rows for a stored model.
pub(crate) struct NewRows {
    pub sample_ids: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub metadata: Value,
    pub warnings: Vec<String>,
    pub columns: Columns,
}

/// Whether two JSON values are the same. `1` and `1.0` are one number.
pub(crate) fn same_content(left: &Value, right: &Value) -> Result<bool, String> {
    Ok(io::canonical_content_bytes(left)? == io::canonical_content_bytes(right)?)
}

/// A normalized dataset with the sources that a model read, in its order and not joined, and
/// one row for each sample when the model read repetitions.
pub(crate) struct AsRead {
    pub record: Value,
    pub warnings: Vec<String>,
}

pub(crate) fn as_read(config: &Value, dataset: &Value) -> Result<AsRead, String> {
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
            if written(new) && written(old) && !same_content(new, old)? {
                return Err(format!(
                    "the {what} of the source `{name}` differ from those of the training"
                ));
            }
        }
    }
    Ok(AsRead {
        record,
        warnings: warnings.unwrap_or_default(),
    })
}

/// The rows of one matrix for the model of `config`, when it reads one source.
pub(crate) fn matrix_rows(
    config: &Value,
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    metadata: Value,
) -> Result<NewRows, String> {
    if let Some(count) = config["repetitions"].as_u64() {
        return Err(format!(
            "this model reads {count} repetition(s) of each sample; give `dataset`, with one row for each repetition and the column that names its sample"
        ));
    }
    if let Some(sources) = config["sources"].as_array() {
        let names = sources.iter().map(|source| &source["name"]);
        return Err(format!(
            "this model reads the sources {}; give `dataset`, with each source by its name",
            json!(names.collect::<Vec<_>>())
        ));
    }
    Ok(NewRows {
        sample_ids,
        x,
        metadata,
        warnings: Vec::new(),
        columns: Columns::default(),
    })
}

/// The rows of `dataset` for the model of `config`.
pub(crate) fn new_rows(config: &Value, dataset: &Value) -> Result<NewRows, String> {
    let AsRead { record, warnings } = as_read(config, dataset)?;
    let sources = record["dataset"]["sources"].as_array();
    let sources = sources.ok_or("the dataset has no source")?;
    let mut columns = Columns {
        axis: sources
            .first()
            .filter(|_| sources.len() == 1)
            .and_then(axis),
        ..Columns::default()
    };
    let mut start = 0;
    for source in sources {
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
        x: serde_json::from_value(read(&raw["sources"][0]["array"]["values"]))
            .map_err(|e| e.to_string())?,
        metadata: read(&raw["metadata"]),
        warnings,
        columns,
    })
}
