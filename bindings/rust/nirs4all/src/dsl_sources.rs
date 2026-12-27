//! The sources of a DSL pipeline. IO joins them by sample into one matrix; DAG-ML lets each
//! step read its source alone, and the model file keeps the schema of each one.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use dag_ml_core::{sources_read, GraphSpec, NumericMatrix, DSL_SOURCES_METADATA_KEY};
use nirs4all_io_core::bands::{self, take_training_bands, unchecked_bands};
use nirs4all_io_core::dataset_rows::UNNAMED_SOURCE;
use nirs4all_io_core::public_dataset as io;
use nirs4all_io_core::series::is_series;
use nirs4all_io_core::source_scans::SAMPLE;
use nirs4all_io_core::training_record::partitions;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::dsl_repetitions::one_row_per_sample;
use super::dsl_series::tables;
use crate::methods::{NativePipelineRecipe, SourceColumns};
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
    /// The samples that each source lacks.
    pub absent: BTreeMap<String, BTreeSet<String>>,
    /// The sources without a row of a training sample. A sample can have several rows.
    pub lacked: Vec<String>,
    /// The sources that no step can read, each with the reason: without the column of
    /// [`SourceColumns::presence`], those that lack samples.
    pub refused: Vec<(String, String)>,
    /// The sources that lack samples, in words.
    pub warnings: Vec<String>,
}

impl<'a> Features<'a> {
    /// The source `name`, or every source for an empty name. `presence` adds the column of
    /// [`SourceColumns::presence`] to each one of several.
    pub(crate) fn of(dataset: &'a Value, name: &str, presence: bool) -> Result<Self, String> {
        let one = |source_id: String, dataset| Self {
            dataset,
            source_id,
            columns: Vec::new(),
            schemas: Vec::new(),
            absent: BTreeMap::new(),
            lacked: Vec::new(),
            refused: Vec::new(),
            warnings: Vec::new(),
        };
        if !name.is_empty() {
            return Ok(one(name.into(), Cow::Borrowed(dataset)));
        }
        let name = |source: &Value| source["name"].as_str().unwrap_or_default().to_owned();
        if let Some([source]) = dataset["dataset"]["sources"].as_array().map(Vec::as_slice) {
            let count = |ids: &Value| ids.as_array().map_or(0, Vec::len);
            let rows = count(&dataset["dataset"]["sample_ids"]);
            let whole = [0, rows].contains(&count(&source["sample_ids"]))
                && io::absent_samples(source).is_empty();
            let rank = source["array"]["shape"].as_array().map_or(0, Vec::len);
            if rank <= 2 && !io::is_table(source) && whole && !presence {
                return Ok(one(name(source), Cow::Borrowed(dataset)));
            }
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
        let mut absent = BTreeMap::new();
        for source in sources {
            let lacking = io::absent_samples(source).into_iter().map(str::to_owned);
            absent.insert(name(source), lacking.collect());
            io::source_width(source)?;
            let schema = io::public_source_schema(&record, &name(source))?;
            let read = SourceColumns::of_schema(&schema, presence);
            let read = read.ok_or("a source has no name or no shape")?;
            columns.push(SourceColumns {
                axis: axis(source).filter(|_| read.form.is_none()),
                ..read
            });
            schemas.push(schema);
        }
        let samples = samples_of(&record, sources);
        let refused = sources.iter().filter(|_| !presence);
        let refused = refused.filter_map(|one| Some((name(one), io::incomplete_source(one)?)));
        let refused = refused.collect::<Vec<_>>();
        let joined = match refused.is_empty() {
            true => join(&record, presence)?,
            false => {
                // Only a step that reads such a source needs these rows, which are 0 here.
                let mut filled = record.clone();
                for source in filled["dataset"]["sources"]
                    .as_array_mut()
                    .into_iter()
                    .flatten()
                {
                    let rows = source["presence_mask"]["values"].as_array_mut();
                    rows.into_iter()
                        .flatten()
                        .for_each(|row| *row = json!(true));
                }
                join(&filled, presence)?
            }
        };
        Ok(Self {
            dataset: Cow::Owned(joined),
            source_id: match sources.as_slice() {
                [source] => name(source),
                _ => JOINED.into(),
            },
            columns,
            schemas,
            absent,
            lacked: {
                let trained = Vec::from_iter(partitions(&record).map(|part| part != "test"));
                let trained = |row: usize| trained.get(row) != Some(&false);
                let lacks = |source: &&Value| !lacking(&samples, source, &trained).0.is_empty();
                sources.iter().filter(lacks).map(name).collect()
            },
            warnings: match presence {
                true => incomplete(&samples, sources, None),
                false => Vec::new(),
            },
            refused,
        })
    }

    /// Refuse a source that no step can read when the run reads it: it is one of `read`, or it is
    /// no source of the joined matrix, as the one that a step fits against.
    pub(crate) fn check_read(&self, read: &BTreeSet<&str>) -> Result<(), String> {
        let is_joined = |name: &str| self.columns.iter().any(|source| source.name == name);
        let is_read = |name: &str| read.contains(name) || !is_joined(name);
        let mut refused = self.refused.iter().filter(|(name, _)| is_read(name));
        refused
            .next()
            .map_or(Ok(()), |(_, reason)| Err(reason.clone()))
    }
}

/// The source that the steps read, and the one that they fit against, when `reference`, a
/// `target_source`, is the position of the second one.
pub(super) fn paired_sources<'a>(
    dataset: &'a Value,
    reference: &Value,
) -> Option<(&'a str, &'a str)> {
    let sources = dataset["dataset"]["sources"].as_array()?;
    let [first, second] = sources.as_slice() else {
        return None;
    };
    let (read, reference) = match reference.as_u64()? {
        0 => (second, first),
        1 => (first, second),
        _ => return None,
    };
    Some((read["name"].as_str()?, reference["name"].as_str()?))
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

/// All the sources as one matrix, [`JOINED`]. A source alone keeps its name.
fn join(record: &Value, presence: bool) -> Result<Value, String> {
    let mut joined = io::join_sources(record, presence)?;
    if let Some([source]) = record["dataset"]["sources"].as_array().map(Vec::as_slice) {
        joined["dataset"]["sources"][0]["name"] = source["name"].clone();
    }
    Ok(joined)
}

/// The sample of each row of a normalized record. A row is a sample, or one scan of a sample when
/// each row belongs to one of several sources (`join: rows`).
fn samples_of<'a>(record: &'a Value, sources: &[Value]) -> Vec<&'a str> {
    let data = &record["dataset"];
    let ids = data["sample_ids"].as_array().map_or(&[][..], Vec::as_slice);
    let has = |source: &Value, row: usize| source["presence_mask"]["values"][row] == true;
    let one = |row: usize| sources.iter().filter(|source| has(source, row)).count() == 1;
    let scans = data["metadata"][SAMPLE].as_array();
    let scans = scans.filter(|_| sources.len() > 1 && (0..ids.len()).all(one));
    let samples = scans.map_or(ids, Vec::as_slice).iter();
    samples
        .map(|name| name.as_str().unwrap_or_default())
        .collect()
}

/// Which of `samples` have no row in `source`, and how many there are. `of` chooses the rows.
fn lacking<'a>(
    samples: &[&'a str],
    source: &Value,
    of: &dyn Fn(usize) -> bool,
) -> (Vec<&'a str>, usize) {
    let present = source["presence_mask"]["values"].as_array();
    let present = |row: usize| present.is_none_or(|cells| cells[row] == true);
    let rows = || samples.iter().enumerate().filter(|(row, _)| of(*row));
    let seen = rows().filter(|(row, _)| present(*row));
    let seen = seen.map(|(_, name)| *name).collect::<BTreeSet<_>>();
    let mut all = BTreeSet::new();
    let absent = rows().map(|(_, name)| *name);
    let absent = absent.filter(|name| all.insert(*name) && !seen.contains(name));
    let absent = absent.collect();
    (absent, all.len())
}

/// The sources that lack samples, in words. `lacked` are those that lacked some in the training.
fn incomplete(samples: &[&str], sources: &[Value], lacked: Option<&Vec<Value>>) -> Vec<String> {
    let words = |source: &Value| {
        let (absent, count) = lacking(samples, source, &|_| true);
        let shown = absent.iter().take(5).copied().collect::<Vec<_>>();
        let more = if absent.len() > shown.len() {
            ", ..."
        } else {
            ""
        };
        let new = match lacked.is_some_and(|lacked| !lacked.contains(&source["name"])) {
            true => ". Every training sample had this source, so the model did not learn what its absence means",
            false => "",
        };
        (!absent.is_empty()).then(|| {
            format!(
                "the source {} has no row for {} of {count} samples ({}{more}): their values are 0, and one more column says which samples it has{new}",
                source["name"],
                absent.len(),
                shown.join(", ")
            )
        })
    };
    sources.iter().filter_map(words).collect()
}

/// The unit and the coordinates of the columns of a source, or of its schema.
pub(crate) fn axis(source: &Value) -> Option<Arc<(String, Vec<f64>)>> {
    let axis = source["axes"].get(1)?.as_str()?;
    let unit = source["axis_units"][axis].as_str()?;
    let coordinates = source["axis_coordinates"][axis].as_array()?;
    let coordinates = coordinates.iter().map(Value::as_f64);
    Some(Arc::new((unit.into(), coordinates.collect::<Option<_>>()?)))
}

/// The steps that read positions in the names of the columns, whose unit nobody gave.
pub(super) fn positions_without_unit<'a>(
    graph: &GraphSpec,
    method: impl Fn(&str) -> Option<&'a N4mManifestMethod>,
    sources: &Value,
) -> BTreeSet<String> {
    let mut notices = BTreeSet::new();
    for node in &graph.nodes {
        let id = node.params.get(dag_ml_core::ESTIMATOR_METHOD_PARAM);
        let Some(id) = id.and_then(Value::as_str) else {
            continue;
        };
        let unit = node.params.get("axis_unit");
        if !method(id).is_some_and(|method| crate::methods::reads_positions(method, unit)) {
            continue;
        }
        // A view has the name of its source before `/`.
        let read = node.metadata.get(DSL_SOURCES_METADATA_KEY);
        let read = read.and_then(Value::as_array);
        for source in sources.as_array().into_iter().flatten() {
            let name = source["name"].as_str().unwrap_or_default();
            let of_source = |view: &Value| {
                let view = view.as_str().unwrap_or_default();
                view == name || view.starts_with(&format!("{name}/"))
            };
            if read.is_some_and(|views| !views.iter().any(of_source)) || axis(source).is_some() {
                continue;
            }
            let names = source["feature_names"].as_array().into_iter().flatten();
            let names = names.filter_map(Value::as_str).map(str::to_owned);
            let names = names.collect::<Vec<_>>();
            if bands::band_positions(&names).is_none() {
                continue;
            }
            let step = id.rsplit(['.', ':']).next().unwrap_or(id);
            notices.insert(format!(
                "the source `{name}` has no unit for its axis: `{step}` reads the positions `{}` to `{}` in the names of the columns, and its parameters are in the same unit. Give the unit, in `header_unit` or in `axis_units` of a record, to have it checked and converted",
                names[0],
                names[names.len() - 1]
            ));
        }
    }
    notices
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
    /// Whether nobody named the rows.
    pub numbered_rows: bool,
    /// The independent unit of each row, when the dataset names them.
    pub units: Option<Vec<String>>,
    /// The group of each row, when the dataset names them.
    pub groups: Option<Vec<String>>,
    pub x: NumericMatrix,
    pub metadata: Value,
    pub warnings: Vec<String>,
    pub columns: Columns,
}

/// The names that a request gives to the `count` rows of its matrix: `sample_ids`, or else the
/// column `sample_id` of `metadata`, as IO reads it in a dataset.
pub(crate) fn given_names(rows: &Value, count: usize) -> Option<Value> {
    let given = rows.get("sample_ids").filter(|names| !names.is_null());
    given.cloned().or_else(|| {
        let column = "sample_id".to_string();
        let cells = rows.get("metadata")?.get(&column)?.clone();
        let mut metadata = Map::from_iter([(column.clone(), cells)]);
        let (names, _) = io::name_samples(&mut metadata, &[column], count);
        names.map(|names| json!(names))
    })
}

/// The names of new rows that nobody named: `predict:1`, `predict:2`...
pub(crate) fn numbers_of_new_rows(count: usize) -> Vec<String> {
    (1..=count).map(|row| format!("predict:{row}")).collect()
}

/// The names of the `count` rows of the matrix of a request, given or not.
pub(crate) fn names_of_new_rows(rows: &Value, count: usize) -> Value {
    given_names(rows, count).unwrap_or_else(|| json!(numbers_of_new_rows(count)))
}

/// The numbers of a matrix that JSON gives as a list of rows. `null` is a missing value.
pub(crate) fn read_matrix(rows: &Value) -> Result<NumericMatrix, String> {
    let rows = rows.as_array().ok_or("the matrix is a list of rows")?;
    let mut x = NumericMatrix {
        values: Vec::new(),
        rows: rows.len(),
        cols: 0,
    };
    for row in rows {
        let row = Vec::<Option<f64>>::deserialize(row).map_err(|e| e.to_string())?;
        if x.values.is_empty() {
            x.cols = row.len();
            x.values.reserve_exact(x.rows * x.cols);
        }
        if row.len() != x.cols || x.cols == 0 {
            return Err("the rows of the matrix need the same columns, and at least one".into());
        }
        x.values
            .extend(row.into_iter().map(|cell| cell.unwrap_or(f64::NAN)));
    }
    Ok(x)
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
    presence: bool,
}

impl AsRead {
    pub(crate) fn joined(&self) -> Result<Value, String> {
        join(&self.record, self.presence)
    }
}

/// The key of a model with the sources that lacked a training sample.
pub(crate) const LACKED: &str = "lacked";

/// The key of a model with the source that its steps were fitted against, which new rows do not
/// need.
pub(super) const REFERENCE: &str = "reference";

/// The key of a source of a model that no step of its graph reads.
const UNREAD: &str = "unread";

/// The configuration of a model, where each source that no step of `graph` reads is marked: a
/// model of one source predicts new rows without the other ones.
pub(crate) fn with_unread(mut config: Value, graph: &GraphSpec) -> Value {
    let name = |schema: &Value| schema["name"].as_str().unwrap_or_default().to_owned();
    let sources = config["sources"].as_array_mut();
    let sources = sources.map_or(&mut [][..], Vec::as_mut_slice);
    let names = sources.iter().map(name).collect::<Vec<_>>();
    let read = sources_read(graph, &names);
    for schema in sources {
        if !read.contains(&*name(schema)) {
            schema[UNREAD] = json!(true);
        }
    }
    config
}

/// Zeros for a source that no step reads. A table of words has none.
fn zeros(schema: &Value, sample_ids: &Value) -> Option<Value> {
    let shape = schema["shape"]
        .as_array()
        .filter(|_| !io::is_table(schema))?;
    let lengths = shape.iter().skip(1).map(Value::as_u64);
    let lengths = lengths.collect::<Option<Vec<_>>>()?;
    let zeros = |values: Value, length: &u64| json!(vec![values; *length as usize]);
    let row = lengths.iter().rev().fold(json!(0.0), zeros);
    let rows = sample_ids.as_array()?.len() as u64;
    let mut source = schema.clone();
    let fields = source.as_object_mut()?;
    fields.retain(|key, _| !["shape", "dtype", UNREAD].contains(&key.as_str()));
    source["sample_ids"] = sample_ids.clone();
    let shape = [&[rows][..], &lengths].concat();
    source["array"] =
        json!({"dtype": schema["dtype"], "values": zeros(row, &rows), "shape": shape});
    Some(source)
}

/// Whether the source `given`, alone in its dataset, is the one that the model of `config` reads
/// whatever its name. For a model of two instruments, a name says which one it is.
fn is_any_name_read(config: &Value, given: &Value) -> bool {
    let linear = || {
        let recipe = NativePipelineRecipe::deserialize(&config["pipeline"]).ok();
        recipe.is_some_and(|recipe| recipe.target_source() != Ok(None))
    };
    let reference = &config[REFERENCE];
    if reference.is_null() && !linear() {
        return true;
    }
    given["name"] == UNNAMED_SOURCE && given["name"] != *reference
}

/// The schema that the training of `config` had for `source`, the `only` one of its dataset or not.
fn trained_schema<'a>(
    config: &'a Value,
    signed: &'a Value,
    source: &Value,
    only: bool,
) -> Option<&'a Value> {
    let only = only && is_any_name_read(config, source);
    let schema = match (config["sources"].as_array(), config["repetitions"].as_u64()) {
        // The scans of the only source all have its bands.
        (Some(trained), Some(count)) if trained.len() as u64 == count => {
            trained.first().filter(|_| only)
        }
        (Some(trained), _) => trained.iter().find(|s| s["name"] == source["name"]),
        (None, _) => Some(signed).filter(|_| only || source["name"] == config["source_id"]),
    };
    schema.filter(|schema| !schema.is_null() && schema[UNREAD] != true)
}

/// The columns of each source of `given` that hold the bands of a training, in its order, and
/// the warnings. The training is a `model`, or the sources `trained` of a dataset. The sources
/// need no values: `name`, `axes`, `shape`, `feature_names`, `axis_units`, `axis_coordinates`.
/// Both can also be the record of a dataset.
pub fn training_columns(request: &Value) -> Result<Value, String> {
    let described = |data: &Value| {
        let sources = data["dataset"]["sources"].as_array();
        let sources = sources.map(|sources| {
            Value::from_iter(sources.iter().map(|source| {
                json!({
                    "name": source["name"], "axes": source["axes"],
                    "shape": source["array"]["shape"], "feature_names": source["feature_names"],
                    "axis_units": source["axis_units"],
                    "axis_coordinates": source["axis_coordinates"],
                })
            }))
        });
        sources.unwrap_or_else(|| data.clone())
    };
    let given = described(&request["given"]);
    let given = given.as_array();
    let given = given.ok_or("`given` is a dataset or the list of its sources")?;
    let model = request.get("model");
    let config = match model {
        Some(model) => model["config"].clone(),
        None => json!({"sources": described(&request["trained"])}),
    };
    let campaign = model.map(|model| &model["package"]["template"]["campaign"]);
    let signed = campaign.map_or(&Value::Null, |c| &c["metadata"]["raw_source_schema"]);
    let (mut columns, mut warnings) = (Vec::new(), Vec::new());
    for source in given {
        let schema = trained_schema(&config, signed, source, given.len() == 1);
        // A source that the model does not read keeps its columns.
        let read = bands::training_columns(source, schema.unwrap_or(source))?;
        columns.push(read.0);
        warnings.extend(read.1);
    }
    Ok(json!({"columns": columns, "warnings": warnings}))
}

/// `dataset`, normalized, whose sources have the bands of the training of `config`, and what the
/// user has to know. `signed` is the schema of the only source that the model reads.
pub(crate) fn with_training_bands(
    config: &Value,
    signed: &Value,
    dataset: &Value,
) -> Result<(Value, Vec<String>), String> {
    let mut record = io::normalize_dataset(dataset)?;
    let sources = record["dataset"]["sources"].as_array_mut();
    let sources = sources.ok_or("the dataset has no source")?;
    let only = sources.len() == 1;
    let mut warnings = Vec::new();
    // A series has no bands.
    for source in sources.iter_mut().filter(|source| !is_series(source)) {
        if let Some(schema) = trained_schema(config, signed, source, only) {
            warnings.extend(take_training_bands(source, schema)?);
        }
    }
    Ok((record, warnings))
}

/// The sources of `dataset` that the model of `config` reads, with the bands of its training.
/// `signed` is the schema of its only source.
pub(crate) fn as_read(config: &Value, signed: &Value, dataset: &Value) -> Result<AsRead, String> {
    let dataset = tables(dataset, config)?;
    let (mut record, mut warnings) = with_training_bands(config, signed, &dataset)?;
    let count = config["repetitions"].as_u64().map(|count| count as usize);
    let source_id = config["source_id"].as_str().unwrap_or_default();
    if count.is_some() {
        let dsl = &config["pipeline"]["dsl"];
        if let Some(reshaped) = one_row_per_sample(&record, dsl, source_id, count)? {
            warnings.extend(reshaped.warnings);
            record = io::normalize_dataset(&reshaped.record)?;
        }
    }
    let presence = config["presence"] == true;
    let given = record["dataset"]["sources"].take();
    let given = given.as_array().ok_or("the dataset has no source")?;
    let find = |name: &Value| given.iter().find(|source| source["name"] == *name);
    let trained = config["sources"].as_array();
    let mut sources = Vec::new();
    if let Some(trained) = trained {
        for schema in trained {
            let name = &schema["name"];
            if schema[UNREAD] == true {
                if let Some(source) = zeros(schema, &record["dataset"]["sample_ids"]) {
                    sources.push(source);
                    continue;
                }
            }
            let source = find(name).ok_or_else(|| no_source(name, given, config))?;
            io::source_width(source)?;
            let mut source = source.clone();
            warnings.extend(take_training_bands(&mut source, schema)?);
            let shape = |of: &Value| {
                let lengths = of.as_array().into_iter().flatten().skip(1);
                lengths.cloned().collect::<Vec<_>>()
            };
            let given = shape(&source["array"]["shape"]);
            let expected = shape(&schema["shape"]);
            if given != expected {
                let text = |shape: &[Value]| {
                    let lengths = shape.iter().map(Value::to_string);
                    lengths.collect::<Vec<_>>().join(" x ")
                };
                return Err(format!(
                    "the source {name} has {} columns; the model was trained on {}",
                    text(&given),
                    text(&expected)
                ));
            }
            if io::is_table(&source) && !io::is_table(schema) {
                return Err(format!(
                    "the source {name} has words or empty cells; the model was trained on numbers"
                ));
            }
            sources.push(source);
        }
    } else {
        let name = &config["source_id"];
        let only = given.first().filter(|_| given.len() == 1);
        let only = only.filter(|only| is_any_name_read(config, only));
        let source = find(name)
            .or(only)
            .ok_or_else(|| no_source(name, given, config))?;
        sources.push(source.clone());
    }
    if presence {
        warnings.extend(incomplete(
            &samples_of(&record, given),
            &sources,
            config[LACKED].as_array(),
        ));
    }
    record["dataset"]["sources"] = json!(sources);
    for schema in trained.into_iter().flatten() {
        let name = schema["name"].as_str().unwrap_or_default();
        same_variables(&record, name, schema)?;
    }
    Ok(AsRead {
        record,
        warnings,
        presence,
    })
}

/// The refusal of new rows, `given`, without the source `name` of the model of `config`.
fn no_source(name: &Value, given: &[Value], config: &Value) -> String {
    let names = given.iter().map(|source| match &source["name"] {
        name if *name == config[REFERENCE] => format!("{name}, which the model was fitted against"),
        name => name.to_string(),
    });
    format!(
        "the model reads the source {name}, and the dataset has none with this name: it has {}",
        names.collect::<Vec<_>>().join(" and ")
    )
}

/// Refuse a source with other columns than those of the training, `schema`.
fn same_variables(record: &Value, name: &str, schema: &Value) -> Result<(), String> {
    let current = io::public_source_schema(record, name)?;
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
    Ok(())
}

/// How `cols` columns without names spread over the `sources` of a model: the width of each one,
/// and whether the matrix has its columns. The matrix holds all the sources side by side, in the
/// order of the training, or the only source that the model reads.
fn layout(sources: &[Value], cols: usize) -> Result<Vec<(usize, bool)>, String> {
    let read = |source: &&Value| source[UNREAD] != true;
    let names = Vec::from_iter(sources.iter().filter(read).map(|source| &source["name"]));
    let width = |schema| SourceColumns::of_schema(schema, false).map(|source| source.columns);
    let widths = sources.iter().map(width).collect::<Option<Vec<_>>>();
    let refused = |what: String| {
        let names = json!(names);
        format!("this model reads the sources {names}{what}; give a dataset with each source by its name")
    };
    let widths = widths.ok_or_else(|| refused(", and one is a series".into()))?;
    let spread = |given: &dyn Fn(&Value) -> bool| {
        let spread = widths.iter().zip(sources);
        let spread = Vec::from_iter(spread.map(|(width, source)| (*width, given(source))));
        let given = spread.iter().filter(|(_, given)| *given);
        let total = given.map(|(width, _)| width).sum::<usize>();
        (total == cols).then_some(spread)
    };
    let alone = names.len() == 1;
    if let Some(alone) = spread(&|source| source[UNREAD] != true).filter(|_| alone) {
        return Ok(alone);
    }
    if sources.iter().any(io::is_table) {
        return Err(refused(", and a matrix holds no words".into()));
    }
    spread(&|_| true).ok_or_else(|| {
        let widths = widths.iter().map(usize::to_string);
        let widths = widths.collect::<Vec<_>>().join(" + ");
        refused(format!(
            ", and the matrix has {cols} columns where the sources of the training have {widths}"
        ))
    })
}

/// The joined matrix of the `sources` of a model from the columns of [`layout`], and where
/// each source starts. A source that is not given holds zeros: no step reads it. With `presence`,
/// each source ends with its column of 1.
fn joined_matrix(
    sources: &[Value],
    presence: bool,
    x: NumericMatrix,
) -> Result<(NumericMatrix, Vec<usize>), String> {
    let layout = layout(sources, x.cols)?;
    let starts = layout.iter().scan(0, |next, (width, _)| {
        let start = *next;
        *next += width + usize::from(presence);
        Some(start)
    });
    let starts = starts.collect();
    if !presence && layout.iter().all(|(_, given)| *given) {
        return Ok((x, starts));
    }
    let cols = layout
        .iter()
        .map(|(width, _)| width + usize::from(presence));
    let cols = cols.sum::<usize>();
    let mut values = Vec::with_capacity(x.rows * cols);
    for mut row in x.values.chunks(x.cols) {
        for (width, given) in &layout {
            if *given {
                let (own, rest) = row.split_at(*width);
                values.extend_from_slice(own);
                row = rest;
            } else {
                values.resize(values.len() + width, 0.0);
            }
            values.extend(presence.then_some(1.0));
        }
    }
    let x = NumericMatrix {
        values,
        cols,
        rows: x.rows,
    };
    Ok((x, starts))
}

/// The sources of a dataset record from `rows`, whose columns are those of [`layout`]. A source
/// with bands has no labels here, so the reader of the record warns that nobody can check them.
pub(crate) fn sources_of_rows(
    schemas: &[Value],
    rows: &[Value],
    sample_ids: &Value,
) -> Result<Vec<Value>, String> {
    fn nested(cells: &[Value], lengths: &[usize]) -> Value {
        match lengths {
            [] | [_] => json!(cells),
            [_, inner @ ..] => {
                let parts = cells.chunks(inner.iter().product::<usize>().max(1));
                parts.map(|part| nested(part, inner)).collect()
            }
        }
    }
    let rows = rows.iter().map(|row| row.as_array().map(Vec::as_slice));
    let rows = rows.collect::<Option<Vec<_>>>();
    let rows = rows.ok_or("the matrix is a list of rows")?;
    let cols = rows.first().map_or(0, |row| row.len());
    if rows.iter().any(|row| row.len() != cols) {
        return Err("the rows of the matrix need the same columns".into());
    }
    let mut start = 0;
    let mut sources = Vec::new();
    for (schema, (width, given)) in schemas.iter().zip(layout(schemas, cols)?) {
        let mut source = match given {
            true => schema.clone(),
            false => zeros(schema, sample_ids).ok_or("a source that no step reads has words")?,
        };
        if given {
            let lengths = schema["shape"].as_array().into_iter().flatten().skip(1);
            let lengths = lengths.filter_map(Value::as_u64).map(|n| n as usize);
            let lengths = lengths.collect::<Vec<_>>();
            let own = rows.iter().map(|row| &row[start..start + width]);
            let own = own.map(|cells| nested(cells, &lengths)).collect::<Value>();
            let shape = [&[rows.len()][..], &lengths].concat();
            let fields = source.as_object_mut().ok_or("a source has no schema")?;
            fields.retain(|key, _| !["shape", "dtype", UNREAD].contains(&key.as_str()));
            source["sample_ids"] = sample_ids.clone();
            source["array"] = json!({"dtype": schema["dtype"], "shape": shape, "values": own});
            if unchecked_bands("", schema).is_some() {
                source["feature_names"] = Value::Null;
                source["axis_units"] = json!({});
                source["axis_coordinates"] = json!({});
            }
            start += width;
        }
        sources.push(source);
    }
    Ok(sources)
}

/// Why a model that reads the repetitions of a sample refuses a matrix.
pub(crate) fn several_repetitions(count: u64) -> String {
    format!(
        "this model reads {count} repetition(s) of each sample; give `dataset`, with one row for each repetition and the column that names its sample"
    )
}

/// The rows of one matrix for the model of `config`, with the columns of [`layout`]. A matrix has
/// no names, so a warning says when the model has bands, `signed`, that nobody can check.
pub(crate) fn matrix_rows(
    config: &Value,
    signed: &Value,
    sample_ids: Vec<String>,
    x: NumericMatrix,
    metadata: Value,
) -> Result<NewRows, String> {
    if let Some(count) = config["repetitions"].as_u64() {
        return Err(several_repetitions(count));
    }
    let unchecked = |source: &Value, schema: &Value| {
        unchecked_bands(source.as_str().unwrap_or_default(), schema)
    };
    let mut columns = Columns::default();
    let (x, warnings) = match config["sources"].as_array() {
        Some(sources) => {
            let (x, starts) = joined_matrix(sources, config["presence"] == true, x)?;
            columns.starts = starts;
            let read = sources.iter().filter(|source| source[UNREAD] != true);
            let warnings = read.filter_map(|source| unchecked(&source["name"], source));
            (x, warnings.collect())
        }
        None => (x, Vec::from_iter(unchecked(&config["source_id"], signed))),
    };
    Ok(NewRows {
        sample_ids,
        numbered_rows: false,
        units: None,
        groups: None,
        x,
        metadata,
        warnings,
        columns,
    })
}

/// The rows of `dataset` for the model of `config`. `signed` is the schema of its only source.
pub(crate) fn new_rows(config: &Value, signed: &Value, dataset: &Value) -> Result<NewRows, String> {
    let read = as_read(config, signed, dataset)?;
    let joined = read.joined()?;
    let sources = read.record["dataset"]["sources"].as_array();
    let sources = sources.ok_or("the dataset has no source")?;
    if let (None, [source]) = (config.get("sources"), sources.as_slice()) {
        let name = source["name"].as_str().unwrap_or_default();
        same_variables(&read.record, name, signed)?;
    }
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
        start += io::source_width(source)? + usize::from(read.presence);
    }
    let raw = &joined["dataset"];
    let groups = raw["groups"]["values"].as_array();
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
    Ok(NewRows {
        sample_ids: Deserialize::deserialize(&raw["sample_ids"])
            .map_err(|e: serde_json::Error| e.to_string())?,
        numbered_rows: super::dsl_rows::are_numbered(&joined),
        units: Deserialize::deserialize(&raw["independent_unit_ids"])
            .map_err(|e: serde_json::Error| e.to_string())?,
        groups: groups.and_then(|groups| groups.iter().map(io::metadata_text).collect()),
        x: read_matrix(&raw["sources"][0]["array"]["values"])?,
        metadata: raw["metadata"].clone(),
        warnings: read.warnings,
        columns,
    })
}
