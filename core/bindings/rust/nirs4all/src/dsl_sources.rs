//! The sources of a DSL pipeline. They stay apart in the dataset, and a run reads their columns
//! side by side. DAG-ML lets each step read its source alone, and the model file keeps the schema
//! of each one.
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;
use std::sync::Arc;

use dag_ml_core::{sources_read, GraphSpec, Matrix, NumericMatrix};
use dag_ml_data_crate::Codes;
use indexmap::IndexMap;
use nirs4all_io_core::dataset::{
    self, matrix_of, name_samples, unchecked_bands, undeclared_positions, Axis, Cell,
    CheckedDataset, Column, Dataset, Joined, Source, SourceSchema, SAMPLE,
};
use nirs4all_io_core::dataset_rows::UNNAMED_SOURCE;
use nirs4all_io_dagml::ReadSources;
use serde::Deserialize;
use serde_json::{json, Value};

use super::dsl_repetitions::{one_row_per_sample, sources_before};
use super::dsl_series::tables;
use crate::methods::SourceColumns;
use crate::methods_contracts::N4mManifestMethod;
use crate::request::Request;
use crate::trained::Trained;

/// What DAG-ML calls the columns of several sources.
pub(crate) const JOINED: &str = "native_features";

/// The features that a pipeline reads.
pub(crate) struct Features {
    /// A table with words also has them in metadata columns: see [`side_by_side`].
    pub dataset: CheckedDataset,
    /// The only source, or [`JOINED`].
    pub source_id: String,
    pub read: ReadSources,
    /// Empty for one source of numbers.
    pub columns: Vec<SourceColumns>,
    /// The schema of each of `columns`, for the model file.
    pub schemas: Vec<SourceSchema>,
    /// The rows that each of `columns` lacks.
    pub absent: Vec<Vec<u32>>,
    /// The sources without a row of a training sample. A sample can have several rows.
    pub lacked: Vec<String>,
    /// The sources that no step can read, each with the reason: without the column of
    /// [`SourceColumns::presence`], those that lack samples.
    pub refused: Vec<(String, String)>,
    /// The sources that lack samples, in words.
    pub warnings: Vec<String>,
}

impl Features {
    /// The source `name`, or every source for an empty name. `presence` adds the column of
    /// [`SourceColumns::presence`] to each one of several.
    pub(crate) fn of(dataset: &CheckedDataset, name: &str, presence: bool) -> Result<Self, String> {
        let sources = &dataset.sources;
        if !name.is_empty() {
            let place = sources.iter().position(|source| *source.name == *name);
            let place = place.ok_or("Unknown selected source")?;
            if !is_whole_matrix(&sources[place]) {
                return Err("Dense workflow requires a complete numeric rank-2 source".into());
            }
            return Ok(Self::of_places(dataset, vec![place], false));
        }
        match sources.as_slice() {
            [only] if is_whole_matrix(only) && !presence => {
                Ok(Self::of_places(dataset, vec![0], false))
            }
            _ => Self::of_all(dataset, presence),
        }
    }

    /// The sources at these places, without what their columns are.
    fn of_places(dataset: &CheckedDataset, places: Vec<usize>, presence: bool) -> Self {
        let read = read_sources(dataset, places, presence);
        Self {
            dataset: dataset.clone(),
            source_id: read.name.clone(),
            read,
            columns: Vec::new(),
            schemas: Vec::new(),
            absent: Vec::new(),
            lacked: Vec::new(),
            refused: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn of_all(dataset: &CheckedDataset, presence: bool) -> Result<Self, String> {
        let sources = &dataset.sources;
        if sources.iter().any(|source| *source.name == *JOINED) {
            return Err(format!(
                "the source name `{JOINED}` is reserved; rename the source"
            ));
        }
        let mut columns = Vec::with_capacity(sources.len());
        let mut schemas = Vec::with_capacity(sources.len());
        for source in sources {
            source.columns()?;
            let schema = source.schema();
            let read = SourceColumns::of_schema(&schema, presence);
            let read = read.ok_or("a source has no name or no shape")?;
            columns.push(SourceColumns {
                axis: axis(&schema).filter(|_| read.form.is_none()),
                ..read
            });
            schemas.push(schema);
        }
        let name = |source: &Source| source.name.to_string();
        let reason =
            |source: &Source| Some((name(source), source.incomplete(&dataset.rows.names)?));
        let refused = sources.iter().filter(|_| !presence).filter_map(reason);
        let samples = Samples::of(dataset);
        let partitions = &dataset.rows.partitions;
        let test = partitions.word("test");
        let trains = |row: usize| Some(partitions.rows()[row]) != test;
        let lacks = |source: &&Source| !samples.lacking(source, &trains).0.is_empty();
        let places = (0..sources.len()).collect();
        Ok(Self {
            columns,
            schemas,
            absent: sources.iter().map(Source::absent_rows).collect(),
            lacked: sources.iter().filter(lacks).map(name).collect(),
            refused: refused.collect(),
            warnings: match presence {
                true => incomplete(&samples, sources, None),
                false => Vec::new(),
            },
            ..Self::of_places(&side_by_side(dataset, presence)?.0, places, presence)
        })
    }

    /// Refuse a source that no step can read when the run reads it: it is one of `read`, or it is
    /// not one of the columns, as the one that a step fits against.
    pub(crate) fn check_read(&self, read: &BTreeSet<&str>) -> Result<(), String> {
        let has_columns = |name: &str| self.columns.iter().any(|source| source.name == name);
        let is_read = |name: &str| read.contains(name) || !has_columns(name);
        let mut refused = self.refused.iter().filter(|(name, _)| is_read(name));
        refused
            .next()
            .map_or(Ok(()), |(_, reason)| Err(reason.clone()))
    }
}

/// Whether each row of the dataset is a row of numbers in the source.
fn is_whole_matrix(source: &Source) -> bool {
    let numbers = source.axes.len() == 1 && !source.is_series() && !source.has_words();
    numbers && source.absent_rows().is_empty()
}

fn read_sources(dataset: &Dataset, places: Vec<usize>, presence: bool) -> ReadSources {
    ReadSources {
        name: match places[..] {
            [only] => dataset.sources[only].name.to_string(),
            _ => JOINED.into(),
        },
        places,
        presence,
    }
}

/// What the columns of all the sources are, and the dataset with the cells of its tables that are
/// not numbers: the metadata column `source:column` has their JSON text, and no text for a number.
pub(crate) fn side_by_side(
    dataset: &CheckedDataset,
    presence: bool,
) -> Result<(CheckedDataset, Joined), String> {
    let sources = dataset.sources.iter().collect::<Vec<_>>();
    let joined = Joined::of(&sources, presence, &dataset.metadata)?;
    let ends = joined.starts.iter().skip(1).copied();
    let ends = ends.chain([joined.names.len()]);
    let mut words = Vec::new();
    for ((source, start), end) in sources.iter().zip(&joined.starts).zip(ends) {
        if !source.has_words() {
            continue;
        }
        for name in &joined.names[*start..end] {
            let Some(cells) = joined.words.get(name) else {
                continue;
            };
            let text = |row: usize| match cells.cell(row) {
                Cell::Number(..) => None,
                cell => source.line(row).map(|_| cell.json().to_string()),
            };
            let texts = Column::of_texts((0..dataset.len()).map(text));
            words.push((name.to_string(), texts));
        }
    }
    if words.is_empty() {
        return Ok((dataset.clone(), joined));
    }
    let mut data = Dataset::clone(dataset);
    data.metadata.extend(words);
    Ok((dataset.changed(data)?, joined))
}

/// The source that the steps read, and the one that they fit against, when `reference`, a
/// `target_source`, is the position of the second one.
pub(super) fn paired_sources<'a>(
    dataset: &'a CheckedDataset,
    reference: &Value,
) -> Option<(&'a str, &'a str)> {
    let [first, second] = dataset.sources.as_slice() else {
        return None;
    };
    match reference.as_u64()? {
        0 => Some((&*second.name, &*first.name)),
        1 => Some((&*first.name, &*second.name)),
        _ => None,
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

/// The sample of each row. A row is a sample, or one scan of a sample when each row belongs to one
/// of several sources (`join: rows`).
struct Samples<'a> {
    data: &'a Dataset,
    /// None when each row is a sample.
    scans: Option<Codes>,
}

impl<'a> Samples<'a> {
    fn of(data: &'a Dataset) -> Self {
        let sources = || data.sources.iter();
        let one = |row: usize| {
            sources()
                .filter(|source| source.line(row).is_some())
                .count()
                == 1
        };
        let scans = data.metadata.get(SAMPLE);
        let scans = scans.filter(|_| sources().len() > 1 && (0..data.len()).all(one));
        Self {
            data,
            scans: scans.map(Column::texts),
        }
    }

    fn name(&self, row: usize) -> &str {
        match &self.scans {
            Some(scans) => scans.text(row).unwrap_or_default(),
            None => self.data.rows.names[row].as_str(),
        }
    }

    /// The samples that have no row in `source`, and how many samples there are. `of` chooses the
    /// rows.
    fn lacking(&self, source: &Source, of: &dyn Fn(usize) -> bool) -> (Vec<&str>, usize) {
        let sample = |row: usize| match &self.scans {
            Some(scans) => scans.rows()[row],
            None => row as u32,
        };
        let rows = || (0..self.data.len()).filter(move |row| of(*row));
        let seen = rows().filter(|row| source.line(*row).is_some());
        let seen = seen.map(sample).collect::<HashSet<_>>();
        let mut all = HashSet::new();
        let absent = rows().filter(|row| all.insert(sample(*row)) && !seen.contains(&sample(*row)));
        let absent = absent.map(|row| self.name(row)).collect();
        (absent, all.len())
    }
}

/// The sources that lack samples, in words. `lacked` are those that lacked some in the training.
fn incomplete(samples: &Samples, sources: &[Source], lacked: Option<&[String]>) -> Vec<String> {
    let words = |source: &Source| {
        let (absent, count) = samples.lacking(source, &|_| true);
        let shown = &absent[..absent.len().min(5)];
        let more = if absent.len() > shown.len() {
            ", ..."
        } else {
            ""
        };
        let known = |lacked: &[String]| lacked.iter().any(|name| **name == *source.name);
        let new = match lacked.is_some_and(|lacked| !known(lacked)) {
            true => ". Every training sample had this source, so the model did not learn what its absence means",
            false => "",
        };
        (!absent.is_empty()).then(|| {
            format!(
                "the source {} has no row for {} of {count} samples ({}{more}): their values are 0, and one more column says which samples it has{new}",
                quoted(&source.name),
                absent.len(),
                shown.join(", ")
            )
        })
    };
    sources.iter().filter_map(words).collect()
}

/// A name between quotes, as JSON writes it.
fn quoted(name: &str) -> String {
    json!(name).to_string()
}

/// The unit and the coordinates of the columns of a source.
pub(crate) fn axis(source: &SourceSchema) -> Option<Arc<(String, Vec<f64>)>> {
    positions(&source.axes)
}

fn positions(axes: &[Axis]) -> Option<Arc<(String, Vec<f64>)>> {
    let (unit, places) = axes.first()?.positions()?;
    Some(Arc::new((unit.to_string(), places.to_vec())))
}

/// The steps that read positions in the names of the columns, whose unit nobody gave.
pub(super) fn positions_without_unit<'a>(
    graph: &GraphSpec,
    method: impl Fn(&str) -> Option<&'a N4mManifestMethod>,
    features: &Features,
) -> BTreeSet<String> {
    let mut notices = BTreeSet::new();
    let [place] = features.read.places[..] else {
        return notices;
    };
    let source = &features.dataset.sources[place];
    let names = source.features.iter().flat_map(|names| names.iter());
    let names = names.map(|name| name.to_string()).collect::<Vec<_>>();
    if positions(&source.axes).is_some() || undeclared_positions(&names).is_none() {
        return notices;
    }
    for node in &graph.nodes {
        let id = node.params.get(dag_ml_core::ESTIMATOR_METHOD_PARAM);
        let Some(id) = id.and_then(Value::as_str) else {
            continue;
        };
        let unit = node.params.get("axis_unit");
        if !method(id).is_some_and(|method| crate::methods::reads_positions(method, unit)) {
            continue;
        }
        let step = id.rsplit(['.', ':']).next().unwrap_or(id);
        notices.insert(format!(
            "the source `{}` has no unit for its axis: `{step}` reads the positions `{}` to `{}` in the names of the columns, and its parameters are in the same unit. Give the unit, in `header_unit` or in `axis_units` of a record, to have it checked and converted",
            source.name,
            names[0],
            names[names.len() - 1]
        ));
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
    /// The columns of the training, in its order.
    pub matrix: NumericMatrix,
    pub metadata: IndexMap<String, Column>,
    pub warnings: Vec<String>,
    pub columns: Columns,
}

/// The cells of a list of a request.
pub(crate) fn column(cells: &[Value]) -> Result<Column, String> {
    let cell = |cell: &Value| {
        Ok(match cell {
            Value::Null => Cell::None,
            Value::Bool(cell) => Cell::Bool(*cell),
            Value::String(text) => Cell::Text(text.as_str().into()),
            Value::Number(number) => match number.as_f64() {
                Some(cell) if number.is_f64() || cell.abs() <= dataset::LARGEST_WHOLE => {
                    Cell::Number(cell, !number.is_f64())
                }
                // A longer whole number names a group by its digits.
                _ => Cell::Text(number.to_string().into()),
            },
            Value::Array(_) | Value::Object(_) => return Err("a list in a list".to_string()),
        })
    };
    let cells = cells.iter().map(cell).collect::<Result<Vec<_>, _>>()?;
    Ok(Column::Mixed(cells.into()))
}

/// The `metadata` that a request gives beside a matrix of `rows` rows: one text, number, boolean or
/// null for each row. Null gives no column.
pub(crate) fn metadata_columns(
    given: &Value,
    rows: usize,
) -> Result<IndexMap<String, Column>, String> {
    if given.is_null() {
        return Ok(IndexMap::new());
    }
    let columns = given.as_object().filter(|columns| !columns.is_empty());
    let columns = columns.ok_or("metadata must be an object with at least one named column")?;
    let mut read = IndexMap::with_capacity(columns.len());
    for (name, cells) in columns {
        let cells = cells.as_array().ok_or_else(|| lacks_cells(name, rows))?;
        let cells = column(cells).map_err(|_| wrong_cells(name))?;
        read.insert(name.clone(), cells);
    }
    checked_metadata(read, rows)
}

fn lacks_cells(name: &str, rows: usize) -> String {
    format!("metadata column '{name}' needs one value for each of the {rows} samples")
}

fn wrong_cells(name: &str) -> String {
    format!(
        "metadata column '{name}' accepts text, numbers, booleans or null; an empty text is null"
    )
}

/// The metadata of `rows` new rows, when a dataset can hold all its columns.
pub(crate) fn checked_metadata(
    mut columns: IndexMap<String, Column>,
    rows: usize,
) -> Result<IndexMap<String, Column>, String> {
    let is_blank = |text: &str| text.trim().is_empty();
    for (name, cells) in &columns {
        if is_blank(name) {
            return Err("metadata column names must be non-empty".into());
        }
        if cells.len() != rows {
            return Err(lacks_cells(name, rows));
        }
        let blank = match cells {
            Column::Text(cells) => {
                let mut words = cells.words().iter().zip(0..);
                words.any(|(word, code)| is_blank(word) && cells.rows().contains(&code))
            }
            Column::Mixed(cells) => {
                let mut cells = cells.iter();
                cells.any(|cell| matches!(cell, Cell::Text(text) if is_blank(text)))
            }
            _ => false,
        };
        if blank {
            return Err(wrong_cells(name));
        }
    }
    match name_samples(&mut columns, &[], rows).1.first() {
        Some(name) => Err(format!(
            "metadata column '{name}' has a reserved name; rename the column"
        )),
        None => Ok(columns),
    }
}

/// The names that the column `sample_id` of `metadata` gives to new rows, as IO reads it in a
/// dataset.
pub(crate) fn names_in(metadata: &IndexMap<String, Column>, rows: usize) -> Option<Vec<String>> {
    let name = "sample_id".to_string();
    let mut own = IndexMap::from([(name.clone(), metadata.get(&name)?.clone())]);
    name_samples(&mut own, &[name], rows).0
}

/// The names of new rows that nobody named: `predict:1`, `predict:2`...
pub(crate) fn numbers_of_new_rows(count: usize) -> Vec<String> {
    (1..=count).map(|row| format!("predict:{row}")).collect()
}

/// The numbers of a matrix that JSON gives as a list of rows. `null` is a missing value.
pub(crate) fn read_matrix(rows: &Value) -> Result<NumericMatrix, String> {
    let rows = rows.as_array().ok_or("the matrix is a list of rows")?;
    let (mut values, mut cols) = (Vec::new(), 0);
    for row in rows {
        let row = Vec::<Option<f64>>::deserialize(row).map_err(|e| e.to_string())?;
        if values.is_empty() {
            cols = row.len();
            values.reserve_exact(rows.len() * cols);
        }
        if row.len() != cols || cols == 0 {
            return Err("the rows of the matrix need the same columns, and at least one".into());
        }
        values.extend(row.into_iter().map(|cell| cell.unwrap_or(f64::NAN)));
    }
    Ok(NumericMatrix {
        values: values.into(),
        rows: rows.len(),
        cols,
    })
}

/// Whether two JSON values are the same. `1` and `1.0` are one number.
pub(crate) fn same_content(left: &Value, right: &Value) -> Result<bool, String> {
    fn same(left: &Value, right: &Value) -> bool {
        match (left, right) {
            (Value::Number(one), Value::Number(other)) => {
                one == other || one.is_f64() != other.is_f64() && one.as_f64() == other.as_f64()
            }
            (Value::Array(one), Value::Array(other)) => {
                one.len() == other.len() && one.iter().zip(other).all(|(a, b)| same(a, b))
            }
            (Value::Object(one), Value::Object(other)) => {
                let same_field = |(name, field): (&String, &Value)| {
                    other.get(name).is_some_and(|b| same(field, b))
                };
                one.len() == other.len() && one.iter().all(same_field)
            }
            (one, other) => one == other,
        }
    }
    Ok(same(left, right))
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

/// A source of a training.
struct TrainedSource {
    schema: SourceSchema,
    /// No step of the model reads it.
    unread: bool,
}

fn source_schema(written: &Value) -> Result<SourceSchema, String> {
    SourceSchema::deserialize(written).map_err(|error| error.to_string())
}

fn trained_sources(written: &[Value]) -> Result<Vec<TrainedSource>, String> {
    let source = |written: &Value| {
        Ok(TrainedSource {
            schema: source_schema(written)?,
            unread: written[UNREAD] == true,
        })
    };
    written.iter().map(source).collect()
}

/// What a model keeps of the sources of its training.
#[derive(Default)]
struct TrainedSources {
    /// The source that the user named, or the only one.
    source_id: String,
    /// The sources in the order of the columns. None for a model of one source, described by
    /// `signed`.
    sources: Option<Vec<TrainedSource>>,
    signed: Option<SourceSchema>,
    /// Each source ends with the column of [`SourceColumns::presence`].
    presence: bool,
    /// The sources that lacked a training sample.
    lacked: Option<Vec<String>>,
    /// The number of scans of each sample. Each scan of a source is one of `sources`.
    repetitions: Option<usize>,
    /// The names of several sources before their scans were apart.
    before: Option<Vec<String>>,
    reference: Option<String>,
}

impl TrainedSources {
    /// `signed` is the schema of the only source that the model reads, or null.
    fn read(config: &Value, signed: &Value) -> Result<Self, String> {
        let text = |key: &str| config[key].as_str().map(str::to_owned);
        let sources = config["sources"].as_array();
        let lacked = config[LACKED].as_array().map(|names| {
            let names = names.iter().filter_map(Value::as_str);
            names.map(str::to_owned).collect()
        });
        let signed = (!signed.is_null()).then(|| source_schema(signed));
        Ok(Self {
            source_id: text("source_id").unwrap_or_default(),
            sources: sources.map(|all| trained_sources(all)).transpose()?,
            signed: signed.transpose()?,
            presence: config["presence"] == true,
            lacked,
            repetitions: config["repetitions"].as_u64().map(|count| count as usize),
            before: sources_before(config),
            reference: text(REFERENCE),
        })
    }

    /// Whether the source `given`, alone in its dataset, is the one that the model reads whatever
    /// its name. For a model of two instruments, a name says which one it is.
    fn reads_any_name(&self, given: &str) -> bool {
        let other = |reference: &String| given == UNNAMED_SOURCE && given != reference;
        self.reference.as_ref().is_none_or(other)
    }

    /// The schema that the training had for the source `name`, the `only` one of its dataset or
    /// not. None for a source that the model does not read.
    fn schema_of(&self, name: &str, only: bool) -> Option<&SourceSchema> {
        let is_read = || only && self.reads_any_name(name) || name == self.source_id;
        let Some(sources) = &self.sources else {
            return self.signed.as_ref().filter(|_| is_read());
        };
        let source = match (self.repetitions, &self.before) {
            // The scans of a source all have its bands.
            (Some(count), Some(names)) => {
                let at = names.iter().position(|before| before == name)?;
                sources.get(at * count)
            }
            (Some(_), None) => sources.first().filter(|_| is_read()),
            (None, _) => sources.iter().find(|source| *source.schema.name == *name),
        };
        source
            .filter(|source| !source.unread)
            .map(|source| &source.schema)
    }

    /// `dataset`, whose sources take the bands of the training, and what the user has to know.
    fn take_bands(
        &self,
        dataset: &CheckedDataset,
        display: bool,
    ) -> Result<(CheckedDataset, Vec<String>), String> {
        let mut sources = dataset.sources.clone();
        let only = sources.len() == 1;
        let mut warnings = Vec::new();
        for source in &mut sources {
            if let Some(schema) = self.schema_of(&source.name, only) {
                warnings.extend(source.take_training_bands(schema, display)?);
            }
        }
        Ok((dataset.with_sources(sources)?, warnings))
    }

    /// The sources of `data` that the model reads, in the order of the training.
    fn sources_in(&self, data: &Dataset) -> Result<Vec<Source>, String> {
        let Some(trained) = &self.sources else {
            let only = match data.sources.as_slice() {
                [only] => Some(only).filter(|only| self.reads_any_name(&only.name)),
                _ => None,
            };
            let source = data.source(&self.source_id).or(only);
            let source = source.ok_or_else(|| self.no_source(&self.source_id, data))?;
            return Ok(vec![source.clone()]);
        };
        let source = |TrainedSource { schema, unread }: &TrainedSource| {
            let zeros = unread.then(|| schema.zeros(data.len()));
            if let Some(zeros) = zeros.flatten() {
                return Ok(zeros);
            }
            let source = data.source(&schema.name);
            let source = source.ok_or_else(|| self.no_source(&schema.name, data))?;
            check_form(source, schema)?;
            Ok(source.clone())
        };
        trained.iter().map(source).collect()
    }

    /// The refusal of new rows, `given`, without the source `name`.
    fn no_source(&self, name: &str, given: &Dataset) -> String {
        let names = given.sources.iter().map(|source| {
            let name = quoted(&source.name);
            match self.reference.as_deref() == Some(&*source.name) {
                true => format!("{name}, which the model was fitted against"),
                false => name,
            }
        });
        format!(
            "the model reads the source {}, and the dataset has none with this name: it has {}",
            quoted(name),
            names.collect::<Vec<_>>().join(" and ")
        )
    }
}

/// Refuse a source that does not have the shape, the cells or the labels of the training, `schema`.
fn check_form(source: &Source, schema: &SourceSchema) -> Result<(), String> {
    source.columns()?;
    let lengths = |axes: &[Axis]| {
        let lengths = axes.iter().map(|axis| axis.size.to_string());
        lengths.collect::<Vec<_>>().join(" x ")
    };
    let (given, expected) = (lengths(&source.axes), lengths(&schema.axes));
    let name = quoted(&source.name);
    if given != expected {
        return Err(format!(
            "the source {name} has {given} columns; the model was trained on {expected}"
        ));
    }
    if source.has_words() && !schema.words {
        return Err(format!(
            "the source {name} has words or empty cells; the model was trained on numbers"
        ));
    }
    schema.check_labels(&source.schema())
}

/// The columns of each source of `given` that hold the bands of a training, in its order, and
/// the warnings. The training is the one of `model`, or the sources `trained` of a dataset. `given`
/// and `trained` are a dataset, or the schemas of its sources: `name`, `axes`, `shape`,
/// `feature_names`, `axis_units`, `axis_coordinates`.
pub fn training_columns(model: Option<&Trained>, request: &Request) -> Result<Value, String> {
    let fields = &request.fields;
    let described = |name: &str| -> Result<Vec<SourceSchema>, String> {
        if let Value::Array(sources) = &fields[name] {
            return sources.iter().map(source_schema).collect();
        }
        let data = request.datasets.of(&fields[name]);
        let data = data.map_err(|_| format!("`{name}` is a dataset or the list of its sources"))?;
        Ok(data.sources.iter().map(Source::schema).collect())
    };
    let given = described("given")?;
    let trained = match model {
        Some(model) => {
            let package = model.package().ok();
            let metadata = package.map(|package| &package.template.campaign.metadata);
            let signed = metadata.and_then(|metadata| metadata.get("raw_source_schema"));
            TrainedSources::read(&model.config, signed.unwrap_or(&Value::Null))?
        }
        // Without a training, each source is its own.
        None if fields["trained"].is_null() => TrainedSources::default(),
        None => {
            let read = |schema| TrainedSource {
                schema,
                unread: false,
            };
            TrainedSources {
                sources: Some(described("trained")?.into_iter().map(read).collect()),
                ..TrainedSources::default()
            }
        }
    };
    let (mut columns, mut warnings) = (Vec::new(), Vec::new());
    for source in &given {
        let schema = trained.schema_of(&source.name, given.len() == 1);
        // A source that the model does not read keeps its columns.
        let read = dataset::training_columns(source, schema.unwrap_or(source))?;
        columns.push(read.0);
        warnings.extend(read.1);
    }
    Ok(json!({"columns": columns, "warnings": warnings}))
}

/// `dataset`, whose sources have the bands of the training of `config`, and what the user has to
/// know. `signed` is the schema of the only source that the model reads.
pub(crate) fn with_training_bands(
    config: &Value,
    signed: &Value,
    dataset: &CheckedDataset,
    display: bool,
) -> Result<(CheckedDataset, Vec<String>), String> {
    TrainedSources::read(config, signed)?.take_bands(dataset, display)
}

/// A dataset with the sources that a model read, in its order, and one row for each sample when
/// the model read repetitions.
pub(crate) struct AsRead {
    /// A table with words also has them in metadata columns: see [`side_by_side`].
    pub dataset: CheckedDataset,
    /// Every source.
    pub read: ReadSources,
    pub warnings: Vec<String>,
    columns: Joined,
}

/// The sources of `dataset` that the model of `config` reads, with the bands of its training.
/// `signed` is the schema of its only source.
pub(crate) fn as_read(
    config: &Value,
    signed: &Value,
    dataset: &CheckedDataset,
    display: bool,
) -> Result<AsRead, String> {
    let trained = TrainedSources::read(config, signed)?;
    let given = tables(dataset, config)?;
    let (mut given, mut warnings) = trained.take_bands(&given, display)?;
    if trained.repetitions.is_some() {
        let dsl = &config["pipeline"]["dsl"];
        let made = one_row_per_sample(&given, dsl, &trained.source_id, trained.repetitions)?;
        if let Some(made) = made {
            warnings.extend(made.warnings);
            given = made.dataset;
        }
    }
    let sources = trained.sources_in(&given)?;
    if trained.presence {
        let samples = Samples::of(&given);
        warnings.extend(incomplete(&samples, &sources, trained.lacked.as_deref()));
    } else {
        let names = &given.rows.names;
        let mut reasons = sources.iter().filter_map(|source| source.incomplete(names));
        if let Some(reason) = reasons.next() {
            return Err(reason);
        }
    }
    let places = (0..sources.len()).collect();
    let (dataset, columns) = side_by_side(&given.with_sources(sources)?, trained.presence)?;
    Ok(AsRead {
        read: read_sources(&dataset, places, trained.presence),
        dataset,
        warnings,
        columns,
    })
}

/// How `cols` columns without names spread over the `sources` of a model: the width of each one,
/// and whether the matrix has its columns. The matrix holds all the sources side by side, in the
/// order of the training, or the only source that the model reads.
fn layout(sources: &[TrainedSource], cols: usize) -> Result<Vec<(usize, bool)>, String> {
    let read = sources.iter().filter(|source| !source.unread);
    let names = Vec::from_iter(read.map(|source| &*source.schema.name));
    let widths = sources.iter().map(|source| source.schema.columns());
    let refused = |what: String| {
        let names = json!(names);
        format!("this model reads the sources {names}{what}; give a dataset with each source by its name")
    };
    let widths = widths.collect::<Option<Vec<_>>>();
    let widths = widths.ok_or_else(|| refused(", and one is a series".into()))?;
    let spread = |given: &dyn Fn(&TrainedSource) -> bool| {
        let spread = widths.iter().zip(sources);
        let spread = Vec::from_iter(spread.map(|(width, source)| (*width, given(source))));
        let given = spread.iter().filter(|(_, given)| *given);
        let total = given.map(|(width, _)| width).sum::<usize>();
        (total == cols).then_some(spread)
    };
    let alone = names.len() == 1;
    if let Some(alone) = spread(&|source| !source.unread).filter(|_| alone) {
        return Ok(alone);
    }
    if sources.iter().any(|source| source.schema.words) {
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

/// The matrix of all the `sources` of a model from the columns of [`layout`], and where each
/// source starts. A source that is not given holds zeros: no step reads it. With `presence`, each
/// source ends with its column of 1.
fn matrix_of_all(
    sources: &[TrainedSource],
    presence: bool,
    x: NumericMatrix,
) -> Result<(NumericMatrix, Vec<usize>), String> {
    let layout = layout(sources, x.cols)?;
    let mut cols = 0;
    let starts = layout.iter().map(|(width, _)| {
        let start = cols;
        cols += width + usize::from(presence);
        start
    });
    let starts = starts.collect();
    if !presence && layout.iter().all(|(_, given)| *given) {
        return Ok((x, starts));
    }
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
        values: values.into(),
        cols,
        rows: x.rows,
    };
    Ok((x, starts))
}

/// The sources `schemas` of a model from the matrix `x`, whose columns are those of [`layout`]. A
/// source with bands has no labels here, so the reader of the dataset warns that nobody can check
/// them.
pub(crate) fn sources_of_rows(schemas: &[Value], x: &NumericMatrix) -> Result<Vec<Source>, String> {
    let trained = trained_sources(schemas)?;
    let layout = layout(&trained, x.cols)?;
    let mut start = 0;
    let mut sources = Vec::with_capacity(trained.len());
    for (TrainedSource { schema, .. }, (width, given)) in trained.iter().zip(layout) {
        sources.push(if given {
            let labelled = unchecked_bands("", schema).is_some();
            let schema = SourceSchema {
                words: false,
                ..match labelled {
                    true => schema.without_labels(),
                    false => schema.clone(),
                }
            };
            let own = columns_of(x, start..start + width);
            start += width;
            schema.source(own)?
        } else {
            let zeros = schema.zeros(x.rows);
            zeros.ok_or("a source that no step reads has words")?
        });
    }
    Ok(sources)
}

/// These columns of `x`, which are shared when they are all of them.
fn columns_of(x: &NumericMatrix, columns: Range<usize>) -> Matrix {
    let values = match columns == (0..x.cols) {
        true => x.values.clone(),
        false => {
            let rows = x.values.chunks(x.cols);
            let own = rows.flat_map(|row| &row[columns.clone()]);
            own.copied().collect()
        }
    };
    Matrix::from_numbers(values, x.rows).expect("each row has these columns")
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
    metadata: IndexMap<String, Column>,
) -> Result<NewRows, String> {
    let trained = TrainedSources::read(config, signed)?;
    if let Some(count) = trained.repetitions {
        return Err(several_repetitions(count as u64));
    }
    let mut columns = Columns::default();
    let (matrix, warnings) = match &trained.sources {
        Some(sources) => {
            let (matrix, starts) = matrix_of_all(sources, trained.presence, x)?;
            columns.starts = starts;
            let read = sources.iter().filter(|source| !source.unread);
            let read = read.map(|source| &source.schema);
            let warnings = read.filter_map(|schema| unchecked_bands(&schema.name, schema));
            (matrix, warnings.collect())
        }
        None => {
            let signed = trained.signed.as_ref();
            let warning = signed.and_then(|schema| unchecked_bands(&trained.source_id, schema));
            (x, Vec::from_iter(warning))
        }
    };
    Ok(NewRows {
        sample_ids,
        numbered_rows: false,
        units: None,
        groups: None,
        matrix,
        metadata,
        warnings,
        columns,
    })
}

/// The rows of `dataset` for the model of `config`. `signed` is the schema of its only source.
pub(crate) fn new_rows(
    config: &Value,
    signed: &Value,
    dataset: &CheckedDataset,
) -> Result<NewRows, String> {
    let read = as_read(config, signed, dataset, true)?;
    let data = &read.dataset;
    let sources = data.sources.iter().collect::<Vec<_>>();
    if let ([source], None, false) = (&sources[..], config.get("sources"), signed.is_null()) {
        source_schema(signed)?.check_labels(&source.schema())?;
    }
    let rows = (0..data.len() as u32).collect::<Vec<_>>();
    let matrix = matrix_of(&sources, read.read.presence, &rows)?;
    let names = data.rows.names.iter();
    let units = data.rows.units.as_ref();
    let groups = data.rows.groups.as_ref();
    let text = |unit: Option<&str>| unit.map(str::to_owned);
    Ok(NewRows {
        sample_ids: names.map(|name| name.as_str().to_owned()).collect(),
        numbered_rows: super::dsl_rows::are_numbered(data),
        units: units.and_then(|units| (0..data.len()).map(|row| text(units.text(row))).collect()),
        groups: groups.and_then(|groups| groups.cells().map(|cell| cell.text()).collect()),
        metadata: data.metadata.clone(),
        columns: column_labels(&sources, &read),
        matrix: NumericMatrix {
            rows: matrix.len(),
            cols: matrix.width(),
            values: matrix.into_numbers(),
        },
        warnings: read.warnings,
    })
}

/// What the columns of `sources` are.
fn column_labels(sources: &[&Source], read: &AsRead) -> Columns {
    let joined = read.columns.names.iter();
    let axis = match sources {
        [only] => positions(&only.axes),
        _ => None,
    };
    let names = match (sources, &axis) {
        // Columns without a name have the one of their position.
        ([only], Some(axis)) if only.features.is_none() => {
            axis.1.iter().map(f64::to_string).collect()
        }
        // The name of the source comes before the one of each column.
        ([only], _) => {
            let own = joined.map(|name| &name[only.name.len() + 1..]);
            own.map(str::to_owned).collect()
        }
        _ => joined.map(|name| name.to_string()).collect(),
    };
    Columns {
        names,
        axis,
        starts: read.columns.starts.clone(),
    }
}

#[cfg(test)]
#[path = "dsl_new_rows_tests.rs"]
mod tests;
