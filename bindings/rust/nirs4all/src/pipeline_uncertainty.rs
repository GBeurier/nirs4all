//! Conformal calibration of the model of a recipe run, with the operators of Methods or of
//! a host, on a labelled dataset that it never saw.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::PortablePredictorPackage;
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::conformal::{calibrate_n4a_predictions, load_n4a_calibration};
use crate::conformal_rows::{
    calibrate_predictions, label, ConformalOptions, ConformalRows, PredictionCalibration,
};
use crate::n4a::N4aMemoryBudget;
use crate::n4a_file::open_n4a_file;
use crate::n4a_owner_native::recipe_record;
use crate::pipeline_workflow::dsl_repetitions::one_row_per_sample;
use crate::pipeline_workflow::dsl_sources::{new_rows, with_unread};
use crate::pipeline_workflow::{content_of, unnamed_of_plan, FittedPipeline};

/// Calibrate the model of a run on the rows of `dataset`, or apply `calibration` to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelCalibration {
    /// The record of the run. A `.n4a` file can hold it instead.
    pub model: Option<Value>,
    pub dataset: Value,
    /// Every row of the dataset without it.
    #[serde(default)]
    pub partition: Option<Part>,
    /// The metadata columns are `unit` and `group_by`; the model gives `classes`.
    pub options: Option<ConformalOptions>,
    pub calibration: Option<Value>,
    /// The repeated scans that `dataset` declares, see [`unit_of_scans`].
    #[serde(default)]
    pub repetition: Value,
}

/// The rows of a dataset that a request reads: the name of a partition, or an object with
/// `partition`, one or several, and `samples`, the names of rows or of samples with several rows.
#[derive(Deserialize)]
#[serde(try_from = "Value")]
pub(crate) struct Part {
    partitions: Option<BTreeSet<String>>,
    samples: Option<BTreeSet<String>>,
}

impl TryFrom<Value> for Part {
    type Error = String;

    fn try_from(value: Value) -> Result<Self, String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            partition: Option<Value>,
            samples: Option<BTreeSet<String>>,
        }
        let value = match value {
            Value::String(_) => json!({ "partition": value }),
            value => value,
        };
        let fields = serde_json::from_value::<Fields>(value);
        let fields = fields.map_err(|error| format!("the rows to read: {error}"))?;
        let several = |value| match value {
            Value::String(name) => Ok(BTreeSet::from([name])),
            value => serde_json::from_value(value).map_err(text),
        };
        let partitions = fields.partition.map(several).transpose()?;
        Ok(Self {
            partitions: partitions.filter(|names| !names.contains("all")),
            samples: fields.samples,
        })
    }
}

impl Part {
    fn has(&self, labelled: &Labelled, row: usize, name: &str) -> bool {
        let part = labelled.raw["partitions"]["values"][row].as_str();
        let part = part.unwrap_or_default();
        let origin = labelled.origins[row].as_str();
        // The name of a row is this row alone, whatever the samples of the others are named.
        let is_sample = !labelled.place.contains_key(origin);
        self.partitions
            .as_ref()
            .is_none_or(|names| names.contains(part))
            && self
                .samples
                .as_ref()
                .is_none_or(|names| names.contains(name) || is_sample && names.contains(origin))
    }
}

impl ModelCalibration {
    pub(crate) fn calibrate(
        &self,
        model: &Value,
        library: &Path,
        run_id: &str,
    ) -> Result<(ConformalRows, ConformalOptions), String> {
        let options = self.options.clone();
        let mut options = options.ok_or("a calibration needs `options`")?;
        let mut pipeline = FittedPipeline::open(model, library, run_id)?;
        let (mut points, record) = Points::of(model, &mut pipeline, &self.dataset, run_id)?;
        points.dataset = io::labelled_dataset_content_identity(&self.dataset).ok();
        unit_of_scans(&mut options, &record, &self.repetition);
        let part = self.partition.as_ref();
        let rows = points.rows(&record, part, &mut options, &[])?.rows;
        let trained = training_samples(pipeline.package());
        let unnamed = unnamed_of_plan(&pipeline.package().effective_plan);
        let same = rows.is_of(content_of(model));
        let numbers = &rows.numbered_rows;
        if let Some(known) = known_samples(trained, unnamed, rows.names(), numbers, same) {
            know_units(&mut options, &record, &known);
            let ids = options.training_ids.get_or_insert_with(BTreeSet::new);
            ids.extend(known);
        }
        Ok((rows, options))
    }

    pub(crate) fn apply(
        &self,
        model: &Value,
        calibration: &PredictionCalibration,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        let mut options = calibration.options.clone();
        let mut pipeline = FittedPipeline::open(model, library, run_id)?;
        let (mut points, record) = Points::of(model, &mut pipeline, &self.dataset, run_id)?;
        points.dataset = io::labelled_dataset_content_identity(&self.dataset).ok();
        let part = self.partition.as_ref();
        let rows = points.rows(&record, part, &mut options, &[])?.rows;
        let mut answer = calibration.apply(&rows)?;
        answer["warnings"] = json!(rows.warnings);
        Ok(answer)
    }
}

/// Calibrate the model of a run on a labelled dataset, or predict a dataset with its
/// calibration. With `archive`, a `.n4a` file holds the model; a calibration is then written
/// with the model to `destination`, and a prediction reads it from the file.
pub fn conformal_pipeline(
    request: &str,
    archive: Option<&Path>,
    destination: Option<&Path>,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let request: ModelCalibration = serde_json::from_str(request).map_err(|e| e.to_string())?;
    if let Some(path) = archive {
        if request.model.is_some() {
            return Err("the file holds the model; leave `model` out".into());
        }
        let file = open_n4a_file(path, budget).map_err(|e| e.to_string())?;
        let model = recipe_record(&file).map_err(|e| e.to_string())?;
        return match (&request.options, &request.calibration, destination) {
            (Some(_), None, Some(destination)) => {
                let (rows, options) = request.calibrate(&model, library, run_id)?;
                calibrate_n4a_predictions(path, &rows, options, destination, budget)
                    .map(|calibration| json!(calibration))
            }
            (None, None, None) => {
                let calibration = load_n4a_calibration(path, budget)?;
                request.apply(&model, &calibration, library, run_id)
            }
            _ => Err("with an archive, give options and a destination, or a dataset alone".into()),
        };
    }
    if destination.is_some() {
        return Err("a destination needs the `.n4a` file of the model".into());
    }
    let model = request
        .model
        .as_ref()
        .ok_or("give the `model`, the record of a run")?;
    match (&request.options, &request.calibration) {
        (Some(_), None) => {
            let (rows, options) = request.calibrate(model, library, run_id)?;
            Ok(json!(calibrate_predictions(&rows, &options)?))
        }
        (None, Some(stored)) => {
            let calibration = PredictionCalibration::from_value(stored.clone())?;
            request.apply(model, &calibration, library, run_id)
        }
        _ => Err("give either options or a calibration".into()),
    }
}

/// Samples that fitted the model, and those whose score selected it.
pub(crate) fn training_samples(package: &PortablePredictorPackage) -> BTreeSet<String> {
    let samples = package.influences().flat_map(|entry| {
        let samples = entry.physical_sample_ids.iter();
        samples.chain(&entry.origin_sample_ids)
    });
    samples.map(ToString::to_string).collect()
}

/// The samples of `trained` that the `names` of other rows can be compared with, or `None` when
/// nobody can know whether the model has seen these rows. `unnamed` are the names of the training
/// that nobody gave, and `numbers` those of the rows: they are the same rows in the `same` dataset
/// alone. Another name that is in both is one sample everywhere. A model of release 1.10 has no
/// `unnamed`: a name in both is the same sample, and other names prove nothing.
pub(crate) fn known_samples<'a>(
    mut trained: BTreeSet<String>,
    unnamed: Option<BTreeSet<String>>,
    mut names: impl Iterator<Item = &'a String> + Clone,
    numbers: &BTreeSet<String>,
    same: bool,
) -> Option<BTreeSet<String>> {
    let is_unnamed = |name: &String| unnamed.as_ref().is_none_or(|all| all.contains(name));
    let every = !trained.iter().any(is_unnamed) && !names.clone().any(|n| numbers.contains(n));
    if same || every {
        return Some(trained);
    }
    let unnamed = unnamed.unwrap_or_default();
    trained.retain(|name| !unnamed.contains(name) && !numbers.contains(name));
    names.any(|name| trained.contains(name)).then_some(trained)
}

/// The scans of one sample are one unit of a calibration that names none: `repetition` is their
/// column. The units that the record has itself come first.
pub(crate) fn unit_of_scans(options: &mut ConformalOptions, record: &Value, repetition: &Value) {
    let raw = &record["dataset"];
    if options.unit.is_none() && raw[OWN_UNITS].is_null() {
        let column = repetition.as_str();
        let column = column.filter(|column| raw["metadata"][*column].is_array());
        options.unit = column.map(String::from);
    }
}

/// Add the units of the samples that `trained` the model, when the record holds all these samples.
pub(crate) fn know_units(
    options: &mut ConformalOptions,
    record: &Value,
    trained: &BTreeSet<String>,
) {
    let (Some(unit), None, Ok(labelled)) = (
        &options.unit,
        &options.training_unit_ids,
        Labelled::of(record),
    ) else {
        return;
    };
    let (mut at, mut found) = (Vec::new(), BTreeSet::new());
    for (name, row) in &labelled.place {
        let names = [*name, labelled.origins[*row].as_str()];
        let known = names.into_iter().filter(|name| trained.contains(*name));
        let known = known.collect::<Vec<_>>();
        if !known.is_empty() {
            at.push(*row);
        }
        found.extend(known);
    }
    if found.len() == trained.len() {
        let units = labelled.units(&at, unit).ok();
        options.training_unit_ids = units.map(|units| units.into_iter().collect());
    }
}

/// What a model predicts for the rows of a dataset.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Points {
    pub sample_ids: Vec<String>,
    /// One number per target, or one probability per class.
    pub values: Vec<Vec<f64>>,
    /// Class of each column. Empty for a regression.
    #[serde(default)]
    pub classes: Vec<Value>,
    /// The class that the model names for each row. The most probable one without them.
    #[serde(default)]
    pub labels: Option<Vec<Value>>,
    /// Every target of the dataset without them.
    #[serde(default)]
    pub target_names: Option<Vec<String>>,
    /// What the user has to know about the rows.
    #[serde(skip)]
    pub warnings: Vec<String>,
    /// The content identity of the dataset of the rows, see [`known_samples`].
    #[serde(skip)]
    pub dataset: Option<Value>,
    /// The names of this dataset that nobody gave.
    #[serde(skip)]
    pub numbered_rows: BTreeSet<String>,
}

impl Points {
    /// The predictions of a run, and the dataset with one row for each predicted sample.
    /// `pipeline` is the opened record `model`.
    pub(crate) fn of(
        model: &Value,
        pipeline: &mut FittedPipeline,
        dataset: &Value,
        run_id: &str,
    ) -> Result<(Self, Value), String> {
        let template = &pipeline.package().template;
        let config = &with_unread(model["config"].clone(), &template.graph);
        let signed = &template.campaign.metadata;
        let signed = signed.get("raw_source_schema").unwrap_or(&Value::Null);
        let rows = new_rows(config, signed, dataset)?;
        let warnings = rows.warnings.clone();
        let answer = pipeline.answer(rows, run_id)?;
        let source = config["source_id"].as_str().unwrap_or_default();
        let scans = config["repetitions"].as_u64().map(|count| count as usize);
        let reshaped = match scans {
            Some(_) => one_row_per_sample(dataset, &config["pipeline"]["dsl"], source, scans)?,
            None => None,
        };
        let record = match reshaped {
            Some(reshaped) => reshaped.record,
            None => io::normalize_dataset(dataset)?,
        };
        let [output] = answer["outputs"].as_array().map_or(&[][..], Vec::as_slice) else {
            return Err("this reads a model with one output".into());
        };
        let block = &output["predictions"][0];
        let mut points = Self {
            target_names: Some(names(&block["target_names"])),
            warnings,
            numbered_rows: io::unnamed_rows(&record),
            ..Self::default()
        };
        points.sample_ids = names(&block["sample_ids"]);
        let kind = output["binding"]["prediction_kind"].as_str();
        if kind == Some("regression_point") {
            points.values = serde_json::from_value(block["values"].clone()).map_err(text)?;
            return Ok((points, record));
        }
        let whole = |class: &Value| match class.as_f64() {
            Some(number) if number.fract() == 0.0 => json!(number as i64),
            _ => class.clone(),
        };
        // The names of text classes are beside the numbers of the blocks, with `labels`.
        let named = answer.get("labels").and(answer["class_labels"].as_array());
        let read = &answer["classification_probabilities"][0];
        if kind == Some("class_label") {
            let targets = block["target_names"].as_array().map_or(1, Vec::len);
            if targets > 1 {
                return Err(format!(
                    "the model predicts the classes of {targets} targets, and this reads one: train a model for one target"
                ));
            }
            let class = |row: &Value| match (named, row[0].as_f64()) {
                (Some(names), Some(class)) => names[class as usize].clone(),
                _ => whole(&row[0]),
            };
            let rows = block["values"].as_array().into_iter().flatten();
            points.labels = Some(rows.map(class).collect());
        }
        if read["values"].is_null() {
            points.values = vec![Vec::new(); points.sample_ids.len()];
            return Ok((points, record));
        }
        if read["sample_ids"] != block["sample_ids"] {
            return Err("the classes and the probabilities of a model name other rows".into());
        }
        let classes = named.or(read["class_labels"].as_array());
        let classes = classes.ok_or("the probabilities have no classes")?;
        points.classes = classes.iter().map(whole).collect();
        points.values = serde_json::from_value(read["values"].clone()).map_err(text)?;
        Ok((points, record))
    }

    /// These predictions with the truth, unit and groups of their rows, and the metadata
    /// columns `others`. `partition` keeps its rows alone.
    pub(crate) fn rows(
        &self,
        record: &Value,
        partition: Option<&Part>,
        options: &mut ConformalOptions,
        others: &[String],
    ) -> Result<Observed, String> {
        let labels = self.labels.as_ref();
        if self.classes.is_empty() && labels.is_some() && !options.coverages.is_empty() {
            return Err("this classifier gives no class probabilities, which a calibration needs; use a classifier with probabilities".into());
        }
        options.classes.clone_from(&self.classes);
        let labelled = Labelled::of(record)?;
        let (mut at, mut rows) = (Vec::new(), ConformalRows::default());
        rows.warnings.clone_from(&self.warnings);
        rows.dataset.clone_from(&self.dataset);
        rows.numbered_rows.clone_from(&self.numbered_rows);
        let mut seen = Vec::new();
        for (place, (name, values)) in self.sample_ids.iter().zip(&self.values).enumerate() {
            let row = labelled.place.get(name.as_str()).copied();
            let row =
                row.ok_or_else(|| format!("the prediction names an unknown sample {name}"))?;
            if partition.is_none_or(|part| part.has(&labelled, row, name)) {
                at.push(row);
                rows.sample_ids.push(name.clone());
                rows.predictions.push(values.clone());
                seen.extend(labels.map(|labels| labels[place].clone()));
            }
        }
        if at.is_empty() {
            let known = names(&record["dataset"]["partitions"]["values"]);
            let list = |names: BTreeSet<String>| Vec::from_iter(names).join(", ");
            let known = list(known.into_iter().collect());
            return Err(
                match partition.map(|part| (&part.partitions, &part.samples)) {
                    Some((Some(asked), None)) => {
                        let asked = list(asked.clone());
                        format!("the dataset has no row in the partition {asked}. Its partitions are: {known}")
                    }
                    _ => "the dataset has none of these rows".into(),
                },
            );
        }
        rows.origin_ids = Some(at.iter().map(|at| labelled.origins[*at].clone()).collect());
        rows.truth = labelled.truth(&at, &self.targets(record))?;
        rows.unit_ids = match &options.unit {
            Some(unit) => Some(labelled.units(&at, unit)?),
            None if labelled.raw["independent_unit_ids"].is_array() => {
                options.unit = Some(OWN_UNITS.into());
                Some(labelled.units(&at, OWN_UNITS)?)
            }
            None => None,
        };
        let columns = |names: &[String]| {
            let cells = |name: &String| {
                let cells = labelled.column(name)?;
                let cells = at.iter().map(|at| cells[*at].clone()).collect();
                Ok((name.clone(), cells))
            };
            names
                .iter()
                .map(cells)
                .collect::<Result<BTreeMap<_, _>, String>>()
        };
        rows.groups = columns(&options.group_by)?;
        Ok(Observed {
            rows,
            others: columns(others)?,
            labels: seen,
        })
    }

    /// The names of the predicted rows, and the origins of all the rows of the dataset.
    pub(crate) fn every_name(&self, record: &Value) -> Vec<String> {
        let mut every = names(&record["origin_ids"]);
        every.extend(self.sample_ids.iter().cloned());
        every
    }

    pub(crate) fn targets(&self, record: &Value) -> Vec<String> {
        let every = || names(&record["dataset"]["target_names"]);
        self.target_names.clone().unwrap_or_else(every)
    }
}

/// Predictions beside what their dataset says of the same rows.
pub(crate) struct Observed {
    pub rows: ConformalRows,
    pub others: BTreeMap<String, Vec<Value>>,
    /// The class that the model names, when it names one.
    labels: Vec<Value>,
}

impl Observed {
    /// The rows `at`, without the other columns.
    pub(crate) fn take(&self, at: &[usize]) -> Self {
        fn part<T: Clone>(cells: &[T], at: &[usize]) -> Vec<T> {
            at.iter().map(|at| cells[*at].clone()).collect()
        }
        let rows = &self.rows;
        let groups = rows.groups.iter();
        Self {
            rows: ConformalRows {
                warnings: Vec::new(),
                dataset: rows.dataset.clone(),
                numbered_rows: rows.numbered_rows.clone(),
                sample_ids: part(&rows.sample_ids, at),
                predictions: part(&rows.predictions, at),
                truth: rows.truth.as_ref().map(|cells| part(cells, at)),
                origin_ids: rows.origin_ids.as_ref().map(|cells| part(cells, at)),
                augmented: rows.augmented.as_ref().map(|cells| part(cells, at)),
                unit_ids: rows.unit_ids.as_ref().map(|cells| part(cells, at)),
                groups: groups
                    .map(|(name, cells)| (name.clone(), part(cells, at)))
                    .collect(),
            },
            others: BTreeMap::new(),
            labels: match self.labels.is_empty() {
                true => Vec::new(),
                false => part(&self.labels, at),
            },
        }
    }

    /// The predicted class of each row: the one that the model names, or the most probable
    /// one. Empty for a regression.
    pub(crate) fn predicted_classes(&self, classes: &[Value]) -> Result<Vec<String>, String> {
        if !self.labels.is_empty() || classes.is_empty() {
            return self.labels.iter().map(label).collect();
        }
        let probable = |row: &Vec<f64>| {
            let best = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)));
            label(best.map_or(&Value::Null, |(column, _)| &classes[column]))
        };
        self.rows.predictions.iter().map(probable).collect()
    }
}

/// The unit that a dataset names itself.
const OWN_UNITS: &str = "independent_unit_ids";

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn names(value: &Value) -> Vec<String> {
    let names = value.as_array().into_iter().flatten();
    names.filter_map(Value::as_str).map(String::from).collect()
}

/// What a dataset says of its rows beside their spectra.
struct Labelled<'a> {
    raw: &'a Value,
    place: BTreeMap<&'a str, usize>,
    origins: Vec<String>,
}

impl<'a> Labelled<'a> {
    fn of(record: &'a Value) -> Result<Self, String> {
        let raw = &record["dataset"];
        let ids = raw["sample_ids"].as_array().ok_or("missing sample names")?;
        let ids = ids.iter().filter_map(Value::as_str);
        Ok(Self {
            raw,
            place: ids.enumerate().map(|(at, id)| (id, at)).collect(),
            origins: names(&record["origin_ids"]),
        })
    }

    /// The measured values of the targets that the model predicts, or none without `y`.
    fn truth(&self, at: &[usize], targets: &[String]) -> Result<Option<Vec<Vec<Value>>>, String> {
        let values = &self.raw["y"]["values"];
        if values.is_null() {
            return Ok(None);
        }
        let known = names(&self.raw["target_names"]);
        // IO numbers the targets of arrays, which have no names.
        let numbered = |names: &[String]| {
            let mut names = names.iter().enumerate();
            names.all(|(at, name)| *name == format!("y{at}"))
        };
        // The one target of a new dataset can have another name.
        let by_place = known.len() == targets.len()
            && (known.len() == 1 || numbered(&known) || numbered(targets));
        let column = |(at, name): (usize, &String)| {
            let named = known.iter().position(|known| known == name);
            named
                .or(by_place.then_some(at))
                .ok_or_else(|| format!("the dataset has no target {name}"))
        };
        let columns = targets.iter().enumerate().map(column);
        let columns = columns.collect::<Result<Vec<_>, _>>()?;
        let mask = &self.raw["target_mask"]["values"];
        let cell = |values: &Value, row: usize, column: usize| match &values[row] {
            Value::Array(cells) => cells[column].clone(),
            cell => cell.clone(),
        };
        let row = |at: &usize| {
            let cells = columns.iter().map(|column| match cell(mask, *at, *column) {
                Value::Bool(false) => Value::Null,
                _ => cell(values, *at, *column),
            });
            cells.collect()
        };
        Ok(Some(at.iter().map(row).collect()))
    }

    fn column(&self, name: &str) -> Result<&'a Vec<Value>, String> {
        let columns = self.raw["metadata"].as_object();
        let found = columns.and_then(|columns| columns.get(name));
        found.and_then(Value::as_array).ok_or_else(|| {
            let columns = columns.into_iter().flat_map(|columns| columns.keys());
            let columns = columns.cloned().collect::<Vec<_>>().join(", ");
            format!("the dataset has no metadata column {name}; it has: {columns}")
        })
    }

    fn units(&self, at: &[usize], name: &str) -> Result<Vec<String>, String> {
        let cells = match name {
            OWN_UNITS => self.raw[OWN_UNITS].as_array(),
            _ => Some(self.column(name)?),
        };
        let cells = cells.ok_or("the dataset has no independent_unit_ids")?;
        let ids = self.raw["sample_ids"].as_array();
        let cell = |at: &usize| {
            let refusal = || {
                format!(
                    "sample {} has no {name}",
                    ids.map_or(&Value::Null, |i| &i[*at])
                )
            };
            io::metadata_text(&cells[*at]).ok_or_else(refusal)
        };
        at.iter().map(cell).collect()
    }
}
