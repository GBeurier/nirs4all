//! Conformal calibration of the model of a recipe run, with the operators of Methods or of
//! a host, on a labelled dataset that it never saw.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::{PortablePredictorPackage, TrainingInfluenceKind};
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
use crate::pipeline_workflow::{content_of, FittedPipeline};

/// Calibrate the model of a run on the rows of `dataset`, or apply `calibration` to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelCalibration {
    /// The record of the run. A `.n4a` file can hold it instead.
    pub model: Option<Value>,
    pub dataset: Value,
    /// The rows of one partition of the dataset; every row without it.
    #[serde(default)]
    pub partition: Option<String>,
    /// The metadata columns are `unit` and `group_by`; the model gives `classes`.
    pub options: Option<ConformalOptions>,
    pub calibration: Option<Value>,
    /// The host found the rows of `dataset` in the dataset of the run: equal names are the
    /// same rows. Without it, see [`known_samples`].
    #[serde(default)]
    pub same_names: bool,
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
        let rows = self.rows(model, &mut pipeline, &mut options, run_id)?;
        let same = self.same_names || {
            let given = io::labelled_dataset_content_identity(&self.dataset).ok();
            given.is_some() && given.as_ref() == content_of(model)
        };
        let names = rows
            .sample_ids
            .iter()
            .chain(rows.origin_ids.iter().flatten());
        let trained = training_samples(model, pipeline.package());
        if let Some(known) = known_samples(trained, names, same) {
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
        let rows = self.rows(model, &mut pipeline, &mut options, run_id)?;
        let mut answer = calibration.apply(&rows)?;
        answer["warnings"] = json!(rows.warnings);
        Ok(answer)
    }

    fn rows(
        &self,
        model: &Value,
        pipeline: &mut FittedPipeline,
        options: &mut ConformalOptions,
        run_id: &str,
    ) -> Result<ConformalRows, String> {
        let (points, record) = Points::of(model, pipeline, &self.dataset, run_id)?;
        let part = self.partition.as_deref();
        points
            .rows(&record, part, options, &[])
            .map(|seen| seen.rows)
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

/// Samples that fitted the model, and those whose score selected it. DAG-ML records the
/// selection of a single candidate too, which chose nothing.
pub(crate) fn training_samples(
    model: &Value,
    package: &PortablePredictorPackage,
) -> BTreeSet<String> {
    let searches = model["results"]["manifest"]["run"]["searches"].as_array();
    let searched = searches.is_some_and(|searches| !searches.is_empty());
    let chosen = searched || package.effective_plan.variants.len() > 1;
    let mut samples = BTreeSet::new();
    let entries = package.training_influence.entries.iter();
    for entry in entries.filter(|e| chosen || e.kind != TrainingInfluenceKind::HpoSelection) {
        let ids = entry.physical_sample_ids.iter();
        samples.extend(ids.chain(&entry.origin_sample_ids).map(ToString::to_string));
    }
    samples
}

/// The samples of `trained` that the `names` of other rows can be compared with, or `None` when
/// nobody can know whether the model has seen these rows. A row without a name has its number,
/// as `s0`, which is the same row in the `same` dataset alone. A name that is in both is one
/// sample in every dataset.
pub(crate) fn known_samples<'a>(
    mut trained: BTreeSet<String>,
    mut names: impl Iterator<Item = &'a String> + Clone,
    same: bool,
) -> Option<BTreeSet<String>> {
    // The rows apart of a search have their part before the number: `score:s0`.
    let numbered = |name: &String| io::is_row_number(name.rsplit(':').next().unwrap_or(name));
    if same || !trained.iter().any(numbered) && !names.clone().any(numbered) {
        return Some(trained);
    }
    trained.retain(|name| !numbered(name));
    names.any(|name| trained.contains(name)).then_some(trained)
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
        partition: Option<&str>,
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
        let mut seen = Vec::new();
        for (place, (name, values)) in self.sample_ids.iter().zip(&self.values).enumerate() {
            let row = labelled.place.get(name.as_str()).copied();
            let row =
                row.ok_or_else(|| format!("the prediction names an unknown sample {name}"))?;
            let part = &record["dataset"]["partitions"]["values"][row];
            if partition.is_none_or(|kept| part == kept) {
                at.push(row);
                rows.sample_ids.push(name.clone());
                rows.predictions.push(values.clone());
                seen.extend(labels.map(|labels| labels[place].clone()));
            }
        }
        if at.is_empty() {
            let part = partition.unwrap_or("any");
            return Err(format!("the dataset has no row in the partition {part}"));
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
        let column = |name: &String| match known.iter().position(|known| known == name) {
            Some(column) => Ok(column),
            // The one target of a new dataset can have another name.
            None if known.len() == 1 && targets.len() == 1 => Ok(0),
            None => Err(format!("the dataset has no target {name}")),
        };
        let columns = targets.iter().map(column).collect::<Result<Vec<_>, _>>()?;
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
