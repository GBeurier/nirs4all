//! Conformal calibration of the model of a recipe run, with the operators of Methods or of
//! a host, on a labelled dataset that it never saw.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::PortablePredictorPackage;
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::conformal::{calibrate_n4a_predictions, load_n4a_calibration, CALIBRATION_MEMBER};
use crate::conformal_rows::{
    calibrate_predictions, ConformalOptions, ConformalRows, PredictionCalibration, RowIdentity,
};
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_file::open_n4a_file;
use crate::n4a_owner_native::{predict_rows, recipe_record, ModelFile};
use crate::n4a_owner_portable::{read_stored_training, StoredFit};
use crate::pipeline_workflow::dsl_repetitions::one_row_per_sample;
use crate::pipeline_workflow::dsl_sources::{new_rows, with_unread};
use crate::pipeline_workflow::{parent_of_plan, unnamed_of_plan, FittedPipeline};

/// Calibrate the model of a run on the rows of `dataset`, or apply `calibration` to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelCalibration {
    /// The record of the run. A `.n4a` file can hold it instead.
    pub model: Option<Value>,
    /// Predictions made by the caller on the selected rows.
    pub points: Option<Points>,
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

    fn empty(&self, record: &Value) -> String {
        let known = names(&record["dataset"]["partitions"]["values"]);
        let list = |names: BTreeSet<String>| Vec::from_iter(names).join(", ");
        let known = list(known.into_iter().collect());
        match (&self.partitions, &self.samples) {
            (Some(asked), None) => {
                let asked = list(asked.clone());
                format!(
                    "the dataset has no row in the partition {asked}. Its partitions are: {known}"
                )
            }
            _ => "the dataset has none of these rows".into(),
        }
    }
}

/// Only these rows reach the model. The full record stays beside them for training units.
pub(crate) fn selected(record: &Value, part: Option<&Part>) -> Result<Value, String> {
    let mut rows = io::normalize_dataset(record)?;
    if let Some(part) = part {
        let labelled = Labelled::of(&rows)?;
        let ids = names(&labelled.raw["sample_ids"]);
        let keep = ids
            .iter()
            .enumerate()
            .map(|(at, name)| part.has(&labelled, at, name))
            .collect::<Vec<_>>();
        if !keep.contains(&true) {
            return Err(part.empty(&rows));
        }
        nirs4all_io_core::training_record::keep_rows(&mut rows, &keep);
    }
    Ok(rows)
}

/// A run can answer several times with the opened pipeline. A single fit replays its archive.
pub(crate) enum Model<'a> {
    Run(Value, Box<FittedPipeline>),
    Fit(
        Box<OwnedN4a>,
        Box<dag_ml_core::InitialFullRefitPackage>,
        Value,
        &'a Path,
    ),
}

impl<'a> Model<'a> {
    pub(crate) fn run(model: Value, library: &Path, run_id: &str) -> Result<Self, String> {
        let run = FittedPipeline::open(&model, library, run_id)?;
        Ok(Self::Run(model, Box::new(run)))
    }

    /// The second result says whether the file also holds a calibration.
    pub(crate) fn open(
        model: Option<Value>,
        path: Option<&Path>,
        library: &'a Path,
        run_id: &str,
        budget: N4aMemoryBudget,
    ) -> Result<(Self, bool), String> {
        let Some(path) = path else {
            let model = model.ok_or("give the `model`, the record of a run")?;
            return Ok((Self::run(model, library, run_id)?, false));
        };
        if model.is_some() {
            return Err("the file holds the model; leave `model` out".into());
        }
        let file = open_n4a_file(path, budget).map_err(text)?;
        let calibrated = file.member_digest(CALIBRATION_MEMBER).is_some();
        let model = if ModelFile::of(file.manifest()) == Some(ModelFile::Fit) {
            let stored = read_stored_training(&file, budget).map_err(text)?;
            let config = stored.config();
            let StoredFit::Unscored(fit) = stored.fit else {
                return Err("expected a model of one fit".into());
            };
            #[cfg(not(target_arch = "wasm32"))]
            let file = file.into_owned(budget).map_err(text)?;
            Self::Fit(Box::new(file), fit, config, library)
        } else {
            Self::run(recipe_record(&file).map_err(text)?, library, run_id)?
        };
        Ok((model, calibrated))
    }

    pub(crate) fn config(&self) -> &Value {
        match self {
            Self::Run(record, _) => &record["config"],
            Self::Fit(_, _, config, _) => config,
        }
    }

    pub(crate) fn plan(&self) -> &dag_ml_core::ExecutionPlan {
        match self {
            Self::Run(_, run) => &run.package().effective_plan,
            Self::Fit(_, fit, _, _) => &fit.effective_plan,
        }
    }

    pub(crate) fn training(&self) -> BTreeSet<String> {
        match self {
            Self::Run(_, run) => training_samples(run.package()),
            Self::Fit(_, fit, _, _) => fit
                .training_relations
                .records
                .iter()
                .flat_map(|row| std::iter::once(&row.sample_id).chain(&row.origin_sample_id))
                .map(ToString::to_string)
                .collect(),
        }
    }
}

impl ModelCalibration {
    pub(crate) fn calibrate(
        &self,
        pipeline: &mut Model,
        run_id: &str,
    ) -> Result<(ConformalRows, ConformalOptions), String> {
        let mut options = self
            .options
            .clone()
            .ok_or("a calibration needs `options`")?;
        let (mut points, record) =
            Points::of(pipeline, &self.dataset, self.partition.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        unit_of_scans(&mut options, &record, &self.repetition);
        let rows = points.rows(&record, None, &mut options, &[])?.rows;
        options.training_ids = points.named_training(options.training_ids.as_ref());
        let trained = pipeline.training();
        let unnamed = unnamed_of_plan(pipeline.plan());
        let same = rows.row_identity.is_of(parent_of_plan(pipeline.plan()));
        let numbers = &rows.row_identity.numbered_rows;
        if let Some(known) = known_samples(trained, unnamed, rows.names(), numbers, same) {
            know_units(&mut options, &record, &known);
            let ids = options.training_ids.get_or_insert_with(BTreeSet::new);
            ids.extend(known);
        }
        Ok((rows, options))
    }

    pub(crate) fn apply(
        &self,
        pipeline: &mut Model,
        calibration: &PredictionCalibration,
        run_id: &str,
    ) -> Result<Value, String> {
        let mut options = calibration.options.clone();
        let (mut points, record) =
            Points::of(pipeline, &self.dataset, self.partition.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        let rows = points.rows(&record, None, &mut options, &[])?.rows;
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
    let mut request: ModelCalibration = serde_json::from_str(request).map_err(text)?;
    if destination.is_some() && archive.is_none() {
        return Err("a destination needs the `.n4a` file of the model".into());
    }
    if let Some(mut points) = request.points.take() {
        if request.model.is_some() || archive.is_some() || request.calibration.is_some() {
            return Err("give predictions or a model".into());
        }
        let mut options = request.options.ok_or("a calibration needs `options`")?;
        let record = io::normalize_dataset(&request.dataset)?;
        points.row_identity = RowIdentity::of_dataset(&record);
        unit_of_scans(&mut options, &record, &request.repetition);
        let rows = points
            .rows(&record, request.partition.as_ref(), &mut options, &[])?
            .rows;
        if let Some(known) = points.named_training(options.training_ids.as_ref()) {
            know_units(&mut options, &record, &known);
            options.training_ids = Some(known);
        }
        return Ok(json!(calibrate_predictions(&rows, &options)?));
    }
    let (mut pipeline, _) = Model::open(request.model.take(), archive, library, run_id, budget)?;
    if let Some(path) = archive {
        if matches!(pipeline, Model::Run(..)) && request.options.is_some() && destination.is_none()
        {
            return Err(
                "with an archive, give options and a destination, or a dataset alone".into(),
            );
        }
        if request.calibration.is_some() {
            return Err("the file holds the calibration; leave `calibration` out".into());
        }
        if request.options.is_none() && destination.is_none() {
            request.calibration = Some(json!(load_n4a_calibration(path, budget)?));
        }
    }
    match (&request.options, request.calibration.take()) {
        (Some(_), None) => {
            let (rows, options) = request.calibrate(&mut pipeline, run_id)?;
            if let (Some(path), Some(destination)) = (archive, destination) {
                return calibrate_n4a_predictions(path, &rows, options, destination, budget)
                    .map(|calibration| json!(calibration));
            }
            Ok(json!(calibrate_predictions(&rows, &options)?))
        }
        (None, Some(stored)) => {
            let calibration = PredictionCalibration::from_value(stored)?;
            request.apply(&mut pipeline, &calibration, run_id)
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
/// alone. Another name that is in both is one sample everywhere.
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
    /// See [`known_samples`].
    #[serde(skip)]
    pub row_identity: RowIdentity,
}

impl Points {
    /// Names supplied by the caller cannot identify positions in an unnamed dataset.
    pub(crate) fn named_training(
        &self,
        ids: Option<&BTreeSet<String>>,
    ) -> Option<BTreeSet<String>> {
        ids.map(|ids| {
            ids.difference(&self.row_identity.numbered_rows)
                .cloned()
                .collect()
        })
    }

    /// The predictions of a run, and the dataset with one row for each predicted sample.
    pub(crate) fn of(
        pipeline: &mut Model,
        dataset: &Value,
        part: Option<&Part>,
        run_id: &str,
    ) -> Result<(Self, Value), String> {
        let selected = selected(dataset, part)?;
        let answer = match pipeline {
            Model::Run(model, run) => {
                let template = &run.package().template;
                let config = with_unread(model["config"].clone(), &template.graph);
                let signed = template
                    .campaign
                    .metadata
                    .get("raw_source_schema")
                    .unwrap_or(&Value::Null);
                run.answer(new_rows(&config, signed, &selected)?, run_id)?
            }
            Model::Fit(file, _, _, library) => {
                predict_rows(file, &json!({"dataset":selected}), library, run_id).map_err(text)?
            }
        };
        let warnings = names(&answer["warnings"]);
        let config = pipeline.config();
        let source = config["source_id"].as_str().unwrap_or_default();
        let scans = config["repetitions"].as_u64().map(|count| count as usize);
        let reshaped = match scans {
            Some(_) => one_row_per_sample(dataset, &config["pipeline"]["dsl"], source, scans)?,
            None => None,
        };
        let record = match reshaped {
            Some(reshaped) => reshaped.record,
            None if part.is_none() => selected,
            None => io::normalize_dataset(dataset)?,
        };
        let [output] = answer["outputs"].as_array().map_or(&[][..], Vec::as_slice) else {
            return Err("this reads a model with one output".into());
        };
        let block = &output["predictions"][0];
        let mut points = Self {
            target_names: Some(names(&block["target_names"])),
            warnings,
            row_identity: RowIdentity {
                dataset: None,
                numbered_rows: io::unnamed_rows(&record),
            },
            ..Self::default()
        };
        points.sample_ids = names(&block["sample_ids"]);
        let kind = output["binding"]["prediction_kind"].as_str();
        if kind == Some("regression_point")
            || (kind.is_none()
                && answer["class_labels"].as_array().is_none_or(Vec::is_empty)
                && answer["classification_probabilities"].is_null())
        {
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
        if kind == Some("class_label") || kind.is_none() {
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
            let metadata = &pipeline.plan().campaign.metadata;
            let numbers = metadata.get(crate::pipeline_workflow::dsl_pipeline::CLASS_VALUES);
            let classes = named.or_else(|| numbers?[0].as_array());
            points.classes = classes.cloned().unwrap_or_default();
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
        let count = self.sample_ids.len();
        if self.values.len() != count || labels.is_some_and(|labels| labels.len() != count) {
            return Err(format!(
                "the model gives {} predictions for {count} rows",
                self.values.len()
            ));
        }
        let labels_only = labels.is_some() && self.values.first().is_some_and(Vec::is_empty);
        let width = if labels_only {
            0
        } else if self.classes.is_empty() && labels.is_none() {
            self.targets(record).len()
        } else {
            self.classes.len()
        };
        if self.values.iter().any(|row| row.len() != width) {
            return Err(format!("each prediction needs {width} values"));
        }
        if labels_only && !options.coverages.is_empty() {
            return Err("this classifier gives no class probabilities, which a calibration needs; use a classifier with probabilities".into());
        }
        // IO writes Boolean targets as 0 and 1. A fitted classifier can still name them false and true.
        let class = |value: &Value| match value {
            Value::Bool(value) => json!(u8::from(*value)),
            value => value.clone(),
        };
        options.classes = self.classes.iter().map(class).collect();
        let labelled = Labelled::of(record)?;
        let (mut at, mut rows) = (Vec::new(), ConformalRows::default());
        rows.warnings.clone_from(&self.warnings);
        rows.row_identity.clone_from(&self.row_identity);
        let mut seen = Vec::new();
        let mut copies = 0;
        for (place, (name, values)) in self.sample_ids.iter().zip(&self.values).enumerate() {
            let row = labelled.place.get(name.as_str()).copied();
            let row =
                row.ok_or_else(|| format!("the prediction names an unknown sample {name}"))?;
            if partition.is_none_or(|part| part.has(&labelled, row, name)) {
                if !record["copy_of"][row].is_null() {
                    copies += 1;
                    continue;
                }
                at.push(row);
                rows.sample_ids.push(name.clone());
                rows.predictions.push(values.clone());
                seen.extend(labels.map(|labels| class(&labels[place])));
            }
        }
        if copies > 0 {
            let noun = if copies == 1 { "copy" } else { "copies" };
            let warning =
                format!("Excluded {copies} {noun} of training rows from the observations");
            if at.is_empty() {
                return Err(format!("{warning}. No observations remain"));
            }
            rows.warnings.push(warning);
        } else if at.is_empty() {
            return Err(partition.map_or_else(
                || "the dataset has none of these rows".into(),
                |part| part.empty(record),
            ));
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
                row_identity: rows.row_identity.clone(),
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
    pub(crate) fn predicted_classes(&self, classes: &[Value]) -> Result<Vec<Value>, String> {
        if !self.labels.is_empty() || classes.is_empty() {
            return Ok(self.labels.clone());
        }
        if let [only] = classes {
            return Ok(vec![only.clone(); self.rows.predictions.len()]);
        }
        self.rows
            .predictions
            .iter()
            .map(|row| {
                let best = dag_ml_core::probability_class(row.iter().copied()).map_err(text)?;
                Ok(classes[best].clone())
            })
            .collect()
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
