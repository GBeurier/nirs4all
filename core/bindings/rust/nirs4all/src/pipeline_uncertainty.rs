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
    calibrate_predictions, infer_classes, label, probability_columns, ConformalOptions,
    ConformalRows, PredictionCalibration, RowIdentity,
};
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_file::open_n4a_file;
use crate::n4a_owner_native::{predict_rows, recipe_record, ModelFile};
use crate::n4a_owner_portable::{read_stored_training, StoredFit};
use crate::pipeline_robustness::{prediction_rows, Callback};
use crate::pipeline_workflow::dsl_repetitions::one_row_per_sample;
use crate::pipeline_workflow::dsl_sources::{new_rows, with_unread};
use crate::pipeline_workflow::{parent_of_plan, samples_of_plan, unnamed_of_plan, FittedPipeline};

/// Calibrate the model of a run on the rows of `dataset`, or apply `calibration` to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelCalibration {
    /// The record of the run. A `.n4a` file can hold it instead.
    pub model: Option<Value>,
    /// Predictions made by the caller on the selected rows.
    pub points: Option<Points>,
    callback: Option<Callback>,
    pub dataset: Value,
    /// Every row of the dataset without it.
    #[serde(default)]
    pub selector: Option<Value>,
    /// The metadata columns are `unit` and `group_by`; the model gives `classes`.
    pub options: Option<ConformalOptions>,
    pub calibration: Option<Value>,
    /// The repeated scans that `dataset` declares, see [`unit_of_scans`].
    #[serde(default)]
    pub repetition: Value,
}

/// Only these rows reach the model. The full record stays beside them for training units.
pub(crate) fn selected(record: &Value, selector: Option<&Value>) -> Result<Value, String> {
    let mut rows = io::normalize_dataset(record)?;
    if let Some(selector) = selector {
        let keep = nirs4all_io_core::dataset_view::row_mask(&rows, selector)?;
        if !keep.contains(&true) {
            if let Some(part) = selector
                .as_object()
                .filter(|s| s.len() == 1)
                .and_then(|s| s.get("partition")?.as_str())
            {
                let mut known = names(&rows["dataset"]["partitions"]["values"]);
                known.sort();
                known.dedup();
                return Err(format!(
                    "the dataset has no row in the partition {part}. Its partitions are: {}",
                    known.join(", ")
                ));
            }
            return Err(format!("the dataset has no rows matching {selector}"));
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
    pub(crate) fn run(mut model: Value, library: &Path, run_id: &str) -> Result<Self, String> {
        crate::read_run::select_run(&mut model)?;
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
        #[cfg(not(target_arch = "wasm32"))]
        if path.is_dir() {
            let model = crate::archive_command::models::load(path, false)
                .map_err(text)?
                .unwrap();
            return Ok((Self::run(model, library, run_id)?, false));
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
            Points::of(pipeline, &self.dataset, self.selector.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        unit_of_scans(&mut options, &record, &self.repetition);
        let rows = points.rows(&record, None, &mut options, &[])?.rows;
        options.training_ids = points.named_training(options.training_ids.as_ref());
        let trained = pipeline.training();
        let unnamed = unnamed_of_plan(pipeline.plan());
        let same = rows.row_identity.is_of(parent_of_plan(pipeline.plan()));
        let samples = samples_of_plan(pipeline.plan());
        if let Some(known) = known_samples(trained, unnamed, &samples, &rows, same) {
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
            Points::of(pipeline, &self.dataset, self.selector.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        let rows = points.rows(&record, None, &mut options, &[])?.rows;
        calibration.apply(&rows)
    }
}

/// Calibrate the model of a run on a labelled dataset, or predict a dataset with its
/// calibration. With `archive`, a `.n4a` file holds the model; a calibration is then written
/// with the model to `destination`, and a prediction reads it from the file.
pub fn calibrate(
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
    if (request.callback.is_some() || request.points.is_some())
        && (request.model.is_some() || archive.is_some() || request.calibration.is_some())
    {
        return Err("give predictions or a model".into());
    }
    if let Some(callback) = request.callback.take() {
        if request.points.is_some() {
            return Err("give a callback or predictions".into());
        }
        match callback {
            Callback::Batch(0) => {
                let batch = prediction_rows(&request.dataset, request.selector.as_ref())?;
                return Ok(json!({"predict": [batch]}));
            }
            Callback::Answers(mut answers) if answers.len() == 1 => {
                let ids = Points::requested(&request.dataset, request.selector.as_ref())?;
                request.points = Some(answers.remove(0).in_order(&ids)?);
            }
            _ => return Err("calibration needs one prediction batch".into()),
        }
    }
    if let Some(mut points) = request.points.take() {
        let mut options = request.options.ok_or("a calibration needs `options`")?;
        let record = io::normalize_dataset(&request.dataset)?;
        points.row_identity = RowIdentity::of_dataset(&record);
        unit_of_scans(&mut options, &record, &request.repetition);
        let rows = points
            .rows(&record, request.selector.as_ref(), &mut options, &[])?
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
    let mut samples = samples.map(ToString::to_string).collect::<BTreeSet<_>>();
    let named = samples_of_plan(&package.effective_plan);
    let named = named.into_iter().filter(|(row, _)| samples.contains(row));
    let named = named.map(|(_, sample)| sample).collect::<Vec<_>>();
    samples.extend(named);
    samples
}

/// Rows that are compared with those of a training.
pub(crate) trait NamedRows {
    /// The names of the rows and of their samples.
    fn all_names(&self) -> impl Iterator<Item = &String>;
    /// Those that nobody gave.
    fn numbers(&self) -> &BTreeSet<String>;
    /// Whether the user named each row, or its sample.
    fn are_named(&self) -> bool {
        !self.all_names().any(|name| self.numbers().contains(name))
    }
}

impl NamedRows for ConformalRows {
    fn all_names(&self) -> impl Iterator<Item = &String> {
        self.names()
    }
    fn numbers(&self) -> &BTreeSet<String> {
        &self.row_identity.numbered_rows
    }
    fn are_named(&self) -> bool {
        let samples = self.origin_ids.as_ref().unwrap_or(&self.sample_ids);
        let mut names = self.sample_ids.iter().zip(samples);
        names.all(|names| !(self.numbers().contains(names.0) && self.numbers().contains(names.1)))
    }
}

/// The names of rows, and those that nobody gave.
impl NamedRows for (&[String], &BTreeSet<String>) {
    fn all_names(&self) -> impl Iterator<Item = &String> {
        self.0.iter()
    }
    fn numbers(&self) -> &BTreeSet<String> {
        self.1
    }
}

/// The samples of `trained` that the names of other `rows` can be compared with, or `None` when
/// nobody can know whether the model has seen these rows. `unnamed` are the names of the training
/// that nobody gave, and `samples` those of their samples. Two rows that nobody named are the same
/// in the `same` dataset alone. Another name that is in both is one sample everywhere.
pub(crate) fn known_samples(
    mut trained: BTreeSet<String>,
    unnamed: Option<BTreeSet<String>>,
    samples: &BTreeMap<String, String>,
    rows: &impl NamedRows,
    same: bool,
) -> Option<BTreeSet<String>> {
    if same {
        return Some(trained);
    }
    let is_named = |name: &String| {
        let unnamed = unnamed.as_ref();
        unnamed.is_some_and(|all| !all.contains(name)) || samples.contains_key(name)
    };
    let every = trained.iter().all(is_named) && rows.are_named();
    let unnamed = unnamed.unwrap_or_default();
    trained.retain(|name| !unnamed.contains(name) && !rows.numbers().contains(name));
    let seen = every || rows.all_names().any(|name| trained.contains(name));
    seen.then_some(trained)
}

/// The scans of one sample are one unit of a calibration that names none: `repetition` is their
/// column. The units that the record has itself come first.
pub(crate) fn unit_of_scans(options: &mut ConformalOptions, record: &Value, repetition: &Value) {
    let raw = &record["dataset"];
    let column = repetition.as_str();
    let column = column.filter(|column| raw["metadata"][*column].is_array());
    if options.unit.is_none() && raw[OWN_UNITS].is_null() {
        options.unit = column.map(String::from);
    }
    // The samples are the only names of the scans: the training compares them with its own samples.
    // For scans with their own names, `column` can hold a unit that the training knows nothing of.
    let samples = column.is_some_and(|column| raw["metadata"][column] == record["origin_ids"]);
    let unnamed = io::unnamed_rows(record);
    let scans = raw["sample_ids"].as_array().into_iter().flatten();
    let nameless = scans
        .filter_map(Value::as_str)
        .all(|id| unnamed.contains(id));
    options.unit_is_sample = samples && nameless && options.unit.as_deref() == column;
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
    /// Headings of a table supplied by the host.
    #[serde(default)]
    pub prediction_names: Vec<String>,
    #[serde(default)]
    pub counted_predictions: bool,
    /// Class of each column. Empty for a regression.
    #[serde(default)]
    pub classes: Vec<Value>,
    /// The class that the model names for each row. The most probable one without them.
    #[serde(default)]
    pub labels: Option<Vec<Value>>,
    /// Every target of the dataset without them.
    #[serde(default)]
    pub target_names: Option<Vec<String>>,
    #[serde(skip)]
    pub unnamed_targets: bool,
    /// What the user has to know about the rows.
    #[serde(skip)]
    pub warnings: Vec<String>,
    /// See [`known_samples`].
    #[serde(skip)]
    pub row_identity: RowIdentity,
}

impl Points {
    pub(crate) fn requested(dataset: &Value, part: Option<&Value>) -> Result<Vec<String>, String> {
        Ok(names(&selected(dataset, part)?["dataset"]["sample_ids"]))
    }

    pub(crate) fn in_order(self, ids: &[String]) -> Result<Self, String> {
        if self.sample_ids != ids {
            return Err("the predictor gives other sample_ids than the rows, or another order than the rows".into());
        }
        Ok(self)
    }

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
        part: Option<&Value>,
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
        let mut record = match reshaped {
            Some(reshaped) => reshaped.record,
            None if part.is_none() => selected,
            None => io::normalize_dataset(dataset)?,
        };
        let metadata = &pipeline.plan().campaign.metadata;
        crate::pipeline_workflow::dsl_cut_target::cut_as_learned(&mut record, metadata)?;
        let [output] = answer["outputs"].as_array().map_or(&[][..], Vec::as_slice) else {
            return Err("this reads a model with one output".into());
        };
        let block = &output["predictions"][0];
        let mut points = Self {
            target_names: Some(names(&block["target_names"])),
            unnamed_targets: metadata.contains_key(io::UNNAMED_TARGETS),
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
    /// columns `others`. `selector` keeps its rows alone.
    pub(crate) fn rows(
        &self,
        record: &Value,
        selector: Option<&Value>,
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
        let targets = self.targets(record);
        let mut classes = self.classes.clone();
        let names = &self.prediction_names;
        infer_classes(&mut classes, names, targets.len());
        let width = if labels_only {
            0
        } else if classes.is_empty() && labels.is_none() {
            targets.len()
        } else {
            classes.len()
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
        options.classes = classes.iter().map(class).collect();
        let labelled = Labelled::of(record)?;
        let (mut at, mut rows) = (Vec::new(), ConformalRows::default());
        rows.warnings.clone_from(&self.warnings);
        rows.row_identity.clone_from(&self.row_identity);
        let order = if width == 0 {
            vec![]
        } else if !classes.is_empty() {
            rows.prediction_names = options
                .classes
                .iter()
                .map(label)
                .collect::<Result<_, _>>()?;
            probability_columns(
                &classes,
                names,
                self.counted_predictions,
                false,
                &mut rows.warnings,
            )?
        } else if self.target_names.is_some() {
            if !self.unnamed_targets {
                rows.prediction_names = targets;
            }
            (0..width).collect()
        } else {
            // Outside predictions follow the order of the dataset for scoring.
            use nirs4all_io_core::training_record::{target_columns, target_labels};
            let wanted = target_labels(labelled.raw).0;
            nirs4all_io_core::dataset_rows::check_target_names(names, width)?;
            let order = target_columns(
                &wanted,
                width,
                names,
                width,
                self.counted_predictions,
                &mut rows.warnings,
            )?;
            rows.prediction_names = if wanted.is_empty() && !names.is_empty() {
                order.iter().map(|&i| names[i].clone()).collect()
            } else {
                wanted
            };
            order
        };
        let keep = selector
            .map(|s| nirs4all_io_core::dataset_view::row_mask(record, s))
            .transpose()?;
        let mut seen = Vec::new();
        let mut copies = 0;
        for (place, (name, values)) in self.sample_ids.iter().zip(&self.values).enumerate() {
            let row = labelled.place.get(name.as_str()).copied();
            let row =
                row.ok_or_else(|| format!("the prediction names an unknown sample {name}"))?;
            if keep.as_ref().is_none_or(|mask| mask[row]) {
                if !record["copy_of"][row].is_null() {
                    copies += 1;
                    continue;
                }
                at.push(row);
                rows.sample_ids.push(name.clone());
                rows.predictions
                    .push(order.iter().map(|&i| values[i]).collect());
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
            return Err("the dataset has none of these rows".into());
        }
        rows.origin_ids = Some(at.iter().map(|at| labelled.origins[*at].clone()).collect());
        rows.truth = labelled.truth(&at, self, &mut rows)?;
        let absent = |unit: &str| labelled.raw["metadata"][unit].is_null();
        rows.unit_ids = match &options.unit {
            // New rows without this column are named by their samples.
            Some(unit) if options.unit_is_sample && absent(unit) => None,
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
                prediction_names: rows.prediction_names.clone(),
                truth_names: rows.truth_names.clone(),
                counted_predictions: rows.counted_predictions,
                counted_truth: rows.counted_truth,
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

pub(crate) fn names(value: &Value) -> Vec<String> {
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
    fn truth(
        &self,
        at: &[usize],
        points: &Points,
        rows: &mut ConformalRows,
    ) -> Result<Option<Vec<Vec<Value>>>, String> {
        let values = &self.raw["y"]["values"];
        if values.is_null() {
            return Ok(None);
        }
        use nirs4all_io_core::training_record::{target_columns, target_labels};
        let (known, width) = target_labels(self.raw);
        let targets = points.target_names.as_deref().unwrap_or(&known);
        let count = points.target_names.as_ref().map_or(width, Vec::len);
        let names = if points.unnamed_targets { &[] } else { targets };
        let columns = target_columns(
            names,
            count,
            &known,
            width,
            self.raw["counted_targets"] == true,
            &mut rows.warnings,
        )?;
        // Keep the names of the measured columns when the model had none.
        if points.unnamed_targets && !known.is_empty() && rows.prediction_names.is_empty() {
            rows.prediction_names = columns.iter().map(|&i| known[i].clone()).collect();
        }
        rows.truth_names.clone_from(&rows.prediction_names);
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

#[test]
fn validation_rows_can_calibrate_only_when_they_did_not_choose_the_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let library = Path::new(&library);
    let data = crate::test_fixture::dense_training_record();
    let split = json!({"id":"split:rows","refit_scope":"holdout_train",
        "params":{"class":"n4m:splitters.kennard_stone","test_size":0.5}});
    for (alphas, guarantee) in [
        (json!([1.0]), "active"),
        (json!([1.0, 10.0]), "invalidated"),
    ] {
        let model = json!({"class":"n4m:models.regularized.ridge","params":{"scale_x":false,"alpha":{"_or_":alphas}}});
        let recipe = json!({"schema":"dag-ml.pipeline-dsl.v1",
            "dsl":{"split_invocation":split,"pipeline":[{"model":model}]}});
        let request = json!({"dataset":data,"pipeline":recipe});
        let run = crate::pipeline_workflow::run(&request, "spectra", library, "train").unwrap();
        let query =
            json!({"name":"query","filters":{"partition":"val","fold_id":"avg"},"arrays":true});
        let rows = crate::results_read::read_results(&run["results"], &query).unwrap();
        let measured = rows[0]["sample_ids"].as_array().unwrap();
        let mut held = data.clone();
        for (i, id) in data["origin_ids"].as_array().unwrap().iter().enumerate() {
            if measured.contains(id) {
                held["dataset"]["partitions"]["values"][i] = json!("test");
            }
        }
        let request = json!({"dataset":held,"model":run,"selector":{"partition":"test"},
            "options":{"coverages":[0.8],"multi_target_policy":"marginal","small_sample_policy":"error"}});
        let answer = calibrate(
            &request.to_string(),
            None,
            None,
            library,
            "calibrate",
            N4aMemoryBudget::default(),
        )
        .unwrap();
        assert_eq!(answer["guarantee"], guarantee);
    }
}
