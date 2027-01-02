//! Conformal calibration of the model of a recipe run, with the operators of Methods or of
//! a host, on a labelled dataset that it never saw.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{
    ClassificationProbabilityBlock, ExecutionPlan, InitialFullRefitPackage,
    PortablePredictorPackage, PredictionBlock, PredictionKind,
};
use dag_ml_data_crate::{Codes, NONE};
use dag_ml_results::files::GIVEN_NUMBERS;
use dag_ml_results::store::{Column as StoredColumn, Labels, ModelRole, RowRole, RunStore};
use nirs4all_io_core::dataset::{Cell, CheckedDataset, Column, Selector, TargetNames};
use serde::de::Error;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

use crate::conformal::write_calibrated;
use crate::conformal_rows::{
    calibrate_predictions, column_names, infer_classes, label, probability_columns, unnamed_rows,
    ConformalOptions, ConformalRows, PredictionCalibration, RowIdentity,
};
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_owner_native::{recipe_record, ModelFile, ModelPrediction};
use crate::n4a_owner_portable::{read_stored_training, StoredFit};
use crate::pipeline_robustness::{prediction_rows, Callback};
use crate::pipeline_workflow::dsl_cut_target::cut_as_learned;
use crate::pipeline_workflow::dsl_pipeline::CLASS_VALUES;
use crate::pipeline_workflow::dsl_repetitions::one_row_per_sample;
use crate::pipeline_workflow::dsl_sources::{column, new_rows, with_unread};
use crate::pipeline_workflow::{
    is_number, parent_of_plan, samples_of_plan, unnamed_of_plan, FittedPipeline, PARENT,
    UNNAMED_TARGETS,
};
use crate::request::Request;
use crate::run_folder::ModelPlace;
use crate::trained::Trained;

/// Calibrate a model on the rows of `dataset`, or apply `calibration` to them.
pub(crate) struct ModelCalibration {
    /// Predictions made by the caller on the selected rows.
    points: Option<Points>,
    callback: Option<Callback>,
    dataset: CheckedDataset,
    /// Every row of the dataset without it.
    selector: Option<Value>,
    /// The metadata columns are `unit` and `group_by`; the model gives `classes`.
    options: Option<ConformalOptions>,
    calibration: Option<Value>,
}

impl ModelCalibration {
    pub(crate) fn read(request: &Request) -> Result<Self, String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            points: Option<Points>,
            callback: Option<Callback>,
            dataset: Value,
            selector: Option<Value>,
            options: Option<ConformalOptions>,
            calibration: Option<Value>,
        }
        let read = Fields::deserialize(&request.fields).map_err(text)?;
        Ok(Self {
            points: read.points,
            callback: read.callback,
            dataset: request.datasets.of(&read.dataset)?.clone(),
            selector: read.selector,
            options: read.options,
            calibration: read.calibration,
        })
    }
}

/// The rows that the `selector` of a user wants.
pub(crate) fn selected(
    dataset: &CheckedDataset,
    selector: Option<&Value>,
) -> Result<CheckedDataset, String> {
    let Some(selector) = selector else {
        return Ok(dataset.clone());
    };
    let rows = dataset.rows_where(&Selector::read(selector)?)?;
    if rows.is_empty() {
        let only = selector.as_object().filter(|fields| fields.len() == 1);
        let Some(part) = only.and_then(|fields| fields.get("partition")?.as_str()) else {
            return Err(format!("the dataset has no rows matching {selector}"));
        };
        let known = dataset.rows.partition_sizes();
        let known = known.keys().map(|name| &**name).collect::<BTreeSet<_>>();
        return Err(format!(
            "the dataset has no row in the partition {part}. Its partitions are: {}",
            known.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    dataset.select(&rows)
}

/// A fitted model, and the samples that trained it when somebody names them.
pub(crate) struct Model<'a> {
    fitted: Fitted<'a>,
    trained: Option<TrainedOn>,
}

/// What answers for any number of datasets.
enum Fitted<'a> {
    Run {
        model: Trained,
        /// The recipe, with the sources that no step reads.
        config: Value,
        opened: Box<FittedPipeline>,
    },
    /// A single fit stays in its file.
    Fit {
        file: Arc<OwnedN4a>,
        package: Box<InitialFullRefitPackage>,
        config: Value,
        source_id: String,
        library: &'a Path,
    },
}

/// Where the model of a calibration or of a robustness audit is.
pub enum ModelAt<'a> {
    /// The language of the user has it, and the request has its predictions.
    Host,
    Place(ModelPlace<'a>),
    /// A model in memory, with the results of its run when somebody has them.
    Trained(Trained, Option<Arc<RunStore>>),
    File(Arc<OwnedN4a>, Option<Arc<RunStore>>),
}

impl<'a> From<Option<ModelPlace<'a>>> for ModelAt<'a> {
    fn from(place: Option<ModelPlace<'a>>) -> Self {
        place.map_or(Self::Host, Self::Place)
    }
}

impl From<&Trained> for ModelAt<'_> {
    fn from(model: &Trained) -> Self {
        Self::Trained(model.clone(), None)
    }
}

/// The predictions of a model with one output.
struct Answer {
    points: PredictionBlock,
    /// The file of a single fit does not say it.
    kind: Option<PredictionKind>,
    probabilities: Option<ClassificationProbabilityBlock>,
    /// The names of the classes, when the classes are not numbers.
    classes: Option<Vec<String>>,
    warnings: Vec<String>,
}

impl<'a> Model<'a> {
    pub(crate) fn run(model: Trained, library: &Path, run_id: &str) -> Result<Self, String> {
        let opened = FittedPipeline::open(&model, library, run_id)?;
        let package = opened.package();
        Ok(Self {
            trained: TrainedOn::of_package(package),
            fitted: Fitted::Run {
                config: with_unread(Value::clone(&model.config), &package.template.graph),
                model,
                opened: Box::new(opened),
            },
        })
    }

    /// The model, with its file when it is in one.
    pub(crate) fn open(
        at: ModelAt,
        library: &'a Path,
        run_id: &str,
        budget: N4aMemoryBudget,
    ) -> Result<(Self, Option<Arc<OwnedN4a>>), String> {
        let (file, run) = match at {
            ModelAt::Host => return Err("give the `model`, the record of a run".into()),
            ModelAt::Trained(model, run) => {
                let mut opened = Self::run(model, library, run_id)?;
                let named = run.as_deref().and_then(TrainedOn::of_run);
                opened.trained = named.or(opened.trained);
                return Ok((opened, None));
            }
            ModelAt::Place(place) => {
                let (file, run) = crate::model_contents::open_place(place, budget)?;
                (file, run.map(Arc::new))
            }
            ModelAt::File(file, run) => (file, run),
        };
        let mut opened = if ModelFile::of(file.manifest()) == Some(ModelFile::Fit) {
            let stored = read_stored_training(&*file, budget).map_err(text)?;
            let config = stored.config();
            let StoredFit::Unscored(package) = stored.fit else {
                return Err("expected a model of one fit".into());
            };
            Self {
                fitted: Fitted::Fit {
                    file: file.clone(),
                    package,
                    config,
                    source_id: stored.source_id,
                    library,
                },
                trained: None,
            }
        } else {
            Self::run(recipe_record(&*file).map_err(text)?, library, run_id)?
        };
        opened.trained = run.as_deref().and_then(TrainedOn::of_run);
        Ok((opened, Some(file)))
    }

    /// The model of a run. A single fit has none.
    pub(crate) fn of_run(&self) -> Option<&Trained> {
        match &self.fitted {
            Fitted::Run { model, .. } => Some(model),
            Fitted::Fit { .. } => None,
        }
    }

    pub(crate) fn config(&self) -> &Value {
        match &self.fitted {
            Fitted::Run { model, .. } => &model.config,
            Fitted::Fit { config, .. } => config,
        }
    }

    pub(crate) fn plan(&self) -> &ExecutionPlan {
        match &self.fitted {
            Fitted::Run { opened, .. } => &opened.package().effective_plan,
            Fitted::Fit { package, .. } => &package.effective_plan,
        }
    }

    /// The dataset of the rows without names that trained the model.
    pub(crate) fn parent(&self) -> Option<&str> {
        self.trained.as_ref()?.parent.as_ref()?.as_str()
    }

    /// See [`TrainedOn::known`]. `None` also when nobody names the samples of the training.
    pub(crate) fn known(&self, rows: &impl NamedRows, same: bool) -> Option<BTreeSet<String>> {
        self.trained.as_ref()?.known(rows, same)
    }

    fn predict(&mut self, rows: &CheckedDataset, run_id: &str) -> Result<Answer, String> {
        match &mut self.fitted {
            Fitted::Run { config, opened, .. } => {
                let package = opened.package();
                let classes = class_list(&package.output_bindings[0].class_labels);
                let signed = package.template.campaign.metadata.get("raw_source_schema");
                let mut rows = new_rows(config, signed.unwrap_or(&Value::Null), rows)?;
                let mut warnings = std::mem::take(&mut rows.warnings);
                warnings.extend(opened.warnings());
                let answer = opened.predict(rows, run_id, None)?;
                let outputs = <[_; 1]>::try_from(answer.outputs);
                let [output] = outputs.map_err(|_| "this reads a model with one output")?;
                let points = output.predictions.into_iter().next();
                Ok(Answer {
                    points: points.ok_or("the model predicted no row")?,
                    kind: Some(output.binding.prediction_kind),
                    probabilities: answer.classification_probabilities.into_iter().next(),
                    classes,
                    warnings,
                })
            }
            Fitted::Fit {
                file,
                source_id,
                library,
                ..
            } => {
                let rows = rows.with_one_partition("predict")?;
                let answer =
                    ModelPrediction::of(file, source_id, &rows, "predict", library, run_id);
                let answer = answer.map_err(text)?;
                let (points, probabilities) = answer.blocks()?;
                Ok(Answer {
                    points,
                    kind: None,
                    probabilities: probabilities.into_iter().next(),
                    classes: class_list(&answer.class_labels),
                    warnings: answer.warnings().to_vec(),
                })
            }
        }
    }
}

/// The names of the classes of the first target. None when no target has names.
fn class_list(of_targets: &[Vec<String>]) -> Option<Vec<String>> {
    let named = of_targets.iter().any(|names| !names.is_empty());
    named.then(|| of_targets[0].clone())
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
        let (mut points, dataset) =
            Points::of(pipeline, &self.dataset, self.selector.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        unit_of_scans(&mut options, &dataset);
        let rows = points.rows(&dataset, None, &mut options, &[])?.rows;
        options.training_ids = points.named_training(&dataset, options.training_ids.as_ref());
        let same = rows.row_identity.is_of(pipeline.parent());
        if let Some(trained) = &pipeline.trained {
            trained.tell(&mut options, &rows, Some(&dataset), same);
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
        let (mut points, dataset) =
            Points::of(pipeline, &self.dataset, self.selector.as_ref(), run_id)?;
        points.row_identity.dataset = RowIdentity::dataset_of(&self.dataset);
        let rows = points.rows(&dataset, None, &mut options, &[])?.rows;
        calibration.apply(&rows)
    }
}

/// Calibrate a model on a labelled dataset, or predict a dataset with its calibration. The
/// calibration of a model in a file is written with the model to `destination`, and a prediction
/// reads it from the file.
pub fn calibrate(
    model: ModelAt,
    request: &Request,
    destination: Option<&Path>,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let mut request = ModelCalibration::read(request)?;
    let by_host = matches!(model, ModelAt::Host);
    if destination.is_some() && !matches!(model, ModelAt::Place(_) | ModelAt::File(..)) {
        return Err(
            "a destination needs the `.n4a` file of the model, or the folder of its run".into(),
        );
    }
    if (request.callback.is_some() || request.points.is_some())
        && (!by_host || request.calibration.is_some())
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
        let dataset = &request.dataset;
        points.row_identity = RowIdentity::of_dataset(dataset);
        unit_of_scans(&mut options, dataset);
        let rows = points.rows(dataset, request.selector.as_ref(), &mut options, &[])?;
        options.training_ids = points.named_training(dataset, options.training_ids.as_ref());
        if let Some(known) = options.training_ids.clone() {
            know_units(&mut options, dataset, &known);
        }
        return Ok(json!(calibrate_predictions(&rows.rows, &options)?));
    }
    let (mut pipeline, file) = Model::open(model, library, run_id, budget)?;
    let mut of_file = None;
    if let Some(file) = &file {
        if request.calibration.is_some() {
            return Err("the file holds the calibration; leave `calibration` out".into());
        }
        if request.options.is_none() && destination.is_none() {
            of_file = Some(PredictionCalibration::of_file(&**file)?);
        }
    }
    let calibration = match (&request.options, request.calibration.take(), of_file) {
        (Some(_), None, None) => {
            let (rows, options) = request.calibrate(&mut pipeline, run_id)?;
            let made = match (&file, destination) {
                (Some(file), Some(destination)) => {
                    write_calibrated(file, &rows, &options, destination, budget)?
                }
                _ => calibrate_predictions(&rows, &options)?,
            };
            return Ok(json!(made));
        }
        (None, Some(stored), _) => PredictionCalibration::from_value(stored)?,
        (None, None, Some(of_file)) => of_file,
        _ => return Err("give either options or a calibration".into()),
    };
    request.apply(&mut pipeline, &calibration, run_id)
}

/// The samples that fitted a model, and those whose score selected it. A run in memory names them,
/// and so do its results. The file of a model alone does not.
#[derive(Default)]
pub(crate) struct TrainedOn {
    names: BTreeSet<String>,
    /// Those of `names` that nobody gave. `None` when the run does not say it.
    unnamed: Option<BTreeSet<String>>,
    /// The samples of rows without a name of their own, as the scans of a leaf.
    samples: BTreeMap<String, String>,
    /// The metadata columns of these samples: one can be the unit of a calibration.
    columns: BTreeMap<String, BTreeSet<String>>,
    /// The dataset of the rows that nobody named, when the run says it.
    parent: Option<Value>,
}

fn label_of(labels: &Labels, row: usize) -> Option<&String> {
    labels.values.get(labels.codes[row] as usize)
}

/// The cell of a metadata column as the text of a unit.
fn unit_text(column: &StoredColumn, row: usize) -> Option<String> {
    let cell = match column {
        StoredColumn::Number(cells) if cells[row].is_nan() => Cell::None,
        StoredColumn::Number(cells) => Cell::Number(cells[row], false),
        StoredColumn::Integer(cells) => return Some(cells[row]?.to_string()),
        StoredColumn::Bool(cells) => cells[row].map_or(Cell::None, Cell::Bool),
        StoredColumn::Text(labels) => return label_of(labels, row).cloned(),
    };
    cell.text()
}

/// The rows that fitted or chose a model of the run. Held-out rows do neither when the run has one
/// candidate and its refit leaves them apart.
fn learned_rows(run: &RunStore) -> Vec<usize> {
    let roles = &run.samples.role;
    let training = roles.iter().filter(|role| **role == RowRole::Train).count();
    let mut refits = run.fits.iter().filter(|fit| fit.fold.is_none());
    let candidates = run.models.iter();
    let candidates = candidates.filter(|model| model.role == ModelRole::Candidate);
    let held_out = candidates.count() > 1
        || !run.searches.is_empty()
        || refits.any(|fit| fit.n_learned as usize > training);
    let learned = |role: &RowRole| match role {
        RowRole::Train => true,
        RowRole::Validation => held_out,
        RowRole::Test | RowRole::Unused => false,
    };
    (0..roles.len())
        .filter(|row| learned(&roles[*row]))
        .collect()
}

impl TrainedOn {
    /// `None` for a package without samples.
    fn of_package(package: &PortablePredictorPackage) -> Option<Self> {
        let samples = package.influences()?.flat_map(|entry| {
            let samples = entry.physical_sample_ids.iter();
            samples.chain(&entry.origin_sample_ids)
        });
        let mut names = samples.map(ToString::to_string).collect::<BTreeSet<_>>();
        let samples = samples_of_plan(&package.effective_plan);
        let named = samples.iter().filter(|(row, _)| names.contains(*row));
        let named = named.map(|(_, sample)| sample.clone()).collect::<Vec<_>>();
        names.extend(named);
        Some(Self {
            names,
            unnamed: unnamed_of_plan(&package.effective_plan),
            samples,
            columns: BTreeMap::new(),
            parent: parent_of_plan(&package.effective_plan).cloned(),
        })
    }

    /// `None` for results without the names of the samples.
    pub(crate) fn of_run(run: &RunStore) -> Option<Self> {
        let samples = &run.samples;
        if samples.names.is_empty() {
            return None;
        }
        let given = run.run.extra.get(GIVEN_NUMBERS);
        let given = given.and_then(|names| BTreeSet::<String>::deserialize(names).ok());
        let given = given.unwrap_or_default();
        let is_number = |name: &String| is_number(name) && !given.contains(name);
        let mut trained = Self {
            parent: run.run.extra.get(PARENT).cloned(),
            ..Self::default()
        };
        for row in learned_rows(run) {
            let name = &samples.names[row];
            trained.names.insert(name.clone());
            let own = samples.sample.as_ref().and_then(|own| label_of(own, row));
            if let Some(own) = own.filter(|own| is_number(name) && !is_number(own)) {
                trained.samples.insert(name.clone(), own.clone());
            }
            let origin = samples.origin.as_ref();
            let origin = origin.and_then(|origin| label_of(origin, row));
            trained.names.extend(own.into_iter().chain(origin).cloned());
            for (column, cells) in &samples.metadata {
                let units = trained.columns.entry(column.clone()).or_default();
                units.extend(unit_text(cells, row));
            }
        }
        let unnamed = trained.names.iter().filter(|name| is_number(name));
        trained.unnamed = Some(unnamed.cloned().collect());
        Some(trained)
    }

    /// Add these samples to `options`, when the calibration `rows` can be compared with them, and
    /// their units. `dataset` is the one of these rows.
    pub(crate) fn tell(
        &self,
        options: &mut ConformalOptions,
        rows: &ConformalRows,
        dataset: Option<&CheckedDataset>,
        same: bool,
    ) {
        let Some(known) = self.known(rows, same) else {
            return;
        };
        if let Some(dataset) = dataset {
            know_units(options, dataset, &known);
        }
        let units = options
            .unit
            .as_ref()
            .and_then(|unit| self.columns.get(unit));
        if options.training_unit_ids.is_none() {
            options.training_unit_ids = units.cloned();
        }
        let ids = options.training_ids.get_or_insert_with(BTreeSet::new);
        ids.extend(known);
    }

    /// The samples that the names of other `rows` can be compared with, or `None` when nobody can
    /// know whether the model has seen these rows. Two rows that nobody named are the same in the
    /// `same` dataset alone. Another name that is in both is one sample everywhere.
    pub(crate) fn known(&self, rows: &impl NamedRows, same: bool) -> Option<BTreeSet<String>> {
        if same {
            return Some(self.names.clone());
        }
        let numbered = |name: &String| {
            let unnamed = self.unnamed.as_ref();
            unnamed.is_some_and(|all| all.contains(name))
        };
        let is_named = |name: &String| {
            (self.unnamed.is_some() && !numbered(name)) || self.samples.contains_key(name)
        };
        let every = self.names.iter().all(is_named) && rows.are_named();
        let names = self.names.iter();
        let names = names.filter(|name| !numbered(name) && !rows.numbers().contains(*name));
        let names = names.cloned().collect::<BTreeSet<_>>();
        let seen = every || rows.all_names().any(|name| names.contains(name));
        seen.then_some(names)
    }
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

/// The scans of one sample are one unit of a calibration that names none, when the dataset declares
/// their column. The units that the dataset has itself come first.
pub(crate) fn unit_of_scans(options: &mut ConformalOptions, dataset: &CheckedDataset) {
    let column = dataset.scans.repetition.as_deref();
    let column = column.and_then(|name| Some((name, dataset.metadata.get(name)?)));
    if options.unit.is_none() && dataset.rows.units.is_none() {
        options.unit = column.map(|(name, _)| name.to_owned());
    }
    // The samples are the only names of the scans: the training compares them with its own samples.
    // For scans with their own names, the column can hold a unit that the training knows nothing of.
    let of_sample =
        |(row, cell)| matches!(cell, Cell::Text(name) if *name == *dataset.rows.origin(row));
    let samples = column.is_some_and(|(_, cells)| cells.cells().enumerate().all(of_sample));
    let nameless = dataset.rows.unnamed_rows().len() == dataset.len();
    let is_unit = options.unit.as_deref() == column.map(|(name, _)| name);
    options.unit_is_sample = samples && nameless && is_unit;
}

/// Add the units of the samples that `trained` the model, when the dataset holds all these samples.
pub(crate) fn know_units(
    options: &mut ConformalOptions,
    dataset: &CheckedDataset,
    trained: &BTreeSet<String>,
) {
    let (Some(unit), None) = (&options.unit, &options.training_unit_ids) else {
        return;
    };
    let (mut at, mut found) = (Vec::new(), BTreeSet::new());
    for (row, name) in dataset.rows.names.iter().enumerate() {
        let names = [name.as_str(), dataset.rows.origin(row)];
        let known = names.into_iter().filter(|name| trained.contains(*name));
        let known = known.collect::<Vec<_>>();
        if !known.is_empty() {
            at.push(row as u32);
        }
        found.extend(known);
    }
    if found.len() == trained.len() {
        let units = units(dataset, &at, unit).ok();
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
    #[serde(default, deserialize_with = "column_of_list")]
    pub labels: Option<Column>,
    /// Every target of the dataset without them.
    #[serde(default)]
    pub target_names: Option<Vec<String>>,
    #[serde(skip)]
    pub unnamed_targets: bool,
    /// What the user has to know about the rows.
    #[serde(skip)]
    pub warnings: Vec<String>,
    /// See [`TrainedOn::known`].
    #[serde(skip)]
    pub row_identity: RowIdentity,
}

/// The cells that a host writes as a list.
fn column_of_list<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Column>, D::Error> {
    let cells = Option::<Vec<Value>>::deserialize(from)?;
    let made = cells.map(|cells| column(&cells)).transpose();
    made.map_err(D::Error::custom)
}

/// IO writes Boolean targets as 0 and 1. A fitted classifier can still name them false and true.
fn class_cell(cell: Cell) -> Cell {
    match cell {
        Cell::Bool(class) => Cell::Number(f64::from(u8::from(class)), true),
        cell => cell,
    }
}

/// The class of each row, for classes that are numbers.
fn class_numbers(numbers: Vec<f64>) -> Column {
    let whole = numbers.iter().all(|number| number.fract() == 0.0);
    Column::Numbers(numbers.into(), whole)
}

/// A list of classes that are numbers: `2`, and not `2.0`.
fn class_values(numbers: &[f64]) -> Vec<Value> {
    let whole = |number: &f64| match number.fract() == 0.0 {
        true => json!(*number as i64),
        false => json!(number),
    };
    numbers.iter().map(whole).collect()
}

impl Points {
    pub(crate) fn requested(
        dataset: &CheckedDataset,
        part: Option<&Value>,
    ) -> Result<Vec<String>, String> {
        let names = &selected(dataset, part)?.rows.names;
        Ok(names.iter().map(ToString::to_string).collect())
    }

    pub(crate) fn in_order(self, ids: &[String]) -> Result<Self, String> {
        if self.sample_ids != ids {
            return Err("the predictor gives other sample_ids than the rows, or another order than the rows".into());
        }
        Ok(self)
    }

    /// The training samples that the caller names. `None` also when rows of `dataset` have no name
    /// to compare with them: an empty list alone says that no row trained the model.
    pub(crate) fn named_training(
        &self,
        dataset: &CheckedDataset,
        ids: Option<&BTreeSet<String>>,
    ) -> Option<BTreeSet<String>> {
        let (ids, numbers) = (ids?, &self.row_identity.numbered_rows);
        let known = ids.difference(numbers).cloned().collect::<BTreeSet<_>>();
        let rows = &dataset.rows;
        let mut unnamed = rows.unnamed_rows().into_iter();
        let all_named = !unnamed.any(|row| numbers.contains(rows.origin(row as usize)));
        let names =
            || (0..rows.names.len()).flat_map(|row| [rows.names[row].as_str(), rows.origin(row)]);
        (ids.is_empty() || all_named || names().any(|name| known.contains(name))).then_some(known)
    }

    /// The predictions of a model, and the dataset with one row for each predicted sample.
    pub(crate) fn of(
        pipeline: &mut Model,
        dataset: &CheckedDataset,
        part: Option<&Value>,
        run_id: &str,
    ) -> Result<(Self, CheckedDataset), String> {
        let selected = selected(dataset, part)?;
        let answer = pipeline.predict(&selected, run_id)?;
        let config = pipeline.config();
        let source = config["source_id"].as_str().unwrap_or_default();
        let scans = config["repetitions"].as_u64().map(|count| count as usize);
        let reshaped = match scans {
            Some(_) => one_row_per_sample(dataset, &config["pipeline"]["dsl"], source, scans)?,
            None => None,
        };
        let dataset = reshaped.map_or_else(|| dataset.clone(), |reshaped| reshaped.dataset);
        let metadata = &pipeline.plan().campaign.metadata;
        let dataset = cut_as_learned(&dataset, metadata)?;
        let mut points = Self {
            unnamed_targets: metadata.contains_key(UNNAMED_TARGETS),
            row_identity: RowIdentity {
                dataset: None,
                numbered_rows: unnamed_rows(&dataset),
            },
            ..Self::default()
        };
        points.take(answer, metadata)?;
        Ok((points, dataset))
    }

    /// The predictions, the classes and the probabilities of an answer.
    fn take(&mut self, answer: Answer, learned: &BTreeMap<String, Value>) -> Result<(), String> {
        let Answer {
            points: block,
            kind,
            probabilities,
            classes,
            warnings,
        } = answer;
        self.warnings = warnings;
        self.sample_ids = block.sample_ids.iter().map(ToString::to_string).collect();
        let targets = block.target_names.len();
        self.target_names = Some(block.target_names);
        let is_number = kind.is_none() && classes.is_none() && probabilities.is_none();
        if kind == Some(PredictionKind::RegressionPoint) || is_number {
            self.values = block.values.to_rows();
            return Ok(());
        }
        let named = classes.as_ref();
        let named = named.map(|names| names.iter().map(|name| json!(name)).collect::<Vec<_>>());
        if kind.is_none_or(|kind| kind == PredictionKind::ClassLabel) {
            if targets > 1 {
                return Err(format!(
                    "the model predicts the classes of {targets} targets, and this reads one: train a model for one target"
                ));
            }
            let predicted = block.values.iter().map(|row| row[0]);
            self.labels = Some(match classes {
                Some(names) => {
                    let codes = predicted.map(|class| class as u32).collect::<Vec<_>>();
                    let labels = Codes::new(names, codes);
                    Column::Text(labels.ok_or("a prediction has a class without a name")?)
                }
                None => class_numbers(predicted.collect()),
            });
        }
        let Some(probabilities) = probabilities else {
            let numbers = learned.get(CLASS_VALUES);
            let numbers = numbers.and_then(|numbers| numbers[0].as_array().cloned());
            self.classes = named.or(numbers).unwrap_or_default();
            self.values = vec![Vec::new(); self.sample_ids.len()];
            return Ok(());
        };
        if probabilities.sample_ids != block.sample_ids {
            return Err("the classes and the probabilities of a model name other rows".into());
        }
        self.classes = named.unwrap_or_else(|| class_values(&probabilities.class_labels));
        self.values = probabilities.values.to_rows();
        Ok(())
    }

    /// These predictions with the truth, unit and groups of their rows, and the metadata
    /// columns `others`. `selector` keeps its rows alone.
    pub(crate) fn rows(
        &self,
        dataset: &CheckedDataset,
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
        let targets = self.targets(dataset);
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
        let class = |value: &Value| match value {
            Value::Bool(value) => json!(u8::from(*value)),
            value => value.clone(),
        };
        options.classes = classes.iter().map(class).collect();
        let mut rows = ConformalRows {
            warnings: self.warnings.clone(),
            row_identity: self.row_identity.clone(),
            ..ConformalRows::default()
        };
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
            let wanted = TargetNames {
                width,
                counted: false,
                ..dataset.target_names()
            };
            let given = column_names(names, width, self.counted_predictions)?;
            let order = wanted.places_in(&given, &mut rows.warnings)?;
            rows.prediction_names = if wanted.names.is_empty() && !names.is_empty() {
                order.iter().map(|&i| names[i].clone()).collect()
            } else {
                wanted.names
            };
            order
        };
        let kept = selector.map(|selector| dataset.rows_where(&Selector::read(selector)?));
        let kept = kept.transpose()?.map(|rows| {
            let mut kept = vec![false; dataset.len()];
            rows.iter().for_each(|row| kept[*row as usize] = true);
            kept
        });
        // The rows of the dataset, and those of the predictions.
        let (mut at, mut lines) = (Vec::new(), Vec::new());
        let mut copies = 0;
        let places = dataset
            .rows
            .places(self.sample_ids.iter().map(String::as_str));
        for (line, row) in places.into_iter().enumerate() {
            let name = &self.sample_ids[line];
            if row == NONE {
                return Err(format!("the prediction names an unknown sample {name}"));
            }
            if kept.as_ref().is_some_and(|kept| !kept[row as usize]) {
                continue;
            }
            if dataset.rows.copied(row as usize).is_some() {
                copies += 1;
                continue;
            }
            at.push(row);
            lines.push(line as u32);
            rows.sample_ids.push(name.clone());
            let values = &self.values[line];
            rows.predictions
                .push(order.iter().map(|&i| values[i]).collect());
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
        let origins = at.iter().map(|row| dataset.rows.origin(*row as usize));
        rows.origin_ids = Some(origins.map(str::to_owned).collect());
        rows.truth = self.truth(dataset, &at, &mut rows)?;
        rows.unit_ids = match &options.unit {
            // New rows without this column are named by their samples.
            Some(unit) if options.unit_is_sample && !dataset.metadata.contains_key(unit) => None,
            Some(unit) => Some(units(dataset, &at, unit)?),
            None if dataset.rows.units.is_some() => {
                options.unit = Some(OWN_UNITS.into());
                Some(units(dataset, &at, OWN_UNITS)?)
            }
            None => None,
        };
        let columns = |names: &[String]| {
            let cells = |name: &String| Ok((name.clone(), metadata(dataset, name)?.at(&at)));
            let columns = names.iter().map(cells);
            columns.collect::<Result<BTreeMap<_, _>, String>>()
        };
        rows.groups = columns(&options.group_by)?;
        let labels = labels.map(|labels| {
            let cells = lines.iter().map(|line| labels.cell(*line as usize));
            Column::Mixed(cells.map(class_cell).collect())
        });
        Ok(Observed {
            rows,
            others: columns(others)?,
            labels,
        })
    }

    /// The measured values of the targets that the model predicts, or none without targets.
    fn truth(
        &self,
        dataset: &CheckedDataset,
        at: &[u32],
        rows: &mut ConformalRows,
    ) -> Result<Option<Vec<Column>>, String> {
        let Some(target) = &dataset.target else {
            return Ok(None);
        };
        let known = target.labels();
        let names = match &self.target_names {
            Some(_) if self.unnamed_targets => Vec::new(),
            Some(names) => names.clone(),
            None => known.names.clone(),
        };
        let wanted = TargetNames {
            names,
            width: self.target_names.as_ref().map_or(known.width, Vec::len),
            counted: false,
        };
        let columns = target.order(&wanted, &mut rows.warnings)?;
        // Keep the names of the measured columns when the model had none.
        if self.unnamed_targets && !known.names.is_empty() && rows.prediction_names.is_empty() {
            rows.prediction_names = columns.iter().map(|&i| known.names[i].clone()).collect();
        }
        rows.truth_names.clone_from(&rows.prediction_names);
        let columns = columns.into_iter().map(|i| target.columns[i].at(at));
        Ok(Some(columns.collect()))
    }

    /// The names of the predicted rows, and the origins of all the rows of the dataset.
    pub(crate) fn every_name(&self, dataset: &CheckedDataset) -> Vec<String> {
        let origins = (0..dataset.len()).map(|row| dataset.rows.origin(row).to_owned());
        origins.chain(self.sample_ids.iter().cloned()).collect()
    }

    pub(crate) fn targets(&self, dataset: &CheckedDataset) -> Vec<String> {
        let own = || {
            let names = dataset.target.iter().flat_map(|target| &target.names);
            names.map(ToString::to_string).collect()
        };
        self.target_names.clone().unwrap_or_else(own)
    }
}

/// Predictions beside what their dataset says of the same rows.
pub(crate) struct Observed {
    pub rows: ConformalRows,
    pub others: BTreeMap<String, Column>,
    /// The class that the model names, when it names one.
    labels: Option<Column>,
}

impl Observed {
    /// The rows `at`, without the other columns.
    pub(crate) fn take(&self, at: &[u32]) -> Self {
        fn part<T: Clone>(cells: &[T], at: &[u32]) -> Vec<T> {
            at.iter().map(|at| cells[*at as usize].clone()).collect()
        }
        let rows = &self.rows;
        let groups = rows.groups.iter();
        let truth = rows.truth.as_ref();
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
                truth: truth.map(|columns| columns.iter().map(|cells| cells.at(at)).collect()),
                origin_ids: rows.origin_ids.as_ref().map(|cells| part(cells, at)),
                augmented: rows.augmented.as_ref().map(|cells| part(cells, at)),
                unit_ids: rows.unit_ids.as_ref().map(|cells| part(cells, at)),
                groups: groups
                    .map(|(name, cells)| (name.clone(), cells.at(at)))
                    .collect(),
            },
            others: BTreeMap::new(),
            labels: self.labels.as_ref().map(|labels| labels.at(at)),
        }
    }

    /// The predicted class of each row: the one that the model names, or the most probable
    /// one. None for a regression.
    pub(crate) fn predicted_classes(&self, classes: &[Value]) -> Result<Option<Column>, String> {
        if self.labels.is_some() || classes.is_empty() {
            return Ok(self.labels.clone());
        }
        let best = self.rows.predictions.iter().map(|row| match classes {
            [_] => Ok(0),
            _ => {
                let best = dag_ml_core::probability_class(row.iter().copied());
                best.map(|best| best as u32).map_err(text)
            }
        });
        let best = best.collect::<Result<Vec<_>, _>>()?;
        Ok(Some(column(classes)?.at(&best)))
    }
}

/// The unit that a dataset names itself.
const OWN_UNITS: &str = "independent_unit_ids";

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn metadata<'a>(dataset: &'a CheckedDataset, name: &str) -> Result<&'a Column, String> {
    dataset.metadata.get(name).ok_or_else(|| {
        let columns = dataset.metadata.keys().map(String::as_str);
        let columns = columns.collect::<Vec<_>>().join(", ");
        format!("the dataset has no metadata column {name}; it has: {columns}")
    })
}

/// The unit of each of the rows `at`: a metadata column, or the units of the dataset.
fn units(dataset: &CheckedDataset, at: &[u32], name: &str) -> Result<Vec<String>, String> {
    let units = match name {
        OWN_UNITS => {
            let own = dataset.rows.units.as_ref();
            own.ok_or("the dataset has no independent_unit_ids")?.at(at)
        }
        _ => metadata(dataset, name)?.at(at).texts(),
    };
    let unit = |(place, row): (usize, &u32)| {
        let sample = || json!(dataset.rows.names[*row as usize].as_str());
        let unit = units.text(place).map(str::to_owned);
        unit.ok_or_else(|| format!("sample {} has no {name}", sample()))
    };
    at.iter().enumerate().map(unit).collect()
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
        let run = crate::test_results::run(&request, "spectra", library, "train").unwrap();
        let rows = run.lines(json!({"partition":"validation","fold":"folds"}));
        let measured = rows[0]["sample_ids"].as_array().unwrap();
        let mut held = data.clone();
        for (i, id) in data["origin_ids"].as_array().unwrap().iter().enumerate() {
            if measured.contains(id) {
                held["dataset"]["partitions"]["values"][i] = json!("test");
            }
        }
        let asked = json!({"dataset":held,"selector":{"partition":"test"},
            "options":{"coverages":[0.8],"multi_target_policy":"marginal","small_sample_policy":"error"}});
        let answer = calibrate(
            (&*run).into(),
            &crate::test_fixture::request(asked),
            None,
            library,
            "calibrate",
            N4aMemoryBudget::default(),
        )
        .unwrap();
        assert_eq!(answer["guarantee"], guarantee);
    }
}

/// Without the list of unnamed rows, only a shared name proves that the model has seen a sample.
#[test]
fn a_model_without_the_mark_never_says_that_it_has_not_seen_the_rows() {
    let set = |names: &[&str]| BTreeSet::from_iter(names.iter().map(ToString::to_string));
    let trained = || set(&["s0", "s1"]);
    let ask = |unnamed, names: &[&str], numbers: &[&str], same| {
        let names = names.iter().map(ToString::to_string).collect::<Vec<_>>();
        let model = TrainedOn {
            names: trained(),
            unnamed,
            ..TrainedOn::default()
        };
        model.known(&(names.as_slice(), &set(numbers)), same)
    };
    assert_eq!(ask(None, &["s1", "s2"], &[], false), Some(trained()));
    assert_eq!(ask(None, &["lot3"], &[], false), None);
    assert_eq!(ask(None, &["s0", "s1"], &["s0", "s1"], false), None);
    assert_eq!(ask(None, &["s0"], &["s0"], true), Some(trained()));
    assert_eq!(ask(Some(set(&[])), &["lot3"], &[], false), Some(trained()));
}
