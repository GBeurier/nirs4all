//! Errors and intervals of a model on spectra that changed, for any operators.
//!
//! Methods owns the changes and the metrics. This module applies one change to every cohort
//! that a mode needs, and reads the model again, or fits it again, on the changed rows.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_data_crate::Matrix;
use n4m::roles::{self, FitInputs, ParamValue};
use n4m::{Context, MatrixRef};
use nirs4all_io_core::dataset::{matrix_of, CheckedDataset, Column, Representation, Source};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::conformal::CALIBRATION_MEMBER;
use crate::conformal_rows::{
    calibrate_predictions, label, labels, Bounds, ConformalOptions, PredictionCalibration,
    RowIdentity,
};
use crate::methods_library::configure_methods_runtime_for_source;
use crate::n4a::N4aMemoryBudget;
use crate::n4m_roles::{recipe_step, uses_axis};
use crate::pipeline_uncertainty::{
    know_units, selected, unit_of_scans, Model, ModelAt, Observed, Points,
};
use crate::pipeline_workflow::dsl_rows::are_numbered;
use crate::pipeline_workflow::dsl_series::tables;
use crate::pipeline_workflow::dsl_sources::{side_by_side, with_training_bands};
use crate::pipeline_workflow::retrain;
use crate::request::{Datasets, Request};

const KINDS: &str =
    "spectral_noise, spectral_offset, spectral_slope, spectral_scale, spectral_shift, prediction_noise or prediction_bias";

/// One change of the spectra or of the predictions: a `kind` with its `severity`, or an
/// augmentation operator of Methods for the spectra, written like a recipe step.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scenario {
    #[serde(default)]
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    severity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    operator: Option<Value>,
    #[serde(default)]
    random_state: Option<u32>,
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

impl Scenario {
    fn complete(&mut self, random_state: u32) {
        self.random_state.get_or_insert(random_state);
        if self.id.is_empty() {
            self.id = match (&self.kind, &self.operator) {
                (Some(kind), _) => format!("{kind}:{}", self.severity.unwrap_or_default()),
                (_, Some(Value::String(name))) => name.clone(),
                (_, step) => json!(step)["class"].as_str().unwrap_or("operator").into(),
            };
        }
    }

    fn step(&self, columns: usize) -> Result<Value, String> {
        let (kind, size) = match (&self.kind, self.severity, &self.operator) {
            (None, None, Some(step)) => return Ok(step.clone()),
            (Some(kind), Some(size), None) if size.is_finite() => (kind.as_str(), size),
            _ => {
                let id = &self.id;
                return Err(format!(
                    "scenario {id} needs a kind with a finite severity, or an operator"
                ));
            }
        };
        let (method, params) = match kind {
            "spectral_noise" | "prediction_noise" => {
                ("noise.gaussian_noise", json!({"sigma": size}))
            }
            "spectral_offset" | "prediction_bias" => (
                "drift.linear_drift",
                json!({"offset_min": size, "offset_max": size, "slope_min": 0., "slope_max": 0.}),
            ),
            // From -size/2 on the first column to size/2 on the last one: the drift turns
            // around the middle of the spectrum.
            "spectral_slope" => {
                let slope = size / (columns.max(2) - 1) as f64;
                (
                    "drift.linear_drift",
                    json!({"offset_min": 0., "offset_max": 0., "slope_min": slope, "slope_max": slope}),
                )
            }
            "spectral_scale" if size <= -1.0 => {
                return Err(format!(
                    "scenario {} multiplies the spectra by 1 + severity, which must be more than 0",
                    self.id
                ))
            }
            "spectral_scale" => (
                "random.random_x_op",
                json!({"op_kind": "multiply", "operator_range_min": 1. + size, "operator_range_max": 1. + size}),
            ),
            "spectral_shift" => (
                "wavelength.wavelength_shift",
                json!({"shift_lo": size, "shift_hi": size}),
            ),
            _ => {
                return Err(format!(
                    "unknown scenario kind {kind}; use {KINDS}, or an operator"
                ))
            }
        };
        Ok(json!({"class": format!("n4m:augmentation.{method}"), "params": params}))
    }

    /// Whether the scenario changes the predictions and leaves the spectra as they are.
    fn on_predictions(&self) -> bool {
        let kind = self.kind.as_deref();
        kind.is_some_and(|kind| kind.starts_with("prediction_"))
    }

    /// Change the predictions of each target together, as the values of one spectrum.
    fn disturb(&self, points: &mut Points) -> Result<(), String> {
        if self.on_predictions() {
            if !points.classes.is_empty() {
                let id = &self.id;
                return Err(format!(
                    "scenario {id} changes numbers, and the model predicts classes"
                ));
            }
            let (rows, targets) = (
                points.values.len(),
                points.values.first().map_or(0, Vec::len),
            );
            let of_target = |at: usize| points.values.iter().map(move |row| row[at]);
            let across = (0..targets).flat_map(of_target).collect::<Vec<_>>();
            let changed = self.change(&across, targets, None)?;
            let column = |row: usize| changed[row..].iter().step_by(rows.max(1)).copied();
            points.values = (0..rows).map(|row| column(row).collect()).collect();
        }
        Ok(())
    }

    /// Change `rows` spectra, one after the other in `x`.
    fn change(&self, x: &[f64], rows: usize, axis: Option<&[f64]>) -> Result<Vec<f64>, String> {
        let columns = x.len() / rows.max(1);
        let context = Context::new().map_err(text)?;
        let (method, mut params) = recipe_step(&context, &self.step(columns)?)?;
        if !method.starts_with("augmentation.") {
            return Err(format!(
                "scenario {} needs an augmentation operator, not {method}",
                self.id
            ));
        }
        let info = roles::method_info(&method).map_err(text)?;
        if info.params.iter().any(|param| param.name == "seed") {
            let seed = ParamValue::Int(self.random_state.unwrap_or_default().into());
            params.set("seed", &seed).map_err(text)?;
        }
        let matrix = MatrixRef::row_major(x, rows, columns).map_err(text)?;
        let mut inputs = FitInputs::new(matrix);
        // A kind counts in columns; an operator reads the axis of the source.
        if let Some(axis) = axis.filter(|_| self.operator.is_some() && uses_axis(&info)) {
            inputs = inputs.axis(axis);
        }
        let changed = roles::run_procedure(&context, &method, Some(&params), &inputs);
        let changed = changed.and_then(|changed| changed.double_matrix("X"));
        let changed = changed.map_err(|e| format!("scenario {}: {e}", self.id))?;
        if (changed.rows, changed.cols) != (rows, columns) {
            return Err(format!("scenario {}: {method} changes the shape", self.id));
        }
        Ok(changed.data)
    }

    /// Change the spectra of `datasets` as one matrix: every row has its own draw, and what an
    /// operator draws once is the same in every dataset.
    pub(crate) fn apply(
        &self,
        datasets: &[&CheckedDataset],
        sources: Option<&[String]>,
    ) -> Result<Vec<CheckedDataset>, String> {
        let mut changed = datasets.iter().copied().cloned().collect::<Vec<_>>();
        if self.on_predictions() {
            return Ok(changed);
        }
        let first = &changed.first().ok_or("give a dataset")?.sources;
        let name = |source: &Source| source.name.to_string();
        let signal = |source: &&Source| source.representation == Representation::Signal;
        let names = match (sources, first.as_slice()) {
            (Some(names), _) => names.to_vec(),
            (None, [only]) => vec![name(only)],
            (None, several) => several.iter().filter(signal).map(name).collect(),
        };
        if names.is_empty() {
            return Err("no source holds spectra; name the `sources` to change".into());
        }
        for name in names {
            self.change_source(&mut changed, &name)?;
        }
        Ok(changed)
    }

    /// Change the source `name` of each dataset, for the rows that it has.
    fn change_source(&self, datasets: &mut [CheckedDataset], name: &str) -> Result<(), String> {
        let refused =
            || format!("the source {name} has no complete row of numbers for each sample");
        let mut x = Vec::new();
        // The place of the source in each dataset, and its first and last rows in `x`.
        let (mut parts, mut rows) = (Vec::new(), 0);
        for data in &*datasets {
            let place = data.sources.iter().position(|source| *source.name == *name);
            let place = place.ok_or_else(|| format!("a dataset has no source {name}"))?;
            let source = &data.sources[place];
            if source.axes.len() != 1 || source.has_words() {
                return Err(refused());
            }
            let present = (0..data.len() as u32).filter(|row| source.line(*row as usize).is_some());
            let own = source.matrix(&present.collect::<Vec<_>>())?;
            if own.values().iter().any(|cell| cell.is_nan()) {
                return Err(refused());
            }
            x.extend_from_slice(own.values());
            parts.push((place, rows..rows + own.len()));
            rows += own.len();
        }
        let Some((place, _)) = parts.first().filter(|_| rows > 0) else {
            return Err(refused());
        };
        let axis = datasets[0].sources[*place].axes.first();
        let axis = axis.and_then(|axis| axis.places.as_ref()?.numbers().cloned());
        let changed = self.change(&x, rows, axis.as_ref().map(|axis| &axis[..]))?;
        let changed = Matrix::new(changed, rows).ok_or_else(refused)?;
        for (data, (place, part)) in datasets.iter_mut().zip(parts) {
            if !part.is_empty() {
                let source = data.sources[place].with_numbers(changed.slice(part))?;
                *data = data.with_source(place, source)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Mode {
    /// The model and its calibration stay as they are.
    #[default]
    CleanFrozen,
    /// The model stays; a new calibration reads changed rows.
    MatchedRecalibration,
    /// The recipe is fitted again on changed rows, then calibrated on changed rows.
    StructuralRefit,
}

/// Labelled rows that calibrate the model. They must not have trained it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cohort {
    /// See [`Audit::cohort`].
    dataset: Value,
    selector: Option<Value>,
    options: ConformalOptions,
}

/// What to read on each scenario.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asked {
    #[serde(default)]
    mode: Mode,
    #[serde(default)]
    random_state: u32,
    /// See [`Audit::dataset`].
    dataset: Value,
    selector: Option<Value>,
    /// Metadata columns: each combination of their values has its own results.
    #[serde(default)]
    slice_by: Vec<String>,
    calibration: Option<Cohort>,
    /// See [`Audit::calibrated`].
    calibrated: Option<Value>,
    /// Samples that trained the model, when it does not say it. Without them nobody can check
    /// whether the model has seen the rows, and the report says so.
    training_ids: Option<BTreeSet<String>>,
}

struct Audit {
    asked: Asked,
    /// The labelled rows to predict.
    dataset: CheckedDataset,
    /// The dataset of `calibration`.
    cohort: Option<CheckedDataset>,
    /// A calibration that exists already, for `clean_frozen`.
    calibrated: Option<PredictionCalibration>,
}

/// The predictions of a model for the rows of a dataset, which is given beside them.
type Predicted = (Points, CheckedDataset);

impl Audit {
    fn new(fields: Map<String, Value>, datasets: &Datasets) -> Result<Self, String> {
        let mut asked = Asked::deserialize(Value::from(fields)).map_err(text)?;
        let cohort = asked.calibration.as_ref();
        let cohort = cohort.map(|cohort| datasets.of(&cohort.dataset).cloned());
        let calibrated = asked.calibrated.take();
        Ok(Self {
            dataset: datasets.of(&asked.dataset)?.clone(),
            cohort: cohort.transpose()?,
            calibrated: calibrated
                .map(PredictionCalibration::from_value)
                .transpose()?,
            asked,
        })
    }

    fn check(&self, scenarios: &mut [Scenario]) -> Result<(), String> {
        for scenario in &mut *scenarios {
            scenario.complete(self.asked.random_state);
        }
        let mut ids = BTreeSet::new();
        if let Some(twice) = scenarios.iter().find(|scenario| !ids.insert(&scenario.id)) {
            return Err(format!(
                "two scenarios are named {}; give each an `id`",
                twice.id
            ));
        }
        let on_predictions = scenarios.iter().find(|scenario| scenario.on_predictions());
        if let Some(scenario) = on_predictions.filter(|_| self.asked.mode != Mode::CleanFrozen) {
            let id = &scenario.id;
            return Err(format!(
                "scenario {id} changes the predictions alone: use the mode clean_frozen"
            ));
        }
        match (self.asked.mode, &self.asked.calibration, &self.calibrated) {
            (Mode::MatchedRecalibration, None, _) => {
                Err("matched_recalibration needs `calibration`: the labelled rows to change and to calibrate with".into())
            }
            (_, Some(_), Some(_)) => Err("give either `calibration` or `calibrated`".into()),
            (Mode::StructuralRefit, _, Some(_)) => {
                Err("structural_refit fits another model, which needs its own `calibration`".into())
            }
            _ => Ok(()),
        }
    }

    fn calibrate(
        &self,
        predicted: Option<Predicted>,
        known: Option<&BTreeSet<String>>,
    ) -> Result<Option<PredictionCalibration>, String> {
        let (Some(cohort), Some((points, dataset))) = (&self.asked.calibration, predicted) else {
            return Ok(self.calibrated.clone());
        };
        let mut options = cohort.options.clone();
        unit_of_scans(&mut options, &dataset);
        options.training_ids = points.named_training(&dataset, options.training_ids.as_ref());
        let part = cohort.selector.as_ref();
        let rows = points.rows(&dataset, part, &mut options, &[])?.rows;
        if let Some(known) = known {
            know_units(&mut options, &dataset, known);
            let all = options.training_ids.get_or_insert_with(BTreeSet::new);
            all.extend(known.iter().cloned());
        }
        calibrate_predictions(&rows, &options).map(Some)
    }

    /// The results of one scenario. `shifted` says that the calibration saw other spectra.
    fn read(
        &self,
        (points, dataset): &Predicted,
        calibration: Option<&PredictionCalibration>,
        known: Option<&BTreeSet<String>>,
        shifted: bool,
    ) -> Result<(Value, Vec<String>), String> {
        let slice_by = &self.asked.slice_by;
        let mut options = calibration.map_or_else(no_intervals, |c| c.options.clone());
        let part = self.asked.selector.as_ref();
        let seen = points.rows(dataset, part, &mut options, slice_by)?;
        let every = (0..seen.rows.sample_ids.len() as u32).collect::<Vec<_>>();
        let targets = points.targets(dataset);
        let mut warnings = seen.rows.warnings.clone();
        let mut read = |at: &[u32]| {
            let seen = seen.take(at);
            let mut intervals = Vec::new();
            let mut result = json!({"n_samples": at.len(), "metrics": metrics(&seen, &targets, &options.classes)?,
                "sample_ids": seen.rows.sample_ids, "point_predictions": seen.rows.predictions});
            if let Some(calibration) = calibration {
                let found = calibration.evaluate(&seen.rows)?;
                for note in found.warnings {
                    if !warnings.contains(&note) {
                        warnings.push(note);
                    }
                }
                for level in &found.levels {
                    if let Bounds::Intervals(interval) = &level.bounds {
                        intervals.push(json!({
                            "columns": level.columns, "coverage": level.coverage, "cells": interval.cells
                        }));
                    }
                }
                let grouped = !calibration.options.group_by.is_empty();
                let levels = found.levels.iter().map(|level| level.results(grouped));
                let guarantee = match shifted {
                    true => "invalidated",
                    false => &calibration.guarantee,
                };
                result["conformal"] = json!({"results": levels.collect::<Vec<_>>(), "guarantee": guarantee,
                    "training_overlap": calibration.training_overlap});
            }
            result["intervals"] = Value::Array(intervals);
            Ok::<_, String>(result)
        };
        let mut result = read(&every)?;
        let cell = |name: &String, at: u32| seen.others[name].cell(at as usize).json();
        let mut slices = BTreeMap::<String, Vec<u32>>::new();
        for at in every.iter().filter(|_| !slice_by.is_empty()) {
            let cells = slice_by.iter().map(|name| cell(name, *at));
            let slice = Value::from_iter(cells).to_string();
            slices.entry(slice).or_default().push(*at);
        }
        let mut parts = Vec::new();
        for at in slices.values() {
            let mut part = read(at)?;
            let cells = slice_by
                .iter()
                .map(|name| (name.clone(), cell(name, at[0])));
            part["slice"] = cells.collect::<Map<_, _>>().into();
            parts.push(part);
        }
        result["slices"] = json!(parts);
        let trained = known.map(|known| {
            let origins = seen.rows.origin_ids.iter().flatten();
            let samples = seen.rows.sample_ids.iter().zip(origins);
            samples
                .filter(|(row, origin)| known.contains(*row) || known.contains(*origin))
                .map(|(_, origin)| origin)
                .collect::<BTreeSet<_>>()
                .len()
        });
        result["trained_samples"] = json!(trained);
        if let Some(calibration) = calibration {
            warnings.extend(calibration.warnings.iter().cloned());
        }
        Ok((result, warnings))
    }

    fn report(&self, reference: Value, scenarios: Vec<Value>, warnings: Vec<String>) -> Value {
        json!({"schema": "nirs4all.robustness.report.v1", "mode": self.asked.mode, "slice_by": self.asked.slice_by,
            "reference": reference, "scenarios": scenarios, "warnings":warnings})
    }
}

fn no_intervals() -> ConformalOptions {
    use dag_ml_core::{ConformalMultiTargetPolicy, ConformalSmallSamplePolicy};
    ConformalOptions {
        coverages: Vec::new(),
        multi_target_policy: ConformalMultiTargetPolicy::Marginal,
        small_sample_policy: ConformalSmallSamplePolicy::Error,
        unit: None,
        unit_is_sample: false,
        group_by: Vec::new(),
        classes: Vec::new(),
        training_ids: None,
        training_unit_ids: None,
    }
}

/// Score the measured rows of each target in model order.
fn metrics(seen: &Observed, targets: &[String], classes: &[Value]) -> Result<Vec<Value>, String> {
    let truth = seen
        .rows
        .truth
        .as_ref()
        .ok_or("the evaluated dataset needs its measured targets")?;
    let Some(predicted) = seen.predicted_classes(classes)? else {
        let read = |(name, cells): (&String, (usize, &Column))| {
            let (column, cells) = (cells.0, cells.1.measured());
            let pairs = cells.iter().zip(&seen.rows.predictions);
            let pairs = pairs.filter(|(truth, _)| !truth.is_nan());
            let pairs = pairs.map(|(truth, point)| (*truth, point[column]));
            let (truth, points): (Vec<_>, Vec<_>) = pairs.unzip();
            scores(
                name,
                json!({"task":"regression","truth":truth,"predicted":points}),
            )
        };
        return targets
            .iter()
            .zip(truth.iter().enumerate())
            .map(read)
            .collect();
    };
    let truth = &truth[0];
    let measured = (0..truth.len() as u32).filter(|row| truth.has(*row as usize));
    let measured = measured.collect::<Vec<_>>();
    let pairs = [truth.at(&measured), predicted.at(&measured)];
    let mut names = classes.iter().map(label).collect::<Result<Vec<_>, _>>()?;
    let [observed, predicted] = if classes.is_empty() {
        pairs.map(|cells| cells.cells().map(|cell| cell.json()).collect::<Value>())
    } else {
        let [observed, predicted] = pairs.map(|cells| labels(&cells));
        let found = [observed?, predicted?];
        for name in found.iter().flat_map(|found| found.words()) {
            if !names.iter().any(|known| **known == **name) {
                names.push(name.to_string());
            }
        }
        found.map(|found| {
            let texts = (0..found.rows().len()).map(|row| json!(found.text(row)));
            texts.collect::<Value>()
        })
    };
    // Only a complete class list defines the order of the columns.
    if names.len() > classes.len() {
        if classes[0].is_number() {
            names.sort_by_key(|name| name.parse::<i128>().ok());
        } else {
            names.sort();
        }
    }
    let labels = (!names.is_empty()).then_some(names);
    let request = json!({"task":"classification","truth":observed,"predicted":predicted,"class_labels":labels});
    scores(targets.first().map_or("", String::as_str), request).map(|s| vec![s])
}

fn scores(target: &str, mut request: Value) -> Result<Value, String> {
    let count = request["truth"].as_array().unwrap().len();
    let metrics = if count == 0 {
        json!({})
    } else {
        request["include_scalars"] = json!(true);
        let mut scores = crate::diagnostics::diagnostics(&request)?;
        // A robustness report writes undefined values as null.
        for value in scores.as_object_mut().unwrap().values_mut() {
            if !value.is_number() {
                *value = Value::Null;
            }
        }
        scores
    };
    Ok(json!({"target":target,"n_samples":count,"metrics":metrics}))
}

#[derive(Deserialize)]
struct ModelRobustness {
    callback: Option<Callback>,
    #[serde(flatten)]
    audit: Map<String, Value>,
    scenarios: Vec<Scenario>,
    /// Source blocks to change; every source of spectra without it.
    sources: Option<Vec<String>>,
    /// The rows that `structural_refit` changes and fits the recipe on.
    training: Option<Value>,
    operands: Option<Value>,
}

/// Read a model on the rows of a labelled dataset, as they are and after each scenario. A model in a
/// file has its calibration, if any, there.
pub fn robustness(
    model: ModelAt,
    request: &Request,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
    let mut asked = ModelRobustness::deserialize(&request.fields).map_err(text)?;
    let mut audit = Audit::new(asked.audit, &request.datasets)?;
    audit.check(&mut asked.scenarios)?;
    let mode = audit.asked.mode;
    let refit = mode == Mode::StructuralRefit;
    if let Some(callback) = asked.callback {
        if !matches!(model, ModelAt::Host) {
            return Err("give a callback or a model".into());
        }
        if asked.training.is_some() || asked.operands.is_some() || refit {
            return Err(
                "structural_refit needs a model trained by run, whose recipe can be fitted again"
                    .into(),
            );
        }
        return audit.callback(callback, asked.scenarios, asked.sources.as_deref());
    }
    let (mut opened, file) = Model::open(model, library, run_id, budget)?;
    if let Some(file) = file.filter(|file| {
        file.member(CALIBRATION_MEMBER).is_some()
            && mode == Mode::CleanFrozen
            && audit.cohort.is_none()
            && audit.calibrated.is_none()
    }) {
        audit.calibrated = Some(PredictionCalibration::of_file(&*file)?);
    }
    if refit != asked.training.is_some() {
        return Err("`training` is the dataset that structural_refit fits again; give it with this mode alone".into());
    }
    let training = asked.training.as_ref();
    let training = training.map(|training| request.datasets.of(training).cloned());
    let mut training = training.transpose()?;
    // A scenario changes the columns in their order, which is the one of the model.
    let signed = &opened.plan().campaign.metadata;
    let signed = signed.get("raw_source_schema").cloned().unwrap_or_default();
    let mut warnings = Vec::new();
    // The datasets are compared before a change, which keeps the names.
    let mut contents = Vec::new();
    let datasets = std::iter::once(&mut audit.dataset);
    for dataset in datasets.chain(&mut audit.cohort).chain(&mut training) {
        let given = tables(dataset, opened.config())?;
        contents.push(RowIdentity::dataset_of(&given));
        let read = with_training_bands(opened.config(), &signed, &given, false)?;
        *dataset = read.0;
        warnings.extend(read.1);
    }
    let calibration_part = audit.asked.calibration.as_mut();
    let calibration_part = calibration_part.and_then(|cohort| cohort.selector.take());
    let selectors = [audit.asked.selector.take(), calibration_part];
    // `of`: 0 for the rows to evaluate, 1 for those that calibrate.
    let predict = |opened: &mut Model, of: usize, dataset: &CheckedDataset, step: &str| {
        let part = selectors[of].as_ref();
        let mut rows = Points::of(opened, dataset, part, &format!("{run_id}:{step}"))?;
        rows.0.row_identity.dataset.clone_from(&contents[of]);
        Ok::<_, String>(rows)
    };
    // `fitted`: the dataset that fitted the model.
    let known = |pipeline: &Model, rows: &Predicted, fitted: Option<&str>| {
        let names = rows.0.every_name(&rows.1);
        let same = rows.0.row_identity.is_of(fitted);
        let numbers = &rows.0.row_identity.numbered_rows;
        let known = pipeline
            .known(&(names.as_slice(), numbers), same)
            .into_iter();
        let given = rows
            .0
            .named_training(&rows.1, audit.asked.training_ids.as_ref());
        known.chain(given).reduce(|mut all, more| {
            all.extend(more);
            all
        })
    };
    let parent = opened.parent().map(str::to_owned);
    let of_run = parent.as_deref();
    let cohort = audit.cohort.as_ref();
    let rows = cohort.map(|dataset| predict(&mut opened, 1, dataset, "calibration"));
    let rows = rows.transpose()?;
    let trained = rows.as_ref();
    let trained = trained.and_then(|rows| known(&opened, rows, of_run));
    let calibration = audit.calibrate(rows, trained.as_ref())?;
    let clean = predict(&mut opened, 0, &audit.dataset, "reference")?;
    let trained = known(&opened, &clean, of_run);
    let (reference, notes) = audit.read(&clean, calibration.as_ref(), trained.as_ref(), false)?;
    warnings.extend(notes);
    let recalibrated = cohort.filter(|_| mode != Mode::CleanFrozen);
    let datasets = std::iter::once(&audit.dataset);
    let datasets = datasets.chain(recalibrated).chain(&training);
    let datasets = datasets.collect::<Vec<_>>();
    let mut results = Vec::new();
    for (at, scenario) in asked.scenarios.iter().enumerate() {
        let changed = scenario.apply(&datasets, asked.sources.as_deref())?;
        let mut refitted = match refit {
            true => {
                let model = opened.of_run();
                let model = model.ok_or("structural_refit needs the model of a run")?;
                let operands = asked.operands.clone();
                let fields = operands.map(|operands| ("operands".to_string(), operands));
                let input = Request::on(fields.into_iter().collect(), &changed[datasets.len() - 1]);
                let run = format!("{run_id}:refit:{at}");
                let output = retrain(model, input, library, &run)?;
                Some(Model::run(output.model(None)?, library, &run)?)
            }
            false => None,
        };
        let opened = refitted.as_mut().unwrap_or(&mut opened);
        // The new model learned the rows of `training`, which is the last dataset.
        let learned = contents.last().filter(|_| refit);
        let learned = learned.map_or(of_run, Option::as_deref);
        let own = match recalibrated {
            Some(_) => {
                let rows = predict(opened, 1, &changed[1], &format!("calibration:{at}"))?;
                let trained = known(opened, &rows, learned);
                audit.calibrate(Some(rows), trained.as_ref())?
            }
            None => None,
        };
        let mut rows = predict(opened, 0, &changed[0], &format!("scenario:{at}"))?;
        scenario.disturb(&mut rows.0)?;
        let shifted = own.is_none();
        let trained = known(opened, &rows, learned);
        let (mut result, _) = audit.read(
            &rows,
            own.as_ref().or(calibration.as_ref().filter(|_| !refit)),
            trained.as_ref(),
            shifted,
        )?;
        result["scenario"] = json!(scenario);
        results.push(result);
    }
    Ok(audit.report(reference, results, warnings))
}

/// Predictions that a host made with its own model.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HostCase {
    scenario: Option<Scenario>,
    points: Points,
    /// Of the calibration rows.
    calibration: Option<Points>,
}

#[derive(Deserialize)]
struct HostRobustness {
    #[serde(flatten)]
    audit: Map<String, Value>,
    reference: HostCase,
    scenarios: Vec<HostCase>,
}

/// The report of [`robustness`] from the predictions of a model that Core does not
/// run. The host predicts the datasets of [`change_spectra`].
pub fn robustness_report(request: &Request, library: &Path) -> Result<Value, String> {
    let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
    let asked = HostRobustness::deserialize(&request.fields).map_err(text)?;
    let audit = Audit::new(asked.audit, &request.datasets)?;
    if audit.asked.mode == Mode::StructuralRefit {
        return Err(
            "structural_refit needs a model trained by run, whose recipe can be fitted again"
                .into(),
        );
    }
    let scenarios = asked.scenarios.iter().map(|case| case.scenario.clone());
    let scenarios = scenarios.collect::<Option<Vec<_>>>();
    let mut scenarios = scenarios.ok_or("give the `scenario` of each prediction")?;
    audit.check(&mut scenarios)?;
    report_on_points(&audit, asked.reference, &scenarios, asked.scenarios)
}

/// A host keeps the predictor in its own process. It asks for one change at a time
/// so the spectra of all scenarios never have to fit in memory together.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Callback {
    Batch(usize),
    Answers(Vec<Points>),
}

impl Audit {
    fn callback(
        &self,
        callback: Callback,
        scenarios: Vec<Scenario>,
        sources: Option<&[String]>,
    ) -> Result<Value, String> {
        let held = |at| {
            let cohort = self.cohort.as_ref().zip(self.asked.calibration.as_ref());
            cohort.filter(|_| at == 0 || self.asked.mode == Mode::MatchedRecalibration)
        };
        let part = self.asked.selector.as_ref();
        match callback {
            Callback::Batch(at) => {
                // Draw on evaluation then calibration rows, as for a run. Predict in the opposite order.
                let cohort = held(at);
                let mut datasets = vec![&self.dataset];
                datasets.extend(cohort.map(|cohort| cohort.0));
                let changed;
                if at > 0 {
                    let scenario = scenarios.get(at - 1).ok_or("no such scenario")?;
                    changed = scenario.apply(&datasets, sources)?;
                    datasets = changed.iter().collect();
                }
                let mut predict = Vec::new();
                if let Some((_, asked)) = cohort {
                    predict.push(prediction_rows(datasets[1], asked.selector.as_ref())?);
                }
                predict.push(prediction_rows(datasets[0], part)?);
                let mut answer = json!({"predict":predict});
                if at < scenarios.len() {
                    answer["next"] = json!(at + 1);
                }
                Ok(answer)
            }
            Callback::Answers(points) => {
                let evaluation = Points::requested(&self.dataset, part)?;
                let calibration = held(0)
                    .map(|(data, asked)| Points::requested(data, asked.selector.as_ref()))
                    .transpose()?;
                let mut answers = points.into_iter();
                let mut next = |ids: &[String]| {
                    answers
                        .next()
                        .ok_or("missing predictions from the host")?
                        .in_order(ids)
                };
                let mut case = |at| -> Result<_, String> {
                    let calibration = calibration
                        .as_deref()
                        .filter(|_| held(at).is_some())
                        .map(&mut next)
                        .transpose()?;
                    Ok(HostCase {
                        scenario: None,
                        calibration,
                        points: next(&evaluation)?,
                    })
                };
                let reference = case(0)?;
                let cases = (1..=scenarios.len()).map(case).collect::<Result<_, _>>()?;
                if answers.next().is_some() {
                    return Err("extra predictions from the host".into());
                }
                report_on_points(self, reference, &scenarios, cases)
            }
        }
    }
}

fn report_on_points(
    audit: &Audit,
    reference: HostCase,
    scenarios: &[Scenario],
    cases: Vec<HostCase>,
) -> Result<Value, String> {
    // Each scenario predicts the same rows, even when their spectra change.
    let dataset = |data: &CheckedDataset| {
        let (identity, data) = (RowIdentity::of_dataset(data), data.clone());
        move |mut points: Points| {
            points.row_identity.clone_from(&identity);
            (points, data.clone())
        }
    };
    let evaluated = dataset(&audit.dataset);
    let cohort = audit.cohort.as_ref().map(dataset);
    let calibrate = |points: Option<Points>| {
        if points.is_some() != cohort.is_some() {
            return Err("a calibration needs its dataset and the predictions of its rows".into());
        }
        let predicted = points
            .zip(cohort.as_ref())
            .map(|(points, rows)| rows(points));
        let known = predicted.as_ref().and_then(|(points, rows)| {
            points.named_training(rows, audit.asked.training_ids.as_ref())
        });
        audit.calibrate(predicted, known.as_ref())
    };
    let calibration = calibrate(reference.calibration)?;
    let clean = evaluated(reference.points);
    let known = clean
        .0
        .named_training(&clean.1, audit.asked.training_ids.as_ref());
    let known = known.as_ref();
    let (reference, mut warnings) = audit.read(&clean, calibration.as_ref(), known, false)?;
    let mut results = Vec::new();
    for (scenario, case) in scenarios.iter().zip(cases) {
        let shifted = audit.asked.mode == Mode::CleanFrozen;
        let own = match shifted {
            true => None,
            false => calibrate(case.calibration)?,
        };
        let mut rows = evaluated(case.points);
        scenario.disturb(&mut rows.0)?;
        let used = own.as_ref().or(calibration.as_ref());
        let (mut result, notes) = audit.read(&rows, used, known, shifted)?;
        for note in notes {
            if !warnings.contains(&note) {
                warnings.push(note);
            }
        }
        result["scenario"] = json!(scenario);
        results.push(result);
    }
    Ok(audit.report(reference, results, warnings))
}

/// The selected rows in the host's matrix and the columns beside them.
pub(crate) fn prediction_rows(
    dataset: &CheckedDataset,
    part: Option<&Value>,
) -> Result<Value, String> {
    let selected = selected(dataset, part)?;
    let names = &selected.rows.names;
    let sources = selected.sources.iter().collect::<Vec<_>>();
    let incomplete = sources.iter().find_map(|source| source.incomplete(names));
    if let Some(reason) = incomplete {
        return Err(reason);
    }
    let (beside, joined) = side_by_side(&selected, false)?;
    let columns = match sources.as_slice() {
        [source] => source.features.as_deref(),
        _ => Some(&joined.names[..]),
    };
    let columns = columns.map(|names| names.iter().map(|name| &**name).collect::<Vec<_>>());
    let cells = |cells: &Column| cells.cells().map(|cell| cell.json()).collect::<Value>();
    let metadata = beside.metadata.iter();
    let metadata = metadata.map(|(name, column)| (name.clone(), cells(column)));
    let metadata = (!beside.metadata.is_empty()).then(|| metadata.collect::<Map<_, _>>());
    let every = (0..selected.len() as u32).collect::<Vec<_>>();
    let names = names.iter().map(|name| name.as_str()).collect::<Vec<_>>();
    Ok(json!({
        "x": matrix_of(&sources, false, &every)?,
        "sample_ids": names,
        "feature_names": columns,
        "metadata": metadata,
        "groups": selected.rows.groups.as_ref().map(cells),
        "numbered_rows": are_numbered(&selected),
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpectraChange {
    datasets: Vec<Value>,
    scenario: Option<Scenario>,
    #[serde(default)]
    random_state: u32,
    /// The rows to predict of each dataset, as one matrix.
    selectors: Option<Vec<Option<Value>>>,
    sources: Option<Vec<String>>,
    /// Each dataset as a JSON text, for a language whose values do not keep every record.
    #[serde(default)]
    as_text: bool,
}

impl SpectraChange {
    /// The datasets after the scenario, which gets its random state.
    fn apply(&mut self, request: &Request, library: &Path) -> Result<Vec<CheckedDataset>, String> {
        let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
        let datasets = self.datasets.iter().map(|data| request.datasets.of(data));
        let datasets = datasets.collect::<Result<Vec<_>, _>>()?;
        let Some(scenario) = &mut self.scenario else {
            return Ok(datasets.into_iter().cloned().collect());
        };
        scenario.complete(self.random_state);
        scenario.apply(&datasets, self.sources.as_deref())
    }
}

/// `datasets` after a `scenario`, and the complete scenario.
pub(crate) fn changed_datasets(
    request: &Request,
    library: &Path,
) -> Result<(Vec<CheckedDataset>, Value), String> {
    let mut asked = SpectraChange::deserialize(&request.fields).map_err(text)?;
    if asked.selectors.is_some() {
        return Err("`selectors` gives rows, and not datasets".into());
    }
    let changed = asked.apply(request, library)?;
    Ok((changed, json!(asked.scenario)))
}

/// `datasets` after a `scenario`, for a host that predicts them itself. With `selectors`, one matrix
/// for each dataset.
pub fn change_spectra(request: &Request, library: &Path) -> Result<Value, String> {
    let mut asked = SpectraChange::deserialize(&request.fields).map_err(text)?;
    let changed = asked.apply(request, library)?;
    if let Some(parts) = asked.selectors {
        if changed.len() != parts.len() {
            return Err("give a selector or null for each dataset".into());
        }
        let rows = changed.iter().zip(parts);
        let rows = rows.map(|(data, part)| prediction_rows(data, part.as_ref()));
        let rows = rows.collect::<Result<Vec<_>, _>>()?;
        return Ok(json!({"datasets":rows, "scenario":asked.scenario}));
    }
    let record = |data: &CheckedDataset| match asked.as_text {
        true => data.record().to_string().into(),
        false => data.record(),
    };
    let changed = changed.iter().map(record).collect::<Value>();
    Ok(json!({"scenario": asked.scenario, "datasets": changed}))
}

#[cfg(test)]
#[path = "scoring_tests.rs"]
mod scoring_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_uncertainty::calibrate;
    use crate::run_folder::ModelPlace;
    use crate::test_fixture::{dense_training_record, request};

    #[test]
    fn only_augmentation_operators_change_spectra() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let data = dense_training_record();
        let apply = |scenario: Value| {
            let asked = json!({"datasets":[data],"scenario":scenario});
            change_spectra(&request(asked), Path::new(&library))
        };
        let drift = json!({"class":"n4m:augmentation.drift.linear_drift",
            "params":{"offset_min":0.2,"offset_max":0.2,"slope_min":0.0,"slope_max":0.0}});
        let changed = apply(json!({"operator":drift})).unwrap();
        let rows = |data: &Value| {
            serde_json::from_value::<Vec<Vec<f64>>>(
                data["dataset"]["sources"][0]["array"]["values"].clone(),
            )
            .unwrap()
        };
        let mut expected = rows(&data);
        for value in expected.iter_mut().flatten() {
            *value += 0.2;
        }
        let actual = rows(&changed["datasets"][0]);
        assert_eq!(actual.len(), expected.len());
        for (row, wanted) in actual.iter().zip(expected) {
            assert_eq!(row.len(), wanted.len());
            for (cell, value) in row.iter().zip(wanted) {
                assert!((cell - value).abs() <= 1e-12 + 1e-7 * value.abs());
            }
        }
        for (scenario, message) in [
            (
                json!({"operator":"n4m:preprocessing.scatter.snv"}),
                "needs an augmentation operator",
            ),
            (
                json!({"kind":"spectral_bias","severity":1.0}),
                "unknown scenario kind spectral_bias; use spectral_noise",
            ),
        ] {
            assert!(apply(scenario).unwrap_err().contains(message));
        }
    }

    fn place(path: &Path) -> ModelAt<'_> {
        ModelAt::Place(ModelPlace { path, id: None })
    }

    #[test]
    fn a_file_keeps_the_calibration_of_the_selected_model() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let library = Path::new(&library);
        let budget = N4aMemoryBudget::default();
        let rows = |prefix: &str| {
            let mut rows = dense_training_record();
            let ids = (0..12).map(|i| format!("{prefix}s{i}")).collect::<Vec<_>>();
            rows["origin_ids"] = json!(ids);
            rows["dataset"]["sample_ids"] = json!(ids);
            rows["dataset"]["sources"][0]["sample_ids"] = json!(ids);
            rows
        };
        let tuned = json!({"schema":"dag-ml.pipeline-dsl.v1",
            "dsl":[{"model":{"class":"n4m:models.pls.pls_regression"}}],
            "tuning":{"n_trials":2,"sampler":"random","seed":91,"space":{"model.n_components":[1,2]}}});
        let ridge = json!({"schema":"dag-ml.pipeline-dsl.v1",
            "dsl":[{"model":{"class":"n4m:models.regularized.ridge","params":{"alpha":1.0,"scale_x":false}}}]});
        let noise = json!({"kind":"spectral_noise","severity":0.01,"random_state":1});
        let shift = json!({"kind":"spectral_shift","severity":1.0});
        for (recipe, scenario) in [(tuned, noise), (ridge, shift)] {
            let dir = tempfile::tempdir().unwrap();
            let model = dir.path().join("model.n4a");
            let calibrated = dir.path().join("calibrated.n4a");
            let asked = json!({"dataset":rows(""),"pipeline":recipe});
            let run = crate::test_results::run(&asked, "spectra", library, "train").unwrap();
            let archive = crate::n4a_owner_native::recipe_archive(&run, budget).unwrap();
            std::fs::write(&model, archive.archive_bytes()).unwrap();
            let asked = json!({"dataset":rows("cal."),"options":{"coverages":[0.8],
                "multi_target_policy":"marginal","small_sample_policy":"error"}});
            calibrate(
                place(&model),
                &request(asked),
                Some(&calibrated),
                library,
                "calibrate",
                budget,
            )
            .unwrap();
            let query = rows("fresh.");
            let asked = json!({"dataset":query});
            let prediction = calibrate(
                place(&calibrated),
                &request(asked),
                None,
                library,
                "predict",
                budget,
            )
            .unwrap();
            let asked = json!({"dataset":query,"mode":"clean_frozen","scenarios":[scenario]});
            let asked = request(asked);
            let report = |path| robustness(place(path), &asked, library, "report", budget).unwrap();
            assert!(report(&model)["reference"].get("conformal").is_none());
            let found = report(&calibrated);
            let reference = &found["reference"];
            assert_eq!(reference["sample_ids"], prediction["sample_ids"]);
            assert_eq!(reference["point_predictions"], prediction["predictions"]);
            assert_eq!(
                reference["intervals"][0]["cells"],
                prediction["results"][0]["cells"]
            );
            assert_eq!(
                found["scenarios"][0]["conformal"]["guarantee"],
                "invalidated"
            );
        }
    }
}
