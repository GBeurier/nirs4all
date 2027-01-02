//! Errors and intervals of a model on spectra that changed, for any operators.
//!
//! Methods owns the changes and the metrics. This module applies one change to every cohort
//! that a mode needs, and reads the model again, or fits it again, on the changed rows.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use n4m::roles::{self, FitInputs, ParamValue};
use n4m::{Context, MatrixRef};
use nirs4all_io_core::{public_dataset as io, training_record::measured_value};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::conformal::CALIBRATION_MEMBER;
use crate::conformal_rows::{
    calibrate_predictions, label, ConformalOptions, PredictionCalibration, RowIdentity,
};
use crate::methods_library::configure_methods_runtime_for_source;
use crate::n4a::N4aMemoryBudget;
use crate::n4m_roles::{recipe_step, uses_axis};
use crate::pipeline_uncertainty::{
    know_units, names, selected, unit_of_scans, Model, ModelAt, Observed, Points,
};
use crate::pipeline_workflow::dsl_series::tables;
use crate::pipeline_workflow::dsl_sources::with_training_bands;
use crate::pipeline_workflow::{parent_of_plan, retrain};
use crate::run_folder::ModelPlace;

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
            let across = |rows: &[Vec<f64>]| {
                let column = |at| rows.iter().map(|row| row[at]).collect::<Vec<_>>();
                (0..rows.first().map_or(0, Vec::len))
                    .map(column)
                    .collect::<Vec<_>>()
            };
            points.values = across(&self.change(&across(&points.values), None)?);
        }
        Ok(())
    }

    fn change(&self, x: &[Vec<f64>], axis: Option<&[f64]>) -> Result<Vec<Vec<f64>>, String> {
        let columns = x.first().map_or(0, Vec::len);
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
        let flat = x.concat();
        let matrix = MatrixRef::row_major(&flat, x.len(), columns).map_err(text)?;
        let mut inputs = FitInputs::new(matrix);
        // A kind counts in columns; an operator reads the axis of the source.
        if let Some(axis) = axis.filter(|_| self.operator.is_some() && uses_axis(&info)) {
            inputs = inputs.axis(axis);
        }
        let changed = roles::run_procedure(&context, &method, Some(&params), &inputs);
        let changed = changed.and_then(|changed| changed.double_matrix("X"));
        let changed = changed.map_err(|e| format!("scenario {}: {e}", self.id))?;
        if (changed.rows, changed.cols) != (x.len(), columns) {
            return Err(format!("scenario {}: {method} changes the shape", self.id));
        }
        let rows = changed.data.chunks_exact(columns.max(1));
        Ok(rows.map(<[f64]>::to_vec).collect())
    }

    /// Change the spectra of `datasets` as one matrix: every row has its own draw, and what an
    /// operator draws once is the same in every dataset.
    pub(crate) fn apply(
        &self,
        datasets: &[&Value],
        sources: Option<&[String]>,
    ) -> Result<Vec<Value>, String> {
        let records = datasets
            .iter()
            .map(|dataset| io::normalize_dataset(dataset));
        let mut records = records.collect::<Result<Vec<_>, _>>()?;
        if self.on_predictions() {
            return Ok(records);
        }
        let first = &records.first().ok_or("give a dataset")?["dataset"]["sources"];
        let first = first.as_array().ok_or("the dataset has no source")?;
        let name = |source: &Value| source["name"].as_str().unwrap_or_default().to_owned();
        let signal = |source: &&Value| source["representation_id"] == "signal_1d";
        let names = match (sources, first.as_slice()) {
            (Some(names), _) => names.to_vec(),
            (None, [only]) => vec![name(only)],
            (None, several) => several.iter().filter(signal).map(name).collect(),
        };
        if names.is_empty() {
            return Err("no source holds spectra; name the `sources` to change".into());
        }
        for name in names {
            let place = |record: &Value| {
                let sources = record["dataset"]["sources"].as_array();
                let place = sources.and_then(|all| all.iter().position(|s| s["name"] == *name));
                place.ok_or_else(|| format!("a dataset has no source {name}"))
            };
            let places = records.iter().map(place).collect::<Result<Vec<_>, _>>()?;
            let (mut x, mut cells) = (Vec::new(), Vec::new());
            for (at, (record, place)) in records.iter().zip(&places).enumerate() {
                let source = &record["dataset"]["sources"][*place];
                let rows = source["array"]["values"].as_array().into_iter().flatten();
                let present = &source["presence_mask"]["values"];
                for (row, values) in rows.enumerate().filter(|(row, _)| present[*row] != false) {
                    let values = serde_json::from_value::<Vec<f64>>(values.clone());
                    x.push(values.map_err(|_| {
                        format!("the source {name} has no complete row of numbers for each sample")
                    })?);
                    cells.push((at, *place, row));
                }
            }
            let source = &records[0]["dataset"]["sources"][places[0]];
            let axis = source["axes"][1].as_str().unwrap_or_default();
            let axis = source["axis_coordinates"][axis].as_array();
            let axis =
                axis.and_then(|axis| axis.iter().map(Value::as_f64).collect::<Option<Vec<_>>>());
            for ((at, place, row), values) in
                cells.into_iter().zip(self.change(&x, axis.as_deref())?)
            {
                let array = &mut records[at]["dataset"]["sources"][place]["array"];
                array["dtype"] = json!("float64");
                array["values"][row] = json!(values);
            }
        }
        Ok(records)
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
    dataset: Value,
    selector: Option<Value>,
    options: ConformalOptions,
    /// The repeated scans that `dataset` declares, see [`unit_of_scans`].
    #[serde(default)]
    repetition: Value,
}

/// What to read on each scenario.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Audit {
    #[serde(default)]
    mode: Mode,
    #[serde(default)]
    random_state: u32,
    /// The labelled rows to predict.
    dataset: Value,
    selector: Option<Value>,
    /// Metadata columns: each combination of their values has its own results.
    #[serde(default)]
    slice_by: Vec<String>,
    calibration: Option<Cohort>,
    /// A calibration that exists already, for `clean_frozen`.
    calibrated: Option<Value>,
    /// Samples that trained the model, when it does not say it. Without them nobody can check
    /// whether the model has seen the rows, and the report says so.
    training_ids: Option<BTreeSet<String>>,
}

/// The predictions of a model for the rows of a dataset, which is given beside them.
type Predicted = (Points, Value);

impl Audit {
    fn check(&self, scenarios: &mut [Scenario]) -> Result<(), String> {
        for scenario in &mut *scenarios {
            scenario.complete(self.random_state);
        }
        let mut ids = BTreeSet::new();
        if let Some(twice) = scenarios.iter().find(|scenario| !ids.insert(&scenario.id)) {
            return Err(format!(
                "two scenarios are named {}; give each an `id`",
                twice.id
            ));
        }
        let on_predictions = scenarios.iter().find(|scenario| scenario.on_predictions());
        if let Some(scenario) = on_predictions.filter(|_| self.mode != Mode::CleanFrozen) {
            let id = &scenario.id;
            return Err(format!(
                "scenario {id} changes the predictions alone: use the mode clean_frozen"
            ));
        }
        match (self.mode, &self.calibration, &self.calibrated) {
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
        let (Some(cohort), Some((points, record))) = (&self.calibration, predicted) else {
            let stored = self.calibrated.clone();
            return stored.map(PredictionCalibration::from_value).transpose();
        };
        let mut options = cohort.options.clone();
        unit_of_scans(&mut options, &record, &cohort.repetition);
        options.training_ids = points.named_training(options.training_ids.as_ref());
        let part = cohort.selector.as_ref();
        let rows = points.rows(&record, part, &mut options, &[])?.rows;
        if let Some(known) = known {
            know_units(&mut options, &record, known);
            let all = options.training_ids.get_or_insert_with(BTreeSet::new);
            all.extend(known.iter().cloned());
        }
        calibrate_predictions(&rows, &options).map(Some)
    }

    /// The results of one scenario. `shifted` says that the calibration saw other spectra.
    fn read(
        &self,
        (points, record): &Predicted,
        calibration: Option<&PredictionCalibration>,
        known: Option<&BTreeSet<String>>,
        shifted: bool,
    ) -> Result<(Value, Vec<String>), String> {
        let mut options = calibration.map_or_else(no_intervals, |c| c.options.clone());
        let part = self.selector.as_ref();
        let seen = points.rows(record, part, &mut options, &self.slice_by)?;
        let every = (0..seen.rows.sample_ids.len()).collect::<Vec<_>>();
        let targets = points.targets(record);
        let mut warnings = seen.rows.warnings.clone();
        let mut read = |at: &[usize]| {
            let seen = seen.take(at);
            let mut intervals = Vec::new();
            let mut result = json!({"n_samples": at.len(), "metrics": metrics(&seen, &targets, &options.classes)?,
                "sample_ids": seen.rows.sample_ids, "point_predictions": seen.rows.predictions});
            if let Some(calibration) = calibration {
                let mut applied = calibration.apply(&seen.rows)?;
                for note in names(&applied["warnings"]) {
                    if !warnings.contains(&note) {
                        warnings.push(note);
                    }
                }
                for level in applied["results"].as_array_mut().into_iter().flatten() {
                    if let Some(cells) = level
                        .as_object_mut()
                        .and_then(|level| level.remove("cells"))
                    {
                        intervals.push(json!({
                            "columns": level["columns"], "coverage": level["coverage"], "cells": cells
                        }));
                    }
                }
                let guarantee = match shifted {
                    true => json!("invalidated"),
                    false => applied["guarantee"].clone(),
                };
                result["conformal"] = json!({"results": applied["results"], "guarantee": guarantee,
                    "training_overlap": applied["training_overlap"]});
            }
            result["intervals"] = Value::Array(intervals);
            Ok::<_, String>(result)
        };
        let mut result = read(&every)?;
        let mut slices = BTreeMap::<String, Vec<usize>>::new();
        for at in every.iter().filter(|_| !self.slice_by.is_empty()) {
            let cells = self.slice_by.iter().map(|name| &seen.others[name][*at]);
            slices
                .entry(json!(cells.collect::<Vec<_>>()).to_string())
                .or_default()
                .push(*at);
        }
        let mut parts = Vec::new();
        for at in slices.values() {
            let mut part = read(at)?;
            let cell = |name: &String| (name.clone(), seen.others[name][at[0]].clone());
            part["slice"] = self.slice_by.iter().map(cell).collect::<Map<_, _>>().into();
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
        json!({"schema": "nirs4all.robustness.report.v1", "mode": self.mode, "slice_by": self.slice_by,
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
    let predicted = seen.predicted_classes(classes)?;
    if predicted.is_empty() {
        let read = |(column, name): (usize, &String)| {
            let pairs = truth.iter().zip(&seen.rows.predictions);
            let (truth, points): (Vec<_>, Vec<_>) = pairs
                .filter_map(|(row, point)| Some((measured_value(&row[column])?, point[column])))
                .unzip();
            scores(
                name,
                json!({"task":"regression","truth":truth,"predicted":points}),
            )
        };
        return targets.iter().enumerate().map(read).collect();
    }
    let mut names = classes.iter().map(label).collect::<Result<Vec<_>, _>>()?;
    let mut class = |value: &Value| {
        if classes.is_empty() {
            return Ok::<_, String>(value.clone());
        }
        let name = label(value)?;
        if !names.contains(&name) {
            names.push(name.clone());
        }
        Ok(Value::String(name))
    };
    let pairs = truth
        .iter()
        .zip(predicted)
        .filter(|(row, _)| !row[0].is_null());
    let pairs = pairs.map(|(row, point)| Ok((class(&row[0])?, class(&point)?)));
    let (observed, predicted): (Vec<_>, Vec<_>) = pairs.collect::<Result<_, String>>()?;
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
pub(crate) struct ModelRobustness {
    callback: Option<Callback>,
    model: Option<Value>,
    #[serde(flatten)]
    audit: Map<String, Value>,
    scenarios: Vec<Scenario>,
    /// Source blocks to change; every source of spectra without it.
    sources: Option<Vec<String>>,
    /// The rows that `structural_refit` changes and fits the recipe on.
    training: Option<Value>,
    operands: Option<Value>,
}

/// Read the model of a run on the rows of a labelled dataset, as they are and after each
/// scenario. With `archive`, a `.n4a` file or a folder of results holds the model, and the file its
/// calibration if any.
pub fn robustness(
    request: &str,
    archive: Option<ModelPlace>,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let request = serde_json::from_str(request).map_err(text)?;
    model_robustness(request, archive.into(), library, run_id, budget)
}

/// See [`robustness`].
pub(crate) fn model_robustness(
    mut request: ModelRobustness,
    at: ModelAt,
    library: &Path,
    run_id: &str,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
    let audit = std::mem::take(&mut request.audit);
    let mut audit: Audit = serde_json::from_value(audit.into()).map_err(text)?;
    audit.check(&mut request.scenarios)?;
    if let Some(callback) = request.callback {
        if !matches!(at, ModelAt::Request) || request.model.is_some() {
            return Err("give a callback or a model".into());
        }
        if request.training.is_some()
            || request.operands.is_some()
            || audit.mode == Mode::StructuralRefit
        {
            return Err(
                "structural_refit needs a model trained by run, whose recipe can be fitted again"
                    .into(),
            );
        }
        return audit.callback(callback, request.scenarios, request.sources.as_deref());
    }
    let (mut opened, file) = Model::open(request.model, at, library, run_id, budget)?;
    if let Some(file) = file.filter(|file| {
        file.member(CALIBRATION_MEMBER).is_some()
            && audit.mode == Mode::CleanFrozen
            && audit.calibration.is_none()
            && audit.calibrated.is_none()
    }) {
        audit.calibrated = Some(json!(PredictionCalibration::of_file(&*file)?));
    }
    let refit = audit.mode == Mode::StructuralRefit;
    if refit != request.training.is_some() {
        return Err("`training` is the dataset that structural_refit fits again; give it with this mode alone".into());
    }
    // `fitted`: the dataset that fitted the model.
    let known = |pipeline: &Model, rows: &Predicted, fitted: Option<&Value>| {
        let names = rows.0.every_name(&rows.1);
        let same = rows.0.row_identity.is_of(fitted);
        let numbers = &rows.0.row_identity.numbered_rows;
        let known = pipeline
            .known(&(names.as_slice(), numbers), same)
            .into_iter();
        let given = rows.0.named_training(audit.training_ids.as_ref());
        known.chain(given).reduce(|mut all, more| {
            all.extend(more);
            all
        })
    };
    // A scenario changes the columns in their order, which is the one of the model.
    let signed = &opened.plan().campaign.metadata;
    let signed = signed.get("raw_source_schema").cloned().unwrap_or_default();
    let mut warnings = Vec::new();
    // The datasets are compared before a change, which keeps the names.
    let mut contents = Vec::new();
    let datasets = std::iter::once(&mut audit.dataset)
        .chain(audit.calibration.as_mut().map(|cohort| &mut cohort.dataset))
        .chain(&mut request.training);
    for dataset in datasets {
        let given = tables(dataset, opened.config())?;
        contents.push(RowIdentity::dataset_of(&given));
        let read = with_training_bands(opened.config(), &signed, &given, false)?;
        *dataset = read.0;
        warnings.extend(read.1);
    }
    let evaluation = audit.selector.take();
    let calibration_part = audit.calibration.as_mut().and_then(|c| c.selector.take());
    let predict = |opened: &mut Model, dataset: (usize, &Value), step: &str| {
        let part = if dataset.0 == 0 {
            evaluation.as_ref()
        } else {
            calibration_part.as_ref()
        };
        let mut rows = Points::of(opened, dataset.1, part, &format!("{run_id}:{step}"))?;
        rows.0.row_identity.dataset.clone_from(&contents[dataset.0]);
        Ok::<_, String>(rows)
    };
    let cohort = audit.calibration.as_ref().map(|cohort| &cohort.dataset);
    let parent = parent_of_plan(opened.plan()).cloned();
    let of_run = parent.as_ref();
    let rows = cohort
        .map(|dataset| predict(&mut opened, (1, dataset), "calibration"))
        .transpose()?;
    let trained = rows.as_ref();
    let trained = trained.and_then(|rows| known(&opened, rows, of_run));
    let calibration = audit.calibrate(rows, trained.as_ref())?;
    let clean = predict(&mut opened, (0, &audit.dataset), "reference")?;
    let trained = known(&opened, &clean, of_run);
    let (reference, notes) = audit.read(&clean, calibration.as_ref(), trained.as_ref(), false)?;
    warnings.extend(notes);
    let mut results = Vec::new();
    for (at, scenario) in request.scenarios.iter().enumerate() {
        let recalibrated = cohort.filter(|_| audit.mode != Mode::CleanFrozen);
        let datasets = std::iter::once(&audit.dataset);
        let datasets = datasets.chain(recalibrated).chain(&request.training);
        let datasets = datasets.collect::<Vec<_>>();
        let changed = scenario.apply(&datasets, request.sources.as_deref())?;
        let mut refitted = match refit {
            true => {
                let model = opened.record();
                let model = model.ok_or("structural_refit needs the model of a run")?;
                let rows = &changed[datasets.len() - 1];
                let run = format!("{run_id}:refit:{at}");
                let mut input = json!({"model": model, "dataset": rows});
                if let Some(operands) = &request.operands {
                    input["operands"] = operands.clone();
                }
                let model = retrain(input, library, &run)?;
                Some(Model::run(model.record, library, &run)?)
            }
            false => None,
        };
        let opened = refitted.as_mut().unwrap_or(&mut opened);
        // The new model learned the rows of `training`, which is the last dataset.
        let learned = contents.last().filter(|_| refit);
        let learned = learned.map_or(of_run, Option::as_ref);
        let own = match recalibrated {
            Some(_) => {
                let rows = predict(opened, (1, &changed[1]), &format!("calibration:{at}"))?;
                let trained = known(opened, &rows, learned);
                audit.calibrate(Some(rows), trained.as_ref())?
            }
            None => None,
        };
        let mut rows = predict(opened, (0, &changed[0]), &format!("scenario:{at}"))?;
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
pub fn robustness_report(request: &str, library: &Path) -> Result<Value, String> {
    let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
    let request: HostRobustness = serde_json::from_str(request).map_err(text)?;
    let audit: Audit = serde_json::from_value(request.audit.into()).map_err(text)?;
    if audit.mode == Mode::StructuralRefit {
        return Err(
            "structural_refit needs a model trained by run, whose recipe can be fitted again"
                .into(),
        );
    }
    let scenarios = request.scenarios.iter().map(|case| case.scenario.clone());
    let scenarios = scenarios.collect::<Option<Vec<_>>>();
    let mut scenarios = scenarios.ok_or("give the `scenario` of each prediction")?;
    audit.check(&mut scenarios)?;
    report_on_points(&audit, request.reference, &scenarios, request.scenarios)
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
            self.calibration
                .as_ref()
                .filter(|_| at == 0 || self.mode == Mode::MatchedRecalibration)
        };
        match callback {
            Callback::Batch(at) => {
                // Draw on evaluation then calibration rows, as for a run. Predict in the opposite order.
                let cohort = held(at);
                let mut datasets = vec![&self.dataset];
                datasets.extend(cohort.map(|c| &c.dataset));
                let changed;
                if at > 0 {
                    let scenario = scenarios.get(at - 1).ok_or("no such scenario")?;
                    changed = scenario.apply(&datasets, sources)?;
                    datasets = changed.iter().collect();
                }
                let mut predict = Vec::new();
                if let Some(c) = cohort {
                    predict.push(prediction_rows(datasets[1], c.selector.as_ref())?);
                }
                predict.push(prediction_rows(datasets[0], self.selector.as_ref())?);
                let mut answer = json!({"predict":predict});
                if at < scenarios.len() {
                    answer["next"] = json!(at + 1);
                }
                Ok(answer)
            }
            Callback::Answers(points) => {
                let evaluation = Points::requested(&self.dataset, self.selector.as_ref())?;
                let calibration = held(0)
                    .map(|c| Points::requested(&c.dataset, c.selector.as_ref()))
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
    let dataset = |data: &Value| {
        let record = io::normalize_dataset(data)?;
        let identity = RowIdentity::of_dataset(&record);
        Ok::<_, String>(move |mut points: Points| {
            points.row_identity.clone_from(&identity);
            (points, record.clone())
        })
    };
    let evaluated = dataset(&audit.dataset)?;
    let cohort = audit
        .calibration
        .as_ref()
        .map(|cohort| dataset(&cohort.dataset))
        .transpose()?;
    let calibrate = |points: Option<Points>| {
        if points.is_some() != cohort.is_some() {
            return Err("a calibration needs its dataset and the predictions of its rows".into());
        }
        let predicted = points
            .zip(cohort.as_ref())
            .map(|(points, rows)| rows(points));
        let known = predicted
            .as_ref()
            .and_then(|(points, _)| points.named_training(audit.training_ids.as_ref()));
        audit.calibrate(predicted, known.as_ref())
    };
    let calibration = calibrate(reference.calibration)?;
    let clean = evaluated(reference.points);
    let known = clean.0.named_training(audit.training_ids.as_ref());
    let known = known.as_ref();
    let (reference, mut warnings) = audit.read(&clean, calibration.as_ref(), known, false)?;
    let mut results = Vec::new();
    for (scenario, case) in scenarios.iter().zip(cases) {
        let shifted = audit.mode == Mode::CleanFrozen;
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
pub(crate) fn prediction_rows(record: &Value, part: Option<&Value>) -> Result<Value, String> {
    let selected = selected(record, part)?;
    let joined = io::join_sources(&selected, false)?;
    let data = &joined["dataset"];
    let sources = selected["dataset"]["sources"].as_array().unwrap();
    let columns = match sources.as_slice() {
        [source] => &source["feature_names"],
        _ => &data["sources"][0]["feature_names"],
    };
    Ok(
        json!({"x":data["sources"][0]["array"]["values"], "sample_ids":data["sample_ids"],
                "feature_names":columns, "metadata":data["metadata"], "groups":data["groups"]["values"],
                "numbered_rows": crate::pipeline_workflow::dsl_rows::are_numbered(&selected)}),
    )
}

/// `datasets` after a `scenario`, as one matrix, for a host that predicts them itself.
pub fn change_spectra(request: &str, library: &Path) -> Result<Value, String> {
    let _runtime = configure_methods_runtime_for_source(library).map_err(text)?;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        datasets: Vec<Value>,
        scenario: Option<Scenario>,
        #[serde(default)]
        random_state: u32,
        selectors: Option<Vec<Option<Value>>>,
        sources: Option<Vec<String>>,
        /// Each dataset as a JSON text, for a language whose values do not keep every record.
        #[serde(default)]
        as_text: bool,
    }
    let mut request: Request = serde_json::from_str(request).map_err(text)?;
    let datasets = request.datasets.iter().collect::<Vec<_>>();
    let changed = match request.scenario.as_mut() {
        Some(scenario) => {
            scenario.complete(request.random_state);
            scenario.apply(&datasets, request.sources.as_deref())?
        }
        None => request.datasets,
    };
    if let Some(parts) = request.selectors {
        if changed.len() != parts.len() {
            return Err("give a selector or null for each dataset".into());
        }
        let rows = changed
            .iter()
            .zip(parts)
            .map(|(record, part)| prediction_rows(record, part.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(json!({"datasets":rows, "scenario":request.scenario}));
    }
    let changed = match request.as_text {
        true => Value::from_iter(changed.iter().map(Value::to_string)),
        false => json!(changed),
    };
    Ok(json!({"scenario": request.scenario, "datasets": changed}))
}

#[cfg(test)]
#[path = "scoring_tests.rs"]
mod scoring_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_uncertainty::calibrate;
    use crate::test_fixture::dense_training_record;

    #[test]
    fn only_augmentation_operators_change_spectra() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let data = dense_training_record();
        let apply = |scenario: Value| {
            let request = json!({"datasets":[data],"scenario":scenario});
            change_spectra(&request.to_string(), Path::new(&library))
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

    fn place(path: &Path) -> ModelPlace<'_> {
        ModelPlace { path, id: None }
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
            let request = json!({"dataset":rows(""),"pipeline":recipe});
            let run = crate::pipeline_workflow::run(&request, "spectra", library, "train").unwrap();
            let archive = crate::n4a_owner_native::recipe_archive(&run.record, budget).unwrap();
            std::fs::write(&model, archive.archive_bytes()).unwrap();
            let request = json!({"dataset":rows("cal."),"options":{"coverages":[0.8],
                "multi_target_policy":"marginal","small_sample_policy":"error"}});
            calibrate(
                &request.to_string(),
                Some(place(&model)),
                Some(&calibrated),
                library,
                "calibrate",
                budget,
            )
            .unwrap();
            let query = rows("fresh.");
            let request = json!({"dataset":query});
            let prediction = calibrate(
                &request.to_string(),
                Some(place(&calibrated)),
                None,
                library,
                "predict",
                budget,
            )
            .unwrap();
            let request =
                json!({"dataset":query,"mode":"clean_frozen","scenarios":[scenario]}).to_string();
            let report =
                |path| robustness(&request, Some(place(path)), library, "report", budget).unwrap();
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
