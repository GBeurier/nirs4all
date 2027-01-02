//! Split conformal calibration from the predictions of any model.
//!
//! DAG-ML owns the scores, ranks, radii, intervals and class sets. This module decides
//! which rows form one independent unit, and records what the promised coverage rests on.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::conformal::aligned::{self, CalibrationScores};
use dag_ml_core::conformal::minimum_conformal_sample_count;
use dag_ml_core::{ConformalMultiTargetPolicy, ConformalRadius, ConformalSmallSamplePolicy};
use nirs4all_io_core::dataset_rows::check_target_names;
use nirs4all_io_core::public_dataset as io;
use nirs4all_io_core::training_record::target_columns;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::n4a::{ArtifactKind, N4aManifest, N4aMember, N4aMemberBytes};
use crate::n4a_owner_native::attachment;
use crate::pipeline_workflow::dsl_sources::{given_names, numbers_of_new_rows};

pub(crate) const CALIBRATION_MEMBER: &str = "conformal/calibration.json";
pub(crate) const CALIBRATION_ARTIFACT: &str = "conformal-calibration";

pub const PREDICTION_CALIBRATION_SCHEMA: &str = "nirs4all.conformal.v1";

/// The member of a prediction that a host gives back with it, as it is.
pub(crate) const ROW_IDENTITY: &str = "row_identity";

/// Which rows were predicted, when their names alone do not say it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RowIdentity {
    /// The dataset of the rows, see [`io::row_parent`].
    pub dataset: Option<Value>,
    /// The names of this dataset that nobody gave. They say nothing outside it.
    pub numbered_rows: BTreeSet<String>,
}

impl RowIdentity {
    /// The parent and positions of rows that have no name.
    pub(crate) fn parent_of(record: &Value) -> Option<Value> {
        let numbers = !io::unnamed_rows(record).is_empty();
        numbers.then(|| io::row_parent(record).ok()).flatten()
    }

    /// The dataset that the rows of a record come from, for the numbers of those without a name.
    pub(crate) fn dataset_of(record: &Value) -> Option<Value> {
        Self::parent_of(record).map(|mut parent| parent["dataset"].take())
    }

    /// The `count` new rows of a request: its `dataset`, or a matrix, which has no identity.
    pub(crate) fn of_new_rows(rows: &Value, count: usize) -> Self {
        let Some(dataset) = rows.get("dataset") else {
            let numbers = given_names(rows, count).is_none();
            let numbers = numbers.then(|| numbers_of_new_rows(count));
            return Self {
                dataset: None,
                numbered_rows: numbers.into_iter().flatten().collect(),
            };
        };
        Self::of_dataset(dataset)
    }

    /// The rows of a record.
    pub(crate) fn of_dataset(record: &Value) -> Self {
        Self {
            dataset: Self::dataset_of(record),
            numbered_rows: io::unnamed_rows(record),
        }
    }

    fn unnamed_matrix(&self) -> bool {
        self.dataset.is_none() && !self.numbered_rows.is_empty()
    }

    pub(crate) fn write_to(&self, answer: &mut Value) {
        answer["unnamed_matrix"] = json!(self.unnamed_matrix());
        answer[ROW_IDENTITY] = json!(self);
    }

    /// Whether the rows are in this dataset.
    pub(crate) fn is_of(&self, dataset: Option<&Value>) -> bool {
        self.dataset.is_some() && self.dataset.as_ref() == dataset
    }
}

/// Predictions of one model. Every column has one entry per row.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConformalRows {
    /// What the user has to know about the rows that the model read.
    #[serde(skip)]
    pub warnings: Vec<String>,
    /// The member of this name in the answer of Core that has the predictions.
    pub row_identity: RowIdentity,
    /// Measured sample. Repeated scans of one sample repeat its name.
    pub sample_ids: Vec<String>,
    /// Labels supplied by the host. A counted table displays column numbers.
    pub prediction_names: Vec<String>,
    pub counted_predictions: bool,
    pub truth_names: Vec<String>,
    pub counted_truth: bool,
    /// One number per target, or one probability per class.
    pub predictions: Vec<Vec<f64>>,
    /// One number per target, or the observed class.
    pub truth: Option<Vec<Vec<Value>>>,
    /// Sample from which the row was made, when it has another name.
    pub origin_ids: Option<Vec<String>>,
    pub augmented: Option<Vec<bool>>,
    /// The unit that [`ConformalOptions::unit`] names. It holds whole samples.
    pub unit_ids: Option<Vec<String>>,
    /// Columns that [`ConformalOptions::group_by`] can name.
    pub groups: BTreeMap<String, Vec<Value>>,
}

impl ConformalRows {
    pub(crate) fn names(&self) -> impl Iterator<Item = &String> + Clone {
        let origins = self.origin_ids.iter().flatten();
        self.sample_ids.iter().chain(origins)
    }
}

fn usual_coverages() -> Vec<f64> {
    vec![0.9]
}

fn usual_targets() -> ConformalMultiTargetPolicy {
    ConformalMultiTargetPolicy::Marginal
}

fn usual_small_sample() -> ConformalSmallSamplePolicy {
    ConformalSmallSamplePolicy::Error
}

/// The options that a request leaves out have the values of the functions of Python.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConformalOptions {
    #[serde(default = "usual_coverages")]
    pub coverages: Vec<f64>,
    #[serde(default = "usual_targets")]
    pub multi_target_policy: ConformalMultiTargetPolicy,
    #[serde(default = "usual_small_sample")]
    pub small_sample_policy: ConformalSmallSamplePolicy,
    /// Name of the independent unit, for example `plot`. The sample by default.
    pub unit: Option<String>,
    /// The unit is the sample of each scan. Rows without `unit_ids` are then named by their
    /// samples.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unit_is_sample: bool,
    /// Each group has its own radius, from its own units.
    #[serde(default)]
    pub group_by: Vec<String>,
    /// Class of each probability column. Empty for a regression.
    #[serde(default)]
    pub classes: Vec<Value>,
    /// Samples and origins that fitted or selected the model. The calibration keeps no copy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_ids: Option<BTreeSet<String>>,
    /// Units of these samples, for a named unit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_unit_ids: Option<BTreeSet<String>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictionCalibration {
    pub schema: String,
    pub options: ConformalOptions,
    /// Regression targets in the order of the calibrators.
    pub target_names: Vec<String>,
    /// The probabilities of the calibration had the names of the classes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub named_classes: bool,
    /// Number of targets or of classes.
    pub width: usize,
    /// One map per target, or a single one for `joint_max` and for classes. Its keys are the
    /// `group_by` values as a JSON list, `[]` without groups.
    pub calibrators: Vec<BTreeMap<String, CalibrationScores>>,
    /// The samples in the order of the rows, each one once. The calibration in the file of a model
    /// names no sample and no unit, and has the radii without the score of each unit.
    pub sample_ids: Vec<String>,
    pub unit_ids: BTreeSet<String>,
    /// Those of `sample_ids` that nobody gave: they name rows of `dataset` alone.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub numbered_rows: BTreeSet<String>,
    /// The dataset of `numbered_rows`, see [`RowIdentity`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<Value>,
    /// `active`, or `invalidated` when calibration samples trained the model.
    pub guarantee: String,
    pub training_overlap: String,
    pub warnings: Vec<String>,
    /// Identity of each model of the `.n4a` that holds this calibration.
    pub models: BTreeMap<String, String>,
    /// SHA-256 of the other fields.
    pub fingerprint: String,
}

struct Identities<'a> {
    samples: &'a [String],
    units: &'a [String],
    groups: Vec<String>,
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// Number of different names, and the first ones.
fn named<'a>(names: impl Iterator<Item = &'a String>) -> (usize, String) {
    let names = names.map(String::as_str).collect::<BTreeSet<_>>();
    let shown = names.iter().take(5).copied().collect::<Vec<_>>();
    let end = if names.len() > 5 { ", ..." } else { "" };
    (names.len(), shown.join(", ") + end)
}

/// Name of a group or a class: `1`, `1.0` and `"1"` are one name in every language.
pub(crate) fn label(value: &Value) -> Result<String, String> {
    match (value, value.as_f64()) {
        (Value::String(name), _) if !name.trim().is_empty() => Ok(name.clone()),
        (_, Some(x)) if x.fract() == 0.0 && x.abs() < 9e15 => Ok((x as i64).to_string()),
        (Value::Bool(_) | Value::Number(_), _) => Ok(value.to_string()),
        _ => Err(format!("{value} cannot name a group or a class")),
    }
}

/// With a space around it, a calibration sample would pass as a new one.
fn check_spaces(name: &str) -> Result<(), String> {
    match name.trim() == name {
        true => Ok(()),
        false => Err(format!(
            "the name {name:?} has spaces around it: remove them, as `{}` is another name",
            name.trim()
        )),
    }
}

fn check_width<T>(matrix: &[Vec<T>], width: usize, what: &str) -> Result<(), String> {
    match matrix.iter().position(|row| row.len() != width) {
        Some(row) => Err(format!("row {row} of {what} needs {width} values")),
        None => Ok(()),
    }
}

/// A single observed class and several named probability columns can supply
/// the class list when the caller has none.
pub(crate) fn infer_classes(classes: &mut Vec<Value>, names: &[String], targets: usize) {
    if classes.is_empty() && targets == 1 && names.len() > 1 {
        classes.extend(names.iter().cloned().map(Value::String));
    }
}

/// Column of each class in a table of probabilities. Without headings, `classes` gives the order,
/// with a warning when they were read from the headings of the first table (`from_headings`).
pub(crate) fn probability_columns(
    classes: &[Value],
    names: &[String],
    counted: bool,
    from_headings: bool,
    warnings: &mut Vec<String>,
) -> Result<Vec<usize>, String> {
    let labels = classes.iter().map(label).collect::<Result<Vec<_>, _>>()?;
    let width = labels.len();
    check_target_names(&labels, width)?;
    check_target_names(names, width)?;
    if names.is_empty() && !counted {
        if from_headings {
            let classes = labels.join(", ");
            warnings.push(format!("the calibration has a probability for {classes} and the new probabilities have no names: columns are read in this order"));
        }
        return Ok((0..width).collect());
    }
    target_columns(&labels, width, names, width, counted, warnings)
        .map_err(|_| format!("the probability columns {names:?} must name the classes {labels:?}"))
}

fn select(matrix: &[Vec<f64>], columns: &[usize]) -> Vec<Vec<f64>> {
    let row = |row: &Vec<f64>| columns.iter().map(|column| row[*column]).collect();
    matrix.iter().map(row).collect()
}

impl Identities<'_> {
    /// Units that have rows in several groups.
    fn shared_units(&self) -> (usize, String) {
        let mut first = BTreeMap::new();
        let rows = self.units.iter().zip(&self.groups);
        named(
            rows.filter(|(unit, group)| *first.entry(*unit).or_insert(*group) != *group)
                .map(|(unit, _)| unit),
        )
    }

    /// Units of each group, and those whose rows are all covered there.
    fn coverage(&self, covered: &[bool]) -> Result<BTreeMap<&str, (usize, usize)>, String> {
        let mut rows = BTreeMap::<&str, (Vec<bool>, Vec<String>)>::new();
        for ((group, unit), covered) in self.groups.iter().zip(self.units).zip(covered) {
            let (seen, units) = rows.entry(group).or_default();
            seen.push(*covered);
            units.push(unit.clone());
        }
        let count = |(group, (covered, units)): (_, (Vec<bool>, Vec<String>))| {
            Ok((
                group,
                aligned::covered_units(&covered, &units).map_err(text)?,
            ))
        };
        rows.into_iter().map(count).collect()
    }
}

impl ConformalOptions {
    fn identities<'a>(&self, rows: &'a ConformalRows) -> Result<Identities<'a>, String> {
        let count = rows.sample_ids.len();
        let samples = rows.origin_ids.as_ref().unwrap_or(&rows.sample_ids);
        let units = match (&self.unit, &rows.unit_ids) {
            (None, None) => samples,
            (Some(_), Some(units)) => units,
            (Some(_), None) if self.unit_is_sample => samples,
            (None, _) => return Err("unit_ids needs the name of the unit in `unit`".into()),
            (Some(unit), _) => return Err(format!("unit_ids must give the {unit} of each row")),
        };
        let mut names = rows.names().chain(units);
        names.try_for_each(|name| check_spaces(name))?;
        let truth = rows.truth.as_ref().map_or(count, Vec::len);
        let augmented = rows.augmented.as_ref().map_or(count, Vec::len);
        let lengths = [rows.predictions.len(), samples.len(), units.len()];
        if [truth, augmented] != [count; 2] || lengths != [count; 3] {
            return Err(format!("each column needs {count} rows, like sample_ids"));
        }
        let augmented = rows.augmented.iter().flatten().zip(&rows.sample_ids);
        let copies = augmented.filter(|(copy, _)| **copy).map(|(_, name)| name);
        let (copies, names) = (copies.clone().count(), named(copies).1);
        if copies > 0 {
            let refusal = "rows are augmented copies, not measured samples";
            return Err(format!("{copies} of {count} {refusal}: {names}"));
        }
        let mut unit_of = BTreeMap::new();
        for (sample, unit) in samples.iter().zip(units) {
            if *unit_of.entry(sample).or_insert(unit) != unit {
                return Err(format!("sample {sample} is in two units"));
            }
        }
        let mut groups = vec![Vec::new(); count];
        for name in &self.group_by {
            let column = rows.groups.get(name).filter(|column| column.len() == count);
            let column =
                column.ok_or_else(|| format!("groups must give the {name} of each row"))?;
            for (group, value) in groups.iter_mut().zip(column) {
                let name = label(value)?;
                check_spaces(&name)?;
                group.push(name);
            }
        }
        let groups = groups.iter().map(|group| json!(group).to_string());
        Ok(Identities {
            samples,
            units,
            groups: groups.collect(),
        })
    }

    /// Columns that each calibrator reads: one target, or all of them together.
    fn columns(&self, width: usize) -> Vec<Vec<usize>> {
        let joint = self.multi_target_policy == ConformalMultiTargetPolicy::JointMax;
        match joint || !self.classes.is_empty() {
            true => vec![(0..width).collect()],
            false => (0..width).map(|target| vec![target]).collect(),
        }
    }

    /// The places in the original predictions, in calibration order.
    fn prediction_order(
        &self,
        rows: &ConformalRows,
        targets: &[String],
        named_classes: bool,
        width: usize,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<usize>, String> {
        check_width(&rows.predictions, width, "predictions")?;
        let names = &rows.prediction_names;
        if !self.classes.is_empty() {
            let counted = rows.counted_predictions;
            return probability_columns(&self.classes, names, counted, named_classes, warnings);
        }
        check_target_names(names, width)?;
        check_target_names(&rows.truth_names, width)?;
        target_columns(
            targets,
            width,
            names,
            width,
            rows.counted_predictions,
            warnings,
        )
    }

    /// Measured values in calibration order, or the column of each observed class.
    fn truth(
        &self,
        rows: &ConformalRows,
        targets: &[String],
        order: &[usize],
        warnings: &mut Vec<String>,
    ) -> Result<Option<Vec<Vec<f64>>>, String> {
        let Some(truth) = &rows.truth else {
            return Ok(None);
        };
        let classes = self
            .classes
            .iter()
            .map(label)
            .collect::<Result<Vec<_>, _>>()?;
        let width = if classes.is_empty() { order.len() } else { 1 };
        check_width(truth, width, "truth")?;
        let columns = if classes.is_empty() {
            // The measurements stand beside the predictions: they have their names or their order.
            let beside = &rows.prediction_names;
            let wanted = if beside.is_empty() { targets } else { beside };
            let (names, counted) = (&rows.truth_names, rows.counted_truth);
            let columns = target_columns(wanted, width, names, width, counted, warnings)?;
            // Without names on both sides, numbers shown by the measurements alone pair them.
            let own = beside.is_empty() && (counted || !names.is_empty());
            match own {
                true => columns,
                false => order.iter().map(|&i| columns[i]).collect(),
            }
        } else {
            vec![0]
        };
        let number = |row: usize, value: &Value| {
            if classes.is_empty() {
                let refusal = || format!("truth of row {row} is not a number: {value}");
                return nirs4all_io_core::training_record::measured_value(value)
                    .ok_or_else(refusal);
            }
            let name = label(value)?;
            let found = classes.iter().position(|class| *class == name);
            let refusal = || format!("truth of row {row}: the model has no class {name}");
            Ok(found.ok_or_else(refusal)? as f64)
        };
        let row = |(row, cells): (usize, &Vec<Value>)| {
            columns.iter().map(|&i| number(row, &cells[i])).collect()
        };
        truth
            .iter()
            .enumerate()
            .map(row)
            .collect::<Result<_, _>>()
            .map(Some)
    }
}

/// Calibrate the intervals or the class sets of a model on rows that it never saw.
///
/// One unit gives one score, the largest of its rows. A coverage of 0.9 then promises that
/// for 90 % of the new units, every row is covered. With groups, the promise holds in each
/// group (Vovk, Gammerman and Shafer 2005, Mondrian conformal prediction): among the new
/// units with rows in a group, 90 % have all of their rows of this group covered. A unit in
/// two groups has a score in each, and no promise joins its two groups. Rows that trained
/// the model are accepted, with a warning and an `invalidated` guarantee.
pub fn calibrate_predictions(
    rows: &ConformalRows,
    options: &ConformalOptions,
) -> Result<PredictionCalibration, String> {
    let (made, told) = calibrated(rows, options)?;
    made.signed(told)
}

/// The calibration, and the other warnings for the user: they can name samples.
fn calibrated(
    rows: &ConformalRows,
    options: &ConformalOptions,
) -> Result<(PredictionCalibration, Vec<String>), String> {
    let mut options = options.clone();
    if options.group_by.is_empty() {
        options.group_by.extend(rows.groups.keys().cloned());
    }
    let ids = options.identities(rows)?;
    options.coverages.sort_by(f64::total_cmp);
    options.coverages.dedup();
    let clean = |names: BTreeSet<String>| names.iter().map(|name| name.trim().into()).collect();
    let training: Option<BTreeSet<String>> = options.training_ids.take().map(clean);
    let training_units: Option<BTreeSet<String>> = options.training_unit_ids.take().map(clean);
    let (levels, groups) = (&options.coverages, Some(ids.groups.as_slice()));
    let observed = rows.truth.as_ref().and_then(|truth| truth.first());
    infer_classes(
        &mut options.classes,
        &rows.prediction_names,
        observed.map_or(0, Vec::len),
    );
    let target_names = if !options.classes.is_empty() {
        vec![]
    } else if rows.prediction_names.is_empty() {
        rows.truth_names.clone()
    } else {
        rows.prediction_names.clone()
    };
    let width = if options.classes.is_empty() {
        rows.predictions.first().map_or(0, Vec::len)
    } else {
        options.classes.len()
    };
    let mut notices = rows.warnings.clone();
    let order = options.prediction_order(rows, &target_names, false, width, &mut notices)?;
    let truth = options
        .truth(rows, &target_names, &order, &mut notices)?
        .ok_or("a calibration needs the measured truth")?;
    let mut calibrators = Vec::new();
    for columns in options.columns(width) {
        let part = if options.classes.is_empty() {
            let truth = select(&truth, &columns);
            let places = columns.iter().map(|&i| order[i]).collect::<Vec<_>>();
            let points = select(&rows.predictions, &places);
            let joint = ConformalMultiTargetPolicy::JointMax;
            aligned::calibrate_units(&truth, &points, levels, joint, groups, ids.units)
        } else {
            let scores = aligned::class_scores(&select(&rows.predictions, &order)).map_err(text)?;
            let scores = scores.iter().zip(&truth);
            let scores = scores.map(|(row, class)| row[class[0] as usize]);
            let scores = scores.collect::<Vec<_>>();
            aligned::calibrate_scores(&scores, levels, groups, Some(ids.units))
        };
        calibrators.push(part.map_err(text)?.groups);
    }
    let mut warnings = Vec::new();
    for (group, part) in calibrators.first().ok_or("there is no prediction")? {
        let rows = match options.group_by.is_empty() {
            true => "the calibration".into(),
            false => format!("group {group}"),
        };
        for (coverage, radius) in levels.iter().zip(&part.radii) {
            if *radius == ConformalRadius::Unbounded {
                let needed = minimum_conformal_sample_count(*coverage).map_err(text)?;
                let units = part.scores.len();
                warnings.push(format!("{rows} has {units} independent units, coverage {coverage} needs {needed}: its intervals are infinite"));
            }
        }
    }
    if options.small_sample_policy == ConformalSmallSamplePolicy::Error && !warnings.is_empty() {
        return Err(warnings.join("; "));
    }
    let (shared, names) = ids.shared_units();
    if shared > 0 {
        warnings.push(format!("{shared} units have rows in several groups. The coverage is promised in each group alone, not for all the rows of such a unit together"));
        notices.push(format!("the units with rows in several groups are {names}"));
    }
    // Without a named unit, `training_unit_ids` names nothing that these rows hold.
    let training_units = training_units.filter(|_| options.unit.is_some());
    let other_unit = options.unit.is_some() && !options.unit_is_sample;
    let checked = training.is_some() && (!other_unit || training_units.is_some());
    let (training, training_units) = (
        training.unwrap_or_default(),
        training_units.unwrap_or_default(),
    );
    let known = (0..ids.samples.len()).filter(|row| {
        training.contains(&rows.sample_ids[*row])
            || training.contains(&ids.samples[*row])
            || training_units.contains(&ids.units[*row])
    });
    let (known, names) = named(known.map(|row| &ids.samples[row]));
    let mut listed = BTreeSet::new();
    let sample_ids = ids.samples.iter().filter(|name| listed.insert(*name));
    let sample_ids = sample_ids.cloned().collect::<Vec<_>>();
    let (guarantee, training_overlap) = if known > 0 {
        let count = sample_ids.len();
        let overlap = format!(
            "{known} of {count} calibration samples were used to train or select this model"
        );
        notices.push(format!(
            "the calibration samples that the model knows already are {names}"
        ));
        warnings.push(format!("{overlap}. Its errors on them are too small: the intervals can cover far fewer new samples than requested, and the guarantee is invalidated"));
        ("invalidated", overlap)
    } else if checked {
        ("active", "none".into())
    } else {
        warnings.push("nobody could check whether the calibration samples trained this model. If they did, the intervals can cover far fewer new samples than requested. To check it, give `training_ids`, the names of the samples that trained the model, or the folder of its run in place of its file".into());
        ("active", "not checked".into())
    };
    let identity = &rows.row_identity;
    let numbered = sample_ids
        .iter()
        .filter(|name| identity.numbered_rows.contains(*name));
    let numbered = numbered.cloned().collect::<BTreeSet<_>>();
    let made = PredictionCalibration {
        schema: PREDICTION_CALIBRATION_SCHEMA.into(),
        named_classes: !options.classes.is_empty() && !rows.prediction_names.is_empty(),
        options,
        target_names,
        width,
        calibrators,
        sample_ids,
        dataset: identity.dataset.clone().filter(|_| !numbered.is_empty()),
        numbered_rows: numbered,
        unit_ids: ids.units.iter().cloned().collect(),
        guarantee: guarantee.into(),
        training_overlap,
        warnings,
        models: BTreeMap::new(),
        fingerprint: String::new(),
    };
    Ok((made, notices))
}

/// Identity of each model of a file: a calibration belongs to these models only.
pub(crate) fn model_identities(manifest: &N4aManifest) -> BTreeMap<String, String> {
    let models = manifest.artifacts.iter();
    let models = models.filter(|a| matches!(a.kind, ArtifactKind::Model | ArtifactKind::FullRefit));
    models
        .map(|a| (a.id.clone(), a.identity.fingerprint.clone()))
        .collect()
}

/// Calibrate the model of a `.n4a` from its predictions. The manifest and the member
/// [`CALIBRATION_MEMBER`] are those of a copy of the file that holds both. The file names no
/// calibration sample: the calibration that the caller gets does.
pub(crate) fn calibrate_container<C: N4aMemberBytes>(
    file: &C,
    rows: &ConformalRows,
    options: &ConformalOptions,
) -> Result<(PredictionCalibration, N4aManifest, Vec<u8>), String> {
    let mut manifest = file.metadata().manifest().clone();
    let (mut made, told) = calibrated(rows, options)?;
    made.models = model_identities(&manifest);
    if made.models.is_empty() {
        return Err("the file holds no model to calibrate".into());
    }
    let stored = made.clone().without_samples().signed(Vec::new())?;
    let calibration = made.signed(told)?;
    let bytes = serde_json::to_vec(&stored).map_err(text)?;
    let sha256 = crate::archive_codec::sha256(&bytes);
    let schema = PREDICTION_CALIBRATION_SCHEMA;
    let paths = vec![CALIBRATION_MEMBER.into()];
    let artifact = attachment(CALIBRATION_ARTIFACT, schema, paths, &sha256);
    // Another calibration of the same model takes the place of the one of the file.
    let artifacts = &mut manifest.artifacts;
    artifacts.retain(|other| other.id != CALIBRATION_ARTIFACT);
    artifacts.push(artifact);
    let members = &mut manifest.members;
    members.retain(|member| member.path != CALIBRATION_MEMBER);
    members.push(N4aMember {
        path: CALIBRATION_MEMBER.into(),
        byte_length: bytes.len() as u64,
        sha256,
    });
    Ok((calibration, manifest, bytes))
}

impl PredictionCalibration {
    /// This calibration with the warnings `told` beside its own, and its fingerprint.
    fn signed(mut self, told: Vec<String>) -> Result<Self, String> {
        self.warnings.extend(told);
        self.fingerprint = self.digest()?;
        Ok(self)
    }

    /// What predicts the intervals of new rows, without a name or an error of a calibration
    /// sample. The groups stay, because each one has its own radii.
    fn without_samples(mut self) -> Self {
        self.sample_ids.clear();
        self.unit_ids.clear();
        self.numbered_rows.clear();
        self.dataset = None;
        let parts = self.calibrators.iter_mut();
        for part in parts.flat_map(BTreeMap::values_mut) {
            part.scores.clear();
        }
        self
    }

    fn digest(&self) -> Result<String, String> {
        let mut own = self.clone();
        own.fingerprint.clear();
        let bytes = serde_json::to_vec(&own).map_err(text)?;
        Ok(crate::archive_codec::sha256(&bytes))
    }

    /// Read the calibration of a `.n4a`, for the models that it was made with.
    pub(crate) fn of_file<C: N4aMemberBytes>(file: &C) -> Result<Self, String> {
        let bytes = file
            .member_bytes(CALIBRATION_MEMBER)
            .map_err(|e| format!("the file has no readable calibration of predictions: {e}"))?;
        let read = Self::from_value(serde_json::from_slice(&bytes).map_err(text)?)?;
        if read.models != model_identities(file.metadata().manifest()) {
            return Err("the models of the file changed after their calibration".into());
        }
        Ok(read)
    }

    /// The calibration of an answer, or the one in the `.n4a` file that a text names.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(value: Value) -> Result<Self, String> {
        let Some(path) = value.as_str() else {
            return Self::from_value(value);
        };
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        crate::conformal::load_n4a_calibration(std::path::Path::new(path), budget).map_err(text)
    }

    /// Read a calibration that this version wrote.
    pub fn from_value(value: Value) -> Result<Self, String> {
        let read: Self = serde_json::from_value(value).map_err(text)?;
        let levels = read.options.coverages.len();
        let parts = || read.calibrators.iter().flatten();
        if read.schema != PREDICTION_CALIBRATION_SCHEMA
            || read.calibrators.len() != read.options.columns(read.width).len()
            || parts().any(|(_, part)| part.radii.len() != levels)
        {
            return Err("this is not a complete conformal calibration".into());
        }
        if read.fingerprint != read.digest()? {
            return Err(
                "this conformal calibration was changed after it was made: calibrate again".into(),
            );
        }
        Ok(read)
    }

    /// Intervals or class sets of new rows, and their observed coverage when they hold `truth`.
    ///
    /// Rows of a calibration unit or of a group without calibration are refused. The calibration
    /// of a file names no unit, so it says that nobody checked the rows that it scores.
    pub fn apply(&self, rows: &ConformalRows) -> Result<Value, String> {
        self.evaluate(rows, View::Cells)
    }

    pub(crate) fn evaluate(&self, rows: &ConformalRows, view: View) -> Result<Value, String> {
        let options = &self.options;
        if view != View::Cells && !options.classes.is_empty() {
            return Err("this calibration gives sets of classes: use apply_calibration".into());
        }
        if view == View::Metrics && rows.truth.is_none() {
            return Err("conformal_metrics needs the measured truth".into());
        }
        let ids = options.identities(rows)?;
        let mut warnings = rows.warnings.clone();
        let (targets, classes) = (&self.target_names, self.named_classes);
        let order = options.prediction_order(rows, targets, classes, self.width, &mut warnings)?;
        let truth = options.truth(rows, &self.target_names, &order, &mut warnings)?;
        let probabilities =
            (!options.classes.is_empty()).then(|| select(&rows.predictions, &order));
        let points = probabilities.as_ref().unwrap_or(&rows.predictions);
        let here = rows.row_identity.is_of(self.dataset.as_ref());
        let numbers = [&self.numbered_rows, &rows.row_identity.numbered_rows];
        let same = |id: &&String| here || !numbers.iter().any(|names| names.contains(*id));
        let samples = ids.samples.iter().filter(same);
        let known = self.sample_ids.iter().collect::<BTreeSet<_>>();
        let samples = samples.filter(|id| known.contains(id));
        let units = ids.units.iter();
        let units = units.filter(|id| rows.unit_ids.is_some() || same(id));
        let units = units.filter(|id| self.unit_ids.contains(*id));
        let (seen, names) = named(samples.chain(units));
        if seen > 0 {
            return Err(format!(
                "{seen} samples or units were used to calibrate: {names}"
            ));
        }
        // A new sample seldom has a measured value, and a calibration sample always has one.
        if self.sample_ids.is_empty() && truth.is_some() {
            warnings.push("the file of the model does not name its calibration samples, so nobody could check whether these rows are among them. If they are, their coverage says nothing of new samples".into());
        }
        let mut results = Vec::new();
        for (part, columns) in self.calibrators.iter().zip(options.columns(self.width)) {
            for (index, coverage) in options.coverages.iter().enumerate() {
                let radii = part
                    .iter()
                    .map(|(key, part)| (key.clone(), part.radii[index]));
                let radii = radii.collect::<BTreeMap<_, _>>();
                let groups = Some((ids.groups.as_slice(), &radii));
                let shared = ConformalRadius::Unbounded;
                let mut result = json!({"coverage": coverage});
                let covered = if options.classes.is_empty() {
                    let places = columns.iter().map(|&i| order[i]).collect::<Vec<_>>();
                    result["columns"] = json!(places);
                    let points = select(points, &places);
                    let interval = aligned::apply(&points, *coverage, shared, groups);
                    let interval = interval.map_err(text)?;
                    if view == View::Intervals {
                        // JSON has no infinities. Keep the signs for the host's numeric type.
                        for (at, target) in places.iter().enumerate() {
                            let mut lower = Vec::new();
                            let mut upper = Vec::new();
                            for row in &interval.cells {
                                let (lo, hi) = row[at].endpoints();
                                lower.push(
                                    lo.filter(|v| v.is_finite())
                                        .map_or_else(|| json!("-Infinity"), Value::from),
                                );
                                upper.push(
                                    hi.filter(|v| v.is_finite())
                                        .map_or_else(|| json!("Infinity"), Value::from),
                                );
                            }
                            results.push(json!({"coverage": coverage, "target": target, "lower": lower, "upper": upper}));
                        }
                        continue;
                    }
                    if view == View::Cells {
                        result["cells"] = json!(interval.cells);
                    }
                    let truth = truth.as_ref().map(|truth| select(truth, &columns));
                    if let Some(truth) = &truth {
                        let metrics = aligned::evaluate(truth, &interval).map_err(text)?;
                        result["row_metrics"] = json!(metrics);
                    }
                    truth.map(|truth| aligned::covered_rows(&truth, &interval))
                } else {
                    result["columns"] = json!(columns);
                    let sets = aligned::class_sets(points, shared, groups).map_err(text)?;
                    result["sets"] = json!(sets);
                    let rows = truth.as_ref().map(|truth| sets.iter().zip(truth));
                    rows.map(|rows| rows.map(|(set, class)| set[class[0] as usize]).collect())
                };
                if let Some(covered) = covered {
                    let count = |(covered, units): (usize, usize)| {
                        json!({"n_covered_units": covered, "n_units": units,
                            "unit_coverage": covered as f64 / units as f64})
                    };
                    let groups = ids.coverage(&covered)?;
                    // A unit in two groups counts once in each, like in the calibration.
                    let all = groups.values();
                    let all = all.fold((0, 0), |sum, group| (sum.0 + group.0, sum.1 + group.1));
                    for (name, value) in count(all).as_object().into_iter().flatten() {
                        result[name] = value.clone();
                    }
                    if !options.group_by.is_empty() {
                        let groups = groups
                            .into_iter()
                            .map(|(group, units)| (group, count(units)));
                        result["groups"] = json!(groups.collect::<BTreeMap<_, _>>());
                    }
                }
                results.push(result);
            }
        }
        if view == View::Metrics {
            return Ok(json!({"results": results, "warnings": warnings}));
        }
        if view == View::Intervals {
            // Keep the exact calibration even if the file is replaced before scoring.
            return Ok(
                json!({"sample_ids": rows.sample_ids, "intervals": results, "warnings": warnings,
                "calibration_json": serde_json::to_string(self).map_err(text)?,
                "calibration_columns": {"unit_ids": rows.unit_ids, "groups": rows.groups},
                "conformal_guarantee_status": {"status": self.guarantee, "coverages": options.coverages,
                    "training_overlap": self.training_overlap}}),
            );
        }
        let schema = "nirs4all.conformal.prediction.v1";
        Ok(
            json!({"schema": schema, "sample_ids": rows.sample_ids, "classes": options.classes,
            "predictions": points, "warnings": warnings, "results": results, "guarantee": self.guarantee,
            "training_overlap": self.training_overlap}),
        )
    }
}

#[derive(Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum View {
    #[default]
    Cells,
    Intervals,
    Metrics,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationColumns {
    unit_ids: Option<Vec<String>>,
    groups: BTreeMap<String, Vec<Value>>,
}

/// One JSON request for every language: `options` calibrate the `rows`, or a `calibration`
/// is applied to them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConformalRequest {
    pub(crate) rows: ConformalRows,
    #[serde(default)]
    view: View,
    calibration_columns: Option<CalibrationColumns>,
    /// Names the user gives when asking for intervals, after the prediction.
    pub(crate) given_ids: Option<Vec<String>>,
    pub(crate) options: Option<ConformalOptions>,
    pub(crate) calibration: Option<Value>,
}

impl ConformalRequest {
    pub(crate) fn apply(mut self, calibration: PredictionCalibration) -> Result<Value, String> {
        let rows = &mut self.rows;
        if let Some(names) = self.given_ids {
            // Only a matrix without names can be named later, even with its own numbers.
            let identity = &mut rows.row_identity;
            if rows.sample_ids.is_empty() || identity.unnamed_matrix() {
                identity.numbered_rows.clear();
                rows.sample_ids = names;
            } else if names != rows.sample_ids {
                return Err(
                    "sample_ids must match the names of the predictions, in their order".into(),
                );
            }
        }
        if rows.sample_ids.is_empty() && !rows.predictions.is_empty() {
            return Err("predict_calibrated needs sample_ids: give `sample_ids`, the names of the new samples".into());
        }
        if let Some(saved) = self.calibration_columns {
            rows.unit_ids = rows.unit_ids.take().or(saved.unit_ids);
            if rows.groups.is_empty() {
                rows.groups = saved.groups;
            }
        }
        let mut answer = calibration.evaluate(rows, self.view)?;
        rows.row_identity.write_to(&mut answer);
        Ok(answer)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn conformal_request(request: &str) -> Result<Value, String> {
    serde_json::from_str::<ConformalRequest>(request)
        .map_err(text)?
        .answer()
}

/// Apply a stored calibration to the supplied predictions.
#[cfg(not(target_arch = "wasm32"))]
pub fn apply_calibration(
    calibration: &PredictionCalibration,
    rows: &ConformalRows,
) -> Result<Value, String> {
    calibration.apply(rows)
}

impl ConformalRequest {
    pub(crate) fn read(command: &str, request: &str) -> Result<Self, String> {
        let asked: Self = serde_json::from_str(request).map_err(text)?;
        if asked.options.is_some() != (command == "calibrate_predictions") {
            return Err(
                "give options to calibrate_predictions and a calibration to apply_calibration"
                    .into(),
            );
        }
        Ok(asked)
    }

    pub(crate) fn answer(mut self) -> Result<Value, String> {
        match (self.options.take(), self.calibration.take()) {
            (Some(options), None) => Ok(json!(calibrate_predictions(&self.rows, &options)?)),
            (None, Some(stored)) => self.apply(PredictionCalibration::from_value(stored)?),
            _ => Err("give either options or a calibration".into()),
        }
    }
}

#[test]
fn named_calibration_columns() {
    let rows = json!({"sample_ids":["a","b","c"], "predictions":[[1.,101.],[2.,102.],[3.,103.]],
        "prediction_names":["ash","oil"], "truth_names":["oil","ash"], "truth":[[111.,2.],[112.,3.],[113.,4.]]});
    let options = json!({"coverages":[0.75],"training_ids":[]});
    let cal = conformal_request(&json!({"rows":rows,"options":options}).to_string()).unwrap();
    assert_eq!(cal["target_names"], json!(["ash", "oil"]));
    let query = json!({"sample_ids":["d"], "predictions":[[104.,4.]], "prediction_names":["oil","ash"],
        "truth":[[5.,114.]], "truth_names":["ash","oil"]});
    let answer = conformal_request(&json!({"rows":query,"calibration":cal}).to_string()).unwrap();
    for result in answer["results"].as_array().unwrap() {
        assert_eq!(result["unit_coverage"], 1.);
    }
    // Measurements without names are in the order of the predictions beside them.
    let mut bare = query.clone();
    bare["truth"] = json!([[114., 5.]]);
    bare.as_object_mut().unwrap().remove("truth_names");
    let told = conformal_request(&json!({"rows":bare,"calibration":cal}).to_string()).unwrap();
    assert_eq!(told["results"], answer["results"]);
    assert!(told["warnings"][0]
        .as_str()
        .unwrap()
        .contains("oil, ash and the new targets have no names"));
    let probabilities = json!({"sample_ids":["a","b","c"],"truth":[["a"],["b"],["a"]],
        "prediction_names":["b","a"],"predictions":[[0.,1.],[1.,0.],[0.,1.]]});
    let fit = |classes: Value| {
        conformal_request(
            &json!({"rows":probabilities,
        "options":{"classes":classes,"coverages":[0.75],"training_ids":[]}})
            .to_string(),
        )
    };
    let inferred = fit(json!([])).unwrap();
    assert_eq!(inferred["options"]["classes"], json!(["b", "a"]));
    let explicit = fit(json!(["a", "b"])).unwrap();
    assert_eq!(explicit["calibrators"], inferred["calibrators"]);
    assert!(fit(json!(["a", "c"])).is_err());
    let query = json!({"sample_ids":["d"], "predictions":[[0.,1.]], "prediction_names":["b","a"], "truth":[["a"]]});
    let answer =
        conformal_request(&json!({"rows":query,"calibration":explicit}).to_string()).unwrap();
    assert_eq!(answer["predictions"], json!([[1., 0.]]));
    assert_eq!(answer["results"][0]["sets"], json!([[true, false]]));
    // Named classes in the calibration, and probabilities that say nothing: one warning.
    let query = json!({"sample_ids":["d"], "predictions":[[0.,1.]]});
    let apply = |cal: &Value| {
        conformal_request(&json!({"rows":query,"calibration":cal}).to_string()).unwrap()
    };
    let told = apply(&inferred)["warnings"].to_string();
    assert!(
        told.contains("a probability for b, a and the new probabilities have no names"),
        "{told}"
    );
    let numbers = json!({"rows":{"sample_ids":["a","b","c"],"truth":[["a"],["b"],["a"]],"predictions":[[1.,0.],[0.,1.],[1.,0.]]},
        "options":{"classes":["a","b"],"coverages":[0.75],"training_ids":[]}});
    let numbers = conformal_request(&numbers.to_string()).unwrap();
    assert_eq!(apply(&numbers)["warnings"], json!([]));
}
