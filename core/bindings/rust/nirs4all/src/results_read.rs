//! Read the result of a recipe run or of a stored experiment: rows by filter, a ranking
//! and the report table. Every binding calls [`read_results`], or keeps a [`ResultsReader`]
//! for several questions.
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{describe_score_metric, MetricObjective};
use dag_ml_results::{AggregationUnits, NativePredictionRow, NativeResultsView, RowReduction};
use nirs4all_io_core::public_dataset::metadata_text;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::pipeline_workflow::dsl_aggregation::alone;
use crate::pipeline_workflow::dsl_cut_target::CUT_POINTS;
use crate::run_result::{shown_name, HELD_OUT, REFIT, TARGET_CLASS_NAMES};
use dag_ml_core::{UNCOMPARED_ROWS, UNPREDICTED_ROWS};

#[path = "results_compare.rs"]
mod results_compare;
use results_compare::{common_metric, Comparison, Summary};
#[path = "results_common_rows.rs"]
mod results_common_rows;
use results_common_rows::{mixed_datasets, needs_arrays, Compared};
#[path = "results_record.rs"]
mod results_record;
use results_record::View;

/// The fields of a row whose size grows with its samples.
const ARRAYS: [&str; 7] = [
    "sample_indices",
    "sample_ids",
    "y_true",
    "y_true_mask",
    "y_pred",
    "y_proba",
    "independent_units",
];
/// A row of a view that is read without arrays.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn without_arrays(mut row: NativePredictionRow) -> serde_json::Result<Value> {
    // Every row lists its samples in the order of the dataset.
    let rows = serde_json::to_vec(&(&row.sample_ids, &row.y_true, &row.y_true_mask))?;
    let named = row.sample_ids.as_ref().is_some_and(|ids| !ids.is_empty());
    row.scored_rows = named.then(|| crate::archive_codec::sha256(&rows));
    let mut row = serde_json::to_value(row)?;
    drop_arrays(&mut row);
    Ok(row)
}

pub(crate) fn drop_arrays(row: &mut Value) {
    let fields = row.as_object_mut().expect("a row is an object");
    fields.retain(|name, _| name != "weights" && !ARRAYS.contains(&name.as_str()));
}

/// Names that a row must have; an absent one accepts every row.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Filters {
    dataset: Option<String>,
    variant_id: Option<String>,
    model_name: Option<String>,
    branch_name: Option<String>,
    partition: Option<String>,
    fold_id: Option<String>,
    refit_context: Option<String>,
    sample_id: Option<String>,
    target_name: Option<String>,
    /// `regression`, `classification`, `binary` or `multiclass`, in any case.
    task_type: Option<String>,
}

impl Filters {
    /// The row that joins the scans of `fold0` is named `fold0_agg`.
    fn of_joined_scans(&mut self) {
        if let Some(fold) = self.fold_id.as_mut().filter(|fold| !fold.ends_with("_agg")) {
            fold.push_str("_agg");
        }
    }

    pub(crate) fn matches(&self, view: &NativeResultsView, row: &NativePredictionRow) -> bool {
        let same = |wanted: &Option<String>, value: &String| {
            wanted.as_ref().is_none_or(|wanted| wanted == value)
        };
        let listed = |wanted: &Option<String>, values: &[String]| {
            wanted.as_ref().is_none_or(|wanted| values.contains(wanted))
        };
        same(&self.dataset, &row.dataset)
            && same(&self.variant_id, &row.variant_id)
            && same(&self.model_name, &row.model_name)
            && (self.branch_name.is_none() || model(view, row)["branch"] == json!(self.branch_name))
            && same(&self.partition, &row.partition)
            && same(&self.fold_id, &row.fold_id)
            && same(&self.refit_context, &row.refit_context)
            && listed(
                &self.sample_id,
                row.sample_ids.as_deref().unwrap_or_default(),
            )
            && listed(&self.target_name, &row.target_names)
            && (self.task_type.as_ref()).is_none_or(|wanted| has_task(view, row, wanted))
    }
}

/// Whether a row is of the task `wanted`. A task with two classes for each target is binary.
fn has_task(view: &NativeResultsView, row: &NativePredictionRow, wanted: &str) -> bool {
    let several = || {
        let names = class_names(view, row);
        let names = names.as_array().map(Vec::as_slice).unwrap_or_default();
        names.len() > 2 && !names[0].is_array()
            || names
                .iter()
                .filter_map(Value::as_array)
                .any(|names| names.len() > 2)
    };
    let classes = row.task_type == "classification";
    match wanted.to_lowercase().as_str() {
        "regression" | "reg" => row.task_type == "regression",
        "classification" | "clf" => classes,
        "binary" | "binary_classification" => classes && !several(),
        "multiclass" | "multiclass_classification" => classes && several(),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum RankScope {
    /// One row for each model: its cross-validation average.
    #[default]
    Cv,
    /// The rows of the single folds.
    Folds,
    /// The refitted models, by the CV score that selected them.
    Refit,
    /// The refitted models of `best`, on their test rows when they have some, whatever score ranks.
    #[serde(skip)]
    Final,
}

#[derive(Deserialize)]
#[serde(tag = "name", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// The rows that the filters accept, with or without their arrays.
    Query {
        #[serde(default)]
        filters: Filters,
        #[serde(default)]
        arrays: bool,
        #[serde(flatten)]
        repetition: Repetition,
    },
    Top(Ranking),
    /// One answer: `final`, the refitted model that cross-validation selected, and `cv`, the
    /// best model in cross-validation. The test scores take no part.
    Best {
        #[serde(default)]
        filters: Filters,
        metric: Option<String>,
        #[serde(default)]
        with_scope: bool,
        #[serde(flatten)]
        repetition: Repetition,
    },
    Unique {
        field: String,
    },
    ByDataset,
    Choices,
    Searches {
        final_of: Option<String>,
    },
    Report {
        #[serde(default)]
        naming: Naming,
    },
    /// The best row of each model name, with the one of its refitted model.
    Models,
    /// One answer for each pair of rows: their scores on the samples that both predict.
    Compare(Comparison),
    /// The mean and the spread of the scores of each branch, or of the rows with one value of
    /// other fields.
    Summary(Summary),
    /// One answer: `warnings`, and in `notices` what Core set because the recipe did not and
    /// what limits the ranking of `best`. A text that several runs give appears once.
    Notes,
    /// One answer: whether each run has predictions, and scores that are numbers.
    Validate,
}

/// The column of the declared repetitions, in a run whose `aggregate` names another one.
pub(crate) const REPETITION: &str = "repetition";

/// One prediction for the rows of each sample, made from the stored predictions.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Repetition {
    /// True uses the repetitions the dataset declares, then the column of the run's
    /// `_agg` rows. A name selects a metadata column.
    #[serde(default)]
    pub by_repetition: Value,
    /// Without it, the method that the run declares in `aggregate`, or the mean.
    pub repetition_method: Option<RowReduction>,
    /// Without it, the choice of the run.
    pub repetition_exclude_outliers: Option<bool>,
}

impl Repetition {
    pub(crate) fn requested(&self) -> Result<Option<&Self>, String> {
        match &self.by_repetition {
            Value::Bool(true) => return Ok(Some(self)),
            Value::String(column) if !column.is_empty() => return Ok(Some(self)),
            Value::Null | Value::Bool(false) | Value::String(_) => {}
            _ => {
                return Err("`by_repetition` must be true, false or a metadata column name".into())
            }
        }
        if self.repetition_method.is_some() || self.repetition_exclude_outliers.is_some() {
            return Err("Set `by_repetition` to true or a column name to use `repetition_method` or `repetition_exclude_outliers`.".into());
        }
        Ok(None)
    }

    fn views(&self, views: &[NativeResultsView]) -> Result<Option<Vec<NativeResultsView>>, String> {
        self.requested()?
            .map(|by| views.iter().map(|view| by.view(view)).collect())
            .transpose()
    }

    /// The rows of a run, then the same rows by sample.
    pub(crate) fn view(&self, view: &NativeResultsView) -> Result<NativeResultsView, String> {
        let mut joined = view.clone();
        joined.predictions.retain(|row| row.aggregation.is_none());
        let units = self.units(view, &joined.predictions)?;
        joined
            .aggregate(&units)
            .map_err(|error| error.to_string())?;
        joined.add_further_scores();
        Ok(joined)
    }

    /// Read the defaults from the run, even when comparing only the scans common to two models.
    fn units(
        &self,
        view: &NativeResultsView,
        rows: &[NativePredictionRow],
    ) -> Result<AggregationUnits, String> {
        let invalid = |reason: &str| format!("`by_repetition`: {reason}");
        let run = &view.manifest["run"];
        let samples = &run["samples"];
        let declared = view
            .predictions
            .iter()
            .find_map(|row| row.aggregation.as_ref());
        let of_run = declared.filter(|_| samples["repetition"].is_null());
        let column = self
            .by_repetition
            .as_str()
            .or(run[REPETITION].as_str())
            .or(of_run.map(|by| by.by.as_str()));
        let (by, cells) = match column {
            Some(column) => (column, &samples["metadata"][column]),
            None => ("repetition", &samples["repetition"]),
        };
        let cells = cells.as_array().ok_or_else(|| {
            let columns = samples["metadata"].as_object().into_iter().flatten();
            let columns = columns.map(|(name, _)| name.as_str()).collect::<Vec<_>>();
            invalid(&format!(
                "the dataset of the run has no `{by}`. Its metadata columns: {}",
                if columns.is_empty() {
                    "none".into()
                } else {
                    columns.join(", ")
                }
            ))
        })?;
        let declared = declared.map(|by| (by.method, by.exclude_outliers));
        // The scans of a class vote, also when the run stored no joined rows.
        let votes =
            run[REPETITION].is_string() && rows.iter().any(|row| row.task_type == "classification");
        let usual = if votes {
            RowReduction::Vote
        } else {
            RowReduction::Mean
        };
        let (method, exclude_outliers) = declared.unwrap_or((usual, false));
        let mut unit_by_sample = BTreeMap::new();
        for row in rows {
            if !row.arrays_present {
                return Err(needs_arrays("`by_repetition`"));
            }
            for (id, at) in row.sample_ids.iter().flatten().zip(&row.sample_indices) {
                let unit = cells.get(*at as usize).and_then(metadata_text);
                let unit = unit.unwrap_or_else(|| match column {
                    Some(_) => alone(id, by),
                    None => id.clone(),
                });
                unit_by_sample.insert(id.clone(), unit);
            }
        }
        Ok(AggregationUnits {
            by: by.into(),
            unit_by_sample,
            method: self.repetition_method.unwrap_or(method),
            exclude_outliers: self.repetition_exclude_outliers.unwrap_or(exclude_outliers),
        })
    }
}

/// The words of the report table.
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Naming {
    /// RMSECV, RMSEP and the other words of chemometrics.
    #[default]
    Nirs,
    /// The words of machine learning.
    Ml,
}

/// The best rows. A ranking reads the validation scores; the test scores only when
/// `partition` names them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ranking {
    #[serde(default)]
    filters: Filters,
    n: Option<usize>,
    /// The selection metric of the run, when absent.
    metric: Option<String>,
    #[serde(default = "validation")]
    partition: String,
    /// The direction that DAG-ML gives the metric, when absent.
    ascending: Option<bool>,
    #[serde(default)]
    scope: RankScope,
    /// `n` rows for each value of these row fields.
    #[serde(default)]
    group_by: Vec<String>,
    /// Rank the base models of a stack too.
    #[serde(default)]
    stack_inputs: bool,
    /// Rank the scores by sample, which a run with `aggregate` has.
    #[serde(default)]
    aggregated: bool,
    /// Make the scores by sample now, and rank them.
    #[serde(flatten)]
    repetition: Repetition,
    #[serde(default)]
    arrays: bool,
    /// Refuse runs whose scores do not compare. Without it, a notice says so.
    #[serde(skip)]
    one_winner: bool,
}

fn validation() -> String {
    "val".into()
}

pub(crate) fn results_view(results: &Value) -> Result<NativeResultsView, String> {
    let view = View::deserialize(results).map_err(|e| format!("results: {e}"))?;
    Ok(view.into())
}

/// Answer one request on a result, or on a list of results: `query`, `top`, `best`,
/// `report`, `models`, `choices`, `compare`, `summary`, `notes` or `validate`.
pub fn read_results(results: &Value, request: &Value) -> Result<Vec<Value>, String> {
    ResultsReader::new(results)?.read(request)
}

/// The results of one or several runs, read once for several requests.
pub struct ResultsReader(Vec<NativeResultsView>);

impl ResultsReader {
    pub fn new(results: &Value) -> Result<Self, String> {
        match results.as_array() {
            Some(results) => Self::over(results),
            None => Self::over([results]),
        }
    }

    pub(crate) fn over<'a>(results: impl IntoIterator<Item = &'a Value>) -> Result<Self, String> {
        let views = results.into_iter().map(results_view);
        Self::of(views.collect::<Result<_, _>>()?)
    }

    /// The results of several runs, from the JSON text of their list.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_json(results: &str) -> Result<Self, String> {
        let views: Vec<View> =
            serde_json::from_str(results).map_err(|e| format!("results: {e}"))?;
        Self::of(views.into_iter().map(NativeResultsView::from).collect())
    }

    fn of(mut views: Vec<NativeResultsView>) -> Result<Self, String> {
        for view in &mut views {
            // The score by unit selected the model, so it is the score that a reader sees.
            view.show_unit_scores().map_err(|e| e.to_string())?;
            view.add_further_scores();
        }
        Ok(Self(views))
    }

    /// See [`read_results`].
    pub fn read(&self, request: &Value) -> Result<Vec<Value>, String> {
        let views = &self.0;
        let request = Request::deserialize(request);
        match request.map_err(|e| format!("results request: {e}"))? {
            Request::Query {
                mut filters,
                arrays,
                repetition,
            } => {
                let made = repetition.views(views)?;
                if made.is_some() {
                    filters.of_joined_scans();
                }
                let views = made.as_ref().unwrap_or(views);
                let rows = views.iter().flat_map(|view| {
                    let rows = view.predictions.iter().map(move |row| (view, row));
                    rows.filter(|(_, row)| filters.matches(view, row))
                });
                rows.map(|(view, row)| shown(view, row, arrays)).collect()
            }
            Request::Top(mut ranking) => {
                let made = ranking.repetition.views(views)?;
                ranking.aggregated |= made.is_some();
                if ranking.aggregated {
                    ranking.filters.of_joined_scans();
                }
                let mut rows = top(made.as_ref().unwrap_or(views), &ranking)?;
                // A row without a score, as the R2 of a fold with one sample, has no rank.
                rows.retain(|row| !row["rank_score"].is_null());
                Ok(rows)
            }
            Request::Best {
                filters,
                metric,
                with_scope,
                repetition,
            } => {
                let made = repetition.views(views)?;
                let mut answer = best(
                    made.as_ref().unwrap_or(views),
                    filters,
                    metric,
                    made.is_some(),
                )?;
                if with_scope {
                    answer["scope"] = Value::from(if answer["final"].is_null() {
                        "cv"
                    } else {
                        "final"
                    });
                }
                Ok(vec![answer])
            }
            Request::Unique { field } => {
                let mut values = Vec::new();
                for view in views {
                    for row in &view.predictions {
                        let mut record = shown(view, row, false)?;
                        let value = record
                            .get_mut(&field)
                            .ok_or_else(|| format!("unknown row field {field}"))?
                            .take();
                        if !value.is_null() && !values.contains(&value) {
                            values.push(value);
                        }
                    }
                }
                Ok(values)
            }
            Request::ByDataset => {
                let mut groups = serde_json::Map::new();
                for (index, view) in views.iter().enumerate() {
                    let mut datasets = BTreeSet::new();
                    for row in &view.predictions {
                        if datasets.insert(&row.dataset) {
                            groups
                                .entry(&row.dataset)
                                .or_insert_with(|| json!([]))
                                .as_array_mut()
                                .unwrap()
                                .push(json!(index));
                        }
                    }
                }
                Ok(vec![Value::Object(groups)])
            }
            Request::Choices => Ok(views
                .iter()
                .filter_map(|view| view.manifest["run"]["choices"].as_array())
                .flatten()
                .cloned()
                .collect()),
            Request::Searches { final_of } => {
                let mut found = Vec::new();
                for view in views {
                    let run = &view.manifest["run_id"];
                    for search in view.manifest["run"]["searches"]
                        .as_array()
                        .into_iter()
                        .flatten()
                    {
                        if final_of
                            .as_ref()
                            .is_some_and(|id| run != id || !search["fold_id"].is_null())
                        {
                            continue;
                        }
                        let mut entry = search.clone();
                        entry["run_id"] = run.clone();
                        found.push(entry);
                    }
                }
                if final_of.is_some() && found.len() != 1 {
                    return Ok(vec![json!({})]);
                }
                Ok(found)
            }
            Request::Report { naming } => report(views, naming),
            Request::Models => models(views),
            Request::Compare(rows) => rows.read(views),
            Request::Summary(groups) => groups.read(views),
            Request::Notes => Ok(vec![notes(views)]),
            Request::Validate => Ok(vec![validate(views)]),
        }
    }
}

fn best(
    views: &[NativeResultsView],
    filters: Filters,
    metric: Option<String>,
    aggregated: bool,
) -> Result<Value, String> {
    let first = |scope: RankScope, partition: &str| {
        let ranking = Ranking {
            filters: filters.clone(),
            n: Some(1),
            metric: metric.clone(),
            partition: partition.into(),
            ascending: None,
            scope,
            group_by: Vec::new(),
            stack_inputs: false,
            aggregated,
            repetition: Repetition::default(),
            arrays: true,
            one_winner: true,
        };
        Ok::<_, String>(top(views, &ranking)?.into_iter().next())
    };
    let cv = first(RankScope::Cv, "val")?;
    // A run without validation has no score to rank its one model with.
    let partition = if cv.is_some() { "val" } else { "train" };
    Ok(json!({"final": first(RankScope::Final, partition)?, "cv": cv}))
}

type Found<'a> = (&'a NativeResultsView, &'a NativePredictionRow);

/// The recipe and the model of a row, for a message.
fn named((view, row): Found<'_>) -> String {
    let recipe = view.manifest["run"]["pipeline"].as_str();
    format!("`{}` ({})", recipe.unwrap_or_default(), row.model_name)
}

/// The target that a row was scored with.
struct Target {
    classes: Value,
    /// None where the target has no value. The numbers of the classes are those of one run, so a
    /// class stands here by its place among the sorted names.
    truth: Vec<Option<f64>>,
    /// Whether the user gave numbers in float32.
    single: bool,
}

fn target((view, row): Found<'_>) -> Target {
    let names = class_names(view, row);
    let mut classes = names.clone();
    if let Some(classes) = classes.as_array_mut() {
        // The classes that only the test rows have are the last names.
        let axis = view
            .classification_axis(row)
            .filter(|_| row.partition != "test");
        let held_out = axis.and_then(|axis| axis["held_out_label_names"].as_array());
        classes.truncate(classes.len() - held_out.map_or(0, Vec::len));
        classes.sort_by(|left, right| left.as_str().cmp(&right.as_str()));
    }
    let place = |number: f64| {
        let name = names.get(number as usize).filter(|name| name.is_string())?;
        classes.as_array()?.iter().position(|other| other == name)
    };
    let mask = row.y_true_mask.as_ref();
    let truth = row.y_true.iter().enumerate();
    let truth = truth.map(|(at, value)| {
        let known = mask.is_none_or(|mask| mask[at]);
        known.then(|| place(*value).map_or(*value, |place| place as f64))
    });
    let truth = truth.collect();
    Target {
        classes,
        truth,
        single: view.manifest["run"]["target_dtype"] == "float32",
    }
}

/// Why the scores of these runs do not compare: on one dataset, their target has other classes, or
/// other true values for the same samples. A target and its reading as float32 are the same one,
/// and a missing value is no other value.
fn incomparable(rows: &[Found<'_>]) -> Option<String> {
    let same_run = |one: Found<'_>, other: Found<'_>| std::ptr::eq(one.0, other.0);
    let mut blocks = rows.to_vec();
    if blocks.iter().all(|one| same_run(*one, blocks[0])) {
        return None;
    }
    // The variants of a run have the same rows.
    let mut seen = BTreeSet::new();
    blocks.retain(|(view, row)| {
        let run = std::ptr::from_ref(*view);
        seen.insert((run, &row.dataset, &row.target_names, &row.sample_ids))
    });
    let targets = blocks.iter().map(|one| target(*one)).collect::<Vec<_>>();
    let (mut first, mut classed) = (BTreeMap::new(), BTreeMap::new());
    let mut known = BTreeMap::new();
    for (one, target) in blocks.iter().zip(&targets) {
        let ((view, row), classes) = (one, &target.classes);
        let cut = &view.manifest["run"][CUT_POINTS];
        let (other, points) = first.entry(&row.dataset).or_insert((one, cut));
        let both = |other: Found<'_>, reason: &str| {
            let runs = format!("{} and {}", named(other), named(*one));
            Some(format!("{runs} {reason}, so their scores do not compare"))
        };
        let dataset = &row.dataset;
        let previous = other.1;
        if previous.target_names != row.target_names || previous.target_width != row.target_width {
            return both(
                **other,
                &format!(
                    "predict different target columns of `{dataset}`, {:?} and {:?}",
                    previous.target_names, row.target_names
                ),
            );
        }
        if *points != cut {
            let reason = match points.is_null() || cut.is_null() {
                false => format!("cut the target of `{dataset}` into other classes"),
                true => format!(
                    "do not have the same target of `{dataset}`: one of them cuts it into classes, \
                     and the other one reads it as the dataset gives it"
                ),
            };
            return both(**other, &reason);
        }
        if !classes.is_null() {
            let (other, others) = classed.entry(dataset).or_insert((one, classes));
            if *others != classes {
                let reason = format!("have other classes of `{dataset}`, {others} and {classes}");
                return both(**other, &reason);
            }
        }
        let width = row.target_width.max(1) as usize;
        let ids = row.sample_ids.iter().flatten();
        let cells = ids.flat_map(|id| (0..width).map(move |target| (id, target)));
        for (cell, own) in cells.zip(&target.truth) {
            let Some(own) = *own else { continue };
            // The first value of each precision, so that a copy in float32 hides no other double.
            let seen: &mut [Option<(&Found<'_>, f64)>; 2] =
                known.entry((dataset, cell)).or_default();
            for (single, first) in [true, false].into_iter().zip(&*seen) {
                let Some((other, seen)) = *first else {
                    continue;
                };
                let rounded = (single || target.single) && seen as f32 == own as f32;
                if !same_run(*other, *one) && seen != own && !rounded {
                    return Some(format!(
                        "{} and {} have other true values for the same samples of `{dataset}`, so \
                         their scores do not compare: give each dataset its own name",
                        named(*other),
                        named(*one)
                    ));
                }
            }
            seen[usize::from(!target.single)].get_or_insert((one, own));
        }
    }
    None
}

/// One answer for each model name in each run: `cv_entry`, its best row in cross-validation, and
/// `final_entry`, its final model when the run made one, with their scores.
fn models(views: &[NativeResultsView]) -> Result<Vec<Value>, String> {
    let last = best(views, Filters::default(), None, false)?["final"].take();
    let ranking = json!({"n": 1, "group_by": ["run_id", "model_name"], "arrays": true});
    let ranking = Ranking::deserialize(ranking).map_err(|e| e.to_string())?;
    let mut rows = top(views, &ranking)?;
    if rows.is_empty() && !last.is_null() {
        rows.push(last.clone());
    }
    let names = ["run_id", "variant_id", "model_id", "output"];
    let ranking = json!({"n": 1, "scope": "refit", "group_by": names, "arrays": true});
    let ranking = Ranking::deserialize(ranking).map_err(|e| e.to_string())?;
    let mut finals = top(views, &ranking)?;
    finals.push(last);
    // When several runs have both the same names, the run alone is ambiguous too.
    let mut counts = BTreeMap::new();
    for row in &rows {
        *counts.entry(row["model_name"].as_str()).or_insert(0) += 1;
    }
    let mut repeated = BTreeMap::new();
    for row in &rows {
        if counts[&row["model_name"].as_str()] > 1 {
            *repeated.entry(row["run_id"].as_str()).or_insert(0) += 1;
        }
    }
    let shown = rows.iter().map(|row| {
        let same = |last: &&Value| names.iter().all(|name| row[*name] == last[*name]);
        let refitted = finals.iter().find(same).unwrap_or(&Value::Null);
        let name = row["model_name"].as_str();
        let id = row["run_id"].as_str();
        let key = if counts[&name] == 1 {
            row["model_name"].clone()
        } else if repeated[&id] == 1 {
            row["run_id"].clone()
        } else {
            json!(format!(
                "{}/{}",
                id.unwrap_or_default(),
                name.unwrap_or_default()
            ))
        };
        json!({
            "model_key": key, "model_name": row["model_name"], "metric": row["metric"],
            "cv_score": row["val_score"], "final_score": refitted["test_score"],
            "final_entry": refitted, "cv_entry": row,
        })
    });
    Ok(shown.collect())
}

fn notes(views: &[NativeResultsView]) -> Value {
    let texts = |name: &str| {
        let mut texts: Vec<Value> = Vec::new();
        let given = views.iter().map(|view| &view.manifest["run"][name]);
        for text in given.filter_map(Value::as_array).flatten() {
            if !texts.contains(text) {
                texts.push(text.clone());
            }
        }
        texts
    };
    let (mut warnings, mut notices) = (texts("warnings"), texts("notices"));
    match best(views, Filters::default(), None, false) {
        Ok(mut best) => {
            let mut of_ranking =
                |name: &str| Some(best["cv"][name].take()).filter(|v| !v.is_null());
            warnings.extend(of_ranking("rank_warning"));
            notices.extend(of_ranking("rank_notice"));
        }
        // The recipes have different metrics or classes, so none of them is the best.
        Err(mixed) => notices.push(mixed.into()),
    }
    json!({"warnings": warnings, "notices": notices})
}

fn validate(views: &[NativeResultsView]) -> Value {
    let rows = || views.iter().flat_map(|view| &view.predictions);
    // JSON has no other number: a score that is not one is null.
    let broken = |row: &&NativePredictionRow| {
        let mut parts = row.scores.values().filter_map(Value::as_object);
        parts.any(|scores| scores.values().any(Value::is_null))
    };
    let (total, broken) = (rows().count(), rows().filter(broken).count());
    let mut issues = Vec::new();
    if total == 0 {
        issues.push("no predictions".into());
    }
    if broken > 0 {
        issues.push(format!(
            "{broken} of {total} predictions have a score that is not a number"
        ));
    }
    json!({
        "valid": issues.is_empty(), "issues": issues, "nan_count": broken, "total_count": total,
    })
}

/// What a run predicts with: the variant, the node of the model and the name of its output. The rows
/// with one of them differ by their fold and their partition.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Output<'a> {
    variant: &'a str,
    node: Option<&'a str>,
    port: Option<&'a str>,
}

pub(crate) fn output(row: &NativePredictionRow) -> Output<'_> {
    let links = row.score_links.as_ref();
    let links = links.map(|links| [&links.val, &links.train, &links.test]);
    let report = links.into_iter().flatten().flatten().next();
    let report = report.map(|link| &link.report);
    Output {
        variant: &row.variant_id,
        node: report.map(|report| report.producer_node.as_str()),
        port: report.and_then(|report| report.producer_port.as_deref()),
    }
}

pub(crate) fn node(row: &NativePredictionRow) -> Option<&str> {
    output(row).node
}

pub(crate) fn model<'a>(view: &'a NativeResultsView, row: &NativePredictionRow) -> &'a Value {
    &view.manifest["run"]["models"][node(row).unwrap_or_default()]
}

/// The classes of the row, or one list for each target.
fn class_names(view: &NativeResultsView, row: &NativePredictionRow) -> Value {
    let Some(axis) = view.classification_axis(row) else {
        return view.manifest["run"][TARGET_CLASS_NAMES].clone();
    };
    let held_out = axis["held_out_label_names"].as_array();
    let names = axis["label_names"].as_array().into_iter().chain(held_out);
    names.flatten().cloned().collect()
}

/// The columns that the model of the row read. `null` for a join of models, which reads their
/// predictions, and for an average over folds whose models read different numbers of columns.
fn width(view: &NativeResultsView, row: &NativePredictionRow) -> Value {
    let widths = &view.manifest["run"]["widths"][row.variant_id.as_str()];
    let widths = &widths[node(row).unwrap_or_default()];
    if let Some(own) = widths.get(row.source_fold()) {
        return own.clone();
    }
    let folds = widths.as_object().into_iter().flatten();
    let mut folds = folds.filter(|(fold, _)| *fold != REFIT && !fold.contains('.'));
    let first = folds.next().map(|(_, columns)| columns);
    let first = first.filter(|_| row.source_fold() != REFIT);
    first
        .filter(|first| folds.all(|(_, columns)| columns == *first))
        .cloned()
        .unwrap_or_default()
}

/// The target values of a row: the class values behind its class numbers.
fn class_values(manifest: &Value, numbers: &[f64]) -> Vec<f64> {
    let Some(values) = manifest["run"]["class_values"].as_array() else {
        return numbers.to_vec();
    };
    let value = |number: &f64| values.get(*number as usize).and_then(Value::as_f64);
    numbers.iter().filter_map(value).collect()
}

/// The parameters that a search of the recipe chose for the model of the row, with the names
/// of the recipe: the search of its fold, or that of the final model.
fn chosen<'a>(view: &'a NativeResultsView, row: &NativePredictionRow) -> &'a Value {
    let searches = view.manifest["run"]["searches"].as_array();
    let fold = (row.source_fold() != REFIT).then_some(row.source_fold());
    let search = searches.into_iter().flatten().find(|search| {
        search["fold_id"].as_str().map(shown_name).as_deref() == fold
            && (search["node_id"].is_null() || search["node_id"].as_str() == node(row))
    });
    search.map_or(&Value::Null, |search| &search["params"])
}

/// One row for a reader: class values instead of class numbers, the group and the
/// repetition of each sample.
fn shown(
    view: &NativeResultsView,
    row: &NativePredictionRow,
    arrays: bool,
) -> Result<Value, String> {
    let mut value = serde_json::to_value(row).map_err(|e| e.to_string())?;
    let fields = value.as_object_mut().expect("a row is an object");
    fields.remove("score_links");
    fields.remove("scored_rows");
    // A view that was read without arrays has none to show, and still their shapes.
    let arrays = arrays && row.arrays_present != row.y_pred.is_empty();
    if row.refit_context.is_empty() {
        fields.insert("refit_context".into(), Value::Null);
    }
    let own = output(row);
    fields.insert("model_id".into(), json!(own.node));
    fields.insert("output".into(), json!(own.port));
    let made = model(view, row);
    fields.insert("preprocessings".into(), made["preprocessings"].clone());
    fields.insert("steps".into(), made["steps"].clone());
    let mut params = made["params"].clone();
    let final_fit = made["refit_params"].as_object();
    let final_fit = final_fit.filter(|_| row.source_fold() == REFIT);
    if let Some((params, own)) = params.as_object_mut().zip(final_fit) {
        params.extend(own.clone());
    }
    fields.insert("params".into(), params);
    fields.insert("branch_name".into(), made["branch"].clone());
    fields.insert("best_params".into(), chosen(view, row).clone());
    fields.insert("n_features".into(), width(view, row));
    fields.insert("n_samples".into(), json!(row.y_pred_shape.first()));
    fields.insert("run_id".into(), view.manifest["run_id"].clone());
    let weights = &view.manifest["run"][dag_ml_core::FOLD_WEIGHTS][own.variant];
    let weights = &weights[own.node.unwrap_or_default()][own.port.unwrap_or_default()];
    let weights = &weights[row.partition.as_str()];
    let weights = (row.source_fold() == "w_avg").then(|| weights.clone());
    fields.insert("weights".into(), weights.unwrap_or_default());
    let recipe = view.manifest["run"]["pipeline"].clone();
    fields.insert("pipeline".into(), recipe);
    fields.insert("class_names".into(), class_names(view, row));
    if !arrays {
        fields.retain(|name, _| !ARRAYS.contains(&name.as_str()));
        return Ok(value);
    }
    for (name, numbers) in [("y_true", &row.y_true), ("y_pred", &row.y_pred)] {
        fields.insert(name.into(), json!(class_values(&view.manifest, numbers)));
    }
    // The first scan of a sample does not say what the others are.
    let relations = ["group", "repetition"].into_iter();
    for name in relations.filter(|_| row.aggregation.is_none()) {
        if let Some(values) = view.manifest["run"]["samples"][name].as_array() {
            let rows = row.sample_indices.iter();
            let rows = rows.map(|index| values[*index as usize].clone());
            fields.insert(name.into(), rows.collect());
        }
    }
    Ok(value)
}

fn compare(ascending: bool, left: Option<f64>, right: Option<f64>) -> Ordering {
    match (left, right) {
        (Some(left), Some(right)) if ascending => left.total_cmp(&right),
        (Some(left), Some(right)) => right.total_cmp(&left),
        (left, right) => right.is_some().cmp(&left.is_some()),
    }
}

/// The candidates of a scope, without the variants that the run did not rank. They are the rows of
/// `partition`. A model without a CV average has its only fold there. A refitted model has no
/// validation rows, and shows its test rows, or its training rows without a test, beside the CV score.
fn candidates<'a>(
    view: &'a NativeResultsView,
    scope: RankScope,
    partition: &str,
    aggregated: bool,
) -> Vec<&'a NativePredictionRow> {
    let whole = |row: &NativePredictionRow| ["avg", "macro"].contains(&row.source_fold());
    let level = |row: &&NativePredictionRow| row.aggregation.is_some() == aggregated;
    let rows = || view.predictions.iter().filter(level);
    let averaged = rows().filter(|row| whole(row) && row.partition == partition);
    let averaged: BTreeSet<_> = averaged.map(output).collect();
    let tested = rows().filter(|row| row.source_fold() == REFIT && row.partition == "test");
    let tested: BTreeSet<_> = tested.map(output).collect();
    let single = |row: &NativePredictionRow| {
        row.partition == partition && ![REFIT, "w_avg"].contains(&row.source_fold()) && !whole(row)
    };
    let unranked = view.score_set["failed_variants"].as_array();
    let unranked = unranked.into_iter().flatten();
    let unranked = unranked.filter_map(|variant| variant["variant_id"].as_str());
    let unranked = unranked.collect::<BTreeSet<_>>();
    let ranks = |row: &NativePredictionRow| !unranked.contains(row.variant_id.as_str());
    rows()
        .filter(|row| ranks(row))
        .filter(|row| match scope {
            RankScope::Folds => single(row),
            RankScope::Cv if row.partition != partition => false,
            RankScope::Cv => whole(row) || (single(row) && !averaged.contains(&output(row))),
            RankScope::Refit if partition != "val" => {
                row.source_fold() == REFIT && row.partition == partition
            }
            RankScope::Refit | RankScope::Final => {
                row.source_fold() == REFIT
                    && (row.partition == "test" || !tested.contains(&output(row)))
            }
        })
        .collect()
}

/// The metric that selected the model of a run.
fn selection_metric(view: &NativeResultsView) -> &str {
    view.manifest["run"]["metric"].as_str().unwrap_or_default()
}

/// Whether the validation scores of a run are errors on the rows that the dataset keeps for the
/// validation, and not on the training rows of its folds.
fn held_out(view: &NativeResultsView) -> bool {
    view.manifest["run"][HELD_OUT] == true
}

fn top(views: &[NativeResultsView], ranking: &Ranking) -> Result<Vec<Value>, String> {
    let mut rows = Vec::new();
    for view in views {
        let part = &ranking.partition;
        let own = candidates(view, ranking.scope, part, ranking.aggregated).into_iter();
        let own = own.filter(|row| {
            ranking.filters.matches(view, row)
                && (ranking.stack_inputs || model(view, row)["feeds_model"] != true)
        });
        rows.extend(own.map(|row| (view, row)));
    }
    // The single folds never have the same rows.
    let on_common_rows = ranking.scope != RankScope::Folds;
    let compared = Compared::of(&rows, &ranking.partition, on_common_rows)?;
    let mut rows = rows.into_iter().enumerate().collect::<Vec<_>>();
    rows.retain(|(place, _)| !compared.left_out[*place]);
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let asked = match &ranking.metric {
        Some(metric) => metric.clone(),
        None => common_metric(rows.iter().map(|(_, (view, _))| *view))?,
    };
    let known = describe_score_metric(&asked);
    let name = known.map_or(asked.as_str(), |metric| metric.canonical_name);
    let direction = known.and_then(|metric| metric.objective);
    let ascending = ranking
        .ascending
        .or(direction.map(|objective| objective == MetricObjective::Minimize))
        .ok_or_else(|| format!("the metric `{asked}` has no direction; give `ascending`"))?;
    let score = |row: &NativePredictionRow| row.scores.get(&ranking.partition)?.get(name)?.as_f64();
    if rows.iter().all(|(_, (_, row))| score(row).is_none()) {
        let kind = known.and_then(|metric| metric.native_selection);
        let reason = match kind {
            Some(kind) if kind.needs_probabilities() => {
                ": it reads the probabilities of the classes, and no model gave some"
            }
            _ => "",
        };
        return Err(format!(
            "no row has the metric `{asked}` on the partition `{}`{reason}",
            ranking.partition
        ));
    }
    let mut order = BTreeMap::new();
    for (place, (_, row)) in &rows {
        order.insert(*place, compared.score(*place, row, name)?);
    }
    let apart = ranking.group_by.iter().any(|field| field == "dataset");
    let mixed = mixed_datasets(rows.iter().map(|(_, (_, row))| *row), name);
    let mixed = mixed.filter(|_| !apart);
    let other_targets = compared.other_targets.as_ref();
    if let Some(reason) = other_targets.filter(|_| ranking.one_winner) {
        return Err(format!(
            "{reason}. Read the result of each run, or all of them with `top`"
        ));
    }
    // A stable sort keeps the order of the run between equal scores.
    rows.sort_by(|(left, _), (right, _)| {
        let held = compared.held[*left].cmp(&compared.held[*right]);
        held.then(compare(ascending, order[left], order[right]))
    });
    let mut seen = BTreeMap::<Vec<String>, usize>::new();
    let mut best = Vec::new();
    for (place, (view, row)) in rows {
        let mut value = shown(view, row, ranking.arrays)?;
        let mut group = Vec::new();
        for field in &ranking.group_by {
            let value = value.get(field);
            let value = value.ok_or_else(|| format!("a row has no field `{field}`"))?;
            group.push(value.to_string());
        }
        let rank = seen.entry(group.clone()).or_default();
        *rank += 1;
        if ranking.n.is_some_and(|n| *rank > n) {
            continue;
        }
        value["rank"] = json!(rank);
        value["rank_score"] = json!(score(row));
        if compared.on_common_rows {
            value["rank_score_common"] = json!(order[&place]);
        }
        value["rank_metric"] = json!(name);
        value["rank_partition"] = json!(ranking.partition);
        compared.tell(&mut value, mixed.as_ref());
        best.push(value);
    }
    Ok(best)
}

/// The rows of the report table: one for each model, the best CV score first and the scores of
/// held-out rows (`held_out`) after those of folds, with the
/// partitions of the refitted model and the statistics of their true values. The runs of
/// one metric are together. `names` has the title of each score.
fn report(views: &[NativeResultsView], naming: Naming) -> Result<Vec<Value>, String> {
    let mut metrics: Vec<&str> = Vec::new();
    let mut rows = Vec::new();
    // The averages over the folds that give the order. A pipeline that its run did not rank has
    // none.
    let mut ranked = Vec::new();
    for view in views {
        let metric = selection_metric(view);
        if !metrics.contains(&metric) {
            metrics.push(metric);
        }
        for (line, average) in report_rows(view, naming)? {
            rows.push(line);
            ranked.push(average.map(|row| (view, row)));
        }
    }
    let minimizes = |metric: &str| {
        let objective = describe_score_metric(metric).and_then(|metric| metric.objective);
        objective != Some(MetricObjective::Maximize)
    };
    let found = ranked.iter().copied().flatten().collect::<Vec<_>>();
    let compared = Compared::of(&found, "val", true)?;
    let mixed = metrics.iter().map(|metric| {
        let own = found.iter();
        let own = own.filter(|(view, _)| selection_metric(view) == *metric);
        (*metric, mixed_datasets(own.map(|(_, row)| *row), metric))
    });
    let mixed = mixed.collect::<BTreeMap<_, _>>();
    let mut places = 0..found.len();
    let mut keyed = Vec::with_capacity(rows.len());
    for (mut line, ranked) in rows.into_iter().zip(ranked) {
        let metric = line["metric"].as_str().unwrap_or_default().to_string();
        compared.tell(
            &mut line,
            mixed.get(metric.as_str()).and_then(Option::as_ref),
        );
        let mut key = (true, line["cv_score"].as_f64());
        if let Some((found, place)) = ranked.and_then(|found| Some((found, places.next()?))) {
            key = match compared.left_out[place] {
                true => (true, key.1),
                false => (false, compared.score(place, found.1, &metric)?.or(key.1)),
            };
        }
        keyed.push((key, metric, line));
    }
    keyed.sort_by(
        |((left_out, score), metric, line), ((other_out, other), name, second)| {
            let place = |metric: &str| metrics.iter().position(|one| *one == metric);
            let held = |line: &Value| line["held_out"].as_bool();
            let scores = compare(minimizes(metric), *score, *other);
            let order = place(metric).cmp(&place(name));
            let order = order.then(held(line).cmp(&held(second)));
            order.then(left_out.cmp(other_out)).then(scores)
        },
    );
    Ok(keyed.into_iter().map(|(_, _, line)| line).collect())
}

/// The line of each model, with the row whose validation score ranks it.
fn report_rows(
    view: &NativeResultsView,
    naming: Naming,
) -> Result<Vec<(Value, Option<&NativePredictionRow>)>, String> {
    let summaries = view.linked_score_summaries().map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for summary in summaries {
        let of = |row: &&NativePredictionRow| {
            output(row)
                == Output {
                    variant: &summary.variant_id,
                    node: Some(&summary.producer_node),
                    port: summary.producer_port.as_deref(),
                }
        };
        let own = view.predictions.iter().filter(of).collect::<Vec<_>>();
        let first = own[0];
        // Two scores of one average do not say which one is right.
        let score = |fold: &str| {
            let rows = own.iter().filter(|row| row.fold_id == fold);
            let mut scores = rows.filter_map(|row| row.test_score);
            let first = scores.next()?;
            scores.all(|other| other == first).then_some(first)
        };
        let average = candidates(view, RankScope::Cv, "val", false);
        let average = average.into_iter().find(of);
        // The RMSECV counts the values of all targets together. The mean of the errors of the
        // targets ranks the models.
        let cv_score = match summary.metric.as_str() {
            "rmse" if first.target_width > 1 => average.and_then(|row| row.pooled_rmse()),
            _ => summary.selection_val_score,
        };
        let shown = own.iter().filter(|row| {
            row.arrays_present && row.fold_id == if row.partition == "val" { "avg" } else { REFIT }
        });
        let partitions = shown.map(|row| {
            json!({"partition": row.partition, "scores": row.scores[&row.partition],
                "statistics": statistics(row)})
        });
        let mean = summary.cv_scores.get("val");
        let line = json!({
            "dataset": first.dataset, "run_id": view.manifest["run_id"],
            "pipeline": view.manifest["run"]["pipeline"],
            "task_type": summary.task_type, "metric": summary.metric,
            "variant_id": summary.variant_id, "model_id": summary.producer_node,
            "model_name": first.model_name, "steps": model(view, first)["steps"],
            "feature_count": view.manifest["run"]["feature_count"],
            "refit": !summary.final_scores.is_empty(), "held_out": held_out(view),
            "cv_score": cv_score, "cv_basis": summary.selection_basis,
            "cv_fold_mean": mean.and_then(|scores| scores.get(&summary.metric)),
            "test_score": score(REFIT), "test_average": score("avg"),
            "test_weighted_average": score("w_avg"),
            "names": names(naming, &summary.metric),
            "partitions": partitions.collect::<Vec<_>>(),
        });
        rows.push((line, average));
    }
    Ok(rows)
}

/// The title of each score of a report row.
fn names(naming: Naming, metric: &str) -> Value {
    let label = |prefix: &str| format!("{prefix}_{}", metric_name(metric));
    match naming {
        Naming::Nirs if metric == "rmse" => json!({
            "cv_score": "RMSECV", "cv_fold_mean": "MF_Val", "test_score": "RMSEP",
            "test_average": "Ens_Test", "test_weighted_average": "W_Ens_Test",
        }),
        Naming::Nirs => json!({
            "cv_score": label("CV"), "cv_fold_mean": label("MF_Val"), "test_score": label("Test"),
            "test_average": label("Ens_Test"), "test_weighted_average": label("W_Ens_Test"),
        }),
        Naming::Ml => json!({
            "cv_score": "CV_Score", "cv_fold_mean": "MF_CV", "test_score": "Test_Score",
            "test_average": "Ens_Test_Score", "test_weighted_average": "W_Ens_Test_Score",
        }),
    }
}

/// `balanced_accuracy` is `BalAcc` and `f1_macro` is `F1Macro`.
fn metric_name(metric: &str) -> String {
    match metric {
        "balanced_accuracy" => "BalAcc".into(),
        "roc_auc" => "ROC_AUC".into(),
        "mse" | "mae" | "r2" | "sep" | "rpd" => metric.to_uppercase(),
        _ => {
            let words = metric.split('_').map(|word| {
                let (first, rest) = word.split_at(word.chars().next().map_or(0, char::len_utf8));
                first.to_uppercase() + rest
            });
            words.collect()
        }
    }
}

/// Description of the observed true values. `sd` is the population value.
fn statistics(row: &NativePredictionRow) -> Value {
    let mask = row.y_true_mask.as_ref();
    let values = row.y_true.iter().enumerate();
    let values = values.filter(|(i, _)| mask.is_none_or(|mask| mask[*i]));
    let mut values: Vec<f64> = values.map(|(_, value)| *value).collect();
    let sample_count = row.sample_indices.len();
    if row.task_type == "classification" || values.is_empty() {
        return json!({"sample_count": sample_count});
    }
    values.sort_by(f64::total_cmp);
    let count = values.len();
    let mean = values.iter().sum::<f64>() / count as f64;
    let squares = values.iter().map(|value| (value - mean).powi(2));
    let sd = (squares.sum::<f64>() / count as f64).sqrt();
    json!({
        "sample_count": sample_count, "mean": mean,
        "median": (values[(count - 1) / 2] + values[count / 2]) / 2.0,
        "min": values[0], "max": values[count - 1], "sd": sd,
        "cv": (mean != 0.0).then(|| sd / mean),
    })
}

#[cfg(test)]
#[path = "results_read_tests.rs"]
mod tests;
