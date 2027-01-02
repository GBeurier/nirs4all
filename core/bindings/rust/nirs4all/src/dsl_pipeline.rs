//! Native pipelines written in the DAG-ML DSL. DAG-ML expands the recipe, assembles the graph and
//! signs the request. This module reads the request of the user and gives the order of a run: the
//! rules of the recipe on its dataset, the compilation, the training and the results.
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::dsl::has_model;
use dag_ml_core::plan::RefitScope;
use dag_ml_core::template::TemplateValue;
use dag_ml_core::training::CvArtifactRetention;
use dag_ml_core::{
    ColumnCount, ColumnFacts, DagMlError, DslChartStep, DslHostNeeds, DslTrainingRecipe, FoldSet,
    GraphSpec, InitialFullRefitPackage, NodeKind, SampleId, TrainingOutcome, TrainingRequest,
    TrainingTask, DSL_SURVIVORS_METADATA_KEY,
};
use dag_ml_results::store::{KeepPredictions, RunStore};
use nirs4all_io_core::dataset::{CheckedDataset, Dataset, Task};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::dsl_columns::{self, RecipeColumns};
use super::dsl_compile::{Compiled, Prepared};
use super::dsl_dataset_rules;
use super::dsl_operators::{
    check_terminal_role, graph_for_sources, methods_manifest, read_operators, sources_before_run,
    splits_spectra, Catalog,
};
use super::dsl_results::{Results, Training};
use super::dsl_rows::{first_rows, recipe_for_rows};
use super::dsl_search::{search, KeptStudy};
use super::dsl_series::{has_series, summarized};
use super::dsl_sources::{paired_sources, Features};
use super::{
    dsl_more_rows, dsl_unscored, execute_ranked_training, fit_steps, fit_without_folds, split_rows,
};
use crate::charts::{preview, recipe_diagram, Chart, Rows};
use crate::methods::{
    configure_methods_runtime_for_source, host, host_metric, MethodsDatasetOperands, NotGiven,
    ShownSteps,
};
use crate::methods_contracts::N4mManifest;
use crate::n4a_owner_portable::io_package_provider::RunProvider;
use crate::n4a_owner_portable::UnscoredRetrain;
use crate::request::Request;
use crate::run_options::{has_checkpoint, with_study, RUN_OPTIONS};
use crate::run_output::TrainedRun;
use crate::runs::RunError;
use crate::trained::Trained;
use crate::written_recipe::{has_finetune_params, place, read, WrittenRecipe};

/// The fields of a request with a recipe, without its dataset.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Input {
    pub pipeline: DslTrainingRecipe,
    operands: Option<MethodsDatasetOperands>,
    /// `holdout_train`: the final model does not learn from the validation rows of the only fold.
    pub refit_scope: Option<RefitScope>,
    /// The file of the finished trials of `tuning` or `finetune_params`. See `dsl_search::trials_file`.
    search_checkpoint: Option<Value>,
    /// Whether the results name the charts of the recipe, which the host draws.
    #[serde(default)]
    charts: bool,
    /// The name of the dataset in the results, when it is not its own.
    pub dataset_name: Option<String>,
    /// The outputs of a model that no target scores. See `dsl_unscored`.
    prediction_names: Option<Vec<String>>,
    /// `default`, `all` (also the training rows of each fold) or `scores`.
    #[serde(default)]
    pub keep_predictions: KeepPredictions,
    #[serde(default)]
    keep_models: KeepModels,
}

/// The fitted models that a run keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum KeepModels {
    /// Those that learned from all the training rows.
    #[default]
    Refits,
    /// Also those of the folds of each refitted model, or of the best one without a refit.
    All,
}

/// Where the results say that the run keeps the models of its folds.
pub(crate) const KEEP_MODELS: &str = "keep_models";
/// The task of a dataset that declares none, as the models of the recipe decided it.
pub(crate) const LEARNED_TASK: &str = "learned_task";
/// The classes of each target that the training rows have, when they are numbers. The names of
/// other classes are in the output of the model.
pub(crate) const CLASS_VALUES: &str = "class_values";

/// The source that a run reads, the library of Methods, and the name of the run.
#[derive(Clone, Copy)]
pub(super) struct Place<'a> {
    pub source_id: &'a str,
    pub library: &'a Path,
    pub run_id: &'a str,
}

/// What a run has to tell the user.
#[derive(Default)]
pub(super) struct Told {
    pub warnings: Vec<String>,
    pub notices: Vec<String>,
}

/// What the user gives to a run, before any rule of the recipe.
#[derive(Clone)]
pub(super) struct Start {
    /// The dataset of the user.
    pub given: CheckedDataset,
    /// With the rows that the request gives beside it.
    pub dataset: CheckedDataset,
    /// The columns that some of these rows were given without.
    not_given: NotGiven,
    fields: Value,
    warnings: Vec<String>,
}

impl Start {
    /// `first` is the model that this run trains again. The folds of its recipe name its own rows.
    fn of(
        request: &Request,
        written: Option<WrittenRecipe>,
        first: Option<&Trained>,
    ) -> Result<Self, RunError> {
        let given = request.dataset("dataset")?.clone();
        let mut warnings = told_at_entry(request)?;
        let mut fields = other_fields(&request.fields);
        if let Some(written) = written {
            place(written, &mut fields)?;
        }
        let mut beside = Request {
            fields: fields.into(),
            datasets: request.datasets.clone(),
            rows: None,
        };
        let (mut dataset, not_given) = dsl_more_rows::join(&given, &mut beside, &mut warnings)?;
        warnings.extend(told_once(&dataset)?);
        if is_without_training(&dataset) {
            dataset = dataset.with_one_partition("train")?;
        }
        let mut fields = beside.fields;
        if let Some(first) = first {
            let plan = &first.package()?.effective_plan;
            if let Some(folds) = plan.fold_set.as_deref() {
                let known = json!(plan.campaign.metadata);
                let digest = super::training_dataset::of_model(first)?;
                let first = first_rows(&json!(folds), &known, digest.as_deref(), &dataset);
                let recipe = recipe_for_rows(&fields["pipeline"], &dataset, Some(&first))?;
                fields["pipeline"] = recipe.0;
                warnings.extend(recipe.1);
            }
        }
        // Two inputs can tell the same.
        let mut known = BTreeSet::new();
        warnings.retain(|text| known.insert(text.clone()));
        Ok(Self {
            given,
            dataset,
            not_given,
            fields,
            warnings,
        })
    }
}

/// The fields that can give rows to a run.
const ROWS: [&str; 4] = ["dataset", "score_data", "calibration_data", "test_data"];

/// What IO told of the datasets of a request.
fn told_at_entry(request: &Request) -> Result<Vec<String>, String> {
    let Request {
        fields, datasets, ..
    } = request;
    let mut told = Vec::new();
    for field in ROWS.iter().map(|name| &fields[*name]) {
        told.extend_from_slice(datasets.told(field));
        if let Ok(Some(rows)) = datasets.given(field) {
            told.extend(told_once(rows)?);
        }
    }
    Ok(told)
}

/// The warnings of a dataset that it does not tell again after a rule, as the group that a check
/// gave to some rows. The rows of the run tell the others, once the rules have changed them.
fn told_once(data: &CheckedDataset) -> Result<Vec<String>, String> {
    let mut told = data.warnings().to_vec();
    if !told.is_empty() {
        let again = data.changed(Dataset::clone(data))?;
        told.retain(|text| !again.warnings().contains(text));
    }
    Ok(told)
}

/// Spectra alone are rows to predict. Without a training row, the steps of a run learn from them.
fn is_without_training(data: &CheckedDataset) -> bool {
    let target = data.target.as_ref();
    let taught = target.is_some_and(|target| !target.columns.is_empty());
    !taught && data.len() > 0 && data.rows.of_partition("train").is_empty()
}

/// The fields of a request without its dataset and the options that change no result.
fn other_fields(fields: &Value) -> Map<String, Value> {
    let fields = fields.as_object().into_iter().flatten();
    let own = |name: &str| name == "dataset" || RUN_OPTIONS.contains(&name);
    let fields = fields.filter(|(name, _)| !own(name));
    let fields = fields.map(|(name, value)| (name.clone(), value.clone()));
    fields.collect()
}

/// The recipe of a run. A rule can change its steps.
pub(super) struct ReadRecipe {
    pub input: Input,
    pub needs: DslHostNeeds,
    /// The steps as the user wrote them, when the run reads others.
    pub as_written: Option<TemplateValue>,
    /// The place of each step among those that the user wrote, with its charts.
    step_places: Vec<usize>,
    /// The steps have `finetune_params`.
    finetuned: bool,
}

impl ReadRecipe {
    /// The recipe, the methods that it can name, and the dataset with a table in place of each
    /// series.
    fn of(start: &Start, at: Place<'_>) -> Result<(Self, N4mManifest, CheckedDataset), RunError> {
        let mut manifest = methods_manifest(at.library)?;
        let mut fields = start.fields.clone();
        let hosted = read_operators(&mut fields["pipeline"], &manifest)?;
        manifest.methods.extend(hosted.into_values());
        let input = Input::deserialize(&fields).map_err(|error| {
            let message = format!("run with a DSL recipe: {error}");
            match error.to_string().starts_with("unknown field") {
                true => RunError::unsupported(message),
                false => RunError::from(message),
            }
        });
        let mut input = input?;
        let step_places = input.pipeline.step_places()?;
        let charts = match input.charts {
            true => input.pipeline.charts()?,
            false => Vec::new(),
        };
        check_chart_columns(&charts, &start.dataset)?;
        input.pipeline = input.pipeline.without_charts();
        input.pipeline.charts = charts;
        let finetuned =
            input.pipeline.tuning.is_none() && has_finetune_params(&fields["pipeline"]["dsl"]);
        let (data, left) = summarize_series(&input.pipeline, &start.dataset, &manifest, at)?;
        let as_written = left.map(|left| std::mem::replace(&mut input.pipeline.dsl, left));
        let recipe = Self {
            needs: input.pipeline.host_needs().map_err(|e| e.to_string())?,
            input,
            as_written,
            step_places,
            finetuned,
        };
        recipe.check_trials_file()?;
        Ok((recipe, manifest, data))
    }

    /// The run reads this recipe in place of the one of the user, which its results keep.
    pub(super) fn replace(&mut self, recipe: DslTrainingRecipe) {
        let before = std::mem::replace(&mut self.input.pipeline, recipe);
        self.as_written.get_or_insert(before.dsl);
    }

    /// The recipe as the user wrote it, without its charts.
    pub(super) fn written(&self) -> DslTrainingRecipe {
        let mut recipe = self.input.pipeline.clone();
        recipe.charts.clear();
        if let Some(steps) = &self.as_written {
            recipe.dsl = steps.clone();
        }
        recipe
    }

    pub(super) fn keeps_folds(&self) -> bool {
        self.input.keep_models == KeepModels::All
    }

    /// The file of the trials needs a search, and a place of its own.
    fn check_trials_file(&self) -> Result<(), RunError> {
        let searches = self.input.pipeline.tuning.is_some();
        let Some(_) = &self.input.search_checkpoint else {
            if searches && has_checkpoint() {
                return Err(
                    "`checkpoint` keeps the folds of the winner of `tuning`, and not the trials before it: \
                     give `search_checkpoint` another file for them"
                        .into(),
                );
            }
            return Ok(());
        };
        if cfg!(target_arch = "wasm32") {
            return Err(RunError::unsupported(
                "a page has no file for the trials of a search: leave out `storage`, or use \
                 Node.js",
            ));
        }
        if !searches && !self.finetuned {
            return Err(
                "`search_checkpoint` keeps the trials of `tuning` or `finetune_params`, and this recipe has none".into(),
            );
        }
        Ok(())
    }
}

fn check_chart_columns(charts: &[DslChartStep], data: &CheckedDataset) -> Result<(), String> {
    let mut colours = charts.iter().filter_map(|chart| chart.column.as_ref());
    match colours.find(|name| !data.metadata.contains_key(name.as_str())) {
        Some(name) => Err(format!(
            "`fold_{name}` shows the folds with the colours of the metadata column `{name}`, \
             which this dataset does not have"
        )),
        None => Ok(()),
    }
}

/// The dataset with a table in place of each series, and the steps of the recipe without those that
/// made these tables. A dataset without series stays as it is, with the recipe.
fn summarize_series(
    recipe: &DslTrainingRecipe,
    data: &CheckedDataset,
    manifest: &N4mManifest,
    at: Place<'_>,
) -> Result<(CheckedDataset, Option<TemplateValue>), String> {
    if !has_series(data, at.source_id) {
        return Ok((data.clone(), None));
    }
    let runtime = configure_methods_runtime_for_source(at.library);
    let _runtime = runtime.map_err(|e| e.to_string())?;
    let made = summarized(data, &json!(recipe.dsl), at.source_id)?;
    let Some((tables, left, without_step)) = made else {
        return Ok((data.clone(), None));
    };
    let mut recipe = recipe.clone();
    recipe.dsl = Deserialize::deserialize(&left).map_err(|e: serde_json::Error| e.to_string())?;
    // Without a step, a series has no table, and only a recipe that does not read it can run.
    let every = without_step.is_empty() || splits_spectra(&recipe, manifest)?;
    let names = tables.sources.iter().map(|source| source.name.to_string());
    let names = names.collect::<Vec<_>>();
    let read = (!every).then(|| sources_before_run(&recipe, manifest, &names));
    let is_read = |name: &String| read.as_ref().is_none_or(|read| read.contains(name));
    match without_step.into_iter().find(|(name, _)| is_read(name)) {
        Some((_, refusal)) => Err(refusal),
        None => Ok((tables, Some(recipe.dsl))),
    }
}

pub(crate) type ScoredRun = (TrainedRun, RunStore);

pub(crate) enum DslFit {
    /// The models of a run with their results, or the rows of a recipe without a model.
    Scored(Box<ScoredRun>),
    /// One fit on every training row, its recipe, and what it did not use.
    Unscored(
        Box<InitialFullRefitPackage>,
        Box<DslTrainingRecipe>,
        Vec<String>,
    ),
    /// The folds of the splitter, before any model.
    Split(FoldSet),
    Chart(Box<Chart>),
    /// The columns of each step, before any fit.
    Columns(Value),
}

/// What the recipe is read for.
#[derive(Clone, Copy)]
enum Purpose<'a> {
    Run,
    Retrain(KeepSteps<'a>),
    /// The folds of its splitter alone.
    Split,
    FoldChart,
    Diagram,
    /// The columns of its steps alone.
    Columns,
}

/// The states that a fit without folds loads, for the graph of its recipe.
pub(crate) type KeepSteps<'a> = &'a dyn Fn(&GraphSpec) -> Result<UnscoredRetrain, String>;

/// Train a recipe with its cross-validation, its selection and its refit. `first` is the model that
/// the run trains again.
pub(crate) fn run_recipe(
    request: &Request,
    written: WrittenRecipe,
    first: Option<&Trained>,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<ScoredRun, RunError> {
    let started = crate::clock::now();
    let start = Start::of(request, Some(written), first)?;
    let name = start.fields["pipeline"]["dsl"]["id"].clone();
    #[cfg(not(target_arch = "wasm32"))]
    let dataset_name = match &start.fields["dataset_name"] {
        Value::Null => json!(start.given.name),
        name => name.clone(),
    };
    let at = Place {
        source_id,
        library,
        run_id,
    };
    let run = || {
        let fit = fit(start, at, Purpose::Run).map_err(of_metric)?;
        let DslFit::Scored(mut run) = fit else {
            unreachable!("the purpose is a run");
        };
        run.1.run.name = name.as_str().unwrap_or_default().to_owned();
        run.1.run.started = started;
        run.1.run.completed = crate::clock::now();
        Ok::<_, RunError>(run)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let run = || crate::run_workspace::kept(run_id, &name, &dataset_name, run);
    Ok(*run()?)
}

/// An error of a metric of the user is the failure of an operator: a call of several recipes goes on
/// without this one.
fn of_metric(error: RunError) -> RunError {
    if error.operator.is_some() || error.unsupported || error.stopped {
        return error;
    }
    let failure = host_metric::failure();
    RunError {
        operator: failure.filter(|failure| error.message.contains(failure.as_str())),
        ..error
    }
}

/// Train a DSL recipe with CV/OOF selection and refit, or fit it once without folds when
/// `keep` is there. Variant `i` of the outcome is pipeline `i` of the ordered expansion.
pub(crate) fn fit_dsl_pipeline(
    request: &Request,
    source_id: &str,
    library: &Path,
    run_id: &str,
    keep: Option<KeepSteps<'_>>,
) -> Result<DslFit, RunError> {
    let at = Place {
        source_id,
        library,
        run_id,
    };
    let purpose = keep.map_or(Purpose::Run, Purpose::Retrain);
    fit(Start::of(request, None, None)?, at, purpose)
}

/// The folds or the steps of a recipe, before its run.
pub(super) fn recipe_chart(
    folds: bool,
    item: &Request,
    written: WrittenRecipe,
    library: &Path,
) -> Result<Chart, RunError> {
    let at = Place {
        source_id: "",
        library,
        run_id: "chart",
    };
    let purpose = match folds {
        true => Purpose::FoldChart,
        false => Purpose::Diagram,
    };
    match fit(Start::of(item, Some(written), None)?, at, purpose)? {
        DslFit::Chart(chart) => Ok(*chart),
        _ => unreachable!("the purpose is a chart"),
    }
}

/// The folds of the first of two splitters on `data`, the dataset of a run after the rules before.
pub(super) fn test_folds(
    start: &Start,
    data: &CheckedDataset,
    recipe: Value,
    at: Place<'_>,
) -> Result<FoldSet, RunError> {
    let mut start = Start {
        dataset: data.clone(),
        warnings: Vec::new(),
        ..start.clone()
    };
    start.fields["pipeline"] = recipe;
    match fit(start, at, Purpose::Split)? {
        DslFit::Split(folds) => Ok(folds),
        _ => unreachable!("the purpose is a split"),
    }
}

/// The columns that each step of a recipe gives, without a fit. The request is the one of a run,
/// or it has `columns` in place of `dataset`: a number, or the number of each source.
pub fn pipeline_columns(
    request: &Request,
    source_id: &str,
    library: &Path,
) -> Result<Value, RunError> {
    let fields = &request.fields;
    let written = read(&fields["pipeline"], fields)?;
    if let Some(columns) = fields.get("columns") {
        if fields.get("dataset").is_some() {
            return Err("pipeline_columns reads `dataset` or `columns`, not both".into());
        }
        let sources = dsl_columns::sources_of(columns)?;
        return columns_of_widths(sources, written.record, source_id, library);
    }
    let at = Place {
        source_id,
        library,
        run_id: "columns",
    };
    match fit(
        Start::of(request, Some(written), None)?,
        at,
        Purpose::Columns,
    )? {
        DslFit::Columns(answer) => Ok(answer),
        _ => unreachable!("the purpose is the columns"),
    }
}

/// The answer for these numbers of columns alone. Nobody knows the rows, the targets or the
/// classes then, and nothing is said of them.
fn columns_of_widths(
    mut sources: Vec<(String, usize)>,
    mut recipe: Value,
    source_id: &str,
    library: &Path,
) -> Result<Value, RunError> {
    let refused = |e: DagMlError| RunError::from(e);
    let mut manifest = methods_manifest(library)?;
    let hosted = read_operators(&mut recipe, &manifest)?;
    let recipe: DslTrainingRecipe = Deserialize::deserialize(&recipe)
        .map_err(|e: serde_json::Error| format!("pipeline_columns with a DSL recipe: {e}"))?;
    let places = recipe.step_places().map_err(refused)?;
    let mut recipe = recipe.without_charts();
    crate::generation::seed_draws(&mut recipe)?;
    let needs = recipe.host_needs().map_err(refused)?;
    manifest.methods.extend(hosted.into_values());
    // The steps read the source beside the one that they fit against.
    let reference = needs.target_source.as_ref().and_then(Value::as_u64);
    if let (Some(at @ 0..=1), 2, "") = (reference, sources.len(), source_id) {
        sources.remove(at as usize);
    }
    if !source_id.is_empty() {
        sources.retain(|(name, _)| name == source_id);
    }
    if sources.is_empty() {
        return Err(format!("`columns` has no source `{source_id}`").into());
    }
    let names = sources.iter().map(|(name, _)| name.clone());
    let names = names.collect::<Vec<_>>();
    let (read, rules, manifest) = graph_for_sources(&recipe, manifest, &needs, &names)?;
    let presence = sources.len() > 1 && needs.fills_missing_sources;
    let sources = sources.into_iter().map(|(name, columns)| match presence {
        // A source that lacks samples has one more column.
        true => (name, ColumnCount::Unknown),
        false => (name, ColumnCount::Exact(columns)),
    });
    let facts = ColumnFacts {
        sources: sources.collect(),
        predictions: ColumnCount::Unknown,
    };
    let _runtime = configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let columns = RecipeColumns::of(&read.graph, &rules, &manifest, &facts)?;
    Ok(columns.answer(&places, &read.steps, &json!(read.choices))?)
}

/// The order of a run: the recipe, its rules on the dataset, the compilation, the training and the
/// results.
fn fit(start: Start, at: Place<'_>, purpose: Purpose<'_>) -> Result<DslFit, RunError> {
    let mut told = Told {
        warnings: start.warnings.clone(),
        notices: Vec::new(),
    };
    let (mut recipe, manifest, data) = ReadRecipe::of(&start, at)?;
    let pair = pair_of(&data, &recipe.needs);
    let asked = at;
    let at = match &pair {
        Some((read, _)) if at.source_id.is_empty() => Place {
            source_id: read,
            ..at
        },
        _ => at,
    };

    let operands = recipe.input.operands.take();
    let mut rows = dsl_dataset_rules::apply(&mut recipe, &manifest, &start, data, at, &mut told)?;
    let features = features_of(&rows, &recipe.needs, at, &mut told)?;

    rows.task.task = match features.dataset.task {
        Some(Task::Classification) => TrainingTask::Classification,
        _ => TrainingTask::Regression,
    };
    let catalog = Catalog::live(manifest, &recipe.needs, rows.task)?;
    let not_given = start.not_given.clone();
    let mut prepared = Prepared::of(&recipe, &rows, &features, &catalog, not_given, &mut told)?;
    let without_folds = matches!(purpose, Purpose::Retrain(_)).then_some(at.library);
    let mut made = prepared.compile(operands, without_folds, &mut told)?;
    host_metric::keep(&recipe.input.pipeline, &made.class_names())?;
    let alone = !has_model(&made.request.graph);
    if alone {
        if let Some(renamed) = held_rows_as_test(&start.dataset)? {
            // No model is validated: these rows are only transformed, as those of the test.
            let start = Start {
                dataset: renamed,
                ..start
            };
            return fit(start, asked, purpose);
        }
    } else {
        check_terminal_role(&made.request, rows.task)?;
    }
    prepared.check(&made, &mut told)?;
    prepared.count_units(&mut made)?;
    prepared.write_recipe(&mut made)?;
    prepared.write_facts(&mut made, &mut told);
    if let Purpose::Run | Purpose::Retrain(_) = purpose {
        prepared.write_dataset(&mut made, &start);
    }
    let reference = pair.as_ref().map(|(_, reference)| reference.as_str());
    let read = prepared.write_sources(&mut made, at, reference);
    if let Some(session) = host::host_session() {
        let seed = made.request.campaign.root_seed.unwrap_or_default();
        let _ = session.run_seed.set((seed, recipe.needs.seeded));
    }
    if let Some(names) = &recipe.input.prediction_names {
        let metadata = &mut made.request.campaign.metadata;
        metadata.insert(dsl_unscored::OUTPUTS.into(), json!(names));
    }

    match purpose {
        Purpose::Diagram => {
            let chart = recipe_diagram(&made.request.graph, features.dataset.len());
            Ok(DslFit::Chart(Box::new(chart)))
        }
        Purpose::Retrain(keep) => fit_once(&recipe, made, keep, at, told),
        Purpose::Columns => {
            let survivors = &made.request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY];
            let (places, steps) = (&recipe.step_places, &made.places.steps);
            let answer = with_columns(&prepared, &made, at.library, |columns| {
                columns.answer(places, steps, &survivors["choices"])
            });
            Ok(DslFit::Columns(answer??))
        }
        Purpose::Split | Purpose::FoldChart => {
            if let Purpose::FoldChart = purpose {
                with_columns(&prepared, &made, at.library, |columns| columns.admit())??;
            }
            if alone {
                return Err("the recipe has no model, and this needs one".into());
            }
            split_rows(&mut made.request, &made.provider, at.library)?;
            let split = made.request.campaign.into_value().split_invocation;
            let folds = split.and_then(|split| split.fold_set);
            let folds = folds.ok_or("the splitter makes no folds")?.into_value();
            if let Purpose::Split = purpose {
                return Ok(DslFit::Split(folds));
            }
            let chart = preview(&features.dataset, folds, &rows.unplaced.test)?;
            Ok(DslFit::Chart(Box::new(chart)))
        }
        Purpose::Run => {
            with_columns(&prepared, &made, at.library, |columns| columns.admit())??;
            let run = train(&start, &prepared, made, read, at, told)?;
            Ok(DslFit::Scored(Box::new(run)))
        }
    }
}

/// The source that the steps read, and the one that a step fits against.
fn pair_of(data: &CheckedDataset, needs: &DslHostNeeds) -> Option<(String, String)> {
    let (read, reference) = paired_sources(data, needs.target_source.as_ref()?)?;
    Some((read.to_owned(), reference.to_owned()))
}

fn features_of(
    rows: &dsl_dataset_rules::RunRows,
    needs: &DslHostNeeds,
    at: Place<'_>,
    told: &mut Told,
) -> Result<Features, String> {
    // The scans of the source are sources of their own.
    let source_id = match rows.scans {
        Some(_) => "",
        None => at.source_id,
    };
    let features = Features::of(&rows.data, source_id, needs.fills_missing_sources)?;
    told.warnings.extend(features.warnings.iter().cloned());
    if !features.columns.is_empty() && needs.target_source.is_some() {
        return Err("`target_source` is the position, 0 or 1, of the source that a step fits against, in a dataset with exactly two sources; the steps read the other source".into());
    }
    Ok(features)
}

/// The dataset with its validation rows named as test rows, when it has any.
fn held_rows_as_test(data: &CheckedDataset) -> Result<Option<CheckedDataset>, String> {
    let held = ["val", "predict"];
    if held
        .iter()
        .all(|part| data.rows.of_partition(part).is_empty())
    {
        return Ok(None);
    }
    let renamed = data.with_partition("val", "test")?;
    renamed.with_partition("predict", "test").map(Some)
}

/// Call `ask` with the numbers of columns that the steps of the recipe give.
fn with_columns<T>(
    prepared: &Prepared<'_>,
    made: &Compiled<'_>,
    library: &Path,
    ask: impl FnOnce(&RecipeColumns<'_>) -> T,
) -> Result<T, String> {
    let (features, catalog) = (prepared.features, prepared.catalog);
    let source = (features.source_id.as_str(), made.provider.feature_count());
    let count = made.targets.len();
    let facts = dsl_columns::facts(&features.columns, source, catalog.task, count);
    let _runtime = configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let (graph, rules) = (&made.request.graph, &made.operators.columns);
    let columns = RecipeColumns::of(graph, rules, &catalog.manifest, &facts)?;
    Ok(ask(&columns))
}

/// Fit every step once on the training rows, without a score.
fn fit_once(
    recipe: &ReadRecipe,
    made: Compiled<'_>,
    keep: KeepSteps<'_>,
    at: Place<'_>,
    mut told: Told,
) -> Result<DslFit, RunError> {
    let Compiled {
        provider,
        mut request,
        ..
    } = made;
    request.campaign.split_invocation = None;
    let names = match &recipe.input.prediction_names {
        Some(names) => names.clone(),
        None => request.options.outputs[0].target_names.clone(),
    };
    let retrain = keep(&request.graph)?;
    let fitted = fit_without_folds(request, &provider, names, retrain, at.library, at.run_id)?;
    told.warnings.extend(provider.unused_input_warnings());
    let (package, recipe) = (Box::new(fitted.package), Box::new(recipe.written()));
    Ok(DslFit::Unscored(package, recipe, told.warnings))
}

/// Train the recipe, and give its results with its models. Without a model, its steps learn from
/// the training rows, and its rows are the result.
fn train(
    start: &Start,
    prepared: &Prepared<'_>,
    made: Compiled<'_>,
    read: Value,
    at: Place<'_>,
    mut told: Told,
) -> Result<ScoredRun, RunError> {
    let Compiled {
        mut provider,
        mut request,
        places,
        ..
    } = made;
    let Place {
        library, run_id, ..
    } = at;
    let (recipe, keeps_folds) = (prepared.recipe, prepared.recipe.keeps_folds());
    let last = request.options.outputs[0].node_id.clone();
    let last = (!has_model(&request.graph)).then_some(last);
    let drawn = prepared.rows.drawn.as_ref();
    let charts = &recipe.input.pipeline.charts;
    let mut steps = request.graph.nodes.iter();
    let scaled = steps.any(|node| node.kind == NodeKind::YTransform);
    let scaled = scaled && charts.iter().any(|chart| chart.chart == "targets");
    let targets = drawn.filter(|_| scaled).map(Rows::targets);
    let nodes = places.charts.iter().flatten();
    let nodes = nodes.flat_map(|place| place.shown.iter().cloned());
    let nodes = nodes.chain(last.clone()).collect();
    let shown = Arc::new(ShownSteps::of(nodes, targets));
    provider.shown = Some(Arc::clone(&shown));
    let written = recipe.written();
    let results = Results {
        start,
        prepared,
        provider: &provider,
        recipe: &written,
        read,
        shown: &shown,
        places: &places.charts,
        library,
        run_id,
    };

    if let Some(last) = last {
        if keeps_folds {
            return Err("`keep_models` is `all`, and the recipe has no model: leave it out".into());
        }
        let fitted = fit_steps(&mut request, &provider, library, run_id)?;
        told.warnings.extend(provider.unused_input_warnings());
        return Ok(results.of_steps(&request, fitted, &last, told)?);
    }
    split_rows(&mut request, &provider, library)?;
    if let Some(names) = &recipe.input.prediction_names {
        if keeps_folds {
            return Err("a run with `prediction_names` has no score and keeps its final model only: leave `keep_models` out".into());
        }
        dsl_unscored::check(names, &request, recipe.needs.searches)?;
        let asked = request.clone();
        let recipe = json!(written);
        let made = dsl_unscored::run(request, &provider, names, &recipe, library, run_id)?;
        told.warnings.extend(provider.unused_input_warnings());
        return Ok(results.of_predictions(&asked, made, names, told)?);
    }
    let training = train_models(prepared, &written, &mut request, &provider, at, &mut told)?;
    Ok(results.of_training(&request.graph, training, told.notices)?)
}

/// The search, the cross-validation and the refits. The request becomes the one of the winner of
/// the search, and the warnings are those of the training.
fn train_models(
    prepared: &Prepared<'_>,
    written: &DslTrainingRecipe,
    request: &mut TrainingRequest,
    provider: &RunProvider,
    at: Place<'_>,
    told: &mut Told,
) -> Result<Training, RunError> {
    let recipe = prepared.recipe;
    if recipe.keeps_folds() {
        request.options.artifacts.cv_artifacts = CvArtifactRetention::Retain;
    }
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    request.validate().map_err(|e| e.to_string())?;
    let study = recipe.input.search_checkpoint.as_ref();
    let (study, notice) = study.map(KeptStudy::open).transpose()?.unzip();
    told.notices.extend(notice.flatten());
    let searched = match &written.tuning {
        Some(_) => {
            let file = study.as_ref().map(KeptStudy::trials_file).transpose()?;
            let (manifest, file) = (&prepared.catalog.manifest, file.as_deref());
            let found = search(request, written, manifest, provider, at.library, file)?;
            *request = found.request.clone();
            Some(found)
        }
        None => None,
    };
    let survivors = request.campaign.metadata.get(DSL_SURVIVORS_METADATA_KEY);
    let unmatched = survivors.and_then(|record| record["warnings"].as_array());
    let unmatched = unmatched.into_iter().flatten().filter_map(Value::as_str);
    told.warnings.extend(unmatched.map(String::from));

    let refit = written.refit.criteria()?;
    let study = study.filter(|_| recipe.finetuned);
    let (winner, others) = with_study(study, || {
        execute_ranked_training(provider, at.library, at.run_id, request, &refit)
    })?;
    let mut training = Training::of(winner, others, request.options.refit);
    let winner = training.winner;
    training.winner = match searched {
        Some(search) => search.describe(winner).map_err(|e| e.to_string())?,
        None => winner,
    };
    if let Some(scans) = &prepared.scans {
        let tested = provider.run_relations().into_iter().skip(1);
        let tested = tested.flat_map(|rows| &rows.records);
        let folds = training.winner.effective_plan.fold_set.as_deref();
        let notices = scans.notices(folds, tested.map(|row| &row.sample_id));
        told.warnings.extend(notices);
    }
    tell_training(
        &mut training.winner,
        prepared,
        std::mem::take(&mut told.warnings),
    )?;
    Ok(training)
}

/// Write in the outcome what the run told, and the test rows that no model can predict.
fn tell_training(
    outcome: &mut TrainingOutcome,
    prepared: &Prepared<'_>,
    warnings: Vec<String>,
) -> Result<(), String> {
    let unplaced = &prepared.rows.unplaced.test;
    if warnings.is_empty() && unplaced.is_empty() {
        return Ok(());
    }
    for (id, reason) in unplaced {
        let id = SampleId::new(id.as_str()).map_err(|e| e.to_string())?;
        let without = &mut outcome.test_rows_without_prediction;
        without.insert(id, reason.clone());
    }
    outcome.warnings.extend(warnings);
    outcome.warnings.sort();
    outcome.warnings.dedup();
    outcome.outcome_fingerprint = outcome.compute_fingerprint().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
#[path = "dsl_pipeline_tests.rs"]
pub(crate) mod tests;
