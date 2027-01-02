//! What a run gives: its results, its fitted models and the charts of its steps.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{
    DslChartPlace, DslChartStep, DslTrainingRecipe, FoldSet, GraphSpec, LineageRecord, NodeId,
    PredictionBlock, RankedTraining, StateBytes, TrainingOutcome, TrainingRequest, TrainingTask,
    VariantId,
};
use dag_ml_results::store::{RunStore, Task};
use serde_json::{json, Value};

use super::dsl_compile::Prepared;
use super::dsl_pipeline::{ScoredRun, Start, Told, KEEP_MODELS};
use super::{pipeline_steps, predictor_package, training_dataset};
use crate::charts::StepCharts;
use crate::methods::{configure_methods_runtime_for_source, host, host_metric, ShownSteps};
use crate::n4a_owner_portable::io_package_provider::RunProvider;
use crate::run_options::{checkpoint_notice, versions};
use crate::run_output::TrainedRun;
use crate::run_store::{run_store, steps_store, unscored_store, RunFacts};
use crate::trained::{Fitted, Trained};

/// The training of the winner, and the refits of other pipelines.
pub(super) struct Training {
    pub winner: TrainingOutcome,
    /// Each one with its rank in the cross-validation.
    pub others: Vec<(usize, TrainingOutcome)>,
    /// The rank of `winner` when the refit of a better pipeline failed.
    pub replaces: Option<usize>,
}

impl Training {
    /// The first pipeline predicts. When its refit failed, it is the next one that has a refit.
    pub(super) fn of(
        mut winner: TrainingOutcome,
        others: Vec<RankedTraining>,
        refits: bool,
    ) -> Self {
        let others = others.into_iter().map(|member| {
            let rank = member.request.options.selection.requested_rank;
            (rank.unwrap_or_default(), member.outcome)
        });
        let mut others = others.collect::<Vec<_>>();
        let next = others.iter().position(|(_, other)| other.refit.requested);
        let next = next.filter(|_| refits && !winner.refit.requested);
        let replaces = next.map(|at| {
            let (rank, next) = others.remove(at);
            others.push((0, std::mem::replace(&mut winner, next)));
            rank
        });
        Self {
            winner,
            others,
            replaces,
        }
    }
}

/// What the results tell beside the training.
pub(super) struct Results<'a> {
    pub start: &'a Start,
    pub prepared: &'a Prepared<'a>,
    pub provider: &'a RunProvider,
    /// The recipe as the user wrote it.
    pub recipe: &'a DslTrainingRecipe,
    /// What new rows must have.
    pub read: Value,
    pub shown: &'a ShownSteps,
    /// The places of the charts of the recipe, for each pipeline.
    pub places: &'a [Vec<DslChartPlace>],
    pub library: &'a Path,
    pub run_id: &'a str,
}

impl Results<'_> {
    fn charts(&self) -> &[DslChartStep] {
        &self.prepared.recipe.input.pipeline.charts
    }

    /// The recipe, and how the run read its dataset.
    fn config(&self) -> Arc<Value> {
        let mut config = self.read.clone();
        config["pipeline"] = json!(self.recipe);
        Arc::new(config)
    }

    /// The names of all the rows of the dataset, in its order. Repetitions that became one row have
    /// the names of their samples.
    fn sample_ids(&self) -> Vec<&str> {
        if self.prepared.rows.scans.is_some() {
            let rows = self.provider.dataset_rows().records.iter();
            return rows.map(|row| row.sample_id.as_str()).collect();
        }
        let names = self.start.dataset.rows.names.iter();
        names.map(|name| name.as_str()).collect()
    }

    /// What every run tells. `recipe` is [`Self::recipe`] as JSON.
    fn facts<'f>(
        &'f self,
        graph: &'f GraphSpec,
        recipe: &'f Value,
        notices: Vec<String>,
    ) -> Result<RunFacts<'f>, String> {
        let runtime = configure_methods_runtime_for_source(self.library);
        let runtime = runtime.map_err(|e| e.to_string())?;
        let dataset = &self.prepared.features.dataset;
        let named = self.prepared.recipe.input.dataset_name.as_deref();
        Ok(RunFacts {
            dataset: named.unwrap_or(&dataset.name),
            dataset_id: String::new(),
            recipe,
            task: Task::Regression,
            graph,
            sample_ids: self.sample_ids(),
            rows: self.provider.dataset_rows(),
            metadata: &dataset.metadata,
            feature_count: self.provider.feature_count(),
            others: &[],
            targets: Vec::new(),
            class_names: Vec::new(),
            scans: None,
            scan_column: self.start.dataset.scans.repetition.as_deref(),
            joins_scans: None,
            widths: self.shown.widths(),
            exclusions: self.shown.exclusions(),
            versions: versions(graph, &runtime).map_err(|e| e.to_string())?,
            seed_notice: host::host_session().and_then(|session| session.notice()),
            notices,
        })
    }

    /// The results are complete: compute their scores.
    fn seal(&self, results: &mut RunStore) {
        results.run.keep_predictions = self.prepared.recipe.input.keep_predictions;
        results.seal_with(&host_metric::kept());
    }

    /// The results and the models of a training.
    pub(super) fn of_training(
        &self,
        graph: &GraphSpec,
        training: Training,
        mut notices: Vec<String>,
    ) -> Result<ScoredRun, String> {
        let Training {
            mut winner,
            others,
            replaces,
        } = training;
        notices.extend(checkpoint_notice());
        let (ranks, mut others): (Vec<_>, Vec<_>) = others.into_iter().unzip();
        let mut results = self.store(graph, &winner, &others, notices)?;
        if let Some(rank) = replaces {
            let warning = told_replacement(&results, &winner, rank);
            results.run.warnings.push(warning);
        }
        // The results have these rows now.
        for member in std::iter::once(&mut winner).chain(&mut others) {
            member.fold_predictions = Default::default();
        }
        self.write_extras(graph, &winner, &mut results)?;
        let charts = self.charts_of(&winner, &mut results)?;
        self.seal(&mut results);

        let (config, id) = (self.config(), format!("package:{}", self.run_id));
        let mut models = vec![trained(&config, winner, id.clone())?];
        for (rank, member) in ranks.into_iter().zip(others) {
            models.push(trained(&config, member, format!("{id}:rank:{rank}"))?);
        }
        let run = TrainedRun {
            models,
            rows: None,
            charts,
        };
        Ok((run, results))
    }

    fn store(
        &self,
        graph: &GraphSpec,
        winner: &TrainingOutcome,
        others: &[TrainingOutcome],
        notices: Vec<String>,
    ) -> Result<RunStore, String> {
        let target_names = winner.outputs.first();
        let target_names = target_names.map(|output| &output.binding.target_names[..]);
        let target_names = target_names.unwrap_or_default();
        let class_names = target_names.iter();
        let class_names =
            class_names.map(|name| self.provider.categories(name).unwrap_or_default());
        let scans = self.prepared.scans.as_ref();
        let recipe = json!(self.recipe);
        let facts = self.facts(graph, &recipe, notices)?;
        let facts = RunFacts {
            dataset_id: training_dataset::fingerprint(winner)?,
            task: match self.prepared.catalog.task {
                TrainingTask::Classification => Task::Classification,
                TrainingTask::Regression => Task::Regression,
            },
            others,
            targets: target_names
                .iter()
                .map(|name| (name.as_str(), None))
                .collect(),
            class_names: class_names.collect(),
            scans: scans.map(|scans| scans.samples(facts.sample_ids.iter().copied())),
            joins_scans: scans.map(|scans| scans.rule.clone()),
            ..facts
        };
        run_store(winner, &facts)
    }

    /// The seeds and the operators of a host, and the rows and the columns that each step gave.
    fn write_extras(
        &self,
        graph: &GraphSpec,
        winner: &TrainingOutcome,
        results: &mut RunStore,
    ) -> Result<(), String> {
        let extra = &mut results.run.extra;
        let parent = training_dataset::parent_of_plan(&winner.effective_plan);
        extra.extend(parent.map(|parent| (training_dataset::PARENT.to_owned(), parent.clone())));
        let plan = &winner.effective_plan;
        extra.extend(training_dataset::given_numbers(plan, &results.samples));
        let shapes = [Some(&winner.selected_variant_id), None];
        let shapes = shapes.map(|variant| self.shown.shapes(variant)).into_iter();
        let shapes = shapes.flatten().collect::<BTreeMap<_, _>>();
        extra.insert("shapes".into(), json!(shapes));
        if self.prepared.recipe.keeps_folds() {
            extra.insert(KEEP_MODELS.into(), json!("all"));
        }
        write_hosts(graph, results)
    }

    fn charts_of(
        &self,
        winner: &TrainingOutcome,
        results: &mut RunStore,
    ) -> Result<Vec<Value>, String> {
        // The pipeline of a choice that won has its number in the names of its nodes.
        let graph = &winner.effective_plan.graph_plan.graph;
        let labels = graph.nodes.iter();
        let mut labels = labels.filter_map(|node| node.metadata.get("dsl_generator_labels"));
        let survivor = labels.find_map(|labels| labels[0].as_str()?.strip_prefix("survivor"));
        let survivor = survivor.and_then(|number| number.parse::<usize>().ok());
        let own = Fits {
            graph,
            folds: winner.effective_plan.fold_set.as_deref(),
            lineage: &winner.lineage,
            variant: &winner.selected_variant_id,
            refitted: winner.refit.requested,
            pipeline: survivor.unwrap_or_default(),
        };
        self.draw(&own, results)
    }

    /// The pictures of the charts of the recipe. The results name the charts.
    fn draw(&self, fits: &Fits<'_>, results: &mut RunStore) -> Result<Vec<Value>, String> {
        let charts = self.charts();
        if !charts.is_empty() {
            let extra = &mut results.run.extra;
            extra.insert("charts".into(), json!(charts));
        }
        let Some(rows) = &self.prepared.rows.drawn else {
            return Ok(Vec::new());
        };
        let runtime = configure_methods_runtime_for_source(self.library);
        let _runtime = runtime.map_err(|e| e.to_string())?;
        let dsl = &self.prepared.rows.dsl;
        let steps = dsl["pipeline"].as_array().or(dsl["steps"].as_array());
        let own = StepCharts {
            rows,
            steps: steps.or(dsl.as_array()).map_or(&[], Vec::as_slice),
            graph: fits.graph,
            folds: fits.folds,
            lineage: fits.lineage,
            variant: Some(fits.variant),
            refitted: fits.refitted,
            shown: self.shown,
        };
        let places = self.places.get(fits.pipeline).into_iter().flatten();
        let (pictures, told) = own.describe_all(charts, places);
        results.run.notices.extend(told);
        Ok(pictures)
    }

    /// The results of a recipe without a model: the rows after its last step.
    pub(super) fn of_steps(
        &self,
        request: &TrainingRequest,
        (variant, lineage): (VariantId, Vec<LineageRecord>),
        last: &NodeId,
        told: Told,
    ) -> Result<ScoredRun, String> {
        let given = self.provider.given_order();
        let rows = pipeline_steps::fitted_rows(self.shown, &variant, last, &given)?;
        let mut results =
            self.without_scores(request, told, |run, facts| steps_store(run, &facts))?;
        let own = Fits {
            graph: &request.graph,
            folds: None,
            lineage: &lineage,
            variant: &variant,
            refitted: true,
            pipeline: 0,
        };
        let charts = self.draw(&own, &mut results)?;
        let run = TrainedRun {
            models: Vec::new(),
            rows: Some(rows),
            charts,
        };
        Ok((run, results))
    }

    /// The results of a model whose outputs, the `names`, have no score.
    pub(super) fn of_predictions(
        &self,
        request: &TrainingRequest,
        (archive, blocks): (StateBytes, Vec<PredictionBlock>),
        names: &[String],
        told: Told,
    ) -> Result<ScoredRun, String> {
        let split = request.campaign.split_invocation.as_ref();
        let folds = split.and_then(|split| split.fold_set.as_deref());
        let mut results = self.without_scores(request, told, |run, facts| {
            let facts = RunFacts {
                targets: names.iter().map(|name| (name.as_str(), None)).collect(),
                ..facts
            };
            unscored_store(&blocks, folds, run, &facts)
        })?;
        self.seal(&mut results);
        let model = Trained {
            config: self.config(),
            outcome: None,
            fitted: Some(Fitted::File(archive)),
            dataset_id: None,
        };
        let run = TrainedRun {
            models: vec![model],
            ..TrainedRun::default()
        };
        Ok((run, results))
    }

    /// The results of `request` that `store` makes. They have no score.
    fn without_scores(
        &self,
        request: &TrainingRequest,
        told: Told,
        store: impl FnOnce(OfRun<'_>, RunFacts<'_>) -> Result<RunStore, String>,
    ) -> Result<RunStore, String> {
        let metadata = &request.campaign.metadata;
        let recipe = json!(self.recipe);
        let facts = RunFacts {
            dataset_id: training_dataset::written(metadata).unwrap_or_default(),
            ..self.facts(&request.graph, &recipe, told.notices)?
        };
        let warnings = told.warnings.into_iter().collect();
        let mut results = store((self.run_id, metadata, warnings), facts)?;
        write_hosts(&request.graph, &mut results)?;
        Ok(results)
    }
}

/// The libraries that ran the steps, and the seeds that they received.
fn write_hosts(graph: &GraphSpec, results: &mut RunStore) -> Result<(), String> {
    if let Some(session) = host::host_session().filter(|session| session.has_hosts()) {
        // The seed of a fit derives from the seed of the run, its step, variant and fold.
        results.run.random_state["fits"] = json!(session.received_seeds());
        let operators = session.operators(graph)?;
        results.run.extra.insert("operators".into(), operators);
    }
    Ok(())
}

/// The name of a run, the metadata of its campaign and its warnings.
type OfRun<'a> = (&'a str, &'a BTreeMap<String, Value>, BTreeSet<String>);

/// The fits that the charts show.
struct Fits<'a> {
    graph: &'a GraphSpec,
    folds: Option<&'a FoldSet>,
    lineage: &'a [LineageRecord],
    variant: &'a VariantId,
    /// Whether there was a final fit.
    refitted: bool,
    /// The place of the pipeline among the choices of the recipe.
    pipeline: usize,
}

fn told_replacement(results: &RunStore, winner: &TrainingOutcome, rank: usize) -> String {
    let node = winner.outputs[0].binding.node_id.as_str();
    let name = results.models.iter().find(|model| model.node == node);
    let name = name.map_or(node, |model| model.name.as_str());
    format!(
        "The refit of the best pipeline failed. `predict` and `export` use `{name}`, number {rank} \
         of the cross-validation, the best one that has a refit."
    )
}

/// One trained pipeline, which predicts and exports by itself when it has fitted models.
fn trained(
    config: &Arc<Value>,
    mut outcome: TrainingOutcome,
    package_id: String,
) -> Result<Trained, String> {
    let of_folds = outcome.execution_bundle.all_fold_models();
    let of_folds = of_folds.map_err(|error| error.to_string())?.is_some();
    let fitted = outcome.refit.requested || of_folds;
    let package = if fitted {
        Some(predictor_package(&mut outcome, package_id)?)
    } else {
        outcome.sign().map_err(|error| error.to_string())?;
        None
    };
    Ok(Trained {
        config: Arc::clone(config),
        outcome: Some(Arc::new(outcome)),
        fitted: package.map(|package| Fitted::Package(Arc::new(package))),
        dataset_id: None,
    })
}
