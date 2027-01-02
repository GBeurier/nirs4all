//! The result of a recipe run, in the results format of DAG-ML: one row for each
//! variant, model, fold and partition, with its samples and its scores. DAG-ML
//! scores; this module arranges.
use std::collections::{BTreeMap, BTreeSet};

use crate::methods::FINAL_MODEL_OF_FOLD;
use crate::pipeline_workflow::dsl_cut_target::CUT_POINTS;
use dag_ml_core::plan::RefitScope;
use dag_ml_core::runtime::VariantValidationPredictions;
use dag_ml_core::{
    branch_name, joins_models, refit_params, step_text, ClassificationProbabilityBlock, FoldId,
    GraphSpec, Matrix, NodeId, NodeSpec, PredictionBlock, PredictionLevel, PredictionPartition,
    PredictionUnitId, RegressionMetricReport, SampleRelationSet, ScoreReportKey, TrainingOutcome,
    VariantId, GROUP_MODELS_METADATA_KEY, UNCOMPARED_ROWS, UNPREDICTED_ROWS,
};
use dag_ml_results::{
    NativePredictionRow, NativeResultsView, ScoreLink, ScoreLinks, ScorePurpose,
    SCORE_LINKS_SCHEMA, SCORE_LINKS_V2_SCHEMA, SCORE_LINKS_V3_SCHEMA,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// The label of the refitted model in `fold_id`.
pub(crate) const REFIT: &str = "final";
/// In the manifest of a run whose one fold is the validation rows of the dataset.
pub(crate) const HELD_OUT: &str = "held_out";
/// The names of the classes of each target, for a classification of several targets. The rows
/// hold the numbers of the classes that have names.
pub(crate) const TARGET_CLASS_NAMES: &str = "target_class_names";
const AVERAGES: [&str; 2] = ["avg", "w_avg"];
/// Signed campaign entry: the seed of the run, who set it, and the seed of each step.
pub(crate) const RANDOM_STATE: &str = "random_state";
/// What `auto_transfer_preproc` compared, in the signed metadata of the pipeline.
pub(crate) const TRANSFER_CHOICE: &str = "transfer_choice";

/// What a run knows beside its signed outcome.
pub(crate) struct RunFacts<'a> {
    pub dataset: &'a str,
    pub task_type: &'a str,
    /// The graph of every variant; the outcome keeps the selected one.
    pub graph: &'a GraphSpec,
    /// The names of all the rows of the dataset, in its order. A run can leave rows out, and
    /// `sample_indices` of the results count them.
    pub sample_ids: Vec<&'a str>,
    /// The rows that the run reads, in the order of the dataset.
    pub rows: &'a SampleRelationSet,
    pub feature_count: usize,
    /// The refits of the other pipelines: those of `top_k`, and the best variant of each other
    /// model that the recipe writes.
    pub others: &'a [TrainingOutcome],
    /// The metadata columns of the dataset, with one value for each of `rows`.
    pub metadata: &'a Value,
    /// The type of the target values, `float32` for a user who gave such numbers.
    pub target_dtype: &'a Value,
    /// The class names of each target by class number, empty when the numbers are the classes.
    pub class_names: Vec<&'a [String]>,
    /// The seeds that the operators of a host received. The outcome has it as a warning.
    pub seed_notice: Option<String>,
    /// Other facts of the run that the user should know.
    pub notices: Vec<String>,
}

struct Arrays<'a> {
    samples: Vec<&'a str>,
    predicted: &'a Matrix,
    truth: &'a Matrix,
    observed: Option<&'a [Vec<bool>]>,
    probabilities: Option<&'a ClassificationProbabilityBlock>,
}

type Reports<'a> = BTreeMap<ScoreReportKey, &'a RegressionMetricReport>;
/// Node, port and variant of a model.
type Scope<'a> = (&'a NodeId, Option<&'a str>, &'a VariantId);

fn role(partition: &PredictionPartition) -> Option<&'static str> {
    match partition {
        PredictionPartition::Train | PredictionPartition::Final => Some("train"),
        PredictionPartition::Validation => Some("val"),
        PredictionPartition::Test => Some("test"),
        _ => None,
    }
}

fn scope(key: &ScoreReportKey) -> Scope<'_> {
    let variant = key.variant_id.as_ref().expect("a keyed report");
    (&key.producer_node, key.producer_port.as_deref(), variant)
}

fn fold(key: &ScoreReportKey) -> Option<&str> {
    key.fold_id.as_ref().map(FoldId::as_str)
}

/// The fold as a row shows it: the name that the user gave, or `fold0`, `fold1`… for the
/// generated folds of a host (`fold:split:campaign:0`), as for those of a native splitter.
fn shown_fold(key: &ScoreReportKey) -> String {
    shown_name(fold(key).unwrap_or(REFIT))
}

pub(crate) fn shown_name(name: &str) -> String {
    let generated = name.strip_prefix("fold:");
    let Some(name) = generated.and_then(|name| name.rsplit(':').next()) else {
        return name.into();
    };
    // `0.inner.fold1` is a fold inside the fold 0.
    let number = name.split('.').next().unwrap_or(name);
    match number.parse::<usize>() {
        Ok(_) => format!("fold{name}"),
        Err(_) => name.into(),
    }
}

/// The mask of a target that has a hidden value.
fn hidden(masks: &Option<Vec<Vec<bool>>>) -> Option<&[Vec<bool>]> {
    let masks = masks.as_deref()?;
    masks.concat().contains(&false).then_some(masks)
}

/// Whether the probabilities are those of the predicted samples, in any order.
fn same_samples(probabilities: &ClassificationProbabilityBlock, block: &PredictionBlock) -> bool {
    let [own, others] = [&probabilities.sample_ids, &block.sample_ids];
    own == others || BTreeSet::from_iter(own) == BTreeSet::from_iter(others)
}

/// Predictions of one model for test rows that have no target to score.
struct UnscoredTest<'a> {
    block: &'a PredictionBlock,
    probabilities: Option<&'a ClassificationProbabilityBlock>,
    /// The model on its training rows.
    model: &'a RegressionMetricReport,
    truth: Matrix,
    observed: Vec<Vec<bool>>,
}

impl UnscoredTest<'_> {
    fn arrays(&self) -> Arrays<'_> {
        let samples = self.block.sample_ids.iter();
        Arrays {
            samples: samples.map(|id| id.as_str()).collect(),
            predicted: &self.block.values,
            truth: &self.truth,
            observed: Some(&self.observed),
            probabilities: self.probabilities,
        }
    }
}

/// The report that a block of the predictions of a variant has, or would have.
fn key_of(variant: &VariantValidationPredictions, block: &PredictionBlock) -> ScoreReportKey {
    ScoreReportKey {
        producer_node: block.producer_node.clone(),
        producer_port: block.producer_port.clone(),
        variant_id: Some(variant.variant_id.clone()),
        partition: block.partition.clone(),
        fold_id: block.fold_id.clone(),
        level: PredictionLevel::Sample,
    }
}

/// The probabilities behind a block of the predictions of a variant.
fn probabilities_of<'a>(
    variant: &'a VariantValidationPredictions,
    block: &PredictionBlock,
) -> Option<&'a ClassificationProbabilityBlock> {
    let mut probabilities = variant.classification_probabilities.iter();
    probabilities.find(|p| {
        p.producer_node == block.producer_node
            && p.producer_port == block.producer_port
            && p.partition == block.partition
            && p.fold_id == block.fold_id
            && same_samples(p, block)
    })
}

fn unscored_tests<'a>(
    outcome: &'a TrainingOutcome,
    others: &'a [TrainingOutcome],
    reports: &Reports<'a>,
) -> BTreeMap<ScoreReportKey, UnscoredTest<'a>> {
    let mut found = BTreeMap::new();
    let members = std::iter::once(outcome).chain(others);
    for variant in members.flat_map(|member| &member.fold_predictions.0) {
        for block in &variant.unscored {
            let key = key_of(variant, block);
            let trained = ScoreReportKey {
                partition: match &block.fold_id {
                    Some(_) => PredictionPartition::Train,
                    None => PredictionPartition::Final,
                },
                ..key.clone()
            };
            if let Some(model) = reports.get(&trained).copied() {
                let (rows, width) = (block.sample_ids.len(), model.target_width);
                // Every outcome has the folds of all the pipelines.
                found.entry(key).or_insert_with(|| UnscoredTest {
                    block,
                    probabilities: probabilities_of(variant, block),
                    model,
                    truth: vec![vec![0.0; width]; rows].into(),
                    observed: vec![vec![false; width]; rows],
                });
            }
        }
    }
    found
}

/// The scored arrays of the run, by the key of their report.
fn scored_arrays(outcome: &TrainingOutcome) -> BTreeMap<ScoreReportKey, Arrays<'_>> {
    let mut found = BTreeMap::new();
    for variant in &outcome.fold_predictions.0 {
        for (block, truth) in variant.predictions.iter().zip(&variant.regression_targets) {
            let arrays = Arrays {
                samples: block.sample_ids.iter().map(|id| id.as_str()).collect(),
                predicted: &block.values,
                truth: &truth.values,
                observed: hidden(&truth.validity_masks),
                probabilities: probabilities_of(variant, block),
            };
            found.insert(key_of(variant, block), arrays);
        }
    }
    let selected = outcome.oof_averages.iter();
    let selected = selected.chain(&outcome.ensemble_averages);
    let selected = selected.map(|average| (&outcome.selected_variant_id, average));
    let others = outcome.variant_oof_averages.iter();
    let others = others.flat_map(|v| v.oof_averages.iter().map(|a| (&v.variant_id, a)));
    let measured = outcome.fold_predictions.0.iter();
    let measured = measured.flat_map(|v| v.oof_averages.iter().map(|a| (&v.variant_id, a)));
    let others = others.chain(measured);
    for (variant, average) in selected.chain(others) {
        let block = &average.predictions;
        let samples = block.unit_ids.iter().map(|unit| match unit {
            PredictionUnitId::Sample(id) => Some(id.as_str()),
            _ => None,
        });
        let Some(samples) = samples.collect() else {
            continue;
        };
        let key = ScoreReportKey {
            producer_node: block.producer_node.clone(),
            producer_port: block.producer_port.clone(),
            variant_id: Some(variant.clone()),
            partition: block.partition.clone(),
            fold_id: block.fold_id.clone(),
            level: block.level,
        };
        let arrays = Arrays {
            samples,
            predicted: &block.values,
            truth: &average.y_true.values,
            observed: hidden(&average.y_true.validity_masks),
            probabilities: average.classification_probabilities.as_ref(),
        };
        found.insert(key, arrays);
    }
    found
}

/// The classes of a classification run. A row stores class numbers: first the
/// trained classes in order, then those that only test rows have.
struct Classes<'a> {
    values: Vec<f64>,
    trained: usize,
    /// Models with a distribution for every fold.
    soft: BTreeSet<Scope<'a>>,
}

impl<'a> Classes<'a> {
    /// `None` when a report has no arrays, or the folds have their own classes. Such a
    /// run keeps its decisions as they are, without probabilities.
    fn of(reports: &'a Reports, arrays: &BTreeMap<ScoreReportKey, Arrays<'_>>) -> Option<Self> {
        let (mut values, mut test) = (Vec::new(), Vec::new());
        let mut soft = BTreeSet::new();
        let mut hard = BTreeSet::new();
        for (key, report) in reports {
            let rows = arrays.get(key)?;
            let own_classes = report.target_domain.is_some() || report.target_width != 1;
            if own_classes {
                return None;
            }
            let test_rows = key.partition == PredictionPartition::Test;
            let labels = if test_rows { &mut test } else { &mut values };
            let truth = rows.truth.iter().flatten().enumerate();
            let seen = |row: usize| rows.observed.is_none_or(|mask| mask[row][0]);
            labels.extend(truth.filter(|(row, _)| seen(*row)).map(|(_, label)| *label));
            // The average of repeated decisions and the final model can have no distribution.
            let vote = key.partition == PredictionPartition::Validation
                && fold(key).is_some_and(|fold| AVERAGES.contains(&fold));
            if rows.probabilities.is_some() {
                soft.insert(scope(key));
            } else if !vote && key.fold_id.is_some() {
                hard.insert(scope(key));
            }
        }
        soft.retain(|model| !hard.contains(model));
        for labels in [&mut values, &mut test] {
            labels.sort_by(f64::total_cmp);
            labels.dedup();
        }
        let trained = values.len();
        test.retain(|label| !values.contains(label));
        values.append(&mut test);
        Some(Self {
            values,
            trained,
            soft,
        })
    }

    fn number(&self, label: f64) -> Result<f64, String> {
        let number = self.values.iter().position(|value| *value == label);
        number
            .map(|number| number as f64)
            .ok_or_else(|| format!("the model answers {label}, which is no class of the target: the run reads the target as classes. If it holds measured values, declare the task `regression` in the dataset"))
    }

    /// The probabilities of `samples`, with the trained classes in their order.
    fn columns(&self, block: &ClassificationProbabilityBlock, samples: &[String]) -> Vec<f64> {
        let rows = block.sample_ids.iter().map(|id| id.as_str());
        let rows = rows.zip(&block.values).collect::<BTreeMap<_, _>>();
        let mut found = Vec::new();
        for sample in samples {
            let row = rows[sample.as_str()];
            for label in &self.values[..self.trained] {
                let column = block.class_labels.iter().position(|other| other == label);
                found.push(column.map_or(0.0, |column| row[column]));
            }
        }
        found
    }

    fn axis(&self, key: &ScoreReportKey, tested: bool, names: &[String]) -> Value {
        let integers = names.is_empty() && self.values.iter().all(|value| value.fract() == 0.0);
        let name = |value: &f64| match names.get(*value as usize) {
            Some(name) => name.clone(),
            None if integers => (*value as i64).to_string(),
            None => value.to_string(),
        };
        let labels = self.values.iter().map(name).collect::<Vec<_>>();
        let (trained, held_out) = labels.split_at(self.trained);
        let (node, port, variant) = scope(key);
        let soft = self.soft.contains(&scope(key));
        let mut axis = json!({
            "schema_version": 1, "producer_node": node, "producer_port": port,
            "variant_id": variant, "label_type": if integers { "int64" } else { "str" },
            "class_labels": (0..self.trained).collect::<Vec<_>>(), "label_names": trained,
            "ensemble": if soft { "mean_probability" } else { "hard_vote" },
        });
        if tested && !held_out.is_empty() {
            axis["schema_version"] = json!(2);
            axis["held_out_label_names"] = json!(held_out);
        }
        axis
    }
}

/// The columns that each model read, by variant, node and fold.
pub(crate) fn widths(widths: Vec<crate::methods::ModelWidth>) -> Value {
    let mut found = json!({});
    for width in widths {
        let variant = width.variant.as_ref().map_or("", |id| id.as_str());
        let fold = width.fold.as_ref().map_or(REFIT, |id| id.as_str());
        found[variant][width.node.as_str()][shown_name(fold)] = json!(width.columns);
    }
    found
}

/// The part of each fold in a `w_avg`, by variant, node, output and partition.
fn fold_weights(given: &Value) -> Result<Value, String> {
    let given = BTreeMap::<String, Vec<dag_ml_core::FoldWeights>>::deserialize(given);
    let mut found = json!({});
    for (variant, given) in given.map_err(|e| e.to_string())? {
        for own in given {
            let role = role(&own.partition).ok_or("the weights of other rows")?;
            let weights = own.weights.iter();
            let weights = weights.map(|(fold, weight)| (shown_name(fold.as_str()), json!(weight)));
            let port = own.producer_port.as_deref().unwrap_or_default();
            found[&variant][own.producer_node.as_str()][port][role] = weights.collect();
        }
    }
    Ok(found)
}

/// The name of a merge that ends a recipe: `mean of PLS, Ridge`, or `Ridge by site` for one
/// model for each group of a metadata column.
fn join_name(node: &NodeSpec, models: &[String]) -> String {
    let mut names = Vec::new();
    for (at, name) in models.iter().enumerate() {
        if models[..at].contains(name) {
            continue;
        }
        let column = node.metadata.get(GROUP_MODELS_METADATA_KEY);
        let count = models.iter().filter(|other| *other == name).count();
        names.push(match (count, column) {
            (1, _) | (_, Some(_)) => name.clone(),
            (count, None) => format!("{count} {name}"),
        });
    }
    let names = names.join(", ");
    match node.metadata.get(GROUP_MODELS_METADATA_KEY) {
        Some(column) => format!("{names} by {}", column.as_str().unwrap_or("group")),
        None => format!("mean of {names}"),
    }
}

/// Name, operator, parameters and seed of a step or of a model. `None` for a join, which has no
/// operator.
pub(crate) fn described(node: &NodeSpec, seed: &Value) -> Option<Value> {
    let reference = match &node.operator {
        Some(Value::String(name)) => name.clone(),
        Some(Value::Object(fields)) => fields.get("class")?.as_str()?.to_owned(),
        _ => return None,
    };
    let given = node.metadata.get("dsl_name").and_then(Value::as_str);
    let short = reference.rsplit(['.', ':']).next().map(str::to_owned);
    let trained = short.as_deref() == Some(crate::methods::host::TRAINED_OPERATOR);
    let file = node.params.get("name").filter(|_| trained);
    let file = file.and_then(Value::as_str);
    let name = given.or(file).map(str::to_owned).or(short);
    let params = node.params.iter();
    let params = params.filter(|(_, value)| **value != crate::methods::host::not_given());
    let params = params.collect::<BTreeMap<_, _>>();
    Some(json!({"name": name, "operator": reference, "params": params, "seed": seed}))
}

/// The name of a residual model, from the join of its base and of its learner: the one of the user,
/// or `Residual_PLS+Ridge`. `None` for another node.
fn residual_name(graph: &GraphSpec, join: &NodeSpec) -> Option<String> {
    let part = |key: &str| {
        let id = join.metadata.get(key)?.as_str()?;
        graph.nodes.iter().find(|node| node.id.as_str() == id)
    };
    let name = |node: &NodeSpec| Some(described(node, &Value::Null)?["name"].as_str()?.to_owned());
    let (base, learner) = (part("residual_base")?, part("residual_learner")?);
    match join.metadata.get("dsl_name") {
        Some(own) => own.as_str().map(str::to_owned),
        None => Some(format!("Residual_{}+{}", name(base)?, name(learner)?)),
    }
}

/// The models of the run: name, operator, parameters and the steps before each one.
pub(crate) fn models<'a>(
    graph: &GraphSpec,
    nodes: impl IntoIterator<Item = &'a NodeId>,
    seeds: &Value,
) -> Map<String, Value> {
    let positions = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (&node.id, i));
    let positions = positions.collect::<BTreeMap<_, _>>();
    let get = |id: &NodeId| positions.get(id).map(|&i| &graph.nodes[i]);
    let operator = |id: &NodeId| described(get(id)?, &seeds[id.as_str()]);
    let mut inputs = BTreeMap::<_, Vec<_>>::new();
    let mut outputs = BTreeMap::<_, Vec<_>>::new();
    for edge in &graph.edges {
        inputs.entry(&edge.target.node_id).or_default().push(edge);
        outputs
            .entry(&edge.source.node_id)
            .or_default()
            .push(&edge.target.node_id);
    }
    let mut residuals = BTreeMap::new();
    for join in &graph.nodes {
        if let Some(id) = join
            .metadata
            .get("residual_learner")
            .and_then(Value::as_str)
        {
            residuals.entry(id).or_insert(join);
        }
    }
    let mut found = Map::new();
    for node in nodes {
        let mut before = BTreeSet::from([node]);
        let mut open = vec![node];
        while let Some(target) = open.pop() {
            for edge in inputs.get(target).into_iter().flatten() {
                if before.insert(&edge.source.node_id) {
                    open.push(&edge.source.node_id);
                }
            }
        }
        let mut steps = before
            .iter()
            .filter_map(|id| positions.get(id))
            .copied()
            .collect::<Vec<_>>();
        steps.sort_unstable();
        let own = get(node);
        // Describe just this model's ancestors, in the order of the recipe.
        let text = own.map(|own| {
            let edges = before.iter().filter_map(|id| inputs.get(id)).flatten();
            let chain = GraphSpec {
                id: graph.id.clone(),
                interface: Default::default(),
                nodes: steps.iter().map(|&i| graph.nodes[i].clone()).collect(),
                edges: edges.copied().cloned().collect(),
                search_space_fingerprint: None,
                metadata: BTreeMap::new(),
            };
            let name = |node: &NodeSpec| Some(operator(&node.id)?["name"].as_str()?.to_owned());
            step_text(&chain, own, &before, &name)
        });
        let steps = steps
            .into_iter()
            .map(|i| &graph.nodes[i].id)
            .filter(|id| *id != node);
        let mut model = operator(node).unwrap_or_else(|| json!({"name": node}));
        if let Some(join) = own.filter(|own| joins_models(own)) {
            let joined = inputs.get(node).into_iter().flatten();
            let joined = joined.filter_map(|edge| operator(&edge.source.node_id));
            let joined = joined.filter_map(|model| model["name"].as_str().map(str::to_owned));
            model = json!({"name": join_name(join, &Vec::from_iter(joined))});
        }
        if let Some(name) = own.and_then(|own| residual_name(graph, own)) {
            model = json!({"name": name});
        }
        // The learner predicts what the base leaves, not the target: it does not take the name.
        let join = residuals.get(node.as_str());
        if let Some(name) = join.and_then(|join| residual_name(graph, join)) {
            model["name"] = json!(format!("{name} (learner)"));
        }
        if let Some(own) = own.and_then(|own| refit_params(&own.metadata)) {
            model["refit_params"] = json!(own);
        }
        model["steps"] = steps.filter_map(operator).collect();
        model["preprocessings"] = json!(text);
        model["branch"] = json!(own.and_then(|own| branch_name(&own.metadata)));
        // The model of a group trains and is exported with those of the other groups.
        let after = outputs.get(node).into_iter().flatten();
        let mut after = after.filter_map(|id| get(id));
        if let Some(join) = after.find(|node| node.metadata.contains_key(GROUP_MODELS_METADATA_KEY))
        {
            model["group_of"] = json!(join.id);
        }
        // A base model of a stack is not a pipeline to compare with the others.
        model["feeds_model"] = json!(outputs.contains_key(node));
        found.insert(node.to_string(), model);
    }
    found
}

/// Every scored row of the run. A stored outcome has no arrays of folds; its fold
/// rows hold their scores only.
pub(crate) fn run_results(
    outcome: &TrainingOutcome,
    facts: &RunFacts<'_>,
) -> Result<NativeResultsView, String> {
    let selected = &outcome.selected_variant_id;
    let mut order = Vec::new();
    let mut reports = Reports::new();
    let mut score_set = outcome.score_set.clone();
    // A report of an average names no pipeline: it is the one of its outcome.
    let mut pipelines = vec![selected; score_set.reports.len()];
    for other in facts.others {
        // Every outcome has the reports of the folds of all the pipelines.
        let pipeline = &other.selected_variant_id;
        let key = |report: &RegressionMetricReport, pipeline: &VariantId| {
            let mut key = report.key();
            key.variant_id.get_or_insert_with(|| pipeline.clone());
            key
        };
        let known = score_set.reports.iter().zip(&pipelines);
        let known = known.map(|(report, pipeline)| key(report, pipeline));
        let known = known.collect::<BTreeSet<_>>();
        let own = other.score_set.reports.iter();
        let own = own.filter(|report| !known.contains(&key(report, pipeline)));
        score_set.reports.extend(own.cloned());
        pipelines.resize(score_set.reports.len(), pipeline);
    }
    for (report, pipeline) in score_set.reports.iter().zip(pipelines) {
        if report.level == PredictionLevel::Sample && role(&report.partition).is_some() {
            let mut key = report.key();
            key.variant_id.get_or_insert_with(|| pipeline.clone());
            order.push(key.clone());
            reports.insert(key, report);
        }
    }
    let unscored = unscored_tests(outcome, facts.others, &reports);
    let keys = unscored.keys().cloned();
    let (folds, finals) = keys.partition::<Vec<_>, _>(|key| key.fold_id.is_some());
    order.extend(folds.into_iter().chain(finals));
    let mut arrays = scored_arrays(outcome);
    for other in facts.others {
        for (key, rows) in scored_arrays(other) {
            arrays.entry(key).or_insert(rows);
        }
    }
    arrays.retain(|key, rows| {
        let report = reports.get(key);
        report.is_some_and(|report| report.row_count == rows.samples.len())
    });
    for (key, test) in &unscored {
        arrays.insert(key.clone(), test.arrays());
    }
    let classification = facts.task_type == "classification";
    let classes = classification
        .then(|| Classes::of(&reports, &arrays))
        .flatten();
    let positions = facts.sample_ids.iter().copied().zip(0_i64..);
    let positions = positions.collect::<BTreeMap<_, _>>();
    let metadata = &outcome.effective_plan.campaign.metadata;
    let random_state = metadata.get(RANDOM_STATE).unwrap_or(&Value::Null);
    let seed = &random_state["seed"];
    // The operators of a host give the seed of each fit: that text replaces the seed of the run.
    let mut notices = Vec::from_iter(facts.seed_notice.clone());
    if notices.is_empty() && random_state["set_by"] == "core" {
        notices.push(format!(
            "the recipe gives no random state; Core set it to {seed}"
        ));
    }
    let fold_set = outcome.effective_plan.fold_set.as_ref();
    if fold_set.is_some_and(|folds| folds.id == dag_ml_core::ALTERNATING_SPLIT_ID) {
        notices.push("the recipe has no splitter; the validation scores come from two folds, which take one training row in two".into());
    }
    notices.extend(facts.notices.iter().cloned());
    let recipe = metadata.get(dag_ml_core::DSL_TRAINING_RECIPE_METADATA_KEY);
    let tuning = recipe.and_then(|recipe| recipe.get("tuning"));
    let tuning = tuning.map(dag_ml_core::DslTuningOptions::deserialize);
    let tuning = tuning.transpose().map_err(|e| e.to_string())?;
    notices.extend(tuning.and_then(|tuning| tuning.rows_notice()));
    let nodes = reports
        .keys()
        .map(|key| &key.producer_node)
        .collect::<BTreeSet<_>>();
    let models = models(facts.graph, nodes, &random_state["steps"]);
    let metric = score_set.selection_metric.clone();
    let metric = metric.unwrap_or_default();
    let mut rows = Vec::new();
    for key in &order {
        let report = reports.get(key).copied();
        let report = report.unwrap_or_else(|| unscored[key].model);
        let name = &models[key.producer_node.as_str()]["name"];
        let context = key.fold_id.is_none().then_some("standalone");
        let mut row = NativePredictionRow {
            dataset: facts.dataset.into(),
            config_name: scope(key).2.to_string(),
            variant_id: scope(key).2.to_string(),
            model_name: name.as_str().unwrap_or_default().into(),
            partition: role(&key.partition).expect("a kept report").into(),
            fold_id: shown_fold(key),
            refit_context: context.unwrap_or_default().into(),
            sample_indices: Vec::new(),
            sample_ids: Some(Vec::new()),
            y_true: Vec::new(),
            y_true_mask: None,
            y_pred: Vec::new(),
            y_proba: Vec::new(),
            y_true_shape: Vec::new(),
            y_pred_shape: Vec::new(),
            y_proba_shape: Vec::new(),
            weights: Vec::new(),
            arrays_present: false,
            scored_rows: None,
            val_score: None,
            test_score: None,
            train_score: None,
            scores: Map::new(),
            score_links: None,
            independent_units: None,
            aggregation: None,
            metric: metric.clone(),
            task_type: facts.task_type.into(),
            target_width: report.target_width as i64,
            target_names: report.target_names.clone(),
        };
        if let Some(rows) = arrays.get(key) {
            // Every row lists its samples in the order of the dataset.
            let order = rows.samples.iter().enumerate();
            let order = order.map(|(at, id)| Some((*positions.get(id)?, at)));
            let order = order.collect::<Option<Vec<_>>>();
            let mut order = order.ok_or("a scored sample is not a row of the dataset")?;
            order.sort_unstable();
            let numbers = |values: &Matrix, observed: Option<&[Vec<bool>]>| {
                let values = order.iter().flat_map(|(_, at)| {
                    let seen = |column| observed.is_none_or(|mask| mask[*at][column]);
                    let values = values[*at].iter().enumerate();
                    values.map(move |(column, value)| seen(column).then_some(*value))
                });
                let values = values.map(|value| match (value, &classes) {
                    (Some(value), Some(classes)) => classes.number(value),
                    (value, _) => Ok(value.unwrap_or_default()),
                });
                values.collect::<Result<Vec<_>, _>>()
            };
            let shape = vec![order.len() as i64, row.target_width];
            row.arrays_present = true;
            let ids = order.iter().map(|(_, at)| rows.samples[*at].to_owned());
            let ids = ids.collect::<Vec<_>>();
            row.sample_indices = order.iter().map(|(index, _)| *index).collect();
            row.y_pred = numbers(rows.predicted, None)?;
            row.y_true = numbers(rows.truth, rows.observed)?;
            row.y_true_shape = shape.clone();
            row.y_pred_shape = shape;
            let mask = |mask: &[Vec<bool>]| {
                let observed = order.iter().flat_map(|(_, at)| &mask[*at]);
                observed.copied().collect()
            };
            row.y_true_mask = rows.observed.map(mask);
            if let Some((classes, block)) = classes.as_ref().zip(rows.probabilities) {
                if classes.soft.contains(&scope(key)) {
                    row.y_proba = classes.columns(block, &ids);
                    row.y_proba_shape = vec![order.len() as i64, classes.trained as i64];
                }
            }
            row.sample_ids = Some(ids);
        }
        link_scores(&mut row, key, &reports);
        rows.push(row);
    }
    let scores = serde_json::to_value(&score_set).map_err(|e| e.to_string())?;
    let masked = rows.iter().any(|row| row.y_true_mask.is_some());
    let read = facts.rows.records.iter().enumerate();
    let read = read.map(|(at, row)| (row.sample_id.as_str(), at));
    let read = read.collect::<BTreeMap<_, _>>();
    // The place in `rows` of each row of the dataset.
    let places = facts.sample_ids.iter().map(|id| read.get(id).copied());
    let places = places.collect::<Vec<_>>();
    let column = |value: fn(&dag_ml_core::SampleRelation) -> Option<String>| {
        let values = places.iter().map(|at| value(&facts.rows.records[(*at)?]));
        let values = values.collect::<Vec<_>>();
        values.iter().any(Option::is_some).then_some(values)
    };
    let columns = facts.metadata.as_object().map(|columns| {
        let columns = columns.iter().map(|(name, cells)| {
            let cells = places.iter().map(|at| at.map(|at| cells[at].clone()));
            (name, cells.collect::<Vec<_>>())
        });
        columns.collect::<BTreeMap<_, _>>()
    });
    let trained = std::iter::once(outcome).chain(facts.others);
    let warnings = trained.clone().flat_map(|member| &member.warnings);
    let warnings = warnings.filter(|text| !notices.contains(text));
    let warnings = warnings.collect::<BTreeSet<_>>();
    let refits = trained.filter(|member| member.refit.requested);
    let refits = Vec::from_iter(refits.map(|member| &member.selected_variant_id));
    let mut manifest = json!({
        "schema_version": 2, "engine": "dag-ml", "run_id": outcome.run_id,
        "selected_variant_id": selected,
        "training_outcome_fingerprint": outcome.outcome_fingerprint,
        "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        "score_links": if masked { SCORE_LINKS_V2_SCHEMA } else { SCORE_LINKS_SCHEMA },
        "run": {
            "dataset": facts.dataset, "pipeline": facts.graph.id,
            "task_type": facts.task_type, "target_dtype": facts.target_dtype, "metric": metric,
            "feature_count": facts.feature_count, "warnings": warnings, "refits": refits,
            "random_state": random_state, "notices": notices,
            "variants": outcome.variant_records, "models": models,
            "node_timings": outcome.node_timings, "searches": searches(outcome),
            "samples": {
                "group": column(|row| row.group_id.as_ref().map(ToString::to_string)),
                "repetition": column(|row| row.origin_sample_id.as_ref()
                    .filter(|origin| **origin != row.sample_id).map(ToString::to_string)),
                "metadata": columns,
            },
        },
    });
    if let Some(choice) = metadata.get(TRANSFER_CHOICE) {
        manifest["run"][TRANSFER_CHOICE] = choice.clone();
    }
    if let Some(points) = metadata.get(CUT_POINTS) {
        manifest["run"][CUT_POINTS] = points.clone();
    }
    let split = outcome.effective_plan.campaign.split_invocation.as_ref();
    if split.is_some_and(|split| split.refit_scope == RefitScope::HoldoutTrain) {
        manifest["run"][HELD_OUT] = json!(true);
    }
    if let Some(weights) = outcome.diagnostics.get(dag_ml_core::FOLD_WEIGHTS) {
        manifest["run"][dag_ml_core::FOLD_WEIGHTS] = fold_weights(weights)?;
    }
    if let Some(models) = outcome.diagnostics.get(FINAL_MODEL_OF_FOLD) {
        manifest["run"][FINAL_MODEL_OF_FOLD] = models.clone();
    }
    if let Some(rows) = outcome.diagnostics.get(UNPREDICTED_ROWS) {
        manifest["run"][UNPREDICTED_ROWS] = rows.clone();
    }
    if outcome.diagnostics.contains_key(UNCOMPARED_ROWS) {
        manifest["run"][UNCOMPARED_ROWS] = json!(true);
    }
    let members = std::iter::once(outcome).chain(facts.others);
    let choices = members
        .clone()
        .filter_map(|member| member.diagnostics.get("choices")?.as_array());
    let choices = Vec::from_iter(choices.flatten().cloned());
    if !choices.is_empty() {
        manifest["run"]["choices"] = Value::Array(choices);
    }
    let failed = members.flat_map(|member| &member.test_rows_without_prediction);
    let failed = failed.collect::<BTreeMap<_, _>>();
    if !failed.is_empty() {
        let failed = failed.iter();
        let failed = failed.map(|(id, reason)| json!({"sample_id": id, "reason": reason}));
        manifest["run"]["test_rows_without_prediction"] = failed.collect();
    }
    if let Some(classes) = &classes {
        let tested = |key: &ScoreReportKey| key.partition == PredictionPartition::Test;
        let axes = reports.keys().map(|key| (scope(key), key));
        let axes = axes.collect::<BTreeMap<_, _>>().into_iter();
        let axes = axes.map(|(model, key)| {
            let tested = reports.keys().any(|k| scope(k) == model && tested(k));
            classes.axis(key, tested, facts.class_names[0])
        });
        manifest["classification_axes"] = axes.collect();
        // The rows hold class numbers. These are the target values that they stand for.
        manifest["run"]["class_values"] = json!(classes.values);
    } else if facts.class_names.len() > 1 {
        // The targets have no common axis, so each one has its own list.
        let numbers = metadata
            .get(crate::pipeline_workflow::dsl_pipeline::CLASS_VALUES)
            .and_then(Value::as_array);
        let numbers = |target: usize| numbers?.get(target)?.as_array();
        let names = facts.class_names.iter().enumerate();
        let text = |number: &Value| match number.as_f64() {
            Some(whole) if whole.fract() == 0.0 => (whole as i64).to_string(),
            _ => number.to_string(),
        };
        let names = names.map(|(target, names)| match numbers(target) {
            Some(numbers) if names.is_empty() => numbers.iter().map(text).collect(),
            _ => names.to_vec(),
        });
        manifest["run"][TARGET_CLASS_NAMES] = json!(names.collect::<Vec<_>>());
    }
    let policy = &outcome.effective_plan.campaign.aggregation_policy;
    if policy.grouping_key.is_some() {
        // One table names the independent unit of each row, and DAG-ML adds the
        // predictions by unit to the rows of the results.
        let ids = rows.iter().flat_map(|row| row.sample_ids.iter().flatten());
        let ids = ids.map(String::as_str).collect::<BTreeSet<_>>();
        let known = facts.rows.records.iter();
        let units = known.filter(|row| ids.contains(row.sample_id.as_str()));
        let units = units.map(|row| {
            (
                row.sample_id.as_str(),
                &row.metadata[dag_ml_core::INDEPENDENT_UNIT_KEY],
            )
        });
        let units = units.collect::<BTreeMap<_, _>>();
        manifest["independent_units"] = json!({"policy": policy, "unit_by_sample": units});
        manifest["score_links"] = json!(SCORE_LINKS_V3_SCHEMA);
    }
    let mut view = NativeResultsView {
        manifest,
        score_set: scores,
        predictions: rows,
    };
    view.attach_independent_units().map_err(|e| e.to_string())?;
    Ok(view)
}

/// The searches of the run, with their optimiser, their trials and their winner: that of
/// `tuning`, or those of `finetune_params` for each fold and for the final model.
fn searches(outcome: &TrainingOutcome) -> Vec<Value> {
    if let Some(tuning) = outcome.diagnostics.get("tuning") {
        let mut search = tuning.clone();
        search["params"] = search["best_params"].take();
        search["score"] = search["best_value"].take();
        search["trials"] = json!(outcome.variant_records);
        let unused = ["best_params", "best_value", "note"];
        if let Some(fields) = search.as_object_mut() {
            fields.retain(|key, _| !unused.contains(&key.as_str()));
        }
        return vec![search];
    }
    let searches = outcome.fold_searches.iter().map(|one| {
        let mut search = json!(one);
        if let Value::Object(optimizer) = search["optimizer"].take() {
            for (key, value) in optimizer {
                search[key] = value;
            }
        }
        if let Some(fields) = search.as_object_mut() {
            fields.remove("optimizer");
        }
        search
    });
    searches.collect()
}

/// The scores of the three partitions beside the row, each with the report that has it.
/// The refitted model has no validation rows: it shows the CV score of its variant.
fn link_scores(row: &mut NativePredictionRow, key: &ScoreReportKey, reports: &Reports<'_>) {
    use PredictionPartition::{Final, Test, Train, Validation};
    let at = |partition: PredictionPartition, fold_id: Option<FoldId>| {
        let key = ScoreReportKey {
            partition,
            fold_id,
            ..key.clone()
        };
        reports.get(&key).copied()
    };
    // The report of a model with one fold, of which there is no average.
    let only = |partition: PredictionPartition| {
        let of_fold =
            |key: &ScoreReportKey| fold(key).is_some_and(|name| !AVERAGES.contains(&name));
        // The key orders reports by model, port, variant and partition before fold.
        let first = ScoreReportKey {
            partition: partition.clone(),
            fold_id: None,
            ..key.clone()
        };
        let matching = reports
            .range(first..)
            .take_while(|(other, _)| scope(other) == scope(key) && other.partition == partition);
        let mut folds = matching.filter(|(other, _)| of_fold(other));
        let (_, report) = folds.next()?;
        folds.next().is_none().then_some(*report)
    };
    let average = fold(key).is_some_and(|name| AVERAGES.contains(&name));
    let own = |partition: PredictionPartition| {
        let found = at(partition.clone(), key.fold_id.clone());
        found.or_else(|| average.then(|| only(partition)).flatten())
    };
    let refit = key.fold_id.is_none();
    let train = own(if refit { Final } else { Train });
    let val = if refit {
        let named = |fold: &str| at(Validation, FoldId::new(fold).ok());
        named("avg")
            .or_else(|| named("macro"))
            .or_else(|| only(Validation))
    } else {
        at(Validation, key.fold_id.clone())
    };
    let link = |role: &str, report: Option<&RegressionMetricReport>| {
        let selection = role == "val" && (refit || fold(key) == Some("macro"));
        let purpose = match selection {
            true => ScorePurpose::ModelSelection,
            false => ScorePurpose::Measurement,
        };
        report.map(|report| ScoreLink {
            report: report.key(),
            purpose,
        })
    };
    let test = own(Test);
    for (role, report) in [("train", train), ("val", val), ("test", test)] {
        if let Some(report) = report {
            row.scores.insert(role.into(), json!(report.metrics));
        }
    }
    let score = |report: Option<&RegressionMetricReport>| {
        report.and_then(|report| report.metrics.get(&row.metric).copied())
    };
    (row.train_score, row.val_score, row.test_score) = (score(train), score(val), score(test));
    row.score_links = Some(ScoreLinks {
        train: link("train", train),
        val: link("val", val),
        test: link("test", test),
    });
}

#[cfg(test)]
#[path = "run_result_tests.rs"]
pub(crate) mod tests;
