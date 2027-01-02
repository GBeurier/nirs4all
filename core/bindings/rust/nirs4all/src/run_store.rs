//! The results of a recipe run, as one store of DAG-ML: its rows, its models, the predictions of
//! each fit and what the run chose. DAG-ML scores and reads; this module names and arranges. The
//! numbers stay where the fits wrote them.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::charts::of_run;
use crate::methods::{Exclusion, ModelWidth, FINAL_MODEL_OF_FOLD};
use crate::pipeline_workflow::dsl_cut_target::CUT_POINTS;
use crate::pipeline_workflow::dsl_rows::EXCLUDED_ROWS;
use crate::run_models::{add_choices, models_of, short_hash, Protocol, RunModel};
use dag_ml_core::cv_refit::REFIT_FAILURE;
use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    ClassificationProbabilityBlock, FoldId, FoldSet, FoldWeights, GraphSpec, Matrix, NodeId, Phase,
    PredictionBlock, PredictionPartition, RegressionTargetBlock, SampleId, SampleRelationSet,
    TrainingOutcome, VariantChoice, VariantId, VariantRecord, VariantStatus, FOLD_WEIGHTS,
    UNPREDICTED_ROWS,
};
use dag_ml_data_crate::Codes;
use dag_ml_results::store::{
    Column, Evaluation, Excluded, Failure, Fit, FitState, Fold, Kept, Labels, Model, ModelRole,
    Output, Partition, Places, Predicted, Predictor, Probabilities, Ranked, Refit, RowRole,
    RunHeader, RunStore, Samples, ScanRule, Search, Selection, Step, Target, Task, Trial, Unit,
};
use indexmap::IndexMap;
use nirs4all_io_core::dataset::{self, Cell};
use serde::Deserialize;
use serde_json::{json, Value};

/// Signed campaign entry: the seed of the run, who set it, and the seed of each step.
pub(crate) const RANDOM_STATE: &str = "random_state";
/// What `auto_transfer_preproc` compared, in the signed metadata of the pipeline.
pub(crate) const TRANSFER_CHOICE: &str = "transfer_choice";

/// What a run knows beside its outcome.
pub(crate) struct RunFacts<'a> {
    pub dataset: &'a str,
    pub dataset_id: String,
    pub recipe: &'a Value,
    pub task: Task,
    /// The graph of every variant; the outcome keeps the selected one.
    pub graph: &'a GraphSpec,
    /// The names of all the rows of the dataset, in its order. A run can leave rows out.
    pub sample_ids: Vec<&'a str>,
    /// The rows that the run reads, in the order of the dataset.
    pub rows: &'a SampleRelationSet,
    pub feature_count: usize,
    /// The refits of the other pipelines.
    pub others: &'a [TrainingOutcome],
    /// The metadata columns of the dataset, with one value for each of `rows`.
    pub metadata: &'a IndexMap<String, dataset::Column>,
    /// The targets that the models predict, with their unit.
    pub targets: Vec<(&'a str, Option<String>)>,
    /// The class names of each target by class number, empty when the numbers are the classes.
    pub class_names: Vec<&'a [String]>,
    /// The sample of each row of the dataset, when several rows are scans of one sample.
    pub scans: Option<Codes>,
    /// The metadata column that names the sample of each scan, when `scans` does not.
    pub scan_column: Option<&'a str>,
    /// How these scans give one prediction.
    pub joins_scans: Option<ScanRule>,
    pub widths: Vec<ModelWidth>,
    pub exclusions: Vec<Exclusion>,
    pub versions: BTreeMap<String, String>,
    /// The seeds that the operators of a host received. The outcome has it as a warning.
    pub seed_notice: Option<String>,
    /// Other facts of the run that the user should know.
    pub notices: Vec<String>,
}

impl RunFacts<'_> {
    fn header(&self) -> Result<RunHeader, String> {
        let recipe = dag_ml_core::stable_json_fingerprint(self.recipe);
        Ok(RunHeader {
            dataset: self.dataset.into(),
            dataset_id: self.dataset_id.clone(),
            recipe_id: short_hash(&[&recipe.map_err(|error| error.to_string())?]),
            recipe: self.recipe.clone(),
            task: self.task,
            n_features: self.feature_count,
            joins_scans: self.joins_scans.clone(),
            versions: self.versions.clone(),
            ..RunHeader::default()
        })
    }

    /// The header of a run without a score, as in [`unscored_store`].
    fn unscored_header(
        &self,
        (run_id, metadata, warnings): (&str, &BTreeMap<String, Value>, BTreeSet<String>),
    ) -> Result<RunHeader, String> {
        Ok(RunHeader {
            id: run_id.into(),
            warnings: warnings.into_iter().collect(),
            notices: self
                .seed_notice
                .iter()
                .chain(&self.notices)
                .cloned()
                .collect(),
            extra: BTreeMap::from([(of_run::GRAPH.into(), json!(self.graph))]),
            random_state: metadata.get(RANDOM_STATE).cloned().unwrap_or_default(),
            ..self.header()?
        })
    }
}

/// The name of a fold for a reader: the one that the user gave, or `fold0`, `fold1`… for the
/// generated folds of a host (`fold:split:campaign:0`), as for those of a native splitter.
pub(crate) fn fold_name(name: &str) -> String {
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

/// The places of the rows of each block. The folds of all the models have the same rows, so a
/// list of names is read once.
struct RowPlaces<'a> {
    known: HashMap<&'a str, u32>,
    lists: HashMap<(Partition, Option<u32>), (Vec<SampleId>, Order)>,
}

#[derive(Clone)]
struct Order {
    places: Places,
    /// The line of the block for each place, when the block has another order than the dataset.
    lines: Option<Arc<[usize]>>,
}

impl Order {
    fn sorted(&self, values: &Matrix) -> Matrix {
        match &self.lines {
            Some(lines) => values.at(lines.iter().copied()),
            None => values.clone(),
        }
    }
}

impl RowPlaces<'_> {
    fn place(&self, id: &SampleId) -> Result<u32, String> {
        let place = self.known.get(id.as_str()).copied();
        place.ok_or_else(|| format!("the predicted sample `{id}` is not a row of the dataset"))
    }

    fn of(&mut self, key: (Partition, Option<u32>), ids: &[SampleId]) -> Result<Order, String> {
        if let Some((_, order)) = self.lists.get(&key).filter(|(known, _)| known == ids) {
            return Ok(order.clone());
        }
        let places = ids.iter().map(|id| self.place(id));
        let places = places.collect::<Result<Vec<_>, _>>()?;
        let order = if places.is_sorted() {
            Order {
                places: places.into(),
                lines: None,
            }
        } else {
            let mut lines = Vec::from_iter(0..places.len());
            lines.sort_unstable_by_key(|line| places[*line]);
            Order {
                places: lines.iter().map(|line| places[*line]).collect(),
                lines: Some(lines.into()),
            }
        };
        self.lists.insert(key, (ids.to_vec(), order.clone()));
        Ok(order)
    }
}

/// The measured values, as the blocks of the run show them, and the classes that they name.
struct Measured {
    width: usize,
    values: Vec<f64>,
    seen: Vec<bool>,
}

impl Measured {
    /// The models of the groups have rows of their own, in the same fold.
    fn read(&mut self, columns: &[u32], order: &Order, truth: &RegressionTargetBlock) {
        for (at, place) in order.places.iter().enumerate() {
            let line = order.lines.as_ref().map_or(at, |lines| lines[at]);
            for (own, column) in columns.iter().enumerate() {
                let hidden = truth.validity_masks.as_ref();
                let cell = *place as usize * self.width + *column as usize;
                if hidden.is_none_or(|mask| mask[line][own]) {
                    self.values[cell] = truth.values[line][own];
                    self.seen[cell] = true;
                }
            }
        }
    }

    /// The target values of the classes of a column: first those of the training rows in order,
    /// then those that only test rows have.
    fn classes(&self, column: usize, roles: &[RowRole]) -> Vec<f64> {
        let (mut learned, mut tested) = (Vec::new(), Vec::new());
        for (row, role) in roles.iter().enumerate() {
            let cell = row * self.width + column;
            if self.seen[cell] {
                let labels = match role {
                    RowRole::Test => &mut tested,
                    _ => &mut learned,
                };
                if !labels.contains(&self.values[cell]) {
                    labels.push(self.values[cell]);
                }
            }
        }
        learned.sort_by(f64::total_cmp);
        tested.sort_by(f64::total_cmp);
        tested.retain(|label| !learned.contains(label));
        learned.append(&mut tested);
        learned
    }
}

/// The classes of each target by number, as the values that the models give.
pub(crate) struct Classes(pub Vec<Vec<f64>>);

impl Classes {
    fn number(&self, target: u32, label: f64) -> Result<f64, String> {
        let number = self.0[target as usize].iter().position(|one| *one == label);
        number.map(|number| number as f64).ok_or_else(|| {
            format!("the model answers {label}, which is no class of the target: the run reads the target as classes. If it holds measured values, declare the task `regression` in the dataset")
        })
    }

    /// Whether the labels of these targets are their numbers already.
    fn numbered(&self, targets: &[u32]) -> bool {
        let labels = targets.iter().map(|target| &self.0[*target as usize]);
        labels
            .flat_map(|labels| labels.iter().enumerate())
            .all(|(number, label)| number as f64 == *label)
    }

    /// The classes of a target, by number.
    pub(crate) fn of_target(&self, target: usize) -> &[f64] {
        &self.0[target]
    }

    /// The classes of the target that has the most.
    pub(crate) fn most(&self) -> usize {
        self.0.iter().map(Vec::len).max().unwrap_or_default()
    }

    pub(crate) fn numbers(&self, target: u32, labels: &[f64]) -> Result<Vec<u32>, String> {
        let numbers = labels.iter();
        let numbers = numbers.map(|label| Ok(self.number(target, *label)? as u32));
        numbers.collect()
    }

    /// The labels of class numbers.
    pub(crate) fn labels(&self, numbers: &Matrix) -> Matrix {
        let mut labels = numbers.clone();
        for row in labels.iter_mut() {
            for (value, labels) in row.iter_mut().zip(&self.0) {
                *value = labels[*value as usize];
            }
        }
        labels
    }

    pub(crate) fn of_labels(&self, targets: &[u32], mut values: Matrix) -> Result<Matrix, String> {
        if self.numbered(targets) {
            return Ok(values);
        }
        for row in values.iter_mut() {
            for (value, target) in row.iter_mut().zip(targets) {
                *value = self.number(*target, *value)?;
            }
        }
        Ok(values)
    }

    /// The probabilities with their class numbers. A class that a fold did not learn has no column.
    fn probabilities(
        &self,
        target: u32,
        block: &ClassificationProbabilityBlock,
        order: &Order,
        ids: &[SampleId],
    ) -> Result<Probabilities, String> {
        let classes = self.numbers(target, &block.class_labels)?;
        let values = if block.sample_ids == ids {
            order.sorted(&block.values)
        } else {
            let lines = block.sample_ids.iter().zip(0_usize..);
            let lines = lines.collect::<HashMap<_, _>>();
            let own = ids.iter().map(|id| {
                let line = lines.get(id).copied();
                line.ok_or_else(|| format!("no class probability for the sample `{id}`"))
            });
            let own = Matrix::at(&block.values, own.collect::<Result<Vec<_>, _>>()?);
            order.sorted(&own)
        };
        Ok(Probabilities {
            classes: classes.into(),
            values,
        })
    }
}

/// The class with the highest probability. The first one wins a tie.
pub(crate) fn most_probable(found: &Probabilities) -> Matrix {
    let rows = found.values.iter().map(|row| {
        let mut best = 0;
        for (at, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = at;
            }
        }
        [f64::from(found.classes[best])]
    });
    rows.collect()
}

pub(crate) fn same_producer(
    probabilities: &ClassificationProbabilityBlock,
    block: &PredictionBlock,
) -> bool {
    probabilities.producer_node == block.producer_node
        && probabilities.producer_port == block.producer_port
        && probabilities.partition == block.partition
        && probabilities.fold_id == block.fold_id
        && probabilities.sample_ids.len() == block.sample_ids.len()
}

/// The folds of the run, with the number of the cross-validation that each one is a part of.
fn folds(set: &FoldSet, held_out: bool, rows: &RowPlaces<'_>) -> Result<Vec<Fold>, String> {
    let places = |ids: &[SampleId]| {
        let places = ids.iter().map(|id| rows.place(id));
        let mut places = places.collect::<Result<Vec<_>, _>>()?;
        places.sort_unstable();
        Ok::<Places, String>(places.into())
    };
    let folds = set.folds.iter().map(|fold| {
        Ok(Fold {
            name: fold_name(fold.fold_id.as_str()),
            cv_repetition: fold.repetition(),
            learned: places(&fold.train_sample_ids)?,
            predicted: places(&fold.validation_sample_ids)?,
            held_out,
        })
    });
    folds.collect()
}

/// Texts for all the rows of the dataset. None when no row has one.
pub(crate) fn labels(cells: impl Iterator<Item = Option<String>>) -> Option<Labels> {
    let (mut values, mut codes) = (Vec::new(), Vec::new());
    let mut known = HashMap::new();
    for cell in cells {
        codes.push(match cell {
            None => Labels::NONE,
            Some(text) => *known.entry(text).or_insert_with_key(|text| {
                values.push(text.clone());
                values.len() as u32 - 1
            }),
        });
    }
    (!values.is_empty()).then(|| Labels {
        values: values.into(),
        codes: codes.into(),
    })
}

/// A metadata column, with the type of its values.
pub(crate) fn column(cells: Vec<Option<&Value>>) -> Column {
    let given = || cells.iter().flatten().filter(|cell| !cell.is_null());
    let value = |cell: &Option<&Value>| cell.cloned().unwrap_or_default();
    if given().next().is_some() {
        if given().all(|cell| cell.is_boolean()) {
            return Column::Bool(cells.iter().map(|cell| value(cell).as_bool()).collect());
        }
        if given().all(|cell| cell.is_i64()) {
            return Column::Integer(cells.iter().map(|cell| value(cell).as_i64()).collect());
        }
        if given().all(|cell| cell.is_number()) {
            let numbers = cells.iter().map(|cell| value(cell).as_f64());
            return Column::Number(numbers.map(|cell| cell.unwrap_or(f64::NAN)).collect());
        }
    }
    let text = |cell: &Option<&Value>| match (*cell)? {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    };
    Column::Text(labels(cells.iter().map(text)).unwrap_or_else(|| no_text(cells.len())))
}

/// A metadata column of the dataset for the rows at these places, with the type of its values.
pub(crate) fn metadata_column(given: &dataset::Column, places: &[Option<usize>]) -> Column {
    let cells = || {
        let places = places.iter();
        places.map(move |at| at.map_or(Cell::None, |at| given.cell(at)))
    };
    let given = || cells().filter(|cell| *cell != Cell::None);
    let all = |kind: fn(&Cell) -> bool| given().all(|cell| kind(&cell));
    if given().next().is_some() {
        if all(|cell| matches!(cell, Cell::Bool(_))) {
            let value = |cell| match cell {
                Cell::Bool(value) => Some(value),
                _ => None,
            };
            return Column::Bool(cells().map(value).collect());
        }
        if all(|cell| matches!(cell, Cell::Number(_, true))) {
            let value = |cell| match cell {
                Cell::Number(value, _) => Some(value as i64),
                _ => None,
            };
            return Column::Integer(cells().map(value).collect());
        }
        if all(|cell| matches!(cell, Cell::Number(..))) {
            let value = |cell| match cell {
                Cell::Number(value, _) => value,
                _ => f64::NAN,
            };
            return Column::Number(cells().map(value).collect());
        }
    }
    let text = |cell| match cell {
        Cell::None => None,
        Cell::Text(text) => Some(text.to_string()),
        other => Some(other.json().to_string()),
    };
    Column::Text(labels(cells().map(text)).unwrap_or_else(|| no_text(places.len())))
}

/// A column of texts without a value.
fn no_text(rows: usize) -> Labels {
    Labels {
        values: Arc::default(),
        codes: vec![Labels::NONE; rows].into(),
    }
}

/// A model of the run by its variant and its node.
type Place = (VariantId, NodeId);

struct Builder<'a> {
    facts: &'a RunFacts<'a>,
    store: RunStore,
    rows: RowPlaces<'a>,
    fold_at: HashMap<FoldId, u32>,
    models: HashMap<Place, u32>,
    fits: HashMap<(u32, Option<u32>), usize>,
    targets: HashMap<&'a str, u32>,
}

impl<'a> Builder<'a> {
    fn new(facts: &'a RunFacts<'a>) -> Self {
        let known = facts.sample_ids.iter().copied().zip(0..).collect();
        let targets = facts.targets.iter().zip(0..);
        Self {
            facts,
            store: RunStore::default(),
            rows: RowPlaces {
                known,
                lists: HashMap::new(),
            },
            fold_at: HashMap::new(),
            models: HashMap::new(),
            fits: HashMap::new(),
            targets: targets.map(|((name, _), at)| (*name, at)).collect(),
        }
    }

    fn add_folds(&mut self, set: &FoldSet, held_out: bool) -> Result<(), String> {
        self.store.folds = folds(set, held_out, &self.rows)?;
        let ids = set.folds.iter().map(|fold| fold.fold_id.clone());
        self.fold_at = ids.zip(0..).collect();
        Ok(())
    }

    fn partition(&self, block: &PredictionBlock) -> Option<Partition> {
        let held_out = || self.store.folds.iter().any(|fold| fold.held_out);
        Some(match block.partition {
            PredictionPartition::Train | PredictionPartition::Final => Partition::Train,
            PredictionPartition::Validation if held_out() => Partition::Validation,
            PredictionPartition::Validation => Partition::Cv,
            PredictionPartition::Test => Partition::Test,
            _ => return None,
        })
    }

    /// The partition and the fold of a block. None for the blocks that are no result of the run:
    /// those of the folds inside a fold, and the averages, which the store computes.
    fn place(&self, block: &PredictionBlock) -> Option<(Partition, Option<u32>)> {
        let fold = match &block.fold_id {
            Some(fold) => Some(*self.fold_at.get(fold)?),
            None => None,
        };
        Some((self.partition(block)?, fold))
    }

    /// The targets of a block. None when it predicts something else, such as a correction.
    fn targets(&self, block: &PredictionBlock) -> Option<Vec<u32>> {
        if block.target_names.is_empty() {
            let all = Vec::from_iter(0..self.targets.len() as u32);
            return (all.len() == block.values.width()).then_some(all);
        }
        let names = block.target_names.iter();
        names
            .map(|name| self.targets.get(name.as_str()).copied())
            .collect()
    }

    fn fit(&mut self, model: u32, fold: Option<u32>) -> &mut Fit {
        let fits = &mut self.store.fits;
        let at = *self.fits.entry((model, fold)).or_insert_with(|| {
            fits.push(Fit {
                model,
                fold,
                ..Fit::default()
            });
            fits.len() - 1
        });
        &mut self.store.fits[at]
    }

    /// The output of a model that gives these targets by this port.
    fn output(&mut self, model: u32, port: Option<&str>, targets: Vec<u32>) -> u32 {
        let outputs = &mut self.store.models[model as usize].outputs;
        let found = outputs
            .iter()
            .position(|output| output.name.as_deref() == port && output.targets == targets);
        found.unwrap_or_else(|| {
            outputs.push(Output {
                name: port.map(str::to_owned),
                targets,
            });
            outputs.len() - 1
        }) as u32
    }
}

/// Every block of predictions of the run with the measured values of its rows, when it has some.
fn blocks<'a>(
    members: &[&'a TrainingOutcome],
) -> Vec<(
    &'a VariantId,
    &'a PredictionBlock,
    Option<&'a RegressionTargetBlock>,
    Option<&'a ClassificationProbabilityBlock>,
)> {
    let mut found = Vec::new();
    let mut seen = BTreeSet::new();
    for variant in members.iter().flat_map(|member| &member.fold_predictions.0) {
        let scored = variant.predictions.iter();
        let scored = scored.zip(variant.regression_targets.iter().map(Some));
        let unscored = variant.unscored.iter().map(|block| (block, None));
        for (block, truth) in scored.chain(unscored) {
            // Every outcome has the folds of all the pipelines.
            let (fold, partition) = (&block.fold_id, &block.partition);
            let place = (&block.producer_node, &block.producer_port, partition, fold);
            if seen.insert((&variant.variant_id, place)) {
                let mut probabilities = variant.classification_probabilities.iter();
                let probabilities = probabilities.find(|one| same_producer(one, block));
                found.push((&variant.variant_id, block, truth, probabilities));
            }
        }
    }
    found
}

/// The store of a run: everything that it leaves except its fitted models.
pub(crate) fn run_store(
    outcome: &TrainingOutcome,
    facts: &RunFacts<'_>,
) -> Result<RunStore, String> {
    let members = Vec::from_iter(std::iter::once(outcome).chain(facts.others));
    let campaign = &outcome.effective_plan.campaign;
    let mut builder = Builder::new(facts);
    if let Some(set) = outcome.effective_plan.fold_set.as_deref() {
        let split = campaign.split_invocation.as_ref();
        let held_out = split.is_some_and(|split| split.refit_scope == RefitScope::HoldoutTrain);
        builder.add_folds(set, held_out)?;
    }
    let found = blocks(&members);
    let found = found
        .into_iter()
        .filter_map(|(variant, block, truth, soft)| {
            let place = builder.place(block)?;
            Some((variant, block, truth, soft, place))
        });
    let found = Vec::from_iter(found);

    let records = Records::of(&members);
    let produced = found
        .iter()
        .map(|(variant, block, ..)| (*variant, &block.producer_node));
    let produced = produced.collect::<BTreeSet<_>>();
    builder.add_models(outcome, &records, &produced)?;
    builder.store.samples = builder.samples(&found)?;
    let classes = classes_of(&builder.store.samples);
    for (variant, block, truth, soft, (partition, fold)) in found {
        let model = builder.models[&(variant.clone(), block.producer_node.clone())];
        let Some(targets) = builder.targets(block) else {
            continue;
        };
        let order = builder.rows.of((partition, fold), &block.sample_ids)?;
        let domain = members
            .iter()
            .find_map(|member| own_classes(member, variant, block));
        let output = builder.output(model, block.producer_port.as_deref(), targets.clone());
        let mut predicted = Predicted::default();
        let mut measured = None;
        match &classes {
            // The classes of this fit are its own numbers.
            Some(_) if domain.is_some() => {
                predicted.values = order.sorted(&block.values);
                measured = truth.map(|truth| order.sorted(&seen_values(truth)));
            }
            Some(classes) => {
                predicted.probabilities = soft
                    .filter(|_| targets.len() == 1)
                    .map(|soft| classes.probabilities(targets[0], soft, &order, &block.sample_ids))
                    .transpose()?;
                let decided = classes.of_labels(&targets, order.sorted(&block.values));
                predicted.values = match (&predicted.probabilities, decided) {
                    // The model of a stack can give its probabilities in place of its classes.
                    (Some(soft), Err(_)) => most_probable(soft),
                    (_, decided) => decided?,
                };
            }
            None => predicted.values = order.sorted(&block.values),
        }
        let fit = builder.fit(model, fold);
        fit.classes_id = domain;
        let predictor = fold.map_or(Predictor::Refit, Predictor::Fold);
        builder.store.evaluations.push(Evaluation {
            model,
            output,
            predictor,
            partition,
            rows: order.places,
            measured,
            predicted: Kept::Here(Arc::new(predicted)),
            unpredicted: Vec::new(),
        });
    }
    builder.describe_fits(&members, &records)?;
    builder.explain_missing_rows(&members)?;
    builder.store.selection = builder.selection(outcome);
    builder.searches(outcome, &records);
    builder.header(outcome, &members)?;
    Ok(builder.store)
}

/// The store of a run whose model has outputs that no target measures, such as the risk of a
/// survival model. It has predictions and no score. `run` is its id, the metadata of its campaign and
/// its warnings.
pub(crate) fn unscored_store(
    blocks: &[PredictionBlock],
    set: Option<&FoldSet>,
    run: (&str, &BTreeMap<String, Value>, BTreeSet<String>),
    facts: &RunFacts<'_>,
) -> Result<RunStore, String> {
    let (run_id, metadata, warnings) = run;
    let mut builder = Builder::new(facts);
    if let Some(set) = set {
        builder.add_folds(set, false)?;
    }
    let variant = VariantId::new("variant:one").expect("a valid name");
    let found = blocks.iter().filter_map(|block| {
        let place = builder.place(block)?;
        Some((&variant, block, None, None, place))
    });
    let found = Vec::from_iter(found);
    let node = blocks.first().map(|block| &block.producer_node);
    let random_state = metadata.get(RANDOM_STATE).cloned().unwrap_or_default();
    for model in models_of(facts.graph, node, &random_state["steps"]) {
        let mut made = model.model.clone();
        made.id = short_hash(&[run_id, model.node.as_str()]);
        made.recipe_id = model.recipe_id(&made, &[], &Protocol::of(facts.recipe, None, None));
        made.node = model.node.to_string();
        builder.store.models.push(made);
    }
    builder.store.samples = builder.samples(&found)?;
    for (_, block, _, _, (partition, fold)) in found {
        let order = builder.rows.of((partition, fold), &block.sample_ids)?;
        let targets = Vec::from_iter(0..facts.targets.len() as u32);
        let output = builder.output(0, block.producer_port.as_deref(), targets);
        builder.fit(0, fold);
        let values = order.sorted(&block.values);
        builder.store.evaluations.push(Evaluation {
            model: 0,
            output,
            predictor: fold.map_or(Predictor::Refit, Predictor::Fold),
            partition,
            rows: order.places,
            measured: None,
            predicted: Kept::Here(Arc::new(Predicted {
                values,
                ..Predicted::default()
            })),
            unpredicted: Vec::new(),
        });
    }
    for fit in &mut builder.store.fits {
        let learned = match fit.fold {
            Some(fold) => builder.store.folds[fold as usize].learned.len(),
            None => {
                let roles = builder.store.samples.role.iter();
                roles
                    .filter(|role| matches!(role, RowRole::Train | RowRole::Validation))
                    .count()
            }
        };
        fit.n_learned = learned as u32;
    }
    builder.store.run = facts.unscored_header((run_id, metadata, warnings))?;
    Ok(builder.store)
}

/// The store of a recipe without a model. It has what the run says, and no model. `run` is as in
/// [`unscored_store`].
pub(crate) fn steps_store(
    run: (&str, &BTreeMap<String, Value>, BTreeSet<String>),
    facts: &RunFacts<'_>,
) -> Result<RunStore, String> {
    Ok(RunStore {
        run: facts.unscored_header(run)?,
        ..RunStore::default()
    })
}

/// The values of a block, with NaN for a hidden one.
fn seen_values(truth: &RegressionTargetBlock) -> Matrix {
    let mut values = truth.values.clone();
    if let Some(masks) = &truth.validity_masks {
        for (row, mask) in values.iter_mut().zip(masks) {
            let hidden = row.iter_mut().zip(mask).filter(|(_, seen)| !**seen);
            hidden.for_each(|(value, _)| *value = f64::NAN);
        }
    }
    values
}

/// The fingerprint of the classes that the fit of a block learned by itself.
fn own_classes(
    member: &TrainingOutcome,
    variant: &VariantId,
    block: &PredictionBlock,
) -> Option<String> {
    let report = member.score_set.reports.iter().find(|report| {
        report.target_domain.is_some()
            && report.producer_node == block.producer_node
            && report.fold_id == block.fold_id
            && report.partition == block.partition
            && (report.variant_id.as_ref()).is_none_or(|own| own == variant)
    })?;
    Some(report.target_domain.as_ref()?.state_fingerprint.clone())
}

/// The classes of each target by number. None for a regression.
fn classes_of(samples: &Samples) -> Option<Classes> {
    let targets = samples.targets.iter().map(|target| {
        let numbers = target.classes.as_ref()?;
        let given = target.class_values.clone();
        Some(given.unwrap_or_else(|| (0..numbers.len()).map(|number| number as f64).collect()))
    });
    Some(Classes(targets.collect::<Option<Vec<_>>>()?))
}

/// What the run records of each variant, in the order of the recipe.
struct Records<'a> {
    order: Vec<&'a VariantId>,
    by_id: HashMap<&'a VariantId, &'a VariantRecord>,
}

impl<'a> Records<'a> {
    fn of(members: &[&'a TrainingOutcome]) -> Self {
        let recorded = members.iter().flat_map(|member| &member.variant_records);
        let by_id = recorded
            .clone()
            .map(|record| (&record.variant_id, record))
            .collect();
        let predicted = members.iter().flat_map(|member| &member.fold_predictions.0);
        let ids = recorded.map(|record| &record.variant_id);
        let mut order = Vec::new();
        let mut known = BTreeSet::new();
        for id in ids.chain(predicted.map(|variant| &variant.variant_id)) {
            if known.insert(id) {
                order.push(id);
            }
        }
        Self { order, by_id }
    }
}

type Found<'a> = (
    &'a VariantId,
    &'a PredictionBlock,
    Option<&'a RegressionTargetBlock>,
    Option<&'a ClassificationProbabilityBlock>,
    (Partition, Option<u32>),
);

impl Builder<'_> {
    /// The models of each variant, in the order of the recipe. A variant that failed has its
    /// models too, without predictions.
    fn add_models(
        &mut self,
        outcome: &TrainingOutcome,
        records: &Records<'_>,
        produced: &BTreeSet<(&VariantId, &NodeId)>,
    ) -> Result<(), String> {
        let seeds = &outcome.effective_plan.campaign.metadata.get(RANDOM_STATE);
        let seeds = seeds.map_or(Value::Null, |state| state["steps"].clone());
        let nodes = produced.iter().map(|(_, node)| *node);
        let nodes = nodes.collect::<BTreeSet<_>>();
        let shared = models_of(self.facts.graph, nodes.iter().copied(), &seeds);
        let run = outcome.run_id.as_str();
        let split = outcome.effective_plan.campaign.split_invocation.as_ref();
        let score = outcome.selection.as_ref().map(|one| one.score.as_str());
        let protocol = Protocol::of(self.facts.recipe, split, score);
        // Without a comparison, no record says what each variant chose.
        let plan = outcome.effective_plan.variants.iter();
        let chosen = plan
            .filter(|variant| !records.by_id.contains_key(&variant.variant_id))
            .map(|variant| Ok((&variant.variant_id, variant.param_overrides_by_node()?)))
            .collect::<dag_ml_core::Result<HashMap<_, _>>>()
            .map_err(|error| error.to_string())?;
        for variant in &records.order {
            let record = records.by_id.get(variant).copied();
            let failed = record.filter(|record| record.status == VariantStatus::Failed);
            let own = shared
                .iter()
                .filter(|model| produced.contains(&(*variant, &model.node)));
            let mut own = own.cloned().collect::<Vec<_>>();
            if let (Some(record), true) = (failed, own.is_empty()) {
                own = failed_models(record, &shared);
            }
            let first = self.store.models.len() as u32;
            let numbers = own.iter().map(|model| &model.node).zip(first..);
            let numbers = numbers.collect::<HashMap<_, _>>();
            for model in &own {
                let mut made = match (record, chosen.get(variant)) {
                    (Some(record), _) => model.in_variant(&record.node_params),
                    (None, Some(chosen)) => model.in_variant(chosen),
                    (None, None) => model.model.clone(),
                };
                let inputs = model.inputs.iter().filter_map(|node| numbers.get(node));
                made.inputs = inputs.copied().collect();
                made.id = short_hash(&[run, variant.as_str(), model.node.as_str()]);
                let inputs = made.inputs.iter().filter_map(|at| {
                    let model = self.store.models.get(*at as usize)?;
                    Some(model.recipe_id.clone())
                });
                made.recipe_id = model.recipe_id(&made, &Vec::from_iter(inputs), &protocol);
                made.variant = variant.to_string();
                made.node = model.node.to_string();
                let place = ((*variant).clone(), model.node.clone());
                let at = self.store.models.len() as u32;
                self.models.insert(place, at);
                self.store.models.push(made);
                if let Some(record) = failed {
                    let error = record.error.clone().unwrap_or_default();
                    self.store.failures.push(Failure {
                        model: Some(at),
                        stage: "fold".into(),
                        fold: None,
                        message: error.clone(),
                    });
                }
            }
        }
        add_choices(&mut self.store.models);
        Ok(())
    }

    fn samples(&mut self, found: &[Found<'_>]) -> Result<Samples, String> {
        let facts = self.facts;
        let (count, width) = (facts.sample_ids.len(), facts.targets.len());
        let mut role = vec![RowRole::Unused; count];
        let set = |role: &mut [RowRole], places: &[u32], own: RowRole| {
            places.iter().for_each(|place| role[*place as usize] = own);
        };
        for fold in &self.store.folds {
            set(&mut role, &fold.learned, RowRole::Train);
        }
        for fold in &self.store.folds {
            let own = match fold.held_out {
                true => RowRole::Validation,
                false => RowRole::Train,
            };
            set(&mut role, &fold.predicted, own);
        }
        let mut measured = Measured {
            width,
            values: vec![0.0; count * width],
            seen: vec![false; count * width],
        };
        let mut own_classes = false;
        for (_, block, truth, _, place) in found {
            let order = self.rows.of(*place, &block.sample_ids)?;
            match (place.0, place.1) {
                (Partition::Test, _) => set(&mut role, &order.places, RowRole::Test),
                (Partition::Train, None) => {
                    let kept = |row: &&u32| role[**row as usize] != RowRole::Validation;
                    let rows = Vec::from_iter(order.places.iter().filter(kept).copied());
                    set(&mut role, &rows, RowRole::Train);
                }
                _ => {}
            }
            if let Some((truth, targets)) = truth.zip(self.targets(block)) {
                own_classes |= !targets.is_empty() && truth.values.width() != targets.len();
                if truth.values.width() == targets.len() {
                    measured.read(&targets, &order, truth);
                }
            }
        }
        if own_classes {
            return Err("the measured values of a model have other targets than the run".into());
        }
        let classification = facts.task == Task::Classification;
        let mut targets = Vec::new();
        for (at, (name, unit)) in facts.targets.iter().enumerate() {
            let mut target = Target {
                name: (*name).into(),
                unit: unit.clone(),
                ..Target::default()
            };
            if classification {
                let values = measured.classes(at, &role);
                let names = facts.class_names.get(at).copied().unwrap_or_default();
                let text = |value: &f64| match names.get(*value as usize) {
                    Some(name) => name.clone(),
                    None if value.fract() == 0.0 => (*value as i64).to_string(),
                    None => value.to_string(),
                };
                target.classes = Some(values.iter().map(text).collect());
                let numbered = values.iter().enumerate().all(|(n, v)| n as f64 == *v);
                target.class_values = (!numbered).then_some(values);
            }
            targets.push(target);
        }
        let all = measured.seen.iter().all(|seen| *seen);
        let mut samples = Samples {
            names: facts.sample_ids.iter().map(|id| id.to_string()).collect(),
            role,
            targets,
            measured: Matrix::new(measured.values, count).ok_or("the targets have no rows")?,
            mask: (!all).then(|| measured.seen.into()),
            ..Samples::default()
        };
        if let Some(classes) = classes_of(&samples) {
            for column in 0..width {
                let labels = &classes.0[column];
                for row in samples.measured.iter_mut() {
                    let number = labels.iter().position(|label| *label == row[column]);
                    row[column] = number.unwrap_or_default() as f64;
                }
            }
        }
        // The place in `facts.rows` of each row of the dataset.
        let read = facts.rows.records.iter().enumerate();
        let read = read.map(|(at, row)| (row.sample_id.as_str(), at));
        let read = read.collect::<HashMap<_, _>>();
        let places = facts.sample_ids.iter().map(|id| read.get(id).copied());
        let places = places.collect::<Vec<_>>();
        let own = |value: fn(&dag_ml_core::SampleRelation) -> Option<String>| {
            labels(places.iter().map(|at| value(&facts.rows.records[(*at)?])))
        };
        samples.group = own(|row| row.group_id.as_ref().map(ToString::to_string));
        samples.origin = own(|row| {
            let origin = row.origin_sample_id.as_ref();
            let origin = origin.filter(|origin| **origin != row.sample_id);
            origin.map(ToString::to_string)
        });
        for (name, cells) in facts.metadata {
            if facts.scan_column == Some(name) {
                // A row that names no sample is one sample.
                let texts = cells.texts();
                let own = places.iter().zip(&facts.sample_ids).map(|(at, id)| {
                    let text = at.and_then(|at| texts.text(at));
                    Some(text.unwrap_or(id).to_owned())
                });
                samples.sample = labels(own);
            }
            let cells = metadata_column(cells, &places);
            samples.metadata.push((name.clone(), cells));
        }
        if let Some(scans) = &facts.scans {
            let own = (0..count).map(|row| scans.text(row).map(str::to_owned));
            samples.sample = labels(own);
        }
        Ok(samples)
    }

    /// What the run chose. A variant stands for its model that predicts: the one that no other
    /// model of the variant reads.
    fn selection(&self, outcome: &TrainingOutcome) -> Option<Selection> {
        let record = outcome.selection.as_ref()?;
        let models = &self.store.models;
        let read = models.iter().flat_map(|model| &model.inputs);
        let read = read.copied().collect::<BTreeSet<_>>();
        let candidates = (0..)
            .zip(models)
            .filter(|(at, model)| model.role == ModelRole::Candidate && !read.contains(at));
        let of_variant = candidates.map(|(at, model)| (model.variant.as_str(), at));
        let of_variant = of_variant.collect::<HashMap<_, _>>();
        let model = |variant: &VariantId| of_variant.get(variant.as_str()).copied();
        let ranked = record.ranked.iter().filter_map(|one| {
            Some(Ranked {
                model: model(&one.variant_id)?,
                value: one.value,
            })
        });
        let ranked = ranked.collect::<Vec<_>>();
        let excluded = record.excluded.iter().filter_map(|one| {
            Some(Excluded {
                model: model(&one.variant_id)?,
                reason: one.reason.clone(),
            })
        });
        let refits = record.refits.iter().filter_map(|one| {
            Some(Refit {
                model: model(&one.variant_id)?,
                selected_by: one.selected_by.clone(),
            })
        });
        let refits = refits.collect::<Vec<_>>();
        let first = refits.first().map(|refit| refit.model);
        let validated = self.store.folds.iter();
        let validated = validated.flat_map(|fold| fold.predicted.iter());
        let validated = validated.collect::<BTreeSet<_>>().len();
        let kept = outcome.execution_bundle.all_fold_models();
        let folds_answer = kept.is_ok_and(|kept| kept.is_some());
        Some(Selection {
            score: record.score.clone(),
            objective: Some(record.objective),
            unit: match outcome
                .effective_plan
                .campaign
                .aggregation_policy
                .selection_metric_level
            {
                dag_ml_core::PredictionLevel::Group => Unit::Sample,
                _ => Unit::Scan,
            },
            scales: record.scales.clone(),
            excluded: excluded.collect(),
            common_rows: (record.common_rows < validated).then_some(record.common_rows as u32),
            chosen: first.or(ranked.first().map(|one| one.model)),
            // The models of its folds can predict without a refit.
            effective: model(&outcome.selected_variant_id).filter(|own| {
                let mut fits = self.store.fits.iter();
                folds_answer
                    || fits.any(|fit| {
                        (fit.model, fit.fold) == (*own, None) && fit.state == FitState::Completed
                    })
            }),
            ranked,
            refits,
        })
    }

    /// The rows, the columns, the time and the parameters of each fit, and those that failed.
    fn describe_fits(
        &mut self,
        members: &[&TrainingOutcome],
        records: &Records<'_>,
    ) -> Result<(), String> {
        let learned = |role: &RowRole| matches!(role, RowRole::Train);
        let learned = self
            .store
            .samples
            .role
            .iter()
            .copied()
            .filter(learned)
            .count() as u32;
        for fit in &mut self.store.fits {
            fit.n_learned = match fit.fold {
                Some(fold) => self.store.folds[fold as usize].learned.len() as u32,
                None => learned,
            };
        }
        // A step that no choice changes is fitted once for all the variants.
        let same =
            |one: &Option<VariantId>, own: &VariantId| one.as_ref().is_none_or(|one| one == own);
        for width in &self.facts.widths {
            let fold = match &width.fold {
                Some(fold) => match self.fold_at.get(fold) {
                    Some(fold) => Some(*fold),
                    None => continue,
                },
                None => None,
            };
            for ((variant, node), model) in &self.models {
                if *node != width.node || !same(&width.variant, variant) {
                    continue;
                }
                if let Some(fit) = self.fits.get(&(*model, fold)) {
                    let fit = &mut self.store.fits[*fit];
                    fit.n_features = Some(width.columns as u32);
                    fit.n_learned = width.rows as u32;
                }
            }
        }
        // The rows that a filter removes by their metadata leave the run before the folds.
        let metadata = members
            .first()
            .map(|first| &first.effective_plan.campaign.metadata);
        let before = metadata.and_then(|metadata| metadata.get(EXCLUDED_ROWS));
        let before = before
            .and_then(Value::as_object)
            .map_or(0, |rows| rows.len());
        let taken = self.facts.exclusions.iter();
        let taken = taken.map(|one| ((&one.variant, &one.node, &one.fold), one.rows as u32));
        let taken = taken.collect::<BTreeMap<_, _>>();
        for ((variant, node), model) in &self.models {
            if let Some(fit) = self.fits.get(&(*model, None)) {
                self.store.fits[*fit].n_excluded = before as u32;
            }
            // Each step takes its rows out of those that the steps before it kept.
            let steps = steps_before(self.facts.graph, node);
            for ((own, step, fold), rows) in &taken {
                let fold = fold.as_ref().map(|fold| self.fold_at.get(fold));
                let place = match fold {
                    Some(None) => continue,
                    fold => (*model, fold.flatten().copied()),
                };
                if let Some(fit) = self.fits.get(&place) {
                    if steps.contains(step) && same(own, variant) {
                        self.store.fits[*fit].n_excluded += rows;
                    }
                }
            }
        }
        for member in members {
            let selected = &member.selected_variant_id;
            for timing in &member.node_timings.0 {
                let variant = timing.variant_id.as_ref().unwrap_or(selected);
                let model = self.models.get(&(variant.clone(), timing.node_id.clone()));
                let fold = timing.fold_id.as_ref().map(|fold| self.fold_at.get(fold));
                let fold = match (timing.phase, fold) {
                    (Phase::Refit, _) => Some(None),
                    (_, Some(Some(fold))) => Some(Some(*fold)),
                    _ => None,
                };
                if let Some((model, fold)) = model.zip(fold) {
                    if let Some(fit) = self.fits.get(&(*model, fold)) {
                        let seconds = timing.elapsed_ns as f64 * 1e-9;
                        *self.store.fits[*fit].seconds.get_or_insert(0.0) += seconds;
                    }
                }
            }
            if let Some(weights) = member.diagnostics.get(FOLD_WEIGHTS) {
                let weights = BTreeMap::<VariantId, Vec<FoldWeights>>::deserialize(weights);
                for (variant, own) in weights.map_err(|e| e.to_string())? {
                    own.iter().for_each(|one| self.weigh(&variant, one));
                }
            }
            if let Some(error) = member
                .diagnostics
                .get(REFIT_FAILURE)
                .and_then(Value::as_str)
            {
                let own = self.models.iter().filter(|((id, _), _)| id == selected);
                let own = own.map(|(_, model)| *model).collect::<BTreeSet<_>>();
                for model in own {
                    self.fit(model, None).state = FitState::Failed(error.into());
                    self.store.failures.push(Failure {
                        model: Some(model),
                        stage: "refit".into(),
                        fold: None,
                        message: error.into(),
                    });
                }
            }
            for search in &member.fold_searches {
                let model = self.models.get(&(selected.clone(), search.node_id.clone()));
                let fold = search.fold_id.as_ref().map(|fold| self.fold_at.get(fold));
                let fold = match fold {
                    Some(None) => continue,
                    fold => fold.flatten().copied(),
                };
                if let Some(fit) = model.and_then(|model| self.fits.get(&(*model, fold))) {
                    self.store.fits[*fit].params = search.params.clone();
                }
            }
        }
        let failed = self.store.models.iter().zip(0..);
        let failed = failed.filter_map(|(model, at)| {
            let record = records.by_id.get(&VariantId::new(&model.variant).ok()?)?;
            (record.status == VariantStatus::Failed).then(|| (at, record.error.clone()))
        });
        for (model, error) in failed.collect::<Vec<_>>() {
            if !self.fits.keys().any(|(other, _)| *other == model) {
                self.fit(model, None).state = FitState::Failed(error.unwrap_or_default());
            }
        }
        let place = |fit: &Fit| (fit.model, fit.fold.is_none(), fit.fold);
        self.store.fits.sort_by_key(place);
        self.fits.clear();
        Ok(())
    }

    fn weigh(&mut self, variant: &VariantId, own: &FoldWeights) {
        let place = (variant.clone(), own.producer_node.clone());
        let Some(model) = self.models.get(&place).copied() else {
            return;
        };
        for (fold, weight) in &own.weights {
            let fold = self.fold_at.get(fold).copied();
            let Some(fit) = fold.and_then(|fold| self.fits.get(&(model, Some(fold)))) else {
                continue;
            };
            let fit = &mut self.store.fits[*fit];
            match own.partition {
                PredictionPartition::Test => fit.weight_test = Some(*weight),
                PredictionPartition::TrainPool => fit.weight_train = Some(*weight),
                _ => {}
            }
        }
    }

    /// The reason of each row that an evaluation does not have.
    fn explain_missing_rows(&mut self, members: &[&TrainingOutcome]) -> Result<(), String> {
        let failed = members
            .iter()
            .flat_map(|one| &one.test_rows_without_prediction);
        let failed = failed.map(|(id, reason)| Ok((self.rows.place(id)?, reason.clone())));
        let failed = failed.collect::<Result<BTreeMap<_, _>, String>>()?;
        for row in failed.keys() {
            self.store.samples.role[*row as usize] = RowRole::Test;
        }
        let groups = members
            .iter()
            .any(|member| member.diagnostics.contains_key(UNPREDICTED_ROWS));
        if groups {
            self.add_folds_without_group();
        }
        for one in &mut self.store.evaluations {
            if one.partition == Partition::Test {
                let missing = failed.iter().filter(|(row, _)| !one.rows.contains(row));
                one.unpredicted = missing.map(|(row, why)| (*row, why.clone())).collect();
            }
            let Predictor::Fold(fold) = one.predictor else {
                continue;
            };
            let expected = &self.store.folds[fold as usize].predicted;
            let own = matches!(one.partition, Partition::Cv | Partition::Validation);
            if own && expected.len() != one.rows.len() {
                let why = match groups {
                    true => "the training rows of this fold have no row of its group",
                    false => "the model gives no prediction for it",
                };
                let missing = expected
                    .iter()
                    .filter(|row| one.rows.binary_search(row).is_err());
                one.unpredicted = missing.map(|row| (*row, why.to_owned())).collect();
            }
        }
        Ok(())
    }

    /// A fold can validate only rows of groups that it does not train. The join of the models of the
    /// groups then predicts no row of this fold, and the fold is not a missing one.
    fn add_folds_without_group(&mut self) {
        let store = &mut self.store;
        let mut whole = BTreeMap::<_, (usize, BTreeSet<u32>)>::new();
        for (at, one) in store.evaluations.iter().enumerate() {
            let model = &store.models[one.model as usize];
            let joins = model.inputs.iter();
            let joins = joins.map(|own| &store.models[*own as usize]);
            if let (Partition::Cv, Predictor::Fold(fold)) = (one.partition, one.predictor) {
                if model.group.is_none() && joins.clone().any(|own| own.group.is_some()) {
                    let known = whole.entry((one.model, one.output));
                    known.or_insert((at, BTreeSet::new())).1.insert(fold);
                }
            }
        }
        for (at, known) in whole.into_values() {
            let like = store.evaluations[at].clone();
            let Kept::Here(predicted) = &like.predicted else {
                continue;
            };
            let probabilities = predicted.probabilities.as_ref();
            let predicted = Arc::new(Predicted {
                probabilities: probabilities.map(|own| Probabilities {
                    classes: own.classes.clone(),
                    values: Matrix::default(),
                }),
                ..Predicted::default()
            });
            let folds = (0..).zip(&store.folds);
            let folds = folds.filter(|(at, fold)| !fold.held_out && !known.contains(at));
            store.evaluations.extend(folds.map(|(fold, _)| Evaluation {
                predictor: Predictor::Fold(fold),
                rows: Vec::new().into(),
                measured: like.measured.as_ref().map(|_| Matrix::default()),
                predicted: Kept::Here(predicted.clone()),
                ..like.clone()
            }));
        }
    }

    /// The searches of the run: that of `tuning`, or those of `finetune_params` for each fold and
    /// for the refit.
    fn searches(&mut self, outcome: &TrainingOutcome, records: &Records<'_>) {
        let operator = |choice: &VariantChoice| match choice.operator.as_ref()? {
            Value::String(name) => Some(name.clone()),
            other => Some(other.to_string()),
        };
        let trial = |record: &VariantRecord, model: Option<u32>| Trial {
            model,
            operators: record.choices.iter().filter_map(operator).collect(),
            state: match record.status {
                VariantStatus::Failed => "failed",
                VariantStatus::Pruned => "pruned",
                _ => "completed",
            }
            .into(),
            params: record.params.clone(),
            score: record.score,
            seconds: record.elapsed_ns.map(|time| time as f64 * 1e-9),
            error: record.error.clone(),
        };
        if let Some(search) = outcome.diagnostics.get("tuning").and_then(Value::as_object) {
            let used = ["best_params", "best_value", "note", "metric"];
            let optimizer = search
                .iter()
                .filter(|(key, _)| !used.contains(&key.as_str()));
            let best = search.get("best_params").and_then(Value::as_object);
            let trials = records.order.iter().filter_map(|id| records.by_id.get(id));
            let model_of = |id: &VariantId| {
                let mut models = self.store.models.iter();
                let own = models.position(|one| one.variant == id.as_str());
                own.map(|at| at as u32)
            };
            // The model of the run has the parameters of the best trial, and no name of a trial.
            let won = search.get("best_trial").and_then(Value::as_u64);
            let won = won.and_then(|at| outcome.variant_records.get(at as usize));
            let chosen = self.store.selection.as_ref().and_then(|own| own.chosen);
            let model = |one: &VariantRecord| {
                let won = won.is_some_and(|won| won.variant_id == one.variant_id);
                model_of(&one.variant_id).or(chosen.filter(|_| won))
            };
            self.store.searches.push(Search {
                model: None,
                fold: None,
                metric: search
                    .get("metric")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .into(),
                optimizer: optimizer
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                params: best
                    .into_iter()
                    .flatten()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
                score: search.get("best_value").and_then(Value::as_f64),
                trials: trials.map(|one| trial(one, model(one))).collect(),
            });
            return;
        }
        for search in &outcome.fold_searches {
            let place = (outcome.selected_variant_id.clone(), search.node_id.clone());
            let fold = search.fold_id.as_ref().map(|fold| self.fold_at.get(fold));
            // A search inside a fold of a stack has no fold of the run.
            if matches!(fold, Some(None)) {
                continue;
            }
            let metric = search.optimizer.get("metric").and_then(Value::as_str);
            self.store.searches.push(Search {
                model: self.models.get(&place).copied(),
                fold: fold.flatten().copied(),
                metric: metric.unwrap_or_default().into(),
                optimizer: search.optimizer.clone(),
                params: search.params.clone(),
                score: Some(search.score),
                trials: search.trials.iter().map(|one| trial(one, None)).collect(),
            });
        }
    }

    fn header(
        &mut self,
        outcome: &TrainingOutcome,
        members: &[&TrainingOutcome],
    ) -> Result<(), String> {
        let facts = self.facts;
        let plan = &outcome.effective_plan;
        let metadata = &plan.campaign.metadata;
        let random_state = metadata.get(RANDOM_STATE).cloned().unwrap_or_default();
        // The operators of a host give the seed of each fit: that text replaces the seed of the run.
        let mut notices = Vec::from_iter(facts.seed_notice.clone());
        if notices.is_empty() && random_state["set_by"] == "core" {
            notices.push(format!(
                "the recipe gives no random state; Core set it to {}",
                random_state["seed"]
            ));
        }
        let folds = plan.fold_set.as_ref();
        if folds.is_some_and(|folds| folds.id == dag_ml_core::ALTERNATING_SPLIT_ID) {
            notices.push("the recipe has no splitter; the validation scores come from two folds, which take one training row in two".into());
        }
        notices.extend(facts.notices.iter().cloned());
        let recipe = metadata.get(dag_ml_core::DSL_TRAINING_RECIPE_METADATA_KEY);
        let tuning = recipe.and_then(|recipe| recipe.get("tuning"));
        let tuning = tuning.map(dag_ml_core::DslTuningOptions::deserialize);
        let tuning = tuning.transpose().map_err(|e| e.to_string())?;
        notices.extend(tuning.and_then(|tuning| tuning.rows_notice()));
        let warnings = members.iter().flat_map(|member| &member.warnings);
        let warnings = warnings.filter(|text| !notices.contains(text)).cloned();
        let warnings = warnings.collect::<BTreeSet<_>>();
        let mut extra = BTreeMap::new();
        for key in [TRANSFER_CHOICE, CUT_POINTS] {
            extra.extend(
                metadata
                    .get(key)
                    .map(|found| (key.to_owned(), found.clone())),
            );
        }
        for key in [FINAL_MODEL_OF_FOLD, UNPREDICTED_ROWS] {
            let found = outcome.diagnostics.get(key);
            extra.extend(found.map(|found| (key.to_owned(), found.clone())));
        }
        let choices = members
            .iter()
            .filter_map(|one| one.diagnostics.get("choices"));
        let choices = choices.filter_map(Value::as_array).flatten().cloned();
        let choices = choices.collect::<Vec<_>>();
        if !choices.is_empty() {
            extra.insert("choices".into(), choices.into());
        }
        extra.insert(of_run::GRAPH.into(), json!(facts.graph));
        let removed = crate::charts::removed_rows(outcome);
        if !removed.is_empty() {
            extra.insert(of_run::REMOVED_ROWS.into(), json!(removed));
        }
        self.store.run = RunHeader {
            id: outcome.run_id.to_string(),
            random_state,
            warnings: warnings.into_iter().collect(),
            notices,
            timings: outcome.node_timings.clone(),
            extra,
            ..facts.header()?
        };
        Ok(())
    }
}

/// The steps of the graph whose results reach this one.
fn steps_before<'a>(graph: &'a GraphSpec, node: &'a NodeId) -> BTreeSet<&'a NodeId> {
    let (mut found, mut next) = (BTreeSet::new(), vec![node]);
    while let Some(target) = next.pop() {
        let edges = graph.edges.iter();
        for edge in edges.filter(|edge| edge.target.node_id == *target) {
            if found.insert(&edge.source.node_id) {
                next.push(&edge.source.node_id);
            }
        }
    }
    found
}

/// The models of a variant that failed before any prediction.
fn failed_models(record: &VariantRecord, shared: &[RunModel]) -> Vec<RunModel> {
    let chosen = record.choices.iter().filter_map(|choice| {
        let operator = choice.operator.as_ref()?;
        let name = match operator {
            Value::String(name) => name.clone(),
            other => other.to_string(),
        };
        Some(Step {
            name: name.rsplit(['.', ':']).next().unwrap_or(&name).into(),
            operator: name,
            params: choice.params.clone(),
            seed: Value::Null,
        })
    });
    let mut steps = chosen.collect::<Vec<_>>();
    // A variant of values alone has the models of the others.
    let Some(last) = steps.pop() else {
        return shared.to_vec();
    };
    let names = steps.iter().map(|step| step.name.as_str());
    let model = Model {
        name: last.name,
        operator: Some(last.operator),
        params: last.params,
        preprocessings: names.collect::<Vec<_>>().join(">"),
        steps,
        ..Model::default()
    };
    vec![RunModel::alone(model)]
}

#[cfg(test)]
#[path = "run_store_tests.rs"]
pub(crate) mod tests;
