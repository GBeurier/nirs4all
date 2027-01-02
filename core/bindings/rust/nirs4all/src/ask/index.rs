//! Where the records of each model are in a store. The store keeps them in the order of its
//! models, so nothing is scanned for each model of a question.
use std::collections::{BTreeMap, BTreeSet, HashSet};

use dag_ml_results::store::{
    Evaluation, Fit, FitState, Labels, Metric, Partition, RowRole, RunStore, Score,
};

pub struct Index {
    /// The models that read each model.
    pub read_by: Vec<Vec<u32>>,
    pub partitions: BTreeSet<Partition>,
    /// The training rows of the run. A model can leave some of them out.
    pub n_train: u32,
    /// The metrics of the user that have a score.
    pub custom: BTreeSet<String>,
}

/// The items of a model in a list that has the order of the models.
fn of_model<T>(items: &[T], model: u32, place: impl Fn(&T) -> u32) -> &[T] {
    let start = items.partition_point(|item| place(item) < model);
    let count = items[start..].partition_point(|item| place(item) == model);
    &items[start..start + count]
}

pub fn fits(store: &RunStore, model: u32) -> &[Fit] {
    of_model(&store.fits, model, |fit| fit.model)
}

pub fn evaluations(store: &RunStore, model: u32) -> &[Evaluation] {
    of_model(&store.evaluations, model, |one| one.model)
}

pub fn scores(store: &RunStore, model: u32) -> &[Score] {
    of_model(&store.scores, model, |score| score.key.model)
}

/// The training of a model on all the rows, also when it failed.
pub fn refit(store: &RunStore, model: u32) -> Option<&Fit> {
    fits(store, model).iter().find(|fit| fit.fold.is_none())
}

pub fn refitted(store: &RunStore, model: u32) -> bool {
    refit(store, model).is_some_and(|fit| fit.state == FitState::Completed)
}

impl Index {
    pub fn new(store: &RunStore) -> Self {
        let mut read_by = vec![Vec::new(); store.models.len()];
        for (model, at) in store.models.iter().zip(0..) {
            for input in &model.inputs {
                read_by[*input as usize].push(at);
            }
        }
        // A run scores all its models by the same metrics.
        let first = store
            .scores
            .first()
            .map(|score| scores(store, score.key.model));
        let custom = first
            .unwrap_or_default()
            .iter()
            .filter_map(|score| match &score.metric {
                Metric::Custom(name) => Some(name.clone()),
                Metric::Native(_) => None,
            });
        let train = store
            .samples
            .role
            .iter()
            .filter(|role| **role == RowRole::Train);
        Self {
            read_by,
            partitions: store.evaluations.iter().map(|one| one.partition).collect(),
            n_train: train.count() as u32,
            custom: custom.collect(),
        }
    }
}

/// The partitions where a sample has scans on both sides, with what to tell: the model learned
/// some of them, so the score of the others is too good.
pub fn not_independent(store: &RunStore) -> BTreeMap<Partition, String> {
    let mut found = BTreeMap::new();
    let Some(samples) = &store.samples.sample else {
        return found;
    };
    let named = |rows: &mut dyn Iterator<Item = usize>| {
        let codes = rows.map(|row| samples.codes[row]);
        codes
            .filter(|code| *code != Labels::NONE)
            .collect::<HashSet<_>>()
    };
    let text = |shared: usize, all: usize, rows: &str| {
        format!(
            "{shared} of {all} samples have scans in the training rows and in the {rows}: these \
             scores are not independent, and too good"
        )
    };
    for held_out in [false, true] {
        let (mut shared, mut all) = (HashSet::new(), HashSet::new());
        for fold in store.folds.iter().filter(|fold| fold.held_out == held_out) {
            let learned = named(&mut fold.learned.iter().map(|row| *row as usize));
            let predicted = named(&mut fold.predicted.iter().map(|row| *row as usize));
            shared.extend(predicted.intersection(&learned).copied());
            all.extend(predicted);
        }
        if !shared.is_empty() {
            let (partition, rows) = match held_out {
                true => (Partition::Validation, "validation rows"),
                false => (Partition::Cv, "predicted rows of a fold"),
            };
            found.insert(partition, text(shared.len(), all.len(), rows));
        }
    }
    let of_role = |wanted: fn(RowRole) -> bool| {
        let rows = store.samples.role.iter().enumerate();
        named(&mut rows.filter(|(_, role)| wanted(**role)).map(|(row, _)| row))
    };
    let tested = of_role(|role| role == RowRole::Test);
    let learned = of_role(|role| matches!(role, RowRole::Train | RowRole::Validation));
    let shared = tested.intersection(&learned).count();
    if shared > 0 {
        found.insert(Partition::Test, text(shared, tested.len(), "test rows"));
    }
    found
}
