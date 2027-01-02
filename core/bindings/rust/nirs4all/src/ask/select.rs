//! The models of a question: filters, orders and choices, applied one after the other.
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_core::{HostMetric, MetricObjective, RegressionMetricKind, Undefined};
use dag_ml_results::files::Part;
use dag_ml_results::store::{
    Basis, Metric, Model, ModelRole, Partition, Predictor, RunStore, Score, ScoreKey, Task, Unit,
};
use serde_json::Value;

use super::index::{evaluations, refit, refitted, Index};
use super::question::{AverageScans, Condition, OneOrMore, Operation, ScoreOn};
use super::ranking::{rank, score_on, Order, Ranking};
use super::table::Field;
use super::{JoinBy, Joining, Reader, Results, Rows, ScanMethod, Scans, ScoreName, Wanted};

/// A model: the position of its store in [`Results::stores`], then its position in the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Place {
    pub store: usize,
    pub model: u32,
}

/// Which predictions the scores count. What is absent is the choice of each run.
#[derive(Clone, Default)]
pub struct Scoring {
    pub unit: Option<Unit>,
    pub target: Option<String>,
    pub output: Option<String>,
    /// Another way to join the scans than the one of the run.
    pub joining: Option<Joining>,
}

/// The level of the test that finds the outlying scans, when the question gives none.
pub(crate) const OUTLIER_LEVEL: f64 = 0.95;

impl Scoring {
    /// What one prediction is made for. Without declared scans, a row is a sample. A file without
    /// its samples does not say whether scans were declared.
    pub fn unit(&self, store: &RunStore) -> Unit {
        let declared = store.samples.sample.is_some() || store.left_out(Part::Samples);
        match (&self.joining, self.unit) {
            (Some(_), _) => Unit::Sample,
            (None, Some(Unit::Sample)) if !declared => Unit::Scan,
            (None, asked) => asked.unwrap_or_else(|| store.unit()),
        }
    }

    /// What one prediction is made for, with the way to join the scans.
    pub fn scans(&self, store: &RunStore) -> Scans {
        match &self.joining {
            Some(joining) => Scans::Joined(joining.clone()),
            None => store.scans(self.unit(store)),
        }
    }
}

/// The results after the operations of a question.
pub struct Selected<'a> {
    pub results: &'a Results,
    /// In the order that the last operation gives, or in that of the recipes.
    pub models: Vec<Place>,
    pub scoring: Scoring,
    /// What a reader of the answer must know. Each table starts with them.
    pub notes: Vec<String>,
    /// The last order, with its evidence. A later filter keeps it.
    pub ranking: Option<Ranking>,
    /// The partitions whose scores filtered or ordered the models.
    pub chosen_on: BTreeSet<Partition>,
    /// The question named the models that others read: they are ranked too.
    pub with_inputs: bool,
    /// The question has operations: it is on a part of the results.
    pub narrowed: bool,
    /// The scores count the rows that the ranked models have in common. An option on the scores
    /// that comes after the order asks for other rows.
    on_common_rows: bool,
    indexes: Vec<Index>,
    /// What reads the predictions of each store with [`Self::scoring`]. Its preparation reads
    /// every row, so the models share it.
    readers: Vec<OnceCell<Result<Reader<'a>, String>>>,
    /// The score that chose the models of each store.
    chose: Vec<ScoreName>,
}

impl<'a> Selected<'a> {
    /// The results after these operations.
    pub fn of(results: &'a Results, operations: &[Operation]) -> Result<Self, String> {
        let stores = || results.stores.iter().enumerate();
        let models = stores().flat_map(|(store, run)| {
            (0..run.models.len() as u32).map(move |model| Place { store, model })
        });
        let chose = stores().map(|(_, store)| choosing_score(store));
        let mut selected = Self {
            results,
            models: models.collect(),
            scoring: Scoring::default(),
            notes: Vec::new(),
            ranking: None,
            chosen_on: BTreeSet::new(),
            with_inputs: false,
            narrowed: !operations.is_empty(),
            on_common_rows: false,
            indexes: results
                .stores
                .iter()
                .map(|store| Index::new(store))
                .collect(),
            readers: Vec::new(),
            chose: chose.collect::<Result<_, _>>()?,
        };
        selected.change_rows();
        for operation in operations {
            selected.apply(operation)?;
        }
        Ok(selected)
    }

    fn apply(&mut self, operation: &Operation) -> Result<(), String> {
        match operation {
            Operation::Filter { conditions } => self.filter(conditions),
            Operation::Sort { by, descending } => self.sort(&Order {
                by: by.clone(),
                descending: *descending,
                each: Vec::new(),
            }),
            Operation::Top { n, by, each } => {
                let each = each.as_ref().map_or_else(Vec::new, OneOrMore::to_vec);
                self.top(*n, by.as_ref(), &each)
            }
            Operation::Get { models } => self.get(models),
            Operation::ScoreOn(options) => self.score_by(options),
            Operation::AverageScans(options) => self.average_scans(options),
        }
    }

    pub fn store(&self, place: Place) -> &'a RunStore {
        &self.results.stores[place.store]
    }

    pub fn model(&self, place: Place) -> &'a Model {
        &self.store(place).models[place.model as usize]
    }

    pub fn index(&self, place: Place) -> &Index {
        &self.indexes[place.store]
    }

    /// Forget what was prepared for other options on the scores.
    fn change_rows(&mut self) {
        self.on_common_rows = false;
        self.readers = self
            .results
            .stores
            .iter()
            .map(|_| OnceCell::new())
            .collect();
    }

    pub fn reader(&self, place: Place) -> Result<&Reader<'a>, String> {
        let reader = self.readers[place.store].get_or_init(|| {
            let store = self.store(place);
            let reader = store.reader(&self.scoring.scans(store));
            reader.map_err(|missing| missing.to_string())
        });
        reader.as_ref().map_err(String::clone)
    }

    /// The stores of the selected models, in order.
    pub fn stores(&self) -> Vec<usize> {
        let mut stores = Vec::from_iter(self.models.iter().map(|place| place.store));
        stores.sort_unstable();
        stores.dedup();
        stores
    }

    /// The names of the datasets of these models.
    pub fn datasets(&self, places: &[Place]) -> Vec<&'a str> {
        let mut stores = Vec::from_iter(places.iter().map(|place| place.store));
        stores.dedup();
        let mut names = Vec::new();
        for store in stores {
            let name = self.results.stores[store].run.dataset.as_str();
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
    }

    /// The score that a text names: `cv_mean.rmse`, or `rmse` on the partition that chose the
    /// model. Without a text, the score that chose it.
    pub fn score_name(&self, place: Place, text: Option<&str>) -> Result<ScoreName, String> {
        let chose = &self.chose[place.store];
        match text {
            None => Ok(chose.clone()),
            Some(text) => self.named(text, chose.partition),
        }
    }

    /// The score that a text names. A metric alone is on `partition`.
    pub fn named(&self, text: &str, partition: Partition) -> Result<ScoreName, String> {
        let name = ScoreName::read(text, partition)?;
        let known = match &name.metric {
            Metric::Native(_) => true,
            own @ Metric::Custom(metric) => {
                let stored = self
                    .indexes
                    .iter()
                    .any(|index| index.custom.contains(metric));
                stored || self.chose.iter().any(|chose| chose.metric == *own)
            }
        };
        if known {
            return Ok(name);
        }
        let classes = |store: &Arc<RunStore>| store.run.task == Task::Classification;
        let classes = self.results.stores.iter().any(classes);
        let metrics = RegressionMetricKind::for_task(classes).map(|metric| metric.name());
        Err(format!(
            "no score is named `{text}`. Write a partition (`cv`, `validation`, `test`, `train`) \
             and a metric, as in `cv.rmse` or `test_average.rmse`. The metrics: {}",
            metrics.collect::<Vec<_>>().join(", ")
        ))
    }

    /// What is best for a metric. None for a metric without a best value, such as `bias`.
    pub fn objective(&self, name: &ScoreName) -> Option<MetricObjective> {
        match &name.metric {
            Metric::Native(metric) => metric.objective(),
            own @ Metric::Custom(_) => {
                let chose = self.chose.iter().position(|chose| chose.metric == *own)?;
                self.results.stores[chose].selection.as_ref()?.objective
            }
        }
    }

    /// The score that the table and the charts show: on the rows in common when the order comes from
    /// them, else [`Self::own_score`].
    pub fn score(&self, place: Place, name: &ScoreName) -> Score {
        let ranking = self.ranking.as_ref().filter(|_| self.on_common_rows);
        let found = ranking.and_then(|ranking| ranking.find(place));
        if let Some((group, Some(ranked))) = found {
            if group.score == *name {
                return Score {
                    value: Ok(ranked.value),
                    count: ranked.count,
                    ..ranked.own.clone()
                };
            }
            if group.score.partition == name.partition {
                return match &group.common {
                    Some(rows) => score_on(self, place, name, rows),
                    None => self.score_by_unit(place, name, group.unit),
                };
            }
        }
        self.own_score(place, name)
    }

    /// The score on all the rows that the model predicts. A stored score is read, not computed.
    pub fn own_score(&self, place: Place, name: &ScoreName) -> Score {
        self.score_by_unit(place, name, None)
    }

    /// The own score of a model by scan or by sample. Without a unit, that of the question.
    pub fn score_by_unit(&self, place: Place, name: &ScoreName, unit: Option<Unit>) -> Score {
        let found = self.found_score(place, name, unit);
        found.unwrap_or_else(|reason| Score {
            key: ScoreKey {
                model: place.model,
                partition: name.partition,
                basis: name.basis,
                unit: unit.unwrap_or_else(|| self.scoring.unit(self.store(place))),
                ..ScoreKey::default()
            },
            metric: name.metric.clone(),
            value: Err(Undefined(reason)),
            count: 0,
        })
    }

    /// The score of a model with a metric of the user.
    pub fn score_with(
        &self,
        place: Place,
        name: &ScoreName,
        metric: Arc<dyn HostMetric>,
    ) -> Result<Score, String> {
        if let Some(reason) = self.no_refit(place, name) {
            return Err(reason);
        }
        let (store, wanted) = (self.store(place), self.wanted(place, name.partition, None)?);
        let reader = store.reader(&self.scoring.scans(store));
        let mut reader = reader.map_err(|missing| missing.to_string())?;
        reader.measure_with(metric);
        Ok(reader.score(&wanted, name.basis, &name.metric, self.target(place)?))
    }

    fn found_score(
        &self,
        place: Place,
        name: &ScoreName,
        unit: Option<Unit>,
    ) -> Result<Score, String> {
        let store = self.store(place);
        let target = self.target(place)?;
        if let Some(reason) = self.no_refit(place, name) {
            return Err(reason);
        }
        if let Some(unit) = unit.filter(|unit| *unit != self.scoring.unit(store)) {
            let wanted = self.wanted_by(place, name.partition, None, Some(unit))?;
            return Ok(store.score(&wanted, name.basis, &name.metric, target, None));
        }
        let wanted = self.wanted(place, name.partition, None)?;
        Ok(self.score_of(place, &wanted, name.basis, &name.metric, target))
    }

    /// One score of a model. A file without its samples has no reader for them, and still holds
    /// the scores of its run.
    pub fn score_of(
        &self,
        place: Place,
        wanted: &Wanted,
        basis: Basis,
        metric: &Metric,
        target: Option<u32>,
    ) -> Score {
        match self.reader(place) {
            Ok(reader) => reader.score(wanted, basis, metric, target),
            Err(_) => self.store(place).score(wanted, basis, metric, target, None),
        }
    }

    /// Why no refit gives this score, when folds give another one that the text then names.
    fn no_refit(&self, place: Place, name: &ScoreName) -> Option<String> {
        let (store, model) = (self.store(place), place.model);
        let of_folds = matches!(name.partition, Partition::Cv | Partition::Validation);
        if of_folds || name.basis != Basis::Pooled || refitted(store, model) {
            return None;
        }
        let own = evaluations(store, model).iter();
        let mut own = own.filter(|one| one.partition == name.partition).peekable();
        own.peek()?;
        if !own.all(|one| matches!(one.predictor, Predictor::Fold(_))) {
            return None;
        }
        let why = match refit(store, model).and_then(|fit| failure(&fit.state)) {
            Some(error) => format!("the refit of this model failed: {error}"),
            None => "the run did not refit this model on all the training rows".into(),
        };
        let average = ScoreName {
            basis: Basis::Average,
            ..name.clone()
        };
        Some(format!(
            "{why}. `{average}` is the score of the mean prediction of its folds"
        ))
    }

    /// The position of the output that the question names. The first one without a name.
    pub fn output(&self, place: Place) -> Result<u32, String> {
        let Some(wanted) = &self.scoring.output else {
            return Ok(0);
        };
        let model = self.model(place);
        let names = || {
            model
                .outputs
                .iter()
                .map(|one| one.name.as_deref().unwrap_or_default())
        };
        let found = names().position(|name| alike(name, wanted));
        found.map(|at| at as u32).ok_or_else(|| {
            let names = names().collect::<Vec<_>>().join(", ");
            format!(
                "the model `{}` has no output `{wanted}`. Its outputs: {names}",
                model.name
            )
        })
    }

    /// The position of the target of [`Scoring::target`] in the output of the model. None for all
    /// of them together, or when the output has only one.
    pub fn target(&self, place: Place) -> Result<Option<u32>, String> {
        let Some(wanted) = &self.scoring.target else {
            return Ok(None);
        };
        let names = self.target_names(place)?;
        let found = names.iter().position(|name| alike(name, wanted));
        let found = found.ok_or_else(|| {
            let (model, names) = (&self.model(place).name, names.join(", "));
            format!("the model `{model}` does not predict `{wanted}`. Its targets: {names}")
        })?;
        Ok((names.len() > 1).then_some(found as u32))
    }

    /// The names of the targets that the output of the question predicts.
    pub fn target_names(&self, place: Place) -> Result<Vec<&'a str>, String> {
        let output = self.output(place)? as usize;
        let targets = &self.store(place).samples.targets;
        let Some(output) = self.model(place).outputs.get(output) else {
            return Ok(targets.iter().map(|target| target.name.as_str()).collect());
        };
        let names = output
            .targets
            .iter()
            .map(|at| targets[*at as usize].name.as_str());
        Ok(names.collect())
    }

    /// How to ask the store for the predictions of a model, with the unit, the output and the join
    /// of scans of this question. Without `predictor`: the folds for `cv` and `validation`, the
    /// refit for the others.
    pub fn wanted(
        &self,
        place: Place,
        partition: Partition,
        predictor: Option<Predictor>,
    ) -> Result<Wanted, String> {
        self.wanted_by(place, partition, predictor, None)
    }

    /// [`Self::wanted`] by scan or by sample.
    pub fn wanted_by(
        &self,
        place: Place,
        partition: Partition,
        predictor: Option<Predictor>,
        unit: Option<Unit>,
    ) -> Result<Wanted, String> {
        let store = self.store(place);
        Ok(Wanted {
            model: place.model,
            output: self.output(place)?,
            partition,
            predictor,
            scans: unit.map_or_else(|| self.scoring.scans(store), |unit| store.scans(unit)),
        })
    }

    /// The predictions of a model. The error says which option or which call gives them.
    pub fn rows(
        &self,
        place: Place,
        partition: Partition,
        predictor: Option<Predictor>,
    ) -> Result<Rows, String> {
        let wanted = self.wanted(place, partition, predictor)?;
        let rows = self.reader(place)?.rows(&wanted);
        rows.map_err(|missing| missing.to_string())
    }

    /// The same question, with its models in this order.
    pub fn sorted(&self, order: &Order) -> Result<Self, String> {
        let mut sorted = Self::of(self.results, &[])?;
        sorted.models.clone_from(&self.models);
        sorted.scoring = self.scoring.clone();
        sorted.notes.clone_from(&self.notes);
        sorted.chosen_on.clone_from(&self.chosen_on);
        (sorted.with_inputs, sorted.narrowed) = (self.with_inputs, self.narrowed);
        sorted.sort(order)?;
        Ok(sorted)
    }

    /// Order the selection, see [`rank`], and keep the evidence.
    pub fn sort(&mut self, order: &Order) -> Result<(), String> {
        let ranking = rank(self, order)?;
        let ranked = ranking.groups.iter().flat_map(|group| &group.ranked);
        self.models = ranked.map(|ranked| ranked.place).collect();
        self.notes.extend(ranking.notes.iter().cloned());
        let scores = ranking.groups.iter().map(|group| &group.score);
        self.chosen_on.extend(scores.map(|score| score.partition));
        self.ranking = Some(ranking);
        self.on_common_rows = true;
        Ok(())
    }

    /// The first `n` models of each ranking. Without a score, those of the last order.
    fn top(&mut self, n: usize, by: Option<&String>, each: &[String]) -> Result<(), String> {
        let fields = each.iter().map(|name| Field::parse(self, name));
        let fields = fields.collect::<Result<Vec<_>, _>>()?;
        let group = |place: &Place| group_of(self, *place, &fields);
        let mut datasets = HashMap::<_, Vec<Place>>::new();
        for place in &self.models {
            datasets.entry(group(place)).or_default().push(*place);
        }
        for places in datasets.values() {
            let names = self.datasets(places);
            if names.len() > 1 {
                return Err(format!(
                    "these models are of {} datasets ({}), whose scores do not compare: take the \
                     best of each one, with `top({n}, each=\"dataset\")`",
                    names.len(),
                    names.join(", ")
                ));
            }
        }
        if by.is_some() || self.ranking.is_none() {
            self.sort(&Order {
                by: by.cloned(),
                descending: None,
                each: each.to_vec(),
            })?;
        }
        let mut counts = HashMap::new();
        let ranking = self.ranking.as_ref();
        let keep = |place: &Place| {
            let ranking = ranking.and_then(|ranking| ranking.group_position(*place));
            let count = counts
                .entry((ranking, group_of(self, *place, &fields)))
                .or_insert(0);
            *count += 1;
            *count <= n
        };
        self.models = self.models.iter().copied().filter(keep).collect();
        Ok(())
    }

    fn get(&mut self, wanted: &[Value]) -> Result<(), String> {
        let ids = self
            .models
            .iter()
            .map(|place| (self.model(*place).id.as_str(), *place));
        let ids = ids.collect::<HashMap<_, _>>();
        let count = self.models.len();
        let found = wanted.iter().map(|one| {
            let by_id = one.as_str().and_then(|id| ids.get(id).copied());
            // A negative position counts from the end.
            let at = one
                .as_i64()
                .map(|at| if at < 0 { at + count as i64 } else { at });
            let by_position = at.and_then(|at| self.models.get(usize::try_from(at).ok()?));
            by_id.or(by_position.copied()).ok_or_else(|| match one {
                Value::String(id) => format!(
                    "no model has the id `{id}` here. The column `id` of `table()` lists them, and \
                     `filter(name=...)` finds a model by its name"
                ),
                _ => format!("there is no model at the position {one}: {count} models are here"),
            })
        });
        self.models = found.collect::<Result<_, _>>()?;
        self.with_inputs = true;
        Ok(())
    }

    fn score_by(&mut self, options: &ScoreOn) -> Result<(), String> {
        let scoring = &mut self.scoring;
        if options.unit.is_some() {
            scoring.unit = options.unit;
            scoring
                .joining
                .take_if(|_| options.unit == Some(Unit::Scan));
        }
        scoring.target = options.target.clone().or(scoring.target.take());
        scoring.output = options.output.clone().or(scoring.output.take());
        self.change_rows();
        // A name that no model has is a mistake. One that only some have leaves the others out.
        let named = self.models.iter().map(|place| self.target(*place).err());
        let errors = named.collect::<Option<Vec<_>>>().unwrap_or_default();
        errors.into_iter().next().map_or(Ok(()), Err)
    }

    fn average_scans(&mut self, options: &AverageScans) -> Result<(), String> {
        let Some(first) = self.models.first().map(|place| self.store(*place)) else {
            return Ok(());
        };
        let mut columns = options.by.as_ref().map_or_else(Vec::new, OneOrMore::to_vec);
        let declared = first.run.joins_scans.as_ref().map(|rule| &rule.by);
        if columns.len() == 1 && columns.first() == declared {
            columns.clear();
        }
        for store in self.stores() {
            let samples = &self.results.stores[store].samples;
            let known = samples.metadata.iter().map(|(name, _)| name.as_str());
            let known = known.collect::<Vec<_>>();
            let missing = match columns
                .iter()
                .chain(&options.weights)
                .find(|name| !known.contains(&name.as_str()))
            {
                Some(column) => format!("the dataset has no metadata column `{column}`"),
                None if columns.is_empty() && samples.sample.is_none() => {
                    "the dataset does not say which scans are of one sample: name their column \
                     with `by`"
                        .into()
                }
                None => continue,
            };
            let known = if known.is_empty() {
                "none".into()
            } else {
                known.join(", ")
            };
            return Err(format!("{missing}. Its metadata columns: {known}"));
        }
        let usual = first.run.joins_scans.clone().unwrap_or_default();
        let method = match options.method.as_deref() {
            None => usual.method,
            Some("mean") => ScanMethod::Mean,
            Some("median") => ScanMethod::Median,
            Some("vote") => ScanMethod::Vote,
            Some(other) => {
                return Err(format!(
                    "no method is named `{other}`: scans are joined by `mean`, `median` or `vote`"
                ))
            }
        };
        let outlier_level = match options.exclude_outliers {
            Some(false) => None,
            Some(true) => Some(options.outlier_level.unwrap_or(OUTLIER_LEVEL)),
            None => options.outlier_level.or(usual.outlier_level),
        };
        if outlier_level.is_some() && first.run.task == Task::Classification {
            return Err(
                "`exclude_outliers` compares measured quantities. Classes have none".into(),
            );
        }
        let by = match columns.is_empty() {
            true => JoinBy::Sample,
            false => JoinBy::Metadata(columns),
        };
        self.scoring.joining = Some(Joining {
            by,
            method,
            outlier_level,
            weights: options.weights.clone(),
        });
        self.change_rows();
        Ok(())
    }

    fn filter(&mut self, conditions: &BTreeMap<String, Condition>) -> Result<(), String> {
        let mut fields = Vec::new();
        for (name, condition) in conditions {
            match condition {
                Condition::Members(members) => {
                    if !["scores", "params", "choices"].contains(&name.as_str()) {
                        return Err(format!(
                            "`{name}` takes a value, a list, a pattern such as `\"SNV*\"` or limits \
                             such as `{{\"min\": 1, \"max\": 2}}`"
                        ));
                    }
                    for (member, condition) in members {
                        let member = match name.as_str() {
                            "scores" => member.clone(),
                            _ => format!("{name}.{member}"),
                        };
                        fields.push((Field::parse(self, &member)?, condition));
                    }
                }
                _ if name == "scores" => {
                    return Err("give `scores` by name: `{\"cv.rmse\": {\"max\": 0.5}}`".into())
                }
                _ => fields.push((Field::parse(self, name)?, condition)),
            }
            self.with_inputs |= name == "input_of" || name == "role";
        }
        for (field, _) in &fields {
            let text = match field {
                Field::Score(text) => Some(text.as_str()),
                // The score of the run made this choice.
                Field::Of("chosen" | "selected_by") => None,
                _ => continue,
            };
            for store in self.stores() {
                let score = self.score_name(Place { store, model: 0 }, text)?;
                self.chosen_on.insert(score.partition);
            }
        }
        let mut kept = Vec::new();
        for place in &self.models {
            let mut fields = fields.iter();
            if fields.all(|(field, condition)| accepts(condition, &field.values(self, *place))) {
                kept.push(*place);
            }
        }
        self.models = kept;
        Ok(())
    }

    /// The models of the branches: a model after the branches gives way to those that it reads.
    pub fn take_branches(&mut self) {
        let mut open = self.models.clone();
        open.retain(|place| !self.stays_out(*place));
        open.reverse();
        let mut found = Vec::new();
        while let Some(place) = open.pop() {
            let model = self.model(place);
            if model.branch.is_empty() {
                let inputs = model.inputs.iter().rev();
                open.extend(inputs.map(|model| Place {
                    store: place.store,
                    model: *model,
                }));
            } else if !found.contains(&place) {
                found.push(place);
            }
        }
        (self.models, self.with_inputs) = (found, true);
    }

    /// Whether the candidates alone are ranked and this model is none of them.
    pub fn stays_out(&self, place: Place) -> bool {
        !self.with_inputs && self.model(place).role != ModelRole::Candidate
    }

    /// The score that the models of a store are ranked by when the question names none. Results
    /// without a choice, such as the predictions of a user, take the one of a run beside them.
    pub fn usual_score(&self, place: Place) -> &ScoreName {
        let store = self.store(place);
        let beside = || {
            let mut others = self.results.stores.iter().zip(&self.chose);
            let same = |other: &RunStore| {
                other.selection.is_some() && other.run.dataset == store.run.dataset
            };
            others
                .find(|(other, _)| same(other))
                .map(|(_, chose)| chose)
        };
        let beside = store.selection.is_none().then(beside).flatten();
        beside.unwrap_or(&self.chose[place.store])
    }
}

/// The error of a fit that gave no model.
pub fn failure(state: &dag_ml_results::store::FitState) -> Option<&str> {
    use dag_ml_results::store::FitState::{Completed, Failed, Skipped};
    match state {
        Completed => None,
        Failed(error) | Skipped(error) => Some(error),
    }
}

/// The score that chose the models of a run. Results without a choice have the usual metric of
/// their task, on the first partition that they predict.
fn choosing_score(store: &RunStore) -> Result<ScoreName, String> {
    if let Some(selection) = &store.selection {
        return selection.score.parse();
    }
    let predicted = |partition: &Partition| {
        let mut evaluations = store.evaluations.iter();
        evaluations.any(|one| one.partition == *partition)
    };
    use Partition::{Cv, New, Test, Train, Validation};
    let partitions = [Cv, Validation, Test, New, Train];
    Ok(ScoreName {
        partition: partitions.into_iter().find(predicted).unwrap_or_default(),
        basis: Basis::Pooled,
        metric: Metric::Native(match store.run.task {
            Task::Regression => RegressionMetricKind::Rmse,
            Task::Classification => RegressionMetricKind::BalancedAccuracy,
        }),
    })
}

/// The values of these fields, as one text. Names are compared without regard to case.
pub fn group_of(selected: &Selected, place: Place, fields: &[Field]) -> String {
    let values = fields.iter().map(|field| field.value(selected, place));
    Value::from_iter(values).to_string().to_lowercase()
}

impl<T: Clone> OneOrMore<T> {
    pub fn to_vec(&self) -> Vec<T> {
        match self {
            Self::One(one) => vec![one.clone()],
            Self::More(all) => all.clone(),
        }
    }
}

/// Whether one of the values of a field is what the condition asks for.
pub fn accepts(condition: &Condition, values: &[Value]) -> bool {
    match condition {
        Condition::Limits(limits) => values.iter().filter_map(Value::as_f64).any(|value| {
            limits.min.is_none_or(|min| value >= min) && limits.max.is_none_or(|max| value <= max)
        }),
        Condition::Values(Value::Array(all)) => all.iter().any(|one| is_one(one, values)),
        Condition::Values(wanted) => is_one(wanted, values),
        Condition::Members(_) => false,
    }
}

/// Null is what has no value.
fn is_one(wanted: &Value, values: &[Value]) -> bool {
    match wanted {
        Value::Null => values.iter().all(Value::is_null),
        Value::String(pattern) => {
            let mut texts = values.iter().filter_map(Value::as_str);
            texts.any(|text| like(pattern, text))
        }
        _ => values
            .iter()
            .any(|value| match (wanted.as_f64(), value.as_f64()) {
                (Some(wanted), Some(value)) => wanted == value,
                _ => wanted == value,
            }),
    }
}

fn alike(one: &str, other: &str) -> bool {
    one.to_lowercase() == other.to_lowercase()
}

/// Whether a text is the pattern, whose `*` stand for any letters. The case does not count.
pub fn like(pattern: &str, text: &str) -> bool {
    let (pattern, text) = (pattern.to_lowercase(), text.to_lowercase());
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(rest) = text.strip_prefix(first) else {
        return false;
    };
    let Some(last) = parts.next_back() else {
        return rest.is_empty();
    };
    let Some(mut rest) = rest.strip_suffix(last) else {
        return false;
    };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    true
}
