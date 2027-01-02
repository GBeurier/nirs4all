//! What the runs say of their models: descriptions, choices, scores, folds, searches, failures
//! and checks.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use dag_ml_core::{HostMetric, RegressionMetricKind, Undefined};
use dag_ml_results::store::{
    Basis, Column, Evaluation, Fit, FitState, Labels, Metric, Model, ModelRole, Partition,
    Predictor, RunStore, Score, ScoreKey, Selection, Step, Task, Unit,
};
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Map, Value};

use super::index::{evaluations, fits, not_independent, refit, refitted, scores as stored};
use super::question::OneOrMore;
use super::ranking::{rank, Order};
use super::select::{failure, Place, Selected};
use super::table::{
    answer, integers, notes_on, numbers, readers_of, state, unit_name, value_of, Field, Lines,
    TextCells,
};
use super::{ScoreName, Wanted};
use crate::charts::of_run::GRAPH;
use crate::pipeline_workflow::dsl_transfer::chain_names;
use crate::run_store::{fold_name, TRANSFER_CHOICE};

/// The full description of each model of the selection.
pub fn models(selected: &Selected) -> Answer {
    let models = selected
        .models
        .iter()
        .map(|place| describe(selected, *place));
    Answer {
        record: json!({"models": models.collect::<Vec<_>>(), "notes": selected.notes}),
        ..Answer::default()
    }
}

/// The model that the run chose, and the one that predicts.
pub fn best(selected: &Selected) -> Result<Answer, String> {
    if selected.narrowed {
        return Err(
            "`best` is the choice of the run, and a selection has none: take `top(1)`".into(),
        );
    }
    let (chosen, effective) = chosen(selected)?;
    let id = |place: Place| selected.model(place).id.as_str();
    Ok(Answer {
        record: json!({
            "models": [describe(selected, chosen)],
            "effective": effective.map(id),
        }),
        ..Answer::default()
    })
}

/// The chosen model of the results, and the one that predicts: another one when the refit of the
/// chosen model failed. Runs of several calls have no common choice.
pub fn chosen(selected: &Selected) -> Result<(Place, Option<Place>), String> {
    let stores = &selected.results.stores;
    // Predictions of another program have no part in the choice of a run.
    let mut runs = stores.iter().zip(0..).filter(|(run, _)| !run.is_given());
    let only = match (runs.next(), runs.next(), &stores[..]) {
        (Some((run, at)), None, _) => Some((run, at)),
        (None, _, [only]) => Some((only, 0)),
        _ => None,
    };
    if let Some((store, number)) = only {
        let at = |model| Place {
            store: number,
            model,
        };
        if let Some(selection) = &store.selection {
            if let Some(model) = selection.chosen {
                return Ok((at(model), selection.effective.map(at)));
            }
        }
        // Without folds nothing is chosen between models: a run of one model has it all the same.
        let mut candidates = selected
            .models
            .iter()
            .filter(|place| place.store == number && !selected.stays_out(**place));
        return match (candidates.next(), candidates.next()) {
            (None, _) => Err("the run has no model: see its `failures`".into()),
            (Some(only), None) if state(selected, *only) == "failed" => Err(format!(
                "the only model of the run failed: {}",
                field(selected, *only, "error")
                    .as_str()
                    .unwrap_or("see its `failures`")
            )),
            (Some(only), None) => {
                let predicts = refitted(store, only.model).then_some(*only);
                Ok((*only, predicts))
            }
            _ => Err(no_choice(store)),
        };
    }
    if stores.is_empty() {
        return Err("there are no results yet".into());
    }
    if let Some(call) = &selected.results.call {
        let find = |id: &str| {
            let mut all = selected.models.iter();
            all.find(|place| selected.model(**place).id == id).copied()
        };
        if let Some(chosen) = find(&call.chosen) {
            return Ok((chosen, call.effective.as_deref().and_then(find)));
        }
    }
    let datasets = selected.datasets(&selected.models).len();
    let top = if datasets > 1 {
        "top(1, each=\"dataset\")"
    } else {
        "top(1)"
    };
    Err(format!(
        "these {} runs did not choose a model together: take `models.{top}`",
        stores.len()
    ))
}

fn no_choice(store: &RunStore) -> String {
    let excluded = store
        .selection
        .as_ref()
        .and_then(|selection| selection.excluded.first());
    let reason = excluded
        .map(|one| format!(": {}", one.reason))
        .unwrap_or_default();
    format!("the run chose no model, because none has the score that ranks{reason}")
}

/// A field of a model, by its name in the table.
fn field(selected: &Selected, place: Place, name: &'static str) -> Value {
    Field::Of(name).value(selected, place)
}

fn describe(selected: &Selected, place: Place) -> Value {
    let (store, model) = (selected.store(place), selected.model(place));
    let of = |name| field(selected, place, name);
    let id = |at: &u32| store.models[*at as usize].id.as_str();
    let step = |step: &Step| {
        json!({"name": step.name, "operator": step.operator, "params": step.params,
            "seed": step.seed})
    };
    let target = |at: &u32| &store.samples.targets[*at as usize];
    let outputs = model.outputs.iter().map(|output| {
        let targets = output.targets.iter().map(|at| &target(at).name);
        json!({"name": output.name, "targets": targets.collect::<Vec<_>>()})
    });
    let mut seen = HashSet::new();
    let targets = model.outputs.iter().flat_map(|output| &output.targets);
    let targets = targets.filter(|at| seen.insert(**at)).map(|at| {
        let target = target(at);
        json!({"name": target.name, "unit": target.unit, "classes": target.classes})
    });
    let mut params = model.params.clone();
    if let Some(fit) = refit(store, place.model) {
        params.extend(fit.params.clone());
    }
    let selection = store.selection.as_ref();
    let scores = scores_of(selected, place).into_iter().map(|name| {
        let value = value_of(&selected.own_score(place, &name));
        (name.to_string(), json!(value))
    });
    let mut described = json!({
        "id": model.id, "name": model.name, "operator": model.operator,
        "preprocessings": model.preprocessings,
        "steps": model.steps.iter().map(step).collect::<Vec<_>>(),
        "branch": model.branch, "source": model.source, "group": model.group,
        "params": params, "refit_params": model.refit_params, "choices": model.choices,
        "dataset": store.run.dataset, "run": store.run.id, "recipe_id": model.recipe_id,
        "task": store.run.task, "metric": of("metric"), "role": model.role,
        "inputs": model.inputs.iter().map(id).collect::<Vec<_>>(),
        "input_of": readers_of(selected, place),
    });
    let trained = json!({
        "outputs": outputs.collect::<Vec<_>>(), "targets": targets.collect::<Vec<_>>(),
        "refitted": of("refitted"), "chosen": of("chosen"),
        "effective": selection.and_then(|one| one.effective) == Some(place.model),
        "selected_by": of("selected_by"), "state": of("state"), "error": of("error"),
        "seconds": of("seconds"), "n_features": of("n_features"), "n_train": of("n_train"),
        "n_excluded": of("n_excluded"), "seed": of("seed"), "search": search_of(store, place.model),
        "variant": model.variant, "node": model.node,
        "scores": scores.collect::<Map<_, _>>(),
    });
    if let (Value::Object(described), Value::Object(trained)) = (&mut described, trained) {
        described.extend(trained);
    }
    described
}

/// The score that chose a model, and the same metric on the other partitions that it predicts.
fn scores_of(selected: &Selected, place: Place) -> Vec<ScoreName> {
    let chose = selected.usual_score(place);
    let mut names = vec![chose.clone()];
    let predicted = evaluations(selected.store(place), place.model).iter();
    let folds = |one: &Evaluation| matches!(one.predictor, Predictor::Fold(_));
    let means = predicted
        .clone()
        .filter(|one| one.partition == Partition::Cv && folds(one));
    let means = means.map(|one| (one.partition, Basis::Mean));
    let pooled = predicted.map(|one| (one.partition, Basis::Pooled));
    for (partition, basis) in pooled.chain(means).collect::<BTreeSet<_>>() {
        let name = ScoreName {
            partition,
            basis,
            metric: chose.metric.clone(),
        };
        if name != *chose {
            names.push(name);
        }
    }
    names
}

/// The search that gave the parameters of a model: that of its refit, or that of the whole run.
fn search_of(store: &RunStore, model: u32) -> Value {
    let refit = |search: &&dag_ml_results::store::Search| {
        search.model == Some(model) && search.fold.is_none()
    };
    let own = store.searches.iter().find(refit).or_else(|| {
        let mut searches = store.searches.iter();
        searches.find(|one| one.trials.iter().any(|trial| trial.model == Some(model)))
    });
    own.map_or(Value::Null, |search| {
        json!({
            "metric": search.metric, "score": search.score, "params": search.params,
            "n_trials": search.trials.len(), "engine": search.optimizer.get("engine"),
        })
    })
}

/// One score of one model: the best one when the question selects nothing.
pub fn score(
    selected: &Selected,
    text: Option<&str>,
    partition: Option<&str>,
    metric: Option<&Value>,
) -> Result<Answer, String> {
    let place = match &selected.models[..] {
        [only] => *only,
        _ if !selected.narrowed => chosen(selected)?.0,
        models => {
            return Err(format!(
                "`score` is for one model, and {} are selected: `scores` and `table` have a line \
                 for each one",
                models.len()
            ))
        }
    };
    let whole = text
        .zip(partition)
        .map(|(metric, first)| match metric.contains('.') {
            true => Err(format!("`{metric}` names its partition already")),
            false => Ok(format!("{first}.{metric}")),
        });
    let text = whole.transpose()?.or_else(|| text.map(str::to_owned));
    let usual = selected.usual_score(place);
    let (name, score) = match metric {
        Some(metric) => {
            if let Some(text) = text {
                return Err(format!("ask for `{text}` or for the score of your metric"));
            }
            let own = crate::methods::host_metric::find(metric, &class_names(selected, place)?)?;
            let first = partition.map(|first| format!("{first}.rmse").parse::<ScoreName>());
            let name = ScoreName {
                metric: Metric::Custom(own.name().into()),
                ..first.transpose()?.unwrap_or_else(|| usual.clone())
            };
            let score = selected.score_with(place, &name, own.clone())?;
            if let Some(error) = own.failure() {
                return Err(format!("the metric `{}`: {error}", own.name()));
            }
            (name, score)
        }
        None => {
            let text = text.or_else(|| partition.map(|first| format!("{first}.{}", usual.metric)));
            let name = match &text {
                Some(_) => selected.score_name(place, text.as_deref())?,
                None => usual.clone(),
            };
            let of_run = text
                .is_none()
                .then(|| choosing_value(selected, place))
                .flatten();
            (
                name.clone(),
                of_run.unwrap_or_else(|| selected.own_score(place, &name)),
            )
        }
    };
    Ok(Answer {
        record: json!({
            "model": selected.model(place).id, "score": name.to_string(),
            "unit": unit_name(score.key.unit), "value": value_of(&score), "count": score.count, "reason": reason_of(&score),
        }),
        ..Answer::default()
    })
}

/// The names of the classes of each target that the question scores, empty for a measured quantity.
fn class_names(selected: &Selected, place: Place) -> Result<Vec<Vec<String>>, String> {
    let scored = selected.target(place)?.map(|target| target as usize);
    let targets = &selected.store(place).samples.targets;
    let names = selected.target_names(place)?.into_iter().enumerate();
    let names = names.filter(|(at, _)| scored.is_none_or(|scored| scored == *at));
    let classes = names.map(|(_, name)| {
        let target = targets.iter().find(|target| target.name == name);
        target.and_then(|target| target.classes.clone())
    });
    Ok(classes.map(Option::unwrap_or_default).collect())
}

/// The score of a model in the choice of its run, on the rows that all the models of the choice
/// predict. None when the question asks for other scores, or when the run did not rank the model.
fn choosing_value(selected: &Selected, place: Place) -> Option<Score> {
    let scoring = &selected.scoring;
    if scoring.unit.is_some()
        || scoring.joining.is_some()
        || scoring.target.is_some()
        || scoring.output.is_some()
    {
        return None;
    }
    let (store, name) = (selected.store(place), selected.usual_score(place));
    let chose = store.selection.as_ref()?;
    let ranked = chose.ranked.iter().find(|one| one.model == place.model)?;
    let own = selected.score_by_unit(place, name, Some(chose.unit));
    let count = match (chose.common_rows, chose.unit) {
        (None, _) => own.count,
        (Some(rows), Unit::Scan) => rows,
        // The run counts rows, and not the samples that they make.
        (Some(_), Unit::Sample) => {
            let ranking = Selected::of(selected.results, &[]).ok()?;
            let ranking = rank(&ranking, &Order::default()).ok()?;
            ranking.find(place)?.1?.count
        }
    };
    Some(Score {
        value: Ok(ranked.value),
        count,
        ..own
    })
}

fn reason_of(score: &Score) -> Option<&str> {
    score
        .value
        .as_ref()
        .err()
        .map(|Undefined(reason)| reason.as_str())
}

/// The words of `each`.
struct Each {
    target: bool,
    class: bool,
    fold: bool,
}

impl Each {
    fn read(asked: Option<&OneOrMore<String>>) -> Result<Self, String> {
        let words = asked.map_or_else(Vec::new, OneOrMore::to_vec);
        let known = ["target", "class", "fold"];
        if let Some(other) = words.iter().find(|word| !known.contains(&word.as_str())) {
            return Err(format!(
                "`each` is `target`, `class` or `fold`, and not `{other}`"
            ));
        }
        let has = |word: &str| words.iter().any(|one| one == word);
        if has("class") && has("fold") {
            return Err(
                "`each=\"class\"` counts the predictions of all the folds: ask for `fold` \
                        alone"
                    .into(),
            );
        }
        Ok(Self {
            target: has("target"),
            class: has("class"),
            fold: has("fold"),
        })
    }
}

/// The table `scores`, a list for each column: a run of a thousand models has many lines.
#[derive(Default)]
struct ScoreLines {
    texts: [TextCells; 10],
    values: Vec<f64>,
    counts: Vec<Option<i64>>,
    /// The seed that a library received in the fold of the line.
    seeds: Vec<Option<i64>>,
}

/// The columns of texts of `scores`.
const SCORE_TEXTS: [&str; 10] = [
    "model",
    "partition",
    "basis",
    "fold",
    "unit",
    "output",
    "target",
    "class",
    "metric",
    "reason",
];

impl ScoreLines {
    fn push(&mut self, texts: [Option<&str>; 10], value: f64, count: u32, seed: Option<i64>) {
        for (column, text) in self.texts.iter_mut().zip(texts) {
            column.push(text);
        }
        self.values.push(value);
        self.counts.push(Some(i64::from(count)));
        self.seeds.push(seed);
    }

    fn table(self, definitions: TextCells, notes: Vec<String>) -> Table {
        let rows = self.values.len();
        let mut columns = Vec::new();
        for (name, cells) in SCORE_TEXTS.into_iter().zip(self.texts) {
            if name == "reason" {
                columns.push(("value".into(), Column::Number(self.values.clone().into())));
                columns.push(("count".into(), integers(self.counts.iter().copied())));
            }
            let optional = ["fold", "output", "target", "class"].contains(&name);
            if !optional || cells.has_text() {
                columns.push((name.into(), cells.column()));
            }
            if name == "fold" && self.seeds.iter().any(Option::is_some) {
                columns.push(("seed".into(), integers(self.seeds.iter().copied())));
            }
        }
        columns.push(("definition".into(), definitions.column()));
        Table {
            name: "scores".into(),
            columns,
            rows,
            notes,
        }
    }
}

/// Every score of the selected models: each metric of the task, on each partition, in each way to
/// make it. With `each`, also those of each fold, target or class.
pub fn scores(selected: &Selected, each: Option<&OneOrMore<String>>) -> Result<Answer, String> {
    let each = Each::read(each)?;
    let (mut lines, mut definitions) = (ScoreLines::default(), TextCells::default());
    let mut partitions = BTreeSet::new();
    for place in &selected.models {
        if each.class {
            class_scores(
                selected,
                *place,
                &mut lines,
                &mut definitions,
                &mut partitions,
            )?;
            continue;
        }
        let (store, model) = (selected.store(*place), selected.model(*place));
        let unit = selected.scoring.unit(store);
        let (output, target) = (selected.output(*place)?, selected.target(*place)?);
        let repeated = store.folds.iter().any(|fold| fold.cv_repetition > 0);
        // The run has a score by scan for each way to make one: their keys are the list.
        let own = stored(store, place.model).iter().filter(|score| {
            let key = &score.key;
            let of_target = match target {
                Some(_) => key.target == target,
                None => key.target.is_none() || each.target,
            };
            key.unit == Unit::Scan
                && of_target
                && (key.fold.is_none() || each.fold)
                && (key.output == output || selected.scoring.output.is_none())
        });
        let mut keys = own.map(|score| score.key).collect::<Vec<_>>();
        keys.dedup();
        let metrics = metrics_of(selected, *place);
        let seeds = fold_seeds(store, model);
        for key in keys {
            let of_output = &model.outputs[key.output as usize];
            let wanted = Wanted {
                output: key.output,
                ..selected.wanted(*place, key.partition, key.fold.map(Predictor::Fold))?
            };
            let named = key.target.or((of_output.targets.len() == 1).then_some(0));
            let named = named.map(|at| of_output.targets[at as usize] as usize);
            let several = model.outputs.len() > 1;
            let definition = definition(&key, repeated);
            partitions.insert(key.partition);
            let fold = key.fold.map(|fold| &*store.folds[fold as usize].name);
            let seed = fold.and_then(|fold| seeds.get(fold).copied());
            for metric in &metrics {
                let score = selected.score_of(*place, &wanted, key.basis, metric, key.target);
                lines.push(
                    [
                        Some(&model.id),
                        Some(&key.partition.to_string()),
                        Some(&key.basis.to_string()),
                        fold,
                        Some(unit_name(unit)),
                        several.then(|| of_output.name.as_deref().unwrap_or_default()),
                        named
                            .filter(|_| store.samples.targets.len() > 1)
                            .map(|at| store.samples.targets[at].name.as_str()),
                        None,
                        Some(&metric.to_string()),
                        reason_of(&score),
                    ],
                    value_of(&score).unwrap_or(f64::NAN),
                    score.count,
                    seed,
                );
                definitions.push(Some(&definition));
            }
        }
    }
    Ok(answer(
        lines.table(definitions, notes_on(selected, &partitions)),
    ))
}

/// The seed that the library of a model received in each fold, by the name of the fold.
fn fold_seeds(store: &RunStore, model: &Model) -> HashMap<String, i64> {
    let fits = store.run.random_state["fits"].as_array();
    let own = fits.into_iter().flatten().filter(|fit| {
        fit["step"] == model.node.as_str() && fit["variant_id"] == model.variant.as_str()
    });
    own.filter_map(|fit| Some((fold_name(fit["fold_id"].as_str()?), fit["seed"].as_i64()?)))
        .collect()
}

/// The metrics of the task, then those of the user.
fn metrics_of(selected: &Selected, place: Place) -> Vec<Metric> {
    let store = selected.store(place);
    let scaled = store
        .selection
        .as_ref()
        .is_some_and(|one| one.scales.is_some());
    let native = RegressionMetricKind::for_task(store.run.task == Task::Classification);
    let native = native.filter(|metric| scaled || metric.name() != "rmse_scaled");
    let custom = selected.index(place).custom.iter().cloned();
    native
        .map(Metric::Native)
        .chain(custom.map(Metric::Custom))
        .collect()
}

/// How a score is made, for who reads it without the documentation.
fn definition(key: &ScoreKey, repeated: bool) -> String {
    let of_folds = matches!(key.partition, Partition::Cv | Partition::Validation);
    let text = match key.basis {
        Basis::Pooled if key.fold.is_some() => "the predictions of this fold",
        Basis::Pooled if of_folds && repeated => {
            "the mean over the repetitions of the score of all their predictions together"
        }
        Basis::Pooled if of_folds => "all the predictions of the folds together",
        Basis::Pooled => "the predictions of the model refitted on all the training rows",
        Basis::Mean => "the mean of the scores of the folds",
        Basis::Weighted => "the mean of the scores of the folds, weighted by their rows",
        Basis::Min => "the lowest score of a fold",
        Basis::Max => "the highest score of a fold",
        Basis::Average => "the mean prediction of the folds",
        Basis::WeightedAverage => "the weighted mean prediction of the folds",
    };
    text.into()
}

/// Precision, recall and F1 of each class, on all the predictions of each partition.
fn class_scores(
    selected: &Selected,
    place: Place,
    lines: &mut ScoreLines,
    definitions: &mut TextCells,
    partitions: &mut BTreeSet<Partition>,
) -> Result<(), String> {
    let (store, model) = (selected.store(place), selected.model(place));
    if store.run.task != Task::Classification {
        return Err(format!(
            "`{}` predicts numbers: `each=\"class\"` is for classes",
            model.name
        ));
    }
    let output = selected.output(place)?;
    let Some(of_output) = model.outputs.get(output as usize) else {
        return Ok(());
    };
    let wanted = selected.target(place)?;
    let predicted = evaluations(store, place.model).iter();
    let predicted = predicted.map(|one| one.partition).collect::<BTreeSet<_>>();
    let (reader, width) = (selected.reader(place)?, of_output.targets.len());
    let of_class = [
        (
            "precision",
            "among the samples predicted in the class, the share that is in it",
        ),
        (
            "recall",
            "among the samples of the class, the share that is predicted in it",
        ),
        (
            "f1",
            "the harmonic mean of the precision and the recall of the class",
        ),
    ];
    for partition in predicted {
        let asked = selected.wanted(place, partition, None)?;
        partitions.insert(partition);
        for (column, target) in of_output.targets.iter().enumerate() {
            if wanted.is_some_and(|wanted| wanted as usize != column) {
                continue;
            }
            let target = &store.samples.targets[*target as usize];
            let classes = target.classes.iter().flatten();
            let scores = reader.class_scores(&asked, column as u32);
            for (class, scores) in classes.zip(scores) {
                for ((metric, definition), (value, count)) in of_class.iter().zip(scores) {
                    let value = value.map_err(|Undefined(why)| why);
                    lines.push(
                        [
                            Some(&model.id),
                            Some(&partition.to_string()),
                            Some(&Basis::Pooled.to_string()),
                            None,
                            Some(unit_name(selected.scoring.unit(store))),
                            (model.outputs.len() > 1)
                                .then(|| of_output.name.as_deref().unwrap_or_default()),
                            (width > 1).then_some(target.name.as_str()),
                            Some(class),
                            Some(metric),
                            value.as_ref().err().map(String::as_str),
                        ],
                        value.as_ref().copied().unwrap_or(f64::NAN),
                        count,
                        None,
                    );
                    definitions.push(Some(definition));
                }
            }
        }
    }
    Ok(())
}

/// The trainings of each model on the folds, with the metric of the run on each partition.
pub fn folds(selected: &Selected) -> Result<Answer, String> {
    let mut lines = Lines::new(&[
        "model",
        "fold",
        "#cv_repetition",
        "#n_train",
        "#n_predicted",
        "state",
        "error",
        "#seconds",
        "#n_features",
        "#weight_test",
        "#weight_train",
    ]);
    let mut partitions = BTreeSet::new();
    for place in &selected.models {
        let (store, id) = (selected.store(*place), &selected.model(*place).id);
        let metric = &selected.usual_score(*place).metric;
        let (reader, target) = (selected.reader(*place)?, selected.target(*place)?);
        let output = selected.output(*place)?;
        for fit in fits(store, place.model) {
            let Some(at) = fit.fold else {
                continue;
            };
            let fold = &store.folds[at as usize];
            let own = evaluations(store, place.model).iter();
            let own =
                own.filter(|one| one.output == output && one.predictor == Predictor::Fold(at));
            let held =
                |one: &&Evaluation| matches!(one.partition, Partition::Cv | Partition::Validation);
            let predicted = own.clone().find(held).map(|one| one.rows.len());
            let mut cells = vec![
                ("model".to_owned(), json!(id)),
                ("fold".into(), json!(fold.name)),
                ("cv_repetition".into(), json!(fold.cv_repetition)),
                ("n_train".into(), json!(fit.n_learned)),
                ("n_predicted".into(), json!(predicted)),
                ("state".into(), json!(state_of(fit))),
                ("error".into(), json!(failure(&fit.state))),
                ("seconds".into(), json!(fit.seconds)),
                ("n_features".into(), json!(fit.n_features)),
                ("weight_test".into(), json!(fit.weight_test)),
                ("weight_train".into(), json!(fit.weight_train)),
            ];
            let params = fit.params.iter();
            cells.extend(params.map(|(name, value)| (format!("params.{name}"), value.clone())));
            for one in own {
                partitions.insert(one.partition);
                let wanted = selected.wanted(*place, one.partition, Some(one.predictor))?;
                let score = reader.score(&wanted, Basis::Pooled, metric, target);
                cells.push((
                    format!("{}.{metric}", one.partition),
                    json!(value_of(&score)),
                ));
            }
            lines.push(cells);
        }
    }
    Ok(answer(
        lines.table("folds", notes_on(selected, &partitions)),
    ))
}

fn state_of(fit: &Fit) -> &'static str {
    match fit.state {
        FitState::Completed => "complete",
        FitState::Failed(_) => "failed",
        FitState::Skipped(_) => "skipped",
    }
}

/// The runs of a question: those of the selected models, or all of them, also without a model.
pub fn runs_of<'a>(selected: &Selected<'a>) -> Vec<(usize, &'a RunStore)> {
    let stores = match selected.narrowed {
        true => selected.stores(),
        false => (0..selected.results.stores.len()).collect(),
    };
    let stores = stores.into_iter();
    stores
        .map(|store| (store, &*selected.results.stores[store]))
        .collect()
}

/// The chosen model of a run.
fn chosen_of(store: usize, run: &RunStore) -> Option<Place> {
    let model = run.selection.as_ref()?.chosen?;
    Some(Place { store, model })
}

/// The best model of a line, with the score that ranks it and its test score.
fn best_cells(selected: &Selected, best: Option<Place>) -> Vec<(&'static str, Value)> {
    let Some(place) = best else {
        return Vec::new();
    };
    let model = selected.model(place);
    let score = selected.usual_score(place);
    let test = ScoreName {
        partition: Partition::Test,
        basis: Basis::Pooled,
        metric: score.metric.clone(),
    };
    let value = |name| json!(value_of(&selected.own_score(place, name)));
    let chose = choosing_value(selected, place);
    let chose = chose.unwrap_or_else(|| selected.own_score(place, score));
    vec![
        ("best", json!(model.id)),
        ("best_name", json!(model.name)),
        ("score", json!(score.to_string())),
        ("value", json!(value_of(&chose))),
        ("test", value(&test)),
    ]
}

/// How many models of a run gave nothing.
pub fn n_failed(selected: &Selected, store: usize) -> usize {
    let models = 0..selected.results.stores[store].models.len() as u32;
    models
        .filter(|model| {
            state(
                selected,
                Place {
                    store,
                    model: *model,
                },
            ) == "failed"
        })
        .count()
}

/// Whether the run gave a model.
fn status(run: &RunStore) -> &'static str {
    let trained = run.fits.iter().any(|fit| fit.state == FitState::Completed);
    let predicted = !run.evaluations.is_empty();
    match (
        trained || predicted,
        run.run.started.is_some() && run.run.completed.is_none(),
    ) {
        (true, false) => "finished",
        (true, true) => "incomplete",
        (false, _) => "failed",
    }
}

pub fn runs(selected: &Selected) -> Answer {
    let mut lines = Lines::new(&[
        "run",
        "name",
        "dataset",
        "status",
        "started",
        "completed",
        "#n_models",
        "#n_failed",
        "best",
        "best_name",
        "score",
        "#value",
        "#test",
    ]);
    for (store, run) in runs_of(selected) {
        let header = &run.run;
        let name = (!header.name.is_empty()).then_some(&header.name);
        let mut cells = vec![
            ("run", json!(header.id)),
            ("name", json!(name)),
            ("dataset", json!(header.dataset)),
            ("status", json!(status(run))),
            ("started", json!(header.started)),
            ("completed", json!(header.completed)),
            ("n_models", json!(run.models.len())),
            ("n_failed", json!(n_failed(selected, store))),
        ];
        cells.extend(best_cells(selected, chosen_of(store, run)));
        lines.push(cells);
    }
    answer(lines.table("runs", selected.notes.clone()))
}

/// The best model of each dataset, among those that its runs chose. The text says why a dataset
/// has none.
pub fn best_of_datasets<'a>(
    selected: &Selected<'a>,
) -> Vec<(&'a str, Vec<usize>, Result<Place, String>)> {
    let mut datasets: Vec<(&str, Vec<usize>)> = Vec::new();
    for (store, run) in runs_of(selected) {
        let name = run.run.dataset.as_str();
        match datasets.iter_mut().find(|(own, _)| *own == name) {
            Some((_, stores)) => stores.push(store),
            None => datasets.push((name, vec![store])),
        }
    }
    let mut compared = Selected::of(selected.results, &[]);
    let found = datasets.into_iter().map(|(name, stores)| {
        let chosen = stores.iter();
        let chosen = chosen.filter_map(|at| chosen_of(*at, &selected.results.stores[*at]));
        let chosen = chosen.collect::<Vec<_>>();
        let best = match (&chosen[..], &mut compared) {
            ([], _) => Err(format!("no run on `{name}` chose a model")),
            ([only], _) => Ok(*only),
            (_, Err(error)) => Err(error.clone()),
            (_, Ok(compared)) => {
                compared.models = chosen.to_vec();
                rank(compared, &Order::default()).and_then(|ranking| {
                    let first = ranking.groups.iter().flat_map(|group| &group.ranked).next();
                    let first = first.map(|ranked| ranked.place);
                    first.ok_or_else(|| format!("no model on `{name}` has the score that ranks"))
                })
            }
        };
        (name, stores, best)
    });
    found.collect()
}

pub fn datasets(selected: &Selected) -> Answer {
    let mut lines = Lines::new(&[
        "dataset",
        "#n_runs",
        "#n_models",
        "best",
        "best_name",
        "score",
        "#value",
        "#test",
    ]);
    let mut notes = selected.notes.clone();
    for (name, stores, best) in best_of_datasets(selected) {
        let models = stores
            .iter()
            .map(|store| selected.results.stores[*store].models.len());
        let mut cells = vec![
            ("dataset", json!(name)),
            ("n_runs", json!(stores.len())),
            ("n_models", json!(models.sum::<usize>())),
        ];
        match best {
            Ok(best) => cells.extend(best_cells(selected, Some(best))),
            Err(reason) => notes.push(format!("no best model for `{name}`: {reason}")),
        }
        lines.push(cells);
    }
    answer(lines.table("datasets", notes))
}

/// The selected models, to leave the records of the others out. None keeps all of them.
fn kept(selected: &Selected) -> Option<HashSet<Place>> {
    selected
        .narrowed
        .then(|| selected.models.iter().copied().collect())
}

fn is_kept(kept: &Option<HashSet<Place>>, store: usize, model: Option<u32>) -> bool {
    kept.as_ref()
        .is_none_or(|kept| model.is_some_and(|model| kept.contains(&Place { store, model })))
}

pub fn failures(selected: &Selected) -> Answer {
    let kept = kept(selected);
    let mut lines = Lines::new(&["model", "name", "run", "stage", "fold", "message"]);
    for (store, run) in runs_of(selected) {
        for one in &run.failures {
            if !is_kept(&kept, store, one.model) {
                continue;
            }
            let model = one.model.map(|model| &run.models[model as usize]);
            lines.push([
                ("model", json!(model.map(|model| &model.id))),
                ("name", json!(model.map(|model| &model.name))),
                ("run", json!(run.run.id)),
                ("stage", json!(one.stage)),
                ("fold", json!(one.fold)),
                ("message", json!(one.message)),
            ]);
        }
    }
    answer(lines.table("failures", Vec::new()))
}

/// The trials of each search, in the order of the search.
pub fn searches(selected: &Selected) -> Answer {
    let kept = kept(selected);
    let mut lines = Lines::new(&[
        "model", "run", "fold", "#trial", "steps", "operator", "state", "#score", "metric",
        "#seconds", "engine", "sampler", "seed", "best", "error",
    ]);
    for (store, run) in runs_of(selected) {
        for search in &run.searches {
            let of_run = search.model.is_none();
            let fold = match search.fold {
                Some(fold) => json!(run.folds[fold as usize].name),
                None if of_run => Value::Null,
                None => json!("refit"),
            };
            // A trial also has the fixed values of `train_params`.
            let best = search.trials.iter().position(|trial| {
                let mut chosen = search.params.iter();
                trial.score.is_some()
                    && trial.score == search.score
                    && chosen.all(|(name, value)| trial.params.get(name) == Some(value))
            });
            for (at, trial) in search.trials.iter().enumerate() {
                let model = search.model.or(trial.model);
                if !is_kept(&kept, store, model) {
                    continue;
                }
                let of_search = |name: &str| json!(search.optimizer.get(name));
                let id = model.map(|model| &run.models[model as usize].id);
                let (operator, steps) = trial.operators.split_last().unzip();
                let steps = steps.filter(|steps| !steps.is_empty());
                let cells = [
                    ("model", json!(id)),
                    ("run", json!(run.run.id)),
                    ("fold", fold.clone()),
                    ("trial", json!(at + 1)),
                    ("steps", json!(steps.map(|steps| steps.join(", ")))),
                    ("operator", json!(operator)),
                    ("state", json!(trial.state)),
                    ("score", json!(trial.score)),
                    ("metric", json!(search.metric)),
                    ("seconds", json!(trial.seconds)),
                    ("engine", of_search("engine")),
                    ("sampler", of_search("sampler")),
                    ("seed", of_search("seed")),
                    ("best", json!(best == Some(at))),
                    ("error", json!(trial.error)),
                ];
                let cells = cells
                    .into_iter()
                    .map(|(name, value)| (name.to_owned(), value));
                let params = trial.params.iter();
                let params = params.map(|(name, value)| (format!("params.{name}"), value.clone()));
                lines.push(cells.chain(params));
            }
        }
    }
    answer(lines.table("searches", Vec::new()))
}

/// Where the models of a run are in its graph.
fn by_node(run: &RunStore) -> HashMap<(&str, &str), u32> {
    let models = run.models.iter().zip(0..);
    models
        .map(|(model, at)| ((model.variant.as_str(), model.node.as_str()), at))
        .collect()
}

/// What a method chose inside its training, such as its number of components.
pub fn choices(selected: &Selected) -> Answer {
    let kept = kept(selected);
    let mut lines = Lines::new(&["model", "run", "node", "method", "entry", "value"]);
    for (store, run) in runs_of(selected) {
        let models = by_node(run);
        let edges = run.run.extra.get(GRAPH).map(|graph| &graph["edges"]);
        let edges = edges.and_then(Value::as_array).into_iter().flatten();
        let mut after: HashMap<&str, Vec<&str>> = HashMap::new();
        for edge in edges {
            let node = |end: &str| edge[end]["node_id"].as_str().unwrap_or_default();
            after
                .entry(node("source"))
                .or_default()
                .push(node("target"));
        }
        // The model of this node, or those that read this step without another model between.
        let of_step = |variant: &str, node: &str| {
            let (mut open, mut seen, mut found) = (vec![node], HashSet::new(), BTreeSet::new());
            while let Some(node) = open.pop() {
                if !seen.insert(node) {
                    continue;
                }
                match models.get(&(variant, node)) {
                    Some(model) => drop(found.insert(*model)),
                    None => open.extend(after.get(node).into_iter().flatten()),
                }
            }
            found
        };
        // The comparison of the instruments is before every model of the run.
        let compared = run.run.extra.get(TRANSFER_CHOICE);
        for (entry, value) in compared.into_iter().flat_map(transfer_entries) {
            lines.push([
                ("run", json!(run.run.id)),
                ("method", json!("auto_transfer_preproc")),
                ("entry", json!(entry)),
                ("value", value),
            ]);
        }
        let all = run.run.extra.get("choices").and_then(Value::as_array);
        for choice in all.into_iter().flatten() {
            let text = |name: &str| choice[name].as_str().unwrap_or_default();
            let found = of_step(text("variant_id"), text("node_id"));
            let found = match found.is_empty() {
                true => vec![None],
                false => found.into_iter().map(Some).collect(),
            };
            let entries = choice["entries"].as_object().into_iter().flatten();
            let entries = found
                .into_iter()
                .flat_map(|model| entries.clone().map(move |one| (model, one)));
            for (model, (entry, value)) in entries {
                if !is_kept(&kept, store, model) {
                    continue;
                }
                let id = model.map(|model| &run.models[model as usize].id);
                lines.push([
                    ("model", json!(id)),
                    ("run", json!(run.run.id)),
                    ("node", choice["node_id"].clone()),
                    ("method", choice["method_id"].clone()),
                    ("entry", json!(entry)),
                    ("value", value.clone()),
                ]);
            }
        }
    }
    answer(lines.table("choices", Vec::new()))
}

/// What `auto_transfer_preproc` compared and chose: the chains from the best one, then their
/// scores and their measures in the same order.
fn transfer_entries(choice: &Value) -> Vec<(String, Value)> {
    let listed = |name: &str| choice[name].as_array().into_iter().flatten();
    let chain = |steps: &Value| match chain_names(steps.as_array().map_or(&[], Vec::as_slice)) {
        names if names.is_empty() => "no step".into(),
        names => names,
    };
    let of_chains = |value: &dyn Fn(&Value) -> Value| listed("ranking").map(value).collect();
    let mut entries = vec![
        ("chosen".into(), listed("chosen").map(chain).collect()),
        (
            "ranking".into(),
            of_chains(&|one| json!(chain(&one["steps"]))),
        ),
        ("score".into(), of_chains(&|one| one["score"].clone())),
    ];
    let raw = choice["raw"].as_object().into_iter().flatten();
    for (measure, _) in raw.clone() {
        let values = of_chains(&|one| one["measures"][measure].clone());
        entries.push((measure.clone(), values));
    }
    entries.extend(raw.map(|(measure, value)| (format!("raw.{measure}"), value.clone())));
    entries.extend(["n_train", "n_test"].map(|name| (name.into(), choice[name].clone())));
    // Raw spectra can have no value for a measure.
    entries.retain(|(_, value)| !value.is_null());
    entries
}

/// Which samples each fold learns and predicts.
pub fn fold_samples(selected: &Selected) -> Answer {
    let (mut dataset, mut fold_name, mut sample, mut scan, mut role) = (
        TextCells::default(),
        TextCells::default(),
        TextCells::default(),
        TextCells::default(),
        TextCells::default(),
    );
    let mut repetition = Vec::new();
    let runs = runs_of(selected);
    for (at, (_, run)) in runs.iter().enumerate() {
        // Several runs of one recipe on a dataset have the same folds: they are listed once.
        let same = |other: &RunStore| {
            let same = dag_ml_results::common::same_dataset(other, run);
            same == Some(true) && other.folds == run.folds
        };
        if runs[..at].iter().any(|(_, other)| same(other)) {
            continue;
        }
        for fold in &run.folds {
            for (rows, word) in [(&fold.learned, "learned"), (&fold.predicted, "predicted")] {
                for row in rows.iter().map(|row| *row as usize) {
                    let name = run.samples.names[row].as_str();
                    let of_sample = run.samples.sample.as_ref();
                    let of_sample = of_sample.and_then(|labels| label(labels, row));
                    dataset.push(Some(&run.run.dataset));
                    fold_name.push(Some(&fold.name));
                    sample.push(Some(of_sample.unwrap_or(name)));
                    scan.push(of_sample.map(|_| name));
                    role.push(Some(word));
                    repetition.push(Some(i64::from(fold.cv_repetition)));
                }
            }
        }
    }
    let rows = repetition.len();
    let mut columns = vec![
        ("dataset".into(), dataset.column()),
        ("cv_repetition".into(), integers(repetition)),
        ("fold".into(), fold_name.column()),
        ("sample_ids".into(), sample.column()),
    ];
    if scan.has_text() {
        columns.push(("scan_ids".into(), scan.column()));
    }
    columns.push(("role".into(), role.column()));
    answer(Table {
        name: "fold_samples".into(),
        columns,
        rows,
        notes: Vec::new(),
    })
}

/// The time of each step. A step that several models share has no model.
pub fn timings(selected: &Selected) -> Answer {
    let kept = kept(selected);
    let (mut model, mut step, mut fold, mut phase) = (
        TextCells::default(),
        TextCells::default(),
        TextCells::default(),
        TextCells::default(),
    );
    let mut seconds = Vec::new();
    for (store, run) in runs_of(selected) {
        let models = by_node(run);
        let mut of_variant = BTreeMap::<&str, Vec<u32>>::new();
        for (one, at) in run.models.iter().zip(0..) {
            of_variant.entry(&one.variant).or_default().push(at);
        }
        // A step without a variant is one of the chosen model.
        let chosen = chosen_of(store, run).map(|place| &run.models[place.model as usize]);
        let usual = chosen
            .map(|model| model.variant.as_str())
            .unwrap_or_default();
        for timing in &run.run.timings.0 {
            let variant = timing.variant_id.as_ref().map_or(usual, |id| id.as_str());
            let own = models.get(&(variant, timing.node_id.as_str())).copied();
            let own = own.or_else(|| match of_variant.get(variant).map(Vec::as_slice) {
                Some([only]) => Some(*only),
                _ => None,
            });
            if !is_kept(&kept, store, own) {
                continue;
            }
            let word = json!(timing.phase);
            let word = word.as_str().unwrap_or_default().to_lowercase();
            model.push(own.map(|own| run.models[own as usize].id.as_str()));
            step.push(Some(timing.node_id.as_str()));
            fold.push(timing.fold_id.as_ref().map(|fold| fold.as_str()));
            phase.push(Some(&word));
            seconds.push(timing.elapsed_ns as f64 * 1e-9);
        }
    }
    answer(Table {
        name: "timings".into(),
        rows: seconds.len(),
        columns: vec![
            ("model".into(), model.column()),
            ("step".into(), step.column()),
            ("fold".into(), fold.column()),
            ("phase".into(), phase.column()),
            ("seconds".into(), numbers(seconds)),
        ],
        notes: Vec::new(),
    })
}

/// A fingerprint of the folds: who learns and who is predicted, by name. None for a file without
/// the names of the rows.
fn folds_id(run: &RunStore) -> Option<String> {
    let names = |rows: &[u32]| {
        let names = rows
            .iter()
            .map(|row| run.samples.names[*row as usize].as_str());
        names.collect::<Vec<_>>()
    };
    let folds = run.folds.iter().map(|fold| {
        json!([
            fold.cv_repetition,
            fold.held_out,
            names(&fold.learned),
            names(&fold.predicted)
        ])
    });
    let text = Value::from_iter(folds).to_string();
    (!run.folds.is_empty() && !run.run.dataset_id.is_empty())
        .then(|| crate::archive_codec::sha256(text.as_bytes()))
}

/// The operator of a step that a host ran: its language, its library and the program.
fn ran_by(own: &Value) -> [(&'static str, Value); 5] {
    let id = own["operator"].as_str().unwrap_or_default();
    let (language, operator) = id.split_once(':').unzip();
    let library = own["library"].as_str();
    // The text of a host is `scikit-learn 1.7.2`, or a name alone.
    let parts = library.and_then(|text| text.rsplit_once(' '));
    let parts = parts.filter(|(_, version)| version.starts_with(|c: char| c.is_ascii_digit()));
    [
        ("operator", json!(operator)),
        ("language", json!(language)),
        ("library", json!(parts.map(|(name, _)| name).or(library))),
        ("version", json!(parts.map(|(_, version)| version))),
        ("program", own["version"].clone()),
    ]
}

/// Where each model comes from: its run, its place in the graph, its data and the programs. The
/// steps before it that a library outside Methods ran come after it.
pub fn provenance(selected: &Selected) -> Answer {
    let mut lines = Lines::new(&[
        "model",
        "run",
        "variant",
        "node",
        "operator",
        "language",
        "library",
        "version",
        "program",
        "recipe_id",
        "dataset_id",
        "folds_id",
        "nirs4all",
        "methods",
    ]);
    let mut folds = HashMap::new();
    for place in &selected.models {
        let (store, model) = (selected.store(*place), selected.model(*place));
        let folds = folds.entry(place.store).or_insert_with(|| folds_id(store));
        let operators = store.run.extra.get("operators");
        let operators = operators.and_then(Value::as_object);
        let of_node = |node: &str| operators.and_then(|all| all.get(node));
        let before = operators.map_or_else(Vec::new, |_| steps_before(store, &model.node));
        let steps = before.into_iter().filter(|node| of_node(node).is_some());
        for node in std::iter::once(model.node.as_str()).chain(steps) {
            let cells = [
                ("model", json!(model.id)),
                ("run", json!(store.run.id)),
                ("variant", json!(model.variant)),
                ("node", json!(node)),
                ("recipe_id", json!(model.recipe_id)),
                ("dataset_id", json!(store.run.dataset_id)),
                ("folds_id", json!(folds)),
                ("nirs4all", json!(store.run.versions.get("nirs4all"))),
                ("methods", json!(store.run.versions.get("n4m"))),
            ];
            let host = of_node(node).into_iter().flat_map(ran_by);
            lines.push(cells.into_iter().chain(host));
        }
    }
    answer(lines.table("provenance", Vec::new()))
}

/// The steps of the graph of a run whose results reach this one, in the order of the graph.
fn steps_before<'a>(run: &'a RunStore, node: &'a str) -> Vec<&'a str> {
    let graph = run.run.extra.get(GRAPH).unwrap_or(&Value::Null);
    let all = |name: &str| graph[name].as_array().into_iter().flatten();
    let (mut found, mut next) = (HashSet::new(), vec![node]);
    while let Some(target) = next.pop() {
        for edge in all("edges").filter(|edge| edge["target"]["node_id"] == target) {
            let source = edge["source"]["node_id"].as_str().unwrap_or_default();
            if found.insert(source) {
                next.push(source);
            }
        }
    }
    let nodes = all("nodes").filter_map(|node| node["id"].as_str());
    nodes.filter(|node| found.contains(node)).collect()
}

/// The choice of a run, with the ids of its models.
fn choice(run: &RunStore, selection: &Selection) -> Value {
    let id = |model: u32| run.models[model as usize].id.as_str();
    let ranked = selection.ranked.iter();
    let ranked = ranked.map(|one| json!({"model": id(one.model), "value": one.value}));
    let excluded = selection.excluded.iter();
    let excluded = excluded.map(|one| json!({"model": id(one.model), "reason": one.reason}));
    let refits = selection.refits.iter();
    let refits = refits.map(|one| json!({"model": id(one.model), "selected_by": one.selected_by}));
    json!({
        "score": selection.score, "objective": selection.objective, "unit": selection.unit,
        "scales": selection.scales, "common_rows": selection.common_rows,
        "chosen": selection.chosen.map(id), "effective": selection.effective.map(id),
        "ranked": ranked.collect::<Vec<_>>(), "excluded": excluded.collect::<Vec<_>>(),
        "refits": refits.collect::<Vec<_>>(),
    })
}

/// What the runs say of themselves.
pub fn facts(selected: &Selected) -> Answer {
    let runs = runs_of(selected);
    let once = |texts: fn(&RunStore) -> &Vec<String>| {
        let mut found: Vec<&str> = Vec::new();
        for text in runs.iter().flat_map(|(_, run)| texts(run)) {
            if !found.contains(&text.as_str()) {
                found.push(text);
            }
        }
        found
    };
    let (mut warnings, notices) = (once(|run| &run.run.warnings), once(|run| &run.run.notices));
    if !selected.narrowed {
        warnings.extend(selected.results.warnings.iter().map(String::as_str));
    }
    let of_runs = runs.iter().map(|(_, store)| {
        let run = &store.run;
        json!({
            "id": run.id, "name": run.name, "dataset": run.dataset, "dataset_id": run.dataset_id,
            "task": run.task, "recipe_id": run.recipe_id, "recipe": run.recipe,
            "random_state": run.random_state, "versions": run.versions,
            "warnings": run.warnings, "notices": run.notices,
            "joins_scans": run.joins_scans, "keep_predictions": run.keep_predictions,
            "extra": run.extra,
            "selection": store.selection.as_ref().map(|one| choice(store, one)),
        })
    });
    Answer {
        record: json!({
            "warnings": warnings, "notices": notices, "runs": of_runs.collect::<Vec<_>>(),
            "selection": selected.results.call,
        }),
        ..Answer::default()
    }
}

/// Count what is missing in the results. A check passes when its share is at most `threshold`.
pub fn validate(selected: &Selected, threshold: Option<f64>) -> Result<Answer, String> {
    let threshold = threshold.unwrap_or(0.0);
    if !(0.0..=1.0).contains(&threshold) {
        return Err(format!(
            "`threshold` is a share between 0 and 1, and not {threshold}"
        ));
    }
    let runs = runs_of(selected);
    let candidates = selected
        .models
        .iter()
        .filter(|place| !selected.stays_out(**place));
    let candidates = candidates.copied().collect::<Vec<_>>();
    let unchosen = runs.iter().filter(|(store, run)| {
        let several = run
            .models
            .iter()
            .filter(|model| is_candidate(model))
            .count()
            != 1;
        several && chosen_of(*store, run).is_none()
    });
    let fits = || {
        selected
            .models
            .iter()
            .flat_map(move |place| fits(selected.store(*place), place.model))
    };
    let failed = fits().filter(|fit| matches!(fit.state, FitState::Failed(_)));
    let unscored = candidates.iter().filter(|place| {
        let score = selected.usual_score(**place);
        selected.own_score(**place, score).value.is_err()
    });
    let evaluations = || {
        let models = selected.models.iter();
        models.flat_map(move |place| evaluations(selected.store(*place), place.model))
    };
    let missing = evaluations()
        .map(|one| one.unpredicted.len())
        .sum::<usize>();
    let predicted = evaluations().map(|one| one.rows.len()).sum::<usize>();
    let mut checks = Vec::new();
    for (name, count, total, message) in [
        (
            "choice",
            unchosen.count(),
            runs.len(),
            "runs chose no model",
        ),
        (
            "trainings",
            failed.count(),
            fits().count(),
            "trainings failed",
        ),
        (
            "scores",
            unscored.count(),
            candidates.len(),
            "models have no score to rank them",
        ),
        (
            "predictions",
            missing,
            missing + predicted,
            "predictions are missing",
        ),
    ] {
        let share = if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        };
        checks.push(json!({
            "name": name, "valid": share <= threshold, "count": count, "total": total,
            "share": share, "message": format!("{count} of {total} {message}"),
        }));
    }
    let valid = checks.iter().all(|check| check["valid"] == true);
    // Not a defect of the run: a metric can have no value, such as R2 of equal values.
    let undefined = selected.models.iter().flat_map(|place| {
        let own = stored(selected.store(*place), place.model).iter();
        own.filter(|score| score.value.is_err())
    });
    let mut notes = BTreeSet::new();
    for (_, run) in &runs {
        let scans = selected.scoring.scans(run);
        notes.extend(not_independent(run, &scans).into_values());
    }
    Ok(Answer {
        record: json!({
            "valid": valid, "threshold": threshold, "checks": checks,
            "n_undefined_scores": undefined.count(), "notes": notes,
        }),
        ..Answer::default()
    })
}

fn is_candidate(model: &Model) -> bool {
    model.role == ModelRole::Candidate
}

/// The text of a row. None for a row without one.
pub fn label(labels: &Labels, row: usize) -> Option<&str> {
    labels
        .values
        .get(labels.codes[row] as usize)
        .map(String::as_str)
}
