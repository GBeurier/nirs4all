//! What people read: the report of the models, the text of a result, and the preprocessings of the
//! best models as steps of a next recipe.
use std::collections::BTreeSet;

use dag_ml_core::{RegressionMetricKind, Undefined};
use dag_ml_results::store::{Basis, Metric, Partition, Predictor, RunStore, Score, Task, Unit};
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Map, Value};

use super::formats::{cells, markdown};
use super::index::{evaluations, refit};
use super::models::{best_of_datasets, chosen, n_failed, runs_of};
use super::question::OneOrMore;
use super::ranking::{rank, Order};
use super::select::{failure, like, Place, Selected};
use super::summary::spread;
use super::table::{
    names_of, notes_on, numbers, readers_of, unit_name, usual_scores, value_of, Field, Lines,
};
use super::ScoreName;

/// Decimals of a number in a text.
const DIGITS: usize = 4;
/// A text stays short: what comes after is counted.
const MOST_LINES: usize = 20;
const MOST_WARNINGS: usize = 3;
/// How many chains `top_preprocessings` gives when the question does not say it.
const CHAINS: usize = 3;

#[derive(Clone, Copy, PartialEq)]
enum Vocabulary {
    Nirs,
    Ml,
}

impl Vocabulary {
    fn read(name: Option<&str>) -> Result<Self, String> {
        match name {
            None | Some("nirs") => Ok(Self::Nirs),
            Some("ml") => Ok(Self::Ml),
            Some(other) => Err(format!(
                "`{other}` is no vocabulary: `nirs` writes RMSECV and RMSEP, `ml` writes CV score \
                 and test score"
            )),
        }
    }

    /// The title of a score in the report.
    fn title(self, score: &ScoreName) -> String {
        let rmse = score.metric == Metric::Native(RegressionMetricKind::Rmse);
        let metric = metric_title(&score.metric);
        let first = match (self, score.partition) {
            (Self::Nirs, Partition::Cv) if rmse => "RMSECV".into(),
            (Self::Nirs, Partition::Validation) if rmse => "RMSEV".into(),
            (Self::Nirs, Partition::Test) if rmse => "RMSEP".into(),
            (Self::Nirs, Partition::Train) if rmse => "RMSEC".into(),
            (Self::Nirs, partition) => format!("{} {metric}", partition_title(partition)),
            (Self::Ml, partition) => format!("{} score", partition_title(partition)),
        };
        let basis = match score.basis {
            Basis::Pooled => return first,
            Basis::Mean => "mean of the folds",
            Basis::Weighted => "weighted mean of the folds",
            Basis::Min => "lowest fold",
            Basis::Max => "highest fold",
            Basis::Average => "mean prediction",
            Basis::WeightedAverage => "weighted mean prediction",
        };
        format!("{first}, {basis}")
    }
}

fn partition_title(partition: Partition) -> &'static str {
    match partition {
        Partition::Cv => "CV",
        Partition::Validation => "Validation",
        Partition::Test => "Test",
        Partition::Train => "Train",
        Partition::New => "New samples",
    }
}

/// `balanced_accuracy` is `balanced accuracy`, and `rpd` is `RPD`.
fn metric_title(metric: &Metric) -> String {
    let name = metric.to_string();
    match name.as_str() {
        "mse" | "rmse" | "mae" | "r2" | "sep" | "rpd" | "rpiq" => name.to_uppercase(),
        "roc_auc" => "ROC AUC".into(),
        "rpd_rmse" => "RPD (SD / RMSE)".into(),
        _ => name.replace('_', " "),
    }
}

/// The units of a report: both of them when the run joins the scans of a sample, unless the
/// question chose. None is the unit of the question.
fn units(selected: &Selected, store: &RunStore) -> Vec<Option<Unit>> {
    let asked = selected.scoring.unit.is_some() || selected.scoring.joining.is_some();
    match !asked && store.unit() == Unit::Sample {
        true => vec![Some(Unit::Scan), Some(Unit::Sample)],
        false => vec![None],
    }
}

/// The same question with its models best first, then those without a score.
fn best_first<'a>(selected: &Selected<'a>) -> Result<Selected<'a>, String> {
    let mut sorted = selected.sorted(&Order::default())?;
    let groups = sorted.ranking.iter().flat_map(|ranking| &ranking.groups);
    let places = groups.flat_map(|group| {
        let ranked = group.ranked.iter().map(|one| one.place);
        ranked.chain(group.excluded.iter().map(|one| one.place))
    });
    sorted.models = places.collect();
    Ok(sorted)
}

/// The scores of a report: the usual ones, then those of the mean predictions of the folds.
fn report_scores(selected: &Selected) -> Vec<ScoreName> {
    let mut names = usual_scores(selected);
    for store in selected.stores() {
        let place = Place { store, model: 0 };
        for basis in [Basis::Average, Basis::WeightedAverage] {
            let name = ScoreName {
                partition: Partition::Test,
                basis,
                metric: selected.usual_score(place).metric.clone(),
            };
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// One line for each model, with the words of a laboratory or those of machine learning.
pub fn report(selected: &Selected, vocabulary: Option<&str>) -> Result<Answer, String> {
    let vocabulary = Vocabulary::read(vocabulary)?;
    let mut notes = Vec::new();
    let sorted = selected.ranking.is_none().then(|| best_first(selected));
    let selected = match &sorted {
        Some(Ok(sorted)) => sorted,
        Some(Err(reason)) => {
            notes.push(format!(
                "the models are in the order of the recipe: {reason}"
            ));
            selected
        }
        None => selected,
    };
    let places = selected
        .models
        .iter()
        .copied()
        .filter(|place| !selected.stays_out(*place));
    let places = places.collect::<Vec<_>>();
    if places.is_empty() {
        return Err("no model is selected: there is nothing to report".into());
    }
    let stores = places
        .iter()
        .map(|place| place.store)
        .collect::<BTreeSet<_>>();
    let mut fields = vec!["id", "name", "preprocessings"];
    if selected.datasets(&places).len() > 1 {
        fields.push("dataset");
    }
    if stores.len() > 1 {
        fields.push("run");
    }
    let mut lines = Lines::new(&fields);
    let describe = |names: &[&'static str], place: Place| {
        let values = names
            .iter()
            .map(|name| (name.to_string(), Field::Of(*name).value(selected, place)));
        values.collect::<Vec<_>>()
    };

    // A column that no model fills says nothing, except that of the score that ranks.
    let mut columns = Map::new();
    let mut shown = Vec::new();
    let mut partitions = BTreeSet::new();
    let mut both = Vec::new();
    for store in &stores {
        for unit in units(selected, &selected.results.stores[*store]) {
            if !both.contains(&unit) {
                both.push(unit);
            }
        }
    }
    for name in report_scores(selected) {
        for unit in &both {
            let scores = places.iter().map(|place| {
                value_of(&match unit {
                    None => selected.score(*place, &name),
                    Some(_) => selected.score_by_unit(*place, &name, *unit),
                })
            });
            let scores = scores.collect::<Vec<_>>();
            let ranks = places
                .iter()
                .any(|place| *selected.usual_score(*place) == name);
            if !ranks && scores.iter().all(Option::is_none) {
                continue;
            }
            let mut title = vocabulary.title(&name);
            if shown
                .iter()
                .any(|(own, _, score)| *own == title && *score != name)
            {
                // `CV score` is that of two metrics.
                title = format!("{title} ({})", name.metric);
            }
            let heading = match unit {
                Some(unit) if both.len() > 1 => format!("{title} (by {})", unit_name(*unit)),
                _ => title.clone(),
            };
            columns.insert(
                heading.clone(),
                json!({"score": name.to_string(), "unit": unit.map(unit_name)}),
            );
            partitions.insert(name.partition);
            shown.push((title, (heading, scores), name.clone()));
        }
    }
    for (at, place) in places.iter().enumerate() {
        let mut cells = describe(&fields, *place);
        if vocabulary == Vocabulary::Ml {
            let metric = selected.usual_score(*place).metric.to_string();
            cells.push(("metric".into(), json!(metric)));
        }
        let scores = shown
            .iter()
            .map(|(_, (heading, scores), _)| (heading.clone(), json!(scores[at])));
        cells.extend(scores);
        cells.extend(describe(&["n_features", "selected_by", "refitted"], *place));
        lines.push(cells);
    }
    for note in notes_on(selected, &partitions) {
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    let mut tables = vec![lines.table("report", notes)];
    if let [only] = places[..] {
        tables.push(partitions_of(selected, only, vocabulary)?);
    }
    let text = tables
        .iter()
        .map(|table| markdown(table, None, DIGITS))
        .collect::<Vec<_>>();
    Ok(Answer {
        record: json!({"columns": columns}),
        tables,
        text: Some(text.join("\n")),
        ..Answer::default()
    })
}

/// The metrics of the report of one model.
const OF_NUMBERS: [&str; 6] = ["rmse", "mae", "r2", "bias", "sep", "rpd"];
const OF_CLASSES: [&str; 3] = ["accuracy", "balanced_accuracy", "f1_macro"];

/// The scores of one model on each partition, with the statistics of the measured values: a score
/// has a meaning beside the spread of what it predicts.
fn partitions_of(
    selected: &Selected,
    place: Place,
    vocabulary: Vocabulary,
) -> Result<Table, String> {
    let (store, model) = (selected.store(place), selected.model(place));
    let classes = store.run.task == Task::Classification;
    let names = if classes {
        &OF_CLASSES[..]
    } else {
        &OF_NUMBERS[..]
    };
    let usual = selected.usual_score(place).metric.clone();
    let mut metrics = vec![usual];
    for name in names {
        let metric = Metric::from(*name);
        if !metrics.contains(&metric) {
            metrics.push(metric);
        }
    }
    let output = selected.output(place)?;
    let targets = model
        .outputs
        .get(output as usize)
        .map(|output| &output.targets[..]);
    let targets = targets.unwrap_or_default();
    let only = selected.target(place)?;
    let partitions = evaluations(store, place.model)
        .iter()
        .filter(|one| one.output == output);
    let partitions = partitions.map(|one| one.partition).collect::<BTreeSet<_>>();

    let mut missing = BTreeSet::new();
    let mut lines = Lines::new(&["partition"]);
    for partition in &partitions {
        for unit in units(selected, store) {
            // Without a refit, the folds together predict the other rows.
            let of_folds = matches!(partition, Partition::Cv | Partition::Validation);
            let own = evaluations(store, place.model).iter();
            let mut own = own.filter(|one| one.partition == *partition);
            let by_folds = own.all(|one| matches!(one.predictor, Predictor::Fold(_)));
            let averaged = by_folds && !of_folds;
            let predictor = averaged.then_some(Predictor::Average);
            let mut wanted = selected.wanted(place, *partition, predictor)?;
            if let Some(unit) = unit {
                wanted.scans = store.scans(unit);
            }
            let reader = store
                .reader(&wanted.scans)
                .map_err(|missing| missing.to_string())?;
            let rows = reader.rows(&wanted).ok();
            for (at, target) in targets.iter().enumerate() {
                if only.is_some_and(|only| only as usize != at) {
                    continue;
                }
                let target = &store.samples.targets[*target as usize];
                let mut shown = partition_title(*partition).to_owned();
                if averaged {
                    shown += ", mean prediction of the folds";
                }
                let mut cells = vec![("partition".to_owned(), json!(shown))];
                if let Some(unit) = unit {
                    cells.push(("unit".into(), json!(unit_name(unit))));
                }
                if targets.len() > 1 {
                    cells.push(("target".into(), json!(target.name)));
                }
                for metric in &metrics {
                    let asked = (targets.len() > 1).then_some(at as u32);
                    let score = reader.score(&wanted, Basis::Pooled, metric, asked);
                    let title = match vocabulary {
                        Vocabulary::Nirs => metric_title(metric),
                        Vocabulary::Ml => metric.to_string(),
                    };
                    cells.push((title, json!(value_of(&score))));
                }
                if let Some(rows) = &rows {
                    // A sample that several repetitions predict counts once.
                    let first = (0..rows.places.len())
                        .filter(|row| *row == 0 || rows.places[row - 1] != rows.places[*row]);
                    let of_target = first.map(|row| row * targets.len() + at);
                    let known = |cell: &usize| rows.mask.as_ref().is_none_or(|mask| mask[*cell]);
                    let values = of_target
                        .filter(known)
                        .map(|cell| rows.measured.values()[cell]);
                    let values = values.collect::<Vec<_>>();
                    cells.push(("n".into(), json!(values.len())));
                    // The scores stay readable where the Methods library is not.
                    let found = target.classes.is_none().then(|| spread(&values));
                    if let Some(Err(reason)) = &found {
                        missing.insert(format!("no statistics of the measured values: {reason}"));
                    }
                    if let Some(Ok(found)) = found {
                        let share = (found.mean != 0.0).then(|| found.sd / found.mean);
                        for (name, value) in [
                            ("mean", Some(found.mean)),
                            ("median", Some(found.median)),
                            ("min", Some(found.min)),
                            ("max", Some(found.max)),
                            ("sd", Some(found.sd)),
                            ("cv", share),
                        ] {
                            cells.push((format!("measured.{name}"), json!(value)));
                        }
                    }
                }
                lines.push(cells);
            }
        }
    }
    let mut notes = notes_on(selected, &partitions);
    notes.extend(missing);
    Ok(lines.table("partitions", notes))
}

/// A number of a text.
fn shown(value: f64) -> String {
    cells(&numbers([value]), DIGITS).swap_remove(0)
}

/// The steps and the name of a model.
fn title(selected: &Selected, place: Place) -> String {
    let model = selected.model(place);
    match model.preprocessings.as_str() {
        "" => model.name.clone(),
        steps => format!("{steps} > {}", model.name),
    }
}

/// `cv.rmse = 0.4120`, or why there is no score.
fn score_text(name: &ScoreName, score: &Score) -> String {
    match &score.value {
        Ok(value) => format!("{name} = {}", shown(*value)),
        Err(Undefined(reason)) => format!("{name}: none, {reason}"),
    }
}

/// The scores that a person looks at first: the one that chose, its mean over the folds, the test.
fn main_scores(selected: &Selected, place: Place) -> Vec<(ScoreName, Score)> {
    let chose = selected.usual_score(place);
    let on = |partition, basis| ScoreName {
        partition,
        basis,
        metric: chose.metric.clone(),
    };
    let store = selected.store(place);
    let mut names = vec![chose.clone()];
    if chose.partition == Partition::Cv && !store.folds.is_empty() {
        names.push(on(Partition::Cv, Basis::Mean));
    }
    if selected.index(place).partitions.contains(&Partition::Test) {
        names.push(on(Partition::Test, Basis::Pooled));
    }
    names.dedup();
    let scores = names.into_iter().map(|name| {
        let score = selected.score(place, &name);
        (name, score)
    });
    scores.collect()
}

/// What a person reads first.
pub fn text(selected: &Selected) -> Result<Answer, String> {
    let text = match &selected.models[..] {
        _ if !selected.narrowed => text_of_results(selected),
        [] => "No model is selected.".into(),
        [only] => text_of_model(selected, *only)?,
        models => text_of_models(selected, models),
    };
    Ok(Answer {
        text: Some(text),
        ..Answer::default()
    })
}

fn text_of_results(selected: &Selected) -> String {
    let runs = runs_of(selected);
    if runs.is_empty() {
        return "No results yet.".into();
    }
    let datasets = best_of_datasets(selected);
    let single = datasets.len() == 1;
    let mut lines = Vec::new();
    for (name, stores, best) in datasets.iter().take(MOST_LINES) {
        let models = stores
            .iter()
            .map(|store| selected.results.stores[*store].models.len());
        let (models, n_runs) = (models.sum::<usize>(), stores.len());
        let failed = stores
            .iter()
            .map(|store| n_failed(selected, *store))
            .sum::<usize>();
        let mut head = format!("{name}: {}", counted(models, "model"));
        if n_runs > 1 {
            head += &format!(" in {n_runs} runs");
        }
        if failed > 0 {
            head += &format!(", {failed} failed");
        }
        lines.push(head);
        // A run of one model has it, although nothing chose it.
        let best = match (best, single) {
            (Err(_), true) => chosen(selected).map(|(chosen, _)| chosen),
            (best, _) => best.clone(),
        };
        match best {
            Ok(place) => lines.extend(best_lines(selected, place)),
            Err(reason) => lines.push(format!("  No best model: {reason}")),
        }
    }
    if datasets.len() > MOST_LINES {
        lines.push(format!(
            "and {} other datasets",
            datasets.len() - MOST_LINES
        ));
    }
    let mut messages = Vec::new();
    let failures = runs
        .iter()
        .flat_map(|(_, run)| &run.failures)
        .collect::<Vec<_>>();
    if let Some(first) = failures.first() {
        let more = if failures.len() > 1 {
            ", the first one"
        } else {
            ""
        };
        messages.push(format!(
            "{}{more}: {}. See `failures`",
            counted(failures.len(), "failure"),
            first.message.trim_end_matches('.')
        ));
    }
    let mut warnings: Vec<&str> = Vec::new();
    for warning in runs.iter().flat_map(|(_, run)| &run.run.warnings) {
        if !warnings.contains(&warning.as_str()) {
            warnings.push(warning);
        }
    }
    for warning in warnings.iter().take(MOST_WARNINGS) {
        messages.push(format!("Warning: {warning}"));
    }
    if warnings.len() > MOST_WARNINGS {
        let others = counted(warnings.len() - MOST_WARNINGS, "other warning");
        messages.push(format!("and {others}. See `warnings`"));
    }
    lines.extend(messages);
    lines.join("\n")
}

fn counted(count: usize, what: &str) -> String {
    format!("{count} {what}{}", if count == 1 { "" } else { "s" })
}

fn best_lines(selected: &Selected, place: Place) -> Vec<String> {
    let (store, model) = (selected.store(place), selected.model(place));
    let mut lines = vec![format!(
        "  Best model: {} ({})",
        title(selected, place),
        model.id
    )];
    for (name, score) in main_scores(selected, place) {
        lines.push(format!("    {}", score_text(&name, &score)));
    }
    let error = refit(store, place.model).and_then(|fit| failure(&fit.state));
    if let Some(error) = error {
        let effective = store
            .selection
            .as_ref()
            .and_then(|selection| selection.effective);
        let effective = effective.filter(|effective| *effective != place.model);
        let predicts = match effective {
            Some(model) => {
                let place = Place { model, ..place };
                format!(
                    "{} ({}) predicts",
                    title(selected, place),
                    selected.model(place).id
                )
            }
            None => "no model can predict new samples".into(),
        };
        lines.push(format!("  Its refit failed: {error}. {predicts}"));
    }
    lines
}

/// One short line for each model.
fn text_of_models(selected: &Selected, models: &[Place]) -> String {
    let several = selected.datasets(models).len() > 1;
    let line = |(at, place): (usize, &Place)| {
        let scores = main_scores(selected, *place).into_iter();
        let scores = scores.filter(|(_, score)| score.value.is_ok());
        let scores = scores
            .map(|(name, score)| score_text(&name, &score))
            .collect::<Vec<_>>();
        let scores = match scores.is_empty() {
            true => "no score".into(),
            false => scores.join(", "),
        };
        let dataset = match several {
            true => format!("{}: ", selected.store(*place).run.dataset),
            false => String::new(),
        };
        let id = &selected.model(*place).id;
        format!(
            "{}. {dataset}{} ({id}): {scores}",
            at + 1,
            title(selected, *place)
        )
    };
    let mut lines = models
        .iter()
        .enumerate()
        .take(MOST_LINES)
        .map(line)
        .collect::<Vec<_>>();
    if models.len() > MOST_LINES {
        lines.push(format!("and {} other models", models.len() - MOST_LINES));
    }
    lines.extend(selected.notes.iter().map(|note| format!("Note: {note}")));
    lines.join("\n")
}

fn text_of_model(selected: &Selected, place: Place) -> Result<String, String> {
    let (store, model) = (selected.store(place), selected.model(place));
    let mut lines = vec![format!("{} ({})", title(selected, place), model.id)];
    lines.push(format!(
        "  dataset: {}, run: {}",
        store.run.dataset, store.run.id
    ));
    for (label, name) in [
        ("parameters", "params"),
        ("branch", "branch"),
        ("error", "error"),
    ] {
        let value = Field::Of(name).value(selected, place);
        if let Some(text) = value.as_str() {
            lines.push(format!("  {label}: {text}"));
        }
    }
    let readers = readers_of(selected, place);
    if !readers.is_empty() {
        lines.push(format!("  input of: {}", readers.join(", ")));
    }
    for (name, score) in main_scores(selected, place) {
        lines.push(format!("  {}", score_text(&name, &score)));
    }
    let partitions = partitions_of(selected, place, Vocabulary::Nirs)?;
    if partitions.rows > 0 {
        lines.push(String::new());
        lines.push(markdown(&partitions, None, DIGITS));
    }
    Ok(lines.join("\n"))
}

/// The different preprocessings of the best models, as steps for a recipe.
pub fn top_preprocessings(
    selected: &Selected,
    n: Option<usize>,
    by: Option<&str>,
    exclude: Option<&OneOrMore<String>>,
) -> Result<Answer, String> {
    let n = n.unwrap_or(CHAINS);
    let exclude = exclude.map_or_else(Vec::new, OneOrMore::to_vec);
    let datasets = selected.datasets(&selected.models);
    if datasets.len() > 1 {
        return Err(format!(
            "these models are of {} datasets ({}), whose scores do not compare: filter one \
             `dataset`",
            datasets.len(),
            datasets.join(", ")
        ));
    }
    let places = match by {
        None if selected.ranking.is_some() => selected.models.clone(),
        _ => {
            let order = Order {
                by: by.map(String::from),
                ..Order::default()
            };
            let ranking = rank(selected, &order)?;
            let ranked = ranking.groups.iter().flat_map(|group| &group.ranked);
            ranked.map(|ranked| ranked.place).collect()
        }
    };
    let is_excluded = |operator: &str, name: &str| {
        let names = [names_of(operator), names_of(name)].concat();
        let mut names = names.iter().filter_map(Value::as_str);
        names.any(|name| exclude.iter().any(|pattern| like(pattern, name)))
    };
    let (mut chains, mut models) = (Vec::<Value>::new(), Vec::new());
    for place in places {
        if chains.len() == n {
            break;
        }
        let model = selected.model(place);
        let steps = model
            .steps
            .iter()
            .filter(|step| !is_excluded(&step.operator, &step.name));
        let steps = steps.map(|step| json!({"class": step.operator, "params": step.params}));
        let chain = steps.collect::<Value>();
        let is_empty = chain.as_array().is_none_or(Vec::is_empty);
        if !is_empty && !chains.contains(&chain) {
            chains.push(chain);
            models.push(model.id.as_str());
        }
    }
    Ok(Answer {
        record: json!({"steps": chains, "models": models, "notes": selected.notes}),
        ..Answer::default()
    })
}
