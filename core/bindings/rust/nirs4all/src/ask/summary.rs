//! The count, the mean and the spread of the scores of groups of models, or of their folds.
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{MetricObjective, ProcedureOutput};
use dag_ml_results::store::{Basis, Predictor, Score};
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Value};

use super::question::{OneOrMore, Summary};
use super::select::{group_of, Place, Selected};
use super::table::{column, integers, notes_on, numbers, Field};
use super::ScoreName;
use crate::charts::numbers as methods;
use crate::procedure_charts::{run_typed_procedure, MethodRoles};

/// Run a procedure of the Methods library on rows of `columns` numbers: its results by name.
pub(super) fn procedure(
    name: &str,
    params: Value,
    (x, columns): (&[f64], usize),
    y: Option<Vec<f64>>,
    groups: Option<Vec<i64>>,
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    let params = serde_json::from_value(params).map_err(|error| error.to_string())?;
    let mut roles = MethodRoles::default();
    roles.y = y.map(|y| (y, 1));
    roles.groups = groups;
    let name = format!("n4m:{name}");
    let made = run_typed_procedure(&name, &params, x, x.len() / columns, columns, &roles);
    let made = made.map_err(|error| error.to_string())?.into_iter();
    let made = made.filter_map(|output| match output {
        ProcedureOutput::Scalar { name, value } => Some((name, vec![value.0])),
        ProcedureOutput::DoubleMatrix { name, values, .. } => {
            let values = values.into_iter().flatten().map(|value| value.0);
            Some((name, values.collect()))
        }
        _ => None,
    });
    Ok(made.collect())
}

thread_local! {
    /// The limits that were already found, by number of values and level: most lines of a table
    /// have the same number.
    static LIMITS: RefCell<BTreeMap<(usize, u64), f64>> = const { RefCell::new(BTreeMap::new()) };
}

/// The value that a Student variable of `n - 1` degrees of freedom exceeds, on either side, with
/// the probability `1 - level`. Methods has the test and no quantile: this is where its
/// probability crosses this number.
pub(super) fn student_limit(n: usize, level: f64) -> Result<f64, String> {
    let key = (n, level.to_bits());
    if let Some(known) = LIMITS.with_borrow(|limits| limits.get(&key).copied()) {
        return Ok(known);
    }
    let params = json!({"test": "paired_t"});
    let at = |shift: f64| {
        let mut pairs = vec![0.0; 2 * n];
        pairs.chunks_exact_mut(2).for_each(|pair| pair[0] = shift);
        pairs[0] += 1.0;
        pairs[2] -= 1.0;
        let found = procedure(
            "diagnostics.model_comparison",
            params.clone(),
            (&pairs, 2),
            None,
            None,
        )?;
        Ok::<_, String>((found["statistic"][0], found["p_value"][0]))
    };
    let alpha = 1.0 - level;
    let (mut low, mut high) = (0.0, 1.0);
    while at(high)?.1 > alpha {
        (low, high) = (high, 2.0 * high);
    }
    while high - low > 1e-14 * high {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if at(middle)?.1 > alpha {
            low = middle;
        } else {
            high = middle;
        }
    }
    let limit = at(high)?.0;
    LIMITS.with_borrow_mut(|limits| limits.insert(key, limit));
    Ok(limit)
}

/// The scores of one line. Not a number is an empty cell.
#[derive(Clone, Copy, Debug)]
pub(super) struct Spread {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub q1: f64,
    pub q3: f64,
    pub min: f64,
    pub max: f64,
}

/// One value has no spread: its deviation and its quartiles are empty.
pub(super) fn spread(scores: &[f64]) -> Result<Spread, String> {
    let Some(found) = methods::summary(scores)? else {
        let none = f64::NAN;
        return Ok(Spread {
            n: 0,
            mean: none,
            sd: none,
            median: none,
            q1: none,
            q3: none,
            min: none,
            max: none,
        });
    };
    let several = |value: f64| if scores.len() > 1 { value } else { f64::NAN };
    let [q1, median, q3] = found.quartiles;
    Ok(Spread {
        n: found.count,
        mean: found.mean,
        sd: several(found.deviation),
        median,
        q1: several(q1),
        q3: several(q3),
        min: found.min,
        max: found.max,
    })
}

/// The score that a text names for one model, and without a text the one that ranks it.
pub(super) fn score_of(
    selected: &Selected,
    place: Place,
    text: Option<&str>,
) -> Result<ScoreName, String> {
    let usual = selected.usual_score(place);
    match text {
        None => Ok(usual.clone()),
        Some(text) => selected.named(text, usual.partition),
    }
}

/// The name of a score in a title or in a column: the same for all the models, or as asked.
pub(super) fn score_label(
    selected: &Selected,
    places: &[Place],
    text: Option<&str>,
) -> Result<String, String> {
    let names = places
        .iter()
        .map(|place| Ok(score_of(selected, *place, text)?.to_string()));
    let names = names.collect::<Result<BTreeSet<String>, String>>()?;
    let names = Vec::from_iter(names);
    match (names.as_slice(), text) {
        ([one], _) => Ok(one.clone()),
        (_, Some(text)) => Ok(text.into()),
        ([], None) => Ok("score".into()),
        (several, None) => Err(format!(
            "different scores chose these models ({}): name the score to use",
            several.join(", ")
        )),
    }
}

/// The scores of a model for one target in each fold that has one, with the position of the fold.
pub(super) fn fold_scores(
    selected: &Selected,
    place: Place,
    name: &ScoreName,
    target: Option<u32>,
) -> Result<Vec<(u32, Score)>, String> {
    let reader = selected.reader(place)?;
    let mut found = Vec::new();
    for fold in 0..selected.store(place).folds.len() as u32 {
        let wanted = selected.wanted(place, name.partition, Some(Predictor::Fold(fold)))?;
        let score = reader.score(&wanted, Basis::Pooled, &name.metric, target);
        if score.value.is_ok() {
            found.push((fold, score));
        }
    }
    Ok(found)
}

/// Why the mean of the scores of these models has no interval. None when it has one: each score
/// then comes from another run or another dataset of one recipe.
pub(super) fn no_interval(
    selected: &Selected,
    places: &[Place],
    folds: bool,
) -> Option<&'static str> {
    if folds {
        return Some("the folds share their training rows");
    }
    let stores = places
        .iter()
        .map(|place| place.store)
        .collect::<BTreeSet<_>>();
    if stores.len() < places.len() {
        return Some("the models of one run share their rows and are no sample of anything");
    }
    let recipe = |place: &Place| selected.model(*place).recipe_id.as_str();
    let recipes = places.iter().map(recipe).collect::<BTreeSet<_>>();
    (recipes.len() > 1).then_some("these models are different recipes")
}

/// The limits of the mean at this level.
pub(super) fn interval(spread: &Spread, level: f64) -> Result<[f64; 2], String> {
    if spread.n < 2 {
        return Ok([f64::NAN; 2]);
    }
    let error = spread.sd / (spread.n as f64).sqrt();
    let reach = student_limit(spread.n, level)? * error;
    Ok([spread.mean - reach, spread.mean + reach])
}

pub(super) fn level(asked: Option<f64>) -> Result<f64, String> {
    let level = asked.unwrap_or(0.95);
    match level > 0.0 && level < 1.0 {
        true => Ok(level),
        false => Err(format!(
            "`level` is a share between 0 and 1, such as 0.95, and not {level}"
        )),
    }
}

/// Best mean first. Without a best direction, or with equal means, the order stays.
pub(super) fn by_mean(objective: Option<&MetricObjective>, left: f64, right: f64) -> Ordering {
    match (left.is_nan(), right.is_nan(), objective) {
        (false, false, Some(MetricObjective::Minimize)) => left.total_cmp(&right),
        (false, false, Some(MetricObjective::Maximize)) => right.total_cmp(&left),
        (empty, other, _) => empty.cmp(&other),
    }
}

pub fn summary(selected: &Selected, asked: &Summary) -> Result<Answer, String> {
    let level = level(asked.level)?;
    let places = selected
        .models
        .iter()
        .filter(|place| !selected.stays_out(**place));
    let places = Vec::from_iter(places.copied());
    if places.is_empty() {
        return Err("no model to summarise: the selection is empty".into());
    }
    let each = asked.each.as_ref().map_or_else(Vec::new, OneOrMore::to_vec);
    let fields = each.iter().map(|name| Field::parse(selected, name));
    let fields = fields.collect::<Result<Vec<_>, _>>()?;
    let texts = match &asked.scores {
        None => vec![None],
        Some(scores) => scores.to_vec().into_iter().map(Some).collect(),
    };
    let labels = texts
        .iter()
        .map(|text| score_label(selected, &places, text.as_deref()));
    let labels = labels.collect::<Result<Vec<_>, _>>()?;

    let mut groups: Vec<Vec<Place>> = Vec::new();
    let mut known = BTreeMap::new();
    for place in &places {
        let at = *known
            .entry(group_of(selected, *place, &fields))
            .or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        groups[at].push(*place);
    }

    let mut notes = BTreeSet::new();
    let mut partitions = BTreeSet::new();
    let mut objective = None;
    let mut lines = Vec::new();
    for group in groups {
        let datasets = selected.datasets(&group);
        if datasets.len() > 1 {
            notes.insert(format!(
                "a line joins the datasets {}: errors in the unit of a target do not compare from one dataset to another",
                datasets.join(", ")
            ));
        }
        let reason = no_interval(selected, &group, asked.folds);
        if let Some(reason) = reason {
            notes.insert(format!("the means have no interval where {reason}"));
        }
        let mut made = Vec::new();
        for (text, label) in texts.iter().zip(&labels) {
            let mut scores = Vec::new();
            for place in &group {
                let name = score_of(selected, *place, text.as_deref())?;
                partitions.insert(name.partition);
                if lines.is_empty() && made.is_empty() && objective.is_none() {
                    objective = selected.objective(&name);
                }
                if asked.folds {
                    let found =
                        fold_scores(selected, *place, &name, selected.target(*place)?)?.into_iter();
                    scores.extend(found.filter_map(|(_, score)| score.value.ok()));
                } else {
                    scores.extend(selected.score(*place, &name).value.ok());
                }
            }
            if !asked.folds && scores.len() < group.len() {
                let missing = group.len() - scores.len();
                notes.insert(format!("{missing} models of a line have no `{label}`"));
            }
            let spread = spread(&scores)?;
            let limits = match reason {
                None => interval(&spread, level)?,
                Some(_) => [f64::NAN; 2],
            };
            made.push((spread, limits));
        }
        lines.push((group, made));
    }
    lines.sort_by(|(_, left), (_, right)| {
        by_mean(objective.as_ref(), left[0].0.mean, right[0].0.mean)
    });

    let mut columns = Vec::new();
    for (name, field) in each.iter().zip(&fields) {
        let cells = lines
            .iter()
            .map(|(group, _)| field.value(selected, group[0]));
        columns.push((name.clone(), column(&cells.collect::<Vec<_>>())));
    }
    let count = lines.iter().map(|(group, _)| Some(group.len() as i64));
    columns.push(("n".into(), integers(count)));
    for (at, label) in labels.iter().enumerate() {
        let count = lines.iter().map(|(_, made)| Some(made[at].0.n as i64));
        columns.push((format!("{label}.n"), integers(count)));
        type Cell = fn(&(Spread, [f64; 2])) -> f64;
        let cells: [(&str, Cell); 9] = [
            ("mean", |(spread, _)| spread.mean),
            ("sd", |(spread, _)| spread.sd),
            ("median", |(spread, _)| spread.median),
            ("q1", |(spread, _)| spread.q1),
            ("q3", |(spread, _)| spread.q3),
            ("min", |(spread, _)| spread.min),
            ("max", |(spread, _)| spread.max),
            ("lower", |(_, limits)| limits[0]),
            ("upper", |(_, limits)| limits[1]),
        ];
        for (name, cell) in cells {
            let cells = Vec::from_iter(lines.iter().map(|(_, made)| cell(&made[at])));
            // A summary without any interval has no column for one.
            if !["lower", "upper"].contains(&name) || cells.iter().any(|cell| !cell.is_nan()) {
                columns.push((format!("{label}.{name}"), numbers(cells)));
            }
        }
    }
    let what = if asked.folds { "folds" } else { "models" };
    notes.insert(format!(
        "`n` counts the models of a line, and the `n` of a score the {what} that have it"
    ));
    let table = Table {
        name: "summary".into(),
        rows: lines.len(),
        columns,
        notes: notes_on(selected, &partitions)
            .into_iter()
            .chain(notes)
            .collect(),
    };
    Ok(Answer {
        record: json!({"each": each, "scores": labels, "folds": asked.folds, "level": level}),
        tables: vec![table],
        ..Answer::default()
    })
}

#[cfg(test)]
pub(super) mod tests {
    use dag_ml_results::store::Partition;

    use super::*;

    /// The tests that need the Methods library run where its path is given.
    pub(in crate::ask) fn methods_library() -> bool {
        let Some(path) = std::env::var_os("NIRS4ALL_METHODS_LIB") else {
            return false;
        };
        crate::methods::configure_methods_runtime_for_source(std::path::Path::new(&path)).unwrap();
        true
    }

    #[test]
    fn the_student_limits_are_those_of_the_tables() {
        if !methods_library() {
            return;
        }
        // scipy.stats.t.ppf(0.975, 1), (0.975, 4) and (0.95, 9).
        for (n, level, expected) in [
            (2, 0.95, 12.706204736432095),
            (5, 0.95, 2.7764451051977987),
            (10, 0.90, 1.8331129326536335),
        ] {
            let found = student_limit(n, level).unwrap();
            assert!((found / expected - 1.0).abs() < 1e-9, "{found} {expected}");
        }
    }

    #[test]
    fn a_spread_by_hand() {
        if !methods_library() {
            return;
        }
        let found = spread(&[1.0, 2.0, 4.0, 9.0]).unwrap();
        // The squares from the mean 4 are 9, 4, 0 and 25: the variance is 38 / 3.
        assert_eq!((found.n, found.mean, found.median), (4, 4.0, 3.0));
        assert!((found.sd - (38.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!((found.q1, found.q3), (1.75, 5.25));
        assert_eq!((found.min, found.max), (1.0, 9.0));
        // 3.182446 is the Student limit of 3 degrees of freedom.
        let [lower, upper] = interval(&found, 0.95).unwrap();
        assert!((upper - 4.0 - 3.182446305284263 * found.sd / 2.0).abs() < 1e-8);
        assert!((lower + upper - 8.0).abs() < 1e-12);

        let one = spread(&[3.0]).unwrap();
        assert_eq!((one.n, one.mean, one.median), (1, 3.0, 3.0));
        assert!(one.sd.is_nan() && one.q1.is_nan() && one.q3.is_nan());
        assert!(interval(&one, 0.95).unwrap()[0].is_nan());
        assert_eq!(spread(&[]).unwrap().n, 0);
    }

    #[test]
    fn the_best_mean_is_first_and_an_empty_one_last() {
        let sorted = |objective: Option<MetricObjective>| {
            let mut means = vec![2.0, f64::NAN, 1.0, 3.0];
            means.sort_by(|left, right| by_mean(objective.as_ref(), *left, *right));
            means.truncate(3);
            means
        };
        assert_eq!(sorted(Some(MetricObjective::Minimize)), [1.0, 2.0, 3.0]);
        assert_eq!(sorted(Some(MetricObjective::Maximize)), [3.0, 2.0, 1.0]);
        assert_eq!(sorted(None), [2.0, 1.0, 3.0]);
    }

    #[test]
    fn the_models_of_each_recipe_over_datasets() {
        if !methods_library() {
            return;
        }
        use crate::ask::compare::tests::{number, results, store};
        // The errors of a recipe are 1, 2 and 6 in three datasets, and the other one has one model.
        let datasets = results(vec![
            store("corn", &[0.0; 2], &[("B", &[9.0; 2]), ("A", &[1.0; 2])]),
            store("milk", &[0.0; 2], &[("A", &[2.0; 2])]),
            store("rice", &[0.0; 2], &[("A", &[6.0; 2])]),
        ]);
        let selected = Selected::of(&datasets, &[]).unwrap();
        let asked = Summary {
            each: Some(OneOrMore::One("name".into())),
            ..Summary::default()
        };
        let table = summary(&selected, &asked).unwrap().tables.remove(0);
        assert_eq!(table.rows, 2);
        // The smallest mean is first.
        for n in ["n", "test.rmse.n"] {
            assert_eq!((number(&table, n, 0), number(&table, n, 1)), (3.0, 1.0));
        }
        assert_eq!(number(&table, "test.rmse.mean", 0), 3.0);
        assert!((number(&table, "test.rmse.sd", 0) - 7_f64.sqrt()).abs() < 1e-12);
        assert!(number(&table, "test.rmse.sd", 1).is_nan());
        // 4.302653 is the Student limit of 2 degrees of freedom.
        let upper = 3.0 + 4.302652729749462 * (7.0_f64 / 3.0).sqrt();
        assert!((number(&table, "test.rmse.upper", 0) - upper).abs() < 1e-7);
        // All the recipes together are no sample of one thing.
        let all = summary(&selected, &Summary::default()).unwrap();
        assert!(all.tables[0]
            .columns
            .iter()
            .all(|(name, _)| !name.ends_with("upper")));
        assert!(all.tables[0]
            .notes
            .iter()
            .any(|note| note.contains("different recipes") || note.contains("share their rows")));
    }

    #[test]
    fn each_score_has_its_own_count() {
        if !methods_library() {
            return;
        }
        use crate::ask::compare::tests::{number, results, store};
        // Both models have a score on the validation rows, 1 and 3, and one of them a test score.
        let mut run = store("corn", &[0.0; 2], &[("A", &[1.0; 2]), ("B", &[3.0; 2])]);
        let test = run.evaluations[0].clone();
        for evaluation in &mut run.evaluations {
            evaluation.partition = Partition::Validation;
        }
        run.evaluations.push(test);
        run.seal();
        let runs = results(vec![run]);
        let asked = Summary {
            scores: Some(OneOrMore::More(vec![
                "validation.rmse".into(),
                "test.rmse".into(),
            ])),
            ..Summary::default()
        };
        let selected = Selected::of(&runs, &[]).unwrap();
        let table = summary(&selected, &asked).unwrap().tables.remove(0);
        let of = |name: &str| number(&table, name, 0);
        assert_eq!(
            (of("n"), of("validation.rmse.n"), of("test.rmse.n")),
            (2.0, 2.0, 1.0)
        );
        assert_eq!(
            (of("validation.rmse.mean"), of("test.rmse.mean")),
            (2.0, 1.0)
        );
    }
}
