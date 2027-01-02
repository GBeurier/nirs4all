//! Scores computed from predicted rows and measured values, from their definitions.

use crate::data::{Ids, Labels};
use crate::results::{Fold, Line};
use std::collections::{BTreeMap, BTreeSet};

const NUMBERS: [&str; 7] = [
    "rmse",
    "mse",
    "mae",
    "r2",
    "bias",
    "max_error",
    "rmse_scaled",
];
const CLASSES: [&str; 3] = ["accuracy", "balanced_accuracy", "f1"];

/// The metrics that this program computes.
pub fn is_known(metric: &str) -> bool {
    NUMBERS.contains(&metric) || CLASSES.contains(&metric)
}

pub fn is_error(metric: &str) -> bool {
    !["r2"].contains(&metric) && !CLASSES.contains(&metric)
}

/// The score of pairs of a measured and a predicted value. None when it is undefined.
fn score(metric: &str, pairs: &[(f64, f64)], scale: f64) -> Option<f64> {
    if CLASSES.contains(&metric) {
        return class_score(metric, pairs);
    }
    let count = pairs.len() as f64;
    let mean =
        |f: &dyn Fn(f64, f64) -> f64| pairs.iter().map(|(t, p)| f(*t, *p)).sum::<f64>() / count;
    let mse = mean(&|t, p| (p - t).powi(2));
    match metric {
        "mse" => Some(mse),
        "rmse" => Some(mse.sqrt()),
        "rmse_scaled" => (scale > 0.0).then(|| mse.sqrt() / scale),
        "mae" => Some(mean(&|t, p| (p - t).abs())),
        "bias" => Some(mean(&|t, p| p - t)),
        "max_error" => pairs.iter().map(|(t, p)| (p - t).abs()).reduce(f64::max),
        "r2" => {
            let center = mean(&|t, _| t);
            let spread = mean(&|t, _| (t - center).powi(2));
            // Equal measured values have no variance to explain.
            let equal = pairs.iter().all(|(t, _)| *t == pairs[0].0);
            (!equal).then(|| 1.0 - mse / spread)
        }
        _ => unreachable!("{metric} is no known metric"),
    }
}

fn class_score(metric: &str, pairs: &[(f64, f64)]) -> Option<f64> {
    let rows = pairs.len() as f64;
    let count =
        |f: &dyn Fn(f64, f64) -> bool| pairs.iter().filter(|(t, p)| f(*t, *p)).count() as f64;
    let mut classes: Vec<f64> = pairs.iter().map(|(t, _)| *t).collect();
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    let (mut recall, mut f1) = (0.0, 0.0);
    for class in &classes {
        let hits = count(&|t, p| t == *class && p == *class);
        let support = count(&|t, _| t == *class);
        recall += hits / support;
        // Weighted by support; a class that is never predicted scores 0.
        f1 += support / rows * 2.0 * hits / (support + count(&|_, p| p == *class));
    }
    Some(match metric {
        "accuracy" => count(&|t, p| t == p) / rows,
        "balanced_accuracy" => recall / classes.len() as f64,
        _ => f1,
    })
}

/// The standard deviation of the measured values of the training rows, for each target. It
/// divides an error, to put targets of different units together.
pub fn scales(labels: &Labels, train: &Ids) -> Vec<f64> {
    let rows: Vec<&Vec<Option<f64>>> = train.iter().filter_map(|id| labels.get(id)).collect();
    let width = rows.first().map_or(0, |row| row.len());
    let deviation = |target: usize| {
        let values: Vec<f64> = rows.iter().filter_map(|row| *row.get(target)?).collect();
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        (values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / count)
            .sqrt()
    };
    (0..width).map(deviation).collect()
}

/// The mean over groups of rows of the score of each group, and then the mean of the targets, or
/// one of them. None when one of these scores is undefined. A group without a measured value does
/// not count.
pub fn mean_score(
    metric: &str,
    groups: &[Vec<&Line>],
    target: Option<usize>,
    scales: &[f64],
) -> Option<f64> {
    let width = groups.iter().flatten().next()?.predicted.len();
    let targets: Vec<usize> = target.map_or_else(|| (0..width).collect(), |one| vec![one]);
    let mut sum = 0.0;
    for target in &targets {
        let mut own = Vec::new();
        for group in groups {
            let pair =
                |line: &&Line| Some(((*line.measured.get(*target)?)?, line.predicted[*target]));
            let pairs = group.iter().filter_map(pair);
            // A row with a measured value and no prediction leaves no score.
            let pairs = pairs
                .map(|(t, p)| p.map(|p| (t, p)))
                .collect::<Option<Vec<_>>>()?;
            if !pairs.is_empty() {
                own.push(score(
                    metric,
                    &pairs,
                    scales.get(*target).copied().unwrap_or(0.0),
                )?);
            }
        }
        if own.is_empty() {
            return None;
        }
        sum += own.iter().sum::<f64>() / own.len() as f64;
    }
    Some(sum / targets.len() as f64)
}

/// The cross-validation that each fold is a part of. One ends when its folds predicted once every
/// row that a fold names. Folds that do not, such as those of random splits, are all parts of one.
fn repetitions(folds: &[Fold]) -> Vec<usize> {
    let rows = folds
        .iter()
        .flat_map(|fold| fold.learned.iter().chain(&fold.predicted));
    let rows: BTreeSet<&String> = rows.collect();
    let (mut round, mut covered, mut rounds) = (0, Ids::new(), Vec::new());
    for fold in folds {
        rounds.push(round);
        if !fold.predicted.iter().all(|id| covered.insert(id.clone())) {
            return vec![0; folds.len()];
        }
        if covered.len() == rows.len() {
            (round, covered) = (round + 1, Ids::new());
        }
    }
    if covered.is_empty() {
        rounds
    } else {
        vec![0; folds.len()]
    }
}

/// The lines of each fold, in the order of the folds.
pub fn of_folds<'a>(lines: &'a [Line], folds: &[Fold]) -> Vec<Vec<&'a Line>> {
    let of = |fold: &Fold| {
        lines
            .iter()
            .filter(|line| line.fold.as_deref() == Some(&fold.name))
            .collect()
    };
    folds.iter().map(of).collect()
}

/// The lines of each repetition of the cross-validation. Lines without a fold are one group.
pub fn of_repetitions<'a>(lines: &'a [Line], folds: &[Fold]) -> Vec<Vec<&'a Line>> {
    if lines.iter().all(|line| line.fold.is_none()) {
        return vec![lines.iter().collect()];
    }
    let rounds = repetitions(folds);
    let mut groups: BTreeMap<usize, Vec<&Line>> = BTreeMap::new();
    for (round, lines) in rounds.into_iter().zip(of_folds(lines, folds)) {
        groups.entry(round).or_default().extend(lines);
    }
    groups.into_values().collect()
}

/// One line for each name: the mean of its predicted numbers. The first line gives the rest.
pub fn averaged<'a>(
    lines: impl IntoIterator<Item = &'a Line>,
    name: impl Fn(&Line) -> String,
) -> Vec<Line> {
    let mut groups: BTreeMap<String, Vec<&Line>> = BTreeMap::new();
    for line in lines {
        groups.entry(name(line)).or_default().push(line);
    }
    let means = groups.into_values().map(|group| {
        let mean = |target: usize| {
            let cells: Option<Vec<f64>> = group.iter().map(|line| line.predicted[target]).collect();
            cells.map(|cells| cells.iter().sum::<f64>() / cells.len() as f64)
        };
        let predicted = (0..group[0].predicted.len()).map(mean).collect();
        Line {
            predicted,
            ..group[0].clone()
        }
    });
    means.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: &str, fold: &str, measured: &[f64], predicted: &[f64]) -> Line {
        let cells = |values: &[f64]| values.iter().map(|value| Some(*value)).collect();
        Line {
            id: id.into(),
            fold: Some(fold.into()),
            measured: cells(measured),
            predicted: cells(predicted),
            probabilities: Vec::new(),
        }
    }

    fn fold(name: &str, predicted: &[&str]) -> Fold {
        let predicted = predicted.iter().map(|id| id.to_string()).collect();
        Fold {
            name: name.into(),
            predicted,
            ..Fold::default()
        }
    }

    fn near(found: Option<f64>, want: f64) {
        assert!((found.unwrap() - want).abs() < 1e-12, "{found:?} != {want}");
    }

    #[test]
    fn errors_and_r2_follow_their_definition() {
        let pairs = [(1.0, 1.0), (2.0, 4.0), (6.0, 5.0)];
        near(score("mse", &pairs, 0.0), 5.0 / 3.0);
        near(score("mae", &pairs, 0.0), 1.0);
        near(score("bias", &pairs, 0.0), 1.0 / 3.0);
        near(score("max_error", &pairs, 0.0), 2.0);
        // The squares around the mean 3 sum to 14.
        near(score("r2", &pairs, 0.0), 1.0 - 5.0 / 14.0);
        near(
            score("rmse_scaled", &pairs, 2.0),
            (5.0_f64 / 3.0).sqrt() / 2.0,
        );
        assert!(score("rmse_scaled", &pairs, 0.0).is_none());
        assert!(score("r2", &[(0.1, 1.0), (0.1, 2.0), (0.1, 0.0)], 0.0).is_none());
    }

    #[test]
    fn class_scores_follow_their_definition() {
        let pairs = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 1.0)];
        near(score("accuracy", &pairs, 0.0), 0.5);
        near(
            score("balanced_accuracy", &pairs, 0.0),
            (0.5 + 1.0 + 0.0) / 3.0,
        );
        // 2/4 x 2/3, 1/4 x 2/4, 0.
        near(score("f1", &pairs, 0.0), 0.5 * 2.0 / 3.0 + 0.25 * 0.5);
    }

    #[test]
    fn a_complete_cross_validation_ends_a_repetition() {
        let twice = [
            fold("0", &["a"]),
            fold("1", &["b"]),
            fold("2", &["b"]),
            fold("3", &["a"]),
        ];
        assert_eq!(repetitions(&twice), [0, 0, 1, 1]);
        let uneven = [fold("0", &["a", "b"]), fold("1", &["b"])];
        assert_eq!(repetitions(&uneven), [0, 0]);
    }

    #[test]
    fn repetitions_and_mean_predictions_give_two_scores() {
        let folds = [fold("0", &["a", "b"]), fold("1", &["a", "b"])];
        let lines = [
            line("a", "0", &[0.0], &[1.0]),
            line("b", "0", &[0.0], &[1.0]),
            line("a", "1", &[0.0], &[-3.0]),
            line("b", "1", &[0.0], &[-3.0]),
        ];
        near(
            mean_score("rmse", &of_repetitions(&lines, &folds), None, &[]),
            2.0,
        );
        let means = averaged(&lines, |line| line.id.clone());
        near(
            mean_score("rmse", &[means.iter().collect()], None, &[]),
            1.0,
        );
    }

    #[test]
    fn several_targets_have_the_mean_of_their_scores() {
        let lines = [
            line("a", "0", &[0.0, 1.0], &[2.0, 1.0]),
            line("b", "0", &[4.0, 1.0], &[2.0, 3.0]),
        ];
        let group = [lines.iter().collect::<Vec<_>>()];
        near(mean_score("mae", &group, None, &[]), 1.5);
        near(mean_score("mae", &group, Some(1), &[]), 1.0);
        // The second target has equal measured values.
        assert!(mean_score("r2", &group, None, &[]).is_none());
        near(mean_score("r2", &group, Some(0), &[]), 0.0);
        let labels = lines
            .iter()
            .map(|line| (line.id.clone(), line.measured.clone()))
            .collect();
        assert_eq!(
            scales(&labels, &["a", "b"].map(String::from).into()),
            [2.0, 0.0]
        );
    }
}
