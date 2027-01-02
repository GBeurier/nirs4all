//! Charts of predictions: one panel for each model and target.
use std::collections::BTreeSet;

use dag_ml_results::store::{Partition, Target, Task};

use super::*;
use crate::charts::{axis, range, series, Axis, Color, ColorScale, Marks, Palette, Series};

/// The predictions of a model for one target.
struct Points {
    measured: Vec<f64>,
    predicted: Vec<f64>,
    names: Vec<String>,
}

/// One panel of a model: a target, with the scores that its title shows.
struct Shown<'a> {
    place: Place,
    label: String,
    /// The position of the target in the keys of the scores, and in the rows.
    key: Option<u32>,
    column: usize,
    target: &'a Target,
}

/// The panels of these models, and the names of their targets where there are several.
fn shown<'a>(selected: &Selected<'a>, picked: &Picked) -> Result<Vec<Shown<'a>>, String> {
    let labels = labels(selected, &picked.places);
    let mut all = Vec::new();
    for (place, label) in picked.places.iter().zip(labels) {
        let (store, model) = (selected.store(*place), selected.model(*place));
        let output = model.outputs.get(selected.output(*place)? as usize);
        for (key, column, name) in targets(selected, *place)? {
            let at = output.map_or(column, |output| output.targets[column] as usize);
            all.push(Shown {
                place: *place,
                label: match key {
                    Some(_) => format!("{label}, {name}"),
                    None => label.clone(),
                },
                key,
                column,
                target: &store.samples.targets[at],
            });
        }
    }
    Ok(all)
}

impl Shown<'_> {
    /// The names of the rows that the ranked models share for this target.
    fn common<'s>(
        &self,
        selected: &'s Selected,
        picked: &'s Picked,
        partition: Partition,
    ) -> Option<BTreeSet<&'s str>> {
        let rows = picked.common(selected, self.place, partition)?;
        let own = rows
            .targets
            .iter()
            .find(|(target, _)| *target == self.key)?;
        Some(own.1.iter().map(String::as_str).collect())
    }

    fn points(
        &self,
        selected: &Selected,
        picked: &Picked,
        partition: Partition,
    ) -> Result<Points, String> {
        let rows = selected.rows(self.place, partition, None)?;
        let common = self.common(selected, picked, partition);
        let width = rows.predicted.width();
        let mut points = Points {
            measured: Vec::with_capacity(rows.names.len()),
            predicted: Vec::with_capacity(rows.names.len()),
            names: Vec::with_capacity(rows.names.len()),
        };
        for (line, name) in rows.names.into_iter().enumerate() {
            let known = rows
                .mask
                .as_ref()
                .is_none_or(|mask| mask[line * width + self.column]);
            let kept = common
                .as_ref()
                .is_none_or(|common| common.contains(name.as_str()));
            let Some(measured) = rows.measured[line]
                .get(self.column)
                .filter(|_| known && kept)
            else {
                continue;
            };
            let predicted = rows.predicted[line][self.column];
            if predicted.is_nan() {
                continue;
            }
            points.measured.push(*measured);
            points.predicted.push(predicted);
            points.names.push(name);
        }
        match points.names.is_empty() {
            true => Err(format!(
                "no row of `{partition}` has a measured value and a prediction"
            )),
            false => Ok(points),
        }
    }

    /// The name of the model and its scores, on the points that the panel shows. A score that the
    /// question names and that the model does not have is a dash.
    fn title(
        &self,
        selected: &Selected,
        picked: &Picked,
        scores: &[ScoreName],
        asked: bool,
    ) -> Result<String, String> {
        let mut title = self.label.clone();
        for name in scores {
            let wanted = selected.wanted(self.place, name.partition, None)?;
            let score = match self.common(selected, picked, name.partition) {
                None => {
                    let reader = selected.reader(self.place)?;
                    reader.score(&wanted, name.basis, &name.metric, self.key)
                }
                only => {
                    let store = selected.store(self.place);
                    store.score(&wanted, name.basis, &name.metric, self.key, only.as_ref())
                }
            };
            match score.value {
                Ok(score) => title += &format!(" | {name} {score:.4}"),
                Err(_) if asked => title += &format!(" | {name} -"),
                Err(_) => {}
            }
        }
        Ok(title)
    }
}

/// The predictions of these partitions. Those that the question names must be there, and the
/// usual ones are left out when they are not.
fn parts(
    selected: &Selected,
    picked: &Picked,
    shown: &Shown,
    options: &Options,
    usual: &[Partition],
) -> Result<Vec<(Partition, Points)>, String> {
    let asked = options.partition.as_ref().map(|names| {
        let names = names.to_vec();
        names
            .iter()
            .map(|name| name.parse())
            .collect::<Result<Vec<Partition>, String>>()
    });
    let asked = asked.transpose()?;
    let mut found = Vec::new();
    let mut missing = None;
    for partition in asked.as_deref().unwrap_or(usual) {
        match shown.points(selected, picked, *partition) {
            Ok(points) => found.push((*partition, points)),
            Err(error) => {
                let error = format!("`{}` on `{partition}`: {error}", shown.label);
                if asked.is_some() {
                    return Err(error);
                }
                // The first partition says most: it is the one that the chart prefers.
                missing.get_or_insert(error);
            }
        }
    }
    match (found.is_empty(), missing) {
        (true, Some(error)) => Err(error),
        _ => Ok(found),
    }
}

fn check_task(selected: &Selected, picked: &Picked, task: Task) -> Result<(), String> {
    let other = picked
        .places
        .iter()
        .find(|place| selected.store(**place).run.task != task);
    let Some(place) = other else {
        return Ok(());
    };
    let name = &selected.model(*place).name;
    Err(match task {
        Task::Regression => format!(
            "`{name}` predicts classes, which have no residual: use the chart confusion_matrix"
        ),
        Task::Classification => format!(
            "`{name}` predicts a measured quantity, and not classes: use the chart measured_predicted"
        ),
    })
}

fn quantity(what: &str, target: &Target) -> Axis {
    let name = if target.name.is_empty() {
        "values"
    } else {
        target.name.as_str()
    };
    Axis {
        unit: target.unit.clone(),
        ..axis(&format!("{what} {name}"), None)
    }
}

/// Predicted against measured values (`fit`), and the residuals (`rest`).
pub(super) fn pairs(
    selected: &Selected,
    options: &Options,
    fit: bool,
    rest: bool,
) -> Result<Drawn, String> {
    let against = choice("x", options.x.as_deref(), &["predicted", "measured"])?;
    let picked = Picked::of(selected, options, if fit && rest { 5 } else { 1 })?;
    check_task(selected, &picked, Task::Regression)?;
    use Partition::{Cv, Test, Train, Validation};
    let usual = [Cv, Validation, Test, Train];
    let mut panels = Vec::new();
    let mut partitions = BTreeSet::new();
    for one in shown(selected, &picked)? {
        let mut parts = parts(selected, &picked, &one, options, &usual)?;
        // The training points are the most numerous ones: the others are drawn over them.
        parts.sort_by_key(|(partition, _)| *partition != Train);
        partitions.extend(parts.iter().map(|(partition, _)| *partition));
        let scores = shown_scores(selected, one.place, options)?;
        let title = one.title(selected, &picked, &scores, options.score.is_some())?;
        let mut panel = |x: Axis, y: Axis, mut points: Vec<Series>, ideal: [[f64; 2]; 2]| {
            let [line, level] = ideal;
            let ideal = Marks::Lines {
                x: line.to_vec(),
                y: vec![level.map(Some).to_vec()],
                dashed: true,
                opacity: None,
            };
            points.push(series(ideal, "ideal", vec!["ideal".into()]));
            panels.push(Panel {
                title: title.clone(),
                x,
                y,
                color_scale: None,
                series: points,
            });
        };
        let marks = |x: &dyn Fn(&Points) -> Vec<f64>, y: &dyn Fn(&Points) -> Vec<f64>| {
            let all = parts.iter().map(|(partition, points)| {
                let marks = Marks::Points {
                    x: x(points),
                    y: y(points),
                    crossed: false,
                };
                series(marks, &partition.to_string(), points.names.clone())
            });
            all.collect::<Vec<_>>()
        };
        let measured = |points: &Points| points.measured.clone();
        let predicted = |points: &Points| points.predicted.clone();
        let (true_axis, model_axis) = (
            quantity("Measured", one.target),
            quantity("Predicted", one.target),
        );
        let ends = |with: [bool; 2]| {
            let values = parts.iter().flat_map(|(_, points)| {
                let sides = [(&points.measured, with[0]), (&points.predicted, with[1])];
                sides
                    .into_iter()
                    .filter(|(_, with)| *with)
                    .flat_map(|(side, _)| side)
            });
            let (low, high) = range(values.copied()).unwrap_or_default();
            [low, high]
        };
        if fit {
            let both = ends([true, true]);
            let points = marks(&measured, &predicted);
            panel(true_axis.clone(), model_axis.clone(), points, [both, both]);
        }
        if rest {
            let residual = |points: &Points| {
                let pairs = points.predicted.iter().zip(&points.measured);
                pairs
                    .map(|(predicted, measured)| predicted - measured)
                    .collect()
            };
            let y = Axis {
                unit: one.target.unit.clone(),
                ..axis("Residual (predicted - measured)", None)
            };
            let (x, points, with) = match against {
                "measured" => (true_axis, marks(&measured, &residual), [true, false]),
                _ => (model_axis, marks(&predicted, &residual), [false, true]),
            };
            panel(x, y, points, [ends(with), [0.0; 2]]);
        }
    }
    let count = picked.places.len();
    Ok(Drawn {
        title: match (fit, rest) {
            (true, true) if count == 1 => "Predictions and residuals".into(),
            (true, true) => format!("{count} models: predictions and residuals"),
            (true, false) => "Measured and predicted values".into(),
            _ => "Residuals".into(),
        },
        columns: if fit && rest { 2 } else { square(panels.len()) },
        panels,
        partitions,
        notes: notes(picked),
    })
}

/// The notes of the ranking that the chart made. Those of the question are already there.
fn notes(picked: Picked) -> Vec<String> {
    picked
        .ranking
        .map_or_else(Vec::new, |ranking| ranking.notes)
}

/// The count of each measured class predicted as each class.
fn counts(points: &Points, classes: usize) -> Vec<Vec<usize>> {
    let mut counts = vec![vec![0; classes]; classes];
    for (measured, predicted) in points.measured.iter().zip(&points.predicted) {
        counts[*measured as usize][*predicted as usize] += 1;
    }
    counts
}

pub(super) fn confusion_matrix(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let show = choice("show", options.show.as_deref(), &["value", "relative"])?;
    let picked = Picked::of(selected, options, 5)?;
    check_task(selected, &picked, Task::Classification)?;
    use Partition::{Cv, Test, Train, Validation};
    let mut panels = Vec::new();
    let mut partitions = BTreeSet::new();
    for one in shown(selected, &picked)? {
        let mut parts = parts(
            selected,
            &picked,
            &one,
            options,
            &[Test, Cv, Validation, Train],
        )?;
        if options.partition.is_none() {
            // The rows that say most of new samples.
            parts.truncate(1);
        }
        for (partition, points) in parts {
            let names = one.target.classes.as_deref().unwrap_or_default();
            let largest = points.measured.iter().chain(&points.predicted);
            let largest = largest.copied().fold(0.0, f64::max) as usize;
            let all = counts(&points, names.len().max(largest + 1));
            // A class that no row has and that nobody predicts says nothing here.
            let seen = Vec::from_iter((0..all.len()).filter(|class| {
                all[*class].iter().any(|count| *count > 0) || all.iter().any(|row| row[*class] > 0)
            }));
            let name = |class: &usize| {
                names
                    .get(*class)
                    .cloned()
                    .unwrap_or_else(|| class.to_string())
            };
            let labels = Vec::from_iter(seen.iter().map(name));
            let (mut texts, mut values) = (Vec::new(), Vec::new());
            for row in &seen {
                let total = all[*row].iter().sum::<usize>();
                let mut line = Vec::new();
                for column in &seen {
                    let count = all[*row][*column];
                    let share = 100.0 * count as f64 / total as f64;
                    let (text, value) = match (show, total) {
                        ("value", _) => (count.to_string(), Some(count as f64)),
                        (_, 0) => (String::new(), None),
                        _ => (format!("{share:.1} %"), Some(share)),
                    };
                    line.push(text);
                    values.push(value);
                }
                texts.push(line);
            }
            let scores = match &options.score {
                Some(_) => shown_scores(selected, one.place, options)?,
                // The score of the rows that the matrix counts.
                None => vec![ScoreName {
                    partition,
                    basis: Default::default(),
                    metric: selected.usual_score(one.place).metric.clone(),
                }],
            };
            let mut title = one.title(selected, &picked, &scores, options.score.is_some())?;
            title += &format!(" [{partition}]");
            partitions.insert(partition);
            panels.push(Panel {
                title,
                x: axis("Predicted class", Some(labels.clone())),
                y: Axis {
                    reversed: true,
                    ..axis("Measured class", Some(labels))
                },
                color_scale: Some(ColorScale {
                    label: match show {
                        "value" => "Samples".into(),
                        _ => "% of the measured class".into(),
                    },
                    palette: Palette::Blues,
                    low: 0.0,
                    high: values.iter().flatten().copied().fold(0.0, f64::max),
                }),
                series: vec![Series {
                    marks: Marks::Cells { texts },
                    color: Color::Values(values),
                    names: Vec::new(),
                }],
            });
        }
    }
    Ok(Drawn {
        title: "Confusion matrix".into(),
        columns: square(panels.len()),
        panels,
        partitions,
        notes: notes(picked),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counts_of_a_confusion_matrix() {
        let points = Points {
            measured: vec![0.0, 0.0, 1.0, 2.0, 1.0],
            predicted: vec![0.0, 1.0, 1.0, 0.0, 1.0],
            names: Vec::new(),
        };
        let expected = vec![vec![1, 1, 0], vec![0, 2, 0], vec![1, 0, 0]];
        assert_eq!(counts(&points, 3), expected);
    }
}
