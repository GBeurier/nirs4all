//! Charts of the scores of many models.
use std::collections::BTreeMap;

use dag_ml_core::MetricObjective;
use dag_ml_results::store::Partition;

use super::*;
use crate::ask::consensus::{ranks, Method};
use crate::ask::select::group_of;
use crate::ask::summary::{
    by_mean, fold_scores, interval, level, no_interval, score_label, score_of, spread, Spread,
};
use crate::charts::data::natural;
use crate::charts::numbers::{bins, mean, quantiles};
use crate::charts::{axis, range, series, Axis, Color, ColorScale, Marks, Palette, Series};

/// One score of a chart.
struct Item {
    place: Place,
    partition: Partition,
    fold: Option<u32>,
    target: Option<String>,
    value: f64,
}

/// What separates the scores of one model.
#[derive(Clone, Copy, Default)]
struct Split {
    folds: bool,
    partitions: bool,
    targets: bool,
}

/// The scores of a chart, with what they are.
struct Scores {
    items: Vec<Item>,
    label: String,
    /// None for a metric without a best value, or when the runs do not agree.
    objective: Option<MetricObjective>,
    notes: Vec<String>,
}

fn read(selected: &Selected, text: Option<&str>, split: Split) -> Result<Scores, String> {
    let places = selected
        .models
        .iter()
        .filter(|place| !selected.stays_out(**place));
    let places = Vec::from_iter(places.copied());
    let label = score_label(selected, &places, text)?;
    let objective = selected.objective(&score_of(selected, places[0], text)?);
    let (mut items, mut missing) = (Vec::new(), BTreeMap::<String, usize>::new());
    for place in &places {
        let name = score_of(selected, *place, text)?;
        let partitions = match split.partitions {
            false => vec![name.partition],
            true => selected.index(*place).partitions.iter().copied().collect(),
        };
        let targets = match split.targets {
            false => vec![(selected.target(*place)?, None)],
            true => {
                let all = targets(selected, *place)?.into_iter();
                all.map(|(key, _, name)| (key, Some(name))).collect()
            }
        };
        let (mut found, mut reason) = (false, None);
        for partition in partitions {
            let name = ScoreName {
                partition,
                ..name.clone()
            };
            for (target, target_name) in &targets {
                let mut add = |fold, value| {
                    found = true;
                    items.push(Item {
                        place: *place,
                        partition,
                        fold,
                        target: target_name.clone(),
                        value,
                    });
                };
                if split.folds {
                    for (fold, score) in fold_scores(selected, *place, &name, *target)? {
                        if let Ok(value) = score.value {
                            add(Some(fold), value);
                        }
                    }
                    continue;
                }
                let score = match target_name {
                    None => selected.score(*place, &name),
                    Some(_) => {
                        let wanted = selected.wanted(*place, partition, None)?;
                        let reader = selected.reader(*place)?;
                        reader.score(&wanted, name.basis, &name.metric, *target)
                    }
                };
                match score.value {
                    Ok(value) => add(None, value),
                    Err(why) => reason = Some(why.0),
                }
            }
        }
        if !found {
            let none = || format!("no fold has the score `{label}`");
            *missing.entry(reason.unwrap_or_else(none)).or_default() += 1;
        }
    }
    if items.is_empty() {
        let reason = missing.into_keys().next().unwrap_or_default();
        return Err(format!("no model has the score `{label}`: {reason}"));
    }
    let notes = missing.into_iter().map(|(reason, count)| {
        format!("{count} models are not in the chart, without a `{label}`: {reason}")
    });
    Ok(Scores {
        notes: notes.collect(),
        items,
        label,
        objective,
    })
}

impl Scores {
    fn partitions(&self) -> BTreeSet<Partition> {
        self.items.iter().map(|item| item.partition).collect()
    }

    fn values(&self) -> Vec<f64> {
        self.items.iter().map(|item| item.value).collect()
    }

    fn larger(&self) -> bool {
        self.objective != Some(MetricObjective::Minimize)
    }

    /// The colours from the worst score to the best one. Without a best one, they only count.
    fn colors(&self, label: String, low: f64, high: f64) -> ColorScale {
        let (low, high) = if self.larger() {
            (low, high)
        } else {
            (high, low)
        };
        ColorScale {
            label,
            palette: match self.objective {
                Some(_) => Palette::RedYellowGreen,
                None => Palette::Viridis,
            },
            low,
            high,
        }
    }

    /// The scores of each value of these fields, with the title of their panel.
    fn split(self, selected: &Selected, each: &[String]) -> Result<Vec<(String, Self)>, String> {
        let fields = each.iter().map(|name| Field::parse(selected, name));
        let fields = fields.collect::<Result<Vec<_>, _>>()?;
        let mut all: Vec<(String, Self)> = Vec::new();
        let mut known = BTreeMap::new();
        for item in self.items {
            let key = group_of(selected, item.place, &fields);
            let at = *known.entry(key).or_insert_with(|| {
                let names = fields
                    .iter()
                    .map(|field| text(&field.value(selected, item.place)));
                let scores = Self {
                    items: Vec::new(),
                    label: self.label.clone(),
                    objective: self.objective,
                    notes: Vec::new(),
                };
                all.push((names.collect::<Vec<_>>().join(", "), scores));
                all.len() - 1
            });
            all[at].1.items.push(item);
        }
        all.sort_by_cached_key(|(name, _)| (natural(name), name.clone()));
        Ok(all)
    }

    /// The scores under each name, in the order of the names.
    fn named(&self, name: impl Fn(&Item) -> String) -> Vec<(String, Vec<&Item>)> {
        let mut all: BTreeMap<_, Vec<&Item>> = BTreeMap::new();
        for item in &self.items {
            let name = name(item);
            all.entry((natural(&name), name)).or_default().push(item);
        }
        all.into_iter()
            .map(|((_, name), items)| (name, items))
            .collect()
    }
}

/// An axis of a chart: a column of the table of models, or what separates the scores of a model.
enum By {
    Field(Field),
    Fold,
    Partition,
    Target,
}

impl By {
    fn read(selected: &Selected, name: &str) -> Result<Self, String> {
        match name {
            "fold" => Ok(Self::Fold),
            "partition" => Ok(Self::Partition),
            "target" => Ok(Self::Target),
            _ => Field::parse(selected, name).map(Self::Field),
        }
    }

    fn name(&self, selected: &Selected, item: &Item) -> String {
        match self {
            Self::Field(field) => text(&field.value(selected, item.place)),
            Self::Partition => item.partition.to_string(),
            Self::Target => item.target.clone().unwrap_or_default(),
            Self::Fold => {
                let fold = item.fold.unwrap_or(Labels::NONE);
                fold_name(selected, item.place, fold)
            }
        }
    }

    fn split(axes: &[&Self]) -> Split {
        let has = |wanted: fn(&Self) -> bool| axes.iter().any(|axis| wanted(axis));
        Split {
            folds: has(|by| matches!(by, Self::Fold)),
            partitions: has(|by| matches!(by, Self::Partition)),
            targets: has(|by| matches!(by, Self::Target)),
        }
    }
}

/// A table of numbers as a panel: a colour and a text for each cell.
fn cells(
    title: String,
    [x, y]: [(&str, Vec<String>); 2],
    texts: Vec<Vec<String>>,
    values: Vec<Option<f64>>,
    color_scale: ColorScale,
) -> Panel {
    Panel {
        title,
        x: axis(x.0, Some(x.1)),
        y: Axis {
            reversed: true,
            ..axis(y.0, Some(y.1))
        },
        color_scale: Some(color_scale),
        series: vec![Series {
            marks: Marks::Cells { texts },
            color: Color::Values(values),
            names: Vec::new(),
        }],
    }
}

pub(super) fn heatmap(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let score = options.one_score()?;
    let score = score.as_deref();
    let usual = match selected.datasets(&selected.models).len() {
        1 if selected.stores().iter().any(|store| {
            let folds = &selected.results.stores[*store].folds;
            folds.iter().any(|fold| !fold.held_out)
        }) =>
        {
            "fold"
        }
        1 => "partition",
        _ => "dataset",
    };
    let names = [
        options.x.as_deref().unwrap_or(usual),
        options.y.as_deref().unwrap_or("name"),
    ];
    let axes = [By::read(selected, names[0])?, By::read(selected, names[1])?];
    let scores = read(selected, score, By::split(&[&axes[0], &axes[1]]))?;
    let cell = match (&options.cell, &options.by) {
        (None, Some(_)) => "best",
        (cell, _) => choice(
            "cell",
            cell.as_deref(),
            &["mean", "median", "best", "worst"],
        )?,
    };
    let chosen = ["best", "worst"].contains(&cell);
    if options.by.is_some() && !chosen {
        return Err(format!(
            "`by` chooses the best score of a cell, and a {cell} takes them all: use cell=\"best\""
        ));
    }
    let scale = choice("scale", options.scale.as_deref(), &["all", "column", "row"])?;
    let show = choice("show", options.show.as_deref(), &["value", "relative"])?;
    let mut drawn = Drawn {
        title: match &options.by {
            Some(by) => format!("{} of the {cell} {by}", scores.label),
            None => format!("{cell} {}", scores.label),
        },
        columns: 1,
        panels: Vec::new(),
        partitions: scores.partitions(),
        notes: scores.notes.clone(),
    };
    if chosen && options.by.is_none() && drawn.partitions.contains(&Partition::Test) {
        drawn.notes.push(format!(
            "the {cell} of each cell is chosen by the test score that it shows, which is no longer an independent estimate: `by` chooses by another score"
        ));
    }
    let order = options
        .order
        .as_deref()
        .is_some_and(|order| order != "name");
    let needs_best = order || options.n.is_some() || (chosen && options.by.is_none());
    for (title, scores) in scores.split(selected, &options.each())? {
        if scores.objective.is_none() && needs_best {
            return Err(format!("`{}` has no best value to order by", scores.label));
        }
        let grid = Grid::of(selected, &scores, &axes, cell, options)?;
        let rows = grid.rows(options, scores.larger())?;
        let scaled = grid.scaled(scale, scores.larger());
        let (mut texts, mut values) = (Vec::new(), Vec::new());
        for row in &rows {
            let line = grid.cells[*row]
                .iter()
                .zip(&scaled[*row])
                .map(|(cell, scaled)| {
                    let Some((value, count)) = cell else {
                        values.push(None);
                        return String::new();
                    };
                    let relative = show == "relative";
                    values.push(Some(match relative || scale != "all" {
                        true => *scaled,
                        false => *value,
                    }));
                    let value = if relative { scaled } else { value };
                    match count {
                        1 => format!("{value:.3}"),
                        _ => format!("{value:.3} (n={count})"),
                    }
                });
            texts.push(line.collect());
        }
        let color_scale = if show == "relative" || scale != "all" {
            let whole = match scale {
                "all" => "the chart".into(),
                _ => format!("its {scale}"),
            };
            ColorScale {
                low: 0.0,
                high: 1.0,
                ..scores.colors(
                    format!("{} in the range of {whole}", scores.label),
                    0.0,
                    1.0,
                )
            }
        } else {
            let (low, high) = range(values.iter().copied().flatten()).unwrap_or_default();
            scores.colors(scores.label.clone(), low, high)
        };
        let row_names = rows
            .iter()
            .map(|row| grid.row_names[*row].clone())
            .collect();
        let labels = [(names[0], grid.column_names), (names[1], row_names)];
        drawn
            .panels
            .push(cells(title, labels, texts, values, color_scale));
    }
    drawn.columns = square(drawn.panels.len());
    Ok(drawn)
}

/// The cells of a heatmap: a value and the number of its scores, row after row.
struct Grid {
    column_names: Vec<String>,
    row_names: Vec<String>,
    cells: Vec<Vec<Option<(f64, usize)>>>,
}

impl Grid {
    fn of(
        selected: &Selected,
        scores: &Scores,
        [x, y]: &[By; 2],
        cell: &str,
        options: &Options,
    ) -> Result<Self, String> {
        let columns = scores.named(|item| x.name(selected, item));
        let rows = scores.named(|item| y.name(selected, item));
        let position = |names: &[(String, Vec<&Item>)]| {
            let names = names.iter().enumerate();
            names
                .map(|(at, (name, _))| (name.clone(), at))
                .collect::<BTreeMap<_, _>>()
        };
        let (column_at, row_at) = (position(&columns), position(&rows));
        let mut items = vec![vec![Vec::new(); columns.len()]; rows.len()];
        for item in &scores.items {
            let (row, column) = (
                row_at[&y.name(selected, item)],
                column_at[&x.name(selected, item)],
            );
            items[row][column].push(item);
        }
        let of_cell = |items: &Vec<&Item>| -> Result<Option<(f64, usize)>, String> {
            let values = Vec::from_iter(items.iter().map(|item| item.value));
            let value = match (cell, values.as_slice()) {
                (_, []) => return Ok(None),
                (_, [one]) => *one,
                ("mean", _) => mean(&values)?,
                ("median", _) => quantiles(&values, &[0.5])?[0],
                _ => match options.by.as_deref() {
                    Some(by) => best_by(selected, items, by, cell == "best")?,
                    None => {
                        let (low, high) = range(values.iter().copied()).unwrap_or_default();
                        if scores.larger() == (cell == "best") {
                            high
                        } else {
                            low
                        }
                    }
                },
            };
            Ok(Some((value, values.len())))
        };
        let cells = items.iter().map(|row| row.iter().map(of_cell).collect());
        let cells = cells.collect::<Result<Vec<Vec<_>>, String>>()?;
        let names = |all: Vec<(String, _)>| all.into_iter().map(|(name, _)| name).collect();
        Ok(Self {
            cells,
            column_names: names(columns),
            row_names: names(rows),
        })
    }

    /// The ranks of the rows in each column.
    fn ranks(&self, larger: bool) -> Vec<Vec<f64>> {
        let columns = (0..self.column_names.len()).map(|column| {
            let scores = self
                .cells
                .iter()
                .map(|row| row[column].map(|(value, _)| value));
            ranks(&Vec::from_iter(scores), larger)
        });
        columns.collect()
    }

    /// The rows to show, in their order.
    fn rows(&self, options: &Options, larger: bool) -> Result<Vec<usize>, String> {
        let mut rows = Vec::from_iter(0..self.row_names.len());
        let by_score = |values: Vec<Option<f64>>| ranks(&values, larger);
        let order = match options.order.as_deref() {
            None | Some("name") => None,
            Some(name @ ("mean" | "median")) => {
                let of_row = |row: &Vec<Option<(f64, usize)>>| -> Result<Option<f64>, String> {
                    let values = Vec::from_iter(row.iter().flatten().map(|(value, _)| *value));
                    Ok(Some(match name {
                        "mean" => mean(&values)?,
                        _ => quantiles(&values, &[0.5])?[0],
                    }))
                };
                let values = self.cells.iter().map(of_row);
                Some(by_score(values.collect::<Result<_, _>>()?))
            }
            Some(name) => {
                let column = self.column_names.iter().position(|column| column == name);
                match (Method::read(name), column) {
                    (_, Some(column)) => {
                        let cells = self.cells.iter().map(|row| row[column]);
                        Some(by_score(cells.map(|cell| Some(cell?.0)).collect()))
                    }
                    (Ok(method), None) => Some(method.places(&self.ranks(larger))),
                    (Err(_), None) => {
                        return Err(format!(
                            "`order` is name, mean, median, borda, copeland, geometric_mean or a column of the chart ({}), and not `{name}`",
                            self.column_names.join(", ")
                        ))
                    }
                }
            }
        };
        if let Some(n) = options.n.filter(|n| *n < rows.len()) {
            let ranks = self.ranks(larger);
            let places = Method::Borda.places(&ranks);
            let first = |row: usize| ranks.iter().any(|column| column[row] == 1.0);
            // The best row of each column stays, also when they are more than `n`.
            rows.sort_by(|left, right| {
                let order = first(*right).cmp(&first(*left));
                order.then(places[*left].total_cmp(&places[*right]))
            });
            let firsts = rows.iter().filter(|row| first(**row)).count();
            rows.truncate(n.max(firsts));
            rows.sort_unstable();
        }
        if let Some(order) = order {
            rows.sort_by(|left, right| order[*left].total_cmp(&order[*right]));
        }
        Ok(rows)
    }

    /// Each value between the worst one (0) and the best one (1) of the chart, of its column or of
    /// its row. Equal values are all the best one.
    fn scaled(&self, scale: &str, larger: bool) -> Vec<Vec<f64>> {
        fn ends<'a>(cells: impl Iterator<Item = &'a Option<(f64, usize)>>) -> (f64, f64) {
            range(cells.flatten().map(|(value, _)| *value)).unwrap_or_default()
        }
        let all = ends(self.cells.iter().flatten());
        let columns = 0..self.column_names.len();
        let columns = columns.map(|at| ends(self.cells.iter().map(|row| &row[at])));
        let columns = Vec::from_iter(columns);
        let rows = self.cells.iter().map(|row| {
            let own = ends(row.iter());
            let cells = row.iter().zip(&columns).map(|(cell, column)| {
                let (low, high) = match scale {
                    "all" => all,
                    "column" => *column,
                    _ => own,
                };
                let value = cell.map_or(f64::NAN, |(value, _)| value);
                match (high > low, larger) {
                    (false, _) => 1.0,
                    (_, true) => (value - low) / (high - low),
                    (_, false) => (high - value) / (high - low),
                }
            });
            cells.collect()
        });
        rows.collect()
    }
}

/// The score of the best model of a cell, or of the worst one, by another score.
fn best_by(selected: &Selected, items: &[&Item], by: &str, best: bool) -> Result<f64, String> {
    let mut found: Option<(f64, f64)> = None;
    for item in items {
        let name = score_of(selected, item.place, Some(by))?;
        let objective = selected.objective(&name);
        let objective = objective.ok_or_else(|| format!("`{name}` has no best value"))?;
        let larger = (objective == MetricObjective::Maximize) == best;
        let Ok(value) = selected.score(item.place, &name).value else {
            continue;
        };
        if found.is_none_or(|(other, _)| if larger { value > other } else { value < other }) {
            found = Some((value, item.value));
        }
    }
    let shown = found.map(|(_, shown)| shown);
    shown.ok_or_else(|| format!("no model of a cell has the score `{by}`"))
}

/// The limits of the values that are not far from the others, `clip` interquartile ranges
/// around the quartiles.
fn limits(values: &[f64], clip: Option<f64>) -> Result<(f64, f64), String> {
    let (low, high) = range(values.iter().copied()).ok_or("no score to show")?;
    let Some(clip) = clip else {
        return Ok((low, high));
    };
    if clip < 0.0 {
        return Err(format!(
            "`clip` is a number of interquartile ranges, and not {clip}"
        ));
    }
    let quartiles = quantiles(values, &[0.25, 0.75])?;
    let (q1, q3) = (quartiles[0], quartiles[1]);
    let spread = match (q3 > q1, q3 == 0.0) {
        (true, _) => q3 - q1,
        // Half of the scores are equal: they show no usual distance.
        (_, false) => 0.1 * q3.abs(),
        _ => 0.1,
    };
    Ok((low.max(q1 - clip * spread), high.min(q3 + clip * spread)))
}

/// How many scores there are in each interval.
pub(super) fn distribution(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let layout = choice("layout", options.layout.as_deref(), &["panels", "stacked"])?;
    let split = Split {
        folds: options.folds,
        ..Split::default()
    };
    let texts = options.several_scores()?;
    let mut groups = Vec::new();
    let mut labels = Vec::new();
    let (mut partitions, mut notes) = (BTreeSet::new(), Vec::new());
    for text in &texts {
        let scores = read(selected, text.as_deref(), split)?;
        partitions.extend(scores.partitions());
        notes.extend(scores.notes.iter().cloned());
        labels.push(scores.label.clone());
        for (name, scores) in scores.split(selected, &options.each())? {
            let name = match (texts.len(), name.is_empty()) {
                (1, _) => name,
                (_, true) => scores.label.clone(),
                _ => format!("{}, {name}", scores.label),
            };
            groups.push((name, scores));
        }
    }
    labels.dedup();
    let label = labels.join(", ");
    let count = options.bins.unwrap_or(20).max(2);
    // Every group of a stack has the same intervals.
    let together = match layout {
        "stacked" => vec![groups],
        _ => groups
            .into_iter()
            .map(|group| vec![group])
            .collect::<Vec<_>>(),
    };
    let mut panels = Vec::new();
    for groups in together {
        let all = groups.iter().flat_map(|(_, scores)| scores.values());
        let all = Vec::from_iter(all);
        let (low, high) = limits(&all, options.clip)?;
        let sets = groups.iter().map(|(_, scores)| {
            let mut kept = scores.values();
            kept.retain(|value| (low..=high).contains(value));
            kept
        });
        let (x, width, heights) = bins(&Vec::from_iter(sets), count)?;
        let mut base = vec![0.0; x.len()];
        let mut marks = Vec::new();
        for ((name, scores), height) in groups.iter().zip(heights) {
            let next = base
                .iter()
                .zip(&height)
                .map(|(base, height)| base + height)
                .collect();
            let bars = Marks::Bars {
                x: x.clone(),
                width,
                base: std::mem::replace(&mut base, next),
                height,
            };
            let color = match layout {
                "stacked" if !name.is_empty() => name.clone(),
                _ => scores.items[0].partition.to_string(),
            };
            marks.push(series(bars, &color, Vec::new()));
        }
        let own = spread(&all)?;
        let top = range(base).map_or(0.0, |(_, top)| top);
        for (name, at) in [("mean", own.mean), ("median", own.median)] {
            if (low..=high).contains(&at) {
                marks.push(series(
                    Marks::Lines {
                        x: vec![at; 2],
                        y: vec![vec![Some(0.0), Some(top)]],
                        dashed: true,
                        opacity: None,
                    },
                    name,
                    vec![format!("{name} {at:.4}")],
                ));
            }
        }
        let cut = all
            .iter()
            .filter(|value| !(low..=high).contains(*value))
            .count();
        let mut title = match groups.as_slice() {
            [(name, _)] if !name.is_empty() => format!("{name} | "),
            _ => String::new(),
        };
        title += &format!("n={} | mean {:.4}", own.n, own.mean);
        if own.n > 1 {
            title += &format!(" | sd {:.4}", own.sd);
        }
        if cut > 0 {
            title += &format!(" | {cut} far scores not shown");
        }
        let pad = 0.05 * (high - low);
        panels.push(Panel {
            title,
            x: Axis {
                limits: (pad > 0.0).then_some([low - pad, high + pad]),
                ..axis(&label, None)
            },
            y: axis(if options.folds { "Folds" } else { "Models" }, None),
            color_scale: None,
            series: marks,
        });
    }
    Ok(Drawn {
        title: format!("Distribution of {label}"),
        columns: square(panels.len()),
        panels,
        partitions,
        notes,
    })
}

/// The scores of one name of an axis.
struct Named {
    name: String,
    places: Vec<Place>,
    values: Vec<f64>,
    spread: Spread,
}

fn spreads(selected: &Selected, scores: &Scores, by: &By) -> Result<Vec<Named>, String> {
    let named = scores
        .named(|item| by.name(selected, item))
        .into_iter()
        .map(|(name, items)| {
            let values = Vec::from_iter(items.iter().map(|item| item.value));
            let mut places = Vec::from_iter(items.iter().map(|item| item.place));
            places.dedup();
            Ok(Named {
                name,
                places,
                spread: spread(&values)?,
                values,
            })
        });
    named.collect()
}

/// The range, the quartiles, the median and the mean of the scores of each name.
pub(super) fn candlestick(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let score = options.one_score()?;
    let x = options.x.as_deref().unwrap_or("name");
    let by = By::read(selected, x)?;
    let mut split = By::split(&[&by]);
    split.folds |= options.folds;
    let scores = read(selected, score.as_deref(), split)?;
    let (label, partitions) = (scores.label.clone(), scores.partitions());
    let mut notes = scores.notes.clone();
    let mut panels = Vec::new();
    let mut cut = 0;
    for (title, scores) in scores.split(selected, &options.each())? {
        let named = spreads(selected, &scores, &by)?;
        let line = |x: [f64; 2], y: [f64; 2]| Marks::Lines {
            x: x.to_vec(),
            y: vec![y.map(Some).to_vec()],
            dashed: false,
            opacity: None,
        };
        let (mut ranges, mut middles) = (Vec::new(), Vec::new());
        let (mut base, mut height) = (Vec::new(), Vec::new());
        for (at, one) in named.iter().enumerate() {
            let (at, own, values) = (at as f64, &one.spread, &one.values);
            // The range stops at the last score that is not far from the quartiles.
            let (low, high) = limits(values, options.clip)?;
            let near = values
                .iter()
                .copied()
                .filter(|value| (low..=high).contains(value));
            let near = Vec::from_iter(near);
            cut += values.len() - near.len();
            let (low, high) = range(near).unwrap_or((low, high));
            ranges.push(series(line([at; 2], [low, high]), "range", Vec::new()));
            if own.n > 1 {
                base.push(own.q1);
                height.push(own.q3 - own.q1);
            } else {
                base.push(own.mean);
                height.push(0.0);
            }
            let sides = [at - 0.25, at + 0.25];
            for (name, value) in [("median", own.median), ("mean", own.mean)] {
                middles.push(series(line(sides, [value; 2]), name, Vec::new()));
            }
        }
        let boxes = Marks::Bars {
            x: (0..named.len()).map(|at| at as f64).collect(),
            width: 0.5,
            base,
            height,
        };
        let names = named
            .iter()
            .map(|one| format!("{} (n={})", one.name, one.spread.n));
        let mut marks = ranges;
        marks.push(series(boxes, "quartiles", Vec::new()));
        marks.extend(middles);
        panels.push(Panel {
            title,
            x: axis(x, Some(names.collect())),
            y: axis(&label, None),
            color_scale: None,
            series: marks,
        });
    }
    if cut > 0 {
        notes.push(format!(
            "{cut} scores far from the quartiles of their box are not shown"
        ));
    }
    Ok(Drawn {
        title: format!("{label} by {x}"),
        columns: square(panels.len()),
        panels,
        partitions,
        notes,
    })
}

/// A table of the scores of each branch, with the interval of the mean where it has one.
pub(super) fn branch_summary(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let level = level(options.level)?;
    let score = options.one_score()?;
    let split = Split {
        folds: options.folds,
        ..Split::default()
    };
    let scores = read(selected, score.as_deref(), split)?;
    let by = By::Field(Field::Of("branch"));
    let (label, partitions) = (scores.label.clone(), scores.partitions());
    let mut notes = scores.notes.clone();
    let mut panels = Vec::new();
    for (title, scores) in scores.split(selected, &options.each())? {
        let mut columns = vec!["scores", "mean", "sd", "min", "max"];
        let mut lines = Vec::new();
        for one in spreads(selected, &scores, &by)? {
            let limits = match no_interval(selected, &one.places, options.folds) {
                None => interval(&one.spread, level)?,
                Some(reason) => {
                    let note = format!("the means have no interval where {reason}");
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                    [f64::NAN; 2]
                }
            };
            lines.push((one.name, one.spread, limits));
        }
        if lines.iter().any(|(_, _, limits)| !limits[0].is_nan()) {
            columns.extend(["lower", "upper"]);
        }
        let (mut texts, mut values, mut names) = (Vec::new(), Vec::new(), Vec::new());
        for (name, own, limits) in lines {
            let numbers = [own.mean, own.sd, own.min, own.max, limits[0], limits[1]];
            let numbers = &numbers[..columns.len() - 1];
            let written = numbers.iter().map(|value| match value.is_nan() {
                true => String::new(),
                false => format!("{value:.4}"),
            });
            texts.push([own.n.to_string()].into_iter().chain(written).collect());
            // The spread is no score: it has no colour of a good or of a bad one.
            values.push(None);
            let colored = numbers.iter().enumerate();
            values.extend(
                colored.map(|(at, value)| Some(*value).filter(|value| at != 1 && !value.is_nan())),
            );
            names.push(name);
        }
        let (low, high) = range(values.iter().copied().flatten()).unwrap_or_default();
        let columns = columns.into_iter().map(str::to_owned).collect();
        panels.push(cells(
            title,
            [("", columns), ("branch", names)],
            texts,
            values,
            scores.colors(label.clone(), low, high),
        ));
    }
    Ok(Drawn {
        title: format!("{label} of each branch"),
        columns: square(panels.len()),
        panels,
        partitions,
        notes,
    })
}

/// A bar for each model and score, the best model first.
pub(super) fn bars(selected: &Selected, options: &Options) -> Result<Drawn, String> {
    let texts = options.several_scores()?;
    let all = texts
        .iter()
        .map(|text| read(selected, text.as_deref(), Split::default()));
    let all = all.collect::<Result<Vec<_>, _>>()?;
    let first = &all[0];
    let own;
    let order = match &options.by {
        Some(by) => {
            own = read(selected, Some(by), Split::default())?;
            &own
        }
        None => first,
    };
    let fields = options.each();
    let fields = fields.iter().map(|name| Field::parse(selected, name));
    let fields = fields.collect::<Result<Vec<_>, _>>()?;
    let mut groups: Vec<(String, Vec<Place>)> = Vec::new();
    let mut known = BTreeMap::new();
    let of = |scores: &Scores| {
        let scores = scores.items.iter().map(|item| (item.place, item.value));
        scores.collect::<BTreeMap<_, _>>()
    };
    let by = of(order);
    for place in &selected.models {
        // A model without the score that orders has no place among the others.
        if !by.contains_key(place) {
            continue;
        }
        let at = *known
            .entry(group_of(selected, *place, &fields))
            .or_insert_with(|| {
                let names = fields
                    .iter()
                    .map(|field| text(&field.value(selected, *place)));
                groups.push((names.collect::<Vec<_>>().join(", "), Vec::new()));
                groups.len() - 1
            });
        groups[at].1.push(*place);
    }
    let values = Vec::from_iter(all.iter().map(of));
    let width = 0.8 / all.len() as f64;
    let mut panels = Vec::new();
    for (title, mut places) in groups {
        places.sort_by(|left, right| by_mean(order.objective.as_ref(), by[left], by[right]));
        places.truncate(options.n.unwrap_or(usize::MAX));
        let marks = all
            .iter()
            .zip(&values)
            .enumerate()
            .map(|(at, (scores, values))| {
                let shift = (at as f64 + 0.5) * width - 0.4;
                let own = places.iter().enumerate();
                let own =
                    own.filter_map(|(at, place)| Some((at as f64 + shift, *values.get(place)?)));
                let (x, height): (Vec<_>, Vec<_>) = own.unzip();
                let bars = Marks::Bars {
                    x,
                    width,
                    base: vec![0.0; height.len()],
                    height,
                };
                series(bars, &scores.label, Vec::new())
            });
        let mut shown = Vec::from_iter(all.iter().map(|scores| scores.label.as_str()));
        shown.dedup();
        panels.push(Panel {
            title,
            series: marks.collect(),
            x: axis("", Some(labels(selected, &places))),
            y: axis(&shown.join(", "), None),
            color_scale: None,
        });
    }
    let names = Vec::from_iter(all.iter().map(|scores| scores.label.as_str()));
    Ok(Drawn {
        title: format!("{} of each model", names.join(", ")),
        columns: square(panels.len()),
        panels,
        partitions: all.iter().flat_map(Scores::partitions).collect(),
        notes: all.iter().flat_map(|scores| scores.notes.clone()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three models on two datasets, with errors. The last one has no score on the second.
    fn grid() -> Grid {
        let cell = |value| Some((value, 1));
        Grid {
            column_names: vec!["corn".into(), "milk".into()],
            row_names: vec!["PLS".into(), "Ridge".into(), "SVR".into()],
            cells: vec![
                vec![cell(1.0), cell(30.0)],
                vec![cell(3.0), cell(10.0)],
                vec![cell(2.0), None],
            ],
        }
    }

    fn options(order: Option<&str>, n: Option<usize>) -> Options {
        Options {
            order: order.map(str::to_owned),
            n,
            ..Options::default()
        }
    }

    #[test]
    fn the_scale_of_a_heatmap_goes_from_the_worst_to_the_best() {
        let scaled = grid().scaled("column", false);
        assert_eq!(scaled[0], [1.0, 0.0]);
        assert_eq!(scaled[1], [0.0, 1.0]);
        assert_eq!(scaled[2][0], 0.5);
        let scaled = grid().scaled("row", false);
        assert_eq!(scaled[0], [1.0, 0.0]);
        // One value alone is the best of its row.
        assert_eq!(scaled[2][0], 1.0);
        assert_eq!(grid().scaled("all", true)[0], [0.0, 1.0]);
    }

    #[test]
    fn the_rows_of_a_heatmap_in_the_asked_order() {
        let rows = |order, n| grid().rows(&options(order, n), false).unwrap();
        assert_eq!(rows(None, None), [0, 1, 2]);
        assert_eq!(rows(Some("corn"), None), [0, 2, 1]);
        assert_eq!(rows(Some("milk"), None), [1, 0, 2]);
        // Ranks 1 2, 3 1 and 2 3: Borda gives 3, 2 and 1 points.
        assert_eq!(rows(Some("borda"), None), [0, 1, 2]);
        // Both are the best of a dataset, so they stay with a smaller `n` too.
        assert_eq!(rows(None, Some(1)), [0, 1]);
        assert!(grid().rows(&options(Some("size"), None), false).is_err());
    }
}
