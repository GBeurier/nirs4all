//! Charts of the stored scores of all models.
use std::collections::BTreeMap;

use super::data::natural;
use super::numbers::{bins, mean, quantiles, summary, Summary};
use super::predictions::{in_scope, larger_is_better, place_of, steps, Results};
use super::*;
use crate::results_read::model;

/// One stored score with the names that a heatmap can use as its axes.
struct Score {
    names: BTreeMap<&'static str, String>,
    value: f64,
}

/// All scores, then those of the first partition and scope that has some.
fn scores(results: &Results, o: &ChartOptions, axes: [&str; 2]) -> Result<(Vec<Score>, String)> {
    let (metric, rank) = (results.metric(o), o.rank());
    let rows = &results.view.predictions;
    let mut all = Vec::new();
    let mut add = |names: [&str; 6],
                   more: Vec<(&'static str, String)>,
                   context: bool,
                   value: Option<f64>,
                   ranked: bool| {
        let [dataset, variant, producer, config, fold, partition] = names;
        let [model, config] = results.name(variant, producer, config);
        // A refit model has no validation rows, so it needs no rank score.
        let ranked = ranked || fold == "final" || axes.contains(&"partition");
        if let Some(value) = value.filter(|_| ranked && o.keeps(dataset, &model)) {
            let names = [
                dataset,
                variant,
                &model.to_lowercase(),
                &config,
                fold,
                partition,
            ];
            let keys = ["dataset", "variant", "model", "config", "fold", "partition"];
            let names = keys.into_iter().zip(names.map(str::to_owned));
            let names = names.chain(more).collect();
            all.push((Score { names, value }, context));
        }
    };
    for row in rows.iter().filter(|_| results.reports.is_empty()) {
        let (partition, fold) = place_of(row);
        let score = |partition: &str| results.score(row, partition, &metric);
        let names = [
            &row.dataset,
            &row.variant_id,
            &row.model_name,
            &row.config_name,
            fold,
            partition,
        ];
        let steps = steps(&results.view, row).map(|steps| ("steps", steps));
        let branch = model(&results.view, row)["branch"].as_str();
        let branch = branch.map(|branch| ("branch", branch.to_owned()));
        add(
            names,
            steps.into_iter().chain(branch).collect(),
            !row.refit_context.is_empty(),
            score(partition),
            score(rank).is_some(),
        );
    }
    let dataset = rows.first().map_or("", |row| &row.dataset);
    for ([variant, producer, fold, partition], metrics) in &results.reports {
        if partition != "train_pool" {
            let names = [dataset, variant, producer, variant, fold, partition];
            add(names, vec![], false, metrics[&metric].as_f64(), true);
        }
    }
    let partitions = match o.partition.as_deref() {
        _ if axes.contains(&"partition") => vec!["all"],
        Some(partition) => vec![partition],
        None => vec!["test", "val", "train"],
    };
    let scopes = o
        .scope
        .as_deref()
        .map_or(vec!["refit", "cv", "average"], |scope| vec![scope]);
    for (partition, scope) in partitions
        .iter()
        .flat_map(|p| scopes.iter().map(move |s| (*p, *s)))
    {
        in_scope(scope, "", false)?;
        let shown = |(score, context): &(Score, bool)| {
            (partition == "all" || score.names["partition"] == partition)
                && in_scope(scope, &score.names["fold"], *context) == Ok(true)
        };
        if all.iter().any(shown) {
            let found = all
                .into_iter()
                .filter(shown)
                .map(|(score, _)| score)
                .collect();
            return Ok((found, format!("{partition}, {scope}")));
        }
    }
    Err(format!(
        "no {metric} score in {} [{}]",
        partitions.join("/"),
        scopes.join("/")
    ))
}

pub(super) fn heatmap(results: &Results, o: &ChartOptions) -> Result<Chart> {
    let (metric, aggregate) = (results.metric(o), o.aggregate.as_deref().unwrap_or("mean"));
    let larger = larger_is_better(&metric)?;
    let default = if results.reports.is_empty() {
        "model"
    } else {
        "config"
    };
    let axes = [
        o.x.as_deref().unwrap_or("fold"),
        o.y.as_deref().unwrap_or(default),
    ];
    let (scores, shown) = scores(results, o, axes)?;
    let mut cells: BTreeMap<[&str; 2], Vec<f64>> = BTreeMap::new();
    for score in &scores {
        let name = |key| {
            score
                .names
                .get(key)
                .ok_or(format!("this result has no heatmap axis `{key}`"))
        };
        cells
            .entry([name(axes[0])?, name(axes[1])?])
            .or_default()
            .push(score.value);
    }
    let labels = |at: usize| {
        let mut names: Vec<String> = cells.keys().map(|key| key[at].to_owned()).collect();
        names.sort_by_cached_key(|name| (natural(name), name.clone()));
        names.dedup();
        names
    };
    let (columns, rows) = (labels(0), labels(1));
    let (mut texts, mut values) = (Vec::new(), Vec::new());
    for row in &rows {
        let mut line = Vec::new();
        for column in &columns {
            let cell = cells.get(&[column.as_str(), row.as_str()]);
            let value = cell.map(|scores| {
                let (low, high) = range(scores.iter().copied()).unwrap();
                match aggregate {
                    "mean" | "median" if scores.len() == 1 => Ok(low),
                    "mean" => mean(scores),
                    "median" => Ok(quantiles(scores, &[0.5])?[0]),
                    "best" => Ok(if larger { high } else { low }),
                    "worst" => Ok(if larger { low } else { high }),
                    _ => Err(format!("unknown aggregate `{aggregate}`")),
                }
            });
            values.push(value.transpose()?);
            line.push(match (values.last().unwrap(), cell.map_or(0, Vec::len)) {
                (Some(value), 1) => format!("{value:.3}"),
                (Some(value), count) => format!("{value:.3} (n={count})"),
                (None, _) => String::new(),
            });
        }
        texts.push(line);
    }
    // The best score has the last colour of the palette.
    let (low, high) = range(values.iter().copied().flatten()).unwrap();
    let (low, high) = if larger { (low, high) } else { (high, low) };
    let panel = Panel {
        title: String::new(),
        x: axis(axes[0], Some(columns)),
        y: Axis {
            reversed: true,
            ..axis(axes[1], Some(rows))
        },
        color_scale: Some(ColorScale {
            label: metric.clone(),
            palette: Palette::RedYellowGreen,
            low,
            high,
        }),
        series: vec![Series {
            marks: Marks::Cells { texts },
            color: Color::Values(values),
            names: Vec::new(),
        }],
    };
    Ok(figure(
        format!("{aggregate} {metric} [{shown}]"),
        1,
        vec![panel],
    ))
}

pub(super) fn distribution(results: &Results, o: &ChartOptions) -> Result<Chart> {
    let metric = results.metric(o);
    let (scores, shown) = scores(results, o, ["", ""])?;
    let partition = match scores[0].names["partition"].as_str() {
        "val" => "validation",
        other => other,
    };
    let scores: Vec<f64> = scores.iter().map(|score| score.value).collect();
    let [min, q25, median, q75, max] = quantiles(&scores, &[0.0, 0.25, 0.5, 0.75, 1.0])?[..] else {
        return Err("Methods gave no quantiles".into());
    };
    // The axis stops at 1.5 interquartile ranges, plus 5% of its length.
    let spread = match (q75 - q25, q75) {
        (0.0, 0.0) => 0.1,
        (0.0, _) => q75.abs() * 0.1,
        (spread, _) => spread,
    };
    let (low, high) = (min.max(q25 - 1.5 * spread), max.min(q75 + 1.5 * spread));
    let pad = (high - low) * 0.05;
    let mut kept = scores.clone();
    kept.retain(|score| (low - pad..=high + pad).contains(score));
    let mut title = format!("{} {metric} scores [{shown}]", scores.len());
    if kept.len() < scores.len() {
        title += &format!(", {} outliers not shown", scores.len() - kept.len());
    }
    let (x, width, height) = bins(&[kept], o.bins.unwrap_or(20).max(2))?;
    let (base, height) = (vec![0.0; x.len()], height.concat());
    let top = range(height.iter().copied()).unwrap().1;
    let line = |name: &str, at: f64| {
        let (x, y) = (vec![at, at], vec![vec![Some(0.0), Some(top)]]);
        series(
            Marks::Lines {
                x,
                y,
                dashed: true,
                opacity: None,
            },
            name,
            vec![format!("{name} {at:.4}")],
        )
    };
    let bars = Marks::Bars {
        x,
        width,
        base,
        height,
    };
    let panel = Panel {
        title: String::new(),
        x: Axis {
            limits: (pad > 0.0).then_some([low - pad, high + pad]),
            ..axis(&format!("{metric} score"), None)
        },
        y: axis("Frequency", None),
        color_scale: None,
        series: vec![
            series(bars, partition, vec![]),
            line("mean", mean(&scores)?),
            line("median", median),
        ],
    };
    Ok(figure(title, 1, vec![panel]))
}

/// The scores of each value of `by`, in the order of their names.
fn by_name(
    results: &Results,
    o: &ChartOptions,
    by: &str,
) -> Result<(Vec<(String, Summary)>, String)> {
    let (scores, shown) = scores(results, o, [by, ""])?;
    let mut sets: BTreeMap<_, Vec<f64>> = BTreeMap::new();
    for score in &scores {
        if let Some(name) = score.names.get(by) {
            let key = (natural(name), name.as_str());
            sets.entry(key).or_default().push(score.value);
        }
    }
    let mut named = Vec::new();
    for ((_, name), values) in sets {
        named.extend(summary(&values)?.map(|summary| (name.to_owned(), summary)));
    }
    Ok((named, shown))
}

/// The range, the quartiles and the mean of the scores of each value of a variable.
pub(super) fn candlestick(results: &Results, o: &ChartOptions) -> Result<Chart> {
    let (metric, by) = (results.metric(o), o.x.as_deref().unwrap_or("model"));
    let (named, shown) = by_name(results, o, by)?;
    if named.is_empty() {
        return Err(format!(
            "this result has no `{by}` to compare the scores by"
        ));
    }
    let at = |place: usize| place as f64;
    let quartile = |side: usize| named.iter().map(move |(_, own)| own.quartiles[side]);
    let boxes = Marks::Bars {
        x: (0..named.len()).map(at).collect(),
        width: 0.5,
        base: quartile(0).collect(),
        height: quartile(2)
            .zip(quartile(0))
            .map(|(high, low)| high - low)
            .collect(),
    };
    let line = |x: [f64; 2], y: [f64; 2]| Marks::Lines {
        x: x.to_vec(),
        y: vec![y.map(Some).to_vec()],
        dashed: false,
        opacity: None,
    };
    let mut marks = Vec::new();
    for (place, (_, own)) in named.iter().enumerate() {
        let place = at(place);
        marks.push(series(
            line([place; 2], [own.min, own.max]),
            "range",
            vec![],
        ));
    }
    marks.push(series(boxes, "quartiles", vec![]));
    for (place, (_, own)) in named.iter().enumerate() {
        let sides = [at(place) - 0.25, at(place) + 0.25];
        marks.push(series(line(sides, [own.mean; 2]), "mean", vec![]));
    }
    let names = named
        .iter()
        .map(|(name, own)| format!("{name} (n={})", own.count));
    let panel = Panel {
        title: String::new(),
        x: axis(by, Some(names.collect())),
        y: axis(&metric, None),
        color_scale: None,
        series: marks,
    };
    Ok(figure(
        format!("{metric} by {by} [{shown}]"),
        1,
        vec![panel],
    ))
}

/// A table of the scores of each branch.
pub(super) fn branches(results: &Results, o: &ChartOptions) -> Result<Chart> {
    let metric = results.metric(o);
    let larger = larger_is_better(&metric)?;
    let (named, shown) = by_name(results, o, "branch")?;
    if named.is_empty() {
        return Err("no model of this run is in a branch".into());
    }
    let columns = ["scores", "mean", "deviation", "min", "max"];
    let (mut texts, mut values) = (Vec::new(), Vec::new());
    for (_, own) in &named {
        let score = |value: f64| match value.is_finite() {
            true => format!("{value:.4}"),
            false => String::new(),
        };
        let deviation = if own.count > 1 {
            own.deviation
        } else {
            f64::NAN
        };
        texts.push(vec![
            own.count.to_string(),
            score(own.mean),
            score(deviation),
            score(own.min),
            score(own.max),
        ]);
        values.extend([None, Some(own.mean), None, Some(own.min), Some(own.max)]);
    }
    let (low, high) = range(values.iter().copied().flatten()).ok_or("no score")?;
    let (low, high) = if larger { (low, high) } else { (high, low) };
    let rows = named.into_iter().map(|(name, _)| name).collect();
    let panel = Panel {
        title: String::new(),
        x: axis("", Some(columns.map(str::to_owned).to_vec())),
        y: Axis {
            reversed: true,
            ..axis("branch", Some(rows))
        },
        color_scale: Some(ColorScale {
            label: metric.clone(),
            palette: Palette::RedYellowGreen,
            low,
            high,
        }),
        series: vec![Series {
            marks: Marks::Cells { texts },
            color: Color::Values(values),
            names: Vec::new(),
        }],
    };
    Ok(figure(
        format!("{metric} of each branch [{shown}]"),
        1,
        vec![panel],
    ))
}
