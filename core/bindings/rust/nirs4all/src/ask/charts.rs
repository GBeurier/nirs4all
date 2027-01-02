//! The charts of results, in the description that every host can draw. Each one reads the
//! selection of the question: what it ranks, scores and leaves out is what the table shows.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::DslChartRenderer;
use dag_ml_results::store::{Labels, Partition};
use dag_ml_results::table::Answer;
use serde::Deserialize;
use serde_json::Value;

use super::question::OneOrMore;
use super::ranking::{rank, CommonRows, Order, Ranking};
use super::select::{Place, Selected};
use super::table::{notes_on, Field};
use super::ScoreName;
use crate::charts::{figure, of_run, picture, Chart, Panel};

#[path = "charts/points.rs"]
mod points;
#[path = "charts/scores.rs"]
mod scores;

/// The charts with the options of each one. All of them also take `style` and `renderer`.
const CHARTS: [(&str, &[&str]); 12] = [
    (
        "measured_predicted",
        &["partition", "score", "by", "n", "each"],
    ),
    ("residuals", &["partition", "score", "by", "n", "each", "x"]),
    (
        "top_models",
        &["partition", "score", "by", "n", "each", "x"],
    ),
    (
        "confusion_matrix",
        &["partition", "score", "by", "n", "each", "show"],
    ),
    (
        "score_heatmap",
        &[
            "score", "x", "y", "by", "cell", "scale", "show", "order", "n", "each",
        ],
    ),
    (
        "score_distribution",
        &["score", "bins", "clip", "layout", "folds", "each"],
    ),
    ("candlestick", &["score", "x", "clip", "folds", "each"]),
    ("branch_summary", &["score", "level", "folds", "each"]),
    ("score_bars", &["score", "by", "n", "each"]),
    ("pipeline_diagram", &["by"]),
    ("folds", &["by"]),
    ("targets", &["by"]),
];

#[derive(Default, Deserialize)]
#[serde(default)]
struct Options {
    partition: Option<OneOrMore<String>>,
    score: Option<OneOrMore<String>>,
    by: Option<String>,
    n: Option<usize>,
    each: Option<OneOrMore<String>>,
    x: Option<String>,
    y: Option<String>,
    cell: Option<String>,
    scale: Option<String>,
    show: Option<String>,
    order: Option<String>,
    bins: Option<usize>,
    clip: Option<f64>,
    layout: Option<String>,
    folds: bool,
    level: Option<f64>,
    style: Style,
    renderer: Option<DslChartRenderer>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Style {
    /// A colour for each name of the legend.
    colors: BTreeMap<String, String>,
    legend: Option<bool>,
}

impl Options {
    fn read(chart: &str, asked: &BTreeMap<String, Value>) -> Result<Self, String> {
        let known = CHARTS.iter().find(|(name, _)| *name == chart);
        let (_, own) = known.ok_or_else(|| {
            let names = CHARTS.map(|(name, _)| name).join(", ");
            format!(
                "results have no chart `{chart}`. Their charts: {names}. Those of a dataset or of \
                 a recipe take it as `dataset` or `pipeline`"
            )
        })?;
        let accepted = |name: &str| own.contains(&name) || ["style", "renderer"].contains(&name);
        if let Some(name) = asked.keys().find(|name| !accepted(name)) {
            return Err(format!(
                "the chart `{chart}` has no option `{name}`: it takes {}, style, renderer",
                own.join(", ")
            ));
        }
        let values = asked
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()));
        let read = serde_json::from_value::<Self>(Value::Object(values.collect()));
        let mut options = read
            .map_err(|error| format!("an option of the chart `{chart}` is not valid: {error}"))?;
        if chart == "score_distribution" && !asked.contains_key("clip") {
            // A few failed models would leave all the others in one bar.
            options.clip = Some(1.5);
        }
        Ok(options)
    }

    /// The fields that give a panel each. Every chart already has one for each target.
    fn each(&self) -> Vec<String> {
        let mut each = self.each.as_ref().map_or_else(Vec::new, OneOrMore::to_vec);
        each.retain(|field| field != "target");
        each
    }

    fn scores(&self) -> Option<Vec<String>> {
        self.score.as_ref().map(OneOrMore::to_vec)
    }

    /// The scores of a chart that shows several. None is the one that ranks.
    fn several_scores(&self) -> Result<Vec<Option<String>>, String> {
        match self.scores() {
            None => Ok(vec![None]),
            Some(names) if names.is_empty() => Err("name one score or more to draw".into()),
            Some(names) => Ok(names.into_iter().map(Some).collect()),
        }
    }

    /// The one score of a chart that shows one.
    fn one_score(&self) -> Result<Option<String>, String> {
        match self.scores().as_deref() {
            None => Ok(None),
            Some([one]) => Ok(Some(one.clone())),
            Some(several) => Err(format!(
                "this chart shows one score, and `score` has {}",
                several.len()
            )),
        }
    }
}

/// The value of an option with a few words.
fn choice(
    option: &str,
    asked: Option<&str>,
    words: &[&'static str],
) -> Result<&'static str, String> {
    let Some(asked) = asked else {
        return Ok(words[0]);
    };
    let found = words.iter().find(|word| **word == asked);
    found
        .copied()
        .ok_or_else(|| format!("`{option}` is {}, and not `{asked}`", words.join(" or ")))
}

/// Panels, and what a reader of them must know.
struct Drawn {
    title: String,
    columns: usize,
    panels: Vec<Panel>,
    partitions: BTreeSet<Partition>,
    notes: Vec<String>,
}

/// One chart: its description, or its picture as `svg` or `png`. The text of the answer holds the
/// notes that the table of the same models has.
pub fn chart(
    selected: &Selected,
    name: &str,
    options: &BTreeMap<String, Value>,
    format: Option<&str>,
) -> Result<Answer, String> {
    let options = Options::read(name, options)?;
    if selected
        .models
        .iter()
        .all(|place| selected.stays_out(*place))
    {
        return Err(match name {
            "branch_summary" => "no model of this selection is in a branch".into(),
            _ => "no model to draw: the selection is empty".into(),
        });
    }
    if matches!(name, "pipeline_diagram" | "folds" | "targets") {
        // They show one run: that of the best model of the selection.
        let best = Picked::of(selected, &options, 1)?.places[0];
        let chart = of_run::chart(name, selected.store(best), selected.model(best))?;
        return answered(chart, name, options, format, None);
    }
    let drawn = match name {
        "measured_predicted" => points::pairs(selected, &options, true, false),
        "residuals" => points::pairs(selected, &options, false, true),
        "top_models" => points::pairs(selected, &options, true, true),
        "confusion_matrix" => points::confusion_matrix(selected, &options),
        "score_heatmap" => scores::heatmap(selected, &options),
        "score_distribution" => scores::distribution(selected, &options),
        "candlestick" => scores::candlestick(selected, &options),
        "branch_summary" => scores::branch_summary(selected, &options),
        _ => scores::bars(selected, &options),
    }?;
    let mut notes = notes_on(selected, &drawn.partitions);
    for note in drawn.notes {
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    let chart = figure(drawn.title, drawn.columns, drawn.panels);
    let text = (!notes.is_empty()).then(|| notes.join("\n"));
    answered(chart, name, options, format, text)
}

fn answered(
    mut chart: Chart,
    name: &str,
    options: Options,
    format: Option<&str>,
    text: Option<String>,
) -> Result<Answer, String> {
    chart.chart = name.into();
    chart.renderer = options.renderer;
    options.style.apply(&mut chart)?;
    let mut answer = Answer {
        text,
        ..Answer::default()
    };
    match format {
        None | Some("description") => {
            answer.record = serde_json::to_value(&chart).map_err(|error| error.to_string())?;
        }
        Some(format) => {
            let (kind, bytes) = picture(&chart, format)?;
            answer.files.push((format!("{name}.{kind}"), bytes));
        }
    }
    Ok(answer)
}

impl Style {
    fn apply(&self, chart: &mut Chart) -> Result<(), String> {
        chart.hide_legend = self.legend == Some(false);
        for (name, color) in &self.colors {
            let digits = color.strip_prefix('#').unwrap_or_default();
            let valid = digits.chars().all(|digit| digit.is_ascii_hexdigit());
            let full = match digits.len() {
                6 if valid => digits.to_owned(),
                3 if valid => digits.chars().flat_map(|digit| [digit, digit]).collect(),
                _ => {
                    return Err(format!(
                        "`{color}` is no colour: write it as \"#d97706\" or \"#c00\""
                    ))
                }
            };
            let Some(entry) = chart.legend.iter_mut().find(|(known, _)| known == name) else {
                let known = chart.legend.iter().map(|(name, _)| name.as_str());
                return Err(format!(
                    "this chart has no `{name}` to colour. It has: {}",
                    known.collect::<Vec<_>>().join(", ")
                ));
            };
            entry.1 = format!("#{full}");
        }
        Ok(())
    }
}

/// The models of a chart, with the ranking that chose them.
struct Picked {
    places: Vec<Place>,
    /// The one that the chart made. The selection has its own.
    ranking: Option<Ranking>,
}

impl Picked {
    /// The best `n` of each value of `each`, by the order of the question or else by `by`. Models
    /// that the question took by their ids are all shown, in its order.
    fn of(selected: &Selected, options: &Options, usual: usize) -> Result<Self, String> {
        let named = selected.with_inputs && selected.narrowed;
        let ranking = if options.by.is_some() || (selected.ranking.is_none() && !named) {
            Some(rank(
                selected,
                &Order {
                    by: options.by.clone(),
                    descending: None,
                    each: options.each(),
                },
            )?)
        } else {
            None
        };
        let several = named || options.by.is_some() || selected.ranking.is_some();
        let n = options
            .n
            .unwrap_or(if several { usual.max(5) } else { usual });
        let places = match &ranking {
            Some(ranking) => {
                let best = ranking
                    .groups
                    .iter()
                    .flat_map(|group| group.ranked.iter().take(n));
                best.map(|ranked| ranked.place).collect()
            }
            None => {
                let fields = options.each();
                let fields = fields.iter().map(|name| Field::parse(selected, name));
                let fields = fields.collect::<Result<Vec<_>, _>>()?;
                let mut counts = BTreeMap::new();
                let mut places = selected.models.clone();
                places.retain(|place| !selected.stays_out(*place));
                places.retain(|place| {
                    let group = super::select::group_of(selected, *place, &fields);
                    let count = counts.entry(group).or_insert(0);
                    *count += 1;
                    *count <= n
                });
                places
            }
        };
        if places.is_empty() {
            return Err("no model of this selection has the score that ranks".into());
        }
        Ok(Self { places, ranking })
    }

    /// The rows that the ranked models have in common, when the order comes from them.
    fn common<'s>(
        &'s self,
        selected: &'s Selected,
        place: Place,
        partition: Partition,
    ) -> Option<&'s CommonRows> {
        let ranking = self.ranking.as_ref().or(selected.ranking.as_ref())?;
        let (group, ranked) = ranking.find(place)?;
        let shown = Some(selected.scoring.unit(selected.store(place)));
        let of_unit = |rows: &&CommonRows| rows.unit.is_none() || rows.unit == shown;
        let common = group.common.as_ref().filter(of_unit)?;
        if self.ranking.is_none() {
            // An option on the scores after the order asks for other rows.
            let shown = selected.score(place, &group.score);
            let same = ranked.is_some_and(|ranked| shown.value.as_ref() == Ok(&ranked.value));
            if !same {
                return None;
            }
        }
        (group.score.partition == partition).then_some(common)
    }
}

/// The names of these models. Those that are the same add what tells them apart.
fn labels(selected: &Selected, places: &[Place]) -> Vec<String> {
    let marks = [
        "dataset",
        "branch",
        "preprocessings",
        "choices",
        "params",
        "run",
        "id",
    ];
    let name = |place: &Place| selected.model(*place).name.as_str();
    let mut same: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (at, place) in places.iter().enumerate() {
        same.entry(name(place)).or_default().push(at);
    }
    let mut labels = Vec::from_iter(places.iter().map(|place| name(place).to_owned()));
    for group in same.values().filter(|group| group.len() > 1) {
        let marked = |mark: &'static str| {
            let value = |at: &usize| text(&Field::Of(mark).value(selected, places[*at]));
            Vec::from_iter(group.iter().map(value))
        };
        let distinct = marks
            .iter()
            .map(|mark| marked(mark))
            .find(|values| values.iter().collect::<BTreeSet<_>>().len() == group.len());
        for (at, value) in group.iter().zip(distinct.unwrap_or_else(|| marked("id"))) {
            labels[*at] += &format!(" [{value}]");
        }
    }
    labels
}

/// A value of a field as a name. What has no value is a dash, and no step at all is "none".
fn text(value: &Value) -> String {
    match value {
        Value::Null => "-".into(),
        Value::String(text) if text.is_empty() => "none".into(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// `n` panels in lines of about the same number.
fn square(n: usize) -> usize {
    (n as f64).sqrt().ceil() as usize
}

/// The names of the targets that a model shows, each with its position in the output. The only
/// target of an output has no position in the keys of the scores.
fn targets(selected: &Selected, place: Place) -> Result<Vec<(Option<u32>, usize, String)>, String> {
    let names = selected.target_names(place)?;
    let asked = selected.target(place)?;
    let all = names.iter().enumerate();
    let all = all.filter(|(at, _)| asked.is_none_or(|asked| asked as usize == *at));
    let own = |at: usize| (names.len() > 1).then_some(at as u32);
    Ok(all
        .map(|(at, name)| (own(at), at, (*name).to_owned()))
        .collect())
}

/// The scores in the title of a panel: those asked, or the one that ranks with the same metric on
/// the test rows.
fn shown_scores(
    selected: &Selected,
    place: Place,
    options: &Options,
) -> Result<Vec<ScoreName>, String> {
    if let Some(asked) = options.scores() {
        let names = asked
            .iter()
            .map(|text| selected.score_name(place, Some(text)));
        return names.collect();
    }
    let first = match &options.by {
        Some(by) => selected.score_name(place, Some(by))?,
        None => selected.usual_score(place).clone(),
    };
    let test = ScoreName {
        partition: Partition::Test,
        basis: Default::default(),
        metric: first.metric.clone(),
    };
    Ok(if first == test {
        vec![test]
    } else {
        vec![first, test]
    })
}

/// The name of the fold of a line.
fn fold_name(selected: &Selected, place: Place, fold: u32) -> String {
    let folds = &selected.store(place).folds;
    let named = folds.get(fold as usize).filter(|_| fold != Labels::NONE);
    named.map_or_else(|| "-".into(), |fold| fold.name.clone())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ask::compare::tests::{datasets, results, store};
    use crate::ask::Results;

    fn drawn(results: &Results, name: &str, options: Value) -> Result<Value, String> {
        let options = options.as_object().unwrap().clone().into_iter().collect();
        let selected = Selected::of(results, &[]).unwrap();
        chart(&selected, name, &options, None).map(|answer| answer.record)
    }

    #[test]
    fn the_points_of_the_best_model() {
        let models: [(&str, &[f64]); 2] = [("SVR", &[4.0, 8.0]), ("PLS", &[3.0, 5.0])];
        let corn = results(vec![store("corn", &[2.0, 4.0], &models)]);
        let chart = drawn(&corn, "measured_predicted", json!({})).unwrap();
        assert_eq!(chart["schema"], crate::charts::CHART_SCHEMA);
        assert_eq!(chart["panels"].as_array().unwrap().len(), 1);
        let panel = &chart["panels"][0];
        assert_eq!(panel["title"], "PLS | test.rmse 1.0000");
        assert_eq!(panel["x"]["label"], "Measured protein");
        assert_eq!(panel["series"][0]["x"], json!([2.0, 4.0]));
        assert_eq!(panel["series"][0]["y"], json!([3.0, 5.0]));
        assert_eq!(panel["series"][0]["names"], json!(["s0", "s1"]));

        // The residuals are against the predicted values, and against the measured ones on demand.
        let chart = drawn(&corn, "residuals", json!({"score": []})).unwrap();
        let panel = &chart["panels"][0];
        assert_eq!(panel["title"], "PLS");
        assert_eq!(panel["series"][0]["x"], json!([3.0, 5.0]));
        assert_eq!(panel["series"][0]["y"], json!([1.0, 1.0]));
        let chart = drawn(&corn, "residuals", json!({"x": "measured"})).unwrap();
        assert_eq!(chart["panels"][0]["series"][0]["x"], json!([2.0, 4.0]));
        let chart = drawn(&corn, "top_models", json!({"n": 5})).unwrap();
        assert_eq!(chart["panels"].as_array().unwrap().len(), 4);
        // Nobody made the predictions of these folds.
        assert!(drawn(&corn, "residuals", json!({"partition": "cv"})).is_err());
        assert!(drawn(&corn, "confusion_matrix", json!({})).is_err());
    }

    #[test]
    fn the_scores_of_models_on_datasets() {
        let all = datasets(&["corn", "milk"]);
        let chart = drawn(&all, "score_heatmap", json!({})).unwrap();
        let panel = &chart["panels"][0];
        assert_eq!(panel["x"]["categories"], json!(["corn", "milk"]));
        assert_eq!(panel["y"]["categories"], json!(["A", "B", "C"]));
        assert_eq!(panel["series"][0]["texts"][1], json!(["2.000", "2.000"]));
        // The smallest error has the last colour.
        assert_eq!(
            (&panel["color_scale"]["low"], &panel["color_scale"]["high"]),
            (&json!(3.0), &json!(1.0))
        );

        let options = json!({"scale": "column", "show": "relative", "order": "borda", "n": 2});
        let chart = drawn(&all, "score_heatmap", options).unwrap();
        let panel = &chart["panels"][0];
        assert_eq!(panel["y"]["categories"], json!(["A", "B"]));
        assert_eq!(
            panel["series"][0]["texts"],
            json!([["1.000", "1.000"], ["0.500", "0.500"]])
        );

        let chart = drawn(&all, "score_bars", json!({"each": "dataset", "n": 2})).unwrap();
        assert_eq!(chart["panels"].as_array().unwrap().len(), 2);
        assert_eq!(chart["panels"][1]["title"], "milk");
        assert_eq!(chart["panels"][1]["x"]["categories"], json!(["A", "B"]));
        let chart = drawn(&all, "score_bars", json!({})).unwrap();
        assert_eq!(chart["panels"][0]["x"]["categories"][0], "A [corn]");
    }

    #[test]
    fn a_wrong_option_says_what_there_is() {
        let corn = datasets(&["corn"]);
        let error = |name: &str, options| drawn(&corn, name, options).unwrap_err();
        assert!(error("score_bars", json!({"bins": 3})).contains("score, by, n, each"));
        assert!(error("observed_predicted", json!({})).contains("measured_predicted"));
        assert!(error("residuals", json!({"x": "true"})).contains("predicted or measured"));
        assert!(error("residuals", json!({"partition": "val"})).contains("validation"));
        let style = json!({"style": {"colors": {"validation": "#c00"}}});
        assert!(error("residuals", style).contains("ideal"));
        let style = json!({"style": {"colors": {"test": "#c00"}, "legend": false}});
        let chart = drawn(&corn, "residuals", style).unwrap();
        assert_eq!(chart["legend"][0], json!(["test", "#cc0000"]));
        assert_eq!(chart["hide_legend"], true);
    }
}
