//! Charts of results and datasets, in one form that every host can draw.
//!
//! [`describe`] turns stored results or a dataset into a [`Chart`]: the numbers, axes, units and
//! colours of the picture. [`draw_svg`] and [`draw_png`] draw it. A host with its own renderer reads the same
//! description and computes nothing. Only `charts/draw.rs` knows the drawing library.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[path = "charts/data.rs"]
mod data;
#[path = "charts/draw.rs"]
mod draw;
#[path = "charts/numbers.rs"]
mod numbers;
#[path = "charts/predictions.rs"]
mod predictions;
#[path = "charts/scores.rs"]
mod scores;

pub use draw::{draw_png, draw_svg};

pub const CHART_SCHEMA: &str = "nirs4all.chart.v1";

type Result<T> = std::result::Result<T, String>;

/// A figure: panels in reading order, `columns` in each row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chart {
    pub schema: String,
    pub chart: String,
    pub title: String,
    pub columns: usize,
    /// The legend: name and `#rrggbb` colour of each category that a series names.
    pub legend: Vec<(String, String)>,
    pub panels: Vec<Panel>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Panel {
    pub title: String,
    pub x: Axis,
    pub y: Axis,
    /// The scale of the series that are coloured by value.
    pub color_scale: Option<ColorScale>,
    pub series: Vec<Series>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Axis {
    pub label: String,
    pub unit: Option<String>,
    /// The coordinate of a category is its index, from 0.
    pub categories: Option<Vec<String>>,
    pub limits: Option<[f64; 2]>,
    /// The axis runs from right to left, or from top to bottom.
    pub reversed: bool,
}

/// `low` and `high` have the first and the last colour of the palette. `low` is the larger
/// number when a small value is the best one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorScale {
    pub label: String,
    pub palette: Palette,
    pub low: f64,
    pub high: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Palette {
    Viridis,
    Blues,
    RedYellowGreen,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Series {
    #[serde(flatten)]
    pub marks: Marks,
    pub color: Color,
    /// The name of each line, or the sample of each point.
    pub names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Color {
    /// A name of the legend.
    Category(String),
    /// A value of the colour scale for each line, bar or cell row by row.
    Values(Vec<Option<f64>>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Marks {
    /// One line for each row of `y`, over the same `x`. A null value breaks the line.
    Lines {
        x: Vec<f64>,
        y: Vec<Vec<Option<f64>>>,
        dashed: bool,
    },
    Points {
        x: Vec<f64>,
        y: Vec<f64>,
    },
    /// Vertical bars centred on `x`, from `base` to `base + height`.
    Bars {
        x: Vec<f64>,
        width: f64,
        base: Vec<f64>,
        height: Vec<f64>,
    },
    /// The text of each cell. Row 0 is the first category of `y`.
    Cells {
        texts: Vec<Vec<String>>,
    },
}

/// The choices of a chart. A chart ignores the names that it does not use.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChartOptions {
    /// Metric shown, and used to rank. By default the selection metric of the run.
    pub metric: Option<String>,
    /// Partition that ranks the models: `val` by default.
    pub rank_partition: Option<String>,
    /// Partition shown: `train`, `val` or `test`.
    pub partition: Option<String>,
    /// `refit`, `cv` (each fold), `average` (of the folds) or `all`.
    pub scope: Option<String>,
    /// Number of models: 5 by default.
    pub k: Option<usize>,
    /// Keeps the results of one dataset or one model.
    pub dataset: Option<String>,
    pub model: Option<String>,
    /// Axes of the heatmap: `dataset`, `model`, `steps` (those before the model), `config`,
    /// `variant`, `fold` or `partition`.
    pub x: Option<String>,
    pub y: Option<String>,
    /// How a cell joins its scores: `mean` (default), `median`, `best` or `worst`.
    pub aggregate: Option<String>,
    /// Bars of the histogram: 20 by default.
    pub bins: Option<usize>,
    /// Shows one prediction for the rows of each sample.
    pub by_sample: Option<crate::results_read::BySample>,
}

/// A chart name with its options and its source: `result` is the answer of a pipeline run or of
/// an opened experiment, `dataset` is a public dataset record.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChartRequest {
    pub chart: String,
    #[serde(default)]
    pub options: ChartOptions,
    #[serde(default)]
    pub result: Value,
    #[serde(default)]
    pub dataset: Value,
}

/// Describe one chart. Bins, means and quantiles need a configured Methods runtime.
pub fn describe(request: &ChartRequest) -> Result<Chart> {
    let options = &request.options;
    let result = || match &options.by_sample {
        Some(by) => predictions::read(&request.result)?.by_sample(by),
        None => predictions::read(&request.result),
    };
    let mut chart = match request.chart.as_str() {
        "observed_predicted" => result()?.models(options, true, false),
        "residuals" => result()?.models(options, false, true),
        "top_models" => result()?.models(options, true, true),
        "confusion_matrix" => result()?.confusion_matrix(options),
        "score_heatmap" => scores::heatmap(&result()?, options),
        "score_distribution" => scores::distribution(&result()?, options),
        "spectra" => data::spectra(&request.dataset, options),
        "folds" => data::folds(&request.dataset, &request.result),
        "targets" => data::targets(&request.dataset, &request.result),
        name => Err(format!("unknown chart `{name}`")),
    }?;
    chart.chart.clone_from(&request.chart);
    Ok(chart)
}

/// A chart from JSON: a [`ChartRequest`], or a description to draw.
/// `format` is `description` (JSON), `svg` or `png`.
pub fn chart_json(input: &str, format: &str) -> Result<Vec<u8>> {
    let json = |error: serde_json::Error| error.to_string();
    let input: Value = serde_json::from_str(input).map_err(json)?;
    let chart = if input["schema"] == CHART_SCHEMA {
        serde_json::from_value(input).map_err(json)?
    } else {
        describe(&serde_json::from_value(input).map_err(json)?)?
    };
    match format {
        "description" => serde_json::to_vec(&chart).map_err(json),
        "svg" => draw_svg(&chart).map(String::into_bytes),
        "png" => draw_png(&chart),
        _ => Err(format!(
            "unknown format `{format}`; use description, svg or png"
        )),
    }
}

/// The colours of nirs4all-ui: one for each partition, then those of other categories.
fn figure(title: String, columns: usize, panels: Vec<Panel>) -> Chart {
    const OTHERS: [&str; 10] = [
        "#0d9488", "#2563eb", "#d97706", "#e11d48", "#7c3aed", "#059669", "#ea580c", "#0284c7",
        "#db2777", "#65a30d",
    ];
    let mut legend: Vec<(String, String)> = Vec::new();
    for series in panels.iter().flat_map(|panel| &panel.series) {
        let Color::Category(name) = &series.color else {
            continue;
        };
        if legend.iter().all(|known| known.0 != *name) {
            let color = match name.as_str() {
                "train" => "#0d9488",
                "validation" => "#4f46e5",
                "test" => "#d97706",
                "ideal" => "#6b7280",
                _ => OTHERS[legend.len() % OTHERS.len()],
            };
            legend.push((name.clone(), color.into()));
        }
    }
    Chart {
        schema: CHART_SCHEMA.into(),
        chart: String::new(),
        title,
        columns,
        legend,
        panels,
    }
}

fn axis(label: &str, categories: Option<Vec<String>>) -> Axis {
    Axis {
        label: label.into(),
        categories,
        ..Axis::default()
    }
}

fn series(marks: Marks, color: &str, names: Vec<String>) -> Series {
    let color = Color::Category(color.into());
    Series {
        marks,
        color,
        names,
    }
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn strings(value: &Value) -> Vec<String> {
    let text = |value: &Value| {
        value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned)
    };
    items(value).iter().map(text).collect()
}

fn range(values: impl IntoIterator<Item = f64>) -> Option<(f64, f64)> {
    let finite = values.into_iter().filter(|value| value.is_finite());
    finite.fold(None, |seen, value| {
        let (low, high) = seen.unwrap_or((value, value));
        Some((value.min(low), value.max(high)))
    })
}
