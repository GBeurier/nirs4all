//! Charts of results and datasets, in one form that every host can draw.
//!
//! [`describe`] turns stored results or a dataset into a [`Chart`]: the numbers, axes, units and
//! colours of the picture. [`chart_json`] draws it as SVG or PNG. A host with its own renderer reads the same
//! description and computes nothing. Only `charts/draw.rs` knows the drawing library.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::DslChartRenderer;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[path = "charts/data.rs"]
mod data;
#[path = "charts/diagram.rs"]
mod diagram;
#[path = "charts/draw.rs"]
mod draw;
#[path = "charts/explanation.rs"]
pub(crate) mod explanation;
pub use explanation::explanation_figures;
#[path = "charts/numbers.rs"]
mod numbers;
#[path = "charts/predictions.rs"]
mod predictions;
#[path = "charts/preprocessings.rs"]
mod preprocessings;
#[path = "charts/scores.rs"]
mod scores;
#[path = "charts/steps.rs"]
mod steps;

pub use preprocessings::{
    compare_preprocessings, DatasetDistances, Improvement, PreprocessingComparison,
    PreprocessingMeasures, PreprocessingPair, PreprocessingPlane, PreprocessingSets,
    PreprocessingSummary,
};
pub(crate) use steps::{Rows, StepCharts};

pub const CHART_SCHEMA: &str = "nirs4all.chart.v1";

type Result<T> = std::result::Result<T, String>;

/// A figure: panels in reading order, `columns` in each row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chart {
    pub schema: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub renderer: Option<DslChartRenderer>,
    pub chart: String,
    pub title: String,
    pub columns: usize,
    /// The legend: name and `#rrggbb` colour of each category that a series names.
    pub legend: Vec<(String, String)>,
    /// The recipe asks for a picture without the legend.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hide_legend: bool,
    pub panels: Vec<Panel>,
    /// The assignments in bar order when previewing a recipe.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub folds: Value,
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
    /// A name of the legend for each box.
    Categories(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Marks {
    /// One line for each row of `y`, over the same `x`. A null value breaks the line.
    Lines {
        x: Vec<f64>,
        y: Vec<Vec<Option<f64>>>,
        dashed: bool,
        /// From 0 to 1, when the recipe gives it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opacity: Option<f64>,
    },
    Points {
        x: Vec<f64>,
        y: Vec<f64>,
        /// Crosses in place of discs.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        crossed: bool,
    },
    /// Shaded intervals across the height of the panel.
    Spans { bounds: Vec<[f64; 2]> },
    /// Horizontal changes, one per category, from base to base + height.
    Waterfall { base: Vec<f64>, height: Vec<f64> },
    /// Vertical bars centred on `x`, from `base` to `base + height`.
    Bars {
        x: Vec<f64>,
        width: f64,
        base: Vec<f64>,
        height: Vec<f64>,
    },
    /// The area between two lines. A null value breaks it.
    Band {
        x: Vec<f64>,
        low: Vec<Option<f64>>,
        high: Vec<Option<f64>>,
    },
    /// Boxes of 1 by 1 at these centres, with one text for each line. `links` joins two boxes by
    /// their index. A panel of boxes has no axes.
    Boxes {
        x: Vec<f64>,
        y: Vec<f64>,
        texts: Vec<Vec<String>>,
        links: Vec<[usize; 2]>,
    },
    /// The text of each cell. Row 0 is the first category of `y`.
    Cells { texts: Vec<Vec<String>> },
}

/// The choices of a chart. A chart ignores the names that it does not use, except `by_repetition`,
/// which is refused on a chart without predictions.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChartOptions {
    /// The operator of a host that draws this chart. Without one, Core uses kuva.
    pub renderer: Option<DslChartRenderer>,
    /// The recipe whose folds to show, with the same optional seed as a run.
    pub pipeline: Option<Value>,
    pub random_state: Option<u64>,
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
    /// Axes of the heatmap: `dataset`, `model`, `steps` (those before the model), `branch`,
    /// `config`, `variant`, `fold` or `partition`. The candlestick chart has `x` alone.
    pub x: Option<String>,
    pub y: Option<String>,
    /// How a cell joins its scores: `mean` (default), `median`, `best` or `worst`.
    pub aggregate: Option<String>,
    /// Bars of the histogram: 20 by default.
    pub bins: Option<usize>,
    /// Explanation bins count input columns, rounded to whole groups.
    pub bin_size: Option<f64>,
    pub bin_stride: Option<f64>,
    pub bin_aggregation: Option<String>,
    pub max_display: Option<usize>,
    /// Shows one prediction for the rows of each sample.
    #[serde(flatten)]
    pub repetition: crate::results_read::Repetition,
}

/// A chart name with its options and its source. `result` is a run, an opened experiment,
/// an explanation or the answer of [`compare_preprocessings`]. `dataset` is a dataset item
/// or its public record.
/// A list of answers in `result` shows the models of several runs. A chart of one run, such as
/// `pipeline_diagram`, shows the winner on the requested dataset.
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
    let result = &request.result;
    if options.pipeline.is_some() {
        let previews = ["folds", "pipeline_diagram"].contains(&request.chart.as_str());
        if !previews || !result.is_null() || request.dataset.is_null() {
            return Err(
                "give `pipeline` to `folds` or `pipeline_diagram`, with a `dataset` and without a `result`".into(),
            );
        }
    } else if options.random_state.is_some() {
        return Err("`random_state` needs a `pipeline`".into());
    }
    let runs = result["runs"]
        .as_array()
        .or_else(|| result.as_array())
        .map_or_else(|| std::slice::from_ref(result), Vec::as_slice);
    let asked = |run: &&Value| {
        let dataset = &run["results"]["predictions"][0]["dataset"];
        dataset
            .as_str()
            .is_some_and(|name| options.names_dataset(name))
    };
    let selected;
    let run = if runs.len() > 1
        && matches!(
            request.chart.as_str(),
            "pipeline_diagram" | "folds" | "targets" | "spectral_distribution" | "exclusion_chart"
        ) {
        let eligible = runs
            .iter()
            .filter(|run| options.dataset.is_none() || asked(run));
        selected = crate::read_run::final_model(
            &serde_json::json!({"runs":eligible.collect::<Vec<_>>()}),
            None,
        )?;
        &selected
    } else {
        runs.first().unwrap_or(&Value::Null)
    };
    let dataset = &request.dataset;
    let record = if dataset.get("schema").is_some() {
        dataset
    } else {
        &dataset["dataset"]
    };
    let folds = run["training_outcome"]["effective_plan"]["fold_set"]
        .get("folds")
        .unwrap_or(&dataset["folds"]);
    let by = options.repetition.requested()?;
    let joins = [
        "observed_predicted",
        "residuals",
        "top_models",
        "confusion_matrix",
        "score_heatmap",
        "score_distribution",
        "candlestick",
        "branch_summary",
    ];
    if by.is_some() && !joins.contains(&request.chart.as_str()) {
        return Err(format!(
            "`{}` shows no predictions: `by_repetition` is for the charts {}",
            request.chart,
            joins.join(", ")
        ));
    }
    let read = |run: &Value| predictions::read(run)?.level(by);
    let result = || {
        let mut others = runs.iter().enumerate();
        let first = others.next().map_or(&Value::Null, |(_, run)| run);
        others.try_fold(read(first)?, |all, (at, run)| all.with(read(run)?, at))
    };
    let mut chart = match request.chart.as_str() {
        "observed_predicted" => result()?.models(options, true, false),
        "residuals" => result()?.models(options, false, true),
        "top_models" => result()?.models(options, true, true),
        "confusion_matrix" => result()?.confusion_matrix(options),
        "score_heatmap" => scores::heatmap(&result()?, options),
        "score_distribution" => scores::distribution(&result()?, options),
        "candlestick" => scores::candlestick(&result()?, options),
        "branch_summary" => scores::branches(&result()?, options),
        "pipeline_diagram" if options.pipeline.is_none() => {
            diagram::pipeline(&read(run)?, run, options)
        }
        name @ ("spectral" | "beeswarm" | "waterfall") => {
            explanation::check(name, run["additive"] != false)?;
            explanation::check_bins(name, options)?;
            explanation::chart(name, run, options)
        }
        "spectra" => {
            let table = data::read(record, None, &request.chart)?;
            data::spectra(&[table], options.partition.as_deref(), false)
        }
        "spectral_distribution" => {
            let mut table = data::read(record, None, &request.chart)?;
            table.samples.place_validation(folds);
            data::spectral_distribution(&[table], folds)
        }
        name @ ("folds" | "targets" | "pipeline_diagram") => {
            if let Some(pipeline) = &options.pipeline {
                #[cfg(not(target_arch = "wasm32"))]
                let library = crate::methods_library::configured_source()
                    .or_else(|| std::env::var_os("N4M_LIBRARY_PATH").map(Into::into))
                    .ok_or("a recipe needs the Methods library")?;
                #[cfg(target_arch = "wasm32")]
                let library = std::path::PathBuf::from("wasm");
                let pipeline = crate::runs::recipe_item(pipeline)?;
                crate::pipeline_workflow::recipe_chart(
                    name == "folds",
                    dataset,
                    &pipeline,
                    options.random_state,
                    &library,
                )
            } else {
                let mut samples = data::read(record, None, &request.chart)?.samples;
                samples.place_validation(folds);
                match name {
                    "folds" => data::folds(samples, folds),
                    _ => data::targets(samples, folds, false),
                }
            }
        }
        name @ ("preprocessing_planes" | "preprocessing_measures" | "dataset_distances") => {
            let comparison = Deserialize::deserialize(run).map_err(|error| {
                format!("`{name}` draws the answer of `compare_preprocessings`: {error}")
            })?;
            match name {
                "preprocessing_planes" => preprocessings::planes(&comparison),
                "preprocessing_measures" => preprocessings::measures(&comparison),
                _ => preprocessings::distances(&comparison),
            }
        }
        "exclusion_chart" => steps::exclusion(record, run),
        name @ ("augment_chart" | "augment_details_chart") => Err(format!(
            "`{name}` shows the copies that a run makes, and no result keeps their spectra: write \
             the step `{name}` in the recipe, after its `sample_augmentation`"
        )),
        name => Err(format!("unknown chart `{name}`")),
    }?;
    if let Some(by) = by {
        chart.title.push_str(", scans joined");
        if let Some(column) = by.by_repetition.as_str() {
            chart.title.push_str(" by ");
            chart.title.push_str(column);
        }
    }
    chart.chart.clone_from(&request.chart);
    chart.renderer.clone_from(&options.renderer);
    Ok(chart)
}

pub(crate) use diagram::preview as recipe_diagram;

/// Draw the rows as the recipe reads them, after its changes of partition and repetitions.
pub(crate) fn preview(
    dataset: &Value,
    folds: dag_ml_core::FoldSet,
    unused: &BTreeMap<String, String>,
) -> Result<Chart> {
    let mut samples = data::samples(dataset, None, "folds")?;
    for (id, part) in samples.ids.iter().zip(&mut samples.partitions) {
        if unused.contains_key(id) {
            part.clear();
        }
    }
    let mut folds = serde_json::json!(folds.folds);
    for fold in folds.as_array_mut().into_iter().flatten() {
        // The names of the results of a run.
        let name = fold["fold_id"].as_str().unwrap_or_default();
        fold["fold_id"] = crate::run_result::shown_name(name).into();
    }
    let mut chart = data::folds(samples, &folds)?;
    chart.folds = folds;
    Ok(chart)
}

/// A chart from JSON: a [`ChartRequest`], or a description to draw.
pub fn chart_json(input: &str, format: &str) -> Result<Vec<u8>> {
    chart_output(input, format).map(|(_, bytes)| bytes)
}

/// The file type and its content. With `auto`, use the renderer's format, PNG by default.
pub fn chart_output(input: &str, format: &str) -> Result<(String, Vec<u8>)> {
    let json = |error: serde_json::Error| error.to_string();
    let mut input: Value = serde_json::from_str(input).map_err(json)?;
    let chart = if input["schema"] == CHART_SCHEMA {
        serde_json::from_value(input).map_err(json)?
    } else {
        if let Some(name @ ("spectral" | "beeswarm" | "waterfall")) = input["chart"].as_str() {
            let name = name.to_owned();
            if let Some(options) = input.get_mut("options") {
                explanation::layout(&name, options, false);
            }
        }
        let mut request: ChartRequest = serde_json::from_value(input).map_err(json)?;
        if let Some(name) = request.dataset.as_str() {
            if std::path::Path::new(name).exists() {
                let (item, warnings) =
                    crate::dataset_read::read_dataset(serde_json::json!({"input":name}))?;
                for warning in warnings {
                    eprintln!("{warning}");
                }
                request.dataset = item;
            } else {
                request.options.dataset = Some(name.into());
                request.dataset = Value::Null;
            }
        }
        describe(&request)?
    };
    if format == "description" {
        return Ok((format.into(), serde_json::to_vec(&chart).map_err(json)?));
    }
    picture(&chart, format)
}

fn picture(chart: &Chart, asked: &str) -> Result<(String, Vec<u8>)> {
    let format = if asked == "auto" { "png" } else { asked };
    if let Some(renderer) = &chart.renderer {
        let name = renderer.name();
        let failure = |why: String| format!("chart renderer `{name}`: {why}");
        let supported = |kind: &str| matches!(kind, "svg" | "png" | "pdf" | "html");
        if !supported(format) {
            return Err(failure(format!(
                "unknown format `{format}`; use svg, png, pdf or html"
            )));
        }
        let mut params = match renderer {
            DslChartRenderer::Name(_) => BTreeMap::new(),
            DslChartRenderer::Operator { params, .. } => params.clone(),
        };
        params.insert(
            "chart".into(),
            serde_json::to_value(chart).map_err(|e| e.to_string())?,
        );
        params.insert("format".into(), format.into());
        let answer = crate::methods::host::render(name, &params).map_err(failure)?;
        let found = answer.result.as_ref().and_then(Value::as_str);
        let Some(found) = found.filter(|kind| supported(kind)) else {
            return Err(failure(
                "give the format of the picture: svg, png, pdf or html".into(),
            ));
        };
        if asked != "auto" && found != asked {
            return Err(failure(format!("gave {found} for a request for {asked}")));
        }
        let bytes = answer
            .state
            .filter(|bytes| !bytes.is_empty())
            .ok_or_else(|| failure("gave no picture".into()))?;
        return Ok((found.into(), bytes.to_vec()));
    }
    let bytes = match format {
        "svg" => draw::draw_svg(chart).map(String::into_bytes),
        #[cfg(not(target_arch = "wasm32"))]
        "png" => draw::draw_png(chart),
        #[cfg(target_arch = "wasm32")]
        "png" => Err("a page draws svg, which every browser shows: use svg, or Node.js".into()),
        _ => Err(format!(
            "unknown format `{format}`; use description, svg or png"
        )),
    }?;
    Ok((format.into(), bytes))
}

/// The colours of nirs4all-ui: one for each partition, then those of other categories.
fn figure(title: String, columns: usize, panels: Vec<Panel>) -> Chart {
    const OTHERS: [&str; 10] = [
        "#0d9488", "#2563eb", "#d97706", "#e11d48", "#7c3aed", "#059669", "#ea580c", "#0284c7",
        "#db2777", "#65a30d",
    ];
    let mut legend: Vec<(String, String)> = Vec::new();
    let names = panels.iter().flat_map(|panel| &panel.series);
    let names = names.flat_map(|series| match &series.color {
        Color::Category(name) => std::slice::from_ref(name),
        Color::Categories(names) => names,
        Color::Values(_) => &[],
    });
    for name in names {
        if legend.iter().all(|known| known.0 != *name) {
            let color = match name.as_str() {
                "Mean spectrum" => "#000000",
                "increase" => "#ff0051",
                "decrease" => "#008bfb",
                "train" => "#0d9488",
                "validation" => "#4f46e5",
                "test" => "#d97706",
                "ideal" => "#6b7280",
                "original" => "#94a3b8",
                "copy" => "#ea580c",
                "included" => "#059669",
                "excluded" => "#e11d48",
                "data" => "#cbd5e1",
                "preprocessing" => "#93c5fd",
                "augmentation" => "#86efac",
                "exclusion" => "#fda4af",
                "merge" => "#5eead4",
                "target" => "#fcd34d",
                "model" => "#fca5a5",
                _ => OTHERS[legend.len() % OTHERS.len()],
            };
            legend.push((name.to_owned(), color.into()));
        }
    }
    Chart {
        schema: CHART_SCHEMA.into(),
        folds: Value::Null,
        renderer: None,
        chart: String::new(),
        title,
        columns,
        legend,
        hide_legend: false,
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
