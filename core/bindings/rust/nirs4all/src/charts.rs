//! Charts of results and datasets, in one form that every host can draw.
//!
//! [`describe`] turns stored results or a dataset into a [`Chart`]: the numbers, axes, units and
//! colours of the picture. [`chart_json`] draws it as SVG or PNG. A host with its own renderer reads the same
//! description and computes nothing. Only `charts/draw.rs` knows the drawing library.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::DslChartRenderer;
use nirs4all_io_core::dataset::CheckedDataset;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::ask::Results;
use crate::request::Request;

#[path = "charts/data.rs"]
pub(crate) mod data;
#[path = "charts/diagram.rs"]
mod diagram;
#[path = "charts/draw.rs"]
mod draw;
#[path = "charts/explanation.rs"]
pub(crate) mod explanation;
pub use explanation::explanation_figures;
#[path = "charts/numbers.rs"]
pub(crate) mod numbers;
#[path = "charts/of_run.rs"]
pub(crate) mod of_run;
#[path = "charts/preprocessings.rs"]
mod preprocessings;
#[path = "charts/steps.rs"]
mod steps;

pub use preprocessings::{
    compare_preprocessings, DatasetDistances, Improvement, PreprocessingComparison,
    PreprocessingMeasures, PreprocessingPair, PreprocessingPlane, PreprocessingSets,
    PreprocessingSummary,
};
pub(crate) use steps::{removed_rows, Rows, StepCharts};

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

/// The choices of a chart. A chart ignores the names that it does not use.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChartOptions {
    /// The operator of a host that draws this chart. Without one, Core uses kuva.
    pub renderer: Option<DslChartRenderer>,
    /// The recipe whose folds to show, with the same optional seed as a run.
    pub pipeline: Option<Value>,
    pub random_state: Option<u64>,
    /// Partition shown: `train`, `val` or `test`.
    pub partition: Option<String>,
    /// The dataset of the run to show, when the results have several.
    pub dataset: Option<String>,
    /// Explanation bins count input columns, rounded to whole groups.
    pub bin_size: Option<f64>,
    pub bin_stride: Option<f64>,
    pub bin_aggregation: Option<String>,
    pub max_display: Option<usize>,
}

/// A chart name with its options and its source. `result` is an explanation or the answer of
/// [`compare_preprocessings`].
#[derive(Clone, Debug)]
pub struct ChartRequest {
    pub chart: String,
    pub options: ChartOptions,
    pub result: Value,
    /// A folder of results, for a program that does not hold them. They are those of a run on the
    /// dataset, or of several with the name of one dataset in the options.
    pub results: Option<std::path::PathBuf>,
    pub dataset: Option<CheckedDataset>,
}

impl ChartRequest {
    /// The field `dataset` is a dataset, the path of its file, or the name of one of the results.
    ///
    /// # Errors
    /// For an unknown field, and for a dataset that cannot be read.
    pub fn read(request: &Request) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Asked {
            chart: String,
            #[serde(default)]
            options: Option<Value>,
            #[serde(default)]
            result: Value,
            #[serde(default)]
            results: Option<std::path::PathBuf>,
            #[serde(default)]
            dataset: Value,
        }
        let json = |error: serde_json::Error| error.to_string();
        let asked = Asked::deserialize(&request.fields).map_err(json)?;
        let mut options = ChartOptions::default();
        if let Some(mut given) = asked.options {
            if matches!(&*asked.chart, "spectral" | "beeswarm" | "waterfall") {
                explanation::layout(&asked.chart, &mut given, false);
            }
            options = serde_json::from_value(given).map_err(json)?;
        }
        let mut dataset = None;
        match asked.dataset.as_str() {
            Some(name) if std::path::Path::new(name).exists() => {
                let input = serde_json::json!({"input": name});
                let (read, warnings) = crate::dataset_read::read_dataset(input)?;
                for warning in warnings {
                    eprintln!("{warning}");
                }
                dataset = Some(read);
            }
            Some(name) => options.dataset = Some(name.into()),
            None => dataset = request.datasets.given(&asked.dataset)?.cloned(),
        }
        Ok(Self {
            chart: asked.chart,
            options,
            result: asked.result,
            results: asked.results,
            dataset,
        })
    }
}

/// Describe one chart of a dataset, of a recipe or of an explanation. `results` are those of a run
/// on this dataset, for its folds and the rows that it removed. The charts of results alone are
/// answers of [`crate::ask::ask`]. Bins, means and quantiles need a configured Methods runtime.
pub fn describe(request: &ChartRequest, results: Option<&Results>) -> Result<Chart> {
    let options = &request.options;
    let result = &request.result;
    if options.pipeline.is_some() {
        let previews = ["folds", "pipeline_diagram"].contains(&request.chart.as_str());
        if !previews || !result.is_null() || request.dataset.is_none() {
            return Err(
                "give `pipeline` to `folds` or `pipeline_diagram`, with a `dataset` and without a `result`".into(),
            );
        }
    } else if options.random_state.is_some() {
        return Err("`random_state` needs a `pipeline`".into());
    }
    let dataset = request.dataset.as_ref();
    let needed = || dataset.ok_or_else(|| "this chart needs a `dataset`".to_owned());
    let run = results.map(|results| of_run::run_of(results, options.dataset.as_deref()));
    let run = run.transpose()?;
    let folds = match (run, dataset) {
        (Some(run), _) => of_run::folds(run),
        (None, Some(dataset)) => data::Fold::of_dataset(dataset),
        (None, None) => Vec::new(),
    };
    let mut chart = match request.chart.as_str() {
        name @ ("spectral" | "beeswarm" | "waterfall") => {
            explanation::check(name, result["additive"] != false)?;
            explanation::check_bins(name, options)?;
            explanation::chart(name, result, options)
        }
        "spectra" => {
            let table = data::read(needed()?, None, &request.chart)?;
            data::spectra(&[table], options.partition.as_deref(), false)
        }
        "spectral_distribution" => {
            let mut table = data::read(needed()?, None, &request.chart)?;
            table.samples.place_validation(&folds);
            data::spectral_distribution(&[table], &folds)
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
                    &Request::on(Map::new(), needed()?),
                    &pipeline,
                    options.random_state,
                    &library,
                )
            } else if name == "pipeline_diagram" {
                let text =
                    "give the recipe as `pipeline`, or ask the result of a run for this chart";
                return Err(text.into());
            } else {
                let mut samples = data::samples(needed()?, None, &request.chart)?;
                samples.place_validation(&folds);
                match name {
                    "folds" => data::folds(samples, &folds),
                    _ => data::targets(samples, &folds, false),
                }
            }
        }
        name @ ("preprocessing_planes" | "preprocessing_measures" | "dataset_distances") => {
            let comparison = Deserialize::deserialize(result).map_err(|error| {
                format!("`{name}` draws the answer of `compare_preprocessings`: {error}")
            })?;
            match name {
                "preprocessing_planes" => preprocessings::planes(&comparison),
                "preprocessing_measures" => preprocessings::measures(&comparison),
                _ => preprocessings::distances(&comparison),
            }
        }
        "exclusion_chart" => {
            let both = dataset.zip(run);
            let (dataset, run) =
                both.ok_or("this chart needs the result of a run beside its `dataset`")?;
            steps::exclusion(dataset, run)
        }
        name @ ("augment_chart" | "augment_details_chart") => Err(format!(
            "`{name}` shows the copies that a run makes, and no result keeps their spectra: write \
             the step `{name}` in the recipe, after its `sample_augmentation`"
        )),
        name => Err(format!(
            "no dataset and no recipe has the chart `{name}`. Those of results are made from the \
             models of a run: `result.models.chart(...)`"
        )),
    }?;
    chart.chart.clone_from(&request.chart);
    chart.renderer.clone_from(&options.renderer);
    Ok(chart)
}

pub(crate) use diagram::preview as recipe_diagram;

/// Draw the rows as the recipe reads them, after its changes of partition and repetitions.
pub(crate) fn preview(
    dataset: &CheckedDataset,
    folds: dag_ml_core::FoldSet,
    unused: &BTreeMap<String, String>,
) -> Result<Chart> {
    let mut samples = data::samples(dataset, None, "folds")?;
    for (id, part) in samples.ids.iter().zip(&mut samples.partitions) {
        if unused.contains_key(id) {
            part.clear();
        }
    }
    let mut chart = data::folds(samples, &data::Fold::of_set(&folds))?;
    let mut folds = serde_json::json!(folds.folds);
    for fold in folds.as_array_mut().into_iter().flatten() {
        // The names of the results of a run.
        let name = fold["fold_id"].as_str().unwrap_or_default();
        fold["fold_id"] = crate::run_store::fold_name(name).into();
    }
    chart.folds = folds;
    Ok(chart)
}

/// The chart of a [`ChartRequest`], or the one that a description tells.
pub fn chart_json(request: &Request, format: &str) -> Result<Vec<u8>> {
    chart_output(request, None, format).map(|(_, bytes)| bytes)
}

/// The file type and its content. With `auto`, use the renderer's format, PNG by default.
pub fn chart_output(
    request: &Request,
    results: Option<&Results>,
    format: &str,
) -> Result<(String, Vec<u8>)> {
    let json = |error: serde_json::Error| error.to_string();
    let chart = if request.fields["schema"] == CHART_SCHEMA {
        Chart::deserialize(&request.fields).map_err(json)?
    } else {
        let asked = ChartRequest::read(request)?;
        let stored = asked.results.as_deref().map(crate::run_folder::open);
        let stored = stored.transpose()?;
        describe(&asked, results.or(stored.as_ref()))?
    };
    if format == "description" {
        return Ok((format.into(), serde_json::to_vec(&chart).map_err(json)?));
    }
    picture(&chart, format)
}

pub(crate) fn picture(chart: &Chart, asked: &str) -> Result<(String, Vec<u8>)> {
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
pub(crate) fn figure(title: String, columns: usize, panels: Vec<Panel>) -> Chart {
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
                "validation" | "cv" => "#4f46e5",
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

pub(crate) fn axis(label: &str, categories: Option<Vec<String>>) -> Axis {
    Axis {
        label: label.into(),
        categories,
        ..Axis::default()
    }
}

pub(crate) fn series(marks: Marks, color: &str, names: Vec<String>) -> Series {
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

pub(crate) fn range(values: impl IntoIterator<Item = f64>) -> Option<(f64, f64)> {
    let finite = values.into_iter().filter(|value| value.is_finite());
    finite.fold(None, |seen, value| {
        let (low, high) = seen.unwrap_or((value, value));
        Some((value.min(low), value.max(high)))
    })
}
