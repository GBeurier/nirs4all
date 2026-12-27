//! What preprocessings change in the geometry of some datasets, and how far they leave the
//! datasets from each other. Methods computes every measure.
use n4m::roles::{run_procedure, FitInputs, MethodResult, Params};
use n4m::{Context, MatrixRef};

use super::numbers::principal_plane;
use super::*;

type Rows = Vec<Vec<f64>>;

/// Datasets before and after each preprocessing, as pairs of a name and its rows. The rows of a
/// dataset keep their order.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessingSets {
    pub raw: Vec<(String, Rows)>,
    pub preprocessed: Vec<(String, Vec<(String, Rows)>)>,
    /// Principal components that hold the structure of a dataset.
    pub components: usize,
    /// Neighbours of the trustworthiness.
    pub neighbors: usize,
}

/// The answer of [`compare_preprocessings`]. The charts `preprocessing_planes`,
/// `preprocessing_measures` and `dataset_distances` read it as their `result`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingComparison {
    pub measures: Vec<PreprocessingMeasures>,
    pub distances: Vec<DatasetDistances>,
    pub planes: Vec<PreprocessingPlane>,
}

/// One dataset before and after one preprocessing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingMeasures {
    pub dataset: String,
    pub preprocessing: String,
    /// Components of the comparison: those asked, or fewer with few rows or columns.
    pub components: usize,
    /// Share of the variance that the components explain.
    pub explained_raw: f64,
    pub explained_preprocessed: f64,
    /// Linear centred kernel alignment: 1 when the distances between samples keep their ratios.
    pub cka: f64,
    /// Share of the first two scores that no rotation and scale can align: 0 is the same shape.
    pub procrustes: f64,
    /// 1 when the neighbours after the preprocessing were neighbours before.
    pub trustworthiness: f64,
    /// Angle between the two principal subspaces. None when the number of columns changes.
    pub grassmann: Option<f64>,
}

/// Two datasets in their common principal components. The two distances are in the unit of the
/// spectra, so a preprocessing that divides all values by 10 also divides them by 10. They do not
/// count a difference that lies outside the kept components.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetDistances {
    pub datasets: [String; 2],
    /// None for the raw spectra.
    pub preprocessing: Option<String>,
    pub centroid: f64,
    pub spread: f64,
    pub grassmann: f64,
}

/// The samples of all datasets on their first two common principal components.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingPlane {
    /// None for the raw spectra.
    pub preprocessing: Option<String>,
    pub explained: [f64; 2],
    pub datasets: Vec<(String, Vec<[f64; 2]>)>,
}

/// Compare each preprocessed dataset with its raw rows, and the datasets with each other.
pub fn compare_preprocessings(sets: &PreprocessingSets) -> Result<PreprocessingComparison> {
    let (mut measures, mut distances, mut planes) = (Vec::new(), Vec::new(), Vec::new());
    for (preprocessing, datasets) in &sets.preprocessed {
        for (dataset, rows) in datasets {
            let raw = sets.raw.iter().find(|(name, _)| name == dataset);
            let raw = &raw
                .ok_or(format!("the raw spectra have no dataset `{dataset}`"))?
                .1;
            if raw.len() != rows.len() {
                return Err(format!(
                    "`{preprocessing}` has {} rows of the dataset `{dataset}` and the raw spectra \
                     have {}: give the same samples in the same order",
                    rows.len(),
                    raw.len()
                ));
            }
            if raw.len() <= 2 * sets.neighbors {
                return Err(format!(
                    "{} neighbours need at least {} samples, and the dataset `{dataset}` has {}: \
                     lower the number of neighbours",
                    sets.neighbors,
                    2 * sets.neighbors + 1,
                    raw.len()
                ));
            }
            let found = transfer(raw, rows, sets, true)?;
            let (before, after) = (width(raw)?, width(rows)?);
            let same_width = before == after;
            measures.push(PreprocessingMeasures {
                dataset: dataset.clone(),
                preprocessing: preprocessing.clone(),
                components: sets.components.min(raw.len()).min(before).min(after),
                explained_raw: scalar(&found, "evr_source")?,
                explained_preprocessed: scalar(&found, "evr_target")?,
                cka: scalar(&found, "cka_similarity")?,
                procrustes: scalar(&found, "procrustes_disparity")?,
                trustworthiness: scalar(&found, "trustworthiness")?,
                grassmann: same_width
                    .then(|| scalar(&found, "grassmann_distance"))
                    .transpose()?,
            });
        }
    }
    let views = std::iter::once((None, &sets.raw));
    let views = views.chain(
        sets.preprocessed
            .iter()
            .map(|(name, all)| (Some(name), all)),
    );
    for (preprocessing, datasets) in views {
        let mut all: Vec<f64> = Vec::new();
        for (dataset, rows) in datasets {
            if width(rows)? != width(&datasets[0].1)? {
                return Err(format!(
                    "{} columns in the dataset `{dataset}` and {} in `{}`: put the datasets on \
                     the same axis first",
                    width(rows)?,
                    width(&datasets[0].1)?,
                    datasets[0].0
                ));
            }
            all.extend(rows.iter().flatten());
        }
        for (at, (dataset, rows)) in datasets.iter().enumerate() {
            for (other, others) in &datasets[at + 1..] {
                let found = transfer(rows, others, sets, false)?;
                distances.push(DatasetDistances {
                    datasets: [dataset.clone(), other.clone()],
                    preprocessing: preprocessing.cloned(),
                    centroid: scalar(&found, "centroid_distance")?,
                    spread: scalar(&found, "spread_distance")?,
                    grassmann: scalar(&found, "grassmann_distance")?,
                });
            }
        }
        let count = datasets.iter().map(|(_, rows)| rows.len()).sum();
        let (points, explained) = principal_plane(&all, count)?;
        let mut points = points.into_iter();
        let own = |(name, rows): &(String, Rows)| {
            (name.clone(), points.by_ref().take(rows.len()).collect())
        };
        planes.push(PreprocessingPlane {
            preprocessing: preprocessing.cloned(),
            explained,
            datasets: datasets.iter().map(own).collect(),
        });
    }
    Ok(PreprocessingComparison {
        measures,
        distances,
        planes,
    })
}

fn width(rows: &Rows) -> Result<usize> {
    let cols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != cols) {
        return Err("the rows of a dataset must have the same number of columns".into());
    }
    Ok(cols)
}

/// A preprocessing can change the number of columns, and Methods reads one number. Columns of zeros
/// change no distance between samples, so they change none of the measures that are read then.
fn transfer(a: &Rows, b: &Rows, sets: &PreprocessingSets, paired: bool) -> Result<MethodResult> {
    let cols = width(a)?.max(width(b)?);
    let padded = |rows: &Rows| -> Vec<f64> {
        let zeros = |row: &Vec<f64>| std::iter::repeat_n(0.0, cols - row.len());
        let rows = rows.iter();
        rows.flat_map(|row| row.iter().copied().chain(zeros(row)))
            .collect()
    };
    let flat = [padded(a), padded(b)];
    let run = || {
        let name = "utilities.transfer_metrics";
        let ctx = Context::new()?;
        let mut params = Params::new(&ctx, name)?;
        params.set_int("n_components", sets.components as i64)?;
        params.set_int("seed", 0)?;
        params.set_bool("paired", paired)?;
        params.set_bool("compute_trust", paired)?;
        if paired {
            params.set_int("k_neighbors", sets.neighbors as i64)?;
        }
        let x = MatrixRef::row_major(&flat[0], a.len(), cols)?;
        let target = MatrixRef::row_major(&flat[1], b.len(), cols)?;
        run_procedure(
            &ctx,
            name,
            Some(&params),
            &FitInputs::new(x).x_target(target),
        )
    };
    run().map_err(|error: n4m::Error| error.to_string())
}

fn scalar(found: &MethodResult, name: &str) -> Result<f64> {
    found.scalar(name).map_err(|error| error.to_string())
}

/// The names of the raw spectra and of each preprocessing in the charts.
fn view(preprocessing: &Option<String>) -> String {
    preprocessing.clone().unwrap_or_else(|| "raw".into())
}

pub(super) fn planes(comparison: &PreprocessingComparison) -> Result<Chart> {
    let panels = comparison.planes.iter().map(|plane| {
        let label = |at: usize| format!("PC{} ({:.1} %)", at + 1, 100.0 * plane.explained[at]);
        let own = plane.datasets.iter().map(|(name, points)| {
            let (x, y) = points.iter().map(|point| (point[0], point[1])).unzip();
            let names = (0..points.len()).map(|row| format!("{name}:{row}"));
            series(Marks::Points { x, y }, name, names.collect())
        });
        Panel {
            title: view(&plane.preprocessing),
            x: axis(&label(0), None),
            y: axis(&label(1), None),
            color_scale: None,
            series: own.collect(),
        }
    });
    let panels: Vec<Panel> = panels.collect();
    let columns = panels.len().clamp(1, 3);
    Ok(figure(
        "datasets in their common principal components".into(),
        columns,
        panels,
    ))
}

/// One panel for each dataset. Every column goes from 0 to 1, and 1 keeps the raw structure.
pub(super) fn measures(comparison: &PreprocessingComparison) -> Result<Chart> {
    let mut datasets: Vec<&str> = Vec::new();
    for row in &comparison.measures {
        if !datasets.contains(&row.dataset.as_str()) {
            datasets.push(&row.dataset);
        }
    }
    let panels = datasets.iter().map(|dataset| {
        let rows = comparison.measures.iter();
        let rows: Vec<_> = rows.filter(|row| row.dataset == *dataset).collect();
        let cells = rows
            .iter()
            .map(|row| vec![row.cka, row.trustworthiness, 1.0 - row.procrustes]);
        let columns = ["CKA", "trustworthiness", "1 - Procrustes"];
        let names = rows.iter().map(|row| row.preprocessing.clone()).collect();
        let columns = columns.map(String::from).to_vec();
        grid(
            dataset,
            columns,
            names,
            cells.collect(),
            "kept structure",
            (0.0, 1.0),
        )
    });
    let panels: Vec<Panel> = panels.collect();
    let columns = panels.len().clamp(1, 2);
    Ok(figure(
        "structure that each preprocessing keeps".into(),
        columns,
        panels,
    ))
}

pub(super) fn distances(comparison: &PreprocessingComparison) -> Result<Chart> {
    let all = &comparison.distances;
    if all.is_empty() {
        return Err("`dataset_distances` needs two datasets".into());
    }
    let (mut pairs, mut views): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for row in all {
        let (pair, view) = (row.datasets.join(" - "), view(&row.preprocessing));
        if !pairs.contains(&pair) {
            pairs.push(pair);
        }
        if !views.contains(&view) {
            views.push(view);
        }
    }
    let panel = |title: &str, value: fn(&DatasetDistances) -> f64| {
        let cell = |name: &String, pair: &String| {
            let mut rows = all.iter();
            let row = rows
                .find(|row| view(&row.preprocessing) == *name && row.datasets.join(" - ") == *pair);
            row.map_or(f64::NAN, value)
        };
        let cells = views
            .iter()
            .map(|name| pairs.iter().map(|pair| cell(name, pair)).collect());
        let (low, high) = range(all.iter().map(value)).unwrap_or((0.0, 1.0));
        // The smallest distance has the last colour of the palette.
        let cells = cells.collect();
        grid(
            title,
            pairs.clone(),
            views.clone(),
            cells,
            "distance",
            (high, low),
        )
    };
    let panels = vec![
        panel("distance between the centres", |row| row.centroid),
        panel("difference of the spreads", |row| row.spread),
    ];
    Ok(figure("distances between datasets".into(), 2, panels))
}

fn grid(
    title: &str,
    columns: Vec<String>,
    rows: Vec<String>,
    cells: Vec<Vec<f64>>,
    label: &str,
    (low, high): (f64, f64),
) -> Panel {
    let values = cells.iter().flatten();
    let values = values
        .map(|value| value.is_finite().then_some(*value))
        .collect();
    let text = |value: &f64| match value.is_finite() {
        true => format!("{value:.3}"),
        false => String::new(),
    };
    let texts = cells.iter().map(|row| row.iter().map(text).collect());
    Panel {
        title: title.into(),
        x: axis("", Some(columns)),
        y: Axis {
            reversed: true,
            ..axis("", Some(rows))
        },
        color_scale: Some(ColorScale {
            label: label.into(),
            palette: Palette::RedYellowGreen,
            low,
            high,
        }),
        series: vec![Series {
            marks: Marks::Cells {
                texts: texts.collect(),
            },
            color: Color::Values(values),
            names: Vec::new(),
        }],
    }
}
