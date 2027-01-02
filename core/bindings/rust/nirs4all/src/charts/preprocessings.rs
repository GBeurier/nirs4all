//! What preprocessings change in the geometry of some datasets, and how far they leave the
//! datasets from each other. Methods computes every measure.
use n4m::roles::{run_procedure, FitInputs, MethodResult, Params};
use n4m::{Context, MatrixRef};

use super::numbers::{principal_places, principal_scores};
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
    /// Rank by the mean reduction of this distance.
    #[serde(default)]
    pub metric: Improvement,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Improvement {
    #[default]
    CentroidImprovement,
    SpreadImprovement,
}

/// The answer of [`compare_preprocessings`]. The charts `preprocessing_planes`,
/// `preprocessing_measures` and `dataset_distances` read it as their `result`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingComparison {
    pub measures: Vec<PreprocessingMeasures>,
    pub distances: Vec<DatasetDistances>,
    pub planes: Vec<PreprocessingPlane>,
    pub pairs: Vec<PreprocessingPair>,
    pub summary: Vec<PreprocessingSummary>,
}

/// Distances side by side. An improvement is the fraction removed, absent for a zero raw distance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingPair {
    pub dataset_1: String,
    pub dataset_2: String,
    pub preprocessing: String,
    pub centroid_dist_raw: f64,
    pub centroid_dist_pp: f64,
    pub spread_dist_raw: f64,
    pub spread_dist_pp: f64,
    pub subspace_angle_raw: f64,
    pub subspace_angle_pp: f64,
    pub centroid_improvement: Option<f64>,
    pub spread_improvement: Option<f64>,
}

/// Means over the pairs with a value, and sample deviations for two or more values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingSummary {
    pub preprocessing: String,
    pub centroid_improv_mean: Option<f64>,
    pub centroid_improv_std: Option<f64>,
    pub spread_improv_mean: Option<f64>,
    pub spread_improv_std: Option<f64>,
    pub centroid_dist_pp: f64,
    pub spread_dist_pp: f64,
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
    /// Linear centred kernel alignment of the kept components: 1 when the distances between samples
    /// keep their ratios there.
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
            let (before, after) = (width(raw)?, width(rows)?);
            let components = sets.components.min(raw.len()).min(before).min(after);
            let spectra = transfer(raw, rows, sets, components, false)?;
            // The three measures of the shape read the kept components alone.
            let kept = |rows| principal_scores(rows, components);
            let shape = transfer(&kept(raw)?, &kept(rows)?, sets, components, true)?;
            let same_width = before == after;
            measures.push(PreprocessingMeasures {
                dataset: dataset.clone(),
                preprocessing: preprocessing.clone(),
                components,
                explained_raw: scalar(&spectra, "evr_source")?,
                explained_preprocessed: scalar(&spectra, "evr_target")?,
                cka: scalar(&shape, "cka_similarity")?,
                procrustes: scalar(&shape, "procrustes_disparity")?,
                trustworthiness: scalar(&shape, "trustworthiness")?,
                grassmann: same_width
                    .then(|| scalar(&spectra, "grassmann_distance"))
                    .transpose()?,
            });
        }
    }
    // The spread is drawn from both datasets in turn, so a pair keeps the order of the raw spectra.
    let place = |name: &String| sets.raw.iter().position(|(raw, _)| raw == name);
    let ordered = sets.preprocessed.iter().map(|(name, all)| {
        let mut all = all.iter().collect::<Vec<_>>();
        all.sort_by_key(|(dataset, _)| place(dataset));
        (Some(name), all)
    });
    let views = std::iter::once((None, sets.raw.iter().collect())).chain(ordered);
    let mut raw = BTreeMap::<_, usize>::new();
    let mut pairs = Vec::new();
    let mut summary = Vec::new();
    for (preprocessing, datasets) in views {
        let mut all: Vec<f64> = Vec::new();
        for (dataset, rows) in &datasets {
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
        let start = pairs.len();
        for (at, (dataset, rows)) in datasets.iter().enumerate() {
            for (other, others) in &datasets[at + 1..] {
                let found = transfer(rows, others, sets, sets.components, false)?;
                let row = DatasetDistances {
                    datasets: [dataset.clone(), other.clone()],
                    preprocessing: preprocessing.cloned(),
                    centroid: scalar(&found, "centroid_distance")?,
                    spread: scalar(&found, "spread_distance")?,
                    grassmann: scalar(&found, "grassmann_distance")?,
                };
                let key = [dataset, other];
                if let Some(name) = preprocessing {
                    let index = raw
                        .get(&key)
                        .ok_or_else(|| format!("`{name}` lists dataset `{dataset}` twice"))?;
                    let before: &DatasetDistances = &distances[*index];
                    let improvement = |a: f64, b: f64| (a != 0.).then(|| 1. - b / a);
                    pairs.push(PreprocessingPair {
                        dataset_1: before.datasets[0].clone(),
                        dataset_2: before.datasets[1].clone(),
                        preprocessing: name.clone(),
                        centroid_dist_raw: before.centroid,
                        centroid_dist_pp: row.centroid,
                        spread_dist_raw: before.spread,
                        spread_dist_pp: row.spread,
                        subspace_angle_raw: before.grassmann,
                        subspace_angle_pp: row.grassmann,
                        centroid_improvement: improvement(before.centroid, row.centroid),
                        spread_improvement: improvement(before.spread, row.spread),
                    });
                } else {
                    raw.insert(key, distances.len());
                }
                distances.push(row);
            }
        }
        if start < pairs.len() {
            summary.push(summarize(&pairs[start..])?);
        }
        let count = datasets.iter().map(|(_, rows)| rows.len()).sum();
        let (points, explained) = principal_places(&all, count, 2)?;
        let mut points = points.into_iter().map(|place| [place[0], place[1]]);
        let own = |(name, rows): &(String, Rows)| {
            (name.clone(), points.by_ref().take(rows.len()).collect())
        };
        planes.push(PreprocessingPlane {
            preprocessing: preprocessing.cloned(),
            explained: [explained[0], explained[1]],
            datasets: datasets.into_iter().map(own).collect(),
        });
    }
    let score = |row: &PreprocessingSummary| match sets.metric {
        Improvement::CentroidImprovement => row.centroid_improv_mean,
        Improvement::SpreadImprovement => row.spread_improv_mean,
    };
    summary.sort_by(|a, b| {
        score(b)
            .partial_cmp(&score(a))
            .unwrap()
            .then_with(|| a.preprocessing.cmp(&b.preprocessing))
    });
    Ok(PreprocessingComparison {
        measures,
        distances,
        planes,
        pairs,
        summary,
    })
}

fn summarize(pairs: &[PreprocessingPair]) -> Result<PreprocessingSummary> {
    let improvements = |value: fn(&PreprocessingPair) -> Option<f64>| {
        let values = pairs.iter().filter_map(value).collect::<Vec<_>>();
        numbers::summary(&values).map(|stats| match stats {
            Some(s) => (Some(s.mean), (s.count > 1).then_some(s.deviation)),
            None => (None, None),
        })
    };
    let (centroid_improv_mean, centroid_improv_std) = improvements(|p| p.centroid_improvement)?;
    let (spread_improv_mean, spread_improv_std) = improvements(|p| p.spread_improvement)?;
    let mean = |value: fn(&PreprocessingPair) -> f64| {
        numbers::mean(&pairs.iter().map(value).collect::<Vec<_>>())
    };
    Ok(PreprocessingSummary {
        preprocessing: pairs[0].preprocessing.clone(),
        centroid_improv_mean,
        centroid_improv_std,
        spread_improv_mean,
        spread_improv_std,
        centroid_dist_pp: mean(|p| p.centroid_dist_pp)?,
        spread_dist_pp: mean(|p| p.spread_dist_pp)?,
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
fn transfer(
    a: &Rows,
    b: &Rows,
    sets: &PreprocessingSets,
    components: usize,
    paired: bool,
) -> Result<MethodResult> {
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
        params.set_int("n_components", components as i64)?;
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
            let marks = Marks::Points {
                x,
                y,
                crossed: false,
            };
            series(marks, name, names.collect())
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

#[test]
fn preprocessing_improvements_rank_the_pairs() {
    use serde_json::json;
    let library = std::env::var_os("N4M_LIBRARY_PATH").unwrap();
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(std::path::Path::new(&library))
            .unwrap();
    // Two rectangles shifted by four. Half their points coincide, the others are four apart.
    let a = json!([[-2, -1], [2, -1], [-2, 1], [2, 1]]);
    let b = json!([[2, -1], [6, -1], [2, 1], [6, 1]]);
    let half = json!([[0, -1], [4, -1], [0, 1], [4, 1]]);
    let sets = json!({
        "raw": [["A", a], ["B", b]], "components": 2, "neighbors": 1,
        "preprocessed": [
            ["same", [["A", a], ["B", b]]],
            ["aligned", [["A", a], ["B", a]]],
            ["half", [["B", half], ["A", a]]]
        ]
    });
    let answer = json!(compare_preprocessings(&serde_json::from_value(sets).unwrap()).unwrap());
    let pairs = answer["pairs"].as_array().unwrap();
    for (row, distance) in pairs.iter().zip([4., 0., 2.]) {
        assert_eq!(row["centroid_dist_raw"], 4.);
        assert_eq!(row["centroid_dist_pp"], distance);
        assert_eq!(row["centroid_improvement"], 1. - distance / 4.);
        assert_eq!(row["spread_dist_raw"], 2.);
        assert_eq!(
            row["spread_improvement"],
            if distance == 0. { 1. } else { 0. }
        );
    }
    let summary = answer["summary"].as_array().unwrap();
    assert_eq!(summary.len(), 3);
    for ((row, name), mean) in summary
        .iter()
        .zip(["aligned", "half", "same"])
        .zip([1., 0.5, 0.])
    {
        assert_eq!(row["preprocessing"], name);
        assert_eq!(row["centroid_improv_mean"], mean);
        assert_eq!(row.get("centroid_improv_std"), Some(&Value::Null));
        assert_eq!(row.get("spread_improv_std"), Some(&Value::Null));
    }

    // With equal centres but different scales, only the spread ranks the three views.
    let large = json!([[-4, -2], [4, -2], [-4, 2], [4, 2]]);
    let centered = json!({
        "raw": [["A", a], ["B", large]], "components": 2, "neighbors": 1,
        "metric": "spread_improvement",
        "preprocessed": [
            ["same", [["A", a], ["B", large]]],
            ["aligned", [["A", a], ["B", a]]],
            ["half", [["A", a], ["B", half]]]
        ]
    });
    let found = compare_preprocessings(&serde_json::from_value(centered).unwrap()).unwrap();
    assert!(found.pairs.iter().all(|p| p.centroid_improvement.is_none()));
    assert!(found
        .summary
        .iter()
        .all(|p| p.centroid_improv_mean.is_none()));
    assert_eq!(found.summary[0].spread_improv_mean, Some(1.));
    assert_eq!(found.summary[2].spread_improv_mean, Some(0.));

    // C starts at A and ends halfway to B. A-C is undefined, A-B and B-C improve by 0 and 1/2.
    let three = json!({
        "raw": [["A", a], ["B", b], ["C", a]], "components": 2, "neighbors": 1,
        "preprocessed": [["move", [["A", a], ["B", b], ["C", half]]]]
    });
    let found = compare_preprocessings(&serde_json::from_value(three).unwrap()).unwrap();
    let row = &found.summary[0];
    assert_eq!(row.centroid_improv_mean, Some(0.25));
    assert!((row.centroid_improv_std.unwrap() - 0.125_f64.sqrt()).abs() < 1e-12);
    assert!((row.centroid_dist_pp - 8. / 3.).abs() < 1e-12);
}
