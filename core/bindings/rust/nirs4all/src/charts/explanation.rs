//! Figures of an explanation, in the order of the input columns except for the spectral axis.
use std::ops::Range;

use super::*;

const FIGURES: [&str; 5] = ["spectral", "summary", "waterfall", "force", "beeswarm"];
const LAYOUT: [&str; 4] = ["bin_size", "bin_stride", "bin_aggregation", "max_display"];

/// In explain, a shared stride or reduction only applies to figures that allow overlapping bins.
/// A setting addressed to a waterfall, including one in a direct chart request, is explicit.
pub(super) fn layout(name: &str, options: &mut Value, shared: bool) {
    let Some(fields) = options.as_object_mut() else {
        return;
    };
    for key in LAYOUT {
        let Some(value) = fields.get_mut(key) else {
            continue;
        };
        if let Some(map) = value.as_object_mut() {
            if let Some(one) = map.remove(name) {
                *value = one;
                continue;
            }
        } else if !shared || name != "waterfall" || !matches!(key, "bin_stride" | "bin_aggregation")
        {
            continue;
        }
        fields.remove(key);
    }
}

fn check_profile(name: &str, method: &str) -> Result<()> {
    if name != "spectral" && matches!(method, "vip" | "selectivity_ratio" | "coefficients") {
        return Err(format!("`{method}` gives one profile for the model. `{name}` needs values per sample. Use `spectral` or explain with `auto`."));
    }
    Ok(())
}

pub(crate) fn additive(method: &str) -> bool {
    !matches!(method, "lime" | "occlusion")
}

pub(super) fn check(name: &str, additive: bool) -> Result<()> {
    if !additive && matches!(name, "waterfall" | "force") {
        return Err("These values do not add up to the prediction, so they have no `waterfall` and no `force` figure.".into());
    }
    Ok(())
}

/// Resolve the requested figures before the model is opened, including those a host draws.
pub fn explanation_figures(
    engine: &str,
    method: &str,
    names: &[String],
    options: &mut Value,
) -> Result<BTreeMap<String, Value>> {
    if let Some(name) = names.iter().find(|name| !FIGURES.contains(&name.as_str())) {
        return Err(format!(
            "There is no figure `{name}`; the figures are {}.",
            FIGURES.join(", ")
        ));
    }
    if !matches!(engine, "n4m" | "shap" | "lime") {
        return Err(format!(
            "There is no engine `{engine}` to explain; use `n4m`, `shap` or `lime`."
        ));
    }
    let additive = additive(if engine == "lime" { engine } else { method });
    let fields = options
        .as_object_mut()
        .ok_or("explanation options are an object")?;
    let settings = LAYOUT
        .into_iter()
        .filter_map(|key| fields.remove(key).map(|value| (key.to_owned(), value)));
    let settings = Value::Object(settings.collect());
    let mut figures = BTreeMap::new();
    for name in names {
        check_profile(name, method)?;
        check(name, additive)?;
        let mut own = settings.clone();
        layout(name, &mut own, true);
        if !matches!(name.as_str(), "force" | "summary") {
            let read =
                ChartOptions::deserialize(&own).map_err(|error| format!("`{name}`: {error}"))?;
            check_bins(name, &read)?;
        }
        figures.insert(name.clone(), own);
    }
    Ok(figures)
}

pub(super) fn check_bins(name: &str, options: &ChartOptions) -> Result<()> {
    let aggregation = options.bin_aggregation.as_deref().unwrap_or("sum");
    if name == "waterfall"
        && (options
            .bin_stride
            .is_some_and(|s| s != options.bin_size.unwrap_or(20.0))
            || aggregation != "sum")
    {
        return Err("The bins of a waterfall are disjoint and summed. Give bin_stride equal to bin_size and use bin_aggregation 'sum'.".into());
    }
    if !matches!(aggregation, "sum" | "mean" | "sum_abs" | "mean_abs") {
        return Err(format!(
            "bin_aggregation is '{aggregation}'. Use one of sum, mean, sum_abs, mean_abs"
        ));
    }
    Ok(())
}

struct Bins {
    parts: Vec<Range<usize>>,
    aggregation: String,
    layout: String,
}

impl Bins {
    fn new(options: &ChartOptions, count: usize, columns: usize, waterfall: bool) -> Self {
        let groups = |n: f64| {
            (n * count as f64 / columns as f64)
                .round_ties_even()
                .max(1.0) as usize
        };
        let width = options.bin_size.unwrap_or(20.0);
        let size = groups(width).min(count);
        let aggregation = options.bin_aggregation.as_deref().unwrap_or("sum");
        let stride = if waterfall {
            size
        } else {
            groups(options.bin_stride.unwrap_or(10.0))
        };
        let mut parts = Vec::new();
        for start in (0..count).step_by(stride) {
            let end = (start + size).min(count);
            parts.push(start..end);
            if end == count {
                break;
            }
        }
        Self {
            parts,
            aggregation: aggregation.into(),
            layout: format!("bins of {size}, one every {stride}, {aggregation}"),
        }
    }

    fn reduce(&self, values: &[f64]) -> Result<f64> {
        let absolute;
        let values = if self.aggregation.ends_with("_abs") {
            absolute = values.iter().map(|v| v.abs()).collect::<Vec<_>>();
            &absolute[..]
        } else {
            values
        };
        if self.aggregation.starts_with("mean") {
            mean(values)
        } else {
            Ok(values.iter().sum())
        }
    }
}

fn mean(values: &[f64]) -> Result<f64> {
    if values.len() == 1 {
        return Ok(values[0]);
    }
    Ok(numbers::summary(values)?
        .ok_or("empty explanation group")?
        .mean)
}

pub(crate) fn chart(name: &str, record: &Value, options: &ChartOptions) -> Result<Chart> {
    let groups = items(&record["groups"]);
    let columns = items(&record["feature_names"]).len();
    if groups.is_empty() || columns == 0 {
        return Err(format!("`{name}` needs the result of explain"));
    }
    if record["scope"] == "global" {
        check_profile(name, record["kind"].as_str().unwrap_or_default())?;
        return profile(record);
    }
    let waterfall = name == "waterfall";
    let bins = Bins::new(options, groups.len(), columns, waterfall);
    let input = record
        .get("group_values")
        .or_else(|| record.get("input_rows"))
        .ok_or("Explain with include_rows=true to draw the measured values")?;
    let data: Vec<Vec<Option<f64>>> =
        Deserialize::deserialize(input).map_err(|e| format!("input rows: {e}"))?;
    if data.is_empty() || data.iter().any(|row| row.len() != groups.len()) {
        return Err(
            "The figures draw one row of data for each sample, with one value per group".into(),
        );
    }
    if name == "spectral" {
        return spectral(record, &bins, &data);
    }
    let output = record["output"]["index"]
        .as_u64()
        .ok_or("missing output index")? as usize;
    let rows = items(&record["attributions"]);
    if rows.len() != data.len() {
        return Err("expected one attribution row per sample".into());
    }
    let mut regions = Vec::new();
    for part in &bins.parts {
        let first = groups[part.start]["label"]
            .as_str()
            .ok_or("missing group label")?;
        let last = groups[part.end - 1]["label"]
            .as_str()
            .ok_or("missing group label")?;
        let label = if part.len() == 1 {
            first.to_owned()
        } else {
            format!("{first}–{last}")
        };
        let mut values = Vec::new();
        let mut measured = Vec::new();
        for (row, inputs) in rows.iter().zip(&data) {
            let contributions = part
                .clone()
                .map(|i| row[i][output].as_f64().ok_or("missing contribution"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            values.push(bins.reduce(&contributions)?);
            let known = inputs[part.clone()]
                .iter()
                .copied()
                .collect::<Option<Vec<_>>>();
            measured.push(known.map(|v| mean(&v)).transpose()?);
            if waterfall {
                break;
            }
        }
        let importance = mean(&values.iter().map(|x| x.abs()).collect::<Vec<_>>())?;
        regions.push(Region {
            label,
            values,
            measured,
            importance,
        });
    }
    regions.sort_by(|a, b| b.importance.total_cmp(&a.importance));
    let limit = options.max_display.unwrap_or(20).max(1);
    if regions.len() > limit {
        let rest = regions.split_off(limit - 1);
        let mut values = vec![0.; rest[0].values.len()];
        for region in &rest {
            for (sum, value) in values.iter_mut().zip(&region.values) {
                *sum += value;
            }
        }
        regions.push(Region {
            label: format!("{} other regions", rest.len()),
            measured: vec![None; values.len()],
            values,
            importance: 0.,
        });
    }
    if waterfall {
        let base = &record["summary"]["base_value"];
        let base = base
            .as_f64()
            .or_else(|| base[0].as_f64())
            .ok_or("missing base value")?;
        Ok(changes(regions, base, &bins.layout))
    } else {
        swarm(regions, &bins.layout)
    }
}

fn axis_label(record: &Value) -> Result<&'static str> {
    match record["axis"]["kind"].as_str() {
        Some("wavelength") => Ok("Wavelength (nm)"),
        Some("wavenumber") => Ok("Wavenumber (cm-1)"),
        Some("feature_index") => Ok("Feature index"),
        Some("model_feature") => Ok("Model feature"),
        _ => Err("missing explanation axis".into()),
    }
}

fn center(group: &Value) -> Result<f64> {
    let position = |key: &str| group[key].as_f64().ok_or("missing group position");
    Ok((position("axis_start")? + position("axis_end")?) / 2.)
}

/// Draw the signed profile itself. Infinite ratios leave a gap.
fn profile(record: &Value) -> Result<Chart> {
    let title = match record["kind"].as_str() {
        Some("vip") => "VIP",
        Some("selectivity_ratio") => "Selectivity ratio",
        _ if record["settings"]["standardized"] == true => "Standardized coefficient",
        _ => "Coefficient",
    };
    let title = if record["group_aggregation"] == "mean_abs" {
        format!("Mean absolute {title}")
    } else {
        title.into()
    };
    let mut points = Vec::new();
    for (i, group) in items(&record["groups"]).iter().enumerate() {
        points.push((center(group)?, record["values"][i].as_f64()));
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (x, y) = points.into_iter().unzip();
    let panel = Panel {
        title: record["model_name"].as_str().unwrap_or_default().into(),
        x: axis(axis_label(record)?, None),
        y: axis(&title, None),
        color_scale: None,
        series: vec![series(
            Marks::Lines {
                x,
                y: vec![y],
                dashed: false,
                opacity: None,
            },
            &title,
            vec![],
        )],
    };
    Ok(figure(String::new(), 1, vec![panel]))
}

fn spectral(record: &Value, bins: &Bins, data: &[Vec<Option<f64>>]) -> Result<Chart> {
    let label = axis_label(record)?;
    let mut ordered = Vec::new();
    for (i, group) in items(&record["groups"]).iter().enumerate() {
        let importance = record["summary"]["mean_abs"][i]
            .as_f64()
            .ok_or("missing mean absolute contribution")?;
        let column = data.iter().map(|row| row[i]).collect::<Option<Vec<_>>>();
        ordered.push((
            center(group)?,
            importance,
            column.map(|v| mean(&v)).transpose()?,
        ));
    }
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x = ordered.iter().map(|v| v.0).collect::<Vec<_>>();
    let importance = ordered.iter().map(|v| v.1).collect::<Vec<_>>();
    let spectrum = ordered.iter().map(|v| v.2).collect();
    let mut centers = Vec::new();
    let mut height = Vec::new();
    for part in &bins.parts {
        centers.push(mean(&x[part.clone()])?);
        height.push(bins.reduce(&importance[part.clone()])?);
    }
    let largest = height.iter().copied().fold(0., f64::max);
    let shares = height
        .iter()
        .map(|h| if largest > 0. { h / largest } else { 0. })
        .collect::<Vec<_>>();
    let mut bounds = Vec::new();
    let mut colors = Vec::new();
    for (part, &share) in bins.parts.iter().zip(&shares) {
        if share > 0.2 {
            bounds.push([x[part.start], x[part.end - 1]]);
            colors.push(Some(share));
        }
    }
    let scale = Some(ColorScale {
        label: "Importance, 1 for the largest".into(),
        palette: Palette::Viridis,
        low: 0.,
        high: 1.,
    });
    let top = Panel {
        title: "Mean spectrum and its important regions".into(),
        x: axis(label, None),
        y: axis("Mean spectrum", None),
        color_scale: scale.clone(),
        series: vec![
            series(
                Marks::Lines {
                    x,
                    y: vec![spectrum],
                    dashed: false,
                    opacity: None,
                },
                "Mean spectrum",
                vec![],
            ),
            Series {
                marks: Marks::Spans { bounds },
                color: Color::Values(colors),
                names: vec![],
            },
        ],
    };
    let width = 0.9 * centers.get(1).map_or(10., |second| second - centers[0]);
    let bottom = Panel {
        title: format!("Importance of each region ({})", bins.layout),
        x: axis(label, None),
        y: axis("Mean absolute SHAP value", None),
        color_scale: scale,
        series: vec![Series {
            marks: Marks::Bars {
                x: centers,
                width,
                base: vec![0.; height.len()],
                height,
            },
            color: Color::Values(shares.into_iter().map(Some).collect()),
            names: vec![],
        }],
    };
    Ok(figure(String::new(), 1, vec![top, bottom]))
}

struct Region {
    label: String,
    values: Vec<f64>,
    measured: Vec<Option<f64>>,
    importance: f64,
}

fn changes(regions: Vec<Region>, start: f64, layout: &str) -> Chart {
    let mut at = start;
    let mut labels = Vec::new();
    let mut base = Vec::new();
    let mut height = Vec::new();
    let mut colors = Vec::new();
    for region in regions.into_iter().rev() {
        let change = region.values[0];
        base.push(at);
        height.push(change);
        at += change;
        colors.push(if change < 0. {
            "decrease".into()
        } else {
            "increase".into()
        });
        labels.push(match region.measured[0] {
            Some(x) => format!("{x:.3} = {}", region.label),
            None => region.label,
        });
    }
    let panel = Panel {
        title: format!("From the base value to the prediction of the first sample ({layout})"),
        x: axis(&format!("Base {start:.6} → prediction {at:.6}"), None),
        y: axis("", Some(labels)),
        color_scale: None,
        series: vec![Series {
            marks: Marks::Waterfall { base, height },
            color: Color::Categories(colors),
            names: vec![],
        }],
    };
    figure(String::new(), 1, vec![panel])
}

fn swarm(regions: Vec<Region>, layout: &str) -> Result<Chart> {
    let mut labels = Vec::new();
    let (mut x, mut y, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for (at, region) in regions.into_iter().rev().enumerate() {
        labels.push(region.label);
        let measured = region
            .measured
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let scale = if measured.is_empty() {
            None
        } else {
            let ends = numbers::quantiles(&measured, &[0.05, 0.95])?;
            Some((ends[0], ends[1]))
        };
        let (low, high) = range(region.values.iter().copied()).unwrap();
        // Stack nearby points above and below the centre of their row.
        let mut counts = [0usize; 101];
        let mut offsets = Vec::new();
        for (&value, measured) in region.values.iter().zip(region.measured) {
            let bucket = ((value - low) / (high - low) * 100.).round() as usize;
            let n = counts[bucket];
            counts[bucket] += 1;
            offsets.push(if n.is_multiple_of(2) {
                -(n as f64) / 2.
            } else {
                n.div_ceil(2) as f64
            });
            x.push(value);
            colors.push(measured.zip(scale).map(|(v, (lo, hi))| {
                if lo == hi {
                    0.5
                } else {
                    ((v - lo) / (hi - lo)).clamp(0., 1.)
                }
            }));
        }
        let steps = counts.into_iter().max().unwrap().div_ceil(2);
        y.extend(
            offsets
                .iter()
                .map(|offset| at as f64 + 0.36 * offset / steps as f64),
        );
    }
    let panel = Panel {
        title: format!("SHAP values of the regions ({layout})"),
        x: axis("SHAP value", None),
        y: axis("", Some(labels)),
        color_scale: Some(ColorScale {
            label: "Feature value".into(),
            palette: Palette::Viridis,
            low: 0.,
            high: 1.,
        }),
        series: vec![Series {
            marks: Marks::Points {
                x,
                y,
                crossed: false,
            },
            color: Color::Values(colors),
            names: vec![],
        }],
    };
    Ok(figure(String::new(), 1, vec![panel]))
}

#[test]
fn the_twentieth_waterfall_bar_keeps_the_other_contributions() {
    use serde_json::json;
    let labels = (1..=22)
        .map(|i| json!({"label": i.to_string()}))
        .collect::<Vec<_>>();
    let record = json!({
        "feature_names": labels, "groups": labels, "output":{"index":0},
        "summary":{"base_value":-5.0}, "input_rows":[vec![0;22]],
        "attributions":[(1..=22).map(|i| vec![i]).collect::<Vec<_>>()]
    });
    let options = ChartOptions {
        bin_size: Some(1.),
        ..Default::default()
    };
    let chart = chart("waterfall", &record, &options).unwrap();
    let Marks::Waterfall { base, height } = &chart.panels[0].series[0].marks else {
        panic!("changes")
    };
    assert_eq!(height.len(), 20);
    assert_eq!((base[0], height[0]), (-5., 6.));
    assert_eq!(base[19] + height[19], 248.);
}
