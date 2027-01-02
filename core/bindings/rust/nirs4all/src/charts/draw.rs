//! The default drawing of a chart, with kuva. No other file knows kuva.
use std::sync::Arc;

use kuva::backend::svg::SvgBackend;
use kuva::plot::legend::{LegendEntry, LegendShape};
use kuva::plot::{ColorMap, Heatmap};
use kuva::render::color::Color as Ink;
use kuva::render::layout::{ComputedLayout, Layout, TickFormat};
use kuva::render::plots::Plot;
use kuva::render::render::{render_multiple, PathData, Primitive, Scene, TextAnchor};

use super::*;

/// Draw a description as SVG. The same description always gives the same text.
pub fn draw_svg(chart: &Chart) -> Result<String> {
    Ok(SvgBackend::new().render_scene(&scene(chart)?))
}

/// Draw a description as PNG, two pixels for each unit of the SVG.
#[cfg(not(target_arch = "wasm32"))]
pub fn draw_png(chart: &Chart) -> Result<Vec<u8>> {
    let png = kuva::PngBackend::new().with_scale(2.0);
    png.render_scene(&scene(chart)?)
}

fn scene(chart: &Chart) -> Result<Scene> {
    if chart.schema != CHART_SCHEMA || chart.panels.is_empty() || chart.columns == 0 {
        return Err(format!("expected a {CHART_SCHEMA} chart with panels"));
    }
    let boxes = chart.panels[0]
        .series
        .iter()
        .find_map(|series| match &series.marks {
            Marks::Boxes { x, y, .. } => Some((x, y)),
            _ => None,
        });
    let size = match (chart.panels.len(), boxes) {
        (_, Some((x, y))) => {
            let length = |values: &[f64]| {
                let ends = range(values.iter().copied()).unwrap_or_default();
                ends.1 - ends.0 + 1.0
            };
            let width = length(x) * BOX.0 + 40.0;
            (width.max(820.0), length(y) * BOX.1 + 60.0)
        }
        (_, None) if chart.chart == "spectral" => (920.0, 400.0),
        (1, None) => (820.0, 480.0),
        _ => (520.0, 380.0),
    };
    let (columns, top) = (chart.columns, 34.0);
    let rows = chart.panels.len().div_ceil(columns);
    let mut whole = Scene::new(size.0 * columns as f64, top + size.1 * rows as f64);
    whole.background_color = Some("white".into());
    whole.add(text(whole.width / 2.0, 24.0, &chart.title, 18, "#111111"));
    for (at, panel) in chart.panels.iter().enumerate() {
        let x = size.0 * (at % columns) as f64;
        let y = top + size.1 * (at / columns) as f64;
        whole.add(Primitive::GroupStart {
            transform: Some(format!("translate({x},{y})")),
            title: None,
            extra_attrs: None,
        });
        whole.elements.extend(match boxes {
            Some(_) => draw_boxes(panel, &chart.legend, size),
            None => draw_panel(panel, chart, size),
        });
        whole.add(Primitive::GroupEnd);
    }
    Ok(whole)
}

/// The width and the height of a box.
const BOX: (f64, f64) = (250.0, 58.0);

/// Boxes in lines from the top, their links, and the legend under them.
fn draw_boxes(panel: &Panel, legend: &[(String, String)], size: (f64, f64)) -> Vec<Primitive> {
    let mut elements = Vec::new();
    for series in &panel.series {
        let Marks::Boxes { x, y, texts, links } = &series.marks else {
            continue;
        };
        let centre = |at: usize| (size.0 / 2.0 + x[at] * BOX.0, 10.0 + (y[at] + 0.5) * BOX.1);
        for [from, to] in links {
            let ((x1, y1), (x2, y2)) = (centre(*from), centre(*to));
            elements.push(Primitive::Line {
                x1,
                y1: y1 + BOX.1 / 2.0,
                x2,
                y2: y2 - BOX.1 / 2.0,
                stroke: "#6b7280".into(),
                stroke_width: 1.5,
                stroke_dasharray: None,
            });
        }
        for (at, lines) in texts.iter().enumerate() {
            let (x, y) = centre(at);
            let kind = match &series.color {
                Color::Categories(kinds) => kinds.get(at),
                _ => None,
            };
            let known = legend.iter().find(|known| Some(&known.0) == kind);
            elements.push(Primitive::Rect {
                x: x - BOX.0 / 2.0,
                y: y - BOX.1 / 2.0,
                width: BOX.0,
                height: BOX.1,
                fill: known.map_or("#e5e7eb", |known| known.1.as_str()).into(),
                stroke: Some("#374151".into()),
                stroke_width: Some(1.0),
                opacity: None,
            });
            let first = y + 4.0 - 8.0 * (lines.len() as f64 - 1.0);
            for (line, content) in lines.iter().enumerate() {
                // A letter has about 7 units.
                let content = match content.char_indices().nth(36) {
                    Some((end, _)) => format!("{}...", &content[..end]),
                    None => content.clone(),
                };
                let size = if line == 0 { 13 } else { 11 };
                elements.push(text(
                    x,
                    first + 16.0 * line as f64,
                    &content,
                    size,
                    "#111111",
                ));
            }
        }
    }
    let width = 110.0;
    let first = (size.0 - width * (legend.len() as f64 - 1.0)) / 2.0;
    for (at, (name, color)) in legend.iter().enumerate() {
        let (x, y) = (first + width * at as f64, size.1 - 14.0);
        elements.push(Primitive::Rect {
            x: x - 52.0,
            y: y - 10.0,
            width: 12.0,
            height: 12.0,
            fill: color.as_str().into(),
            stroke: None,
            stroke_width: None,
            opacity: None,
        });
        elements.push(text(x, y, name, 11, "#111111"));
    }
    elements
}

fn text(x: f64, y: f64, content: &str, size: u32, color: &str) -> Primitive {
    Primitive::Text {
        x,
        y,
        content: content.into(),
        size,
        anchor: TextAnchor::Middle,
        rotate: None,
        bold: false,
        color: Some(color.into()),
    }
}

/// kuva counts categories from 1 and never reverses an axis.
fn place(axis: &Axis, value: f64) -> f64 {
    match (&axis.categories, axis.reversed) {
        (Some(names), true) => names.len() as f64 - value,
        (Some(_), false) => value + 1.0,
        (None, true) => -value,
        (None, false) => value,
    }
}

fn limits(axis: &Axis, values: Vec<f64>, pad: f64) -> (f64, f64) {
    if let Some(names) = &axis.categories {
        return (0.5, names.len() as f64 + 0.5);
    }
    let (low, high) = range(values).unwrap_or((0.0, 1.0));
    let pad = pad * if low == high { 1.0 } else { high - low };
    let [low, high] = axis.limits.unwrap_or([low - pad, high + pad]);
    range([place(axis, low), place(axis, high)]).unwrap()
}

/// Every coordinate of a series, to find the range of the axes.
fn extent(series: &Series) -> (Vec<f64>, Vec<f64>) {
    match &series.marks {
        Marks::Lines { x, y, .. } => (x.clone(), y.iter().flatten().flatten().copied().collect()),
        Marks::Points { x, y, .. } | Marks::Boxes { x, y, .. } => (x.clone(), y.clone()),
        Marks::Band { x, low, high } => {
            let ends = low.iter().chain(high).flatten().copied();
            (x.clone(), ends.collect())
        }
        Marks::Bars {
            x,
            width,
            base,
            height,
        } => {
            let ends = x.iter().flat_map(|x| [x - width / 2.0, x + width / 2.0]);
            let top = base.iter().zip(height).map(|(base, height)| base + height);
            (ends.collect(), base.iter().copied().chain(top).collect())
        }
        Marks::Spans { bounds } => (bounds.iter().flatten().copied().collect(), vec![]),
        Marks::Waterfall { base, height } => {
            let ends = base.iter().zip(height).flat_map(|(a, b)| [*a, a + b]);
            (ends.collect(), vec![])
        }
        Marks::Cells { .. } => Default::default(),
    }
}

fn paint(scale: &ColorScale, value: f64) -> String {
    let share = (value - scale.low) / (scale.high - scale.low);
    let share = if share.is_finite() { share } else { 0.5 };
    let map = match scale.palette {
        Palette::Viridis => ColorMap::Viridis,
        Palette::Blues => ColorMap::Blues,
        Palette::RedYellowGreen => ColorMap::RedYellowGreen,
    };
    map.map(share.clamp(0.0, 1.0))
}

fn draw_panel(panel: &Panel, chart: &Chart, size: (f64, f64)) -> Vec<Primitive> {
    let legend = &chart.legend;
    let spectral = chart.chart == "spectral";
    let (xs, ys): (Vec<_>, Vec<_>) = panel.series.iter().map(extent).unzip();
    let (xs, ys) = (
        limits(&panel.x, xs.concat(), 0.04),
        limits(&panel.y, ys.concat(), 0.04),
    );
    let label = |axis: &Axis| match &axis.unit {
        Some(unit) => format!("{} ({unit})", axis.label),
        None => axis.label.clone(),
    };
    let mut layout = Layout::new(xs, ys)
        .with_x_axis_min(xs.0)
        .with_x_axis_max(xs.1)
        .with_y_axis_min(ys.0)
        .with_y_axis_max(ys.1)
        .with_title(&panel.title)
        .with_title_size(13)
        .with_title_wrap((size.0 / 9.0) as usize)
        .with_x_label(label(&panel.x))
        .with_y_label(label(&panel.y))
        .with_width(size.0)
        .with_height(size.1);
    let ordered = |axis: &Axis| {
        let mut names = axis.categories.clone()?;
        if axis.reversed {
            names.reverse();
        }
        Some(names)
    };
    if let Some(names) = ordered(&panel.x) {
        let letters: usize = names.iter().map(|name| name.chars().count() + 2).sum();
        layout = layout.with_x_categories(names);
        if letters as f64 * 9.0 > size.0 {
            layout = layout.with_x_tick_rotate(-45.0);
        }
    } else if panel.x.reversed {
        let ticks = TickFormat::Custom(Arc::new(|value| format!("{}", -value)));
        layout = layout.with_x_tick_format(ticks);
    }
    if let Some(names) = ordered(&panel.y) {
        layout = layout.with_y_categories(names);
    }
    let mut entries: Vec<LegendEntry> = Vec::new();
    for (name, color) in legend {
        let used = |series: &&Series| matches!(&series.color, Color::Category(own) if own == name);
        if let Some(series) = panel.series.iter().find(used) {
            // A single line, such as a mean, shows its own name.
            let label = match &series.marks {
                Marks::Lines { dashed: true, .. } => series.names.first().unwrap_or(name),
                _ => name,
            };
            entries.push(LegendEntry {
                label: label.clone(),
                color: color.clone(),
                shape: LegendShape::Rect,
                dasharray: None,
            });
        }
    }
    layout.show_legend = !entries.is_empty() && !chart.hide_legend;
    layout = layout.with_legend_entries(entries);
    let ends = panel.color_scale.as_ref();
    let ends = ends.and_then(|scale| range([scale.low, scale.high]));
    let (low, high) = ends.unwrap_or_default();
    let high = if low == high { low + 1.0 } else { high };
    let mut bar = Heatmap::new().with_data(vec![vec![low, high]]);
    if let Some(scale) = panel.color_scale.clone() {
        let map = move |share: f64| paint(&scale, low + share * (high - low));
        bar = bar.with_color_map(ColorMap::Custom(Arc::new(map)));
        layout.show_colorbar = true;
    }
    let computed = ComputedLayout::from_layout(&layout);
    // The heatmap only gives the colour bar: what kuva draws inside the axes is left out.
    let mut inside = false;
    let mut elements = render_multiple(vec![Plot::Heatmap(bar)], layout).elements;
    elements.retain(|element| {
        let was_inside = inside;
        inside = match element {
            Primitive::ClipStart { .. } => true,
            Primitive::ClipEnd => false,
            _ => inside,
        };
        !inside && !was_inside
    });
    if let Some(scale) = &panel.color_scale {
        let mut x = computed.width - computed.colorbar_x_inset + 10.0;
        if spectral {
            x = x.min(computed.width - 3. * scale.label.len() as f64);
        }
        let y = computed.margin_top + 0.1 * computed.plot_height() - 8.0;
        elements.push(text(x, y, &scale.label, 12, "#111111"));
    }
    let x = |value: f64| computed.map_x(place(&panel.x, value));
    let y = |value: f64| computed.map_y(place(&panel.y, value));
    for series in &panel.series {
        let fill = |at: usize| match (&series.color, &panel.color_scale) {
            (Color::Values(values), Some(scale)) => {
                let value = values.get(at).copied().flatten();
                value.map_or("#e5e7eb".into(), |v| {
                    paint(scale, if spectral { 0.2 + 0.8 * v } else { v })
                })
            }
            (Color::Categories(names), _) => legend
                .iter()
                .find(|known| Some(&known.0) == names.get(at))
                .map_or("#6b7280".into(), |known| known.1.clone()),
            (Color::Category(name), _) => {
                let known = legend.iter().find(|known| known.0 == *name);
                known.map_or("#6b7280".into(), |known| known.1.clone())
            }
            _ => "#6b7280".into(),
        };
        if let (Marks::Spans { bounds }, Color::Values(shares)) = (&series.marks, &series.color) {
            for (at, ([left, right], share)) in bounds.iter().zip(shares).enumerate() {
                elements.push(Primitive::Rect {
                    x: x(*left),
                    y: computed.margin_top,
                    width: x(*right) - x(*left),
                    height: computed.plot_height(),
                    fill: fill(at).into(),
                    stroke: None,
                    stroke_width: None,
                    opacity: Some(0.15 + 0.55 * share.unwrap_or_default()),
                });
            }
        } else {
            draw_marks(&mut elements, series, &panel.x, &x, &y, &fill);
        }
    }
    elements
}

/// A line of kuva has no opacity: mix its colour with the white of the page.
fn faded(color: &str, opacity: f64) -> Ink {
    let mix = |part: u8| (f64::from(part) * opacity + 255.0 * (1.0 - opacity)).round() as u8;
    match Ink::from(color) {
        Ink::Rgb(r, g, b) => Ink::Rgb(mix(r), mix(g), mix(b)),
        other => other,
    }
}

fn draw_marks(
    elements: &mut Vec<Primitive>,
    series: &Series,
    x_axis: &Axis,
    x: &dyn Fn(f64) -> f64,
    y: &dyn Fn(f64) -> f64,
    fill: &dyn Fn(usize) -> String,
) {
    let rect = |from: (f64, f64), to: (f64, f64), fill: &str, opacity: f64| Primitive::Rect {
        x: from.0.min(to.0),
        y: from.1.min(to.1),
        width: (from.0 - to.0).abs(),
        height: (from.1 - to.1).abs(),
        fill: fill.into(),
        stroke: None,
        stroke_width: None,
        opacity: Some(opacity),
    };
    match &series.marks {
        Marks::Lines {
            x: at,
            y: lines,
            dashed,
            opacity,
        } => {
            for (row, line) in lines.iter().enumerate() {
                let points: Vec<_> = at.iter().zip(line).collect();
                for run in points.split(|(_, value)| value.is_none()) {
                    let run = run
                        .iter()
                        .filter_map(|(at, value)| Some((x(**at), y((**value)?))));
                    elements.push(Primitive::PolyLine {
                        points: run.collect(),
                        stroke: faded(&fill(row), opacity.unwrap_or(1.0)),
                        stroke_width: if lines.len() > 20 { 0.6 } else { 1.5 },
                        stroke_dasharray: dashed.then(|| "6 4".into()),
                    });
                }
            }
        }
        Marks::Points {
            x: at,
            y: values,
            crossed: true,
        } => {
            for (row, (at, value)) in at.iter().zip(values).enumerate() {
                let (x, y) = (x(*at), y(*value));
                elements.extend([-4.0, 4.0].map(|rise| Primitive::Line {
                    x1: x - 4.0,
                    y1: y - rise,
                    x2: x + 4.0,
                    y2: y + rise,
                    stroke: fill(row).into(),
                    stroke_width: 1.8,
                    stroke_dasharray: None,
                }));
            }
        }
        Marks::Points {
            x: at, y: values, ..
        } => {
            elements.extend(at.iter().zip(values).enumerate().map(|(row, (at, value))| {
                Primitive::Circle {
                    cx: x(*at),
                    cy: y(*value),
                    r: 3.5,
                    fill: fill(row).into(),
                    fill_opacity: Some(0.65),
                    stroke: None,
                    stroke_width: None,
                }
            }));
        }
        Marks::Bars {
            x: at,
            width,
            base,
            height,
        } => {
            let opacity = if x_axis.categories.is_some() {
                1.0
            } else {
                0.65
            };
            for (row, ((at, base), height)) in at.iter().zip(base).zip(height).enumerate() {
                let (left, right) = (x(at - width / 2.0), x(at + width / 2.0));
                let (low, high) = (y(*base), y(base + height));
                elements.push(rect((left, low), (right, high), &fill(row), opacity));
            }
        }
        Marks::Band { x: at, low, high } => {
            let points: Vec<_> = at.iter().zip(low.iter().zip(high)).collect();
            for run in points.split(|(_, (low, high))| low.is_none() || high.is_none()) {
                let side = |high: bool| {
                    run.iter().filter_map(move |(at, (low, top))| {
                        let value = if high { **top } else { **low };
                        Some((x(**at), y(value?)))
                    })
                };
                let ends = side(true).chain(side(false).rev());
                let path = ends
                    .map(|(x, y)| format!("{x:.2},{y:.2}"))
                    .collect::<Vec<_>>();
                if !path.is_empty() {
                    elements.push(Primitive::Path(Box::new(PathData {
                        d: format!("M{}Z", path.join("L")),
                        fill: Some(fill(0).into()),
                        stroke: "none".into(),
                        stroke_width: 0.0,
                        opacity: Some(0.2),
                        stroke_dasharray: None,
                    })));
                }
            }
        }
        Marks::Waterfall { base, height } => {
            for (at, (from, change)) in base.iter().zip(height).enumerate() {
                let row = at as f64;
                elements.push(rect(
                    (x(*from), y(row - 0.36)),
                    (x(from + change), y(row + 0.36)),
                    &fill(at),
                    1.,
                ));
                elements.push(text(
                    x(from + change / 2.),
                    y(row) + 4.,
                    &format!("{change:+.3}"),
                    11,
                    "#111111",
                ));
            }
        }
        Marks::Boxes { .. } | Marks::Spans { .. } => {}
        Marks::Cells { texts } => {
            let cells = texts.iter().enumerate();
            let cells = cells.flat_map(|(row, line)| line.iter().map(move |cell| (row, cell)));
            for (at, (row, content)) in cells.enumerate() {
                let (row, column) = (row as f64, (at % texts[row].len()) as f64);
                let color = fill(at);
                let corner = (x(column - 0.49), y(row - 0.49));
                elements.push(rect(corner, (x(column + 0.49), y(row + 0.49)), &color, 1.0));
                let ink = if is_light(&color) {
                    "#111111"
                } else {
                    "#ffffff"
                };
                elements.push(text(x(column), y(row) + 4.0, content, 12, ink));
            }
        }
    }
}

/// Whether dark text is readable on this `#rrggbb` colour.
fn is_light(color: &str) -> bool {
    let code = u32::from_str_radix(color.trim_start_matches('#'), 16).unwrap_or(0xffffff);
    let [_, red, green, blue] = code.to_be_bytes().map(f64::from);
    0.299 * red + 0.587 * green + 0.114 * blue > 140.0
}
