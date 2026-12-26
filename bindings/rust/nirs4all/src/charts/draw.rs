//! The default drawing of a chart, with kuva. No other file knows kuva.
use std::sync::Arc;

use kuva::backend::svg::SvgBackend;
use kuva::plot::legend::{LegendEntry, LegendShape};
use kuva::plot::{ColorMap, Heatmap};
use kuva::render::layout::{ComputedLayout, Layout, TickFormat};
use kuva::render::plots::Plot;
use kuva::render::render::{render_multiple, Primitive, Scene, TextAnchor};

use super::*;

/// Draw a description as SVG. The same description always gives the same text.
pub fn draw_svg(chart: &Chart) -> Result<String> {
    Ok(SvgBackend::new().render_scene(&scene(chart)?))
}

/// Draw a description as PNG, two pixels for each unit of the SVG.
pub fn draw_png(chart: &Chart) -> Result<Vec<u8>> {
    let png = kuva::PngBackend::new().with_scale(2.0);
    png.render_scene(&scene(chart)?)
}

fn scene(chart: &Chart) -> Result<Scene> {
    if chart.schema != CHART_SCHEMA || chart.panels.is_empty() || chart.columns == 0 {
        return Err(format!("expected a {CHART_SCHEMA} chart with panels"));
    }
    let size = match chart.panels.len() {
        1 => (820.0, 480.0),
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
        whole
            .elements
            .extend(draw_panel(panel, &chart.legend, size));
        whole.add(Primitive::GroupEnd);
    }
    Ok(whole)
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
        Marks::Points { x, y } => (x.clone(), y.clone()),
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

fn draw_panel(panel: &Panel, legend: &[(String, String)], size: (f64, f64)) -> Vec<Primitive> {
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
    layout.show_legend = !entries.is_empty();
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
        let x = computed.width - computed.colorbar_x_inset + 10.0;
        let y = computed.margin_top + 0.1 * computed.plot_height() - 8.0;
        elements.push(text(x, y, &scale.label, 12, "#111111"));
    }
    let x = |value: f64| computed.map_x(place(&panel.x, value));
    let y = |value: f64| computed.map_y(place(&panel.y, value));
    for series in &panel.series {
        let fill = |at: usize| match (&series.color, &panel.color_scale) {
            (Color::Values(values), Some(scale)) => {
                let value = values.get(at).copied().flatten();
                value.map_or("#e5e7eb".into(), |value| paint(scale, value))
            }
            (Color::Category(name), _) => {
                let known = legend.iter().find(|known| known.0 == *name);
                known.map_or("#6b7280".into(), |known| known.1.clone())
            }
            _ => "#6b7280".into(),
        };
        draw_marks(&mut elements, series, &panel.x, &x, &y, &fill);
    }
    elements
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
        } => {
            for (row, line) in lines.iter().enumerate() {
                let points: Vec<_> = at.iter().zip(line).collect();
                for run in points.split(|(_, value)| value.is_none()) {
                    let run = run
                        .iter()
                        .filter_map(|(at, value)| Some((x(**at), y((**value)?))));
                    elements.push(Primitive::PolyLine {
                        points: run.collect(),
                        stroke: fill(row).into(),
                        stroke_width: if lines.len() > 20 { 0.6 } else { 1.5 },
                        stroke_dasharray: dashed.then(|| "6 4".into()),
                    });
                }
            }
        }
        Marks::Points { x: at, y: values } => {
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
