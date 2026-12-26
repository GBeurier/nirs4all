//! Charts of a public dataset record: spectra, folds and targets.
use std::collections::BTreeMap;

use nirs4all_io_crate::core::public_dataset::normalize_dataset;
use serde_json::{json, Value};

use super::numbers::bins;
use super::*;

/// A validated record with the first target of its samples. A class is its index in `classes`.
struct Samples {
    record: Value,
    ids: Vec<String>,
    values: Vec<f64>,
    classes: Vec<String>,
    partitions: Vec<String>,
    label: String,
}

fn read(record: &Value) -> Result<Samples> {
    let record = normalize_dataset(record)
        .map_err(|error| format!("this chart needs a public `dataset` record: {error}"))?;
    let data = &record["dataset"];
    let cells = items(&data["y"]["values"]).iter();
    let first = cells.map(|row| row.get(0).unwrap_or(row));
    let known = items(&data["target_mask"]["values"]);
    let hidden =
        |row: usize| known.get(row).map(|row| row.get(0).unwrap_or(row)) == Some(&json!(false));
    let first = first
        .enumerate()
        .map(|(row, cell)| if hidden(row) { &Value::Null } else { cell });
    let cells: Vec<&Value> = first.collect();
    if cells.iter().all(|cell| cell.is_null()) {
        return Err("this chart needs a dataset with targets".into());
    }
    let mut levels: Vec<Value> = Vec::new();
    let task = data["task_type"].as_str().unwrap_or_default();
    if task.contains("class") || cells.iter().any(|cell| cell.is_string()) {
        let known = cells.iter().filter(|cell| !cell.is_null());
        levels = known.map(|cell| (*cell).clone()).collect();
        levels.sort_by(|a, b| {
            let numbers = a.as_f64().partial_cmp(&b.as_f64());
            numbers.unwrap().then_with(|| a.as_str().cmp(&b.as_str()))
        });
        levels.dedup();
    }
    let code = |cell: &Value| match levels.iter().position(|level| level == cell) {
        _ if levels.is_empty() => cell.as_f64(),
        class => class.map(|class| class as f64),
    };
    let values = cells.iter().map(|cell| code(cell).unwrap_or(f64::NAN));
    Ok(Samples {
        ids: strings(&data["sample_ids"]),
        values: values.collect(),
        classes: strings(&Value::Array(levels.clone())),
        partitions: strings(&data["partitions"]["values"]),
        label: strings(&data["target_names"])
            .first()
            .map_or("y".into(), String::clone),
        record,
    })
}

/// Order of names with numbers: `pls 2` before `pls 10`.
pub(super) fn natural(name: &str) -> Vec<(String, u64)> {
    let mut key = vec![(String::new(), 0_u64)];
    for letter in name.to_lowercase().chars() {
        let last = key.last_mut().unwrap();
        match letter.to_digit(10) {
            Some(digit) => last.1 = last.1.saturating_mul(10).saturating_add(digit.into()),
            None if last.1 > 0 => key.push((letter.to_string(), 0)),
            None => last.0.push(letter),
        }
    }
    key
}

impl Samples {
    /// Keep the rows with a target, from the smallest one.
    fn sort(&self, mut rows: Vec<usize>) -> Vec<usize> {
        rows.retain(|row| self.values[*row].is_finite());
        rows.sort_by(|a, b| self.values[*a].total_cmp(&self.values[*b]));
        rows
    }

    fn rows(&self, partition: Option<&str>) -> Vec<usize> {
        let own = |row: usize| self.partitions.get(row).map_or("train", String::as_str);
        let rows = 0..self.ids.len();
        self.sort(
            rows.filter(|row| partition.is_none_or(|name| own(*row) == name))
                .collect(),
        )
    }

    /// Where a run read the rows of the partition `val`: in its folds, or as its test rows.
    fn place_validation(&mut self, result: &Value) {
        let folds = items(&result["training_outcome"]["effective_plan"]["fold_set"]["folds"]);
        let held = folds.iter();
        let held: Vec<_> = held
            .flat_map(|fold| strings(&fold["validation_sample_ids"]))
            .collect();
        let tested = self.partitions.iter().any(|part| part == "test");
        for (id, part) in self.ids.iter().zip(&mut self.partitions) {
            if part == "val" && held.contains(id) {
                *part = "train".into();
            } else if part == "val" && !held.is_empty() && !tested {
                *part = "test".into();
            }
        }
    }

    fn of(&self, rows: &[usize]) -> Vec<f64> {
        rows.iter().map(|row| self.values[*row]).collect()
    }

    fn color_scale(&self) -> Option<ColorScale> {
        let (low, high) = range(self.values.iter().copied())?;
        self.classes.is_empty().then(|| ColorScale {
            label: self.label.clone(),
            palette: Palette::Viridis,
            low,
            high,
        })
    }

    /// Sets of rows in one colour: the classes, or all rows coloured by their number.
    fn colored(&self, rows: &[usize]) -> Vec<(Vec<usize>, Color)> {
        if self.classes.is_empty() {
            let values = self.of(rows).into_iter().map(Some).collect();
            return vec![(rows.to_vec(), Color::Values(values))];
        }
        let same = |a: &usize, b: &usize| self.values[*a] == self.values[*b];
        let sets = rows.chunk_by(same).map(|rows| {
            let name = &self.classes[self.values[rows[0]] as usize];
            (rows.to_vec(), Color::Category(name.clone()))
        });
        sets.collect()
    }

    /// Training and validation rows of each fold: those of the run, or those of the dataset.
    fn folds(&self, result: &Value) -> Vec<[Vec<usize>; 2]> {
        let run = &result["training_outcome"]["effective_plan"]["fold_set"]["folds"];
        let mut folds: Vec<[Vec<usize>; 2]> = Vec::new();
        let ids = self.ids.iter().enumerate();
        let at: BTreeMap<&str, usize> = ids.map(|(row, id)| (id.as_str(), row)).collect();
        for fold in items(run) {
            folds.push(["train_sample_ids", "validation_sample_ids"].map(|side| {
                let ids = strings(&fold[side]);
                ids.iter()
                    .filter_map(|id| at.get(id.as_str()).copied())
                    .collect()
            }));
        }
        let labels = strings(&self.record["fold_ids"]);
        if folds.is_empty() {
            let mut names: Vec<&String> = labels.iter().filter(|name| *name != "null").collect();
            names.sort_by_cached_key(|name| (natural(name), name.to_string()));
            names.dedup();
            for name in names {
                let known = (0..labels.len()).filter(|row| labels[*row] != "null");
                let (own, others) = known.partition(|row| labels[*row] == *name);
                folds.push([others, own]);
            }
        }
        folds
            .into_iter()
            .map(|sides| sides.map(|rows| self.sort(rows)))
            .collect()
    }
}

pub(super) fn spectra(record: &Value, options: &ChartOptions) -> Result<Chart> {
    let samples = read(record)?;
    let rows = samples.rows(options.partition.as_deref());
    let mut panels = Vec::new();
    for source in items(&samples.record["dataset"]["sources"]) {
        let spectra = items(&source["array"]["values"]);
        let shape = items(&source["array"]["shape"]);
        let Some(width) = shape
            .get(1)
            .and_then(Value::as_u64)
            .filter(|_| shape.len() == 2)
        else {
            continue;
        };
        let kind = source["axes"][1].as_str().unwrap_or_default();
        let known: Vec<f64> = items(&source["axis_coordinates"][kind])
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        let is_known = known.len() as u64 == width;
        let unit = source["axis_units"][kind].as_str().filter(|_| is_known);
        let label = match unit {
            Some("cm-1") => "Wavenumber",
            Some("nm" | "um") => "Wavelength",
            _ => "Features",
        };
        let x = if is_known {
            known
        } else {
            (0..width).map(|at| at as f64).collect()
        };
        let lines = samples.colored(&rows).into_iter().map(|(rows, color)| {
            let line = |row: &usize| items(&spectra[*row]).iter().map(Value::as_f64).collect();
            let (x, y) = (x.clone(), rows.iter().map(line).collect());
            let names = rows.iter().map(|row| samples.ids[*row].clone()).collect();
            Series {
                marks: Marks::Lines {
                    x,
                    y,
                    dashed: false,
                },
                color,
                names,
            }
        });
        let name = source["name"].as_str().unwrap_or_default();
        panels.push(Panel {
            title: format!("{name} ({} samples × {width} features)", rows.len()),
            series: lines.collect(),
            x: Axis {
                unit: unit.map(str::to_owned),
                reversed: x.first() > x.last(),
                ..axis(label, None)
            },
            y: axis("Intensity", None),
            color_scale: samples.color_scale(),
        });
    }
    if panels.is_empty() {
        return Err("the dataset has no source with one row for each sample".into());
    }
    Ok(figure("Spectra".into(), 1, panels))
}

pub(super) fn folds(record: &Value, result: &Value) -> Result<Chart> {
    let mut samples = read(record)?;
    samples.place_validation(result);
    let (folds, test) = (samples.folds(result), samples.rows(Some("test")));
    let (label, title) = match (folds.len(), test.is_empty()) {
        (0, _) => ("Data Split", "Distribution - Train/Test Split".into()),
        (count, true) => (
            "Folds (T=Train, V=Validation)",
            format!("Distribution Across {count} CV Folds"),
        ),
        (count, _) => (
            "CV Folds (T=Train, V=Validation) + Test Partition",
            format!("Distribution Across {count} CV Folds"),
        ),
    };
    let mut bars: Vec<(String, Vec<usize>)> = Vec::new();
    if folds.is_empty() {
        bars.push(("Train".into(), samples.rows(Some("train"))));
    }
    for (fold, [train, validation]) in folds.into_iter().enumerate() {
        bars.extend([
            (format!("T{fold}"), train),
            (format!("V{fold}"), validation),
        ]);
    }
    if !test.is_empty() {
        bars.push(("Test".into(), test));
    }
    // One segment for each sample, the smallest target at the bottom.
    let mut series = Vec::new();
    for (at, (_, rows)) in bars.iter().enumerate() {
        let mut from = 0;
        for (rows, color) in samples.colored(rows) {
            let marks = Marks::Bars {
                x: vec![at as f64; rows.len()],
                width: 0.9,
                base: (from..from + rows.len()).map(|row| row as f64).collect(),
                height: vec![1.0; rows.len()],
            };
            from += rows.len();
            series.push(Series {
                marks,
                color,
                names: vec![],
            });
        }
    }
    let names = bars
        .iter()
        .map(|(name, rows)| format!("{name} ({})", rows.len()));
    let panel = Panel {
        title: String::new(),
        x: axis(label, Some(names.collect())),
        y: axis("Number of Samples", None),
        color_scale: samples.color_scale(),
        series,
    };
    Ok(figure(title, 1, vec![panel]))
}

pub(super) fn targets(record: &Value, result: &Value) -> Result<Chart> {
    let mut samples = read(record)?;
    samples.place_validation(result);
    let test = samples.of(&samples.rows(Some("test")));
    let mut parts: Vec<(String, &str)> = Vec::new();
    let mut sets: Vec<Vec<f64>> = Vec::new();
    let folds = samples.folds(result);
    for (fold, sides) in folds.iter().enumerate().filter(|_| folds.len() > 1) {
        parts.push((
            format!("Fold {} - Val (n={})", fold + 1, sides[1].len()),
            "validation",
        ));
        sets.extend(sides.iter().map(|rows| samples.of(rows)));
    }
    if parts.is_empty() || !test.is_empty() {
        parts.push((format!("Test Partition (n={})", test.len()), "test"));
        sets.extend([samples.of(&samples.rows(Some("train"))), test]);
    }
    let mut levels = sets.concat();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    // Up to 20 different values, each has its own bars.
    let categorical = levels.len() <= 20 || !samples.classes.is_empty();
    let (x, width, heights) = if categorical {
        let count =
            |set: &Vec<f64>, level| set.iter().filter(|value| **value == level).count() as f64;
        let counts = sets
            .iter()
            .map(|set| levels.iter().map(|level| count(set, *level)).collect());
        (
            (0..levels.len()).map(|at| at as f64).collect(),
            0.4,
            counts.collect(),
        )
    } else {
        bins(&sets, (levels.len() / 2).clamp(10, 30))?
    };
    let name = |level: &f64| samples.classes.get(*level as usize).cloned();
    let names = levels
        .iter()
        .map(|level| name(level).unwrap_or(level.to_string()))
        .collect();
    let axis_x = axis(&samples.label, categorical.then_some(names));
    let mut panels = Vec::new();
    for ((title, second), heights) in parts.into_iter().zip(heights.chunks(2)) {
        let bars = |side: usize, color: &str| {
            let shift = if categorical {
                0.4 * side as f64 - 0.2
            } else {
                0.0
            };
            let x: Vec<f64> = x.iter().map(|x| x + shift).collect();
            let (base, height) = (vec![0.0; x.len()], heights[side].clone());
            series(
                Marks::Bars {
                    x,
                    width,
                    base,
                    height,
                },
                color,
                vec![],
            )
        };
        panels.push(Panel {
            title,
            x: axis_x.clone(),
            y: axis("Count", None),
            color_scale: None,
            series: vec![bars(0, "train"), bars(1, second)],
        });
    }
    let columns = if panels.len() == 4 {
        2
    } else {
        panels.len().min(3)
    };
    Ok(figure(
        "Distribution of the targets".into(),
        columns,
        panels,
    ))
}
