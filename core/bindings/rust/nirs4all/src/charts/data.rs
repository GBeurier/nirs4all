//! Charts of a dataset: spectra, folds and targets.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use dag_ml_core::{DslChartColor, DslChartOptions, DslChartRows, FoldSet};
use dag_ml_data_crate::{Codes, NONE};
use nirs4all_io_core::dataset::{Cell, CheckedDataset, Column, Source, Task};

use super::numbers::{bins, principal_places, summary, Summary};
use super::*;

/// Samples with the value that gives their colour. A class is its index in `classes`.
#[derive(Clone)]
pub(super) struct Samples {
    pub ids: Vec<String>,
    pub values: Vec<f64>,
    pub classes: Vec<String>,
    pub partitions: Vec<String>,
    pub label: String,
    /// The fold of each row, when the dataset names one.
    fold_ids: Option<Codes>,
    /// Rows that an `exclude` step removed, with the names of its filters.
    pub removed: BTreeMap<usize, String>,
    /// The operator that made each copy.
    pub copies: BTreeMap<usize, String>,
    /// What the steps before a chart change in the training rows, by fold. The final fit has no
    /// name.
    pub changes: BTreeMap<String, Change>,
}

/// The names of the training rows and of the validation rows of a fold.
#[derive(Clone, Debug)]
pub(super) struct Fold {
    pub name: String,
    pub sides: [Vec<String>; 2],
}

impl Fold {
    pub fn of_set(set: &FoldSet) -> Vec<Self> {
        let folds = set.folds.iter().map(|fold| Self {
            name: fold.fold_id.to_string(),
            sides: [&fold.train_sample_ids, &fold.validation_sample_ids]
                .map(|ids| ids.iter().map(ToString::to_string).collect()),
        });
        folds.collect()
    }

    /// The folds that the dataset lists.
    pub fn of_dataset(data: &CheckedDataset) -> Vec<Self> {
        let names = &data.rows.names;
        let named = |rows: &[u32]| {
            let rows = rows.iter().map(|row| names[*row as usize].to_string());
            rows.collect()
        };
        let folds = data.listed_folds.iter().map(|fold| Self {
            name: fold.id.to_string(),
            sides: [named(&fold.train), named(&fold.validation)],
        });
        folds.collect()
    }
}

/// What some steps change in the training rows of one fit.
#[derive(Clone, Debug, Default)]
pub(super) struct Change {
    pub removed: BTreeSet<String>,
    /// The original of each copy. A mix has a second one, and the share of the first.
    pub copies: Vec<(String, Option<(String, f64)>)>,
}

/// The columns of one source, and one line for each sample.
#[derive(Clone)]
pub(super) struct Block {
    pub name: String,
    pub label: &'static str,
    pub unit: Option<String>,
    pub x: Vec<f64>,
    pub rows: Vec<Vec<Option<f64>>>,
}

/// The rows of a dataset, or those of a step.
#[derive(Clone)]
pub(super) struct Table {
    /// The branch that the rows come from.
    pub branch: Option<String>,
    /// The names of the steps that gave the rows, or an empty text for those of the dataset.
    pub steps: String,
    pub samples: Samples,
    pub blocks: Vec<Block>,
}

impl Block {
    /// `unit` and `known` describe the columns, when they have coordinates.
    pub fn new(
        name: String,
        unit: Option<&str>,
        known: Option<Vec<f64>>,
        rows: Vec<Vec<Option<f64>>>,
        width: usize,
    ) -> Self {
        let known = known.filter(|known| known.len() == width);
        let unit = unit.filter(|_| known.is_some());
        let label = match unit {
            Some("cm-1") => "Wavenumber",
            Some("nm" | "um") => "Wavelength",
            _ => "Features",
        };
        Self {
            name,
            label,
            unit: unit.map(str::to_owned),
            x: known.unwrap_or_else(|| (0..width).map(|at| at as f64).collect()),
            rows,
        }
    }

    fn panel(&self, title: String, series: Vec<Series>, scale: Option<ColorScale>) -> Panel {
        Panel {
            title,
            series,
            x: Axis {
                unit: self.unit.clone(),
                reversed: self.x.first() > self.x.last(),
                ..axis(self.label, None)
            },
            y: axis("Intensity", None),
            color_scale: scale,
        }
    }

    fn lines(&self, samples: &Samples, rows: &[usize], color: Color) -> Series {
        let y = rows.iter().map(|row| self.rows[*row].clone()).collect();
        Series {
            marks: Marks::Lines {
                x: self.x.clone(),
                y,
                dashed: false,
                opacity: None,
            },
            color,
            names: rows.iter().map(|row| samples.ids[*row].clone()).collect(),
        }
    }
}

impl Table {
    /// The name of a source, after the one of its branch.
    fn name(&self, block: &Block) -> String {
        match &self.branch {
            Some(branch) if block.name.is_empty() => branch.clone(),
            Some(branch) => format!("{branch}, {}", block.name),
            None => block.name.clone(),
        }
    }

    /// The name of a source with the steps before the chart.
    fn title(&self, block: &Block) -> String {
        let name = self.name(block);
        match self.steps.as_str() {
            "" => name,
            steps => format!("{name} after {steps}"),
        }
    }
}

/// Every source of every table, or a refusal when none has one line for each sample.
fn blocks(tables: &[Table]) -> Result<Vec<(&Table, &Block)>> {
    let blocks = tables.iter();
    let blocks = blocks.flat_map(|table| table.blocks.iter().map(move |block| (table, block)));
    let blocks = Vec::from_iter(blocks);
    if blocks.is_empty() {
        return Err("the dataset has no source with one row for each sample".into());
    }
    Ok(blocks)
}

/// The number of the class of each row, NaN without one, and the names of the classes in their
/// order: that of the numbers, of the texts, or of the numbers in the texts.
fn in_classes(cells: &Column, by_numbers_in_texts: bool) -> (Vec<f64>, Vec<String>) {
    let written = |cell: Cell| match cell {
        Cell::None => None,
        Cell::Text(text) => Some(text.to_string()),
        other => Some(other.json().to_string()),
    };
    let (codes, texts) = match cells {
        Column::Text(codes) => (codes.clone(), true),
        _ => (Codes::of(cells.cells().map(written)), false),
    };
    let words = codes.words();
    let mut used = vec![false; words.len()];
    for code in codes.rows().iter().filter(|code| **code != NONE) {
        used[*code as usize] = true;
    }
    let mut order = (0..words.len())
        .filter(|word| used[*word])
        .collect::<Vec<_>>();
    let number = |word: usize| words[word].parse::<f64>().ok().filter(|_| !texts);
    order.sort_by(|a, b| match (number(*a), number(*b)) {
        (Some(a), Some(b)) => a.total_cmp(&b),
        (one, other) => {
            let numbers_first = other.is_some().cmp(&one.is_some());
            numbers_first.then_with(|| words[*a].cmp(&words[*b]))
        }
    });
    if by_numbers_in_texts {
        order.sort_by_cached_key(|word| natural(&words[*word]));
    }
    let mut places = vec![f64::NAN; words.len()];
    for (at, word) in order.iter().enumerate() {
        places[*word] = at as f64;
    }
    let place = |code: &u32| places.get(*code as usize).copied().unwrap_or(f64::NAN);
    (
        codes.rows().iter().map(place).collect(),
        order.iter().map(|word| words[*word].to_string()).collect(),
    )
}

/// The rows of a dataset, which a run has already read. The colours come from the first target, or
/// from the metadata column `by`.
pub(super) fn samples(data: &CheckedDataset, by: Option<&str>, chart: &str) -> Result<Samples> {
    let target = data.target.as_ref().filter(|_| !data.is_empty());
    let first = target.and_then(|target| target.columns.first());
    let has_value = |cells: &&Column| {
        chart == "folds" || by.is_some() || (0..cells.len()).any(|row| cells.has(row))
    };
    let (label, (values, classes)) = match (by, first.filter(has_value)) {
        (Some(column), _) => {
            let cells = data.metadata.get(column);
            let cells = cells.ok_or_else(|| format!("no metadata column `{column}`"))?;
            let text = |cell: Cell| match cell {
                Cell::None => "none".to_owned(),
                Cell::Text(text) => text.to_string(),
                other => other.json().to_string(),
            };
            let named = Column::of_texts(cells.cells().map(|cell| Some(text(cell))));
            (column.to_owned(), in_classes(&named, true))
        }
        (None, Some(cells)) => {
            let text = |cell: Cell| matches!(cell, Cell::Text(_));
            let classified = data.task == Some(Task::Classification) || cells.cells().any(text);
            let values = match classified {
                true => in_classes(cells, false),
                false => (cells.measured().to_vec(), Vec::new()),
            };
            let name = target.and_then(|target| target.names.first());
            (name.map_or("y".into(), |name| name.to_string()), values)
        }
        (None, None) if matches!(chart, "folds" | "targets") => {
            return Err("this chart needs a dataset with targets".into());
        }
        // Without targets the lines of the spectra have one colour.
        (None, None) => {
            let one = ["samples".to_owned()].to_vec();
            ("samples".into(), (vec![0.0; data.len()], one))
        }
    };
    let rows = &data.rows;
    let partitions = (0..rows.len()).map(|row| rows.partition(row).to_owned());
    Ok(Samples {
        ids: rows.names.iter().map(ToString::to_string).collect(),
        values,
        classes,
        partitions: partitions.collect(),
        label,
        fold_ids: rows.folds.clone(),
        removed: BTreeMap::new(),
        copies: BTreeMap::new(),
        changes: BTreeMap::new(),
    })
}

/// A line for each row of the dataset. A row without this source has an empty one.
fn lines_of(source: &Source, rows: usize) -> Result<Vec<Vec<Option<f64>>>> {
    let present = (0..rows).filter(|row| source.line(*row).is_some());
    let present = present.collect::<Vec<_>>();
    let places = present.iter().map(|row| *row as u32).collect::<Vec<_>>();
    let own = source.matrix(&places)?;
    let mut lines = vec![vec![None; own.width()]; rows];
    for (row, cells) in present.into_iter().zip(own.iter()) {
        let cells = cells.iter().map(|cell| (!cell.is_nan()).then_some(*cell));
        lines[row] = cells.collect();
    }
    Ok(lines)
}

/// The rows of a dataset with the sources that have a line of numbers for each row. An image or a
/// table with words has no line to draw.
pub(super) fn read(data: &CheckedDataset, by: Option<&str>, chart: &str) -> Result<Table> {
    let samples = samples(data, by, chart)?;
    let mut blocks = Vec::new();
    for source in data.sources.iter() {
        let [axis] = &source.axes[..] else {
            continue;
        };
        if source.has_words() {
            continue;
        }
        let known = axis.places.as_ref().and_then(Column::numbers);
        blocks.push(Block::new(
            source.name.to_string(),
            axis.unit.as_deref(),
            known.map(|known| known.to_vec()),
            lines_of(source, data.len())?,
            source.columns()?,
        ));
    }
    Ok(Table {
        branch: None,
        steps: String::new(),
        samples,
        blocks,
    })
}

/// Order of names with numbers: `pls 2` before `pls 10`.
pub(crate) fn natural(name: &str) -> Vec<(String, u64)> {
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
    pub fn of_run(
        ids: Vec<String>,
        values: Vec<f64>,
        classes: Vec<String>,
        partitions: Vec<String>,
        label: String,
    ) -> Self {
        Self {
            ids,
            values,
            classes,
            partitions,
            label,
            fold_ids: None,
            removed: BTreeMap::new(),
            copies: BTreeMap::new(),
            changes: BTreeMap::new(),
        }
    }

    /// From the smallest target to the largest one, then the rows without a target. A row of no
    /// partition is in no chart.
    fn sort(&self, mut rows: Vec<usize>) -> Vec<usize> {
        rows.retain(|row| !self.partition(*row).is_empty());
        rows.sort_by(|a, b| {
            let [a, b] = [a, b].map(|row| self.values[*row]);
            b.is_finite()
                .cmp(&a.is_finite())
                .then_with(|| a.total_cmp(&b))
        });
        rows
    }

    pub fn partition(&self, row: usize) -> &str {
        self.partitions.get(row).map_or("train", String::as_str)
    }

    fn every(&self, partition: Option<&str>) -> Vec<usize> {
        let rows = 0..self.ids.len();
        let rows = rows.filter(|row| partition.is_none_or(|name| self.partition(*row) == name));
        self.sort(rows.collect())
    }

    /// The rows of a partition that have a target.
    fn rows(&self, partition: Option<&str>) -> Vec<usize> {
        let mut rows = self.every(partition);
        rows.retain(|row| self.values[*row].is_finite());
        rows
    }

    /// Put the changes of each fold in its training rows. A copy becomes a row of its own.
    fn change(&mut self, folds: &mut [(String, [Vec<usize>; 2])]) {
        let ids = self.ids.iter().enumerate();
        let at: BTreeMap<String, usize> = ids.map(|(row, id)| (id.clone(), row)).collect();
        let changes = std::mem::take(&mut self.changes);
        for (fold, [train, _]) in folds {
            let Some(change) = changes.get(fold) else {
                continue;
            };
            train.retain(|row| !change.removed.contains(&self.ids[*row]));
            for (origin, mix) in &change.copies {
                let Some(origin) = at.get(origin) else {
                    continue;
                };
                let mut value = self.values[*origin];
                if let Some((partner, share)) = mix {
                    let partner = at.get(partner).map_or(f64::NAN, |row| self.values[*row]);
                    value = share * value + (1.0 - share) * partner;
                }
                train.push(self.ids.len());
                self.ids.push(self.ids[*origin].clone());
                self.values.push(value);
                self.partitions.push("copy".into());
            }
            *train = self.sort(std::mem::take(train));
        }
    }

    /// Where a run read the rows of the partition `val`: in its folds, or as its test rows.
    pub fn place_validation(&mut self, folds: &[Fold]) {
        let held = folds.iter().flat_map(|fold| &fold.sides[1]);
        let held = held.collect::<HashSet<_>>();
        let tested = self.partitions.iter().any(|part| part == "test");
        for (id, part) in self.ids.iter().zip(&mut self.partitions) {
            if part == "val" && held.contains(id) {
                *part = "train".into();
            } else if part == "val" && !held.is_empty() && !tested {
                *part = "test".into();
            }
        }
    }

    /// The targets of these rows, without the missing ones.
    fn of(&self, rows: &[usize]) -> Vec<f64> {
        let values = rows.iter().map(|row| self.values[*row]);
        values.filter(|value| value.is_finite()).collect()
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
        if self.classes.is_empty() && !rows.is_empty() {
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

    /// The sets of `colored`, then the rows without a target.
    fn by_target(&self, rows: &[usize]) -> Vec<(Vec<usize>, Color)> {
        let known = rows.partition_point(|&row| self.values[row].is_finite());
        let mut sets = self.colored(&rows[..known]);
        if known < rows.len() {
            let missing = Color::Category("Missing target".into());
            sets.push((rows[known..].to_vec(), missing));
        }
        sets
    }

    /// The name and the training and validation rows of each fold: those of the run, or those of
    /// the dataset.
    fn folds(&self, declared: &[Fold]) -> Vec<(String, [Vec<usize>; 2])> {
        let mut folds: Vec<(String, [Vec<usize>; 2])> = Vec::new();
        let at = self.ids.iter().zip(0..).collect::<HashMap<_, usize>>();
        for fold in declared {
            let sides = fold.sides.each_ref();
            let sides = sides.map(|ids| ids.iter().filter_map(|id| at.get(id).copied()).collect());
            folds.push((fold.name.clone(), sides));
        }
        if let Some(labels) = self.fold_ids.as_ref().filter(|_| folds.is_empty()) {
            let rows = labels.rows();
            let known = || (0..rows.len()).filter(|row| rows[*row] != NONE);
            let words = known().map(|row| rows[row]).collect::<BTreeSet<_>>();
            let name = |word: u32| labels.words()[word as usize].to_string();
            let mut words = Vec::from_iter(words.into_iter().map(|word| (name(word), word)));
            words.sort_by_cached_key(|(name, _)| (natural(name), name.clone()));
            for (name, word) in words {
                let (own, others) = known().partition(|row| rows[*row] == word);
                folds.push((name, [others, own]));
            }
        }
        folds
            .into_iter()
            .map(|(name, sides)| (name, sides.map(|rows| self.sort(rows))))
            .collect()
    }
}

/// One panel for each source, with one line for each sample. The removed rows have a colour of
/// their own when `highlight` asks for it.
pub(super) fn spectra(tables: &[Table], partition: Option<&str>, highlight: bool) -> Result<Chart> {
    let mut panels = Vec::new();
    for (table, block) in blocks(tables)? {
        let samples = &table.samples;
        let rows = samples.rows(partition);
        let apart = |row: &usize| highlight && samples.removed.contains_key(row);
        let (removed, kept): (Vec<usize>, Vec<_>) = rows.iter().partition(|row| apart(row));
        let kept = samples.colored(&kept).into_iter();
        let mut series =
            Vec::from_iter(kept.map(|(rows, color)| block.lines(samples, &rows, color)));
        if !removed.is_empty() {
            series.push(block.lines(samples, &removed, Color::Category("excluded".into())));
        }
        let (name, width) = (table.title(block), block.x.len());
        let title = format!("{name} ({} samples × {width} features)", rows.len());
        panels.push(block.panel(title, series, samples.color_scale()));
    }
    Ok(figure("Spectra".into(), 1, panels))
}

/// The spread of the spectra of each set of rows: from the smallest to the largest value, the
/// quartiles and the mean. With folds, each fold has its panel. The copies that an
/// augmentation made are no measured spectra, so they have no part in it.
pub(super) fn spectral_distribution(tables: &[Table], folds: &[Fold]) -> Result<Chart> {
    let mut panels = Vec::new();
    for (table, block) in blocks(tables)? {
        let samples = &table.samples;
        let part = |name: &str| (name.to_owned(), samples.rows(Some(name)));
        let mut sets = Vec::new();
        let folds = samples.folds(folds);
        for (at, (_, [train, validation])) in folds.into_iter().enumerate() {
            let sides = [("train".into(), train), ("validation".into(), validation)];
            sets.push((format!(", fold {}", at + 1), sides.to_vec()));
        }
        let (train, test) = (part("train"), part("test"));
        if sets.is_empty() {
            sets.push((String::new(), vec![train, test]));
        } else if !test.1.is_empty() {
            sets.push((", test rows".into(), vec![train, test]));
        }
        for (suffix, mut sides) in sets {
            for (_, rows) in &mut sides {
                rows.retain(|row| !samples.copies.contains_key(row));
            }
            let mut series = Vec::new();
            let mut counts = Vec::new();
            for (name, rows) in sides.iter().filter(|(_, rows)| !rows.is_empty()) {
                counts.push(format!("{} {name}", rows.len()));
                let columns = (0..block.x.len()).map(|column| {
                    let cells = rows.iter().filter_map(|row| block.rows[*row][column]);
                    summary(&Vec::from_iter(cells))
                });
                let columns = columns.collect::<Result<Vec<_>>>()?;
                let of = |read: fn(&Summary) -> f64| {
                    let cells = columns.iter().map(|column| column.as_ref().map(read));
                    cells.collect::<Vec<_>>()
                };
                let band = |low: Vec<_>, high: Vec<_>| {
                    let x = block.x.clone();
                    series_of(Marks::Band { x, low, high }, name)
                };
                series.push(band(of(|s| s.min), of(|s| s.max)));
                series.push(band(of(|s| s.quartiles[0]), of(|s| s.quartiles[2])));
                let mean = Marks::Lines {
                    x: block.x.clone(),
                    y: vec![of(|s| s.mean)],
                    dashed: false,
                    opacity: None,
                };
                series.push(series_of(mean, name));
            }
            let title = format!("{}{suffix} ({})", table.title(block), counts.join(", "));
            panels.push(block.panel(title, series, None));
        }
    }
    let columns = if panels.len() == 4 {
        2
    } else {
        panels.len().min(3)
    };
    let title = "Range, quartiles and mean of the spectra".into();
    Ok(figure(title, columns, panels))
}

fn series_of(marks: Marks, color: &str) -> Series {
    series(marks, color, vec![])
}

/// At most `most` of these rows, at equal distances, and their number: `22 copies`, or
/// `50 of 220 copies shown`.
fn some(rows: &[usize], most: usize, kind: &str) -> (Vec<usize>, String) {
    let count = rows.len();
    if count <= most {
        return (rows.to_vec(), format!("{count} {kind}"));
    }
    let shown = (0..most).map(|at| rows[at * count / most]).collect();
    (shown, format!("{most} of {count} {kind} shown"))
}

/// The training spectra and their copies. With `details`, each operator has its panel.
pub(super) fn augmentation(
    tables: &[Table],
    details: bool,
    options: &DslChartOptions,
) -> Result<Chart> {
    let most = options.max_samples.unwrap_or(50);
    let mut panels = Vec::new();
    for (table, block) in blocks(tables)? {
        let (samples, name) = (&table.samples, table.name(block));
        let copy = |row: &usize| samples.copies.contains_key(row);
        let train = samples.rows(Some("train")).into_iter();
        let (copies, originals): (Vec<_>, Vec<_>) = train.partition(copy);
        let lines = |rows: &[usize], color: &str, own: Option<f64>| {
            let mut series = block.lines(samples, rows, Color::Category(color.into()));
            if let Marks::Lines { opacity, .. } = &mut series.marks {
                *opacity = own;
            }
            series
        };
        let kind = if details { "samples" } else { "originals" };
        let (shown, counted) = some(&originals, most, kind);
        let first = lines(&shown, "original", options.alpha_original);
        let copied = |rows: &[usize]| {
            let (shown, counted) = some(rows, most, "copies");
            (lines(&shown, "copy", options.alpha_augmented), counted)
        };
        if !details {
            let (copies, copied) = copied(&copies);
            let title = format!("{name} ({counted}, {copied})");
            panels.push(block.panel(title, vec![first, copies], None));
            continue;
        }
        let mut operators: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for row in copies {
            operators
                .entry(&samples.copies[&row])
                .or_default()
                .push(row);
        }
        let title = format!("{name} originals ({counted})");
        panels.push(block.panel(title, vec![first.clone()], None));
        for (operator, rows) in operators {
            let short = operator.rsplit(['.', ':']).next().unwrap_or(operator);
            let (copies, copied) = copied(&rows);
            let title = format!("{name} {short} ({copied})");
            panels.push(block.panel(title, vec![first.clone(), copies], None));
        }
    }
    let columns = if panels.len() == 4 {
        2
    } else {
        panels.len().min(3)
    };
    Ok(figure(
        "Copies of the training spectra".into(),
        columns,
        panels,
    ))
}

/// The training rows on their first principal components: those that the `exclude` steps keep,
/// and those that they remove. Three components give three planes.
pub(super) fn exclusion(tables: &[Table], options: &DslChartOptions) -> Result<Chart> {
    let color = options.color_by.unwrap_or(DslChartColor::Status);
    let components = options.n_components.unwrap_or(2);
    let planes: &[[usize; 2]] = match components {
        2 => &[[0, 1]],
        _ => &[[0, 1], [0, 2], [1, 2]],
    };
    let mut panels = Vec::new();
    for table in tables {
        let samples = &table.samples;
        blocks(std::slice::from_ref(table))?;
        let (test, train): (Vec<_>, Vec<_>) = (0..samples.ids.len())
            .filter(|row| {
                ["train", "test"].contains(&samples.partition(*row))
                    || samples.removed.contains_key(row)
            })
            .partition(|row| {
                samples.partition(*row) == "test" && !samples.removed.contains_key(row)
            });
        let test = match options.partition {
            Some(DslChartRows::All) => test,
            _ => Vec::new(),
        };
        let rows = [&train[..], &test].concat();
        let cells = rows
            .iter()
            .flat_map(|row| table.blocks.iter().flat_map(|b| &b.rows[*row]));
        let cells = cells.map(|cell| cell.ok_or("this chart needs spectra without missing values"));
        let cells = cells.collect::<std::result::Result<Vec<_>, _>>()?;
        let (places, shares) = principal_places(&cells, rows.len(), components)?;
        let places = rows.iter().copied().zip(places).collect::<BTreeMap<_, _>>();

        let (removed, kept): (Vec<_>, Vec<_>) = train
            .iter()
            .copied()
            .partition(|row| samples.removed.contains_key(row));
        let named = |name: &str| Color::Category(name.into());
        let mut sets = Vec::new();
        match color {
            DslChartColor::Status => {
                sets.push((kept, named("included"), false));
                sets.push((removed.clone(), named("excluded"), false));
            }
            DslChartColor::Reason => {
                sets.push((kept, named("included"), false));
                let mut reasons: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
                for row in &removed {
                    let own = reasons.entry(&samples.removed[row]).or_default();
                    own.push(*row);
                }
                let reasons = reasons.into_iter();
                sets.extend(reasons.map(|(reason, rows)| (rows, named(reason), false)));
            }
            DslChartColor::Y => {
                for (rows, crossed) in [(kept, false), (removed.clone(), true)] {
                    let own = samples.by_target(&samples.sort(rows)).into_iter();
                    sets.extend(own.map(|(rows, color)| (rows, color, crossed)));
                }
            }
        }
        if !test.is_empty() {
            sets.push((test.clone(), named("test"), false));
        }

        let (removed, trained) = (removed.len(), train.len());
        let share = 100.0 * removed as f64 / trained as f64;
        let mut title = format!("{removed} of {trained} rows removed ({share:.1} %)");
        if color == DslChartColor::Y {
            title += ", shown as crosses";
        }
        if !test.is_empty() {
            title += &format!(", {} test rows", test.len());
        }
        let title = Vec::from_iter(table.branch.iter().cloned().chain([title])).join(", ");
        let label = |at: usize| axis(&format!("PC{} ({:.1} %)", at + 1, 100.0 * shares[at]), None);
        for [across, up] in planes {
            let points = |(rows, color, crossed): &(Vec<usize>, Color, bool)| {
                let along = |at: usize| rows.iter().map(|row| places[row][at]).collect();
                Series {
                    marks: Marks::Points {
                        x: along(*across),
                        y: along(*up),
                        crossed: *crossed,
                    },
                    color: color.clone(),
                    names: rows.iter().map(|row| samples.ids[*row].clone()).collect(),
                }
            };
            panels.push(Panel {
                title: title.clone(),
                x: label(*across),
                y: label(*up),
                color_scale: match color {
                    DslChartColor::Y => samples.color_scale(),
                    _ => None,
                },
                series: sets.iter().map(points).collect(),
            });
        }
    }
    let columns = panels.len().min(3);
    let title = options.title.clone();
    let title = title.unwrap_or_else(|| "Rows removed by `exclude`".into());
    let mut chart = figure(title, columns, panels);
    chart.hide_legend = options.show_legend == Some(false);
    Ok(chart)
}

pub(super) fn folds(mut samples: Samples, folds: &[Fold]) -> Result<Chart> {
    let mut folds = samples.folds(folds);
    // A row without the first target can have another one, and a hidden test target is still tested.
    let mut test = samples.every(Some("test"));
    if folds.is_empty() {
        let train = samples.every(Some("train"));
        let mut only = [(String::new(), [train, std::mem::take(&mut test)])];
        samples.change(&mut only);
        let [(_, [train, tested])] = only;
        return Ok(stacks(
            &samples,
            "Data Split",
            "Distribution - Train/Test Split".into(),
            {
                let test = (!tested.is_empty()).then_some(("Test".into(), tested));
                [("Train".into(), train)].into_iter().chain(test).collect()
            },
        ));
    }
    samples.change(&mut folds);
    let label = match test.is_empty() {
        true => "Folds (T=Train, V=Validation)",
        false => "CV Folds (T=Train, V=Validation) + Test Partition",
    };
    let title = format!("Distribution Across {} CV Folds", folds.len());
    let mut bars: Vec<(String, Vec<usize>)> = Vec::new();
    for (fold, (_, [train, validation])) in folds.into_iter().enumerate() {
        bars.extend([
            (format!("T{fold}"), train),
            (format!("V{fold}"), validation),
        ]);
    }
    if !test.is_empty() {
        bars.push(("Test".into(), test));
    }
    Ok(stacks(&samples, label, title, bars))
}

/// One bar for each set of rows, with one segment for each sample.
fn stacks(samples: &Samples, label: &str, title: String, bars: Vec<(String, Vec<usize>)>) -> Chart {
    // One segment for each sample, the smallest target at the bottom.
    let mut series = Vec::new();
    for (at, (_, rows)) in bars.iter().enumerate() {
        let mut from = 0;
        for (rows, color) in samples.by_target(rows) {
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
                names: rows.iter().map(|row| samples.ids[*row].clone()).collect(),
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
    figure(title, 1, vec![panel])
}

/// The targets of the training rows beside those of the validation or test rows. With `highlight`,
/// the rows that the training leaves out stand above the training rows, in a colour of their own.
pub(super) fn targets(mut samples: Samples, folds: &[Fold], highlight: bool) -> Result<Chart> {
    let mut folds = samples.folds(folds);
    let test = samples.rows(Some("test"));
    folds.push((String::new(), [samples.rows(Some("train")), test]));
    let whole = folds.clone();
    samples.change(&mut folds);
    let removed = whole.iter().zip(&folds).map(|((_, whole), (_, kept))| {
        let rows = whole[0].iter().copied();
        samples.of(&Vec::from_iter(rows.filter(|row| !kept[0].contains(row))))
    });
    let mut removed = Vec::from_iter(removed);
    let final_removed = removed.pop().unwrap_or_default();
    let [train, test] = folds
        .pop()
        .expect("the final fit")
        .1
        .map(|rows| samples.of(&rows));
    let mut parts: Vec<(String, &str)> = Vec::new();
    let mut sets: Vec<Vec<f64>> = Vec::new();
    for (fold, (_, sides)) in folds.iter().enumerate() {
        let [train, validation] = sides.each_ref().map(|rows| samples.of(rows));
        parts.push((
            format!("Fold {} - Val (n={})", fold + 1, validation.len()),
            "validation",
        ));
        sets.extend([train, validation]);
    }
    if parts.is_empty() || !test.is_empty() {
        parts.push((format!("Test Partition (n={})", test.len()), "test"));
        sets.extend([train, test]);
        removed.push(final_removed);
    }
    let pairs = sets.len();
    if highlight {
        sets.extend(removed);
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
    let (heights, above) = heights.split_at(pairs);
    for (at, (title, second)) in parts.into_iter().enumerate() {
        let heights = &heights[2 * at..];
        let bars = |side: usize, color: &str, base: Vec<f64>, height: Vec<f64>| {
            let shift = if categorical {
                0.4 * side as f64 - 0.2
            } else {
                0.0
            };
            let x: Vec<f64> = x.iter().map(|x| x + shift).collect();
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
        let floor = vec![0.0; heights[0].len()];
        let mut series = vec![
            bars(0, "train", floor.clone(), heights[0].clone()),
            bars(1, second, floor, heights[1].clone()),
        ];
        if let Some(height) = above.get(at) {
            series.push(bars(0, "excluded", heights[0].clone(), height.clone()));
        }
        panels.push(Panel {
            title,
            x: axis_x.clone(),
            y: axis("Count", None),
            color_scale: None,
            series,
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
