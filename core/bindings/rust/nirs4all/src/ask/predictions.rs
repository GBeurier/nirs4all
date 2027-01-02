//! The predictions of the selected models as tables: one line for each sample and model, a column
//! for each model, or the errors of the models on each sample.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_results::read::Missing;
use dag_ml_results::store::{
    Basis, Column, Evaluation, Fit, FitState, KeepPredictions, Kept, Labels, Partition, Predicted,
    Predictor, RowRole, RunStore, Selection, Target, Unit,
};
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Value};

use super::index::{evaluations, not_independent};
use super::models::label;
use super::question::{Condition, OneOrMore, PredictionsOf};
use super::select::{accepts, Place, Selected};
use super::table::{integers, notes_on, numbers, unit_name, TextCells};
use super::{Results, Rows, ScoreName};
use crate::given_results::{lines_of, sets_of, CLASS_SETS, GUARANTEE};

/// The predictions of a model on a partition, with the lines that the conditions keep.
struct Block {
    place: Place,
    partition: Partition,
    rows: Rows,
    keep: Vec<usize>,
}

/// What a dataset says of its rows, for the unit of the question.
struct Facts<'a> {
    store: &'a RunStore,
    /// The sample of each scan, when its scans make one line.
    joined: Option<Labels>,
    /// The rows that the conditions keep. The others have no line.
    keep: Vec<bool>,
    /// The place of each scan among those of its sample, from 1.
    repetition: Option<Vec<u32>>,
}

/// The conditions that a line must meet, apart from that on its fold.
type Conditions<'q> = Vec<(Key<'q>, &'q Condition)>;

enum Key<'q> {
    Sample,
    Group,
    Metadata(&'q str),
}

/// The conditions of a question. The second part is the one on the fold.
fn conditions(
    asked: &BTreeMap<String, Condition>,
) -> Result<(Conditions<'_>, Option<&Condition>), String> {
    let (mut of_rows, mut of_fold) = (Vec::new(), None);
    for (name, condition) in asked {
        match (name.as_str(), condition) {
            ("fold", _) => of_fold = Some(condition),
            ("sample_ids", _) => of_rows.push((Key::Sample, condition)),
            ("group", _) => of_rows.push((Key::Group, condition)),
            ("metadata", Condition::Members(members)) => {
                let members = members.iter();
                of_rows.extend(members.map(|(name, one)| (Key::Metadata(name), one)));
            }
            ("metadata", _) => {
                return Err("give `metadata` by column: `{\"site\": \"north\"}`".into())
            }
            (name, _) => match name.strip_prefix("metadata.") {
                Some(column) => of_rows.push((Key::Metadata(column), condition)),
                None => {
                    return Err(format!(
                        "predictions are filtered by `sample_ids`, `fold`, `group` and `metadata`, \
                         and not by `{name}`. To choose models, filter the models first"
                    ))
                }
            },
        }
    }
    Ok((of_rows, of_fold))
}

fn cell(column: &Column, row: usize) -> Value {
    match column {
        Column::Number(cells) => json!(Some(cells[row]).filter(|cell| !cell.is_nan())),
        Column::Integer(cells) => json!(cells[row]),
        Column::Bool(cells) => json!(cells[row]),
        Column::Text(labels) => json!(label(labels, row)),
    }
}

impl<'a> Facts<'a> {
    fn of(
        selected: &Selected<'a>,
        place: Place,
        conditions: &Conditions<'_>,
    ) -> Result<Self, String> {
        let store = selected.store(place);
        let samples = &store.samples;
        let column = |name: &str| {
            let found = samples.metadata.iter().find(|(own, _)| own == name);
            found.map(|(_, column)| column).ok_or_else(|| {
                let names = samples.metadata.iter().map(|(name, _)| name.as_str());
                let names = names.collect::<Vec<_>>().join(", ");
                let names = if names.is_empty() {
                    "none".into()
                } else {
                    names
                };
                format!("the dataset has no metadata column `{name}`. Its columns: {names}")
            })
        };
        let rows = samples.names.len();
        let joined = match (selected.scoring.unit(store), &selected.scoring.joining) {
            (Unit::Scan, _) => None,
            (Unit::Sample, Some(joining)) => {
                let names = joining
                    .by
                    .names(samples)
                    .map_err(|missing| missing.to_string())?;
                Some(names.into_owned())
            }
            (Unit::Sample, None) => samples.sample.clone(),
        };
        let repetition = samples
            .sample
            .as_ref()
            .filter(|_| joined.is_none())
            .map(|labels| {
                let mut counts = vec![0; labels.values.len()];
                let numbered = labels.codes.iter().map(|code| {
                    counts.get_mut(*code as usize).map_or(1, |count| {
                        *count += 1;
                        *count
                    })
                });
                numbered.collect()
            });
        let mut facts = Self {
            store,
            joined,
            keep: vec![true; rows],
            repetition,
        };
        // Each row is read once, whatever the number of models.
        for (key, condition) in conditions {
            let column = match key {
                Key::Metadata(name) => Some(column(name)?),
                _ => None,
            };
            let agrees = column.map(|column| facts.agrees(column));
            for row in 0..rows {
                let values = match key {
                    Key::Sample => {
                        let of_sample = facts.joined.as_ref().or(samples.sample.as_ref());
                        let sample = of_sample.and_then(|labels| label(labels, row));
                        vec![json!(sample), json!(samples.names[row])]
                    }
                    Key::Group => {
                        vec![json!(samples
                            .group
                            .as_ref()
                            .and_then(|labels| label(labels, row)))]
                    }
                    Key::Metadata(_) => {
                        let known = column.filter(|_| agrees.as_ref().is_none_or(|own| own[row]));
                        vec![known.map_or(Value::Null, |column| cell(column, row))]
                    }
                };
                facts.keep[row] &= accepts(condition, &values);
            }
        }
        Ok(facts)
    }

    /// Whether the line of each row is kept. That of a joined scan is at the first scan of its
    /// sample.
    fn kept_rows(&self) -> Vec<bool> {
        let Some(joined) = &self.joined else {
            return self.keep.clone();
        };
        let mut samples = HashMap::<u32, bool>::new();
        let rows = joined.codes.iter().zip(&self.keep);
        let rows = rows.map(|(code, keep)| match *code {
            Labels::NONE => *keep,
            code => *samples.entry(code).or_insert(*keep),
        });
        rows.collect()
    }

    /// The rows whose sample has the same value in all its scans. A sample with several sites has
    /// no site.
    fn agrees(&self, column: &Column) -> Vec<bool> {
        let rows = self.store.samples.names.len();
        let Some(joined) = &self.joined else {
            return vec![true; rows];
        };
        let same = |one: usize, other: usize| match column {
            Column::Number(cells) => {
                cells[one] == cells[other] || cells[one].is_nan() && cells[other].is_nan()
            }
            Column::Integer(cells) => cells[one] == cells[other],
            Column::Bool(cells) => cells[one] == cells[other],
            Column::Text(labels) => labels.codes[one] == labels.codes[other],
        };
        // The first row of each sample, and whether the next ones are like it.
        let mut samples = HashMap::<u32, (usize, bool)>::new();
        for (row, code) in joined.codes.iter().enumerate() {
            let sample = samples.entry(*code).or_insert((row, true));
            sample.1 &= same(sample.0, row);
        }
        joined
            .codes
            .iter()
            .map(|code| *code == Labels::NONE || samples[code].1)
            .collect()
    }
}

/// The predictions of one line for each sample: the mean of the folds that predict it several
/// times.
pub fn once(
    selected: &Selected,
    place: Place,
    partition: Partition,
    predictor: Option<Predictor>,
) -> Result<(Rows, Option<Predictor>), String> {
    let rows = selected.rows(place, partition, predictor)?;
    let repeated = rows.places.windows(2).any(|pair| pair[0] == pair[1]);
    if !repeated || predictor.is_some() {
        return Ok((rows, predictor));
    }
    let average = Some(Predictor::Average);
    Ok((selected.rows(place, partition, average)?, average))
}

/// All that the tables read.
struct Predictions<'s, 'a> {
    selected: &'s Selected<'a>,
    /// The predictor of the question.
    asked: Option<&'s str>,
    blocks: Vec<Block>,
    facts: BTreeMap<usize, Facts<'a>>,
    partitions: BTreeSet<Partition>,
    /// The targets of the blocks, by name. Two runs on a dataset have the same ones.
    targets: Vec<&'a Target>,
    /// The mean of the folds took the place of predictions that several folds make.
    averaged: bool,
    notes: Vec<String>,
}

impl<'s, 'a> Predictions<'s, 'a> {
    fn read(
        selected: &'s Selected<'a>,
        asked: &'s PredictionsOf,
        one_line: bool,
    ) -> Result<Self, String> {
        if selected.models.is_empty() {
            return Err("no model is selected: there are no predictions to show".into());
        }
        let partitions = asked.partition.as_ref().map(|names| {
            let names = names.to_vec();
            names
                .iter()
                .map(|name| name.parse::<Partition>())
                .collect::<Result<Vec<_>, _>>()
        });
        let partitions = partitions.transpose()?.filter(|all| !all.is_empty());
        let (of_rows, of_fold) = conditions(&asked.conditions)?;
        let mut facts = BTreeMap::new();
        for store in selected.stores() {
            facts.insert(
                store,
                Facts::of(selected, Place { store, model: 0 }, &of_rows)?,
            );
        }
        let mut blocks: Vec<Block> = Vec::new();
        let mut missing = Vec::<(Place, String)>::new();
        let mut averaged = false;
        for place in selected.models.iter().copied() {
            let store = selected.store(place);
            let folds = of_fold.map(|condition| {
                let folds = store.folds.iter();
                folds
                    .map(|fold| accepts(condition, &[json!(fold.name)]))
                    .collect::<Vec<_>>()
            });
            let usual = [selected.usual_score(place).partition];
            for partition in partitions.as_deref().unwrap_or(&usual).iter().copied() {
                let found = asked.predictor.as_deref().map(|text| store.predictor(text));
                let found = found.transpose().and_then(|predictor| match one_line {
                    true => once(selected, place, partition, predictor),
                    false => Ok((selected.rows(place, partition, predictor)?, predictor)),
                });
                let (rows, used) = match found {
                    Ok(found) => found,
                    Err(reason) => {
                        missing.push((place, reason));
                        continue;
                    }
                };
                averaged |= asked.predictor.is_none() && used == Some(Predictor::Average);
                let kept = &facts[&place.store].keep;
                let keep = (0..rows.names.len()).filter(|at| {
                    let in_fold = folds.as_ref().is_none_or(|folds| {
                        let fold = rows.fold.as_ref().map(|fold| fold[*at] as usize);
                        fold.and_then(|fold| folds.get(fold).copied())
                            .unwrap_or(false)
                    });
                    in_fold && kept[rows.places[*at] as usize]
                });
                let keep = keep.collect();
                blocks.push(Block {
                    place,
                    partition,
                    rows,
                    keep,
                });
            }
        }
        if blocks.is_empty() {
            return Err(missing.swap_remove(0).1);
        }
        let mut targets: Vec<&'a Target> = Vec::new();
        for block in &blocks {
            for target in targets_of(selected, block.place)? {
                match targets.iter().find(|own| own.name == target.name) {
                    None => targets.push(target),
                    Some(own) if own.classes.is_some() != target.classes.is_some() => {
                        return Err(format!(
                            "some of these models predict classes of `{}` and others numbers: ask \
                             for each of them apart",
                            target.name
                        ))
                    }
                    Some(_) => {}
                }
            }
        }
        let partitions = blocks
            .iter()
            .map(|block| block.partition)
            .collect::<BTreeSet<_>>();
        let mut notes = notes_on(selected, &partitions);
        if averaged {
            notes.push(
                "the folds predict a sample several times: its line is the mean of these \
                 predictions"
                    .into(),
            );
        }
        let calibrated = |facts: &Facts| {
            let extra = &facts.store.run.extra;
            facts.joined.is_some()
                && [CLASS_SETS, GUARANTEE]
                    .iter()
                    .any(|own| extra.contains_key(*own))
        };
        if facts.values().any(calibrated) {
            notes.push(
                "the intervals and the sets of classes are those of each scan, and a line is here \
                 a whole sample: ask for the unit `scan` to see them"
                    .into(),
            );
        }
        let mut reasons = BTreeMap::<String, Vec<&str>>::new();
        for (place, reason) in &missing {
            let names = reasons.entry(reason.clone()).or_default();
            names.push(&selected.model(*place).id);
        }
        for (reason, models) in reasons {
            let shown = models[..models.len().min(3)].join(", ");
            let others = match models.len() {
                0..=3 => String::new(),
                count => format!(" and {} others", count - 3),
            };
            notes.push(format!("no predictions of {shown}{others}: {reason}"));
        }
        Ok(Self {
            selected,
            asked: asked.predictor.as_deref(),
            blocks,
            facts,
            partitions,
            targets,
            averaged,
            notes,
        })
    }

    fn lines(&self) -> impl Iterator<Item = (&Block, usize)> + Clone + '_ {
        self.blocks
            .iter()
            .flat_map(|block| block.keep.iter().map(move |at| (block, *at)))
    }

    fn texts<'b>(&'b self, text: impl Fn(&'b Block, usize) -> Option<&'b str>) -> TextCells {
        let mut cells = TextCells::default();
        for (block, at) in self.lines() {
            cells.push(text(block, at));
        }
        cells
    }

    /// The name of a column: with the target when there are several.
    fn named(&self, name: &str, target: &Target) -> String {
        match self.targets.len() {
            1 => name.into(),
            _ => format!("{name}.{}", target.name),
        }
    }

    /// The position of a target in the rows of each block, and the target of its own run, whose
    /// numbers of classes are those of its predictions.
    fn places_of(&self, name: &str) -> Vec<Option<(usize, usize, &'a Target)>> {
        let blocks = self.blocks.iter().map(|block| {
            let model = self.selected.model(block.place);
            let output = self.selected.output(block.place).ok()?;
            let all = &self.selected.store(block.place).samples.targets;
            let own = &model.outputs.get(output as usize)?.targets;
            let at = own.iter().position(|at| all[*at as usize].name == name)?;
            Some((at, own.len(), &all[own[at] as usize]))
        });
        blocks.collect()
    }

    /// The values of a target on each line, as numbers or as the names of its classes.
    fn values(
        &self,
        target: &Target,
        value: impl Fn(&Block, usize) -> Option<f64>,
    ) -> Option<Column> {
        let places = self.places_of(&target.name);
        let lines = || {
            let blocks = self.blocks.iter().zip(&places);
            blocks.flat_map(|(block, place)| block.keep.iter().map(move |at| (block, *at, *place)))
        };
        if target.classes.is_some() {
            let mut cells = TextCells::default();
            for (block, at, place) in lines() {
                let name = place.and_then(|(column, width, own)| {
                    let class = value(block, at * width + column)?;
                    own.classes
                        .as_ref()?
                        .get(class as usize)
                        .map(String::as_str)
                });
                cells.push(name);
            }
            return cells.has_text().then(|| cells.column());
        }
        let cells = lines().map(|(block, at, place)| {
            let value = place.and_then(|(column, width, _)| value(block, at * width + column));
            value.unwrap_or(f64::NAN)
        });
        let cells = cells.collect::<Vec<_>>();
        cells
            .iter()
            .any(|cell| !cell.is_nan())
            .then(|| numbers(cells))
    }

    /// The values that the dataset gives to the rows, when their scans agree.
    fn of_dataset(&self, column: impl Fn(&'a RunStore) -> Option<&'a Column>) -> Column {
        let columns = self.facts.iter().map(|(store, facts)| {
            let found = column(facts.store).map(|column| (column, facts.agrees(column)));
            (*store, found)
        });
        let columns = columns.collect::<HashMap<_, _>>();
        let cells = || {
            let blocks = self
                .blocks
                .iter()
                .map(|block| (block, &columns[&block.place.store]));
            blocks.flat_map(|(block, found)| {
                block.keep.iter().map(move |at| {
                    let row = block.rows.places[*at] as usize;
                    let found = found.as_ref().filter(|(_, agrees)| agrees[row]);
                    found.map(|(column, _)| (*column, row))
                })
            })
        };
        let known = || columns.values().flatten().map(|(column, _)| *column);
        if known().all(|column| matches!(column, Column::Number(_))) {
            return numbers(cells().map(|cell| match cell {
                Some((Column::Number(values), row)) => values[row],
                _ => f64::NAN,
            }));
        }
        if known().all(|column| matches!(column, Column::Integer(_))) {
            return integers(cells().map(|cell| match cell {
                Some((Column::Integer(values), row)) => values[row],
                _ => None,
            }));
        }
        if known().all(|column| matches!(column, Column::Bool(_))) {
            let values = cells().map(|cell| match cell {
                Some((Column::Bool(values), row)) => values[row],
                _ => None,
            });
            return Column::Bool(values.collect());
        }
        let mut texts = TextCells::default();
        for found in cells() {
            match found {
                Some((Column::Text(labels), row)) => texts.push(label(labels, row)),
                Some((column, row)) => match cell(column, row) {
                    Value::Null => texts.push(None),
                    value => texts.push(Some(&value.to_string())),
                },
                None => texts.push(None),
            }
        }
        texts.column()
    }

    /// The columns that say which line it is.
    fn identity(&self) -> Vec<(String, Column)> {
        let store = |block: &Block| self.facts[&block.place.store].store;
        let mut columns = Vec::new();
        let sample = self.texts(|block, at| {
            let facts = &self.facts[&block.place.store];
            let labels = facts
                .store
                .samples
                .sample
                .as_ref()
                .filter(|_| facts.joined.is_none());
            let sample = labels.and_then(|labels| label(labels, block.rows.places[at] as usize));
            Some(sample.unwrap_or(&block.rows.names[at]))
        });
        columns.push(("sample_ids".into(), sample.column()));
        if self.facts.values().any(|facts| facts.repetition.is_some()) {
            let scans = self.texts(|block, at| Some(&block.rows.names[at]));
            columns.push(("scan_ids".into(), scans.column()));
        }
        let positions = self
            .lines()
            .map(|(block, at)| Some(i64::from(block.rows.places[at])));
        columns.push(("positions".into(), integers(positions)));
        if self.partitions.len() > 1 {
            let mut cells = TextCells::default();
            let words = self.partitions.iter().map(|one| (*one, one.to_string()));
            let words = words.collect::<BTreeMap<_, _>>();
            for (block, _) in self.lines() {
                cells.push(Some(&words[&block.partition]));
            }
            columns.push(("partition".into(), cells.column()));
        }
        if self.blocks.iter().any(|block| block.rows.fold.is_some()) {
            let folds = self.texts(|block, at| {
                let fold = block.rows.fold.as_ref()?[at] as usize;
                Some(store(block).folds.get(fold)?.name.as_str())
            });
            columns.push(("fold".into(), folds.column()));
        }
        if self
            .facts
            .values()
            .any(|facts| facts.store.samples.group.is_some())
        {
            let groups = self.facts.iter().map(|(store, facts)| {
                let labels = facts.store.samples.group.clone();
                let column = labels.map(Column::Text);
                (*store, column.map(|column| (facts.agrees(&column), column)))
            });
            let groups = groups.collect::<HashMap<_, _>>();
            let mut cells = TextCells::default();
            for (block, at) in self.lines() {
                let row = block.rows.places[at] as usize;
                let found = groups[&block.place.store]
                    .as_ref()
                    .filter(|(agrees, _)| agrees[row]);
                cells.push(match found {
                    Some((_, Column::Text(labels))) => label(labels, row),
                    _ => None,
                });
            }
            columns.push(("group".into(), cells.column()));
        }
        if self.facts.values().any(|facts| facts.repetition.is_some()) {
            let numbers = self.lines().map(|(block, at)| {
                let repetition = self.facts[&block.place.store].repetition.as_ref()?;
                Some(i64::from(repetition[block.rows.places[at] as usize]))
            });
            columns.push(("repetition".into(), integers(numbers)));
        }
        type Counts = fn(&Rows) -> Option<&Vec<u32>>;
        let counts: [(&str, Counts); 2] = [
            ("n_scans", |rows| rows.n_scans.as_ref()),
            ("n_excluded", |rows| rows.n_excluded.as_ref()),
        ];
        for (name, of) in counts {
            if self.blocks.iter().any(|block| of(&block.rows).is_some()) {
                let cells = self
                    .lines()
                    .map(|(block, at)| of(&block.rows).map(|counts| i64::from(counts[at])));
                columns.push((name.into(), integers(cells)));
            }
        }
        columns
    }

    fn metadata(&self) -> Vec<(String, Column)> {
        let mut names: Vec<&'a str> = Vec::new();
        for facts in self.facts.values() {
            for (name, _) in &facts.store.samples.metadata {
                if !names.contains(&name.as_str()) {
                    names.push(name);
                }
            }
        }
        let columns = names.into_iter().map(|name| {
            let of = |store: &'a RunStore| {
                let found = store.samples.metadata.iter().find(|(own, _)| own == name);
                found.map(|(_, column)| column)
            };
            (format!("metadata.{name}"), self.of_dataset(of))
        });
        columns.collect()
    }

    /// The predictor that was asked, by this question or when the model predicted new rows.
    fn asked_of(&self, place: Place) -> Option<&str> {
        let of_rows = self.selected.store(place).run.extra.get("predictor");
        self.asked.or(of_rows.and_then(Value::as_str))
    }

    fn long(&self) -> Table {
        let mut columns = Vec::new();
        let several = self
            .blocks
            .iter()
            .any(|block| block.place != self.blocks[0].place);
        if several {
            let models = self.texts(|block, _| Some(&self.selected.model(block.place).id));
            columns.push(("model".into(), models.column()));
        }
        columns.extend(self.identity());
        let predictors = self.texts(|block, _| self.asked_of(block.place));
        if predictors.has_text() {
            columns.push(("predictor".into(), predictors.column()));
        }
        for target in &self.targets {
            if let Some(column) = self.values(target, measured) {
                columns.push((self.named("measured", target), column));
            }
            if let Some(column) = self.values(target, predicted) {
                columns.push((self.named("predicted", target), column));
            }
            if target.classes.is_none() {
                let residual =
                    |block: &Block, cell| Some(predicted(block, cell)? - measured(block, cell)?);
                if let Some(column) = self.values(target, residual) {
                    columns.push((self.named("residual", target), column));
                }
            }
        }
        columns.extend(self.probabilities());
        columns.extend(self.intervals());
        columns.extend(self.metadata());
        Table {
            name: "predictions".into(),
            columns,
            rows: self.lines().count(),
            notes: self.notes.clone(),
        }
    }

    /// A column for each class of the target. A model gives 0 to a class that its training rows did not
    /// have. Two runs can number the classes in another order.
    fn probabilities(&self) -> Vec<(String, Column)> {
        let Some(target) = self.targets.iter().find(|target| target.classes.is_some()) else {
            return Vec::new();
        };
        let places = self.places_of(&target.name);
        let known = places
            .iter()
            .map(|place| place.and_then(|(_, _, own)| own.classes.as_ref()));
        let known = known.collect::<Vec<_>>();
        let classes = self.blocks.iter().zip(&known).map(|(block, names)| {
            let columns = block
                .rows
                .probabilities
                .iter()
                .flat_map(|one| one.classes.iter());
            let names = columns.map(|class| {
                names
                    .and_then(|names| names.get(*class as usize))
                    .map(String::as_str)
            });
            names.collect::<Vec<_>>()
        });
        let classes = classes.collect::<Vec<_>>();
        // In the order of the dataset, then those that only another run has.
        let mut names = target
            .classes
            .iter()
            .flatten()
            .map(String::as_str)
            .collect::<Vec<_>>();
        for name in classes.iter().flatten().flatten() {
            if !names.contains(name) {
                names.push(name);
            }
        }
        if classes.iter().all(Vec::is_empty) {
            return Vec::new();
        }
        let columns = names.into_iter().map(|name| {
            let mut cells = Vec::new();
            for ((block, classes), known) in self.blocks.iter().zip(&classes).zip(&known) {
                let column = classes.iter().position(|one| *one == Some(name));
                let has = known.is_some_and(|known| known.iter().any(|one| one == name));
                let found = block.rows.probabilities.as_ref();
                cells.extend(block.keep.iter().map(|at| match (found, column) {
                    (Some(found), Some(column)) => found.values[*at][column],
                    (Some(_), None) if has => 0.0,
                    _ => f64::NAN,
                }));
            }
            (format!("probability.{name}"), numbers(cells))
        });
        columns.collect()
    }

    fn intervals(&self) -> Vec<(String, Column)> {
        let mut columns = Vec::new();
        for coverage in self.coverages() {
            for target in &self.targets {
                for (side, upper) in [("lower", false), ("upper", true)] {
                    let limit = |block: &Block, cell: usize| {
                        let mut own = block.rows.intervals.iter();
                        let own = own.find(|own| own.coverage == coverage)?;
                        let limits = if upper { &own.upper } else { &own.lower };
                        Some(limits.values()[cell])
                    };
                    if let Some(column) = self.values(target, limit) {
                        let name = self.named(&format!("{side}.{coverage}"), target);
                        columns.push((name, column));
                    }
                }
            }
        }
        columns
    }

    /// The classes that a calibration accepts on each line.
    fn class_sets(&self) -> Option<Value> {
        let facts = &self.facts[&self.blocks[0].place.store];
        let sets = facts.store.run.extra.get(CLASS_SETS);
        let sets = sets.filter(|_| facts.joined.is_none())?;
        let rows = facts.store.evaluations.first()?.rows.iter().zip(0..);
        let places = rows.collect::<HashMap<_, usize>>();
        let lines = self.lines();
        let lines = lines.map(|(block, at)| places.get(&block.rows.places[at]).copied());
        Some(sets_of(sets, &lines.collect::<Option<Vec<_>>>()?))
    }

    fn coverages(&self) -> Vec<f64> {
        let intervals = self.blocks.iter().flat_map(|block| &block.rows.intervals);
        let mut coverages = intervals.map(|one| one.coverage).collect::<Vec<_>>();
        coverages.sort_by(f64::total_cmp);
        coverages.dedup();
        coverages
    }

    /// One line for each sample of each partition, and a column for each model.
    fn wide(&self) -> Result<Table, String> {
        let datasets = self
            .blocks
            .iter()
            .map(|block| block.place)
            .collect::<Vec<_>>();
        let datasets = self.selected.datasets(&datasets);
        if datasets.len() > 1 {
            return Err(format!(
                "a column for each model needs the same samples, and these models are of {} \
                 datasets ({}): filter one `dataset`, or take the layout `long`",
                datasets.len(),
                datasets.join(", ")
            ));
        }
        // The first block that has a sample describes it.
        let mut lines = HashMap::<(Partition, &str), usize>::new();
        let mut first = Vec::new();
        let mut of_blocks = Vec::with_capacity(self.blocks.len());
        for (number, block) in self.blocks.iter().enumerate() {
            let own = block.keep.iter().enumerate().map(|(at, row)| {
                let key = (block.partition, block.rows.names[*row].as_str());
                *lines.entry(key).or_insert_with(|| {
                    first.push((block.partition, block.rows.places[*row], number, at));
                    first.len() - 1
                })
            });
            of_blocks.push(own.collect::<Vec<_>>());
        }
        let mut order = (0..first.len()).collect::<Vec<_>>();
        order.sort_by_key(|line| (first[*line].0, first[*line].1));
        let mut place = vec![0; order.len()];
        order
            .iter()
            .enumerate()
            .for_each(|(at, line)| place[*line] = at);

        // The long columns of the lines that come first, then a column for each model.
        let mut starts = Vec::with_capacity(self.blocks.len());
        let mut start = 0;
        for block in &self.blocks {
            starts.push(start);
            start += block.keep.len();
        }
        let described = order
            .iter()
            .map(|line| starts[first[*line].2] + first[*line].3);
        let described = described.collect::<Vec<_>>();
        let pick = |(name, column): (String, Column)| (name, at(&column, &described));
        // Each model has its own folds and its own outlying scans.
        let own = ["fold", "n_scans", "n_excluded"];
        let identity = self.identity().into_iter();
        let identity = identity.filter(|(name, _)| !own.contains(&name.as_str()));
        let mut columns = identity.map(pick).collect::<Vec<_>>();
        for target in &self.targets {
            if let Some(column) = self.values(target, measured) {
                columns.push(pick((self.named("measured", target), column)));
            }
        }
        let mut models = self
            .blocks
            .iter()
            .map(|block| block.place)
            .collect::<Vec<_>>();
        let mut seen = BTreeSet::new();
        models.retain(|place| seen.insert(*place));
        for target in &self.targets {
            let Some(column) = self.values(target, predicted) else {
                continue;
            };
            for model in &models {
                let mut from = vec![usize::MAX; order.len()];
                for (number, block) in self.blocks.iter().enumerate() {
                    if block.place == *model {
                        for (at, line) in of_blocks[number].iter().enumerate() {
                            from[place[*line]] = starts[number] + at;
                        }
                    }
                }
                let id = &self.selected.model(*model).id;
                let name = self.named(&format!("predicted.{id}"), target);
                columns.push((name, at(&column, &from)));
            }
        }
        columns.extend(self.metadata().into_iter().map(pick));
        Ok(Table {
            name: "predictions".into(),
            columns,
            rows: order.len(),
            notes: self.notes.clone(),
        })
    }

    fn record(&self) -> Value {
        let first = self.blocks[0].place;
        let (store, model) = (self.selected.store(first), self.selected.model(first));
        let one_model = self.blocks.iter().all(|block| block.place == first);
        let one_run = self
            .blocks
            .iter()
            .all(|block| block.place.store == first.store);
        let partitions = self
            .partitions
            .iter()
            .map(Partition::to_string)
            .collect::<Vec<_>>();
        let of_folds =
            |partition: &Partition| matches!(partition, Partition::Cv | Partition::Validation);
        let of_folds = self.partitions.iter().filter(|one| of_folds(one)).count();
        let predictor = self.asked_of(first).or(match of_folds {
            0 => Some("refit"),
            _ if of_folds < self.partitions.len() => None,
            _ if self.averaged => Some("average"),
            _ => Some("folds"),
        });
        let targets = self.targets.iter().map(
            |target| json!({"name": target.name, "unit": target.unit, "classes": target.classes}),
        );
        let of_classes = self.targets.iter().find(|target| target.classes.is_some());
        let mut told = BTreeSet::new();
        let unpredicted = self.blocks.iter().flat_map(|block| {
            block
                .rows
                .unpredicted
                .iter()
                .map(|(name, reason)| (block.place, name, reason))
        });
        let unpredicted =
            unpredicted
                .filter(|one| told.insert(*one))
                .map(|(place, name, reason)| {
                    let mut line = json!({"sample_id": name, "reason": reason});
                    if !one_model {
                        line["model"] = json!(self.selected.model(place).id);
                    }
                    line
                });
        let unpredicted = unpredicted.collect::<Vec<_>>();
        let shared = not_independent(store, &self.selected.scoring.scans(store));
        let shared = shared
            .iter()
            .filter(|(partition, _)| self.partitions.contains(partition));
        let intervals = self.coverages();
        let guarantee = store.run.extra.get(GUARANTEE);
        let intervals = intervals
            .iter()
            .map(|coverage| json!({"coverage": coverage, "guarantee": guarantee}));
        json!({
            "model": one_model.then_some(&model.id),
            "partition": match &partitions[..] { [one] => json!(one), all => json!(all) },
            "predictor": predictor,
            "unit": unit_name(self.selected.scoring.unit(store)),
            "task": store.run.task,
            "targets": targets.collect::<Vec<_>>(),
            "classes": of_classes.and_then(|target| target.classes.as_ref()),
            "other_classes": of_classes.map(|target| other_classes(store, target)),
            "dataset": store.run.dataset,
            "run": one_run.then_some(&store.run.id),
            "unpredicted": unpredicted,
            "intervals": intervals.collect::<Vec<_>>(),
            "class_sets": self.class_sets().filter(|_| one_run),
            "not_independent": shared.map(|(_, text)| text).collect::<Vec<_>>(),
        })
    }
}

/// The targets that the lines of a model show: the one that the question names, or all those of
/// its output.
fn targets_of<'a>(selected: &Selected<'a>, place: Place) -> Result<Vec<&'a Target>, String> {
    let all = &selected.store(place).samples.targets;
    let only = selected.target(place)?;
    let output = selected.output(place)? as usize;
    let Some(output) = selected.model(place).outputs.get(output) else {
        return Ok(all.iter().collect());
    };
    let own = output.targets.iter().zip(0..);
    let own = own.filter(|(_, at)| only.is_none_or(|only| only == *at));
    Ok(own.map(|(target, _)| &all[*target as usize]).collect())
}

/// The classes that no training row has: a model cannot predict them.
fn other_classes<'a>(store: &'a RunStore, target: &Target) -> Vec<&'a str> {
    let samples = &store.samples;
    let Some(column) = samples
        .targets
        .iter()
        .position(|own| own.name == target.name)
    else {
        return Vec::new();
    };
    if !samples.role.contains(&RowRole::Train) {
        return Vec::new();
    }
    let (own, width) = (&samples.targets[column], samples.targets.len());
    let mut learned = BTreeSet::new();
    let mut others = BTreeSet::new();
    for (row, role) in samples.role.iter().enumerate() {
        let known = samples
            .mask
            .as_ref()
            .is_none_or(|mask| mask[row * width + column]);
        if known {
            let class = samples.measured.values()[row * width + column] as usize;
            match role {
                RowRole::Train => learned.insert(class),
                _ => others.insert(class),
            };
        }
    }
    let names = own.classes.as_deref().unwrap_or_default();
    others
        .difference(&learned)
        .filter_map(|class| names.get(*class))
        .map(String::as_str)
        .collect()
}

fn measured(block: &Block, cell: usize) -> Option<f64> {
    let known = block.rows.mask.as_ref().is_none_or(|mask| mask[cell]);
    known
        .then(|| block.rows.measured.values().get(cell).copied())
        .flatten()
}

fn predicted(block: &Block, cell: usize) -> Option<f64> {
    let value = block.rows.predicted.values().get(cell).copied();
    value.filter(|value| !value.is_nan())
}

/// These rows of a column. A row that it does not have is an empty cell.
fn at(column: &Column, rows: &[usize]) -> Column {
    match column {
        Column::Number(cells) => numbers(
            rows.iter()
                .map(|row| cells.get(*row).copied().unwrap_or(f64::NAN)),
        ),
        Column::Integer(cells) => integers(rows.iter().map(|row| *cells.get(*row)?)),
        Column::Bool(cells) => Column::Bool(rows.iter().map(|row| *cells.get(*row)?).collect()),
        Column::Text(labels) => {
            let codes = rows.iter().map(|row| labels.codes.get(*row).copied());
            Column::Text(Labels {
                values: labels.values.clone(),
                codes: codes.map(|code| code.unwrap_or(Labels::NONE)).collect(),
            })
        }
    }
}

/// The table `predictions`.
pub fn predictions(selected: &Selected, asked: &PredictionsOf) -> Result<Answer, String> {
    let wide = match asked.layout.as_deref() {
        None | Some("long") => false,
        Some("wide") => true,
        Some(other) => {
            return Err(format!(
                "`{other}` is no layout: `long` has a line for each sample and model, `wide` a \
                 column for each model"
            ))
        }
    };
    let found = Predictions::read(selected, asked, wide)?;
    let table = if wide { found.wide()? } else { found.long() };
    Ok(Answer {
        record: found.record(),
        tables: vec![table],
        ..Answer::default()
    })
}

/// What a question keeps of the predictions of each model.
struct Lines<'q> {
    predictor: Option<&'q str>,
    partitions: &'q [Partition],
    of_rows: Conditions<'q>,
    of_fold: Option<&'q Condition>,
}

/// The results with these partitions of the selected models alone, and with the lines that the
/// conditions keep, and the places of these models. The folds, the scans and the measured values
/// of each run stay, so that a score is made as the one of the run. `sealed` results have the list
/// of their scores.
pub fn kept(
    selected: &Selected,
    asked: &PredictionsOf,
    partitions: &[Partition],
    sealed: bool,
) -> Result<(Results, Vec<Value>), String> {
    let (of_rows, of_fold) = conditions(&asked.conditions)?;
    let lines = Lines {
        predictor: asked.predictor.as_deref(),
        partitions,
        of_rows,
        of_fold,
    };
    let (mut stores, mut first, mut reasons) = (Vec::new(), BTreeMap::new(), Vec::new());
    let mut count = 0;
    for store in selected.stores() {
        let mut made = lines.of_run(selected, store, &mut reasons)?;
        if sealed {
            made.seal();
        }
        first.insert(store, count);
        count += made.models.len();
        stores.push(Arc::new(made));
    }
    if stores.iter().all(|store| store.evaluations.is_empty()) {
        let place = *selected.models.first().ok_or("no model is selected")?;
        if let Some(reason) = reasons.into_iter().next() {
            return Err(reason);
        }
        for partition in partitions {
            selected.rows(place, *partition, None)?;
        }
        let names = asked.conditions.keys().map(String::as_str);
        return Err(format!(
            "no prediction meets the conditions on `{}`",
            names.collect::<Vec<_>>().join("`, `")
        ));
    }
    let places = selected.models.iter();
    let places = places.map(|place| json!(first[&place.store] + place.model as usize));
    let places = places.collect();
    let results = Results {
        stores,
        ..Results::default()
    };
    Ok((results, places))
}

impl Lines<'_> {
    fn of_run(
        &self,
        selected: &Selected,
        number: usize,
        reasons: &mut Vec<String>,
    ) -> Result<RunStore, String> {
        let places = selected.models.iter().copied();
        let places = places.filter(|place| place.store == number);
        let mut places = places.collect::<Vec<_>>();
        places.sort_unstable();
        let facts = Facts::of(selected, places[0], &self.of_rows)?;
        let (store, rows) = (facts.store, facts.kept_rows());
        let folds = store.folds.iter();
        let folds = folds.map(|fold| {
            let accepted = |condition| accepts(condition, &[json!(fold.name)]);
            self.of_fold.is_none_or(accepted)
        });
        let folds = folds.collect::<Vec<_>>();
        let mut evaluations = Vec::new();
        for place in &places {
            match self.of_model(selected, *place, &rows, &folds) {
                Ok(found) => evaluations.extend(found),
                Err(reason) => reasons.push(reason),
            }
        }
        // A fold that predicts none of these lines is not missing when it failed.
        let asked = store.folds.iter().zip(folds).map(|(fold, accepted)| {
            accepted && fold.predicted.iter().any(|row| rows[*row as usize])
        });
        let asked = asked.collect::<Vec<_>>();
        let mut fits = store.fits.clone();
        let mut trained = BTreeSet::new();
        for fit in &mut fits {
            let Some(fold) = fit.fold.filter(|fold| !asked[*fold as usize]) else {
                continue;
            };
            fit.state = FitState::Completed;
            trained.insert((fit.model, fold));
        }
        for place in &places {
            let others = (0..asked.len()).filter(|fold| !asked[*fold]);
            for fold in others.map(|fold| fold as u32) {
                if !trained.contains(&(place.model, fold)) {
                    fits.push(Fit {
                        model: place.model,
                        fold: Some(fold),
                        ..Fit::default()
                    });
                }
            }
        }
        fits.sort_by_key(|fit| (fit.model, fit.fold.is_none(), fit.fold));
        let usual = selected.usual_score(places[0]);
        let own = self.partitions.contains(&usual.partition);
        let score = ScoreName {
            partition: if own {
                usual.partition
            } else {
                self.partitions[0]
            },
            basis: Basis::Pooled,
            metric: usual.metric.clone(),
        };
        let mut run = store.run.clone();
        run.keep_predictions = KeepPredictions::All;
        // They follow the lines of the whole run.
        run.extra.remove(CLASS_SETS);
        Ok(RunStore {
            run,
            samples: store.samples.clone(),
            folds: store.folds.clone(),
            models: store.models.clone(),
            fits,
            evaluations,
            scores: Vec::new(),
            selection: Some(Selection {
                objective: selected.objective(&score),
                score: score.to_string(),
                unit: store.unit(),
                scales: store.selection.as_ref().and_then(|one| one.scales.clone()),
                ..Selection::default()
            }),
            searches: store.searches.clone(),
            failures: store.failures.clone(),
            source: store.source.clone(),
        })
    }

    fn of_model(
        &self,
        selected: &Selected,
        place: Place,
        rows: &[bool],
        folds: &[bool],
    ) -> Result<Vec<Evaluation>, String> {
        let store = selected.store(place);
        let predictor = self.predictor.map(|text| store.predictor(text));
        let predictor = predictor.transpose()?;
        let mut found = Vec::new();
        if let Some(Predictor::Average | Predictor::WeightedAverage) = predictor {
            for partition in self.partitions {
                let all = selected.rows(place, *partition, predictor)?;
                // A mean of the folds is of none of them.
                let kept = |at: &usize| self.of_fold.is_none() && rows[all.places[*at] as usize];
                let at = (0..all.places.len()).filter(kept).collect::<Vec<_>>();
                if at.is_empty() {
                    continue;
                }
                let whole = Predicted {
                    values: all.predicted,
                    probabilities: all.probabilities,
                    intervals: all.intervals,
                };
                found.push(Evaluation {
                    model: place.model,
                    output: selected.output(place)?,
                    predictor: Predictor::External,
                    partition: *partition,
                    rows: at.iter().map(|at| all.places[*at]).collect(),
                    predicted: Kept::Here(Arc::new(lines_of(&whole, &at))),
                    ..Evaluation::default()
                });
            }
            found.sort_by_key(|one| one.partition);
            return Ok(found);
        }
        let first = store
            .evaluations
            .partition_point(|one| one.model < place.model);
        for (number, one) in (first..).zip(evaluations(store, place.model)) {
            let fold = match one.predictor {
                Predictor::Fold(fold) => Some(fold as usize),
                _ => None,
            };
            let wanted = self.partitions.contains(&one.partition)
                && predictor.is_none_or(|predictor| predictor == one.predictor)
                && (self.of_fold.is_none() || fold.is_some_and(|fold| folds[fold]));
            if !wanted {
                continue;
            }
            // On the training rows, a fold answers for those that it learned.
            let own = fold.filter(|_| predictor.is_some() && one.partition == Partition::Train);
            let learned = own.map(|fold| store.folds[fold].learned.iter().collect::<BTreeSet<_>>());
            let is_kept = |row: &u32| {
                rows[*row as usize] && learned.as_ref().is_none_or(|all| all.contains(row))
            };
            let at = (0..one.rows.len()).filter(|at| is_kept(&one.rows[*at]));
            let at = at.collect::<Vec<_>>();
            let unpredicted = one.unpredicted.iter().filter(|(row, _)| is_kept(row));
            let unpredicted = unpredicted.cloned().collect::<Vec<_>>();
            if at.is_empty() && unpredicted.is_empty() {
                continue;
            }
            let predicted = match store.block(number) {
                _ if at.len() == one.rows.len() => one.predicted.clone(),
                Ok(all) => Kept::Here(Arc::new(lines_of(&all, &at))),
                Err(Missing::NotKept) => Kept::Dropped,
                Err(missing) => return Err(missing.to_string()),
            };
            found.push(Evaluation {
                predictor: match (predictor, fold) {
                    (Some(_), Some(_)) => Predictor::External,
                    _ => one.predictor,
                },
                rows: at.iter().map(|at| one.rows[*at]).collect(),
                measured: one.measured.as_ref().map(|all| all.at(at.iter().copied())),
                predicted,
                unpredicted,
                ..*one
            });
        }
        Ok(found)
    }
}

/// The errors that the models make on a sample.
#[derive(Clone, Default)]
struct Errors {
    n: u32,
    mean: f64,
    squares: f64,
    min: f64,
    max: f64,
    absolute: f64,
    wrong: i64,
}

impl Errors {
    fn add(&mut self, error: f64) {
        self.n += 1;
        let before = error - self.mean;
        self.mean += before / f64::from(self.n);
        self.squares += before * (error - self.mean);
        self.min = if self.n == 1 {
            error
        } else {
            self.min.min(error)
        };
        self.max = if self.n == 1 {
            error
        } else {
            self.max.max(error)
        };
        self.absolute += error.abs();
        self.wrong += i64::from(error != 0.0);
    }
}

/// One line for each sample: its errors, predicted minus measured, over the selected models.
pub fn sample_errors(selected: &Selected, partition: Option<&str>) -> Result<Answer, String> {
    let asked = PredictionsOf {
        partition: partition.map(|name| OneOrMore::One(name.into())),
        ..PredictionsOf::default()
    };
    let found = Predictions::read(selected, &asked, true)?;
    let places = found
        .blocks
        .iter()
        .map(|block| block.place)
        .collect::<Vec<_>>();
    let datasets = selected.datasets(&places);
    if datasets.len() > 1 {
        return Err(format!(
            "these models are of several datasets ({}): filter one `dataset`",
            datasets.join(", ")
        ));
    }
    let [target] = &found.targets[..] else {
        let names = found.targets.iter().map(|target| target.name.as_str());
        return Err(format!(
            "the models predict several targets ({}): choose one with `score_on(target=...)`",
            names.collect::<Vec<_>>().join(", ")
        ));
    };
    let of_target = found.places_of(&target.name);
    // By position, then by name: a dataset has the same order in all its runs.
    let mut samples = BTreeMap::<(u32, &str), (Option<(f64, &Target)>, Errors)>::new();
    for (block, place) in found.blocks.iter().zip(&of_target) {
        let Some((column, width, own)) = *place else {
            continue;
        };
        for at in &block.keep {
            let cell = at * width + column;
            let Some((value, truth)) = predicted(block, cell).zip(measured(block, cell)) else {
                continue;
            };
            let key = (block.rows.places[*at], block.rows.names[*at].as_str());
            let sample = samples.entry(key).or_default();
            sample.0.get_or_insert((truth, own));
            sample.1.add(value - truth);
        }
    }
    if samples.is_empty() {
        return Err("no predicted sample has a measured value".into());
    }
    let classes = target.classes.is_some();
    let (mut names, mut truths) = (TextCells::default(), TextCells::default());
    for ((_, name), (truth, _)) in &samples {
        names.push(Some(name));
        if let Some((truth, own)) = truth.filter(|_| classes) {
            let classes = own.classes.as_deref().unwrap_or_default();
            truths.push(classes.get(truth as usize).map(String::as_str));
        }
    }
    let errors = || samples.values().map(|(_, errors)| errors);
    let count = errors().map(|one| Some(i64::from(one.n)));
    let mut columns = vec![
        ("sample_ids".to_owned(), names.column()),
        ("n_models".into(), integers(count)),
    ];
    if classes {
        columns.push(("measured".into(), truths.column()));
        columns.push((
            "n_wrong".into(),
            integers(errors().map(|one| Some(one.wrong))),
        ));
    } else {
        let truth = samples
            .values()
            .map(|(truth, _)| truth.map_or(f64::NAN, |one| one.0));
        columns.push(("measured".into(), numbers(truth)));
        // One error has no spread.
        let sd = |one: &Errors| match one.n {
            0 | 1 => f64::NAN,
            n => (one.squares / f64::from(n - 1)).sqrt(),
        };
        columns.push(("mean".into(), numbers(errors().map(|one| one.mean))));
        columns.push(("sd".into(), numbers(errors().map(sd))));
        columns.push(("min".into(), numbers(errors().map(|one| one.min))));
        columns.push(("max".into(), numbers(errors().map(|one| one.max))));
        let absolute = errors().map(|one| one.absolute / f64::from(one.n));
        columns.push(("mean_absolute".into(), numbers(absolute)));
    }
    Ok(Answer {
        record: found.record(),
        tables: vec![Table {
            name: "sample_errors".into(),
            rows: samples.len(),
            columns,
            notes: found.notes.clone(),
        }],
        ..Answer::default()
    })
}
