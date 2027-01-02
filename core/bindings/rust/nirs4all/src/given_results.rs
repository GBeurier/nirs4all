//! Results that no run made: the predictions of a model on new samples, those of another program,
//! and the values that are measured after a prediction. They are one model in a store, so that they
//! are scored, ranked and drawn as the others.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_core::Matrix;
use dag_ml_data_crate::NONE;
use dag_ml_results::names::ScoreName;
use dag_ml_results::store::{
    Column, Evaluation, Fit, Interval, KeepPredictions, Kept, Labels, Model, Output, Partition,
    Predicted, Predictor, Probabilities, RowRole, RunHeader, RunStore, Samples, ScanRule, Score,
    ScoreKey, Target, Task,
};
use dag_ml_results::table::{Answer, Table};
use indexmap::IndexMap;
use nirs4all_io_core::dataset::{self, CheckedDataset, NamesFrom, TargetNames};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::conformal_rows::{
    label, limits, Bounds, ConformalRows, PredictionCalibration, ROW_IDENTITY,
};
use crate::pipeline_workflow::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use crate::pipeline_workflow::dsl_sources::numbers_of_new_rows;
use crate::request::Request;
use crate::run_models::short_hash;
use crate::run_store::{column, labels, metadata_column, most_probable};

/// Nobody named the target: it is the only one of any dataset.
const UNNAMED: &str = "unnamed_targets";
/// What a calibration of classes accepts for each sample.
pub(crate) const CLASS_SETS: &str = "class_sets";
/// What a calibration promises of its intervals.
pub(crate) const GUARANTEE: &str = "guarantee";
/// What a table of predictions has for a reader, and that is computed again.
const DERIVED: [&str; 8] = [
    "model",
    "predictor",
    "positions",
    "repetition",
    "n_scans",
    "n_excluded",
    "scan_ids",
    "residual",
];

/// What a user says of predictions, beside their table.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Said {
    pub name: Option<String>,
    pub dataset: Option<String>,
    /// `test` when there are measured values and `new` otherwise, when absent.
    pub partition: Option<Partition>,
    pub task: Option<Task>,
    /// The classes in their order. Those of the table, when absent.
    pub classes: Option<Vec<String>>,
    /// Scores of a publication: `{"test.rmse": 0.31}`.
    pub scores: BTreeMap<String, f64>,
}

/// The columns of predictions, before they have numbers of classes.
#[derive(Default)]
struct Columns {
    rows: usize,
    names: Option<Vec<String>>,
    /// The sample of each row, when a sample has several rows.
    sample: Option<Labels>,
    targets: Vec<OfTarget>,
    /// A column for each class.
    probabilities: Vec<(String, Vec<f64>)>,
    /// Coverage, target, and its lower and upper limits.
    intervals: Vec<(f64, String, [Option<Column>; 2])>,
    group: Option<Labels>,
    metadata: Vec<(String, Column)>,
}

#[derive(Default)]
struct OfTarget {
    name: Option<String>,
    predicted: Option<Column>,
    measured: Option<Column>,
    classes: Option<Vec<String>>,
}

impl Columns {
    fn read(table: &Table) -> Result<Self, String> {
        let mut read = Self {
            rows: table.rows,
            ..Self::default()
        };
        for (title, cells) in &table.columns {
            let (word, rest) = match title.split_once('.') {
                Some((word, rest)) => (word, Some(rest)),
                None => (title.as_str(), None),
            };
            match (word, rest) {
                ("sample_ids", None) => read.name_rows(cells)?,
                ("predicted" | "measured", name) => {
                    let target = read.target(name);
                    match word {
                        "predicted" => target.predicted = Some(cells.clone()),
                        _ => target.measured = Some(cells.clone()),
                    }
                }
                ("probability", Some(class)) => {
                    let values = numbers(cells).ok_or_else(|| not_numbers(title))?;
                    read.probabilities.push((class.into(), values));
                }
                ("lower" | "upper", Some(rest)) => read.limit(title, word, rest, cells)?,
                ("group", None) => read.group = Some(texts(cells)),
                ("metadata", Some(name)) => read.metadata.push((name.into(), cells.clone())),
                ("fold" | "partition", None) => {
                    return Err(format!(
                        "predictions have no column `{title}` here: give those of one partition, \
                         and its name as `partition`"
                    ))
                }
                (word, _) if DERIVED.contains(&word) => {}
                _ => {
                    return Err(format!(
                        "predictions have no column `{title}`. Their columns: sample_ids, \
                         predicted, measured, probability.<class>, lower.<coverage>, \
                         upper.<coverage>, group, metadata.<name>"
                    ))
                }
            }
        }
        Ok(read)
    }

    /// Refuse classes and probabilities that say two things of one row. `named` are the classes that
    /// the user gives, in their order.
    fn check_classes(&self, named: Option<&[String]>) -> Result<(), String> {
        let columns = self.probabilities.iter().map(|(class, _)| class.as_str());
        let columns = columns.collect::<Vec<_>>();
        let named = named.unwrap_or_default();
        let named = named.iter().map(String::as_str).collect::<Vec<_>>();
        for names in [&named, &columns] {
            let mut seen = BTreeSet::new();
            if let Some(twice) = names.iter().find(|name| !seen.insert(**name)) {
                return Err(format!("the class `{twice}` is there twice"));
            }
        }
        if columns.is_empty() {
            return Ok(());
        }
        let has_column = |name: &str| columns.contains(&name);
        let other = |cells: Option<&Column>| {
            let own = texts(cells?);
            let mut used = own
                .codes
                .iter()
                .filter_map(|code| own.values.get(*code as usize));
            used.find(|name| !has_column(name)).cloned()
        };
        // A class without a column leaves a part of the sum out.
        let mut targets = self.targets.iter();
        let is_whole = named.iter().all(|name| has_column(name))
            && targets.all(|one| other(one.measured.as_ref()).is_none());
        // Numbers that were written with two decimals.
        let tolerance = 0.005 * columns.len() as f64 + 1e-6;
        for row in 0..self.rows {
            let cells = self.probabilities.iter().map(|(_, cells)| cells[row]);
            let cells = cells.collect::<Vec<_>>();
            if cells.iter().all(|cell| cell.is_nan()) {
                continue;
            }
            let sum = cells.iter().sum::<f64>();
            let fits = cells.iter().all(|cell| (-1e-6..=1.0 + 1e-6).contains(cell))
                && sum <= 1.0 + tolerance
                && (!is_whole || sum >= 1.0 - tolerance);
            if !fits {
                return Err(format!(
                    "the row {} has no class probabilities: they are between 0 and 1, and their sum \
                     is 1. Found {cells:?}",
                    row + 1
                ));
            }
        }
        let mut targets = self.targets.iter();
        match targets.find_map(|one| other(one.predicted.as_ref())) {
            Some(other) => Err(format!(
                "the class `{other}` is predicted and has no column of probabilities"
            )),
            None => Ok(()),
        }
    }

    /// The name of each row. A name that comes back is a sample with several rows.
    fn name_rows(&mut self, cells: &Column) -> Result<(), String> {
        let own = texts(cells);
        let (mut names, mut seen) = (Vec::with_capacity(self.rows), HashMap::new());
        for (row, code) in own.codes.iter().enumerate() {
            let name = own.values.get(*code as usize);
            let name = name.filter(|name| !name.trim().is_empty());
            let name = name.ok_or_else(|| format!("the row {} has no name", row + 1))?;
            let count = seen.entry(*code).or_insert(0);
            *count += 1;
            names.push(match count {
                1 => name.clone(),
                count => format!("{name} #{count}"),
            });
        }
        self.sample = seen.values().any(|count| *count > 1).then_some(own);
        self.names = Some(names);
        Ok(())
    }

    fn target(&mut self, name: Option<&str>) -> &mut OfTarget {
        let mut known = self.targets.iter();
        let at = known.position(|target| target.name.as_deref() == name);
        let at = at.unwrap_or_else(|| {
            self.targets.push(OfTarget {
                name: name.map(str::to_owned),
                ..OfTarget::default()
            });
            self.targets.len() - 1
        });
        &mut self.targets[at]
    }

    /// `lower.0.9`, or `lower.0.9.protein` with several targets.
    fn limit(&mut self, title: &str, side: &str, rest: &str, cells: &Column) -> Result<(), String> {
        let ends = rest
            .match_indices('.')
            .map(|(at, _)| at)
            .chain([rest.len()]);
        let mut parts = ends.filter_map(|end| {
            let coverage = rest[..end].parse::<f64>().ok()?;
            Some((coverage, rest[end..].trim_start_matches('.')))
        });
        // The longest number: a target can have a number for a name, but not the coverage.
        let (coverage, target) = parts
            .next_back()
            .filter(|(coverage, _)| (0.0..=1.0).contains(coverage))
            .ok_or_else(|| format!("`{title}` needs a coverage between 0 and 1: `{side}.0.9`"))?;
        let known = self.intervals.iter();
        let at = known
            .clone()
            .position(|(own, name, _)| *own == coverage && name == target);
        let at = at.unwrap_or_else(|| {
            self.intervals.push((coverage, target.into(), [None, None]));
            self.intervals.len() - 1
        });
        self.intervals[at].2[usize::from(side == "upper")] = Some(cells.clone());
        Ok(())
    }

    fn store(mut self, said: &Said, predictor: Predictor) -> Result<RunStore, String> {
        let count = self.rows;
        if self.targets.is_empty() && !self.probabilities.is_empty() {
            self.target(None);
        }
        if self.targets.len() > 1 && self.targets.iter().any(|one| one.name.is_none()) {
            return Err(
                "with several targets, each column names its own: `predicted.protein`".into(),
            );
        }
        let is_text =
            |cells: &Option<Column>| matches!(cells, Some(Column::Text(_)) | Some(Column::Bool(_)));
        let classes = self
            .targets
            .iter()
            .any(|one| one.classes.is_some() || is_text(&one.predicted) || is_text(&one.measured));
        let classes = classes || !self.probabilities.is_empty() || said.classes.is_some();
        let task = said.task.unwrap_or(match classes {
            true => Task::Classification,
            false => Task::Regression,
        });
        let mut names = self.targets.iter().zip(0..);
        // A matrix of several targets has the names that a dataset gives to targets without names.
        let unnamed = match &self.targets[..] {
            [only] => only.name.is_none(),
            _ => names.all(|(one, at)| one.name == Some(format!("y{at}"))),
        };
        let width = self.targets.len();
        let mut samples = Samples {
            names: match self.names.take() {
                Some(names) => names.into(),
                None => numbers_of_new_rows(count).into(),
            },
            sample: self.sample.take(),
            group: self.group.take(),
            metadata: std::mem::take(&mut self.metadata),
            ..Samples::default()
        };
        let mut measured = Table2::new(count, width);
        let mut predicted = Table2::new(count, width);
        for (at, target) in self.targets.iter().enumerate() {
            let name = target.name.clone().unwrap_or_else(|| "y".into());
            let mut made = Target {
                name: name.clone(),
                ..Target::default()
            };
            if task == Task::Classification {
                let given = target.classes.as_ref().or(said.classes.as_ref());
                let columns = self.probabilities.iter().map(|(class, _)| class);
                let given = match given {
                    Some(given) => given.clone(),
                    None => columns.cloned().collect(),
                };
                let classes = Classes::of(given, [&target.measured, &target.predicted]);
                measured.classes(at, &target.measured, &classes);
                predicted.classes(at, &target.predicted, &classes);
                made.classes = Some(classes.names);
            } else {
                measured.numbers(at, &target.measured, &name)?;
                predicted.numbers(at, &target.predicted, &name)?;
            }
            samples.targets.push(made);
        }
        let partition = said.partition.unwrap_or(match measured.any() {
            true => Partition::Test,
            false => Partition::New,
        });
        samples.role = vec![role_of(partition); count];
        let probabilities = self.probabilities(&samples, width)?;
        if let Some(found) = &probabilities {
            if self.targets[0].predicted.is_none() {
                let best = most_probable(found);
                predicted.column(0, best.values().iter().copied().map(Some));
            }
        }
        let missing = (0..width).find(|at| !predicted.has(*at));
        if let Some(at) = missing.filter(|_| count > 0) {
            return Err(format!(
                "there are no predictions of `{}`",
                samples.targets[at].name
            ));
        }
        (samples.measured, samples.mask) = measured.finish();
        let (rows, lost): (Vec<u32>, Vec<u32>) =
            (0..count as u32).partition(|row| predicted.any_of(*row as usize));
        let keep = |matrix: Matrix| match lost.is_empty() {
            true => matrix,
            false => Matrix::at(
                &matrix,
                rows.iter().map(|row| *row as usize).collect::<Vec<_>>(),
            ),
        };
        let intervals = self.intervals(&samples)?;
        let intervals = intervals.into_iter().map(|one| Interval {
            lower: keep(one.lower),
            upper: keep(one.upper),
            ..one
        });
        let evaluation = Evaluation {
            predictor,
            partition,
            predicted: Kept::Here(Arc::new(Predicted {
                // A missing prediction is a NaN beside the other targets of its row.
                values: keep(predicted.values_or_nan()),
                probabilities: probabilities.map(|one| Probabilities {
                    values: keep(one.values),
                    ..one
                }),
                intervals: intervals.collect(),
            })),
            unpredicted: lost
                .iter()
                .map(|row| (*row, "no prediction was given".to_owned()))
                .collect(),
            rows: rows.into(),
            ..Evaluation::default()
        };
        let name = said.name.clone().unwrap_or_else(|| "predictions".into());
        let id = short_hash(&["given", &name, &samples.names.join("\n")]);
        let mut extra = BTreeMap::new();
        if unnamed {
            extra.insert(UNNAMED.to_owned(), json!(true));
        }
        let mut store = RunStore {
            run: RunHeader {
                id: format!("given:{id}"),
                name: name.clone(),
                dataset: said.dataset.clone().unwrap_or_default(),
                dataset_id: format!("given:{id}"),
                task,
                keep_predictions: KeepPredictions::All,
                extra,
                ..RunHeader::default()
            },
            models: vec![Model {
                recipe_id: id.clone(),
                id,
                name,
                outputs: vec![Output {
                    name: None,
                    targets: (0..width as u32).collect(),
                }],
                ..Model::default()
            }],
            samples,
            ..RunStore::default()
        };
        if count > 0 {
            store.evaluations.push(evaluation);
        }
        store.run.warnings = without_prediction(&store);
        store.seal();
        store.given_scores(&said.scores)?;
        Ok(store)
    }

    fn probabilities(
        &self,
        samples: &Samples,
        width: usize,
    ) -> Result<Option<Probabilities>, String> {
        if self.probabilities.is_empty() {
            return Ok(None);
        }
        if width != 1 {
            return Err("class probabilities are those of one target".into());
        }
        let names = samples.targets[0].classes.as_deref().unwrap_or_default();
        let classes = self.probabilities.iter().map(|(class, _)| {
            let at = names.iter().position(|name| name == class);
            at.map(|at| at as u32).ok_or_else(|| {
                format!("`classes` does not name the class `{class}` of the probabilities")
            })
        });
        let classes = classes.collect::<Result<Vec<_>, _>>()?;
        let rows =
            (0..self.rows).map(|row| self.probabilities.iter().map(move |(_, one)| one[row]));
        let values = Matrix::new(rows.flatten().collect(), self.rows);
        Ok(Some(Probabilities {
            classes: classes.into(),
            values: values.ok_or("the probabilities have no rows")?,
        }))
    }

    fn intervals(&self, samples: &Samples) -> Result<Vec<Interval>, String> {
        let coverages = self.intervals.iter().map(|one| one.0);
        let mut coverages = coverages.collect::<Vec<_>>();
        coverages.sort_by(f64::total_cmp);
        coverages.dedup();
        let width = samples.targets.len();
        let made = coverages.into_iter().map(|coverage| {
            let mut sides = [Table2::new(self.rows, width), Table2::new(self.rows, width)];
            for (at, target) in samples.targets.iter().enumerate() {
                let found = self.intervals.iter().find(|(own, name, _)| {
                    *own == coverage && (*name == target.name || name.is_empty() && width == 1)
                });
                for (number, side) in sides.iter_mut().enumerate() {
                    let cells = found.and_then(|one| one.2[number].clone());
                    if cells.is_none() {
                        return Err(format!(
                            "the interval of `{}` for the coverage {coverage} needs its lower and \
                             its upper limits",
                            target.name
                        ));
                    }
                    side.numbers(at, &cells, &target.name)?;
                }
            }
            let [lower, upper] = sides.map(|side| side.values_or_nan());
            Ok(Interval {
                coverage,
                lower,
                upper,
            })
        });
        made.collect()
    }
}

/// What the role of a row is when it is predicted in this partition.
fn role_of(partition: Partition) -> RowRole {
    match partition {
        Partition::Cv | Partition::Train => RowRole::Train,
        Partition::Validation => RowRole::Validation,
        Partition::Test | Partition::New => RowRole::Test,
    }
}

/// A matrix that is filled by column, with the cells that have a value.
struct Table2 {
    width: usize,
    values: Vec<f64>,
    seen: Vec<bool>,
}

impl Table2 {
    fn new(rows: usize, width: usize) -> Self {
        Self {
            width,
            values: vec![0.0; rows * width],
            seen: vec![false; rows * width],
        }
    }

    fn column(&mut self, at: usize, cells: impl Iterator<Item = Option<f64>>) {
        for (row, cell) in cells.enumerate() {
            if let Some(value) = cell.filter(|value| !value.is_nan()) {
                self.values[row * self.width + at] = value;
                self.seen[row * self.width + at] = true;
            }
        }
    }

    fn numbers(&mut self, at: usize, cells: &Option<Column>, name: &str) -> Result<(), String> {
        if let Some(cells) = cells {
            let values = numbers(cells).ok_or_else(|| not_numbers(name))?;
            self.column(at, values.into_iter().map(Some));
        }
        Ok(())
    }

    fn classes(&mut self, at: usize, cells: &Option<Column>, classes: &Classes) {
        if let Some(cells) = cells {
            let own = texts(cells);
            let numbers = own.values.iter().map(|name| classes.number(name));
            let numbers = numbers.collect::<Vec<_>>();
            let cells = own.codes.iter().map(|code| *numbers.get(*code as usize)?);
            self.column(at, cells);
        }
    }

    fn any(&self) -> bool {
        self.seen.contains(&true)
    }

    fn has(&self, column: usize) -> bool {
        self.seen
            .iter()
            .skip(column)
            .step_by(self.width)
            .any(|seen| *seen)
    }

    fn any_of(&self, row: usize) -> bool {
        self.seen[row * self.width..][..self.width].contains(&true)
    }

    fn finish(self) -> (Matrix, Option<Arc<[bool]>>) {
        let all = self.seen.iter().all(|seen| *seen);
        let rows = self.values.len() / self.width.max(1);
        let values = Matrix::new(self.values, rows).unwrap_or_default();
        (values, (!all).then(|| self.seen.into()))
    }

    fn values_or_nan(mut self) -> Matrix {
        for (value, seen) in self.values.iter_mut().zip(&self.seen) {
            if !seen {
                *value = f64::NAN;
            }
        }
        self.finish().0
    }
}

/// The names of the classes by number.
struct Classes {
    names: Vec<String>,
}

impl Classes {
    /// Those that are given, then the others of the cells, in the order of numbers or of texts.
    fn of(given: Vec<String>, cells: [&Option<Column>; 2]) -> Self {
        let found = cells.into_iter().flatten().flat_map(|cells| {
            let own = texts(cells);
            let used = own.codes.iter().copied().collect::<BTreeSet<_>>();
            let named = used
                .into_iter()
                .filter_map(|code| own.values.get(code as usize).cloned());
            named.collect::<Vec<_>>()
        });
        let others = found.filter(|name| !given.contains(name));
        let mut others = others
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let number = |name: &String| name.parse::<f64>().ok();
        if others.iter().all(|name| number(name).is_some()) {
            others.sort_by(|a, b| {
                number(a)
                    .partial_cmp(&number(b))
                    .expect("no class is a NaN")
            });
        }
        let mut names = given;
        names.extend(others);
        Self { names }
    }

    fn number(&self, name: &str) -> Option<f64> {
        let at = self.names.iter().position(|own| own == name)?;
        Some(at as f64)
    }
}

fn not_numbers(name: &str) -> String {
    format!("`{name}` is not a column of numbers")
}

fn numbers(cells: &Column) -> Option<Vec<f64>> {
    match cells {
        Column::Number(cells) => Some(cells.to_vec()),
        Column::Integer(cells) => {
            let cells = cells
                .iter()
                .map(|cell| cell.map_or(f64::NAN, |cell| cell as f64));
            Some(cells.collect())
        }
        _ => None,
    }
}

/// The cells as texts. A whole number has no decimals: `1.0` and `1` are one class.
fn texts(cells: &Column) -> Labels {
    let number = |value: f64| match value.fract() == 0.0 && value.abs() < 2f64.powi(53) {
        true => (value as i64).to_string(),
        false => value.to_string(),
    };
    let made = match cells {
        Column::Text(own) => return own.clone(),
        Column::Number(cells) => labels(
            cells
                .iter()
                .map(|cell| (!cell.is_nan()).then(|| number(*cell))),
        ),
        Column::Integer(cells) => {
            labels(cells.iter().map(|cell| cell.map(|cell| cell.to_string())))
        }
        Column::Bool(cells) => labels(cells.iter().map(|cell| cell.map(|cell| cell.to_string()))),
    };
    made.unwrap_or_else(|| Labels {
        values: Arc::default(),
        codes: vec![Labels::NONE; length(cells)].into(),
    })
}

fn length(cells: &Column) -> usize {
    match cells {
        Column::Number(cells) => cells.len(),
        Column::Integer(cells) => cells.len(),
        Column::Bool(cells) => cells.len(),
        Column::Text(cells) => cells.codes.len(),
    }
}

/// What a reader has to know of the scores that the user gave for the model `name`.
fn told_of_scores(name: &str) -> String {
    format!(
        "the scores of `{name}` were given by the user: without its predictions, nobody can check \
         that they are on the same samples as the others"
    )
}

/// Scores that a user gives without the predictions.
trait GivenScores {
    fn given_scores(&mut self, scores: &BTreeMap<String, f64>) -> Result<(), String>;

    /// Those that [`Self::given_scores`] added, by their names.
    fn scores_of_user(&self) -> BTreeMap<String, f64>;
}

impl GivenScores for RunStore {
    fn given_scores(&mut self, scores: &BTreeMap<String, f64>) -> Result<(), String> {
        if scores.is_empty() {
            return Ok(());
        }
        for (text, value) in scores {
            let name = text.parse::<ScoreName>()?;
            let key = ScoreKey {
                partition: name.partition,
                basis: name.basis,
                unit: self.unit(),
                ..ScoreKey::default()
            };
            let of_partition = |score: &Score| score.key.partition == name.partition;
            let mut computed = self.scores.iter().filter(|score| score.count > 0);
            if computed.any(of_partition) {
                return Err(format!(
                    "`{text}`: the predictions of this partition are given, and they have their score"
                ));
            }
            // Predictions without measured values say why they have no score.
            self.scores
                .retain(|score| score.key != key || score.metric != name.metric);
            self.scores.push(Score {
                key,
                metric: name.metric,
                value: Ok(*value),
                count: 0,
            });
        }
        self.scores
            .sort_by(|left, right| (left.key, &left.metric).cmp(&(right.key, &right.metric)));
        self.run.warnings.push(told_of_scores(&self.run.name));
        Ok(())
    }

    fn scores_of_user(&self) -> BTreeMap<String, f64> {
        let given = self.scores.iter().filter(|score| score.count == 0);
        let named = given.filter_map(|score| {
            let name = ScoreName {
                partition: score.key.partition,
                basis: score.key.basis,
                metric: score.metric.clone(),
            };
            Some((name.to_string(), *score.value.as_ref().ok()?))
        });
        named.collect()
    }
}

/// The predictions of a user: the table `predictions` of a frame, whose record is a [`Said`].
pub fn of_frame(given: &Answer) -> Result<RunStore, String> {
    let said: Said = match &given.record {
        Value::Null => Said::default(),
        record => Deserialize::deserialize(record)
            .map_err(|error: serde_json::Error| error.to_string())?,
    };
    let columns = match &given.tables[..] {
        [] if !said.scores.is_empty() => {
            let mut columns = Columns::default();
            columns.target(None);
            columns
        }
        [table] if table.rows == 0 => return Err("the table of predictions has no rows".into()),
        [table] => {
            let columns = Columns::read(table)?;
            columns.check_classes(said.classes.as_deref())?;
            columns
        }
        _ => return Err("give one table of predictions, or scores".into()),
    };
    columns.store(&said, Predictor::External)
}

/// What is known of the model that answered.
#[derive(Default)]
pub(crate) struct Predicting<'a> {
    pub model: Option<Model>,
    /// The run of the model, when it is there.
    pub run: Option<&'a RunStore>,
    /// The column that names the sample of each scan.
    pub joins_scans: Option<ScanRule>,
}

/// Some lines of predictions.
pub(crate) fn lines_of(all: &Predicted, lines: &[usize]) -> Predicted {
    let of = |matrix: &Matrix| matrix.at(lines.iter().copied());
    let intervals = all.intervals.iter().map(|one| Interval {
        coverage: one.coverage,
        lower: of(&one.lower),
        upper: of(&one.upper),
    });
    Predicted {
        values: of(&all.values),
        probabilities: all.probabilities.as_ref().map(|one| Probabilities {
            classes: one.classes.clone(),
            values: of(&one.values),
        }),
        intervals: intervals.collect(),
    }
}

/// The sets of classes of some lines of predictions, for each coverage.
pub(crate) fn sets_of(all: &Value, lines: &[usize]) -> Value {
    let of_coverage = all.as_array().into_iter().flatten().map(|one| {
        let sets = lines.iter().map(|line| one["sets"][*line].clone());
        json!({"coverage": one["coverage"], "sets": sets.collect::<Value>()})
    });
    of_coverage.collect()
}

/// Some lines of a column.
pub(crate) fn taken(cells: &Column, rows: &[usize]) -> Column {
    match cells {
        Column::Number(cells) => Column::Number(rows.iter().map(|row| cells[*row]).collect()),
        Column::Integer(cells) => Column::Integer(rows.iter().map(|row| cells[*row]).collect()),
        Column::Bool(cells) => Column::Bool(rows.iter().map(|row| cells[*row]).collect()),
        Column::Text(own) => Column::Text(Labels {
            values: own.values.clone(),
            codes: rows.iter().map(|row| own.codes[*row]).collect(),
        }),
    }
}

/// The results of `answer`, the one of a model on the rows of `request`: a `dataset`, or `x` with
/// its `metadata`.
pub(crate) fn of_answer(
    answer: &Value,
    request: &Request,
    predicting: Predicting<'_>,
) -> Result<RunStore, String> {
    let list = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let names = list(&answer["sample_ids"]);
    let names = names
        .iter()
        .map(|name| name.as_str().unwrap_or_default().to_owned());
    let names = names.collect::<Vec<_>>();
    let count = names.len();
    let mut targets = texts_of(&answer["target_names"]);
    if targets.is_empty() {
        targets.push("y".into());
    }
    let width = targets.len();
    let unnamed = answer[UNNAMED] == true;
    let classes = classes_of(&answer["class_names"], width);
    let predicted = list(&answer["y_pred"]);
    let mut columns = Columns {
        rows: count,
        names: Some(names),
        ..Columns::default()
    };
    for (at, name) in targets.iter().enumerate() {
        let cells = predicted.iter().map(|row| match row {
            Value::Array(row) => row.get(at),
            cell => (width == 1).then_some(cell),
        });
        columns.targets.push(OfTarget {
            name: (!unnamed || width > 1).then(|| name.clone()),
            predicted: Some(column(cells.collect())),
            classes: classes.get(at).cloned(),
            measured: None,
        });
    }
    if let (Some(rows), [names]) = (answer["y_proba"].as_array(), &classes[..]) {
        columns.probabilities = names
            .iter()
            .enumerate()
            .map(|(at, class)| {
                let cells = rows.iter().map(|row| row[at].as_f64().unwrap_or(f64::NAN));
                (class.clone(), cells.collect())
            })
            .collect();
    }
    let data = request.datasets.given(&request.fields["dataset"])?;
    let metadata = match (data, &request.rows) {
        (Some(data), _) => Some(&data.metadata),
        (None, rows) => rows.as_ref().map(|rows| &rows.metadata),
    };
    columns.describe(data, metadata, predicting.joins_scans.as_ref());
    if let Some(data) = data {
        columns.measure(data, answer, &targets)?;
    }
    let said = Said {
        name: answer["model_name"]
            .as_str()
            .filter(|name| !name.is_empty())
            .map(str::to_owned),
        dataset: data.map(|data| data.name.to_string()),
        ..Said::default()
    };
    let joined = columns.sample.is_some();
    let mut store = columns.store(&said, Predictor::Refit)?;
    if let Some(model) = predicting.model {
        let outputs = std::mem::take(&mut store.models[0].outputs);
        store.models[0] = Model {
            outputs,
            inputs: Vec::new(),
            ..model
        };
    }
    if let Some(run) = predicting.run {
        store.run.versions.clone_from(&run.run.versions);
        store.run.recipe_id.clone_from(&run.run.recipe_id);
    }
    store.run.joins_scans = predicting.joins_scans.filter(|_| joined);
    store.fits.push(Fit::default());
    store.run.warnings.extend(texts_of(&answer["warnings"]));
    // `predictor` is there when the models of the folds answer.
    for key in [CUT_POINTS, CUT_TARGETS, ROW_IDENTITY, "predictor"] {
        if let Some(value) = answer.get(key).filter(|value| !value.is_null()) {
            store.run.extra.insert(key.into(), value.clone());
        }
    }
    // The scans of a sample make one prediction: this is known now.
    store.seal();
    Ok(store)
}

fn texts_of(list: &Value) -> Vec<String> {
    let list = list.as_array().into_iter().flatten();
    list.filter_map(|one| one.as_str().map(str::to_owned))
        .collect()
}

/// The classes of each target: one list, or one for each target.
fn classes_of(names: &Value, width: usize) -> Vec<Vec<String>> {
    let Some(names) = names.as_array().filter(|names| !names.is_empty()) else {
        return Vec::new();
    };
    let own = |names: &[Value]| {
        let cells = column(names.iter().map(Some).collect());
        let own = texts(&cells);
        own.codes
            .iter()
            .map(|code| own.values[*code as usize].clone())
            .collect()
    };
    match names[0].is_array() && width > 1 {
        true => names
            .iter()
            .filter_map(|one| Some(own(one.as_array()?)))
            .collect(),
        false => vec![own(names)],
    }
}

impl Columns {
    /// The groups, the metadata and the samples of the rows, by their names in the dataset. The
    /// rows of a matrix are in their order.
    fn describe(
        &mut self,
        data: Option<&CheckedDataset>,
        metadata: Option<&IndexMap<String, dataset::Column>>,
        joins: Option<&ScanRule>,
    ) {
        let places = match data {
            Some(data) => self.places(data),
            None => (0..self.rows).map(Some).collect(),
        };
        let cells_of = |cells: &dataset::Column| metadata_column(cells, &places);
        let metadata = metadata.into_iter().flatten();
        let metadata = metadata.map(|(name, cells)| (name.clone(), cells_of(cells)));
        self.metadata = metadata.collect();
        let groups = data.and_then(|data| data.rows.groups.as_ref());
        self.group = groups.map(|cells| texts(&cells_of(cells)));
        let Some(rule) = joins else {
            return;
        };
        let own = self.metadata.iter().find(|(name, _)| *name == rule.by);
        let units = data.and_then(|data| data.rows.units.as_ref());
        let units = units.filter(|_| rule.by == "independent_unit_ids");
        let own = match (own, units) {
            (Some((_, cells)), _) => texts(cells),
            (None, Some(units)) => texts(&cells_of(&dataset::Column::Text(units.clone()))),
            (None, None) => return,
        };
        // A row that names no sample is one sample.
        let names = self.names.iter().flatten();
        let cells = own.codes.iter().zip(names);
        let cells =
            cells.map(|(code, name)| Some(own.values.get(*code as usize).unwrap_or(name).clone()));
        self.sample = labels(cells);
    }

    /// The place of each predicted row in the dataset.
    fn places(&self, data: &CheckedDataset) -> Vec<Option<usize>> {
        let names = self.names.iter().flatten().map(String::as_str);
        let places = data.rows.places(names).into_iter();
        let places = places.map(|place| (place != NONE).then_some(place as usize));
        places.collect()
    }

    /// The measured values that the dataset has for the targets of the model.
    fn measure(
        &mut self,
        data: &CheckedDataset,
        answer: &Value,
        targets: &[String],
    ) -> Result<(), String> {
        let Some(own) = &data.target else {
            return Ok(());
        };
        let places = self.places(data);
        // One target without a name is the one of the model.
        let only = (own.columns.len() == 1 && targets.len() == 1).then_some(0);
        let of_target = |name: &String| {
            let place = own.names.iter().position(|own| **own == **name);
            // New rows can name their targets without any value.
            let cells = own.columns.get(place.or(only)?)?;
            Some(metadata_column(cells, &places))
        };
        let mut found = targets.iter().map(of_target).collect::<Vec<_>>();
        if !answer[CUT_POINTS].is_null() {
            let Some(measured) = found.into_iter().collect::<Option<Vec<_>>>() else {
                return Ok(());
            };
            let classes = cut(&measured, answer, targets)?;
            found = classes.into_iter().map(Some).collect();
        }
        for (target, cells) in self.targets.iter_mut().zip(found) {
            target.measured = cells.filter(has_value);
        }
        Ok(())
    }
}

fn has_value(cells: &Column) -> bool {
    match cells {
        Column::Number(cells) => cells.iter().any(|cell| !cell.is_nan()),
        Column::Integer(cells) => cells.iter().any(Option::is_some),
        Column::Bool(cells) => cells.iter().any(Option::is_some),
        Column::Text(cells) => cells.codes.iter().any(|code| *code != Labels::NONE),
    }
}

/// The classes of measured values, for a model that cuts its targets: a column for each target.
fn cut(measured: &[Column], learned: &Value, targets: &[String]) -> Result<Vec<Column>, String> {
    let text = |error: serde_json::Error| error.to_string();
    let points = Vec::<Vec<f64>>::deserialize(&learned[CUT_POINTS]).map_err(text)?;
    let own = Option::<Vec<String>>::deserialize(&learned[CUT_TARGETS]).map_err(text)?;
    let columns = measured.iter().map(|cells| {
        let cells = numbers(cells).ok_or_else(|| not_numbers("measured"))?;
        Ok(dataset::Column::of_numbers(cells))
    });
    let target = dataset::Target {
        columns: columns.collect::<Result<_, String>>()?,
        names: targets.iter().map(|name| name.as_str().into()).collect(),
        names_from: NamesFrom::User,
    };
    let classes = target.cut(&points, &own.unwrap_or_default(), &mut Vec::new())?;
    let every = (0..measured.first().map_or(0, length)).map(Some);
    let every = every.collect::<Vec<_>>();
    let columns = classes.columns.iter();
    Ok(columns
        .map(|cells| metadata_column(cells, &every))
        .collect())
}

/// The measured value of a row for one target.
fn measured_of(samples: &Samples, row: usize, target: usize) -> Option<f64> {
    let at = row * samples.targets.len() + target;
    let value = samples.measured.values().get(at)?;
    let known = samples.mask.as_ref().is_none_or(|mask| mask[at]);
    known.then_some(*value)
}

/// For each target of given predictions, the measured values that have no prediction.
fn without_prediction(store: &RunStore) -> Vec<String> {
    let Some(evaluation) = store.evaluations.first() else {
        return Vec::new();
    };
    let Ok(predicted) = store.block(0) else {
        return Vec::new();
    };
    let samples = &store.samples;
    let mut lines = vec![None; samples.names.len()];
    for (line, row) in evaluation.rows.iter().enumerate() {
        lines[*row as usize] = Some(line);
    }
    let asked = evaluation.rows.iter();
    let asked = asked.chain(evaluation.unpredicted.iter().map(|(row, _)| row));
    let asked = asked.copied().collect::<BTreeSet<_>>();
    let places = store.models[0].outputs[0].targets.iter().enumerate();
    let told = places.filter_map(|(column, place)| {
        let target = &samples.targets[*place as usize];
        let (mut all, mut missing) = (0, Vec::new());
        for row in asked.iter().map(|row| *row as usize) {
            if measured_of(samples, row, *place as usize).is_none() {
                continue;
            }
            all += 1;
            if lines[row].is_none_or(|line| predicted.values[line][column].is_nan()) {
                missing.push(samples.names[row].as_str());
            }
        }
        let others = match missing.len() {
            0 => return None,
            count @ 1..=5 => (count, String::new()),
            count => (5, format!(" and {} more", count - 5)),
        };
        Some(format!(
            "{} of {all} measured values of `{}` have no prediction and are left out of its \
             scores: {}{}",
            missing.len(),
            target.name,
            missing[..others.0].join(", "),
            others.1
        ))
    });
    told.collect()
}

/// Results with the values that were measured after the predictions: columns `measured`, and
/// `sample_ids` when they are not in the order of the predictions.
pub fn with_measured(store: &RunStore, given: &Answer) -> Result<RunStore, String> {
    let ([_], [evaluation]) = (&store.models[..], &store.evaluations[..]) else {
        return Err("measured values are added to the predictions of one model".into());
    };
    let [table] = &given.tables[..] else {
        return Err("give one table of measured values".into());
    };
    let mut columns = Columns::read(table)?;
    let samples = &store.samples;
    let places = match columns.names.take() {
        Some(names) => {
            let known = names.iter().map(String::as_str).zip(0..);
            let known = known.collect::<HashMap<_, usize>>();
            let of_sample = |row: usize| {
                let own = samples.sample.as_ref()?;
                let name = own.values.get(own.codes[row] as usize)?;
                known.get(name.as_str()).copied()
            };
            let own = samples.names.iter().enumerate();
            let found =
                own.map(|(row, name)| known.get(name.as_str()).copied().or_else(|| of_sample(row)));
            let found = found.collect::<Vec<_>>();
            if found.iter().all(Option::is_none) {
                return Err("no measured value has the name of a predicted sample".into());
            }
            found
        }
        None if columns.rows == samples.names.len() => (0..columns.rows).map(Some).collect(),
        None => {
            return Err(format!(
                "{} measured values for {} predicted rows: give their `sample_ids`",
                columns.rows,
                samples.names.len()
            ))
        }
    };
    let mut made = store.clone();
    let width = samples.targets.len();
    let mut measured = Table2::new(samples.names.len(), width);
    let mut given = Vec::new();
    let known = |one: &OfTarget| {
        let mut names = samples.targets.iter().map(|target| Some(&target.name));
        names.any(|name| name == one.name.as_ref())
    };
    let names = columns.targets.iter().filter_map(|one| one.name.clone());
    let names = names.collect::<Vec<_>>();
    let unnamed = store.run.extra.contains_key(UNNAMED) && width > 1 && names.len() == width;
    if unnamed && !columns.targets.iter().any(known) {
        let places = unnamed_places(&names, width, &mut made.run.warnings)?;
        for (target, at) in samples.targets.iter().zip(places) {
            columns.targets[at].name = Some(target.name.clone());
        }
    }
    for target in &samples.targets {
        let mut own = columns.targets.iter();
        let own = own.find(|one| match &one.name {
            Some(name) => *name == target.name,
            None => width == 1,
        });
        let only = (width == 1 && columns.targets.len() == 1).then(|| &columns.targets[0]);
        let cells = own.or(only).and_then(|one| one.measured.as_ref());
        given.push(cells.cloned());
    }
    if given.iter().all(Option::is_none) {
        return Err(format!(
            "no measured value is one of `{}`",
            samples
                .targets
                .iter()
                .map(|one| one.name.as_str())
                .collect::<Vec<_>>()
                .join("`, `")
        ));
    }
    let learned = json!(store.run.extra);
    if learned.get(CUT_POINTS).is_some() {
        let values = given.into_iter().collect::<Option<Vec<_>>>();
        let values = values.ok_or("a model that cuts several targets needs all of them")?;
        let names = samples
            .targets
            .iter()
            .map(|one| one.name.clone())
            .collect::<Vec<_>>();
        given = cut(&values, &learned, &names)?
            .into_iter()
            .map(Some)
            .collect();
    }
    for (at, cells) in given.iter().enumerate() {
        let Some(cells) = cells else { continue };
        let target = &mut made.samples.targets[at];
        let found = match &mut target.classes {
            Some(names) => {
                let classes = Classes::of(std::mem::take(names), [&Some(cells.clone()), &None]);
                let mut found = Table2::new(columns.rows, 1);
                found.classes(0, &Some(cells.clone()), &classes);
                *names = classes.names;
                found
            }
            None => {
                let mut found = Table2::new(columns.rows, 1);
                found.numbers(0, &Some(cells.clone()), &target.name)?;
                found
            }
        };
        let own = places.iter().map(|place| {
            let place = (*place)?;
            found.seen[place].then(|| found.values[place])
        });
        measured.column(at, own);
    }
    (made.samples.measured, made.samples.mask) = measured.finish();
    if evaluation.partition == Partition::New {
        made.evaluations[0].partition = Partition::Test;
    }
    let old = without_prediction(store);
    made.run.warnings.retain(|text| !old.contains(text));
    made.run.warnings.extend(without_prediction(&made));
    made.seal();
    let told = told_of_scores(&store.run.name);
    made.run.warnings.retain(|text| *text != told);
    made.given_scores(&store.scores_of_user())?;
    Ok(made)
}

/// `given` as one more model beside `runs`, on the rows that have its names. Its values are compared
/// with those that the run has for these rows.
pub fn beside(runs: &[Arc<RunStore>], given: &RunStore, said: &Said) -> Result<RunStore, String> {
    let run = dataset_of(runs, said.dataset.as_deref())?;
    let (samples, own) = (&run.samples, &given.samples);
    let name = said
        .name
        .clone()
        .unwrap_or_else(|| given.models[0].name.clone());
    let id = short_hash(&["given", &run.run.id, &name]);
    let taken = runs
        .iter()
        .flat_map(|run| &run.models)
        .any(|model| model.id == id);
    if taken {
        return Err(format!(
            "these results already have predictions named `{name}`: give another `name`"
        ));
    }
    if given.run.task != run.run.task && !given.evaluations.is_empty() {
        return Err("the predictions and the run are not of the same task: one has classes and the other numbers".into());
    }
    let mut made = RunStore {
        run: RunHeader {
            id: format!("given:{id}"),
            name: name.clone(),
            dataset: run.run.dataset.clone(),
            dataset_id: run.run.dataset_id.clone(),
            task: run.run.task,
            joins_scans: run.run.joins_scans.clone(),
            keep_predictions: KeepPredictions::All,
            warnings: given.run.warnings.clone(),
            ..RunHeader::default()
        },
        samples: samples.clone(),
        models: vec![Model {
            recipe_id: id.clone(),
            id,
            name: name.clone(),
            // No node of the run made them.
            node: String::new(),
            ..given.models[0].clone()
        }],
        ..RunStore::default()
    };
    if let [evaluation] = &given.evaluations[..] {
        let targets = targets_in(given, samples, &mut made.run.warnings)?;
        let rows = Rows::of(own, &evaluation.rows, samples)?;
        let (lines, reasons): (Vec<u32>, Vec<&String>) = evaluation
            .unpredicted
            .iter()
            .map(|(row, reason)| (*row, reason))
            .unzip();
        let lost = Rows::of(own, &lines, samples)?;
        let lost = lost.run.iter().zip(&lost.given);
        let roles = rows.run.iter().map(|row| samples.role[*row as usize]);
        let partition = match said.partition {
            Some(partition) => partition,
            None => partition_of(roles)?,
        };
        made.models[0].outputs = vec![Output {
            name: None,
            targets: targets.iter().map(|at| *at as u32).collect(),
        }];
        let values = &*given.block(0).map_err(|missing| missing.to_string())?;
        let of_lines = |matrix: &Matrix| Matrix::at(matrix, rows.given.clone());
        let classes = targets.iter().enumerate().map(|(at, place)| {
            let names = own.targets[at].classes.as_ref()?;
            let known = made.samples.targets[*place].classes.get_or_insert_default();
            let numbers = names.iter().map(|name| {
                let found = known.iter().position(|one| one == name);
                found.unwrap_or_else(|| {
                    known.push(name.clone());
                    known.len() - 1
                }) as u32
            });
            Some(numbers.collect::<Vec<_>>())
        });
        let classes = classes.collect::<Vec<_>>();
        let mut predicted = of_lines(&values.values);
        for row in predicted.iter_mut() {
            for (value, classes) in row.iter_mut().zip(&classes) {
                if let Some(classes) = classes.as_ref().filter(|_| !value.is_nan()) {
                    *value = f64::from(classes[*value as usize]);
                }
            }
        }
        let probabilities = values.probabilities.as_ref().map(|one| {
            let numbers = classes[0].as_deref().unwrap_or_default();
            Probabilities {
                classes: one
                    .classes
                    .iter()
                    .map(|class| numbers[*class as usize])
                    .collect(),
                values: of_lines(&one.values),
            }
        });
        let intervals = values.intervals.iter().map(|one| Interval {
            coverage: one.coverage,
            lower: of_lines(&one.lower),
            upper: of_lines(&one.upper),
        });
        made.evaluations.push(Evaluation {
            predictor: Predictor::External,
            partition,
            rows: rows.run.clone().into(),
            predicted: Kept::Here(Arc::new(Predicted {
                values: predicted,
                probabilities,
                intervals: intervals.collect(),
            })),
            unpredicted: lost
                .map(|(row, line)| (*row, reasons[*line].clone()))
                .collect(),
            ..Evaluation::default()
        });
        for (name, value) in &given.run.extra {
            let value = match name.as_str() {
                CLASS_SETS => sets_of(value, &rows.given),
                GUARANTEE => value.clone(),
                _ => continue,
            };
            made.run.extra.insert(name.clone(), value);
        }
        let old = without_prediction(given);
        made.run.warnings.retain(|text| !old.contains(text));
        made.run.warnings.extend(without_prediction(&made));
        let other = other_measures(given, evaluation, &rows, samples, &targets);
        if other > 0 {
            made.run.warnings.push(format!(
                "{other} measured values given with `{name}` are not those of the run: its scores \
                 use the values of the run"
            ));
        }
    }
    made.seal();
    let told = told_of_scores(&given.run.name);
    made.run.warnings.retain(|text| *text != told);
    let mut scores = given.scores_of_user();
    scores.extend(said.scores.clone());
    made.given_scores(&scores)?;
    Ok(made)
}

/// The run whose dataset the predictions are about.
fn dataset_of<'a>(runs: &'a [Arc<RunStore>], name: Option<&str>) -> Result<&'a RunStore, String> {
    let mut found: Vec<&RunStore> = Vec::new();
    for run in runs {
        let other = found
            .iter()
            .all(|own| dag_ml_results::common::same_dataset(own, run) != Some(true));
        if other && name.is_none_or(|name| name == run.run.dataset) {
            found.push(run);
        }
    }
    match (&found[..], name) {
        ([only], _) => Ok(only),
        ([], None) => Err("there are no results yet".into()),
        ([], Some(name)) => Err(format!("these results have no dataset `{name}`")),
        (several, _) => {
            let names = several
                .iter()
                .map(|run| run.run.dataset.as_str())
                .collect::<Vec<_>>();
            Err(format!(
                "say which `dataset` these predictions are about: {}",
                names.join(", ")
            ))
        }
    }
}

/// The place of each target without a name among the targets `named`, which are as many.
fn unnamed_places(
    named: &[String],
    width: usize,
    warnings: &mut Vec<String>,
) -> Result<Vec<usize>, String> {
    let unnamed = TargetNames::new(Vec::new(), width)?;
    let named = TargetNames::new(named.to_vec(), named.len())?;
    unnamed.places_in(&named, warnings)
}

/// The place of each given target among those of the run.
fn targets_in(
    given: &RunStore,
    samples: &Samples,
    warnings: &mut Vec<String>,
) -> Result<Vec<usize>, String> {
    let all = samples.targets.iter().map(|one| one.name.clone());
    let all = all.collect::<Vec<_>>();
    let own = given.samples.targets.iter();
    let places = own.clone().map(|target| {
        let place = all.iter().position(|name| *name == target.name);
        place.ok_or_else(|| {
            format!(
                "the run has no target `{}`. Its targets: {}",
                target.name,
                all.join(", ")
            )
        })
    });
    let places = places.collect::<Vec<_>>();
    let unnamed = given.run.extra.contains_key(UNNAMED) && own.len() == all.len();
    if unnamed && places.iter().all(Result::is_err) {
        return unnamed_places(&all, all.len(), warnings);
    }
    places.into_iter().collect()
}

/// The lines of given predictions, and the rows of the run that they predict.
struct Rows {
    given: Vec<usize>,
    run: Vec<u32>,
}

impl Rows {
    /// A name is one of a row, or the one of a sample: its prediction is then that of its scans.
    fn of(own: &Samples, lines: &[u32], samples: &Samples) -> Result<Self, String> {
        let mut places = HashMap::<&str, Vec<u32>>::new();
        for (name, row) in samples.names.iter().zip(0..) {
            places.insert(name, vec![row]);
        }
        if let Some(labels) = &samples.sample {
            let mut scans = HashMap::<&str, Vec<u32>>::new();
            for (row, code) in labels.codes.iter().enumerate() {
                let added = samples.origin.as_ref();
                let added = added.is_some_and(|origin| origin.codes[row] != Labels::NONE);
                if let Some(name) = labels.values.get(*code as usize).filter(|_| !added) {
                    scans.entry(name).or_default().push(row as u32);
                }
            }
            for (name, rows) in scans {
                places.entry(name).or_insert(rows);
            }
        }
        let (mut found, mut unknown) = (Vec::new(), Vec::new());
        for (line, row) in lines.iter().enumerate() {
            let name = own.names[*row as usize].as_str();
            match places.get(name) {
                Some(rows) => found.extend(rows.iter().map(|row| (*row, line))),
                None => unknown.push(name),
            }
        }
        if !unknown.is_empty() {
            let shown = unknown[..unknown.len().min(5)].join(", ");
            return Err(format!(
                "{} of {} predictions are of samples that the run does not know ({shown}): give \
                 the `sample_ids` of its dataset",
                unknown.len(),
                lines.len()
            ));
        }
        found.sort_by_key(|(row, _)| *row);
        if found.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err("a sample has several predictions: give one for each".into());
        }
        let (run, given) = found.into_iter().unzip();
        Ok(Self { given, run })
    }
}

/// The partition that these rows are, when the run says it.
fn partition_of(roles: impl Iterator<Item = RowRole>) -> Result<Partition, String> {
    let roles = roles.map(|role| role as u8).collect::<BTreeSet<_>>();
    let only = |role: RowRole| roles.len() == 1 && roles.contains(&(role as u8));
    if only(RowRole::Test) {
        return Ok(Partition::Test);
    }
    if only(RowRole::Validation) {
        return Ok(Partition::Validation);
    }
    Err(
        "say which `partition` these predictions are: `cv` when each sample was predicted by a \
         model that did not learn it, `train` when the model learned it, `validation` or `test`"
            .into(),
    )
}

/// How many given measured values differ from those of the run.
fn other_measures(
    given: &RunStore,
    evaluation: &Evaluation,
    rows: &Rows,
    samples: &Samples,
    targets: &[usize],
) -> usize {
    let cell = |samples: &Samples, row: usize, column: usize| {
        let value = measured_of(samples, row, column)?;
        Some(match &samples.targets[column].classes {
            Some(names) => Err(names[value as usize].clone()),
            None => Ok(value),
        })
    };
    let differ = |line: usize, row: u32, at: usize, place: usize| {
        let own = cell(&given.samples, evaluation.rows[line] as usize, at);
        match (own, cell(samples, row as usize, place)) {
            (Some(Ok(own)), Some(Ok(value))) => (own - value).abs() > 1e-9 * value.abs().max(1.0),
            (Some(Err(own)), Some(Err(value))) => own != value,
            _ => false,
        }
    };
    let lines = rows.given.iter().zip(&rows.run);
    let cells = lines.flat_map(|(line, row)| {
        targets
            .iter()
            .enumerate()
            .map(move |(at, place)| (*line, *row, at, *place))
    });
    cells
        .filter(|(line, row, at, place)| differ(*line, *row, *at, *place))
        .count()
}

/// The rows of predictions, as a calibration reads them.
pub(crate) fn conformal_rows(
    store: &RunStore,
    unit: Option<&str>,
    group_by: &[String],
) -> Result<ConformalRows, String> {
    let ([model], [evaluation]) = (&store.models[..], &store.evaluations[..]) else {
        return Err("a calibration applies to the predictions of one model".into());
    };
    let own = &model.outputs[0].targets;
    let predicted = &*store.block(0).map_err(|missing| missing.to_string())?;
    let samples = &store.samples;
    let cells = |name: &str| {
        let own = samples.metadata.iter().find(|(own, _)| own == name);
        let cells = match (own, name, &samples.group) {
            (Some((_, cells)), ..) => Some(texts(cells)),
            (None, "group", Some(group)) => Some(group.clone()),
            _ => None,
        };
        let cells = cells.ok_or_else(|| {
            format!("the predictions have no metadata column `{name}`, which the calibration uses")
        })?;
        let named = evaluation.rows.iter().map(|row| {
            let name = cells.values.get(cells.codes[*row as usize] as usize);
            name.cloned().ok_or_else(|| {
                let sample = &samples.names[*row as usize];
                format!(
                    "the sample `{sample}` has no value in `{name}`",
                    name = "the column"
                )
            })
        });
        named.collect::<Result<Vec<String>, String>>()
    };
    let names = evaluation.rows.iter().map(|row| match &samples.sample {
        Some(own) => own.values[own.codes[*row as usize] as usize].clone(),
        None => samples.names[*row as usize].clone(),
    });
    let (values, titles) = match &predicted.probabilities {
        Some(found) => {
            let classes = samples.targets[0].classes.as_deref().unwrap_or_default();
            let titles = found
                .classes
                .iter()
                .map(|class| classes[*class as usize].clone());
            (&found.values, titles.collect())
        }
        None if store.run.extra.contains_key(UNNAMED) => (&predicted.values, Vec::new()),
        None => {
            let titles = own
                .iter()
                .map(|at| samples.targets[*at as usize].name.clone());
            (&predicted.values, titles.collect::<Vec<_>>())
        }
    };
    let identity = store.run.extra.get(ROW_IDENTITY);
    let identity = identity.map(Deserialize::deserialize).transpose();
    let groups = group_by.iter().map(|name| {
        let cells = cells(name)?;
        Ok((
            name.clone(),
            dataset::Column::of_texts(cells.iter().map(Some)),
        ))
    });
    Ok(ConformalRows {
        row_identity: identity
            .map_err(|error: serde_json::Error| error.to_string())?
            .unwrap_or_default(),
        sample_ids: names.collect(),
        prediction_names: titles,
        predictions: values.iter().map(<[f64]>::to_vec).collect(),
        unit_ids: unit.map(cells).transpose()?,
        groups: groups.collect::<Result<_, String>>()?,
        ..ConformalRows::default()
    })
}

/// The measured values of the predicted rows, a column for each target. None when no row has one.
fn truth_of(store: &RunStore) -> Option<Vec<dataset::Column>> {
    let samples = &store.samples;
    let rows = &store.evaluations[0].rows;
    let columns = store.models[0].outputs[0].targets.iter().map(|target| {
        let target = *target as usize;
        let cells = rows.iter();
        let cells = cells.map(|row| measured_of(samples, *row as usize, target));
        match &samples.targets[target].classes {
            Some(names) => dataset::Column::of_texts(
                cells.map(|cell| names.get(cell? as usize).map(String::as_str)),
            ),
            None => {
                let cells = cells.map(|cell| cell.unwrap_or(f64::NAN));
                dataset::Column::of_numbers(cells.collect::<Vec<_>>())
            }
        }
    });
    let columns = columns.collect::<Vec<_>>();
    let known = |cells: &dataset::Column| (0..cells.len()).any(|row| cells.has(row));
    columns.iter().any(known).then_some(columns)
}

/// The rows of predictions that `calibration` reads, with their units and their groups.
fn rows_for(
    store: &RunStore,
    calibration: &PredictionCalibration,
) -> Result<ConformalRows, String> {
    let options = &calibration.options;
    if options.classes.is_empty() && store.run.task == Task::Classification {
        return Err("this calibration gives intervals, which need predictions that are numbers. These are classes".into());
    }
    let unit = options.unit.as_deref().filter(|_| !options.unit_is_sample);
    conformal_rows(store, unit, &options.group_by)
}

/// The observed coverage and the widths of the intervals of a calibration, for each coverage, on
/// the measured values of the predictions.
pub(crate) fn conformal_metrics(
    store: &RunStore,
    calibration: &PredictionCalibration,
) -> Result<Value, String> {
    let mut rows = rows_for(store, calibration)?;
    rows.truth = truth_of(store);
    if calibration.options.classes.is_empty() {
        rows.truth_names.clone_from(&rows.prediction_names);
    }
    Ok(calibration.metrics(&rows)?["results"].take())
}

/// The predictions with the intervals, or the sets of classes, of a calibration.
pub fn calibrated(
    store: &RunStore,
    calibration: &PredictionCalibration,
) -> Result<RunStore, String> {
    let options = &calibration.options;
    let mut rows = rows_for(store, calibration)?;
    let mut made = store.clone();
    // An interval, or a set of classes, is that of one scan.
    made.run.joins_scans = None;
    if !options.classes.is_empty() {
        let found = calibration.evaluate(&rows)?;
        let classes = options.classes.iter().map(label);
        let classes = classes.collect::<Result<Vec<_>, _>>()?;
        let sets = found.levels.iter().filter_map(|level| {
            let Bounds::Sets(sets) = &level.bounds else {
                return None;
            };
            let sets = sets.iter().map(|set| {
                let kept = set.iter().zip(&classes).filter(|(kept, _)| **kept);
                kept.map(|(_, class)| class).collect::<Vec<_>>()
            });
            Some(json!({"coverage": level.coverage, "sets": sets.collect::<Vec<_>>()}))
        });
        made.run.extra.insert(CLASS_SETS.into(), sets.collect());
        made.run.warnings.extend(found.warnings);
        return Ok(made);
    }
    let predicted = store.block(0).map_err(|missing| missing.to_string())?;
    let (count, width) = (rows.predictions.len(), calibration.width);
    // A missing prediction has no interval. The others of its row have theirs.
    let missing = rows.predictions.iter().flatten().map(|cell| cell.is_nan());
    let missing = missing.collect::<Vec<_>>();
    for cell in rows.predictions.iter_mut().flatten() {
        *cell = if cell.is_nan() { 0.0 } else { *cell };
    }
    let found = calibration.evaluate(&rows)?;
    let mut intervals = Vec::new();
    for coverage in &options.coverages {
        let mut sides = [vec![f64::NAN; count * width], vec![f64::NAN; count * width]];
        for level in found.levels.iter().filter(|one| one.coverage == *coverage) {
            let Bounds::Intervals(interval) = &level.bounds else {
                continue;
            };
            for (row, cells) in interval.cells.iter().enumerate() {
                for (target, cell) in level.columns.iter().zip(cells) {
                    let at = row * width + target;
                    if missing[at] {
                        continue;
                    }
                    for (values, limit) in sides.iter_mut().zip(limits(cell)) {
                        values[at] = limit;
                    }
                }
            }
        }
        let [lower, upper] = sides.map(|values| Matrix::new(values, count).unwrap_or_default());
        intervals.push(Interval {
            coverage: *coverage,
            lower,
            upper,
        });
    }
    made.run.warnings.extend(found.warnings);
    let mut predicted = Predicted::clone(&predicted);
    predicted.intervals = intervals;
    made.evaluations[0].predicted = Kept::Here(Arc::new(predicted));
    made.run.extra.insert(
        GUARANTEE.into(),
        json!({"status": calibration.guarantee, "training_overlap": calibration.training_overlap}),
    );
    Ok(made)
}

#[cfg(test)]
#[path = "given_results_tests.rs"]
mod tests;
