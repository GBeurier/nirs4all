//! The results of a run, as a runner writes them: one answer for each public call.

use crate::data::{class_number, Ids};
use crate::table::Table;
use crate::values::{list, strings};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// One predicted row.
#[derive(Clone, Debug)]
pub struct Line {
    pub id: String,
    pub fold: Option<String>,
    pub measured: Vec<Option<f64>>,
    pub predicted: Vec<Option<f64>>,
    /// In the order of the columns of the table.
    pub probabilities: Vec<Option<f64>>,
}

/// The rows that a fold learned and predicted.
#[derive(Clone, Debug, Default)]
pub struct Fold {
    pub name: String,
    pub learned: Ids,
    pub predicted: Ids,
}

pub struct Results<'a> {
    pub answers: &'a Value,
    pub runs: Table<'a>,
    pub models: Table<'a>,
    pub ranking: Table<'a>,
    pub scores: Table<'a>,
    pub folds: Table<'a>,
    pub predictions: Table<'a>,
    pub average: Table<'a>,
    pub fold_samples: Table<'a>,
    pub searches: Table<'a>,
    pub provenance: Table<'a>,
}

/// The name of a row: that of the scan when a sample has several.
fn row_id(table: &Table<'_>, line: usize) -> String {
    let scan = table.text(line, "scan_ids");
    scan.or(table.text(line, "sample_ids"))
        .unwrap_or_default()
        .to_owned()
}

/// The lines of a table of predictions. `names` are the classes of the data, when they have names.
pub fn lines(table: &Table<'_>, names: &[String]) -> Vec<Line> {
    let columns = |word: &str| -> Vec<&str> {
        let own = table.names().filter(|name| {
            let rest = name.strip_prefix(word);
            rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        });
        own.collect()
    };
    let (measured, predicted) = (columns("measured"), columns("predicted"));
    let probabilities = class_columns(table);
    let cells = |line: usize, columns: &[&str]| -> Vec<Option<f64>> {
        let cells = columns
            .iter()
            .map(|name| class_number(table.cell(line, name), names));
        cells.collect()
    };
    let probability = |line: usize| {
        let cells = probabilities
            .iter()
            .map(|class| table.number(line, &format!("probability.{class}")));
        cells.collect()
    };
    let lines = table.lines().map(|line| Line {
        id: row_id(table, line),
        fold: table.text(line, "fold").map(str::to_owned),
        measured: cells(line, &measured),
        predicted: cells(line, &predicted),
        probabilities: probability(line),
    });
    lines.collect()
}

/// The classes that have a column of probabilities.
pub fn class_columns<'a>(table: &Table<'a>) -> Vec<&'a str> {
    table
        .names()
        .filter_map(|name| name.strip_prefix("probability."))
        .collect()
}

impl<'a> Results<'a> {
    pub fn of(answers: &'a Value) -> Self {
        let table = |name: &str| Table::of(&answers[name]);
        Self {
            answers,
            runs: table("runs"),
            models: table("models"),
            ranking: table("ranking"),
            scores: table("scores"),
            folds: table("folds"),
            predictions: table("predictions"),
            average: table("average"),
            fold_samples: table("fold_samples"),
            searches: table("searches"),
            provenance: table("provenance"),
        }
    }

    /// The models that the run compares, in the order of the recipe. The base models of a stack
    /// have another role.
    pub fn candidates(&self) -> Vec<&'a str> {
        let lines = self.models.lines();
        let own = lines.filter(|line| self.is_candidate(*line));
        own.filter_map(|line| self.models.text(line, "id"))
            .collect()
    }

    fn is_candidate(&self, line: usize) -> bool {
        matches!(self.models.text(line, "role"), None | Some("candidate"))
    }

    /// The model that the run chose.
    pub fn chosen(&self) -> Option<&'a str> {
        let mut lines = self.models.lines();
        let chosen = lines.find(|line| self.models.cell(*line, "chosen") == true);
        chosen.and_then(|line| self.models.text(line, "id"))
    }

    /// A field of a model.
    pub fn field(&self, model: &str, name: &str) -> &'a Value {
        let line = self.models.find("id", model);
        line.map_or(&Value::Null, |line| self.models.cell(line, name))
    }

    /// The properties of a model.
    pub fn facts(&self, model: &str) -> &'a Value {
        let mut all = list(&self.answers["facts"]).iter();
        all.find(|one| one["id"] == model).unwrap_or(&Value::Null)
    }

    /// The only model or partition of a table that does not name it.
    fn only(&self, column: &str) -> Option<&'a str> {
        let cells = self
            .scores
            .lines()
            .filter_map(|line| self.scores.text(line, column));
        let cells: BTreeSet<&str> = cells.collect();
        match column {
            "model" if cells.len() != 1 => self.chosen(),
            "model" => cells.first().copied(),
            // The predictions of the folds are always there, when the run has folds.
            _ => ["cv", "validation", "test", "train"]
                .into_iter()
                .find_map(|one| cells.get(one).copied()),
        }
    }

    /// The predicted rows of a model on a partition.
    pub fn predicted(
        &self,
        table: &Table<'a>,
        model: &str,
        partition: &str,
        names: &[String],
    ) -> Vec<Line> {
        let is = |line: usize, column: &str, wanted: &str| match table.has(column) {
            true => table.text(line, column) == Some(wanted),
            false => self.only(column) == Some(wanted),
        };
        let own = table.lines().zip(lines(table, names));
        let own =
            own.filter(|(line, _)| is(*line, "model", model) && is(*line, "partition", partition));
        own.map(|(_, line)| line).collect()
    }

    /// `validation` when rows outside the folds choose the model, `cv` otherwise.
    pub fn choosing_partition(&self) -> &'static str {
        let mut lines = self.scores.lines();
        match lines.any(|line| self.scores.text(line, "partition") == Some("validation")) {
            true => "validation",
            false => "cv",
        }
    }

    /// A score of a model over all its folds and targets, by its name, such as `cv_mean.rmse`.
    pub fn score(&self, model: &str, name: &str) -> Option<f64> {
        let (place, metric) = name.split_once('.')?;
        let (partition, basis) = place.split_once('_').unwrap_or((place, "pooled"));
        let scores = &self.scores;
        let wanted = [
            ("model", model),
            ("partition", partition),
            ("basis", basis),
            ("metric", metric),
        ];
        let line = scores.lines().find(|line| {
            let whole = ["fold", "class"]
                .iter()
                .all(|name| scores.cell(*line, name).is_null());
            let same = |(column, text): &(&str, &str)| scores.text(*line, column) == Some(*text);
            whole && self.of_all_targets(*line) && wanted.iter().all(same)
        });
        scores.number(line?, "value")
    }

    /// Whether a line of `scores` is on all the targets of the model.
    pub fn of_all_targets(&self, line: usize) -> bool {
        self.scores.cell(line, "target").is_null()
    }

    /// The folds in the order of the run.
    pub fn split(&self) -> Vec<Fold> {
        let table = &self.fold_samples;
        let mut folds: Vec<Fold> = Vec::new();
        for line in table.lines() {
            let name = table.text(line, "fold").unwrap_or_default();
            if folds.last().is_none_or(|fold| fold.name != name) {
                folds.push(Fold {
                    name: name.to_owned(),
                    ..Fold::default()
                });
            }
            let fold = folds.last_mut().unwrap();
            let side = match table.text(line, "role") {
                Some("learned") => &mut fold.learned,
                _ => &mut fold.predicted,
            };
            side.insert(row_id(table, line));
        }
        folds
    }

    pub fn warnings(&self) -> Vec<String> {
        strings(&self.answers["warnings"])
    }

    /// The results without what two valid runs do not share: the ids, the times and the
    /// versions. A model and a run have the number of their line.
    pub fn comparable(&self) -> Value {
        self.comparable_without("")
    }

    /// The same, without the lines of a partition.
    pub fn comparable_without(&self, partition: &str) -> Value {
        let mut names = BTreeMap::new();
        for (word, table, column) in [("model", &self.models, "id"), ("run", &self.runs, "run")] {
            for line in table.lines() {
                if let Some(id) = table.text(line, column) {
                    names.entry(id).or_insert_with(|| format!("{word} {line}"));
                }
            }
        }
        let candidates: BTreeSet<&str> = self.candidates().into_iter().collect();
        let mut out = Map::new();
        for name in [
            "ranking",
            "scores",
            "folds",
            "predictions",
            "average",
            "fold_samples",
            "searches",
        ] {
            let table = Table::of(&self.answers[name]);
            let id = if name == "ranking" { "id" } else { "model" };
            let kept = |line: &usize| {
                table
                    .text(*line, id)
                    .is_none_or(|own| candidates.contains(own))
                    && table
                        .text(*line, "partition")
                        .is_none_or(|own| own != partition)
            };
            let kept: Vec<usize> = table.lines().filter(kept).collect();
            let columns = table
                .names()
                .filter(|name| !["seconds", "dataset"].contains(name));
            let columns = columns.map(|name| {
                let cells = kept.iter().map(|line| {
                    let cell = table.cell(*line, name);
                    let text = cell.as_str().and_then(|text| names.get(text));
                    text.map_or_else(|| cell.clone(), |text| json!(text))
                });
                (name.to_owned(), cells.collect::<Value>())
            });
            out.insert(name.into(), Value::Object(columns.collect()));
        }
        Value::Object(out)
    }
}
