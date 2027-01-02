//! The tables that a runner writes: an object with a list for each column.

use crate::values::list;
use serde_json::Value;
use std::ops::Range;

#[derive(Clone, Default)]
pub struct Table<'a> {
    /// In the order of the answer.
    columns: Vec<(&'a str, Vec<&'a Value>)>,
    rows: usize,
}

impl<'a> Table<'a> {
    /// A refused call gives null, which is a table without a line. A host can write the only
    /// cell of a column without its list.
    pub fn of(value: &'a Value) -> Self {
        let columns = value.as_object().into_iter().flatten();
        let columns = columns.map(|(name, cells)| {
            let cells = match cells {
                Value::Array(_) => list(cells).iter().collect(),
                only => vec![only],
            };
            (name.as_str(), cells)
        });
        let columns: Vec<(_, Vec<_>)> = columns.collect();
        let rows = columns
            .iter()
            .map(|(_, cells)| cells.len())
            .max()
            .unwrap_or(0);
        Self { columns, rows }
    }

    pub fn lines(&self) -> Range<usize> {
        0..self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn has(&self, column: &str) -> bool {
        self.names().any(|name| name == column)
    }

    pub fn names(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.columns.iter().map(|(name, _)| *name)
    }

    /// Null for an absent column.
    pub fn cell(&self, line: usize, column: &str) -> &'a Value {
        let cells = self.columns.iter().find(|(name, _)| *name == column);
        let cell = cells.and_then(|(_, cells)| cells.get(line));
        cell.copied().unwrap_or(&Value::Null)
    }

    pub fn text(&self, line: usize, column: &str) -> Option<&'a str> {
        self.cell(line, column).as_str()
    }

    pub fn number(&self, line: usize, column: &str) -> Option<f64> {
        self.cell(line, column).as_f64()
    }

    pub fn column(&self, column: &str) -> Vec<&'a Value> {
        self.lines().map(|line| self.cell(line, column)).collect()
    }

    /// The line whose cell of `column` is this text.
    pub fn find(&self, column: &str, text: &str) -> Option<usize> {
        self.lines()
            .find(|line| self.text(*line, column) == Some(text))
    }
}
