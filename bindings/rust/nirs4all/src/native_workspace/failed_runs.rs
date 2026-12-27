//! The runs that stopped with an error. They have no result, so the catalog lists them apart
//! from the finished runs.
use super::{identifier, insert_entry, lookup_optional, publication, Result};
use rusqlite::{params, Connection, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) const KIND: &str = "failed_run";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FailedRun {
    run_id: String,
    /// The name that the recipe has in its results.
    #[serde(skip_serializing_if = "Option::is_none")]
    recipe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset: Option<String>,
    error: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    completed_at: Option<String>,
    /// The finished trials of its search.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    trials: Vec<Value>,
}

impl FailedRun {
    /// Each attempt has a row: the same run can fail again, or finish from its checkpoint.
    pub(super) fn publish(
        self,
        db: &mut Connection,
        root: &Path,
        expected: Option<i64>,
    ) -> Result<(i64, Value)> {
        identifier(&self.run_id)?;
        let entry = json!(self);
        let (tx, next) = publication(db, root, expected)?;
        if lookup_optional(&tx, &self.run_id, "run")?.is_some() {
            let id = self.run_id;
            return Err(format!("identity_conflict: the run `{id}` is finished").into());
        }
        let key = format!("failed/{}/{next}", self.run_id);
        let revision = insert_entry(&tx, next, &key, KIND, entry.clone())?;
        tx.commit()?;
        Ok((revision, entry))
    }
}

/// The last attempt of each run that did not finish later.
pub(super) fn unfinished(failed: Vec<Value>, runs: &[Value]) -> Vec<Value> {
    let id = |entry: &Value| entry["run_id"].as_str().map(String::from);
    let last: BTreeMap<_, _> = failed.iter().map(id).zip(0..).collect();
    let kept = failed.into_iter().enumerate().filter(|(at, entry)| {
        last[&id(entry)] == *at && !runs.iter().any(|run| run["run_id"] == entry["run_id"])
    });
    kept.map(|(_, entry)| entry).collect()
}

/// Forget every attempt of a run. The last row keeps the revision counting up.
pub(super) fn remove(tx: &Transaction<'_>, run_id: &str, revision: i64) -> Result<Option<Value>> {
    let attempts = "kind='failed_run' AND json_extract(metadata,'$.run_id')=?1";
    let last: Option<i64> = tx.query_row(
        &format!("SELECT max(revision) FROM entries WHERE {attempts}"),
        [run_id],
        |row| row.get(0),
    )?;
    let Some(last) = last else {
        return Ok(None);
    };
    let receipt = json!({"run_id": run_id, "removed_revision": revision});
    tx.execute(
        &format!("DELETE FROM entries WHERE {attempts} AND revision<?2"),
        params![run_id, last],
    )?;
    tx.execute(
        &format!(
            "UPDATE entries SET revision=?2, kind='removed_failed_run', metadata=?3 WHERE {attempts}"
        ),
        params![run_id, revision, receipt.to_string()],
    )?;
    Ok(Some(receipt))
}
