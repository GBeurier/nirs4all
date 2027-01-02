//! The predictions of new samples that a user keeps under a name. They are the results of one model,
//! in the files of a run.
use std::path::Path;

use dag_ml_results::files::Parts;
use dag_ml_results::store::{RunStore, Task};
use rusqlite::{Connection, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::runs::{self, Members};
use super::{digest, insert_entry, list, lookup_optional, open_catalog, publication};
use super::{Pins, Result};
use crate::ask::Results;

const KIND: &str = "prediction";

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Entry {
    /// The name that the user gave.
    predictions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    saved: Option<String>,
    dataset: String,
    task: Task,
    /// The model that predicted: its id in its run, and its name.
    model: String,
    model_name: String,
    n_rows: usize,
    members: Members,
    /// What the user says of them.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    metadata: Value,
}

/// The names of entries are ASCII, and a user writes any text.
fn key(name: &str) -> String {
    format!("prediction:{}", digest(name.as_bytes()))
}

fn describe(root: &Path, name: &str, members: Members, metadata: Value) -> Result<Entry> {
    let store = runs::open(root, &members)?;
    let ([model], Some(evaluation)) = (&store.models[..], store.evaluations.first()) else {
        return Err("save the predictions of one model at a time".into());
    };
    Ok(Entry {
        predictions: name.into(),
        saved: None,
        dataset: store.run.dataset.clone(),
        task: store.run.task,
        model: model.id.clone(),
        model_name: model.name.clone(),
        n_rows: evaluation.rows.len(),
        members,
        metadata,
    })
}

/// Save the predictions of a folder of results, or those of a program, under `name`.
pub(super) fn add(
    db: &mut Connection,
    root: &Path,
    name: &str,
    folder: &Path,
    metadata: Value,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    let found = crate::run_folder::open(folder)?;
    let [store] = &found.stores[..] else {
        return Err("save the predictions of one model at a time".into());
    };
    let members = runs::stage_folder(root, folder, store)?;
    let entry = describe(root, name, members, metadata)?;
    let (tx, next) = publication(db, root, expected)?;
    let saved = put(&tx, next, entry)?;
    tx.commit()?;
    Ok(saved)
}

fn put(tx: &Transaction<'_>, next: i64, mut entry: Entry) -> Result<(i64, Value)> {
    let name = &entry.predictions;
    if name.trim().is_empty() {
        return Err("give these predictions a name".into());
    }
    let id = key(name);
    if let Some(stored) = lookup_optional(tx, &id, KIND)? {
        entry.saved = stored["saved"].as_str().map(String::from);
        if json!(entry) != stored {
            return Err(format!(
                "identity_conflict: the workspace has other predictions under the name `{}`. \
                 Choose another name",
                entry.predictions
            )
            .into());
        }
        return Ok((insert_entry(tx, next, &id, KIND, stored.clone())?, stored));
    }
    entry.saved = crate::clock::now();
    let entry = json!(entry);
    Ok((insert_entry(tx, next, &id, KIND, entry.clone())?, entry))
}

/// Save the predictions of one model.
pub(super) fn save(root: &Path, name: &str, store: &RunStore, metadata: Value) -> Result<()> {
    let mut opened = open_catalog(root, true, &Pins::default())?;
    let members = runs::publish_all(root, &store.files(&Parts::all())?)?;
    let entry = describe(root, name, members, metadata)?;
    let (tx, next) = publication(&mut opened.db, root, None)?;
    put(&tx, next, entry)?;
    tx.commit()?;
    Ok(())
}

pub(super) fn load(root: &Path, pins: &Pins, name: &str) -> Result<Results> {
    let root = &std::path::absolute(super::folder_of(root))?;
    let opened = open_catalog(root, false, pins)?;
    let stored = lookup_optional(&opened.db, &key(name), KIND)?;
    let Some(stored) = stored else {
        return Err(format!("the workspace has no predictions under the name `{name}`").into());
    };
    let entry: Entry = serde_json::from_value(stored)?;
    Ok(Results {
        stores: vec![runs::open(root, &entry.members)?.into()],
        ..Results::default()
    })
}

/// What the workspace keeps, newest first.
pub(super) fn all(db: &Connection) -> Result<Value> {
    let mut saved = list(db)?.predictions;
    saved.reverse();
    Ok(saved.into())
}

/// Refuse an entry that does not say what its files say.
pub(super) fn admit(root: &Path, entry: &Value) -> Result<()> {
    let given: Entry = serde_json::from_value(entry.clone())?;
    let name = &given.predictions;
    let mut read = describe(root, name, given.members.clone(), given.metadata.clone())?;
    read.saved.clone_from(&given.saved);
    match read == given {
        true => Ok(()),
        false => Err(format!("the predictions `{name}` are not those of their files").into()),
    }
}
