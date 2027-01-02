//! Copy the entries of another workspace into this one.
use super::{
    copy_verified, failed_runs, list, objects_of, open_catalog, publication, records, runs,
    visit_objects, Pins, Result,
};
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::path::Path;

struct Entry {
    revision: i64,
    id: String,
    kind: String,
    metadata: Value,
}

/// Marks of a removal: their names are free, so no other workspace needs them.
const MARKS: [&str; 2] = ["removed_recipe", "removed_failed_run"];

fn entries(db: &Connection) -> Result<Vec<Entry>> {
    let mut rows = db.prepare("SELECT revision,id,kind,metadata FROM entries ORDER BY revision")?;
    let mut rows = rows.query([])?;
    let mut entries = Vec::new();
    while let Some(row) = rows.next()? {
        entries.push(Entry {
            revision: row.get(0)?,
            id: row.get(1)?,
            kind: row.get(2)?,
            metadata: serde_json::from_str(&row.get::<_, String>(3)?)?,
        });
    }
    entries.retain(|entry| !MARKS.contains(&entry.kind.as_str()));
    Ok(entries)
}

/// What an entry says, without what its own workspace makes of it.
fn shared(entry: &Value) -> Value {
    let fields = entry.as_object().into_iter().flatten();
    let fields = fields.filter(|(name, _)| !["project", "revised"].contains(&name.as_str()));
    let fields = fields.map(|(name, value)| (name.clone(), value.clone()));
    Value::Object(fields.collect())
}

impl Entry {
    /// Whether another workspace has the same entry as `metadata`.
    fn is(&self, metadata: &Value) -> bool {
        match self.kind.as_str() {
            "removed_run" => true,
            // One of the two can have fewer predictions.
            runs::KIND => self.metadata["sha256"] == metadata["sha256"],
            _ => shared(&self.metadata) == shared(metadata),
        }
    }

    /// Whether this was made on one of these datasets. What names none goes with all of them.
    fn is_on(&self, datasets: &[String]) -> bool {
        match self.kind.as_str() {
            runs::KIND | failed_runs::KIND | "prediction" => {
                let own = &self.metadata["dataset"];
                own.is_null() || datasets.iter().any(|name| own == name)
            }
            "removed_run" => false,
            _ => true,
        }
    }

    /// The entries that this one cites.
    fn needs(&self) -> Result<Vec<String>> {
        let text = |value: &Value| value.as_str().map(String::from);
        let mut needs = Vec::new();
        for cited in self.metadata["references"].as_array().into_iter().flatten() {
            match (text(&cited["profile"]), text(&cited["record_id"])) {
                (Some(profile), Some(id)) => needs.push(records::key(&profile, &id)?),
                _ => needs.extend(text(&cited["run_id"]).or(text(&cited["dataset_id"]))),
            }
        }
        Ok(needs)
    }

    /// Why this entry cannot be copied. `Ok(false)`: it is already there.
    fn is_new(&self, tx: &Transaction<'_>, left_out: &BTreeSet<String>) -> Result<Result<bool>> {
        let stored = tx
            .query_row(
                "SELECT kind,metadata FROM entries WHERE id=?1",
                [&self.id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?;
        if let Some((kind, metadata)) = stored {
            if kind == self.kind && self.is(&serde_json::from_str(&metadata)?) {
                return Ok(Ok(false));
            }
            return Ok(Err(match kind.as_str() {
                "removed_run" => "it was removed from this workspace".into(),
                _ => "this workspace has another entry with this name".into(),
            }));
        }
        let missing = self.needs()?.into_iter().find(|id| left_out.contains(id));
        Ok(match missing {
            Some(id) => Err(format!("it needs `{id}`, which was left out").into()),
            None => Ok(true),
        })
    }
}

/// Copy what this workspace does not have, or what it does not have on these datasets. An entry with
/// a name that is already taken stays out, with everything that cites it, and the receipt names it.
pub(super) fn merge(
    db: &mut Connection,
    root: &Path,
    source: &Path,
    datasets: Option<&[String]>,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    if source.canonicalize()? == root.canonicalize()? {
        return Err("the two folders are the same workspace".into());
    }
    let other = open_catalog(source, false, &Pins::default())?;
    list(&other.db)?.complete()?;
    let mut entries = entries(&other.db)?;
    let mut names = BTreeSet::new();
    if let Some(datasets) = datasets {
        entries.retain(|entry| {
            let kept = entry.is_on(datasets);
            if !kept {
                names.insert(entry.id.clone());
            }
            kept
        });
    }
    let mut hashes = BTreeSet::new();
    for entry in entries.iter().filter(|entry| entry.kind != "removed_run") {
        hashes.extend(objects_of(&entry.metadata)?);
    }
    let objects = root.join("objects");
    visit_objects(source, &hashes, |path, hash| {
        copy_verified(path, &objects.join(hash), hash, true)
    })?;
    drop(other);
    let (tx, first) = publication(db, root, expected)?;
    let mut copied = Map::new();
    let mut left_out = Vec::new();
    // One revision of the source stays one revision here.
    let (mut revision, mut group) = (first - 1, None);
    for mut entry in entries {
        let new = match entry.is_new(&tx, &names)? {
            Ok(new) => new,
            Err(reason) => {
                let name = [&entry.metadata["record_id"], &json!(entry.id)];
                let name = name.into_iter().find(|name| !name.is_null());
                left_out.push(json!({
                    "kind": entry.kind, "id": name, "reason": reason.to_string()
                }));
                names.insert(entry.id);
                continue;
            }
        };
        if !new {
            continue;
        }
        if group != Some(entry.revision) {
            (revision, group) = (revision + 1, Some(entry.revision));
        }
        if entry.kind == "removed_run" {
            entry.metadata["removed_revision"] = revision.into();
        } else if let Some(fields) = entry.metadata.as_object_mut() {
            // A revision of the other workspace.
            fields.remove("revised");
        }
        tx.execute(
            "INSERT INTO entries(revision,id,kind,metadata) VALUES(?1,?2,?3,?4)",
            params![revision, entry.id, entry.kind, entry.metadata.to_string()],
        )?;
        let count = copied.entry(entry.kind).or_insert(json!(0));
        *count = json!(count.as_u64().unwrap_or_default() + 1);
    }
    tx.commit()?;
    Ok((revision, json!({"copied": copied, "left_out": left_out})))
}
