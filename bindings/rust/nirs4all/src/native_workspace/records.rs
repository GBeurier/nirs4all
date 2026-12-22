//! Immutable host results. Core binds opaque JSON text to a profile and ID.
//! Only the named host can interpret a study or validate its declared fingerprint.

use super::{digest, identifier, publish, read_object, reference, Result};
use serde::{de::IgnoredAny, Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    profile: String,
    record_id: String,
    fingerprint: String,
    payload_json: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    references: Vec<Reference>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Reference {
    Run {
        run_id: String,
        sha256: String,
    },
    Dataset {
        dataset_id: String,
        sha256: String,
        // A write request can include the IO bytes by local path. Retain
        // only the immutable identity in the object and catalog.
        #[serde(skip_serializing)]
        artifact: Option<PathBuf>,
    },
    Record {
        profile: String,
        record_id: String,
        sha256: String,
    },
}

pub(super) struct Staged {
    key: String,
    entry: Value,
    references: Vec<Reference>,
    datasets: Vec<(String, Value)>,
}

impl Staged {
    /// Validate dependencies against the same transaction that publishes the
    /// record. A companion may refer to a run just inserted by that transaction.
    pub(super) fn insert(self, tx: &rusqlite::Transaction<'_>, next: i64) -> Result<(i64, Value)> {
        if !self.datasets.is_empty() && super::catalog_layout(tx)? == 1 {
            return Err("dataset_requires_joint_publication_layout".into());
        }
        for (id, dataset) in self.datasets {
            super::insert_entry(tx, next, &id, "dataset", dataset)?;
        }
        for dependency in self.references {
            let (entry, expected) = match dependency {
                Reference::Run { run_id, sha256 } => {
                    let mut entry = super::lookup(tx, &run_id, "run")?;
                    if super::is_experiment(&entry)? && entry["sha256"] != sha256 {
                        entry = super::experiment::select_export(tx, &run_id, Some(&sha256))?;
                    }
                    (entry, sha256)
                }
                Reference::Dataset {
                    dataset_id, sha256, ..
                } => {
                    let entry = super::lookup(tx, &dataset_id, "dataset")?;
                    if entry.get("sha256").is_none() {
                        return Err("dataset_not_retained".into());
                    }
                    (entry, sha256)
                }
                Reference::Record {
                    profile,
                    record_id,
                    sha256,
                } => (
                    super::lookup(tx, &key(&profile, &record_id)?, "record")?,
                    sha256,
                ),
            };
            if reference(&entry)? != expected {
                return Err("record_reference_mismatch".into());
            }
        }
        let revision = super::insert_entry(tx, next, &self.key, "record", self.entry.clone())?;
        Ok((revision, self.entry))
    }
}

pub(super) fn key(profile: &str, id: &str) -> Result<String> {
    identifier(profile)?;
    if id.is_empty() || id.trim() != id || id.contains('\0') {
        return Err("invalid_record_id".into());
    }
    // Catalog identifiers are ASCII. The profile cannot contain a NUL so
    // this pair is unambiguous and retains the host's UTF-8 spelling.
    Ok(format!(
        "record:{}",
        digest(format!("{profile}\0{id}").as_bytes())
    ))
}

impl Record {
    fn summary(&self, hash: &str) -> Value {
        let mut entry = json!({
            "profile": self.profile, "record_id": self.record_id,
            "fingerprint": self.fingerprint, "validation_level": "host_declared",
            "sha256": hash,
        });
        if !self.references.is_empty() {
            entry["references"] = json!(self.references);
        }
        entry
    }

    fn validate(&self) -> Result<()> {
        identifier(&self.fingerprint)?;
        // Validate JSON syntax without decoding numbers through a different
        // host's number model. Key order and numeric spellings are significant.
        if !self.payload_json.trim_start().starts_with('{') {
            return Err("record_object_required".into());
        }
        serde_json::from_str::<IgnoredAny>(&self.payload_json)?;
        Ok(())
    }

    pub(super) fn stage_companion(self, root: &Path, run: &str, digest: &str) -> Result<Staged> {
        if !self.references.iter().any(|reference| {
            matches!(reference, Reference::Run { run_id, sha256 } if run_id == run && sha256 == digest)
        }) {
            return Err("companion_run_mismatch".into());
        }
        self.stage(root)
    }

    /// The immutable marker names exactly the runs to retire. Require a
    /// parent record even when its host has no active runs left.
    pub(super) fn stage_retirement(
        self,
        root: &Path,
    ) -> Result<(Staged, std::collections::BTreeSet<String>)> {
        let mut members = std::collections::BTreeSet::new();
        let mut parent = false;
        for reference in &self.references {
            match reference {
                Reference::Run { run_id, .. } => {
                    if !members.insert(run_id.clone()) {
                        return Err("duplicate_retirement_run".into());
                    }
                }
                Reference::Record { .. } => parent = true,
                Reference::Dataset { .. } => return Err("invalid_retirement_reference".into()),
            }
        }
        if !parent {
            return Err("retirement_record_reference_required".into());
        }
        Ok((self.stage(root)?, members))
    }

    pub(super) fn stage(mut self, root: &Path) -> Result<Staged> {
        let id = key(&self.profile, &self.record_id)?;
        self.validate()?;
        let mut datasets = Vec::new();
        for dependency in &mut self.references {
            if let Reference::Dataset {
                dataset_id,
                sha256,
                artifact,
            } = dependency
            {
                if let Some(path) = artifact.take() {
                    let entry = super::stage_dataset(root, dataset_id, &path, true, Some(sha256))?;
                    datasets.push((dataset_id.clone(), entry));
                }
            }
        }
        let bytes = serde_json::to_vec(&self)?;
        let hash = digest(&bytes);
        publish(root, &bytes, &hash)?;
        Ok(Staged {
            key: id,
            entry: self.summary(&hash),
            references: self.references,
            datasets,
        })
    }
}

pub(super) fn read(root: &Path, profile: &str, id: &str, entry: &Value) -> Result<Value> {
    let record: Record = serde_json::from_slice(&read_object(root, entry)?)?;
    if record.profile != profile
        || record.record_id != id
        || record.references.iter().any(|r| {
            matches!(
                r,
                Reference::Dataset {
                    artifact: Some(_),
                    ..
                }
            )
        })
        || &record.summary(reference(entry)?) != entry
    {
        return Err("record_identity_mismatch".into());
    }
    record.validate()?;
    Ok(serde_json::to_value(record)?)
}

/// Select one profile's catalog entries, newest first, without opening objects.
/// Every visited row must match its derived key before its profile is trusted
/// for filtering. Otherwise a misbound entry could silently leave the history.
pub(super) fn entries(
    db: &rusqlite::Connection,
    profile: &str,
    offset: u64,
    limit: Option<u64>,
) -> Result<Vec<(String, Value)>> {
    identifier(profile)?;
    let mut selected = Vec::new();
    if limit == Some(0) {
        return Ok(selected);
    }
    let mut statement =
        db.prepare("SELECT id,metadata FROM entries WHERE kind='record' ORDER BY revision DESC")?;
    let mut rows = statement.query([])?;
    let mut skip = offset;
    while let Some(row) = rows.next()? {
        let entry: Value = serde_json::from_str(&row.get::<_, String>(1)?)?;
        let owner = entry["profile"].as_str().ok_or("invalid_reference")?;
        let id = entry["record_id"].as_str().ok_or("invalid_reference")?;
        if key(owner, id)? != row.get::<_, String>(0)? {
            return Err("record_identity_mismatch".into());
        }
        if owner != profile {
            continue;
        }
        if skip > 0 {
            skip -= 1;
            continue;
        }
        selected.push((id.to_owned(), entry));
        if limit.is_some_and(|limit| selected.len() as u64 >= limit) {
            break;
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{execute, CATALOG, SCHEMA};

    fn call(root: &Path, operation: Value) -> Result<Value> {
        execute(
            root,
            &json!({"schema":SCHEMA,"operation":operation}).to_string(),
            None,
        )
    }

    fn append() -> Value {
        json!({
            "name":"append_record", "profile":"study.v1", "record_id":"étude:1",
            "fingerprint":"score:123",
            "payload_json":"{\"z\":1.2300, \"a\":[-0.0,18446744073709551617,\"λ\"]}\n",
        })
    }

    #[test]
    fn references_bind_the_exact_published_object() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("project");
        call(&root, json!({"name":"create","project_id":"host"}))?;
        let first = call(&root, append())?;
        let mut group = append();
        group["record_id"] = json!("group");
        group["references"] = json!([{
            "kind":"record","profile":"study.v1","record_id":"étude:1","sha256":"0".repeat(64)
        }]);
        assert_eq!(
            call(&root, group.clone()).unwrap_err().to_string(),
            "record_reference_mismatch"
        );
        assert_eq!(call(&root, json!({"name":"list"}))?["revision"], 1);
        group["references"][0]["sha256"] = first["result"]["sha256"].clone();
        let second = call(&root, group.clone())?;
        assert_eq!(second["revision"], 2);
        let read = call(
            &root,
            json!({"name":"read_record","profile":"study.v1","record_id":"group"}),
        )?;
        assert_eq!(read["result"]["references"], group["references"]);
        Ok(())
    }

    #[test]
    fn backup_preserves_record_bytes_and_profile_scoped_identity() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("project");
        let backup = tmp.path().join("backup");
        call(&root, json!({"name":"create","project_id":"host"}))?;
        let mut write = append();
        let mut read = json!({"name":"read_record","profile":"study.v1","record_id":"étude:1"});
        assert_eq!(call(&root, read.clone())?["result"], Value::Null);
        let first = call(&root, write.clone())?;
        assert_eq!(first["result"]["validation_level"], "host_declared");
        assert_eq!(call(&root, write.clone())?, first);
        write["payload_json"] = json!("{}");
        assert_eq!(
            call(&root, write.clone()).unwrap_err().to_string(),
            "identity_conflict"
        );
        write["profile"] = json!("another.v1");
        assert_eq!(call(&root, write)?["revision"], 2);
        let listed = call(&root, json!({"name":"list"}))?;
        assert_eq!(listed["result"]["records"][0], first["result"]);
        call(&root, json!({"name":"backup","destination":backup}))?;
        call(&backup, json!({"name":"verify_objects"}))?;
        assert_eq!(
            call(&backup, read.clone())?["result"]["payload_json"],
            append()["payload_json"]
        );
        read["profile"] = json!("another.v1");
        assert_eq!(call(&backup, read)?["result"]["payload_json"], "{}");
        Ok(())
    }

    #[test]
    fn invalid_or_misbound_records_are_refused() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("project");
        call(&root, json!({"name":"create","project_id":"host"}))?;
        for (field, invalid) in [
            ("profile", "not a profile"),
            ("record_id", " s"),
            ("record_id", "a\0b"),
            ("fingerprint", ""),
            ("payload_json", "[]"),
            ("payload_json", "{\"a\":]"),
            ("payload_json", "{} {}"),
        ] {
            let mut write = append();
            write[field] = json!(invalid);
            assert!(call(&root, write).is_err());
        }
        let first = call(&root, append())?;
        assert_eq!(first["revision"], 1);
        let mut entry = first["result"].clone();
        assert_eq!(
            read(&root, "study.v1", "other", &entry)
                .unwrap_err()
                .to_string(),
            "record_identity_mismatch"
        );
        entry["fingerprint"] = json!("changed");
        assert_eq!(
            read(&root, "study.v1", "étude:1", &entry)
                .unwrap_err()
                .to_string(),
            "record_identity_mismatch"
        );
        std::fs::write(root.join("objects").join(reference(&entry)?), b"{}")?;
        assert_eq!(
            read(&root, "study.v1", "étude:1", &entry)
                .unwrap_err()
                .to_string(),
            "object_integrity"
        );
        Ok(())
    }

    #[test]
    fn profile_pages_are_newest_first_and_open_only_selected_objects() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("project");
        call(&root, json!({"name":"create","project_id":"host"}))?;
        let page = |profile: &str, offset: u64, limit: Value| {
            call(
                &root,
                json!({"name":"read_records","profile":profile,"offset":offset,"limit":limit}),
            )
        };
        let mut hashes = Vec::new();
        let mut expected = Vec::new();
        for (profile, id) in [
            ("study.v1", "étude:1"),
            ("another.v1", "étude:1"),
            ("study.v1", "研究 2"),
            ("study.v1", "a:3"),
        ] {
            let mut write = append();
            write["profile"] = json!(profile);
            write["record_id"] = json!(id);
            hashes.push(reference(&call(&root, write)?["result"])?.to_owned());
            let read = json!({"name":"read_record","profile":profile,"record_id":id});
            expected.push(call(&root, read)?["result"].clone());
        }
        let newest = json!([expected[3], expected[2], expected[0]]);
        let all = call(&root, json!({"name":"read_records","profile":"study.v1"}))?;
        assert_eq!(all["result"], newest);
        assert_eq!(all["revision"], 4);
        assert_eq!(
            all["result"][2]["payload_json"],
            append()["payload_json"],
            "payload text must stay exact"
        );
        assert_eq!(page("study.v1", 0, Value::Null)?["result"], newest);
        assert_eq!(
            page("study.v1", 0, json!(2))?["result"],
            json!([expected[3], expected[2]])
        );
        assert_eq!(
            page("study.v1", 2, json!(2))?["result"],
            json!([expected[0]])
        );
        assert_eq!(page("study.v1", 3, Value::Null)?["result"], json!([]));
        assert_eq!(
            page("another.v1", 0, Value::Null)?["result"],
            json!([expected[1]])
        );
        assert_eq!(page("absent.v1", 0, Value::Null)?["result"], json!([]));

        // Damage the middle record. Pages on either side never open it.
        std::fs::write(root.join("objects").join(&hashes[2]), b"{}")?;
        assert_eq!(
            page("study.v1", 0, json!(1))?["result"],
            json!([expected[3]])
        );
        assert_eq!(
            page("study.v1", 2, Value::Null)?["result"],
            json!([expected[0]])
        );
        assert_eq!(page("study.v1", 1, json!(0))?["result"], json!([]));
        assert_eq!(
            page("study.v1", 1, json!(1)).unwrap_err().to_string(),
            "object_integrity"
        );

        // A catalog row cannot move to another profile's history.
        rusqlite::Connection::open(root.join(CATALOG))?.execute(
            "UPDATE entries SET metadata=replace(metadata,'another.v1','study.v1')",
            [],
        )?;
        assert_eq!(
            page("study.v1", 2, Value::Null).unwrap_err().to_string(),
            "record_identity_mismatch"
        );
        Ok(())
    }

    #[test]
    fn record_pages_refuse_invalid_requests_even_when_empty() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("project");
        call(&root, json!({"name":"create","project_id":"host"}))?;
        let request = json!({"name":"read_records","profile":"study.v1","limit":0});
        assert_eq!(call(&root, request.clone())?["result"], json!([]));
        for profile in ["", "not a profile", "étude.v1"] {
            let mut invalid = request.clone();
            invalid["profile"] = json!(profile);
            assert_eq!(
                call(&root, invalid).unwrap_err().to_string(),
                "invalid_identifier"
            );
        }
        for (field, value) in [
            ("profile", Value::Null),
            ("offset", Value::Null),
            ("offset", json!(-1)),
            ("offset", json!("0")),
            ("limit", json!(-1)),
            ("limit", json!(1.5)),
            ("limit", json!(true)),
            ("record_id", json!("s")),
        ] {
            let mut invalid = request.clone();
            invalid[field] = value;
            assert!(call(&root, invalid).is_err(), "{field}");
        }
        assert!(call(&root, json!({"name":"read_records"})).is_err());
        Ok(())
    }
}
