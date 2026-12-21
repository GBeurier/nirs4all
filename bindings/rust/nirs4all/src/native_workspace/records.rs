//! Immutable host results. Core binds opaque JSON text to a profile and ID.
//! Only the named host can interpret a study or validate its declared fingerprint.

use super::{digest, identifier, publish, read_object, reference, Result};
use serde::{de::IgnoredAny, Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    profile: String,
    record_id: String,
    fingerprint: String,
    payload_json: String,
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
        json!({
            "profile": self.profile, "record_id": self.record_id,
            "fingerprint": self.fingerprint, "validation_level": "host_declared",
            "sha256": hash,
        })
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

    pub(super) fn stage(self, root: &Path) -> Result<(String, Value)> {
        let id = key(&self.profile, &self.record_id)?;
        self.validate()?;
        let bytes = serde_json::to_vec(&self)?;
        let hash = digest(&bytes);
        publish(root, &bytes, &hash)?;
        Ok((id, self.summary(&hash)))
    }
}

pub(super) fn read(root: &Path, profile: &str, id: &str, entry: &Value) -> Result<Value> {
    let record: Record = serde_json::from_slice(&read_object(root, entry)?)?;
    if record.profile != profile
        || record.record_id != id
        || &record.summary(reference(entry)?) != entry
    {
        return Err("record_identity_mismatch".into());
    }
    record.validate()?;
    Ok(serde_json::to_value(record)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{execute, SCHEMA};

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
}
