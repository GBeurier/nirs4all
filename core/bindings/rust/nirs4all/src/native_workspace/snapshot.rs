//! Carry one complete project revision in a portable `.n4w` archive.
//! Members are stored without compression, so owner bytes stay addressable.
//! The index repeats the catalog view for readers that do not open SQLite.
use super::{
    checked_revision, is_digest, list, outside_workspace, parent_directory, publish_file,
    unsupported, visit_objects, Result, CATALOG,
};
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use zip::read::ZipFile;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter, ZIP64_BYTES_THR};

const SCHEMA: &str = "nirs4all.native-snapshot.v1";
const INDEX: &str = "workspace.json";

fn copy_hashed(input: &mut impl Read, output: &mut impl Write) -> Result<(u64, String)> {
    let mut buffer = [0; 65536];
    let mut hash = Sha256::new();
    let mut size = 0;
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            return Ok((size, format!("{:x}", hash.finalize())));
        }
        hash.update(&buffer[..n]);
        output.write_all(&buffer[..n])?;
        size += n as u64;
    }
}

fn add(
    archive: &mut ZipWriter<impl Write + Seek>,
    name: &str,
    size: u64,
    mut input: impl Read,
) -> Result<String> {
    let options = SimpleFileOptions::DEFAULT
        .compression_method(CompressionMethod::Stored)
        .large_file(size >= ZIP64_BYTES_THR);
    archive.start_file(name, options)?;
    Ok(copy_hashed(&mut input, archive)?.1)
}

fn add_file(archive: &mut ZipWriter<impl Write + Seek>, name: &str, path: &Path) -> Result<String> {
    let file = fs::File::open(path)?;
    let size = file.metadata()?.len();
    add(archive, name, size, file)
}

fn copy_member(member: &mut ZipFile<'_, impl Read>, output: &mut impl Write) -> Result<String> {
    // Some writers record permissions without a file type.
    let file_type = member.unix_mode().unwrap_or(0) & 0o170000;
    if member.compression() != CompressionMethod::Stored || !matches!(file_type, 0 | 0o100000) {
        return Err("unsupported_snapshot_member".into());
    }
    let (size, hash) = copy_hashed(member, output)?;
    if size != member.size() {
        return Err("snapshot_member_size".into());
    }
    Ok(hash)
}

/// Describe a private, closed workspace copy from its own catalog. Export and
/// import share this function, so an index is accepted only if it is identical.
fn describe(
    workspace: &Path,
    catalog: &Path,
    catalog_sha256: &str,
    importing: bool,
    mut visit: impl FnMut(&Path, &str) -> Result<()>,
) -> Result<Value> {
    let db = Connection::open_with_flags(catalog, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    super::catalog_layout(&db)?;
    // The catalog must enforce unique IDs and contain just the owner tables.
    // In particular, do not install triggers supplied by an archive.
    let journal: String = db.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    let schema = db
        .prepare("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY name")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if journal != "delete"
        || schema != [super::ENTRIES_TABLE, super::WORKSPACE_TABLE]
        || db.query_row("SELECT count(*) FROM workspace", [], |row| {
            row.get::<_, i64>(0)
        })? != 1
    {
        return Err("unsupported_workspace_catalog".into());
    }
    let (id, project): (String, String) =
        db.query_row("SELECT id,project FROM workspace", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
    let revision = checked_revision(&db, None)?;
    let view = list(&db)?;
    let view = if importing { view } else { view.complete()? };
    if importing {
        for run in &view.runs {
            if super::known_run(run).is_ok() {
                super::experiment::admit_snapshot(workspace, &db, run, false)?;
            }
        }
        for alternate in &view.experiment_variants {
            super::experiment::admit_snapshot(workspace, &db, alternate, true)?;
        }
    }
    drop(db);
    let mut files = json!({(CATALOG): catalog_sha256});
    visit_objects(workspace, &view, |path, hash| {
        visit(path, hash)?;
        files[format!("objects/{hash}")] = json!(hash);
        Ok(())
    })?;
    Ok(json!({
        "schema":SCHEMA, "workspace_id":id, "project_id":project, "revision":revision,
        "catalog":serde_json::to_value(&view)?, "files":files
    }))
}

/// Write the revision pinned by `db`. The receipt covers the whole archive.
pub(super) fn pack(root: &Path, db: Connection, destination: &Path) -> Result<Value> {
    outside_workspace(root, destination)?;
    let stage = tempfile::tempdir_in(parent_directory(destination))?;
    let snapshot = stage.path().join(CATALOG);
    drop(super::backup_catalog(db, &snapshot)?);
    let mut archive = ZipWriter::new(tempfile::NamedTempFile::new_in(stage.path())?);
    let catalog = add_file(&mut archive, CATALOG, &snapshot)?;
    // The pinned catalog references immutable content. Stream each object
    // directly into the archive without another on-disk project copy.
    let index = describe(root, &snapshot, &catalog, false, |path, hash| {
        if add_file(&mut archive, &format!("objects/{hash}"), path)? != hash {
            return Err("object_integrity".into());
        }
        Ok(())
    })?;
    let index = serde_json::to_vec(&index)?;
    add(&mut archive, INDEX, index.len() as u64, index.as_slice())?;
    let mut file = archive.finish()?;
    // The writer went back to fill in member headers. Hash the final bytes.
    file.rewind()?;
    let (_, hash) = copy_hashed(&mut file, &mut io::sink())?;
    publish_file(file, destination, &hash, false)?;
    crate::durability::sync_directory(parent_directory(destination))?;
    Ok(json!({"sha256":hash}))
}

/// Restore a snapshot as a new workspace. Nothing becomes visible at the
/// destination before the catalog, index and object inventory all agree.
pub(super) fn unpack(archive: &Path, destination: &Path) -> Result<()> {
    crate::results::regular_file(archive)?;
    let mut input = io::BufReader::new(fs::File::open(archive)?);
    // The ZIP reader tolerates surrounding bytes. Without a comment, the
    // 22-byte end record must close the file.
    let mut end = [0; 4];
    input.seek(SeekFrom::End(-22))?;
    input.read_exact(&mut end)?;
    let mut archive = ZipArchive::new(input)?;
    if end != *b"PK\x05\x06" || archive.offset() != 0 {
        return Err("unexpected_snapshot_bytes".into());
    }
    // This also refuses duplicate names and overlapping members.
    archive.validate_header_consistency()?;

    let mut index = Vec::new();
    copy_member(&mut archive.by_name(INDEX)?, &mut index)?;
    let index: Value = serde_json::from_slice(&index)?;
    if index["schema"] != SCHEMA {
        return Err(unsupported("unsupported_snapshot_schema", &index["schema"]));
    }

    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    let objects = stage.path().join("objects");
    fs::create_dir(&objects)?;
    let mut catalog = String::new();
    let mut extracted = json!({});
    for position in 0..archive.len() {
        let mut member = archive.by_index(position)?;
        let name = std::str::from_utf8(member.name_raw())?.to_owned();
        if name == INDEX {
            continue;
        }
        let object = name.strip_prefix("objects/");
        if name != CATALOG && !object.is_some_and(is_digest) {
            return Err("unexpected_snapshot_member".into());
        }
        let mut output = fs::File::create_new(stage.path().join(&name))?;
        let hash = copy_member(&mut member, &mut output)?;
        output.sync_all()?;
        extracted[&name] = json!(hash);
        match object {
            Some(expected) if expected != hash => return Err("object_integrity".into()),
            Some(_) => {}
            None => catalog = hash,
        }
    }

    // Each described file was extracted from one member. With the index itself,
    // equal counts therefore leave no room for an unreferenced object.
    let mut actual = describe(
        stage.path(),
        &stage.path().join(CATALOG),
        &catalog,
        true,
        |_, _| Ok(()),
    )?;
    // The view and the objects of a later version's entries are not known here:
    // keep every member that the index declares, so that version can read them.
    if actual["catalog"].get("unsupported").is_some() {
        actual["catalog"] = index["catalog"].clone();
        actual["files"] = extracted;
    }
    let files = actual["files"].as_object().map_or(0, |files| files.len());
    // A field that only the index has is optional content of a later version.
    let described = actual.as_object().into_iter().flatten();
    let mut same = described.map(|(field, value)| index[field] == *value);
    if !same.all(|same| same) || files + 1 != archive.len() {
        return Err("snapshot_mismatch".into());
    }
    crate::durability::sync_directory(&objects)?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{self as workspace, digest};

    type Members = Vec<(String, Vec<u8>)>;

    fn call(root: &Path, operation: Value) -> Result<Value> {
        workspace::execute(
            root,
            &json!({"schema":workspace::SCHEMA,"operation":operation}).to_string(),
            None,
        )
    }

    fn create(root: &Path) -> Result<Value> {
        call(root, json!({"name":"create","project_id":"test"}))
    }

    fn append(root: &Path) -> Result<Value> {
        call(
            root,
            json!({"name":"append_record","profile":"study.v1","record_id":"one",
                "fingerprint":"score:1","payload_json":"{\"score\":0.1}"}),
        )
    }

    fn export(root: &Path, destination: &Path) -> Result<Value> {
        let db = Connection::open(root.join(CATALOG))?;
        db.execute_batch("BEGIN")?;
        pack(root, db, destination)
    }

    fn read(path: &Path) -> Result<Members> {
        let mut archive = ZipArchive::new(fs::File::open(path)?)?;
        let mut members = Vec::new();
        for position in 0..archive.len() {
            let mut member = archive.by_index(position)?;
            let name = std::str::from_utf8(member.name_raw())?.to_owned();
            let mut bytes = Vec::new();
            member.read_to_end(&mut bytes)?;
            members.push((name, bytes));
        }
        Ok(members)
    }

    fn write(path: &Path, members: &Members) -> Result<()> {
        let mut archive = ZipWriter::new(fs::File::create(path)?);
        for (name, bytes) in members {
            add(&mut archive, name, bytes.len() as u64, bytes.as_slice())?;
        }
        archive.finish()?;
        Ok(())
    }

    // Export writes the catalog first, then the only object, then the index.
    fn edit(members: &mut Members, change: impl FnOnce(&mut Value)) {
        let mut index = serde_json::from_slice(&members[2].1).unwrap();
        change(&mut index);
        members[2].1 = index.to_string().into_bytes();
    }

    #[test]
    fn roundtrip_preserves_the_revision_and_never_overwrites() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("project");
        let archive = temp.path().join("project.n4w");
        let restored = temp.path().join("restored");
        create(&root)?;
        let object = append(&root)?["result"]["sha256"].clone();
        let orphan = digest(b"orphan");
        fs::write(root.join("objects").join(&orphan), b"orphan")?;

        let receipt = export(&root, &archive)?;
        let bytes = fs::read(&archive)?;
        assert_eq!(receipt, json!({"sha256":digest(&bytes)}));
        let members = read(&archive)?;
        assert_eq!(members[2].0, INDEX);
        let index: Value = serde_json::from_slice(&members[2].1)?;
        let object = object.as_str().ok_or("missing_object")?;
        assert_eq!(
            index["files"],
            json!({(CATALOG): digest(&members[0].1), (format!("objects/{object}")): object})
        );

        let imported = call(&restored, json!({"name":"unpack","archive":archive}))?;
        assert_eq!(imported["revision"], 1);
        assert_eq!(imported, call(&root, json!({"name":"identity"}))?);
        assert!(!restored.join("objects").join(orphan).exists());
        for operation in [
            json!({"name":"list"}),
            json!({"name":"verify_objects"}),
            json!({"name":"read_record","profile":"study.v1","record_id":"one"}),
        ] {
            assert_eq!(call(&restored, operation.clone())?, call(&root, operation)?);
        }

        assert!(export(&root, &archive).is_err());
        assert_eq!(fs::read(&archive)?, bytes);
        assert_eq!(
            export(&root, &root.join("inside.n4w"))
                .unwrap_err()
                .to_string(),
            "inside_workspace"
        );
        let existing = temp.path().join("existing");
        fs::create_dir(&existing)?;
        assert!(unpack(&archive, &existing).is_err());
        assert_eq!(fs::read_dir(&existing)?.count(), 0);
        Ok(())
    }

    #[test]
    fn empty_project_remains_writable_after_import() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("project");
        let archive = temp.path().join("project.n4w");
        let restored = temp.path().join("restored");
        create(&root)?;
        export(&root, &archive)?;
        unpack(&archive, &restored)?;
        assert_eq!(append(&restored)?["revision"], 1);
        Ok(())
    }

    #[test]
    fn import_refuses_changed_receipts_members_and_bytes() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("project");
        let archive = temp.path().join("project.n4w");
        let changed = temp.path().join("changed.n4w");
        let restored = temp.path().join("restored");
        create(&root)?;
        append(&root)?;
        export(&root, &archive)?;
        let original = read(&archive)?;

        let changes: &[fn(&mut Members)] = &[
            |m| {
                edit(m, |index| {
                    index["schema"] = json!("nirs4all.native-snapshot.v2")
                })
            },
            |m| edit(m, |index| index["workspace_id"] = json!("other")),
            |m| edit(m, |index| index["project_id"] = json!("other")),
            |m| edit(m, |index| index["revision"] = json!(2)),
            |m| edit(m, |index| index["catalog"]["records"] = json!([])),
            |m| m[1].1.push(b' '),
            |m| drop(m.remove(0)),
            |m| drop(m.remove(1)),
            |m| drop(m.remove(2)),
            |m| m.push(("../escaped".into(), Vec::new())),
            |m| m.push(("objects/".into(), Vec::new())),
            |m| m.push((format!("objects/{}", digest(b"extra")), b"extra".to_vec())),
            |m| {
                let hash = digest(b"extra");
                let name = format!("objects/{hash}");
                edit(m, |index| index["files"][&name] = json!(hash));
                m.push((name, b"extra".to_vec()));
            },
        ];
        for (case, change) in changes.iter().enumerate() {
            let mut members = original.clone();
            change(&mut members);
            write(&changed, &members)?;
            assert!(unpack(&changed, &restored).is_err(), "change {case}");
            assert!(!restored.exists(), "change {case}");
        }
        assert!(!temp.path().join("escaped").exists());

        // The writer refuses duplicates, so rename a same-length member afterwards.
        let mut members = original.clone();
        members.push(("workspace.copy".into(), original[2].1.clone()));
        write(&changed, &members)?;
        let mut bytes = fs::read(&changed)?;
        for at in 0..bytes.len() {
            if bytes[at..].starts_with(b"workspace.copy") {
                bytes[at..at + INDEX.len()].copy_from_slice(INDEX.as_bytes());
            }
        }
        fs::write(&changed, bytes)?;
        assert!(unpack(&changed, &restored).is_err());

        let bytes = fs::read(&archive)?;
        for surrounded in [[&bytes[..], b"x"].concat(), [&b"x"[..], &bytes].concat()] {
            fs::write(&changed, surrounded)?;
            assert!(unpack(&changed, &restored).is_err());
        }

        // An unchanged rewrite imports, and no refusal left a stage behind.
        write(&changed, &original)?;
        unpack(&changed, &restored)?;
        assert_eq!(fs::read_dir(temp.path())?.count(), 4);
        Ok(())
    }

    fn set(index: &mut Value, pointer: &str, value: Option<&Value>) {
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        let key = key.replace("~1", "/").replace("~0", "~");
        let parent = index.pointer_mut(parent).unwrap().as_object_mut().unwrap();
        match value {
            Some(value) => drop(parent.insert(key, value.clone())),
            None => assert!(parent.remove(&key).is_some(), "{pointer}"),
        }
    }

    /// Apply one change of the shared cases, as the JavaScript test does.
    fn apply(members: &mut Members, change: &Value) {
        let position = |members: &Members, name: &str| {
            members.iter().position(|(path, _)| path == name).unwrap()
        };
        let (_, index) = members.remove(position(members, INDEX));
        let mut index = String::from_utf8(index).unwrap();
        if let Some(rewrite) = change["rewrite"].as_array() {
            let [path, from, to] = [0, 1, 2].map(|i| rewrite[i].as_str().unwrap());
            let at = position(members, path);
            let member = &mut members[at];
            // One character for each byte, since a member may be a Parquet file.
            let text: String = member.1.iter().map(|&byte| char::from(byte)).collect();
            assert!(text.contains(from), "{path}");
            let text = text.replace(from, to);
            member.1 = text.chars().map(|c| u8::try_from(c).unwrap()).collect();
            let hash = digest(&member.1);
            member.0 = format!("objects/{hash}");
            index = index.replace(path.strip_prefix("objects/").unwrap(), &hash);
        }
        let mut index: Value = serde_json::from_str(&index).unwrap();
        for (pointer, value) in change["set"].as_object().into_iter().flatten() {
            set(&mut index, pointer, Some(value));
        }
        for pointer in change["unset"].as_array().into_iter().flatten() {
            set(&mut index, pointer.as_str().unwrap(), None);
        }
        if let Some(pointer) = change["repeat"].as_str() {
            let entries = index.pointer_mut(pointer).unwrap().as_array_mut().unwrap();
            entries.push(entries[0].clone());
        }
        if let Some(name) = change["append"].as_str() {
            let at = position(members, name);
            members[at].1.push(b' ');
        }
        for name in change["remove"].as_array().into_iter().flatten() {
            members.remove(position(members, name.as_str().unwrap()));
        }
        for (name, text) in change["add"].as_object().into_iter().flatten() {
            members.push((name.clone(), text.as_str().unwrap().into()));
        }
        for (from, to) in change["rename"].as_object().into_iter().flatten() {
            let at = position(members, from);
            members[at].0 = to.as_str().unwrap().into();
        }
        members.push((INDEX.into(), index.to_string().into_bytes()));
        if change["reverse"] == true {
            members.reverse();
        }
    }

    /// The members of a workspace with one run and one record that refers to it.
    fn with_a_run(folder: &Path) -> Result<Members> {
        let root = folder.join("project");
        call(&root, json!({"name":"create","project_id":"snapshots"}))?;
        let model =
            json!({"class": "n4m:models.pls.pls_regression", "params": {"n_components": 1}});
        let request = json!({"dataset": crate::run_result::tests::data(),
            "pipeline": [{"model": model}], "workspace": root});
        let library = std::env::var("NIRS4ALL_METHODS_LIB")?;
        crate::pipeline_workflow::run(&request, "spectra", library.as_ref(), "run:snapshot")?;
        let listed = call(&root, json!({"name":"list"}))?;
        let run = &listed["result"]["runs"][0];
        call(
            &root,
            json!({"name":"append_record","profile":"study.v1","record_id":"one",
                "fingerprint":"score:1","payload_json":"{\"score\":0.1}",
                "references":[{"kind":"run","run_id":"run:snapshot","sha256":run["sha256"]}]}),
        )?;
        let archive = folder.join("project.n4w");
        export(&root, &archive)?;
        read(&archive)
    }

    #[test]
    fn shared_cases_are_accepted_or_refused() -> Result<()> {
        if !crate::methods::test_runtime::available() {
            return Ok(());
        }
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/parity/fixtures/workspace_snapshot_v2");
        let temp = tempfile::tempdir()?;
        let original = with_a_run(temp.path())?;
        let index = original.iter().find(|(name, _)| name == INDEX).unwrap();
        let index: Value = serde_json::from_slice(&index.1)?;
        let run = &index["catalog"]["runs"][0];
        let record = &index["catalog"]["records"][0];
        let mut cases = fs::read_to_string(fixtures.join("cases.json"))?;
        for (name, entry) in [
            ("{experiment}", run),
            ("{model}", &run["members"]["model.n4a"]),
            ("{scores}", &run["members"]["results/score_set.json"]),
            ("{record}", record),
        ] {
            cases = cases.replace(name, entry["sha256"].as_str().unwrap());
        }
        let scores = format!(
            "objects/{}",
            run["members"]["results/score_set.json"]["sha256"]
                .as_str()
                .unwrap()
        );
        let (_, scores) = original.iter().find(|(name, _)| *name == scores).unwrap();
        let scores: Value = serde_json::from_slice(scores)?;
        let score = scores["reports"][0]["metrics"]["rmse"].to_string();
        let shared: Value = serde_json::from_str(&cases.replace("{score}", &score))?;
        for (position, case) in shared["cases"].as_array().unwrap().iter().enumerate() {
            let changed = temp.path().join(format!("{position}.n4w"));
            let restored = temp.path().join(position.to_string());
            let mut members = original.clone();
            apply(&mut members, &case["change"]);
            write(&changed, &members)?;
            let result = unpack(&changed, &restored);
            assert_eq!(result.is_ok(), case["accept"] == true, "{}", case["name"]);
            assert_eq!(restored.exists(), result.is_ok(), "{}", case["name"]);
        }
        Ok(())
    }
}
