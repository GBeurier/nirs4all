//! Append-only local project history. The catalog contains references, never
//! executable paths. Only an explicit native prediction may load Methods.
mod failed_runs;
mod merge;
mod recipes;
mod records;
pub(crate) mod runs;
mod saved_predictions;
mod snapshot;

use dag_ml_data_crate::frame::Frame;
use nirs4all_io_core::dataset::{Built, CheckedDataset, Dataset};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::ask::question::OneOrMore;
use crate::ask::Results;
use crate::open_model::OpenModel;
use crate::request::{Datasets, Request};
pub use runs::{Dates, Filter, Order, Status};

pub(crate) const SCHEMA: &str = "nirs4all.native-workspace.v1";
pub(crate) const CATALOG: &str = "catalog.sqlite";
/// The form of the tables and of the entries.
const LAYOUT: i64 = 3;
/// A file among the objects, see [`in_use`].
const LOCK: &str = "lock";
const WORKSPACE_TABLE: &str = "CREATE TABLE workspace(id TEXT PRIMARY KEY, project TEXT NOT NULL)";
// One public revision names one committed publication. A run and its
// companion record have distinct kinds but become visible together.
const ENTRIES_TABLE: &str = "CREATE TABLE entries(
            revision INTEGER NOT NULL, id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
            metadata TEXT NOT NULL, PRIMARY KEY(revision, kind)
         )";

fn catalog_layout(db: &Connection) -> Result<()> {
    match db.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))? {
        LAYOUT => Ok(()),
        version => Err(unsupported("unsupported_workspace_version", version)),
    }
}
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn unsupported(code: &str, what: impl std::fmt::Display) -> Box<dyn std::error::Error> {
    format!("{code}: this version of nirs4all does not read {what}").into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    schema: String,
    #[serde(default)]
    read_only: bool,
    #[serde(default, deserialize_with = "expected_revision")]
    expected_revision: Option<i64>,
    /// An opened handle pins this revision. A snapshot can still read it after a write.
    #[serde(default, deserialize_with = "expected_revision")]
    opened_revision: Option<i64>,
    #[serde(default)]
    snapshot: bool,
    /// Read the catalog as it was at this revision, after later commits.
    #[serde(default, deserialize_with = "expected_revision")]
    at_revision: Option<i64>,
    #[serde(default, deserialize_with = "expected_workspace_id")]
    expected_workspace_id: Option<String>,
    operation: Operation,
}

fn expected_workspace_id<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(input).map(Some)
}

// Only omission disables the precondition. An explicit null must not do so.
fn expected_revision<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<i64>, D::Error> {
    let revision = i64::deserialize(input)?;
    if revision < 0 {
        return Err(serde::de::Error::custom("invalid_expected_revision"));
    }
    Ok(Some(revision))
}

/// The state of the catalogue that a reader saw.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Pins {
    /// Refuse when the workspace has changed since.
    #[serde(deserialize_with = "expected_revision")]
    pub expected_revision: Option<i64>,
    /// Read the workspace as it was at this revision.
    #[serde(deserialize_with = "expected_revision")]
    pub at_revision: Option<i64>,
    #[serde(deserialize_with = "expected_workspace_id")]
    pub expected_workspace_id: Option<String>,
}

// Keep the wire name and catalog access mode with the request fields.
// Both the parser and discovery use the same declaration for every operation.
macro_rules! workspace_operations {
    (read) => { true };
    (write) => { false };
    ($( $access:ident $name:literal => $variant:ident $fields:tt ),+ $(,)?) => {
        #[derive(Deserialize)]
        #[serde(tag = "name", deny_unknown_fields)]
        enum Operation {
            $(#[serde(rename = $name)] $variant $fields,)+
        }

        impl Operation {
            fn read_only(&self) -> bool {
                match self {
                    $(Self::$variant { .. } => workspace_operations!($access),)+
                }
            }
        }

        /// Describe the native workspace protocol without opening a project.
        /// Read-only operations can still write external files or run prediction.
        pub fn describe() -> Value {
            let mut operations = json!({});
            $(operations[$name] = json!({"read_only":workspace_operations!($access)});)+
            json!({
                "schema": "nirs4all.native-workspace-capabilities.v1",
                "request_schema": SCHEMA,
                "operations": operations,
            })
        }
    };
}

workspace_operations! {
    write "create" => Create {
        project_id: String,
        #[serde(default)]
        allow_existing_directory: bool,
        /// Folders of results to add. The workspace appears with all of them, or not at all.
        folders: Option<Vec<PathBuf>>,
    },
    write "register_dataset" => RegisterDataset {
        dataset_id: String,
        /// The file of a dataset, which the workspace keeps as it is.
        artifact: Option<PathBuf>,
        /// In place of a file: a dataset of the request, which the workspace keeps as its frame.
        dataset: Option<Value>,
        #[serde(default)]
        retain: bool,
    },
    read "verify_dataset" => VerifyDataset {
        dataset_id: String,
        artifact: Option<PathBuf>,
        dataset: Option<Value>,
    },
    read "export_dataset" => ExportDataset {
        dataset_id: String,
        destination: PathBuf,
    },
    write "save_recipe" => SaveRecipe(Box<recipes::Save>),
    read "find_recipes" => FindRecipes(recipes::Find),
    read "read_recipe" => ReadRecipe {
        recipe_id: String,
    },
    write "remove_recipe" => RemoveRecipe {
        recipe_id: String,
    },
    write "register" => Register {
        artifact_id: String,
        controller: String,
        requirements: Vec<Requirement>,
        state: Option<OpaqueState>,
    },
    write "remove_run" => RemoveRun {
        workspace_id: Option<String>,
        run: OneOrMore<String>,
    },
    write "remove_predictions" => RemovePredictions {
        run: String,
        models: OneOrMore<String>,
        /// Only count the bytes.
        #[serde(default)]
        dry_run: bool,
    },
    write "set_project" => SetProject {
        run: OneOrMore<String>,
        /// Null takes the runs out of their project.
        project: Option<String>,
    },
    read "projects" => Projects {},
    write "rename_project" => RenameProject {
        project: String,
        new_name: String,
    },
    write "retire_referenced_runs" => RetireReferencedRuns(records::Record),
    read "verify_objects" => VerifyObjects {},
    read "backup" => Backup {
        path: PathBuf,
    },
    read "pack" => Pack {
        path: PathBuf,
    },
    write "unpack" => Unpack {
        archive: PathBuf,
    },
    write "add" => Add {
        /// A folder of results.
        results: PathBuf,
        /// The project of these runs.
        project: Option<String>,
        /// A record that refers to these runs, visible with them.
        record: Option<records::Record>,
    },
    write "record_failed_run" => RecordFailedRun(failed_runs::FailedRun),
    write "merge" => Merge {
        source: PathBuf,
        /// Only what was made on these datasets.
        dataset: Option<OneOrMore<String>>,
    },
    read "export_run" => ExportRun {
        run: String,
        destination: PathBuf,
    },
    read "export_model" => ExportModel {
        run: String,
        /// The one that `best` predicts with, when absent.
        model: Option<String>,
        #[serde(default)]
        contents: crate::model_contents::Contents,
        destination: PathBuf,
    },
    read "export_state" => ExportState {
        artifact_id: String,
        destination: PathBuf,
    },
    read "identity" => Identity {},
    read "list" => List {
        #[serde(default)]
        verify_objects: bool,
    },
    read "find_runs" => FindRuns(runs::Filter),
    write "save_predictions" => SavePredictions {
        /// A folder of results with the predictions of one model.
        predictions: PathBuf,
        /// The name that they get: `name` is the one of the operation.
        saved_as: String,
        #[serde(default)]
        metadata: Value,
    },
    read "saved_predictions" => SavedPredictions {},
    write "append_record" => AppendRecord(records::Record),
    read "read_record" => ReadRecord {
        profile: String,
        record_id: String,
    },
    read "read_records" => ReadRecords {
        profile: String,
        #[serde(default)]
        offset: u64,
        limit: Option<u64>,
    },
    read "predict_matrix" => PredictMatrix {
        run: String,
        model: Option<String>,
        x: Option<Vec<Vec<f64>>>,
        // Without them, `predict:1`, `predict:2`...
        sample_ids: Option<Vec<String>>,
        // The text columns that a branch by metadata reads.
        metadata: Option<Value>,
        // In place of the three others: the rows with their sources and metadata.
        dataset: Option<Value>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpaqueState {
    artifact: PathBuf,
    codec: String,
    sha256: String,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Requirement {
    node: String,
    runtime: String,
    lock_sha256: String,
}

fn requirement_nodes(requirements: &[Requirement]) -> Result<std::collections::BTreeSet<&str>> {
    let mut nodes = std::collections::BTreeSet::new();
    if requirements.is_empty() {
        return Err("missing_requirements".into());
    }
    for requirement in requirements {
        identifier(&requirement.node)?;
        identifier(&requirement.runtime)?;
        if !is_digest(&requirement.lock_sha256) || !nodes.insert(requirement.node.as_str()) {
            return Err("invalid_requirement".into());
        }
    }
    Ok(nodes)
}

fn identifier(id: &str) -> Result<()> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
    {
        return Err("invalid_identifier".into());
    }
    Ok(())
}

pub(crate) fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn create(root: &Path, project: &str, allow_existing_directory: bool) -> Result<()> {
    identifier(project)?;
    // Frameworks often allocate a directory before starting a run. Reserve
    // the two project names only, and publish the catalog last in this mode.
    let existing = allow_existing_directory && root.try_exists()?;
    let parent = if existing {
        root
    } else {
        parent_directory(root)
    };
    let stage = tempfile::tempdir_in(parent)?;
    let db = Connection::open(stage.path().join(CATALOG))?;
    db.execute_batch(&format!("BEGIN; PRAGMA user_version={LAYOUT};"))?;
    db.execute_batch(WORKSPACE_TABLE)?;
    db.execute_batch(ENTRIES_TABLE)?;
    db.execute(
        "INSERT INTO workspace VALUES(lower(hex(randomblob(16))), ?1)",
        [project],
    )?;
    db.execute_batch("COMMIT")?;
    drop(db);
    if existing {
        let objects = new_objects(root)?;
        let (catalog, target) = (stage.path().join(CATALOG), root.join(CATALOG));
        let published = match fs::hard_link(&catalog, &target) {
            // No hard links on this disk. `objects` reserves the project, so no other writer is here.
            Err(_) if !target.try_exists()? => fs::rename(&catalog, &target),
            linked => linked,
        };
        if let Err(error) = published {
            let _ = fs::remove_file(objects.join(LOCK));
            let _ = fs::remove_dir(&objects);
            return Err(error.into());
        }
        crate::durability::sync_directory(root)?;
        return Ok(());
    }
    new_objects(stage.path())?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), root)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

/// Make the folder of the objects.
fn new_objects(root: &Path) -> Result<PathBuf> {
    let objects = root.join("objects");
    fs::create_dir(&objects)?;
    fs::File::create_new(objects.join(LOCK))?;
    Ok(objects)
}

/// While a program holds this file, no other one deletes an object. Who writes objects holds it
/// until the catalogue names them, and who copies objects until it has them.
fn in_use(root: &Path) -> Result<fs::File> {
    let path = root.join("objects").join(LOCK);
    let file = fs::File::open(&path).or_else(|_| fs::File::create(&path));
    let file = file.map_err(|error| format!("{}: {error}", path.display()))?;
    // A disk without locks also refuses the one of `delete_unused`, which then deletes nothing.
    let _ = file.lock_shared();
    Ok(file)
}

/// Delete those of these objects that no entry names. This comes after the commit that removed
/// them: a crash between the two leaves files without a use, that `backup` does not copy.
fn delete_unused(root: &Path, hashes: &BTreeSet<String>) -> Result<()> {
    if hashes.is_empty() {
        return Ok(());
    }
    let lock = fs::File::create(root.join("objects").join(LOCK))?;
    if lock.lock().is_err() {
        return Ok(());
    }
    let view = list(&connect(root, false)?)?.complete()?;
    let used = references(&view)?;
    for hash in hashes.iter().filter(|hash| !used.contains(hash.as_str())) {
        // Windows keeps a file that a program reads.
        let _ = fs::remove_file(root.join("objects").join(hash));
    }
    Ok(())
}

fn lookup(db: &Connection, id: &str, kind: &str) -> Result<Value> {
    lookup_optional(db, id, kind)?.ok_or_else(|| "unknown_entry".into())
}

fn lookup_optional(db: &Connection, id: &str, kind: &str) -> Result<Option<Value>> {
    let text: Option<String> = db
        .query_row(
            "SELECT metadata FROM entries WHERE id=?1 AND kind=?2",
            [id, kind],
            |row| row.get(0),
        )
        .optional()?;
    Ok(text.as_deref().map(serde_json::from_str).transpose()?)
}

// Expensive validation and staging happen before acquiring a writer lock.
// An interrupted append may leave an unreachable object, never a partial row.
fn publish(root: &Path, bytes: &[u8], hash: &str) -> Result<()> {
    let objects = root.join("objects");
    let path = objects.join(hash);
    let mut stage = tempfile::NamedTempFile::new_in(&objects)?;
    stage.write_all(bytes)?;
    publish_file(stage, &path, hash, true)
}

// Copy inert bytes with bounded working memory. Check the bytes actually
// written, even when the caller supplied a path to a mutable source.
fn stage_file(source: &Path, parent: &Path) -> Result<(tempfile::NamedTempFile, String)> {
    let mut stage = tempfile::NamedTempFile::new_in(parent)?;
    let mut input = fs::File::open(source)?;
    let mut buffer = [0; 65536];
    let mut hash = Sha256::new();
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        stage.write_all(&buffer[..n])?;
    }
    Ok((stage, format!("{:x}", hash.finalize())))
}

fn copy_verified(source: &Path, target: &Path, expected: &str, deduplicate: bool) -> Result<()> {
    let (stage, actual) = stage_file(source, parent_directory(target))?;
    if actual != expected {
        return Err("object_integrity".into());
    }
    publish_file(stage, target, expected, deduplicate)
}

// The caller synchronises the folder, once for all its files. `publication`
// does it for the objects.
fn publish_file(
    stage: tempfile::NamedTempFile,
    target: &Path,
    expected: &str,
    deduplicate: bool,
) -> Result<()> {
    stage.as_file().sync_all()?;
    if let Err(error) = stage.persist_noclobber(target) {
        let exists = error.error.kind() == std::io::ErrorKind::AlreadyExists;
        match (exists, deduplicate) {
            (true, true) => drop(verified_size(target, expected)?),
            (true, false) => return Err(error.into()),
            // This disk has no exclusive rename. The name of an object is the
            // hash of its bytes, so a second copy may replace the first.
            (false, true) => drop(error.file.persist(target)?),
            (false, false) => {
                crate::publication::publish_file_noreplace(error.file.path(), target)?;
            }
        }
    }
    Ok(())
}

/// Refuse a link and a folder.
fn regular_file(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(found) if found.is_file() => Ok(()),
        Ok(_) => Err(format!("{} is not a regular file", path.display()).into()),
        Err(error) => Err(format!("{}: {error}", path.display()).into()),
    }
}

fn verified_size(path: &Path, expected: &str) -> Result<u64> {
    let mut hash = Sha256::new();
    let bytes = std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err("object_integrity".into());
    }
    Ok(bytes)
}

fn outside_workspace(root: &Path, destination: &Path) -> Result<()> {
    if parent_directory(destination)
        .canonicalize()?
        .starts_with(root.canonicalize()?)
    {
        return Err("inside_workspace".into());
    }
    Ok(())
}

fn reference(entry: &Value) -> Result<&str> {
    entry["sha256"]
        .as_str()
        .filter(|h| is_digest(h))
        .ok_or_else(|| "invalid_reference".into())
}

fn export_object(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let hash = reference(entry)?;
    copy_verified(&root.join("objects").join(hash), destination, hash, false)?;
    crate::durability::sync_directory(parent_directory(destination))?;
    Ok(())
}

fn backup_catalog(db: Connection, path: &Path) -> Result<Connection> {
    let mut saved = Connection::open(path)?;
    // The existing read transaction pins the revision in the response.
    // Release it before reading any potentially large immutable objects.
    let result = rusqlite::backup::Backup::new(&db, &mut saved)?.step(-1)?;
    if result != rusqlite::backup::StepResult::Done {
        return Err("backup_busy".into());
    }
    Ok(saved)
}

fn backup(root: &Path, db: Connection, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    let saved = backup_catalog(db, &stage.path().join(CATALOG))?;
    let view = list(&saved)?.complete()?;
    drop(saved);
    let objects = new_objects(stage.path())?;
    visit_objects(root, &references(&view)?, |source, hash| {
        copy_verified(source, &objects.join(hash), hash, false)
    })?;
    crate::durability::sync_directory(&objects)?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

/// The objects that an entry names.
fn objects_of<'a>(entry: &'a Value) -> Result<Vec<&'a str>> {
    if let Some(members) = entry["members"].as_object() {
        let hash = |member: &'a Value| member.as_str().filter(|hash| is_digest(hash));
        let hashes = members
            .values()
            .map(|member| hash(member).ok_or("invalid_reference"));
        return Ok(hashes.collect::<std::result::Result<_, _>>()?);
    }
    // The state of a model of another program, or a dataset that is only registered.
    let named = [entry, &entry["state"]].into_iter();
    let named = named.filter(|entry| entry.get("sha256").is_some());
    named.map(reference).collect()
}

/// The objects of these entries. A staged or an abandoned file is in none of them, even when a
/// writer publishes it while the objects are read.
fn references(view: &Catalog) -> Result<BTreeSet<&str>> {
    let (datasets, others) = (view.datasets.iter(), view.unavailable.iter());
    let entries = datasets.chain(&view.runs).chain(&view.predictions);
    let mut hashes = BTreeSet::new();
    for entry in entries.chain(&view.records).chain(others) {
        hashes.extend(objects_of(entry)?);
    }
    Ok(hashes)
}

fn visit_objects(
    root: &Path,
    hashes: &BTreeSet<&str>,
    mut visit: impl FnMut(&Path, &str) -> Result<()>,
) -> Result<()> {
    let objects = root.join("objects");
    if !fs::symlink_metadata(&objects)?.is_dir() {
        return Err("invalid_object_directory".into());
    }
    for hash in hashes {
        let path = objects.join(hash);
        regular_file(&path)?;
        visit(&path, hash)?;
    }
    Ok(())
}

fn checked_revision(db: &Connection, expected: Option<i64>) -> Result<i64> {
    let current = db.query_row("SELECT coalesce(max(revision),0) FROM entries", [], |row| {
        row.get::<_, i64>(0)
    })?;
    if expected.is_some_and(|revision| revision != current) {
        return Err("revision_conflict".into());
    }
    Ok(current)
}

// An earlier state is the rows up to its revision. A removal, and a change of
// the entry of a run, rewrite older rows: no state before them is left.
// Unqualified queries on this connection then see the view, not the table.
fn select_revision(db: &Connection, revision: i64) -> Result<i64> {
    let rewritten = db
        .prepare(
            "SELECT 1 FROM entries WHERE
             (kind LIKE 'removed\\_%' ESCAPE '\\' AND json_extract(metadata,'$.removed_revision')>?1)
             OR (kind IN ('run','failed_run') AND json_extract(metadata,'$.revised')>?1)",
        )?
        .exists([revision])?;
    if rewritten || revision > checked_revision(db, None)? {
        return Err("revision_conflict".into());
    }
    db.execute_batch(&format!(
        "CREATE TEMP VIEW entries AS SELECT * FROM main.entries WHERE revision<={revision}"
    ))?;
    Ok(revision)
}

// Take the writer lock only after staging. A competing writer cannot advance
// the catalog between the comparison and publication, even for a multi-row import.
// A listed entry must find its objects after a crash, so their folder comes first.
fn publication<'a>(
    db: &'a mut Connection,
    root: &Path,
    expected: Option<i64>,
) -> Result<(rusqlite::Transaction<'a>, i64)> {
    crate::durability::sync_directory(&root.join("objects"))?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let revision = checked_revision(&tx, expected)?
        .checked_add(1)
        .ok_or("revision_overflow")?;
    Ok((tx, revision))
}

fn insert(
    db: &mut Connection,
    root: &Path,
    id: &str,
    kind: &str,
    metadata: Value,
    expected: Option<i64>,
) -> Result<i64> {
    identifier(id)?;
    let (tx, next) = publication(db, root, expected)?;
    let revision = insert_entry(&tx, next, id, kind, metadata)?;
    tx.commit()?;
    Ok(revision)
}

fn insert_entry(
    tx: &rusqlite::Transaction<'_>,
    next: i64,
    id: &str,
    kind: &str,
    metadata: Value,
) -> Result<i64> {
    let existing = tx
        .query_row(
            "SELECT revision, kind, metadata FROM entries WHERE id=?1",
            [id],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            },
        )
        .optional()?;
    if let Some((revision, stored_kind, text)) = existing {
        if stored_kind != kind || serde_json::from_str::<Value>(&text)? != metadata {
            return Err("identity_conflict".into());
        }
        return Ok(revision);
    }
    tx.execute(
        "INSERT INTO entries(revision,id,kind,metadata) VALUES(?1,?2,?3,?4)",
        params![next, id, kind, metadata.to_string()],
    )?;
    Ok(next)
}

/// A dataset that a request gives.
enum GivenDataset<'a> {
    /// The file of a user: a frame, or the written form in JSON.
    File(Vec<u8>),
    /// The data of a program.
    Typed(&'a CheckedDataset),
}

impl<'a> GivenDataset<'a> {
    fn of(
        artifact: Option<&Path>,
        dataset: Option<&Value>,
        datasets: &'a Datasets,
    ) -> Result<Self> {
        match (artifact, dataset) {
            (Some(path), None) => {
                regular_file(path)?;
                Ok(Self::File(fs::read(path)?))
            }
            (None, Some(field)) => Ok(Self::Typed(datasets.of(field)?)),
            _ => Err("give the dataset as `artifact`, its file, or as `dataset`".into()),
        }
    }

    /// The identity of the content, which IO defines: a frame and a JSON file of one dataset have
    /// the same one.
    fn fingerprint(&self) -> Result<String> {
        let identity = match self {
            Self::File(bytes) => read_dataset(bytes)?.identity(),
            Self::Typed(data) => data.identity(),
        };
        Ok(identity.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    /// The bytes that the workspace keeps: the file of a user as it is, or a frame.
    fn bytes(self) -> Vec<u8> {
        match self {
            Self::File(bytes) => bytes,
            Self::Typed(data) => data.frame().frame().write(),
        }
    }
}

/// The dataset of a file that a workspace keeps.
fn read_dataset(bytes: &[u8]) -> Result<CheckedDataset> {
    let read = || -> std::result::Result<Built, String> {
        if bytes.starts_with(b"N4F1") {
            let frame = Frame::read(bytes).map_err(|error| error.to_string())?;
            return crate::dataset_read::dataset_of_frame((frame, Vec::new()));
        }
        let written: Value = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        Dataset::from_record(&written)
    };
    let data = read().and_then(|built| built.dataset.check());
    Ok(data.map_err(|error| format!("invalid_dataset: {error}"))?)
}

// A caller can register a dataset independently or supply it together with
// a record. In both cases fingerprint and retain the same bytes.
fn stage_dataset(
    root: &Path,
    dataset_id: &str,
    given: GivenDataset,
    retain: bool,
    expected_hash: Option<&str>,
) -> Result<Value> {
    identifier(dataset_id)?;
    let mut entry = json!({
        "dataset_id":dataset_id, "input_content_fingerprint":given.fingerprint()?
    });
    if retain {
        let bytes = given.bytes();
        let hash = digest(&bytes);
        if expected_hash.is_some_and(|expected| expected != hash) {
            return Err("record_reference_mismatch".into());
        }
        publish(root, &bytes, &hash)?;
        entry["sha256"] = json!(hash);
    }
    Ok(entry)
}

fn read_object(root: &Path, hash: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(root.join("objects").join(hash))?;
    if digest(&bytes) != hash {
        return Err("object_integrity".into());
    }
    Ok(bytes)
}

#[derive(Serialize)]
struct Catalog {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    datasets: Vec<Value>,
    recipes: Vec<Value>,
    runs: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    failed_runs: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    predictions: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    records: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    removed_runs: Vec<Value>,
    unavailable: Vec<Value>,
    /// Entries of another version: named, so that the others stay readable.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unsupported: Vec<Value>,
}

impl Catalog {
    /// Refuse to verify or copy a project with objects that this version cannot find.
    fn complete(self) -> Result<Self> {
        match self.unsupported.first() {
            Some(entry) => Err(unsupported("unsupported_entry", entry)),
            None => Ok(self),
        }
    }
}

fn list(db: &Connection) -> Result<Catalog> {
    let mut entries = db.prepare("SELECT kind,metadata,id FROM entries ORDER BY revision")?;
    let mut rows = entries.query([])?;
    let mut datasets = Vec::new();
    let mut recipes = Vec::new();
    let mut runs = Vec::new();
    let mut failed_runs = Vec::new();
    let mut predictions = Vec::new();
    let mut records = Vec::new();
    let mut removed_runs = Vec::new();
    let mut unavailable = Vec::new();
    let mut unsupported = Vec::new();
    while let Some(row) = rows.next()? {
        let value = serde_json::from_str::<Value>(&row.get::<_, String>(1)?)?;
        match row.get::<_, String>(0)?.as_str() {
            "dataset" => datasets.push(value),
            "recipe" => recipes.push(value),
            runs::KIND => runs.push(value),
            failed_runs::KIND => failed_runs.push(value),
            // The name is free again, so nothing is left to list.
            "removed_recipe" | "removed_failed_run" => {}
            "prediction" => predictions.push(value),
            "record" => records.push(value),
            "removed_run" => removed_runs.push(value),
            "external" => unavailable.push(value),
            kind => unsupported.push(json!({"id":row.get::<_, String>(2)?, "kind":kind})),
        }
    }
    Ok(Catalog {
        datasets,
        recipes,
        failed_runs: failed_runs::unfinished(failed_runs, &runs),
        runs,
        predictions,
        records,
        removed_runs,
        unavailable,
        unsupported,
    })
}

fn verified_inventory(root: &Path, view: &Catalog) -> Result<(usize, u64)> {
    let mut count = 0usize;
    let mut bytes = 0u64;
    visit_objects(root, &references(view)?, |path, hash| {
        bytes = bytes
            .checked_add(verified_size(path, hash)?)
            .ok_or("object_bytes_overflow")?;
        count += 1;
        Ok(())
    })?;
    Ok((count, bytes))
}

// Reserve the run ID permanently. Readers can continue streaming objects
// from a previous snapshot after they release their SQLite transaction.
fn remove_runs(
    db: &mut Connection,
    root: &Path,
    workspace_id: &str,
    runs: &[String],
    expected: Option<i64>,
) -> Result<(i64, Vec<Value>)> {
    let previous = expected.ok_or("revision_required")?;
    let (tx, mut next) = publication(db, root, Some(previous))?;
    if !tx
        .prepare("SELECT 1 FROM workspace WHERE id=?1")?
        .exists([workspace_id])?
    {
        return Err("workspace_identity_mismatch".into());
    }
    if runs.is_empty() {
        return Err("name the runs to remove".into());
    }
    let (mut revision, mut receipts) = (0, Vec::new());
    for run_id in runs {
        let receipt = remove_run(&tx, run_id, next)?;
        let removed = receipt["removed_revision"].as_i64();
        revision = revision.max(removed.ok_or("invalid_reference")?);
        next = next.max(revision + 1);
        receipts.push(receipt);
    }
    tx.commit()?;
    Ok((revision, receipts))
}

fn remove_run(tx: &rusqlite::Transaction<'_>, run_id: &str, revision: i64) -> Result<Value> {
    if let Some(receipt) = lookup_optional(tx, run_id, "removed_run")? {
        return Ok(receipt);
    }
    let attempts = failed_runs::remove(tx, run_id, revision)?;
    if let (Some(receipt), None) = (attempts, lookup_optional(tx, run_id, runs::KIND)?) {
        return Ok(receipt);
    }
    let receipt = retirement_receipt(tx, run_id, revision)?;
    // This receipt publishes the new revision even when a complementary
    // index used to hold the highest revision.
    tx.execute(
        "UPDATE entries SET revision=?1,kind='removed_run',metadata=?2 WHERE id=?3",
        params![revision, receipt.to_string(), run_id],
    )?;
    Ok(receipt)
}

fn retirement_receipt(
    tx: &rusqlite::Transaction<'_>,
    run_id: &str,
    revision: i64,
) -> Result<Value> {
    let entry = lookup(tx, run_id, runs::KIND)?;
    Ok(json!({"run_id":run_id, "sha256":reference(&entry)?, "removed_revision":revision}))
}

/// The results of the runs that `filter` accepts, opened as they are at `pins`. Their predictions
/// are read when a question needs them. A failed run has its error and its trials.
pub fn results(root: &Path, pins: &Pins, filter: &Filter) -> Result<Results> {
    runs::results(root, pins, filter)
}

/// A fitted model of a run: the one with this id, or the one that `best` predicts with.
pub fn model(root: &Path, run: &str, id: Option<&str>) -> Result<OpenModel> {
    let root = folder_of(root);
    let opened = open_catalog(root, false, &Pins::default())?;
    runs::model(root, &runs::entry(&opened.db, run)?, id)
}

/// Keep the predictions that a model made of new samples. `metadata` is what the user says of them.
pub fn save_predictions(
    root: &Path,
    name: &str,
    store: &dag_ml_results::store::RunStore,
    metadata: Value,
) -> Result<()> {
    saved_predictions::save(folder_of(root), name, store, metadata)
}

/// The predictions that the workspace keeps under `name`.
pub fn load_predictions(root: &Path, pins: &Pins, name: &str) -> Result<Results> {
    saved_predictions::load(root, pins, name)
}

/// The file of the catalog names its folder.
fn folder_of(root: &Path) -> &Path {
    match root.parent() {
        Some(folder) if root.ends_with(CATALOG) && root.is_file() => folder,
        _ => root,
    }
}

/// Whether a path is the folder of a workspace, or its catalog.
pub(crate) fn is_workspace(path: &Path) -> bool {
    folder_of(path).join(CATALOG).is_file()
}

struct Opened {
    db: Connection,
    /// Held until this is dropped: no other program deletes an object.
    in_use: fs::File,
    id: String,
    project: String,
    revision: i64,
}

fn connect(root: &Path, write: bool) -> Result<Connection> {
    // A writer killed during its commit leaves a journal, which SQLite cannot roll back read-only.
    let interrupted = root.join(format!("{CATALOG}-journal")).exists();
    let flags = if write || interrupted {
        OpenFlags::SQLITE_OPEN_READ_WRITE
    } else {
        OpenFlags::SQLITE_OPEN_READ_ONLY
    };
    let db = Connection::open_with_flags(root.join(CATALOG), flags)?;
    catalog_layout(&db)?;
    Ok(db)
}

/// Open the catalog. A reader keeps one revision until it drops the connection.
fn open_catalog(root: &Path, write: bool, pins: &Pins) -> Result<Opened> {
    if !root.join(CATALOG).try_exists()? {
        return Err(format!("{} holds no workspace", root.display()).into());
    }
    // Before the revision, so that the objects of this revision are all there.
    let in_use = in_use(root)?;
    let db = connect(root, write)?;
    if !write {
        db.execute_batch("BEGIN")?;
    }
    let (id, project): (String, String) =
        db.query_row("SELECT id,project FROM workspace", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
    if pins
        .expected_workspace_id
        .as_ref()
        .is_some_and(|own| *own != id)
    {
        return Err("workspace_identity_mismatch".into());
    }
    // A writer compares the revision again when it takes its lock.
    let revision = match (write, pins.at_revision) {
        (true, _) => 0,
        (false, Some(revision)) => select_revision(&db, revision)?,
        (false, None) => checked_revision(&db, pins.expected_revision)?,
    };
    Ok(Opened {
        db,
        in_use,
        id,
        project,
        revision,
    })
}

/// Execute one versioned request. The caller supplies local paths separately.
/// Each call closes its catalog connection before returning.
pub fn execute(root: &Path, request: &str, library: Option<&Path>) -> Result<Value> {
    let request = Request::of_json(serde_json::from_str(request)?)?;
    execute_request(root, request, library)
}

/// [`execute`] for a request that can name its datasets by their numbers.
pub fn execute_request(root: &Path, request: Request, library: Option<&Path>) -> Result<Value> {
    let datasets = request.datasets;
    let mut request: Call = serde_json::from_value(request.fields)?;
    if request.schema != SCHEMA {
        return Err("unsupported_workspace_protocol".into());
    }
    use Operation::*;
    let write = !request.operation.read_only();
    if write && request.read_only {
        return Err("read_only".into());
    }
    let whole = matches!(&request.operation, Backup { .. } | Pack { .. });
    if request.expected_revision.is_none() && request.at_revision.is_none() {
        if request.snapshot && !write && !whole {
            request.at_revision = request.opened_revision;
        } else {
            request.expected_revision = request.opened_revision;
        }
    }
    let expected = request.expected_revision;
    if matches!(&request.operation, Create { .. } | Unpack { .. })
        && (expected.is_some() || request.expected_workspace_id.is_some())
    {
        return Err("revision_not_applicable".into());
    }
    // Backup and Pack copy the whole catalog, not a selection of its rows.
    if request.at_revision.is_some() && (write || expected.is_some() || whole) {
        return Err("revision_not_applicable".into());
    }
    let root = folder_of(root);
    match &request.operation {
        Create {
            project_id,
            allow_existing_directory,
            folders,
        } => {
            if let Some(folders) = folders {
                let scratch = tempfile::tempdir_in(parent_directory(root))?;
                let stage = scratch.path().join("project");
                create(&stage, project_id, false)?;
                let mut db = Connection::open(stage.join(CATALOG))?;
                for folder in folders {
                    runs::add(&mut db, &stage, folder, None, None, None)?;
                }
                backup(&stage, db, root)?;
            } else {
                create(root, project_id, *allow_existing_directory)?
            }
        }
        Unpack { archive } => snapshot::unpack(archive, root)?,
        _ => {}
    }
    let pins = Pins {
        expected_revision: expected,
        at_revision: request.at_revision,
        expected_workspace_id: request.expected_workspace_id.clone(),
    };
    let Opened {
        mut db,
        in_use,
        id,
        project,
        mut revision,
    } = open_catalog(root, write, &pins)?;
    let expected_workspace_id = request.expected_workspace_id.as_deref();
    let identity = |given: Option<String>| {
        given
            .or_else(|| request.expected_workspace_id.clone())
            .ok_or("workspace_identity_required")
    };
    let result = match request.operation {
        Identity {} => Value::Null,
        Create { .. } | Unpack { .. } => {
            revision = checked_revision(&db, None)?;
            Value::Null
        }
        RegisterDataset {
            dataset_id,
            artifact,
            dataset,
            retain,
        } => {
            let given = GivenDataset::of(artifact.as_deref(), dataset.as_ref(), &datasets)?;
            let entry = stage_dataset(root, &dataset_id, given, retain, None)?;
            revision = insert(
                &mut db,
                root,
                &dataset_id,
                "dataset",
                entry.clone(),
                expected,
            )?;
            entry
        }
        VerifyDataset {
            dataset_id,
            artifact,
            dataset,
        } => {
            let entry = lookup(&db, &dataset_id, "dataset")?;
            drop(db);
            let given = GivenDataset::of(artifact.as_deref(), dataset.as_ref(), &datasets)?;
            if entry["input_content_fingerprint"] != given.fingerprint()? {
                return Err("dataset_mismatch".into());
            }
            entry
        }
        ExportDataset {
            dataset_id,
            destination,
        } => {
            let entry = lookup(&db, &dataset_id, "dataset")?;
            drop(db);
            if entry.get("sha256").is_none() {
                return Err("dataset_not_retained".into());
            }
            export_object(root, &entry, &destination)?;
            entry
        }
        SaveRecipe(recipe) => {
            let (committed, entry) = recipe.publish(&mut db, root, expected)?;
            revision = committed;
            entry
        }
        FindRecipes(find) => find.read(&db)?,
        ReadRecipe { recipe_id } => recipes::read(&db, &recipe_id)?,
        RemoveRecipe { recipe_id } => {
            revision = recipes::remove(&mut db, root, &recipe_id, expected)?;
            Value::Null
        }
        RecordFailedRun(run) => {
            let (committed, entry) = run.publish(&mut db, root, expected)?;
            revision = committed;
            entry
        }
        Merge { source, dataset } => {
            let datasets = dataset.map(|dataset| dataset.to_vec());
            let (committed, receipt) =
                merge::merge(&mut db, root, &source, datasets.as_deref(), expected)?;
            revision = committed;
            receipt
        }
        Register {
            artifact_id,
            controller,
            requirements,
            state,
        } => {
            identifier(&artifact_id)?;
            identifier(&controller)?;
            requirement_nodes(&requirements)?;
            let mut metadata = json!({"artifact_id":artifact_id,"controller":controller,"operation":"predict","missing":requirements});
            if let Some(state) = state {
                identifier(&state.codec)?;
                if !is_digest(&state.sha256) {
                    return Err("invalid_reference".into());
                }
                let object = root.join("objects").join(&state.sha256);
                copy_verified(&state.artifact, &object, &state.sha256, true)?;
                metadata["state"] = json!({"codec":state.codec,"sha256":state.sha256});
            }
            revision = insert(&mut db, root, &artifact_id, "external", metadata, expected)?;
            Value::Null
        }
        RemoveRun { workspace_id, run } => {
            let id = identity(workspace_id)?;
            let (committed, mut receipts) =
                remove_runs(&mut db, root, &id, &run.to_vec(), expected)?;
            revision = committed;
            match run {
                OneOrMore::One(_) => receipts.remove(0),
                OneOrMore::More(_) => receipts.into(),
            }
        }
        RemovePredictions {
            run,
            models,
            dry_run,
        } => {
            let models = models.to_vec();
            let freed = runs::remove_predictions(&mut db, root, &run, &models, dry_run, expected)?;
            // The deletion waits for the programs that use the objects: this one has finished.
            drop((db, in_use));
            delete_unused(root, &freed.objects)?;
            revision = freed.revision;
            freed.answer
        }
        SetProject { run, project } => {
            let runs = run.to_vec();
            revision = runs::set_project(&mut db, root, &runs, project.as_deref(), expected)?;
            Value::Null
        }
        Projects {} => runs::projects(&db)?,
        RenameProject { project, new_name } => {
            revision = runs::rename_project(&mut db, root, &project, &new_name, expected)?;
            Value::Null
        }
        RetireReferencedRuns(marker) => {
            expected_workspace_id.ok_or("workspace_identity_required")?;
            let previous = expected.ok_or("revision_required")?;
            let (staged, members) = marker.stage_retirement(root)?;
            let (tx, next) = publication(&mut db, root, Some(previous))?;
            let (committed, entry) = staged.insert(&tx, next)?;
            if committed != next {
                return Err("identity_conflict".into());
            }
            // The marker owns the publication revision. Keep each run's
            // original slot (one entry per kind and revision) and record
            // the common removal revision in every receipt.
            for run_id in &members {
                let receipt = retirement_receipt(&tx, run_id, next)?;
                tx.execute(
                    "UPDATE entries SET kind='removed_run',metadata=?1 WHERE id=?2",
                    params![receipt.to_string(), run_id],
                )?;
            }
            tx.commit()?;
            revision = next;
            json!({"record":entry, "retired_count":members.len()})
        }
        VerifyObjects {} => {
            let view = list(&db)?.complete()?;
            drop(db);
            let (count, bytes) = verified_inventory(root, &view)?;
            json!({"object_count":count,"total_bytes":bytes})
        }
        Backup { path } => {
            backup(root, db, &path)?;
            Value::Null
        }
        Pack { path } => snapshot::pack(root, db, &path)?,
        Add {
            results,
            project,
            record,
        } => {
            let project = project.as_deref();
            let (committed, added) = runs::add(&mut db, root, &results, project, record, expected)?;
            revision = committed;
            added
        }
        ExportRun { run, destination } => {
            let entry = runs::entry(&db, &run)?;
            drop(db);
            runs::export(root, &entry, &destination)?;
            json!(entry)
        }
        ExportModel {
            run,
            model,
            contents,
            destination,
        } => {
            let entry = runs::entry(&db, &run)?;
            drop(db);
            fs::create_dir_all(parent_directory(&destination))?;
            outside_workspace(root, &destination)?;
            let folder = runs::linked(root, &entry)?;
            let source = crate::run_folder::model(folder.path(), model.as_deref())?;
            crate::model_contents::export(&source, &contents, &destination)?
        }
        ExportState {
            artifact_id,
            destination,
        } => {
            let entry = lookup(&db, &artifact_id, "external")?;
            drop(db);
            let state = entry.get("state").ok_or("missing_state")?;
            export_object(root, state, &destination)?;
            state.clone()
        }
        List { verify_objects } => {
            let view = list(&db)?;
            drop(db);
            if verify_objects {
                verified_inventory(root, &view)?;
            }
            serde_json::to_value(view)?
        }
        FindRuns(filter) => runs::find(&db, &filter)?.into(),
        SavePredictions {
            predictions,
            saved_as,
            metadata,
        } => {
            let (committed, entry) =
                saved_predictions::add(&mut db, root, &saved_as, &predictions, metadata, expected)?;
            revision = committed;
            entry
        }
        SavedPredictions {} => saved_predictions::all(&db)?,
        AppendRecord(record) => {
            let staged = record.stage(root)?;
            let (tx, next) = publication(&mut db, root, expected)?;
            let (committed, entry) = staged.insert(&tx, next)?;
            tx.commit()?;
            revision = committed;
            entry
        }
        ReadRecord { profile, record_id } => {
            let key = records::key(&profile, &record_id)?;
            let entry = lookup_optional(&db, &key, "record")?;
            drop(db);
            match entry {
                Some(entry) => records::read(root, &profile, &record_id, &entry)?,
                None => Value::Null,
            }
        }
        ReadRecords {
            profile,
            offset,
            limit,
        } => {
            let entries = records::entries(&db, &profile, offset, limit)?;
            drop(db);
            let records = entries
                .into_iter()
                .map(|(id, entry)| records::read(root, &profile, &id, &entry))
                .collect::<Result<Vec<_>>>()?;
            Value::Array(records)
        }
        PredictMatrix {
            run,
            model,
            x,
            sample_ids,
            metadata,
            dataset,
        } => {
            let entry = runs::entry(&db, &run)?;
            drop(db);
            let (rows, x) = match (dataset, x, sample_ids, metadata) {
                (Some(dataset), None, None, None) => {
                    let fields = json!({ "dataset": dataset });
                    (Request { fields, datasets }, None)
                }
                (None, Some(x), ids, metadata) => {
                    let x = crate::methods_library::matrix_from_rows(x, "prediction X");
                    let x = x.map_err(|error| error.to_string())?;
                    let mut rows = json!({});
                    if let Some(ids) = ids {
                        rows["sample_ids"] = json!(ids);
                    }
                    if let Some(metadata) = metadata {
                        rows["metadata"] = metadata;
                    }
                    (Request::new(rows, Vec::new())?, Some(x))
                }
                _ => return Err("give `dataset`, or `x` with `sample_ids` and `metadata`".into()),
            };
            let library = library.ok_or("methods_library_required")?;
            let model = runs::model(root, &entry, model.as_deref())?;
            model.predict(rows, x, library, &format!("predict:{run}"))?
        }
    };
    Ok(
        json!({"schema":SCHEMA,"workspace_id":id,"project_id":project,"revision":revision,"result":result}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_directory_requires_explicit_creation_and_preserves_user_files() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let note = root.join("notes");
        fs::write(&note, "untouched")?;
        assert!(create(root, "lab", false).is_err());
        assert!(!root.join(CATALOG).exists());
        create(root, "lab", true)?;
        assert!(create(root, "other", true).is_err());
        let db = Connection::open(root.join(CATALOG))?;
        let project: String =
            db.query_row("SELECT project FROM workspace", [], |row| row.get(0))?;
        assert_eq!(project, "lab");
        assert_eq!(fs::read_to_string(note)?, "untouched");
        Ok(())
    }

    #[test]
    fn a_folder_without_a_catalog_holds_no_workspace() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let request =
            |operation: Value| json!({"schema": SCHEMA, "operation": operation}).to_string();
        let list = request(json!({"name": "list"}));
        let none = execute(root, &list, None).unwrap_err().to_string();
        assert!(none.ends_with("holds no workspace"), "{none}");
        assert_eq!(fs::read_dir(root)?.count(), 0);
        let create =
            json!({"name": "create", "project_id": "lab", "allow_existing_directory": true});
        execute(root, &request(create), None)?;
        let by_folder = execute(root, &list, None)?;
        assert_eq!(execute(&root.join(CATALOG), &list, None)?, by_folder);
        Ok(())
    }

    #[test]
    fn a_dataset_is_kept_as_its_frame_and_a_file_as_it_is() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = &temp.path().join("project");
        let data = crate::test_fixture::dataset(&crate::test_fixture::dense_training_record());
        let call = |operation: Value| {
            let fields = json!({"schema": SCHEMA, "operation": operation});
            let request = Request::new(fields, vec![data.clone()])?;
            Ok::<_, Box<dyn std::error::Error>>(
                execute_request(root, request, None)?["result"].take(),
            )
        };
        call(json!({"name": "create", "project_id": "lab"}))?;
        assert!(is_workspace(root) && is_workspace(&root.join(CATALOG)));
        assert!(!is_workspace(temp.path()));
        let typed = call(json!({"name": "register_dataset", "dataset_id": "typed",
            "dataset": {"frame": 0}, "retain": true}))?;
        let object = |entry: &Value| fs::read(root.join("objects").join(reference(entry).unwrap()));
        let kept = object(&typed)?;
        assert_eq!(kept, data.frame().frame().write());
        assert_eq!(read_dataset(&kept)?.record(), data.record());

        // The user wrote this file with more blanks than Core.
        let file = temp.path().join("corn.json");
        fs::write(&file, serde_json::to_vec_pretty(&data.record())?)?;
        let given = call(json!({"name": "register_dataset", "dataset_id": "file",
            "artifact": file, "retain": true}))?;
        assert_eq!(object(&given)?, fs::read(&file)?);
        let content = "input_content_fingerprint";
        assert_eq!(given[content], typed[content]);
        call(json!({"name": "verify_dataset", "dataset_id": "file", "dataset": {"frame": 0}}))?;
        call(json!({"name": "verify_dataset", "dataset_id": "typed", "artifact": file}))?;

        fs::write(&file, "{}")?;
        for (fields, reason) in [
            (json!({"artifact": file}), "invalid_dataset"),
            (json!({}), "give the dataset"),
            (
                json!({"artifact": file, "dataset": {"frame": 0}}),
                "give the dataset",
            ),
        ] {
            let mut operation = json!({"name": "register_dataset", "dataset_id": "other"});
            let own = operation.as_object_mut().unwrap();
            own.extend(fields.as_object().unwrap().clone());
            let error = call(operation).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
        Ok(())
    }

    #[test]
    fn a_workspace_opens_without_reading_its_objects() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = &temp.path().join("project");
        let call = |operation: Value| {
            let request = json!({"schema": SCHEMA, "operation": operation});
            execute(root, &request.to_string(), None)
        };
        call(json!({"name": "create", "project_id": "lab"}))?;
        let note = json!({"name": "append_record", "profile": "note.v1", "record_id": "one",
            "fingerprint": "f", "payload_json": "{}"});
        let saved = call(note)?["result"].take();
        fs::write(root.join("objects").join(reference(&saved)?), "damaged")?;
        let opened = crate::archive_command::project::open_workspace(root)?;
        assert_eq!(opened["result"]["records"][0], saved);
        for verify in [
            json!({"name": "verify_objects"}),
            json!({"name": "list", "verify_objects": true}),
        ] {
            assert_eq!(call(verify).unwrap_err().to_string(), "object_integrity");
        }
        Ok(())
    }

    #[test]
    fn discovery_describes_catalog_access_for_wire_operations() {
        let description = describe();
        assert_eq!(
            description["schema"],
            "nirs4all.native-workspace-capabilities.v1"
        );
        assert_eq!(description["request_schema"], SCHEMA);
        let operations = &description["operations"];
        assert_eq!(operations.as_object().unwrap().len(), 34);
        for (request, read_only) in [
            (json!({"name":"identity"}), true),
            (json!({"name":"find_runs","order":"best"}), true),
            (
                json!({"name":"add","results":"run","project":"trial"}),
                false,
            ),
            (
                json!({"name":"save_predictions","predictions":"run","saved_as":"plot 7"}),
                false,
            ),
            (json!({"name":"saved_predictions"}), true),
            (
                json!({"name":"remove_predictions","run":"a","models":["m"],"dry_run":true}),
                false,
            ),
            (
                json!({"name":"set_project","run":"a","project":null}),
                false,
            ),
            (json!({"name":"projects"}), true),
            (
                json!({"name":"export_model","run":"a","destination":"file"}),
                true,
            ),
            (
                json!({"name":"append_record","profile":"host.v1","record_id":"s","fingerprint":"f","payload_json":"{}"}),
                false,
            ),
            (
                json!({"name":"read_record","profile":"host.v1","record_id":"s"}),
                true,
            ),
            (json!({"name":"read_records","profile":"host.v1"}), true),
            (json!({"name":"create","project_id":"project"}), false),
            (
                json!({"name":"register_dataset","dataset_id":"data","artifact":"file"}),
                false,
            ),
            (
                json!({"name":"verify_dataset","dataset_id":"data","artifact":"file"}),
                true,
            ),
            (
                json!({"name":"export_dataset","dataset_id":"data","destination":"file"}),
                true,
            ),
            (json!({"name":"verify_objects"}), true),
            (
                json!({"name":"remove_run", "workspace_id":"id", "run":"run"}),
                false,
            ),
            (
                json!({"name":"retire_referenced_runs","profile":"host.end.v1",
                    "record_id":"g","fingerprint":"f","payload_json":"{}"}),
                false,
            ),
        ] {
            let op: Operation = serde_json::from_value(request.clone()).unwrap();
            assert_eq!(op.read_only(), read_only);
            assert_eq!(
                operations[request["name"].as_str().unwrap()]["read_only"],
                read_only
            );
        }
    }

    #[test]
    fn retirement_pins_every_member_before_committing_one_revision() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = &temp.path().join("project");
        let call = |request: Value| execute(root, &request.to_string(), None);
        let created =
            call(json!({"schema":SCHEMA,"operation":{"name":"create","project_id":"project"}}))?;
        let header = call(json!({"schema":SCHEMA,"operation":{"name":"append_record",
            "profile":"group.v1","record_id":"g","fingerprint":"f","payload_json":"{}"}}))?;
        // Exercise the catalog transaction without depending on a numerical backend.
        let mut db = Connection::open(root.join(CATALOG))?;
        for id in ["a", "b"] {
            insert(
                &mut db,
                root,
                id,
                "run",
                json!({"run_id":id,"sha256":id.repeat(64)}),
                None,
            )?;
        }
        let before = list(&db)?;
        let request = json!({"schema":SCHEMA,"expected_revision":3,
        "expected_workspace_id":created["workspace_id"],"operation":{
            "name":"retire_referenced_runs","profile":"retired.v1","record_id":"g",
            "fingerprint":"f","payload_json":"{}","references":[
                {"kind":"record","profile":"group.v1","record_id":"g","sha256":header["result"]["sha256"]},
                {"kind":"run","run_id":"a","sha256":"a".repeat(64)},
                {"kind":"run","run_id":"b","sha256":"b".repeat(64)}
            ]}});
        for (key, value) in [
            ("/expected_workspace_id", json!("foreign")),
            ("/expected_revision", json!(2)),
            ("/operation/references/2/run_id", json!("a")),
            ("/operation/references/2/run_id", json!("unknown")),
            ("/operation/references/0/sha256", json!("f".repeat(64))),
        ] {
            let mut bad = request.clone();
            *bad.pointer_mut(key).unwrap() = value;
            assert!(call(bad).is_err());
            assert_eq!(
                serde_json::to_value(list(&db)?)?,
                serde_json::to_value(&before)?
            );
        }
        let outcome = call(request.clone())?;
        assert_eq!(outcome["revision"], 4);
        assert_eq!(outcome["result"]["retired_count"], 2);
        let after = list(&db)?;
        assert!(after.runs.is_empty());
        assert_eq!(after.records.len(), 2);
        assert_eq!(after.removed_runs.len(), 2);
        assert!(after
            .removed_runs
            .iter()
            .all(|r| r["removed_revision"] == 4));
        assert!(after
            .removed_runs
            .iter()
            .any(|r| r["run_id"] == "a" && r["sha256"] == "a".repeat(64)));
        assert_eq!(call(request).unwrap_err().to_string(), "revision_conflict");
        Ok(())
    }

    #[test]
    fn a_read_restores_the_catalog_of_a_writer_killed_in_its_commit() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let [live, killed] = ["live", "killed"].map(|name| temp.path().join(name));
        let call = |root: &Path, operation: Value| {
            let request = json!({"schema":SCHEMA,"read_only":operation["name"] == "list","operation":operation});
            execute(root, &request.to_string(), None)
        };
        call(&live, json!({"name":"create","project_id":"test"}))?;
        fs::create_dir_all(killed.join("objects"))?;
        let db = Connection::open(live.join(CATALOG))?;
        db.execute_batch("PRAGMA cache_size=1; BEGIN IMMEDIATE")?;
        db.execute(
            "INSERT INTO entries(revision,id,kind,metadata) VALUES(1,'half','record',?1)",
            [" ".repeat(1 << 20)],
        )?;
        // Copied now, the two files are those of a process killed at this point.
        for name in [CATALOG.to_string(), format!("{CATALOG}-journal")] {
            fs::copy(live.join(&name), killed.join(&name))?;
        }
        let view = call(&killed, json!({"name":"list"}))?;
        assert_eq!(view["revision"], 0);
        assert_eq!(view["result"]["runs"], json!([]));
        Ok(())
    }

    #[test]
    fn revision_precondition_guards_snapshots_and_retries() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let call = |op: Value, expected: Value| {
            let request = json!({"schema":SCHEMA,"operation":op,"expected_revision":expected});
            execute(&root, &request.to_string(), None)
        };
        let create = json!({"name":"create","project_id":"test"});
        assert_eq!(
            call(create.clone(), json!(0)).unwrap_err().to_string(),
            "revision_not_applicable"
        );
        assert!(!root.exists());
        execute(
            &root,
            &json!({"schema":SCHEMA,"operation":create}).to_string(),
            None,
        )
        .unwrap();
        let list = json!({"name":"list"});
        for invalid in [Value::Null, json!(false), json!("0"), json!(-1), json!(0.5)] {
            assert!(call(list.clone(), invalid).is_err());
        }
        assert_eq!(call(list.clone(), json!(0)).unwrap()["revision"], 0);
        let verified_list = json!({"name":"list","verify_objects":true});
        assert_eq!(
            call(verified_list.clone(), json!(0)).unwrap(),
            call(list.clone(), json!(0)).unwrap()
        );
        let verify = json!({"name":"verify_objects"});
        assert_eq!(
            call(verify.clone(), json!(0)).unwrap()["result"],
            json!({"object_count":0,"total_bytes":0})
        );
        let register = |id| {
            json!({"name":"register","artifact_id":id,"controller":"custom",
                "requirements":[{"runtime":"r","node":"fit","lock_sha256":"a".repeat(64)}]})
        };
        let first = call(register("one"), json!(0)).unwrap();
        assert_eq!(first["revision"], 1);
        let backup = temp.path().join("stale");
        for op in [
            list,
            verified_list,
            verify,
            register("one"),
            json!({"name":"backup","path":backup}),
        ] {
            assert_eq!(
                call(op, json!(0)).unwrap_err().to_string(),
                "revision_conflict"
            );
        }
        assert!(!backup.exists());
        assert_eq!(call(register("two"), json!(1)).unwrap()["revision"], 2);
        // A retry against the current catalog still returns the original entry revision.
        assert_eq!(call(register("one"), json!(2)).unwrap(), first);
    }

    #[test]
    fn a_reader_keeps_its_revision_until_a_run_is_removed() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = &temp.path().join("project");
        let call = |operation: Value, pins: Value| {
            let mut request = json!({"schema":SCHEMA,"operation":operation});
            request
                .as_object_mut()
                .unwrap()
                .extend(pins.as_object().unwrap().clone());
            execute(root, &request.to_string(), None)
        };
        let record = |id| {
            json!({"name":"append_record","profile":"note","record_id":id,
                "fingerprint":"f","payload_json":"{}"})
        };
        let list = json!({"name":"list","verify_objects":true});
        let created = call(json!({"name":"create","project_id":"project"}), json!({}))?;
        call(record("one"), json!({}))?;
        let mut db = Connection::open(root.join(CATALOG))?;
        for id in ["a", "b"] {
            insert(
                &mut db,
                root,
                id,
                "run",
                json!({"run_id":id,"sha256":id.repeat(64)}),
                None,
            )?;
        }
        let list_only = json!({"name":"list"});
        let opened = call(list_only.clone(), json!({}))?;
        assert_eq!(opened["revision"], 3);
        call(record("two"), json!({}))?;

        let at = |revision: i64| json!({"at_revision":revision});
        assert_eq!(call(list_only.clone(), at(3))?, opened);
        assert_eq!(
            call(list, at(1))?["result"]["records"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let page = json!({"name":"read_records","profile":"note"});
        assert_eq!(
            call(page.clone(), at(3))?["result"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(call(page, at(4))?["result"].as_array().unwrap().len(), 2);
        let second = json!({"name":"read_record","profile":"note","record_id":"two"});
        assert_eq!(call(second.clone(), at(3))?["result"], Value::Null);
        assert_ne!(call(second, at(4))?["result"], Value::Null);

        let refused = |operation: Value, pins: Value, code: &str| {
            assert_eq!(call(operation, pins).unwrap_err().to_string(), code);
        };
        let target = temp.path().join("copy");
        refused(list_only.clone(), at(5), "revision_conflict");
        refused(
            list_only.clone(),
            json!({"expected_revision":3}),
            "revision_conflict",
        );
        for (operation, pins) in [
            (record("three"), at(4)),
            (
                list_only.clone(),
                json!({"at_revision":4,"expected_revision":4}),
            ),
            (json!({"name":"backup","path":target}), at(4)),
            (json!({"name":"pack","path":target}), at(4)),
        ] {
            refused(operation, pins, "revision_not_applicable");
        }
        assert!(!target.exists());

        remove_runs(
            &mut db,
            root,
            created["workspace_id"].as_str().unwrap(),
            &["a".into()],
            Some(4),
        )?;
        refused(list_only.clone(), at(4), "revision_conflict");
        call(record("three"), json!({}))?;
        let after = call(list_only, at(5))?;
        assert_eq!(after["result"]["runs"].as_array().unwrap().len(), 1);
        assert_eq!(after["result"]["records"].as_array().unwrap().len(), 2);
        Ok(())
    }

    #[test]
    fn inert_catalog_refuses_unknown_versions_local_fields_and_mutations() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let call = |op: Value, read_only: bool| {
            execute(
                &root,
                &json!({"schema":SCHEMA,"operation":op,"read_only":read_only}).to_string(),
                None,
            )
        };
        let create = json!({"name":"create","project_id":"test"});
        assert!(call(create.clone(), true).is_err());
        assert!(!root.exists());
        let created = call(create.clone(), false).unwrap();
        assert!(call(create, false).is_err());
        let mut op = json!({"name":"register","artifact_id":"model","controller":"lab.example",
            "requirements":[{"runtime":"r","node":"fit","lock_sha256":"a".repeat(64)}]});
        assert_eq!(call(op.clone(), false).unwrap()["revision"], 1);
        op["controller"] = json!("other");
        assert_eq!(
            call(op.clone(), false).unwrap_err().to_string(),
            "identity_conflict"
        );
        op["artifact_id"] = json!("new");
        op["requirements"][0]["path"] = json!("/local/worker");
        assert!(call(op, false).is_err());
        let list = json!({"name":"list"});
        let view = call(list.clone(), true).unwrap();
        assert_eq!(view["workspace_id"], created["workspace_id"]);
        assert_eq!(view["revision"], 1);
        assert!(execute(
            &root,
            &json!({"schema":"future","operation":list}).to_string(),
            None
        )
        .is_err());
        Connection::open(root.join(CATALOG))
            .unwrap()
            .execute_batch("PRAGMA user_version=9")
            .unwrap();
        let refusal = call(list, true).unwrap_err().to_string();
        assert_eq!(
            refusal,
            "unsupported_workspace_version: this version of nirs4all does not read 9"
        );
    }
}
