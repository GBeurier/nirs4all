//! Append-only local project history. The catalog contains references, never
//! executable paths. Only an explicit native prediction may load Methods.
pub(crate) mod experiment;
mod failed_runs;
mod installation;
pub use installation::bind_training;
mod merge;
mod predictions;
mod recipes;
mod records;
pub(crate) mod resolution;
mod run_list;
mod snapshot;
mod standalone;
mod training;

use crate::multimodal_workflow::{predict_multimodal, validate_multimodal};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub(crate) const SCHEMA: &str = "nirs4all.native-workspace.v1";
pub(crate) const CATALOG: &str = "catalog.sqlite";
const WORKSPACE_TABLE: &str = "CREATE TABLE workspace(id TEXT PRIMARY KEY, project TEXT NOT NULL)";
// One public revision names one committed publication. A run and its
// companion record have distinct kinds but become visible together.
const ENTRIES_TABLE: &str = "CREATE TABLE entries(
            revision INTEGER NOT NULL, id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
            metadata TEXT NOT NULL, PRIMARY KEY(revision, kind)
         )";

fn catalog_layout(db: &Connection) -> Result<()> {
    match db.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))? {
        2 => Ok(()),
        1 => Err(old_workspace(db.path().unwrap_or(CATALOG))),
        version => Err(later("unsupported_workspace_version", version)),
    }
}
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn later(code: &str, what: impl std::fmt::Display) -> Box<dyn std::error::Error> {
    format!("{code}: {what} comes from a later version of nirs4all").into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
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

#[derive(Deserialize)]
#[serde(untagged)]
enum RunIds {
    One(String),
    Several(Vec<String>),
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
        experiments: Option<Vec<PathBuf>>,
    },
    write "register_dataset" => RegisterDataset {
        dataset_id: String,
        artifact: PathBuf,
        #[serde(default)]
        retain: bool,
    },
    read "verify_dataset" => VerifyDataset {
        dataset_id: String,
        artifact: PathBuf,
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
        run_id: String,
    },
    write "retire_referenced_runs" => RetireReferencedRuns(records::Record),
    read "verify_objects" => VerifyObjects {},
    read "backup" => Backup {
        destination: PathBuf,
    },
    read "pack" => Pack {
        destination: PathBuf,
    },
    write "unpack" => Unpack {
        archive: PathBuf,
    },
    // `unscored_prediction` declares the final output's points for rows
    // without targets. It is published in the import transaction only.
    write "import_experiment" => ImportExperiment {
        artifact: PathBuf,
        companion: Option<records::Record>,
        unscored_prediction: Option<Box<standalone::Unscored>>,
    },
    write "import_host_experiment" => ImportHostExperiment {
        artifact: PathBuf,
        workspace_id: Option<String>,
        inventories: Option<Vec<installation::Inventory>>,
        companion: Option<records::Record>,
        unscored_prediction: Option<Box<standalone::Unscored>>,
    },
    write "record_failed_run" => RecordFailedRun(failed_runs::FailedRun),
    write "merge" => Merge {
        source: PathBuf,
    },
    write "import_training" => ImportTraining(Box<training::Import>),
    read "runtime_inventory" => RuntimeInventory {
        installation: installation::Installation,
    },
    read "plan_installations" => PlanInstallations {
        run_id: String,
    },
    read "verify_installations" => VerifyInstallations {
        run_id: String,
        installations: Vec<installation::Installation>,
        #[serde(default)]
        report_changes: bool,
    },
    read "export_run" => ExportRun {
        run_id: String,
        destination: PathBuf,
        experiment_sha256: Option<String>,
    },
    read "export_model" => ExportModel {
        run_id: String,
        row: Option<Value>,
        destination: PathBuf,
    },
    read "export_training" => ExportTraining {
        run_id: String,
        destination: PathBuf,
    },
    read "export_state" => ExportState {
        artifact_id: String,
        destination: PathBuf,
    },
    write "append" => Append {
        run_id: String,
        recipe_id: String,
        dataset_id: Option<String>,
        artifact: PathBuf,
    },
    read "identity" => Identity {},
    read "list" => List {
        #[serde(default)]
        verify_objects: bool,
    },
    read "find_runs" => FindRuns {
        dataset: Option<String>,
    },
    read "experiment_entry" => ExperimentEntry {
        run_id: String,
        #[serde(default)]
        session: bool,
    },
    read "query" => Query {
        run_id: Option<RunIds>,
        // Only an experiment has arrays. `false` leaves them out of its rows.
        arrays: Option<bool>,
    },
    read "query_score_summaries" => QueryScoreSummaries {
        run_id: String,
    },
    read "query_observations" => QueryObservations(Box<training::Observations>),
    read "query_predictions" => QueryPredictions(Box<predictions::Query>),
    write "append_prediction" => AppendPrediction(Box<standalone::Append>),
    read "read_prediction" => ReadPrediction {
        prediction_id: String,
    },
    read "read_predictions" => ReadPredictions {
        prediction_id: Option<String>,
    },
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
    read "predict" => Predict {
        artifact_id: String,
        dataset: Value,
        prediction_id: String,
    },
    read "predict_matrix" => PredictMatrix {
        run_id: String,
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

pub(crate) fn runtime_inventory(input: &str) -> Result<Value> {
    serde_json::from_str::<installation::Installation>(input)?.inventory()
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

/// Version 1.10 and earlier ones kept their runs in `store.sqlite`. An empty file holds none.
/// The first versions had `store.duckdb`, or a manifest in `runs/<run>/<pipeline>`.
pub(crate) fn refuse_old_workspace(root: &Path) -> Result<()> {
    if root.join(CATALOG).try_exists()? {
        return Ok(());
    }
    let folders = |path: PathBuf| fs::read_dir(path).into_iter().flatten().flatten();
    let store = |name| fs::metadata(root.join(name)).is_ok_and(|file| file.len() > 0);
    let mut pipelines = folders(root.join("runs")).flat_map(|run| folders(run.path()));
    let old = store("store.sqlite")
        || store("store.duckdb")
        || pipelines.any(|pipeline| pipeline.path().join("manifest.yaml").is_file());
    if old {
        return Err(old_workspace(root.display()));
    }
    Ok(())
}

fn old_workspace(path: impl std::fmt::Display) -> Box<dyn std::error::Error> {
    format!(
        "`{path}`: nirs4all 1.10 or an earlier version wrote it, and this version cannot read \
             it. To read its scores or export its models to .n4a, use that version. For \
             new runs, rename this folder or give another one"
    )
    .into()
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
    db.execute_batch("BEGIN; PRAGMA user_version=2;")?;
    db.execute_batch(WORKSPACE_TABLE)?;
    db.execute_batch(ENTRIES_TABLE)?;
    db.execute(
        "INSERT INTO workspace VALUES(lower(hex(randomblob(16))), ?1)",
        [project],
    )?;
    db.execute_batch("COMMIT")?;
    drop(db);
    if existing {
        let objects = root.join("objects");
        fs::create_dir(&objects)?;
        let (catalog, target) = (stage.path().join(CATALOG), root.join(CATALOG));
        let published = match fs::hard_link(&catalog, &target) {
            // No hard links on this disk. `objects` reserves the project, so no other writer is here.
            Err(_) if !target.try_exists()? => fs::rename(&catalog, &target),
            linked => linked,
        };
        if let Err(error) = published {
            let _ = fs::remove_dir(&objects);
            return Err(error.into());
        }
        crate::durability::sync_directory(root)?;
        return Ok(());
    }
    fs::create_dir(stage.path().join("objects"))?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), root)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

/// Recipe equality up to number encoding: a saved recipe keeps the caller's
/// tokens while models sign the Methods-typed recipe (`4` and `4.0` agree).
fn same_numbers(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            a.as_f64() == b.as_f64()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_numbers(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| same_numbers(v, w)))
        }
        _ => left == right,
    }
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

/// The stored results of one run. `summaries` adds the score summaries, from the same reading.
fn query_run(root: &Path, entry: &Value, arrays: bool, summaries: bool) -> Result<Value> {
    if is_experiment(entry)? {
        experiment::query(root, entry, arrays, summaries)
    } else if entry["profile"] == training::PROFILE {
        let score_set = read_json_object(root, &entry["members"]["score_set"])?;
        Ok(json!({"run_id":entry["run_id"], "score_set":score_set,
            "outcome_fingerprint":entry["outcome_fingerprint"],
            "selection_output_id":entry["selection_output_id"],
            "selected_variant_id":entry["selected_variant_id"]}))
    } else {
        history(&read_json_object(root, entry)?)
    }
}

fn is_experiment(run: &Value) -> Result<bool> {
    match run["profile"].as_str() {
        Some(experiment::PROFILE) => Ok(true),
        Some("nirs4all.native-multimodal.v1" | training::PROFILE) => Ok(false),
        _ => Err(later("unsupported_run_profile", &run["profile"])),
    }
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
    let objects = stage.path().join("objects");
    fs::create_dir(&objects)?;
    visit_objects(root, &view, |source, hash| {
        copy_verified(source, &objects.join(hash), hash, false)
    })?;
    crate::durability::sync_directory(&objects)?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

// Use only the committed references. Staged and abandoned files are outside
// this revision, even if an append publishes them while the visitor runs.
fn visit_objects(
    root: &Path,
    view: &Catalog,
    mut visit: impl FnMut(&Path, &str) -> Result<()>,
) -> Result<()> {
    let objects = root.join("objects");
    if !fs::symlink_metadata(&objects)?.is_dir() {
        return Err("invalid_object_directory".into());
    }
    let mut hashes = std::collections::BTreeSet::new();
    for dataset in &view.datasets {
        if dataset.get("sha256").is_some() {
            hashes.insert(reference(dataset)?);
        }
    }
    for entry in view.predictions.iter().chain(&view.records) {
        hashes.insert(reference(entry)?);
    }
    for run in view.runs.iter().chain(&view.experiment_variants) {
        let Ok(experiment) = is_experiment(run) else {
            continue; // Named in `unsupported`: its members are not known.
        };
        hashes.insert(reference(run)?);
        if experiment || run["profile"] == training::PROFILE {
            for member in run["members"]
                .as_object()
                .ok_or("invalid_reference")?
                .values()
            {
                hashes.insert(reference(member)?);
            }
        }
    }
    for external in &view.unavailable {
        if let Some(state) = external.get("state") {
            hashes.insert(reference(state)?);
        }
    }
    for hash in hashes {
        let path = objects.join(hash);
        crate::results::regular_file(&path)?;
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

// Entries are immutable, so an earlier state is the rows up to its revision.
// Removing an entry is the exception: it rewrites that entry's older rows.
// Unqualified queries on this connection then see the view, not the table.
fn select_revision(db: &Connection, revision: i64) -> Result<i64> {
    let rewritten = db
        .prepare(
            "SELECT 1 FROM entries WHERE kind LIKE 'removed\\_%' ESCAPE '\\'
             AND json_extract(metadata,'$.removed_revision')>?1",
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

// IO owns scientific content identity. The optional object digest protects
// the exact source bytes independently of JSON layout and normalization.
fn dataset_fingerprint(bytes: &[u8]) -> Result<String> {
    let source = serde_json::from_slice(bytes)?;
    let content = nirs4all_io_crate::core::public_dataset::dataset_content_bytes(&source)
        .map_err(|error| format!("invalid_dataset: {error}"))?;
    Ok(digest(&content))
}

// A caller can register a dataset independently or supply it together with
// a record. In both cases fingerprint and retain the same validated IO bytes.
fn stage_dataset(
    root: &Path,
    dataset_id: &str,
    artifact: &Path,
    retain: bool,
    expected_hash: Option<&str>,
) -> Result<Value> {
    identifier(dataset_id)?;
    crate::results::regular_file(artifact)?;
    let bytes = fs::read(artifact)?;
    let mut entry = json!({
        "dataset_id":dataset_id, "input_content_fingerprint":dataset_fingerprint(&bytes)?
    });
    if retain {
        let hash = digest(&bytes);
        if expected_hash.is_some_and(|expected| expected != hash) {
            return Err("record_reference_mismatch".into());
        }
        publish(root, &bytes, &hash)?;
        entry["sha256"] = json!(hash);
    }
    Ok(entry)
}

fn append(
    db: &mut Connection,
    root: &Path,
    run_id: &str,
    recipe_id: &str,
    dataset_id: Option<&str>,
    path: &Path,
    expected: Option<i64>,
) -> Result<i64> {
    identifier(run_id)?;
    let recipe = lookup(db, recipe_id, "recipe")?;
    let bytes = fs::read(path)?;
    let model: Value = serde_json::from_slice(&bytes)?;
    validate_multimodal(&model).map_err(|error| format!("invalid_artifact: {error}"))?;
    let config = &model["config"];
    if !same_numbers(&config["pipeline"], &recipe["pipeline"])
        || config["source_policies"] != recipe["source_policies"]
    {
        return Err("recipe_mismatch".into());
    }
    let mut native_ids = Vec::new();
    for (index, target) in model["target_models"]
        .as_array()
        .ok_or("missing_targets")?
        .iter()
        .enumerate()
    {
        let outcome = &target["model"]["training_outcome"];
        if outcome["run_id"] != format!("{run_id}:target:{index}") {
            return Err("run_identity_mismatch".into());
        }
        native_ids.push(&outcome["run_id"]);
    }
    let input = &model["training_projection_provenance"]["input_content_fingerprint"];
    let hash = digest(&bytes);
    let mut entry = json!({
        "run_id":run_id, "recipe_id":recipe_id, "sha256":hash, "native_run_ids":native_ids,
        "profile":model["schema"], "target_names":config["target_names"],
        "input_content_fingerprint":input
    });
    if let Some(id) = dataset_id {
        let dataset = lookup(db, id, "dataset")?;
        if dataset["input_content_fingerprint"] != *input {
            return Err("dataset_mismatch".into());
        }
        entry["dataset_id"] = json!(id);
    }
    publish(root, &bytes, &hash)?;
    insert(db, root, run_id, "run", entry, expected)
}

fn read_json_object(root: &Path, entry: &Value) -> Result<Value> {
    Ok(serde_json::from_slice(&read_object(root, entry)?)?)
}

fn read_object(root: &Path, entry: &Value) -> Result<Vec<u8>> {
    let hash = reference(entry)?;
    let bytes = fs::read(root.join("objects").join(hash))?;
    if digest(&bytes) != hash {
        return Err("object_integrity".into());
    }
    Ok(bytes)
}

// Preserve the signed DAG observations verbatim. Dense NativePredictionRow
// cannot represent per-target y_true.validity_masks on this profile.
fn history(model: &Value) -> Result<Value> {
    let targets = model["target_models"]
        .as_array()
        .ok_or("missing_targets")?
        .iter()
        .map(|target| {
            let o = &target["model"]["training_outcome"];
            json!({
                "target_name":target["target_name"], "run_id":o["run_id"],
                "outcome_fingerprint":o["outcome_fingerprint"],
                "selected_variant_id":o["selected_variant_id"],
                "data_identities":o["data_identities"], "fold_set":o["effective_plan"]["fold_set"],
                "training_influence":o["training_influence"],
                "score_set":o["score_set"], "oof_averages":o["oof_averages"]
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({"projection":model["training_projection_provenance"], "targets":targets}))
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    experiment_variants: Vec<Value>,
    unavailable: Vec<Value>,
    /// Entries of another version: named, so that the others stay readable.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unsupported: Vec<Value>,
}

impl Catalog {
    /// Refuse to verify or copy a project with objects that this version cannot find.
    fn complete(self) -> Result<Self> {
        match self.unsupported.first() {
            Some(entry) if entry["kind"] == "run" => Err(later("unsupported_run_profile", entry)),
            Some(entry) => Err(later("unsupported_entry", entry)),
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
    let mut experiment_variants = Vec::new();
    let mut unavailable = Vec::new();
    let mut unsupported = Vec::new();
    while let Some(row) = rows.next()? {
        let value = serde_json::from_str::<Value>(&row.get::<_, String>(1)?)?;
        match row.get::<_, String>(0)?.as_str() {
            "dataset" => datasets.push(value),
            "recipe" => recipes.push(value),
            "run" if value["profile"] == "nirs4all.experiment.v1" => {
                return Err(old_workspace(db.path().unwrap_or(CATALOG)));
            }
            "run" => {
                if is_experiment(&value).is_err() {
                    let (id, profile) = (&value["run_id"], &value["profile"]);
                    unsupported.push(json!({"id":id, "kind":"run", "profile":profile}));
                }
                runs.push(value);
            }
            failed_runs::KIND => failed_runs.push(value),
            // The name is free again, so nothing is left to list.
            "removed_recipe" | "removed_failed_run" => {}
            "prediction" => predictions.push(value),
            "record" => records.push(value),
            "removed_run" => removed_runs.push(value),
            "experiment_variant" => experiment_variants.push(value),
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
        experiment_variants,
        unavailable,
        unsupported,
    })
}

fn verified_inventory(root: &Path, view: &Catalog) -> Result<(usize, u64)> {
    let mut count = 0usize;
    let mut bytes = 0u64;
    visit_objects(root, view, |path, hash| {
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
fn remove_run(
    db: &mut Connection,
    root: &Path,
    workspace_id: &str,
    run_id: &str,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    let previous = expected.ok_or("revision_required")?;
    let (tx, revision) = publication(db, root, Some(previous))?;
    if !tx
        .prepare("SELECT 1 FROM workspace WHERE id=?1")?
        .exists([workspace_id])?
    {
        return Err("workspace_identity_mismatch".into());
    }
    if let Some(receipt) = lookup_optional(&tx, run_id, "removed_run")? {
        return Ok((
            receipt["removed_revision"]
                .as_i64()
                .ok_or("invalid_reference")?,
            receipt,
        ));
    }
    let attempts = failed_runs::remove(&tx, run_id, revision)?;
    if let (Some(receipt), None) = (attempts, lookup_optional(&tx, run_id, "run")?) {
        tx.commit()?;
        return Ok((revision, receipt));
    }
    let receipt = retirement_receipt(&tx, run_id, revision)?;
    // This receipt publishes the new revision even when a complementary
    // index used to hold the highest revision.
    tx.execute(
        "UPDATE entries SET revision=?1,kind='removed_run',metadata=?2 WHERE id=?3",
        params![revision, receipt.to_string(), run_id],
    )?;
    tx.commit()?;
    Ok((revision, receipt))
}

fn retirement_receipt(
    tx: &rusqlite::Transaction<'_>,
    run_id: &str,
    revision: i64,
) -> Result<Value> {
    let entry = lookup(tx, run_id, "run")?;
    let mut receipt = json!({
        "run_id":run_id, "profile":entry["profile"], "sha256":reference(&entry)?,
        "removed_revision":revision
    });
    if is_experiment(&entry)? {
        if let Some(other) = experiment::variant(tx, run_id)? {
            receipt["variant_sha256"] = json!(reference(&other)?);
            tx.execute(
                "DELETE FROM entries WHERE kind='experiment_variant' AND id=?1",
                [experiment::variant_key(run_id)],
            )?;
        }
    }
    Ok(receipt)
}

/// Execute one versioned request. The caller supplies local paths separately.
/// Each call closes its catalog connection before returning.
pub fn execute(root: &Path, request: &str, library: Option<&Path>) -> Result<Value> {
    let mut request: Request = serde_json::from_str(request)?;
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
    // The file of the catalog names its folder.
    let root = match root.parent() {
        Some(folder) if root.ends_with(CATALOG) && root.is_file() => folder,
        _ => root,
    };
    refuse_old_workspace(root)?;
    match &request.operation {
        Create {
            project_id,
            allow_existing_directory,
            experiments,
        } => {
            if let Some(paths) = experiments {
                let scratch = tempfile::tempdir_in(parent_directory(root))?;
                let stage = scratch.path().join("project");
                create(&stage, project_id, false)?;
                let mut db = Connection::open(stage.join(CATALOG))?;
                for path in paths {
                    experiment::import(&mut db, &stage, path, None, None, None, None)?;
                }
                if list(&db)?.runs.len() != paths.len() {
                    return Err("Duplicate native workspace run".into());
                }
                backup(&stage, db, root)?;
            } else {
                create(root, project_id, *allow_existing_directory)?
            }
        }
        Unpack { archive } => snapshot::unpack(archive, root)?,
        _ if !root.join(CATALOG).try_exists()? => {
            return Err(format!("{} holds no workspace", root.display()).into());
        }
        _ => {}
    }
    // A writer killed during its commit leaves a journal, which SQLite cannot roll back read-only.
    let interrupted = root.join(format!("{CATALOG}-journal")).exists();
    let flags = if write || interrupted {
        OpenFlags::SQLITE_OPEN_READ_WRITE
    } else {
        OpenFlags::SQLITE_OPEN_READ_ONLY
    };
    let mut db = Connection::open_with_flags(root.join(CATALOG), flags)?;
    catalog_layout(&db)?;
    if !write {
        db.execute_batch("BEGIN")?;
    }
    let (id, project): (String, String) =
        db.query_row("SELECT id,project FROM workspace", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
    if request
        .expected_workspace_id
        .as_deref()
        .is_some_and(|expected| expected != id)
    {
        return Err("workspace_identity_mismatch".into());
    }
    // Reads pin one revision. Immutable object reads and inference need no SQL lock.
    let mut revision = if write {
        0
    } else if let Some(revision) = request.at_revision {
        select_revision(&db, revision)?
    } else {
        checked_revision(&db, expected)?
    };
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
            retain,
        } => {
            let entry = stage_dataset(root, &dataset_id, &artifact, retain, None)?;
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
        } => {
            let entry = lookup(&db, &dataset_id, "dataset")?;
            drop(db);
            crate::results::regular_file(&artifact)?;
            if entry["input_content_fingerprint"] != dataset_fingerprint(&fs::read(artifact)?)? {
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
        Merge { source } => {
            let (committed, receipt) = merge::merge(&mut db, root, &source, expected)?;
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
        RemoveRun {
            workspace_id,
            run_id,
        } => {
            let (committed, receipt) =
                remove_run(&mut db, root, &identity(workspace_id)?, &run_id, expected)?;
            revision = committed;
            receipt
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
        Backup { destination } => {
            backup(root, db, &destination)?;
            Value::Null
        }
        Pack { destination } => snapshot::pack(root, db, &destination)?,
        ImportExperiment {
            artifact,
            companion,
            unscored_prediction,
        } => {
            let (committed, receipt) = experiment::import(
                &mut db,
                root,
                &artifact,
                companion,
                unscored_prediction,
                None,
                expected,
            )?;
            revision = committed;
            receipt
        }
        ImportHostExperiment {
            artifact,
            workspace_id,
            inventories,
            companion,
            unscored_prediction,
        } => {
            if identity(workspace_id)? != id {
                return Err("workspace_identity_mismatch".into());
            }
            let (committed, receipt) = experiment::import(
                &mut db,
                root,
                &artifact,
                companion,
                unscored_prediction,
                Some(inventories),
                expected,
            )?;
            revision = committed;
            receipt
        }
        ImportTraining(input) => {
            // The immutable workspace identity and the publication transaction
            // use the same open catalog. Check before staging any object.
            if input
                .workspace_id
                .as_ref()
                .is_some_and(|expected| *expected != id)
            {
                return Err("workspace_identity_mismatch".into());
            }
            let (committed, entry) = training::import(&mut db, root, *input, expected)?;
            revision = committed;
            entry
        }
        ExportRun {
            run_id,
            destination,
            experiment_sha256,
        } => {
            let entry = experiment::select_export(&db, &run_id, experiment_sha256.as_deref())?;
            drop(db);
            if is_experiment(&entry)? {
                experiment::export(root, &entry, &destination)?;
            } else {
                export_object(root, &entry, &destination)?;
            }
            entry
        }
        ExportModel {
            run_id,
            row,
            destination,
        } => {
            let entry = experiment::select_for_prediction(&db, &run_id)?;
            drop(db);
            let model = entry["members"].get(experiment::MODEL).ok_or_else(|| {
                format!("model_not_retained: the run `{run_id}` was saved without a model. Run the recipe with `refit: true`")
            })?;
            if let Some(row) = row {
                outside_workspace(root, &destination)?;
                let budget = crate::n4a::N4aMemoryBudget::host_allocator();
                let bytes = read_object(root, model)?;
                let file = crate::n4a::open_n4a_bytes(&bytes, budget)?;
                let mut run = crate::n4a_owner_native::recipe_record(&file)?;
                run["results"] = experiment::query(root, &entry, false, false)?;
                let selected = crate::read_run::final_model(&run, Some(&row))?;
                let archive = crate::n4a_owner_native::recipe_archive(&selected, budget)?;
                let hash = &archive.receipt().container_sha256;
                let parent = parent_directory(&destination);
                let mut stage = tempfile::NamedTempFile::new_in(parent)?;
                stage.write_all(archive.archive_bytes())?;
                publish_file(stage, &destination, hash, false)?;
                crate::durability::sync_directory(parent)?;
                json!({"sha256":hash})
            } else {
                export_object(root, model, &destination)?;
                model.clone()
            }
        }
        ExportTraining {
            run_id,
            destination,
        } => {
            let entry = lookup(&db, &run_id, "run")?;
            drop(db);
            training::export(root, &entry, &destination)?;
            entry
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
        Append {
            run_id,
            recipe_id,
            dataset_id,
            artifact,
        } => {
            revision = append(
                &mut db,
                root,
                &run_id,
                &recipe_id,
                dataset_id.as_deref(),
                &artifact,
                expected,
            )?;
            Value::Null
        }
        List { verify_objects } => {
            let view = list(&db)?;
            drop(db);
            if verify_objects {
                verified_inventory(root, &view)?;
            }
            serde_json::to_value(view)?
        }
        FindRuns { dataset } => {
            let view = list(&db)?;
            drop(db);
            run_list::find(root, &view, dataset.as_deref())?
        }
        RuntimeInventory { installation } => {
            drop(db);
            installation.inventory()?
        }
        PlanInstallations { run_id } => {
            let entry = lookup(&db, &run_id, "run")?;
            drop(db);
            installation::plan(&entry)?
        }
        VerifyInstallations {
            run_id,
            installations,
            report_changes,
        } => {
            let entry = lookup(&db, &run_id, "run")?;
            drop(db);
            installation::verify(&entry, installations, report_changes)?
        }
        QueryObservations(query) => {
            let entry = lookup(&db, &query.run_id, "run")?;
            drop(db);
            query.read(root, &entry)?
        }
        QueryPredictions(query) => query.page(db, root, &id, revision)?,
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
        AppendPrediction(request) => {
            let (published, entry) =
                request.insert(root, &mut db, expected_workspace_id, expected)?;
            revision = published;
            entry
        }
        ReadPredictions { prediction_id } => {
            let entries = standalone::entries(&db, prediction_id.as_deref())?;
            drop(db);
            let records = entries
                .into_iter()
                .map(|(id, entry)| standalone::read(root, &id, &entry))
                .collect::<Result<Vec<_>>>()?;
            Value::Array(records)
        }
        ReadPrediction { prediction_id } => {
            let entry = lookup(&db, &prediction_id, "prediction")?;
            drop(db);
            standalone::read(root, &prediction_id, &entry)?
        }
        QueryScoreSummaries { run_id } => {
            let entry = lookup(&db, &run_id, "run")?;
            drop(db);
            if !is_experiment(&entry)? {
                return Err("experiment_required".into());
            }
            let view = experiment::native_results(root, &entry)?;
            serde_json::to_value(view.linked_score_summaries()?)?
        }
        ExperimentEntry { run_id, session } => {
            let entry = experiment::select_for_prediction(&db, &run_id)?;
            if session {
                experiment::require_model(&entry)?;
            }
            if entry["members"].get(experiment::MODEL).is_some() {
                entry["sha256"].clone()
            } else {
                Value::Null
            }
        }
        Query { run_id, arrays } => {
            let arrays = arrays.unwrap_or(true);
            let one = matches!(run_id, Some(RunIds::One(_)));
            let entries = match run_id {
                Some(RunIds::One(id)) => vec![lookup(&db, &id, "run")?],
                Some(RunIds::Several(ids)) => ids
                    .iter()
                    .map(|id| lookup(&db, id, "run"))
                    .collect::<Result<Vec<_>>>()?,
                None => list(&db)?
                    .runs
                    .into_iter()
                    .filter(|row| row["profile"] == experiment::PROFILE)
                    .collect(),
            };
            drop(db);
            if one {
                query_run(root, &entries[0], arrays, false)?
            } else {
                entries
                    .iter()
                    .map(|entry| query_run(root, entry, arrays, true))
                    .collect::<Result<Vec<_>>>()?
                    .into()
            }
        }
        PredictMatrix {
            run_id,
            x,
            sample_ids,
            metadata,
            dataset,
        } => {
            let entry = experiment::select_for_prediction(&db, &run_id)?;
            drop(db);
            use crate::conformal_rows::RowIdentity;
            let (rows, identity) = match (dataset, x, sample_ids, metadata) {
                (Some(dataset), None, None, None) => {
                    let identity = RowIdentity::of_dataset(&dataset);
                    (experiment::Rows::Dataset(dataset), identity)
                }
                (None, Some(x), ids, metadata) => {
                    use crate::pipeline_workflow::dsl_sources::names_of_new_rows;
                    let given = json!({"sample_ids": ids, "metadata": metadata});
                    let ids = names_of_new_rows(&given, x.len());
                    let identity = RowIdentity::of_new_rows(&given, x.len());
                    (
                        experiment::Rows::Matrix(x, Vec::deserialize(ids)?, metadata),
                        identity,
                    )
                }
                _ => return Err("give `dataset`, or `x` with `sample_ids` and `metadata`".into()),
            };
            let mut answer = experiment::predict_matrix(root, &entry, library, rows)?;
            identity.write_to(&mut answer);
            answer
        }
        Predict {
            artifact_id,
            dataset,
            prediction_id,
        } => {
            if db
                .prepare("SELECT 1 FROM entries WHERE id=?1 AND kind='external'")?
                .exists([&artifact_id])?
            {
                return Err("unavailable_controller".into());
            }
            let entry = lookup(&db, &artifact_id, "run")?;
            if entry["profile"] == training::PROFILE {
                return Err("unavailable_controller".into());
            }
            if is_experiment(&entry)? {
                return Err(if entry["model_retained"] == true
                    || experiment::variant(&db, &artifact_id)?.is_some()
                {
                    "export_experiment_for_replay"
                } else {
                    "model_not_retained"
                }
                .into());
            }
            drop(db);
            let model = read_json_object(root, &entry)?;
            predict_multimodal(
                &json!({"model":model,"dataset":dataset}),
                library.ok_or("methods_library_required")?,
                &prediction_id,
            )?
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
    fn saved_recipes_match_typed_models_up_to_number_encoding() {
        let saved =
            serde_json::json!({"steps":[{"params":{"alpha":4,"seed":9007199254740993_u64}}]});
        let typed =
            serde_json::json!({"steps":[{"params":{"alpha":4.0,"seed":9007199254740993_u64}}]});
        assert!(same_numbers(&saved, &typed));
        let other_int =
            serde_json::json!({"steps":[{"params":{"alpha":4,"seed":9007199254740992_u64}}]});
        assert!(!same_numbers(&saved, &other_int));
        let other_value =
            serde_json::json!({"steps":[{"params":{"alpha":4.5,"seed":9007199254740993_u64}}]});
        assert!(!same_numbers(&saved, &other_value));
        assert!(!same_numbers(
            &serde_json::json!({"a":1}),
            &serde_json::json!({"a":1,"b":2})
        ));
    }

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
    fn a_workspace_of_1_10_is_refused_and_stays_as_it_was() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let request = |operation: serde_json::Value| {
            serde_json::json!({"schema": SCHEMA, "operation": operation}).to_string()
        };
        let create = request(serde_json::json!({
            "name": "create", "project_id": "lab", "allow_existing_directory": true
        }));
        fs::write(root.join("store.sqlite"), "runs of 1.10")?;
        for wanted in [&create, &request(serde_json::json!({"name": "identity"}))] {
            let text = execute(root, wanted, None).unwrap_err().to_string();
            assert!(
                text.contains("nirs4all 1.10 or an earlier version wrote it"),
                "{text}"
            );
        }
        assert_eq!(fs::read_dir(root)?.count(), 1);
        // The first versions had one manifest for each pipeline of a run.
        let first = tempfile::tempdir()?;
        let pipeline = first.path().join("runs/run-1/pipeline-1");
        fs::create_dir_all(&pipeline)?;
        fs::write(pipeline.join("manifest.yaml"), "run_id: run-1")?;
        let refused = crate::run_workspace::ensure(first.path()).unwrap_err();
        assert!(refused.contains("an earlier version wrote it"), "{refused}");
        assert_eq!(fs::read_dir(first.path())?.count(), 1);
        // Another folder with the name `runs` is no workspace.
        fs::remove_file(pipeline.join("manifest.yaml"))?;
        let list = request(serde_json::json!({"name": "list"}));
        let none = execute(first.path(), &list, None).unwrap_err().to_string();
        assert!(none.ends_with("holds no workspace"), "{none}");
        assert_eq!(fs::read_dir(first.path())?.count(), 1);
        execute(first.path(), &create, None)?;
        let by_folder = execute(first.path(), &list, None)?;
        assert_eq!(
            execute(&first.path().join(CATALOG), &list, None)?,
            by_folder
        );
        // The `sqlite3` command leaves an empty file, which holds no run.
        fs::write(root.join("store.sqlite"), "")?;
        execute(root, &create, None)?;
        Connection::open(root.join(CATALOG))?.execute_batch("PRAGMA user_version=1")?;
        let refused = execute(root, &list, None).unwrap_err().to_string();
        assert!(refused.contains("an earlier version wrote it"), "{refused}");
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
        assert_eq!(operations.as_object().unwrap().len(), 44);
        for (request, read_only) in [
            (json!({"name":"identity"}), true),
            (json!({"name":"experiment_entry","run_id":"run"}), true),
            (
                json!({"name":"append_prediction","prediction_id":"p","prediction":{"schema_version":1,"points":[[1.0]]}}),
                false,
            ),
            (json!({"name":"read_prediction","prediction_id":"p"}), true),
            (json!({"name":"read_predictions"}), true),
            (
                json!({"name":"append_record","profile":"host.v1","record_id":"s","fingerprint":"f","payload_json":"{}"}),
                false,
            ),
            (
                json!({"name":"read_record","profile":"host.v1","record_id":"s"}),
                true,
            ),
            (json!({"name":"read_records","profile":"host.v1"}), true),
            (
                json!({"name":"import_host_experiment","artifact":"experiment","workspace_id":"id"}),
                false,
            ),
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
                json!({"name":"remove_run", "workspace_id":"id", "run_id":"run"}),
                false,
            ),
            (
                json!({"name":"retire_referenced_runs","profile":"host.end.v1",
                    "record_id":"g","fingerprint":"f","payload_json":"{}"}),
                false,
            ),
            (
                json!({"name":"export_training","run_id":"run","destination":"pair"}),
                true,
            ),
            (json!({"name":"query_observations","run_id":"run"}), true),
            (json!({"name":"query_score_summaries","run_id":"run"}), true),
            (
                json!({"name":"query_predictions","run_ids":["run"],"limit":1}),
                true,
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
                json!({"run_id":id,"profile":experiment::PROFILE,
                "sha256":id.repeat(64)}),
                None,
            )?;
        }
        let (tx, revision) = publication(&mut db, root, Some(3))?;
        insert_entry(
            &tx,
            revision,
            &experiment::variant_key("a"),
            "experiment_variant",
            json!({"run_id":"a","profile":experiment::PROFILE,"sha256":"c".repeat(64)}),
        )?;
        tx.commit()?;
        let before = list(&db)?;
        let request = json!({"schema":SCHEMA,"expected_revision":4,
        "expected_workspace_id":created["workspace_id"],"operation":{
            "name":"retire_referenced_runs","profile":"retired.v1","record_id":"g",
            "fingerprint":"f","payload_json":"{}","references":[
                {"kind":"record","profile":"group.v1","record_id":"g","sha256":header["result"]["sha256"]},
                {"kind":"run","run_id":"a","sha256":"c".repeat(64)},
                {"kind":"run","run_id":"b","sha256":"b".repeat(64)}
            ]}});
        for (key, value) in [
            ("/expected_workspace_id", json!("foreign")),
            ("/expected_revision", json!(3)),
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
        assert_eq!(outcome["revision"], 5);
        assert_eq!(outcome["result"]["retired_count"], 2);
        let after = list(&db)?;
        assert!(after.runs.is_empty() && after.experiment_variants.is_empty());
        assert_eq!(after.records.len(), 2);
        assert_eq!(after.removed_runs.len(), 2);
        assert!(after
            .removed_runs
            .iter()
            .all(|r| r["removed_revision"] == 5));
        assert!(after.removed_runs.iter().any(|r| r["run_id"] == "a"
            && r["sha256"] == "a".repeat(64)
            && r["variant_sha256"] == "c".repeat(64)));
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
            json!({"name":"backup","destination":backup}),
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
                json!({"run_id":id,"profile":experiment::PROFILE,"sha256":id.repeat(64)}),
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
            (json!({"name":"backup","destination":target}), at(4)),
            (json!({"name":"pack","destination":target}), at(4)),
        ] {
            refused(operation, pins, "revision_not_applicable");
        }
        assert!(!target.exists());

        remove_run(
            &mut db,
            root,
            created["workspace_id"].as_str().unwrap(),
            "a",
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
        assert!(refusal.starts_with("unsupported_workspace_version: 9 comes from a later"));
    }
}
