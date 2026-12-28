//! Keep the owner's closed experiment as a set of immutable members.
//! Queries read the owner's result files. No member repeats them.
use super::{
    digest, identifier, insert_entry, is_digest, outside_workspace, parent_directory, publish_file,
    reference, Result,
};
use crate::n4a_owner_portable::StoredRecipe;
use crate::results::{open_experiment_results, regular_file, RESULT_FILES, SCHEMA};
use crate::results_read::without_arrays;
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub(super) const PROFILE: &str = SCHEMA;
const INDEX: &str = "experiment.json";
pub(super) const MODEL: &str = "model.n4a";
const HOST_STATE: &str = "host_state";
const VARIANT: &str = "experiment_variant";

pub(super) fn variant_key(run_id: &str) -> String {
    format!("experiment/{run_id}")
}

pub(super) fn variant(db: &Connection, run_id: &str) -> Result<Option<Value>> {
    super::lookup_optional(db, &variant_key(run_id), VARIANT)
}

pub(super) fn select_export(db: &Connection, run_id: &str, hash: Option<&str>) -> Result<Value> {
    let first = super::lookup(db, run_id, "run")?;
    if !super::is_experiment(&first)? {
        return if hash.is_none() {
            Ok(first)
        } else {
            Err("unexpected_experiment_digest".into())
        };
    }
    let other = variant(db, run_id)?;
    match hash {
        None if other.is_some() => Err("experiment_choice_required".into()),
        None => Ok(first),
        Some(hash) if reference(&first)? == hash => Ok(first),
        Some(hash) => other
            .filter(|entry| entry["sha256"] == hash)
            .ok_or_else(|| "unknown_experiment".into()),
    }
}

/// An experiment can have one results-only entry and a second closure
/// retaining a model. Only the latter is eligible for prediction.
pub(super) fn select_for_prediction(db: &Connection, run_id: &str) -> Result<Value> {
    let entry = super::lookup(db, run_id, "run")?;
    if entry["model_retained"] == false && super::is_experiment(&entry)? {
        if let Some(other) = variant(db, run_id)? {
            return Ok(other);
        }
    }
    Ok(entry)
}

/// Give a file a second name. exFAT, FAT and some network folders have no hard links: copy there.
fn link_or_copy(source: &Path, target: &Path) -> std::io::Result<()> {
    fs::hard_link(source, target).or_else(|_| fs::copy(source, target).map(drop))
}

fn members(with_model: bool) -> impl Iterator<Item = String> {
    [INDEX]
        .into_iter()
        .chain(with_model.then_some(MODEL))
        .map(String::from)
        .chain(RESULT_FILES.map(|name| format!("results/{name}")))
}

/// The host interprets one opaque state. A named set can retain distinct
/// fitted variants of a producer without duplicating the archive.
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum HostDeclaration {
    Single {
        codec: String,
        sha256: String,
        controller_id: String,
        controller_version: String,
        requirement: super::Requirement,
    },
    Named {
        codec: String,
        sha256: String,
        outputs: Vec<HostOutput>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HostOutput {
    output_binding_id: String,
    artifact_id: String,
    variant_id: String,
    producer_port: String,
    controller_id: String,
    controller_version: String,
    requirement: super::Requirement,
}

struct HostRefit {
    sha256: String,
    controllers: BTreeMap<String, Value>,
    requirements: BTreeMap<String, super::Requirement>,
    inventories: Option<Value>,
}

impl HostRefit {
    /// Keep the measured installations, so that a later reader can name what changed.
    fn measured(
        mut self,
        inventories: Option<Vec<super::installation::Inventory>>,
    ) -> Result<Self> {
        self.inventories = inventories
            .map(|items| super::installation::retain(self.requirements.values(), items))
            .transpose()?;
        Ok(self)
    }

    fn add_controller(
        &mut self,
        id: String,
        version: String,
        requirement: super::Requirement,
    ) -> Result<()> {
        identifier(&id)?;
        identifier(&version)?;
        super::requirement_nodes(std::slice::from_ref(&requirement))?;
        let controller = json!({"controller_id": id, "controller_version": version});
        let node = &requirement.node;
        if let Some(previous) = self.controllers.get(node) {
            if *previous != controller || self.requirements[node] != requirement {
                return Err("host_refit_controller_mismatch".into());
            }
        } else {
            self.controllers.insert(node.clone(), controller);
            self.requirements.insert(node.clone(), requirement);
        }
        Ok(())
    }

    fn read(verified: &crate::results::ExperimentResults) -> Result<Self> {
        if verified.model_archive.is_some() {
            return Err("ambiguous_experiment_model".into());
        }
        let native = &verified.native;
        let declaration = HostDeclaration::deserialize(&native.manifest["host_refit"])?;
        let (codec, sha256) = match &declaration {
            HostDeclaration::Single { codec, sha256, .. }
            | HostDeclaration::Named { codec, sha256, .. } => (codec, sha256),
        };
        identifier(codec)?;
        if !is_digest(sha256) {
            return Err("invalid_reference".into());
        }
        let mut state = Self {
            sha256: sha256.clone(),
            controllers: BTreeMap::new(),
            requirements: BTreeMap::new(),
            inventories: None,
        };
        let unmeasured = native.manifest.get("refit_lineage").is_some();
        let winner = &verified.winner_variant_id;
        match declaration {
            HostDeclaration::Single {
                controller_id,
                controller_version,
                requirement,
                ..
            } => {
                let producer = &requirement.node;
                if unmeasured {
                    if native.refit_lineage_controller(producer, winner)
                        != Some((&controller_id, &controller_version))
                    {
                        return Err("host_refit_lineage_mismatch".into());
                    }
                } else if !native.has_refit_output(producer, winner) {
                    return Err("host_refit_producer_mismatch".into());
                }
                state.add_controller(controller_id, controller_version, requirement)?;
            }
            HostDeclaration::Named { outputs, .. } => {
                if unmeasured
                    || outputs.len() < 2
                    || !outputs.iter().any(|o| &o.variant_id == winner)
                {
                    return Err("invalid_host_refit_outputs".into());
                }
                let mut measured: BTreeSet<_> = native.linked_refit_outputs().collect();
                let mut bindings = BTreeSet::new();
                let mut artifacts = BTreeSet::new();
                for output in &outputs {
                    identifier(&output.output_binding_id)?;
                    identifier(&output.artifact_id)?;
                    identifier(&output.variant_id)?;
                    identifier(&output.producer_port)?;
                    if !bindings.insert(&output.output_binding_id)
                        || !artifacts.insert(&output.artifact_id)
                        || !measured.remove(&(
                            output.requirement.node.as_str(),
                            Some(output.producer_port.as_str()),
                            output.variant_id.as_str(),
                        ))
                    {
                        return Err("invalid_host_refit_outputs".into());
                    }
                }
                for output in outputs {
                    state.add_controller(
                        output.controller_id,
                        output.controller_version,
                        output.requirement,
                    )?;
                }
            }
        }
        Ok(state)
    }
}

/// Publish one verified experiment, with an optional SDK companion record and
/// an optional supplemental prediction for its unlabelled rows. Objects are
/// staged first; one transaction then inserts every catalog row or none.
/// A new supplemental prediction is allowed only with the initial run row.
pub(super) fn import(
    db: &mut Connection,
    root: &Path,
    source: &Path,
    companion: Option<super::records::Record>,
    unscored: Option<Box<super::standalone::Unscored>>,
    host: Option<Option<Vec<super::installation::Inventory>>>,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    let objects = root.join("objects");
    let mut files = Vec::new();
    // Validate the same bytes we stage, even when the caller can change the input.
    let mut read = |name: &str| -> Result<Vec<u8>> {
        use std::io::Write;
        let path = source.join(name);
        regular_file(&path)?;
        let bytes = fs::read(path)?;
        let mut file = tempfile::NamedTempFile::new_in(&objects)?;
        file.write_all(&bytes)?;
        files.push((name.to_owned(), file));
        Ok(bytes)
    };
    let index = read(INDEX)?;
    let declared: Value = serde_json::from_slice(&index)?;
    let model = (!declared["model_archive"].is_null())
        .then(|| read(MODEL))
        .transpose()?;
    let [manifest, scores, predictions] = RESULT_FILES.map(|name| read(&format!("results/{name}")));
    let verified = crate::results::read_indexed(
        source,
        declared,
        &manifest?,
        &scores?,
        predictions?,
        model.as_deref(),
    )?;
    identifier(&verified.run_id)?;
    let index_hash = digest(&index);
    if host.is_some() != verified.native.manifest.get("host_refit").is_some() {
        return Err("host_refit_profile_mismatch".into());
    }
    // A refused link must leave no orphaned data, model or companion blobs.
    let prediction = unscored
        .map(|input| input.admit(&verified, &index_hash))
        .transpose()?;
    let mut inventory = json!({});
    let refit = if let Some(inventories) = host {
        let state = HostRefit::read(&verified)?.measured(inventories)?;
        let file = source.join(HOST_STATE);
        regular_file(&file)?;
        super::copy_verified(&file, &objects.join(&state.sha256), &state.sha256, true)?;
        inventory[HOST_STATE] = json!({"sha256": state.sha256});
        Some(state)
    } else {
        None
    };
    for (name, file) in files {
        let hash = member_hash(&verified.index, &index_hash, &name)?;
        publish_file(file, &objects.join(hash), hash, true)?;
        inventory[name] = json!({"sha256":hash});
    }
    let companion = companion
        .map(|record| record.stage_companion(root, &verified.run_id, &index_hash))
        .transpose()?;
    let prediction = prediction.map(|input| input.stage(root)).transpose()?;
    let (tx, next) = super::publication(db, root, expected)?;
    // Both indexes have passed the owner reader. Admit exactly one complementary
    // retention choice, only for the same byte-identical result triple.
    let entry = catalog_entry(
        &verified.index,
        &index_hash,
        inventory,
        refit,
        &verified.native.manifest,
    );
    let (revision, complementary) = insert_run(&tx, next, &verified.run_id, entry)?;
    let supplemental = prediction
        .map(|staged| staged.insert(&tx, next, None, !complementary && revision == next))
        .transpose()?;
    let (revision, receipt) = match companion {
        Some(staged) => staged.insert(&tx, next)?,
        None => (revision, Value::Null),
    };
    tx.commit()?;
    Ok((
        supplemental.map_or(revision, |(published, _)| published.max(revision)),
        receipt,
    ))
}

fn member_hash<'a>(index: &'a Value, index_hash: &'a str, name: &str) -> Result<&'a str> {
    match name {
        INDEX => Ok(index_hash),
        MODEL => reference(&index["model_archive"]),
        _ => index["results"][name.trim_start_matches("results/")]
            .as_str()
            .ok_or_else(|| "invalid_reference".into()),
    }
}

/// Publish a run in the process that trained it, without an intermediate folder.
pub(crate) fn save<'a>(
    root: &Path,
    index: &Value,
    mut files: impl Iterator<Item = (String, &'a [u8])>,
) -> Result<()> {
    super::refuse_old_workspace(root)?;
    let mut db = Connection::open_with_flags(
        root.join(super::CATALOG),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE,
    )?;
    super::catalog_layout(&db)?;
    let id = index["run_id"].as_str().unwrap();
    identifier(id)?;
    let (_, bytes) = files.next().unwrap();
    let hash = digest(bytes);
    super::publish(root, bytes, &hash)?;
    let mut inventory = json!({INDEX:{"sha256":hash}});
    for (name, bytes) in files {
        let sha = member_hash(index, &hash, &name)?;
        super::publish(root, bytes, sha)?;
        inventory[name] = json!({"sha256":sha});
    }
    let entry = catalog_entry(index, &hash, inventory, None, &Value::Null);
    let (tx, next) = super::publication(&mut db, root, None)?;
    insert_run(&tx, next, id, entry)?;
    tx.commit()?;
    Ok(())
}

fn insert_run(
    tx: &rusqlite::Transaction<'_>,
    next: i64,
    id: &str,
    entry: Value,
) -> Result<(i64, bool)> {
    let complementary =
        super::lookup_optional(tx, id, "run")?.is_some_and(|first| complementary(&first, &entry));
    let (key, kind) = if complementary {
        (variant_key(id), VARIANT)
    } else {
        (id.to_string(), "run")
    };
    Ok((insert_entry(tx, next, &key, kind, entry)?, complementary))
}

fn complementary(first: &Value, other: &Value) -> bool {
    first["profile"] == PROFILE
        && other["profile"] == PROFILE
        && first.get("host_refit").is_none()
        && other.get("host_refit").is_none()
        && first["run_id"] == other["run_id"]
        && first["winner_variant_id"] == other["winner_variant_id"]
        && first["model_retained"] != other["model_retained"]
        && members(false)
            .filter(|name| name != INDEX)
            .all(|name| first["members"][&name] == other["members"][&name])
}

fn catalog_entry(
    index: &Value,
    index_hash: &str,
    inventory: Value,
    refit: Option<HostRefit>,
    manifest: &Value,
) -> Value {
    let with_model = !index["model_archive"].is_null() || refit.is_some();
    let mut entry = json!({
        "run_id": index["run_id"], "profile": PROFILE, "sha256": index_hash,
        "winner_variant_id": index["winner_variant_id"], "members": inventory,
        "model_retained": with_model,
        "validation_level": if with_model {
            "native_results_and_model_prediction_closure"
        } else { "native_results" },
        "unattested_display_fields": ["dataset", "task_type"]
    });
    if let Some(state) = refit {
        entry["host_refit"] = manifest["host_refit"].clone();
        entry["controllers"] = json!(state.controllers);
        entry["requirements"] = json!(state.requirements.into_values().collect::<Vec<_>>());
        if let Some(items) = state.inventories {
            entry["inventories"] = items;
        }
        entry["validation_level"] = if manifest.get("refit_lineage").is_some() {
            json!("native_results_and_unmeasured_host_refit")
        } else {
            json!("native_results_and_opaque_host_bytes")
        };
    }
    entry
}

/// Re-admit an experiment at the snapshot boundary. Use owner readers on
/// the staged bytes, even if an external writer recomputed every digest.
pub(super) fn admit_snapshot(
    root: &Path,
    db: &Connection,
    entry: &Value,
    alternate: bool,
) -> Result<()> {
    let id = entry["run_id"]
        .as_str()
        .ok_or("experiment_identity_mismatch")?;
    identifier(id)?;
    let first = super::lookup(db, id, "run")?;
    if alternate {
        if variant(db, id)?.as_ref() != Some(entry) || !complementary(&first, entry) {
            return Err("experiment_variant_mismatch".into());
        }
    } else if &first != entry {
        return Err("experiment_identity_mismatch".into());
    }
    let stage = tempfile::tempdir_in(root)?;
    fs::create_dir(stage.path().join("results"))?;
    let objects = root.join("objects");
    let mut inventory = json!({});
    let host = entry.get("host_refit").is_some();
    for name in members(!host && entry["model_retained"] == true) {
        let hash = reference(&entry["members"][&name])?;
        link_or_copy(&objects.join(hash), &stage.path().join(&name))?;
        inventory[name] = json!({"sha256":hash});
    }
    let verified = open_experiment_results(stage.path())?;
    let refit = if verified.native.manifest.get("host_refit").is_some() {
        let retained = serde_json::from_value(entry["inventories"].clone())?;
        let state = HostRefit::read(&verified)?.measured(retained)?;
        inventory[HOST_STATE] = json!({"sha256":state.sha256});
        Some(state)
    } else {
        None
    };
    let hash = reference(&entry["members"][INDEX])?;
    if &catalog_entry(
        &verified.index,
        hash,
        inventory,
        refit,
        &verified.native.manifest,
    ) != entry
    {
        return Err("experiment_inventory_mismatch".into());
    }
    Ok(())
}

/// Answer with the owner's rows. Without arrays each row keeps its scores,
/// scope and array shapes, and a fingerprint says which rows its scores count.
pub(super) fn query(root: &Path, entry: &Value, arrays: bool, summaries: bool) -> Result<Value> {
    let mut native = native_results(root, entry)?;
    let summaries = (summaries && native.manifest.get("score_links").is_some())
        .then(|| native.linked_score_summaries())
        .transpose()?;
    let rows = std::mem::take(&mut native.predictions).into_iter();
    let rows = rows.map(|row| match arrays {
        true => serde_json::to_value(row),
        false => without_arrays(row),
    });
    let rows = rows.collect::<std::result::Result<_, _>>()?;
    let mut view = serde_json::to_value(native)?;
    view["predictions"] = rows;
    if let Some(summaries) = summaries {
        view["score_summaries"] = serde_json::to_value(summaries)?;
    }
    Ok(view)
}

/// The new rows of a prediction.
pub(super) enum Rows {
    Dataset(Value),
    /// The features, the sample IDs and the text columns that a branch by metadata reads.
    Matrix(Vec<Vec<f64>>, Vec<String>, Option<Value>),
}

pub(super) fn require_model(entry: &Value) -> Result<()> {
    if !super::is_experiment(entry)? {
        return Err("experiment_required".into());
    }
    if entry.get("host_refit").is_some() {
        return Err("host_runtime_required".into());
    }
    if entry["model_retained"] != true {
        return Err("model_not_retained".into());
    }
    Ok(())
}

/// Pure prediction from one retained native archive. The operation has no
/// training input, host deserializer or write path into the catalog.
pub(super) fn predict_matrix(
    root: &Path,
    entry: &Value,
    library: Option<&Path>,
    rows: Rows,
) -> Result<Value> {
    require_model(entry)?;
    let index = super::read_json_object(root, entry)?;
    let hash = reference(&entry["members"][MODEL])?;
    if index["schema"] != PROFILE
        || index["run_id"] != entry["run_id"]
        || index["winner_variant_id"] != entry["winner_variant_id"]
        || reference(&index["model_archive"])? != hash
    {
        return Err("experiment_identity_mismatch".into());
    }
    let path = root.join("objects").join(hash);
    regular_file(&path)?;
    let archive = crate::n4a_native_package::open_native_package(
        &path,
        None,
        crate::n4a::N4aMemoryBudget::host_allocator(),
    )?;
    if archive.reference().archive_sha256() != hash {
        return Err("object_integrity".into());
    }
    let package = archive.predictor_package()?;
    let library = library.ok_or("methods_library_required")?;
    let run_id = format!("predict:{hash}");
    let campaign = &package.template.campaign;
    let of_dag = dag_ml_core::DSL_TRAINING_RECIPE_METADATA_KEY;
    // A package without a recipe reads a matrix.
    let outcome = if campaign.metadata.contains_key(of_dag) {
        use crate::pipeline_workflow::dsl_sources::{matrix_rows, new_rows, with_unread};
        let recipe = StoredRecipe::of(campaign)?;
        let config = recipe.config(campaign, recipe.bindings(campaign)?.1);
        let config = with_unread(config, &package.template.graph);
        let signed = campaign.metadata.get("raw_source_schema");
        let signed = signed.unwrap_or(&Value::Null);
        let rows = match rows {
            Rows::Dataset(dataset) => new_rows(&config, signed, &dataset)?,
            Rows::Matrix(x, ids, metadata) => {
                let x = crate::native_methods_replay::matrix_from_rows(x, "prediction X");
                let x = x.map_err(|e| e.to_string())?;
                matrix_rows(&config, signed, ids, x, metadata.unwrap_or_default())?
            }
        };
        crate::pipeline_workflow::FittedPipeline::of_package(package.clone(), library, &run_id)?
            .replay(rows, &run_id)?
    } else {
        let Rows::Matrix(x, sample_ids, None) = rows else {
            return Err("only a DAG-ML recipe reads `metadata` or a `dataset`".into());
        };
        let request = crate::native_methods_replay::matrix_request(
            &archive,
            sample_ids,
            x,
            library,
            None,
            &run_id,
            Default::default(),
        )?;
        crate::native_methods_replay::replay_matrix(&archive, request)?
    };
    // The closed replay checks exactly one block, its partition, row order
    // and target order against the input and the model's output binding.
    let point = &outcome.outputs[0].predictions[0];
    // Keep numeric coverages and tagged cells. Hosts with restricted field
    // names cannot represent coverage keys, and null is not an interval.
    let intervals = if package.conformal_calibration.is_some() {
        dag_ml_core::public_robustness::validate_independent_uncertainty_ids(
            package,
            &point.sample_ids,
        )?;
        let [block] = outcome.conformal_intervals.as_slice() else {
            return Err("missing_conformal_intervals".into());
        };
        block.intervals.as_slice()
    } else {
        &[]
    };
    Ok(json!({
        "y_pred": point.values, "sample_ids": point.sample_ids,
        "shape":[point.sample_ids.len(), point.target_names.len()],
        "model_name": point.producer_node, "intervals": intervals,
        "metadata": {
            "run_id": entry["run_id"], "winner_variant_id": entry["winner_variant_id"],
            "archive_sha256": hash, "sample_ids": point.sample_ids,
            "target_names": point.target_names,
            "replay_outcome_fingerprint": outcome.outcome_fingerprint,
            "warnings": outcome.warnings,
        }
    }))
}

/// Read the owner's result from the exact bytes that the admitted index names.
pub(super) fn native_results(
    root: &Path,
    entry: &Value,
) -> Result<dag_ml_results::NativeResultsView> {
    let index = super::read_json_object(root, entry)?;
    if index["schema"] != PROFILE
        || index["run_id"] != entry["run_id"]
        || index["winner_variant_id"] != entry["winner_variant_id"]
    {
        return Err("experiment_identity_mismatch".into());
    }
    let member = |name: &str| -> Result<Vec<u8>> {
        let entry = &entry["members"][format!("results/{name}")];
        if index["results"][name] != entry["sha256"] {
            return Err("experiment_inventory_mismatch".into());
        }
        regular_file(&root.join("objects").join(reference(entry)?))?;
        super::read_object(root, entry).map_err(|error| format!("{error}: {name}").into())
    };
    let [manifest, scores, predictions] = RESULT_FILES;
    let native = dag_ml_results::read_native_results_bytes(
        &member(manifest)?,
        &member(scores)?,
        member(predictions)?,
        false,
    )?;
    if native.manifest["run_id"] != index["run_id"]
        || native.manifest["selected_variant_id"] != index["winner_variant_id"]
    {
        return Err("experiment_identity_mismatch".into());
    }
    Ok(native)
}

pub(super) fn export(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    fs::create_dir(stage.path().join("results"))?;
    for name in members(entry["model_retained"] == true && entry.get("host_refit").is_none()) {
        let hash = reference(&entry["members"][&name])?;
        super::copy_verified(
            &root.join("objects").join(hash),
            &stage.path().join(name),
            hash,
            false,
        )?;
    }
    if let Some(state) = entry.get("host_refit") {
        let hash = reference(state)?;
        if hash != reference(&entry["members"][HOST_STATE])? {
            return Err("experiment_inventory_mismatch".into());
        }
        super::copy_verified(
            &root.join("objects").join(hash),
            &stage.path().join(HOST_STATE),
            hash,
            false,
        )?;
    }
    crate::durability::sync_directory(&stage.path().join("results"))?;
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}
