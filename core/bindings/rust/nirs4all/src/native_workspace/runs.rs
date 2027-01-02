//! The runs of a workspace. A run is the files of its folder, as [`crate::run_folder`] writes them,
//! and one entry of the catalogue that says what a list or a ranking of runs shows.
#[cfg(test)]
#[path = "runs_tests.rs"]
pub(crate) mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path};
use std::sync::Arc;

use dag_ml_core::MetricObjective;
use dag_ml_results::files::Parts;
use dag_ml_results::read::Missing;
use dag_ml_results::store::{
    Column, Failure, Kept, RunHeader, RunStore, Search, Task, Trial, Unit,
};
use dag_ml_results::table::Table;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

use super::{
    checked_revision, copy_verified, digest, failed_runs, identifier, list, lookup_optional,
    open_catalog, outside_workspace, parent_directory, publication, publish, publish_file,
    read_object, records, references, regular_file, stage_file, Pins, Result,
};
use crate::ask::question::OneOrMore;
use crate::ask::{ask, Ask, Question, Results};
use crate::open_model::OpenModel;
use crate::run_folder::{check_model_file, model_file, run_name, RUN};

pub(super) const KIND: &str = "run";

/// The files of a run, or of saved predictions: the name of each one with its SHA-256.
pub(super) type Members = BTreeMap<String, String>;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Finished,
    Failed,
}

/// The model that a run chose.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct Best {
    model: String,
    name: String,
    /// The score that chose it: `cv.rmse`.
    score: String,
    value: Option<f64>,
    test: Option<f64>,
    /// What a ranking of several runs needs beside the value.
    objective: Option<MetricObjective>,
    unit: Unit,
}

/// What the catalogue keeps of a run that gave results.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(super) struct Entry {
    run_id: String,
    name: String,
    dataset: String,
    dataset_id: String,
    recipe_id: String,
    task: Task,
    started: Option<String>,
    completed: Option<String>,
    status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    best: Option<Best>,
    n_models: usize,
    n_failed: usize,
    /// The digest of `run.json` as the run wrote it, see [`digest_of_run`]. It names the run in a
    /// record, also after its predictions were removed.
    sha256: String,
    members: Members,
    /// The revision that last changed this entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revised: Option<i64>,
}

/// The runs that a question is about.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Filter {
    pub run: Option<OneOrMore<String>>,
    pub dataset: Option<OneOrMore<String>>,
    #[serde(deserialize_with = "one_or_more_statuses")]
    pub status: Option<Vec<Status>>,
    pub project: Option<OneOrMore<String>>,
    pub started: Option<Dates>,
    pub order: Order,
}

/// A wrong status is named in the error, which [`OneOrMore`] does not do.
fn one_or_more_statuses<'de, D: Deserializer<'de>>(
    given: D,
) -> std::result::Result<Option<Vec<Status>>, D::Error> {
    let all = match Value::deserialize(given)? {
        Value::Null => return Ok(None),
        Value::Array(all) => all,
        one => vec![one],
    };
    let all = all.into_iter().map(serde_json::from_value::<Status>);
    let all = all.collect::<std::result::Result<_, _>>();
    all.map(Some).map_err(D::Error::custom)
}

/// Both days are included: `{"min": "2026-12-01", "max": "2026-12-31"}`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Dates {
    pub min: Option<String>,
    pub max: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    #[default]
    Newest,
    /// By the score that chose the model of each run, for each dataset. A run without this value
    /// has no place in a ranking.
    Best,
}

impl Dates {
    fn hold(&self, date: Option<&str>) -> bool {
        let Some(date) = date else {
            return self.min.is_none() && self.max.is_none();
        };
        // A limit can be a day, or a day with its time: it says as much as it is long.
        let same_length = |limit: &String| date.get(..limit.len()).unwrap_or(date).to_owned();
        self.min.as_ref().is_none_or(|min| same_length(min) >= *min)
            && self.max.as_ref().is_none_or(|max| same_length(max) <= *max)
    }
}

impl Filter {
    fn accepts(&self, entry: &Value) -> bool {
        let one_of = |wanted: &Option<OneOrMore<String>>, field: &str| {
            let wanted = wanted.as_ref().map(OneOrMore::to_vec);
            wanted.is_none_or(|wanted| wanted.iter().any(|own| entry[field] == **own))
        };
        one_of(&self.run, "run_id")
            && one_of(&self.dataset, "dataset")
            && one_of(&self.project, "project")
            && self
                .status
                .as_ref()
                .is_none_or(|wanted| wanted.iter().any(|own| entry["status"] == json!(own)))
            && self
                .started
                .as_ref()
                .is_none_or(|dates| dates.hold(entry["started"].as_str()))
    }
}

/// The entries of these runs, the failed ones too. This reads the catalogue alone.
pub(super) fn find(db: &Connection, filter: &Filter) -> Result<Vec<Value>> {
    let view = list(db)?;
    let mut entries = view.runs;
    entries.extend(view.failed_runs);
    for run in filter.run.iter().flat_map(OneOrMore::to_vec) {
        if !entries.iter().any(|entry| entry["run_id"] == *run) {
            return Err(unknown(&run).into());
        }
    }
    entries.retain(|entry| filter.accepts(entry));
    match filter.order {
        Order::Newest => {
            entries.reverse();
            entries.sort_by(|a, b| b["started"].as_str().cmp(&a["started"].as_str()));
        }
        Order::Best => {
            entries.retain(|entry| entry["best"]["value"].is_number());
            entries.sort_by(|a, b| {
                // Values of other rows, or of another score, are on another scale.
                let scale = |entry: &Value| {
                    let best = &entry["best"];
                    [
                        &entry["dataset"],
                        &entry["dataset_id"],
                        &best["score"],
                        &best["unit"],
                    ]
                    .map(|field| field.as_str().map(String::from))
                };
                let value = |entry: &Value| entry["best"]["value"].as_f64().unwrap_or(f64::NAN);
                let values = value(a).total_cmp(&value(b));
                let values = match a["best"]["objective"] == json!(MetricObjective::Maximize) {
                    true => values.reverse(),
                    false => values,
                };
                scale(a).cmp(&scale(b)).then(values)
            });
        }
    }
    Ok(entries)
}

fn unknown(run: &str) -> String {
    format!("unknown_entry: the workspace has no run `{run}`")
}

/// The entry of a run that has files.
pub(super) fn entry(db: &Connection, run: &str) -> Result<Entry> {
    let found = lookup_optional(db, run, KIND)?.ok_or_else(|| unknown(run))?;
    Ok(serde_json::from_value(found)?)
}

/// The results in these files. Their predictions are read when a question needs them.
pub(super) fn open(root: &Path, members: &Members) -> Result<RunStore> {
    let (root, members) = (root.to_owned(), members.clone());
    let read = move |name: &str| {
        let failed = |why: &dyn std::fmt::Display| io::Error::other(format!("`{name}`: {why}"));
        let hash = members
            .get(name)
            .ok_or_else(|| failed(&"the workspace has no such file of this run"))?;
        read_object(&root, hash).map_err(|error| match root.join("objects").join(hash).exists() {
            true => failed(&error),
            false => failed(
                &"the workspace has this file no more. When its predictions were just removed, \
                  open the results again",
            ),
        })
    };
    Ok(RunStore::open(Arc::new(read))?)
}

/// The results of the runs that `filter` accepts, as they are in the catalogue at `pins`.
pub(super) fn results(root: &Path, pins: &Pins, filter: &Filter) -> Result<Results> {
    // The predictions are read later, when the program can be in another folder.
    let root = &std::path::absolute(super::folder_of(root))?;
    let opened = open_catalog(root, false, pins)?;
    let entries = find(&opened.db, filter)?;
    let store = |entry: Value| -> Result<Arc<RunStore>> {
        let store = match entry["members"].is_null() {
            true => failed(entry)?,
            false => open(root, &serde_json::from_value::<Entry>(entry)?.members)?,
        };
        Ok(Arc::new(store))
    };
    Ok(Results {
        stores: entries.into_iter().map(store).collect::<Result<_>>()?,
        ..Results::default()
    })
}

/// What is known of a run that failed: its error, and the trials of its search.
fn failed(mut entry: Value) -> Result<RunStore> {
    let trials = match entry["trials"].take() {
        Value::Null => Vec::new(),
        trials => serde_json::from_value::<Vec<Trial>>(trials)?,
    };
    let text = |name: &str| entry[name].as_str().map(String::from);
    let searches = (!trials.is_empty()).then(|| Search {
        trials,
        ..Search::default()
    });
    Ok(RunStore {
        run: RunHeader {
            id: text("run_id").unwrap_or_default(),
            name: text("name").unwrap_or_default(),
            dataset: text("dataset").unwrap_or_default(),
            started: text("started"),
            completed: text("completed"),
            ..RunHeader::default()
        },
        searches: searches.into_iter().collect(),
        failures: vec![Failure {
            stage: "recipe".into(),
            message: text("error").unwrap_or_default(),
            ..Failure::default()
        }],
        ..RunStore::default()
    })
}

/// The first line of a column.
fn first(table: &Table, name: &str) -> Value {
    match table.columns.iter().find(|(own, _)| own == name) {
        Some((_, Column::Number(cells))) => json!(cells[0]),
        Some((_, Column::Integer(cells))) => json!(cells[0]),
        Some((_, Column::Bool(cells))) => json!(cells[0]),
        Some((_, Column::Text(cells))) => json!(cells.values.get(cells.codes[0] as usize)),
        None => Value::Null,
    }
}

/// The entry of the run in these objects. Its best model and its scores are those that the
/// question `runs` gives.
fn describe(root: &Path, members: Members) -> Result<Entry> {
    for name in members.keys() {
        let mut parts = Path::new(name).components();
        if !parts.all(|part| matches!(part, Component::Normal(_))) {
            return Err(format!("`{name}` is no name for a file of a run").into());
        }
    }
    let store = Arc::new(open(root, &members)?);
    let question = Question {
        ask: Ask::Runs,
        ..Question::default()
    };
    let only = Results {
        stores: vec![store.clone()],
        ..Results::default()
    };
    let answer = ask(&only, &question)?;
    let cell = |name: &str| first(&answer.tables[0], name);
    let selection = store.selection.as_ref();
    let best = cell("best").as_str().map(|model| Best {
        model: model.into(),
        name: cell("best_name").as_str().unwrap_or_default().into(),
        score: cell("score").as_str().unwrap_or_default().into(),
        value: cell("value").as_f64(),
        test: cell("test").as_f64(),
        objective: selection.and_then(|own| own.objective),
        unit: selection.map(|own| own.unit).unwrap_or_default(),
    });
    let run = &store.run;
    let text = members.get(RUN).ok_or("the run has no `run.json`")?;
    Ok(Entry {
        run_id: run.id.clone(),
        name: run.name.clone(),
        dataset: run.dataset.clone(),
        dataset_id: run.dataset_id.clone(),
        recipe_id: run.recipe_id.clone(),
        task: run.task,
        started: run.started.clone(),
        completed: run.completed.clone(),
        status: match cell("status") == "failed" {
            true => Status::Failed,
            false => Status::Finished,
        },
        project: None,
        best,
        n_models: store.models.len(),
        n_failed: cell("n_failed").as_f64().unwrap_or_default() as usize,
        sha256: digest_of_run(&read_object(root, text)?)?,
        members,
        revised: None,
    })
}

/// The digest of `run.json` without what it knows of the model files: a model that is fitted later
/// belongs to the same run.
fn digest_of_run(text: &[u8]) -> Result<String> {
    let mut run: serde_json::Map<String, Value> = serde_json::from_slice(text)?;
    run.shift_remove("model_files");
    Ok(digest(&serde_json::to_vec(&run)?))
}

/// Refuse an entry that does not say what its files say.
pub(super) fn admit(root: &Path, entry: &Value) -> Result<()> {
    let given: Entry = serde_json::from_value(entry.clone())?;
    let mut read = describe(root, given.members.clone())?;
    // These three are of the workspace, and not of the files.
    read.project.clone_from(&given.project);
    read.revised = given.revised;
    read.sha256.clone_from(&given.sha256);
    check_models(root, &given.members)?;
    match read == given {
        true => Ok(()),
        false => Err(format!("the run `{}` is not the one of its files", given.run_id).into()),
    }
}

/// Each model is a complete `.n4a` file, and the one that the run wrote.
fn check_models(root: &Path, members: &Members) -> Result<()> {
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let run = members.get(RUN).ok_or("the run has no `run.json`")?;
    let run = read_object(root, run)?;
    for (name, hash) in members.iter().filter(|(name, _)| name.ends_with(".n4a")) {
        check_model_file(&run, name, hash)?;
        let path = root.join("objects").join(hash);
        crate::n4a_file::open_n4a_file(&path, budget)
            .map_err(|error| format!("`{name}`: {error}"))?;
    }
    Ok(())
}

/// Keep these files as objects.
pub(super) fn publish_all(root: &Path, files: &[(String, Vec<u8>)]) -> Result<Members> {
    let mut members = Members::new();
    for (name, bytes) in files {
        let hash = digest(bytes);
        publish(root, bytes, &hash)?;
        members.insert(name.clone(), hash);
    }
    Ok(members)
}

/// Refuse results whose predictions cannot be read. Opening them read their other files.
fn check_predictions(store: &RunStore) -> Result<()> {
    for at in 0..store.evaluations.len() {
        if let Err(error @ Missing::Unreadable(_)) = store.block(at) {
            return Err(format!("the run `{}`: {error}", store.run.id).into());
        }
    }
    Ok(())
}

/// Keep the files of the folder of `store`: its results, and the models that it has.
pub(super) fn stage_folder(root: &Path, folder: &Path, store: &RunStore) -> Result<Members> {
    #[derive(Deserialize)]
    struct Written {
        files: BTreeMap<String, String>,
    }
    check_predictions(store)?;
    let written: Written = serde_json::from_slice(&fs::read(folder.join(RUN))?)?;
    let models = store.models.iter().map(|model| model_file(&model.id));
    let models = models.filter(|name| folder.join(name).is_file());
    let names = [RUN.to_owned()]
        .into_iter()
        .chain(written.files.keys().cloned())
        .chain(models);
    let objects = root.join("objects");
    let mut members = Members::new();
    for name in names {
        let source = folder.join(&name);
        regular_file(&source)?;
        let (stage, hash) = stage_file(&source, &objects)?;
        if written.files.get(&name).is_some_and(|known| *known != hash) {
            return Err(format!("`{name}` is not the file that its run wrote").into());
        }
        publish_file(stage, &objects.join(&hash), &hash, true)?;
        members.insert(name, hash);
    }
    check_models(root, &members)?;
    Ok(members)
}

/// Keep the files of a run that just ended.
pub(crate) fn save(root: &Path, files: &[(String, Vec<u8>)]) -> Result<()> {
    let mut opened = open_catalog(root, true, &Pins::default())?;
    let entry = describe(root, publish_all(root, files)?)?;
    let (tx, next) = publication(&mut opened.db, root, None)?;
    put(&tx, next, entry)?;
    tx.commit()?;
    Ok(())
}

/// Add the runs of a folder of [`crate::run_folder`], all of them or none, in `project` when one is
/// named. `record` can refer to these runs: both become visible together.
pub(super) fn add(
    db: &mut Connection,
    root: &Path,
    folder: &Path,
    project: Option<&str>,
    record: Option<records::Record>,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    check_project(project)?;
    let found = crate::run_folder::open(folder)?;
    let several = !folder.join(RUN).is_file();
    let mut entries = Vec::new();
    for store in &found.stores {
        let own = match several {
            true => folder.join(run_name(&store.run.id)),
            false => folder.to_owned(),
        };
        let mut entry = describe(root, stage_folder(root, &own, store)?)?;
        entry.project = project.map(str::to_owned);
        entries.push(entry);
    }
    let record = record.map(|record| record.stage(root)).transpose()?;
    let (tx, first) = publication(db, root, expected)?;
    let (mut next, mut revision) = (first, 0);
    let mut added = Vec::new();
    for entry in entries {
        let (at, entry) = put(&tx, next, entry)?;
        next = next.max(at + 1);
        revision = revision.max(at);
        added.push(json!(entry));
    }
    let mut answer = json!({"runs": added});
    if let Some(record) = record {
        // At the revision of the last new run.
        let (at, entry) = record.insert(&tx, first.max(next - 1))?;
        revision = revision.max(at);
        answer["record"] = entry;
    }
    tx.commit()?;
    Ok((revision, answer))
}

/// Insert a run. The workspace can have it already: it then gets the files that it misses, those
/// of a model that was refitted later or of predictions that were removed, and the project that is
/// named.
fn put(tx: &Transaction<'_>, next: i64, entry: Entry) -> Result<(i64, Entry)> {
    let id = entry.run_id.clone();
    identifier(&id)?;
    let stored = tx
        .query_row(
            "SELECT revision,kind,metadata FROM entries WHERE id=?1",
            [&id],
            |row| {
                let text = |column: usize| row.get::<_, String>(column);
                Ok((row.get::<_, i64>(0)?, text(1)?, text(2)?))
            },
        )
        .optional()?;
    let Some((revision, kind, metadata)) = stored else {
        let revision = super::insert_entry(tx, next, &id, KIND, json!(entry))?;
        return Ok((revision, entry));
    };
    if kind == "removed_run" {
        return Err(format!(
            "identity_conflict: the run `{id}` was removed from this workspace. Run the recipe \
             again under another id"
        )
        .into());
    }
    let same = (kind == KIND).then(|| serde_json::from_str::<Entry>(&metadata));
    let Some(mut stored) = same.transpose()?.filter(|own| own.sha256 == entry.sha256) else {
        return Err(format!(
            "identity_conflict: the workspace has something else under the name `{id}`. Choose \
             another id for this run"
        )
        .into());
    };
    let known = stored.clone();
    stored.members.extend(entry.members);
    stored.project = entry.project.or(stored.project);
    if stored == known {
        return Ok((revision, stored));
    }
    stored.revised = Some(next);
    revise(tx, next, &id, json!(stored))?;
    Ok((next, stored))
}

/// Write a changed entry at a new revision. A reader of an older one is told to open the workspace
/// again, see [`super::select_revision`].
fn revise(tx: &Transaction<'_>, revision: i64, id: &str, mut entry: Value) -> Result<()> {
    entry["revised"] = revision.into();
    tx.execute(
        "UPDATE entries SET revision=?1,metadata=?2 WHERE id=?3",
        params![revision, entry.to_string(), id],
    )?;
    Ok(())
}

/// What a removal of predictions did, and the objects that it may leave without an owner.
pub(super) struct Freed {
    pub revision: i64,
    pub answer: Value,
    pub objects: BTreeSet<String>,
}

/// Remove the predictions and the files of some models of a run. Their lines and their scores stay.
pub(super) fn remove_predictions(
    db: &mut Connection,
    root: &Path,
    run: &str,
    models: &[String],
    dry_run: bool,
    expected: Option<i64>,
) -> Result<Freed> {
    let current = checked_revision(db, expected)?;
    // An entry of a later version can need a file that this one does not know.
    let mut view = list(db)?.complete()?;
    view.runs.retain(|other| other["run_id"] != *run);
    let others = references(&view)?;
    let known = entry(db, run)?;
    let mut store = open(root, &known.members)?;
    let mut places = BTreeSet::new();
    for id in models {
        let place = store.models.iter().position(|model| model.id == *id);
        let place = place.ok_or_else(|| format!("the run `{run}` has no model `{id}`"))?;
        places.insert(place as u32);
    }
    let mut changed = false;
    for one in &mut store.evaluations {
        if places.contains(&one.model) && one.predicted != Kept::Dropped {
            (one.predicted, one.measured) = (Kept::Dropped, None);
            changed = true;
        }
    }
    let mut kept = known.members.clone();
    let files = models.iter().map(|id| model_file(id));
    let files = files.filter(|name| kept.remove(name).is_some()).count();
    if !changed && files == 0 {
        return Ok(Freed {
            revision: current,
            answer: json!({"bytes": 0}),
            objects: BTreeSet::new(),
        });
    }
    let names = places.iter().map(|at| &*store.models[*at as usize].name);
    let names = names.collect::<Vec<_>>().join(", ");
    store.run.notices.push(format!(
        "The predictions and the model files of {names} were removed from the workspace. Their \
         scores are those of the run."
    ));
    let mut written = store.files(&Parts::all())?;
    let models = kept.into_iter().filter(|(name, _)| name.ends_with(".n4a"));
    let mut members: Members = models.collect();
    for (_, text) in written.iter_mut().filter(|(name, _)| name == RUN) {
        let mut run: Value = serde_json::from_slice(text)?;
        run["model_files"] = json!(members);
        *text = serde_json::to_vec_pretty(&run)?;
    }
    for (name, bytes) in &written {
        members.insert(name.clone(), digest(bytes));
    }
    let after = members.values().collect::<BTreeSet<_>>();
    let gone = known.members.values();
    let gone = gone.filter(|hash| !after.contains(hash) && !others.contains(hash.as_str()));
    let gone = gone.cloned().collect::<BTreeSet<_>>();
    let mut bytes = 0;
    for hash in &gone {
        bytes += fs::metadata(root.join("objects").join(hash))?.len();
    }
    let new = written.iter().filter(|(name, _)| {
        let hash = &members[name];
        !known.members.values().any(|own| own == hash) && !others.contains(hash.as_str())
    });
    let new = new.map(|(_, bytes)| bytes.len() as u64).sum::<u64>();
    let answer = json!({"bytes": bytes.saturating_sub(new)});
    if dry_run {
        return Ok(Freed {
            revision: current,
            answer,
            objects: BTreeSet::new(),
        });
    }
    publish_all(root, &written)?;
    let (tx, next) = publication(db, root, expected)?;
    if entry(&tx, run)? != known {
        return Err("revision_conflict".into());
    }
    revise(&tx, next, run, json!(Entry { members, ..known }))?;
    tx.commit()?;
    Ok(Freed {
        revision: next,
        answer,
        objects: gone,
    })
}

fn check_project(project: Option<&str>) -> Result<()> {
    match project {
        Some(name) if name.trim().is_empty() => {
            Err("give the project a name, or null to take the runs out of theirs".into())
        }
        _ => Ok(()),
    }
}

/// Put runs in a project, or take them out of theirs.
pub(super) fn set_project(
    db: &mut Connection,
    root: &Path,
    runs: &[String],
    project: Option<&str>,
    expected: Option<i64>,
) -> Result<i64> {
    check_project(project)?;
    let (tx, mut next) = publication(db, root, expected)?;
    for run in runs {
        let (id, mut entry) = match lookup_optional(&tx, run, KIND)? {
            Some(entry) => (run.clone(), entry),
            None => failed_runs::last(&tx, run)?.ok_or_else(|| unknown(run))?,
        };
        if entry["project"].as_str() != project {
            entry["project"] = json!(project);
            revise(&tx, next, &id, entry)?;
            next += 1;
        }
    }
    let revision = checked_revision(&tx, None)?;
    tx.commit()?;
    Ok(revision)
}

/// The projects by name, with the number of their runs.
pub(super) fn projects(db: &Connection) -> Result<Value> {
    let mut counts = BTreeMap::<String, usize>::new();
    for entry in find(db, &Filter::default())? {
        if let Some(project) = entry["project"].as_str() {
            *counts.entry(project.into()).or_default() += 1;
        }
    }
    let counts = counts.into_iter();
    Ok(counts
        .map(|(name, runs)| json!({"project": name, "n_runs": runs}))
        .collect())
}

/// Give a project another name. The name of another project joins the two.
pub(super) fn rename_project(
    db: &mut Connection,
    root: &Path,
    old: &str,
    new: &str,
    expected: Option<i64>,
) -> Result<i64> {
    let filter = Filter {
        project: Some(OneOrMore::One(old.into())),
        ..Filter::default()
    };
    let runs = find(db, &filter)?;
    let runs = runs.iter().filter_map(|entry| entry["run_id"].as_str());
    let runs = runs.map(String::from).collect::<Vec<_>>();
    if runs.is_empty() {
        return Err(format!("the workspace has no project `{old}`").into());
    }
    set_project(db, root, &runs, Some(new), expected)
}

/// Copy the files of a run to a new folder, that [`crate::run_folder::open`] and `add` read.
pub(super) fn export(root: &Path, entry: &Entry, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    for (name, hash) in &entry.members {
        let target = stage.path().join(name);
        fs::create_dir_all(parent_directory(&target))?;
        copy_verified(&root.join("objects").join(hash), &target, hash, false)?;
    }
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

/// The folder of a run for the functions that read one, made of links to its objects.
pub(super) fn linked(root: &Path, entry: &Entry) -> Result<tempfile::TempDir> {
    // A workspace that nobody can write gets its copy among the files of the system.
    let folder = tempfile::tempdir_in(root).or_else(|_| tempfile::tempdir())?;
    for (name, hash) in &entry.members {
        let (object, file) = (root.join("objects").join(hash), folder.path().join(name));
        fs::create_dir_all(parent_directory(&file))?;
        if fs::hard_link(&object, &file).is_err() {
            fs::copy(&object, &file)?;
        }
    }
    Ok(folder)
}

/// A fitted model of a run: the one with this id, or the one that `best` predicts with.
pub(super) fn model(root: &Path, entry: &Entry, id: Option<&str>) -> Result<OpenModel> {
    Ok(OpenModel::open(linked(root, entry)?.path(), id)?)
}

/// The recipe that a run executed.
pub(super) fn recipe(root: &Path, db: &Connection, run: &str) -> Result<Value> {
    let recipe = open(root, &entry(db, run)?.members)?.run.recipe;
    match recipe {
        Value::Null => Err(format!("missing_recipe: the run `{run}` was saved without one").into()),
        recipe => Ok(recipe),
    }
}
