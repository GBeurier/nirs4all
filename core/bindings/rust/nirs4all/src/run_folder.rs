//! The folder of the runs of one call: for each run its results, as DAG-ML writes them, and one
//! `.n4a` file for each refitted model. A workspace keeps the same files.
use std::collections::BTreeMap;
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dag_ml_results::files::Parts;
use dag_ml_results::store::{ModelRole, RunStore};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ask::{CallSelection, Results};
use crate::run_output::{alone, effective, node_inside, not_refitted, records, refits, RunOutput};

/// Where a fitted model is: a `.n4a` file, or a folder of results with the id of its model.
#[derive(Clone, Copy, Debug)]
pub struct ModelPlace<'a> {
    pub path: &'a Path,
    pub id: Option<&'a str>,
}

/// Names and bytes.
type Files = Vec<(String, Vec<u8>)>;

/// What a call says of its runs.
pub(crate) const CALL: &str = "call.json";
/// What DAG-ML writes of each run.
pub(crate) const RUN: &str = "run.json";

#[derive(Debug, Default, Deserialize, Serialize)]
pub(crate) struct Call {
    /// The folders of the runs, in the order of the call.
    pub runs: Vec<String>,
    /// The recipes that failed.
    #[serde(default)]
    pub failed: Vec<Value>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<CallSelection>,
}

impl Call {
    /// What a call of `run` says of its runs, without their folders.
    pub fn of(output: &RunOutput) -> Self {
        let answer = &output.record;
        let mut call = Self {
            selection: output.results().call,
            ..Self::default()
        };
        if let Some(failed) = answer["failed"].as_array() {
            call.failed.clone_from(failed);
            let warnings = answer["warnings"].as_array().into_iter().flatten();
            let warnings = warnings.filter_map(|text| Some(text.as_str()?.to_owned()));
            call.warnings = warnings.collect();
        }
        call
    }

    /// The failures and the warnings of another call too.
    pub fn add(&mut self, other: Self) {
        for failed in other.failed {
            if !self.failed.contains(&failed) {
                self.failed.push(failed);
            }
        }
        for warning in other.warnings {
            if !self.warnings.contains(&warning) {
                self.warnings.push(warning);
            }
        }
    }
}

/// The name of the file of a model in the folder of its run.
pub(crate) fn model_file(id: &str) -> String {
    format!("models/{id}.n4a")
}

/// The files of one run.
pub(crate) fn files(record: &Value, store: &RunStore) -> Result<Files, String> {
    let mut files = store.files(&Parts::all())?;
    for (refit, model) in refits(record, store) {
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        let archive = crate::n4a_owner_native::recipe_archive(&alone(refit), budget);
        let archive = archive.map_err(|error| error.to_string())?;
        files.push((model_file(&model.id), archive.archive_bytes().to_vec()));
    }
    Ok(files)
}

/// The folder of a run in that of its call. An id can have characters that no file name takes.
pub(crate) fn run_name(id: &str) -> String {
    let allowed = |c: char| c.is_alphanumeric() || ".-_".contains(c);
    id.chars()
        .map(|c| if allowed(c) { c } else { '-' })
        .collect()
}

/// Write a new folder. It appears complete or not at all, and takes the place of an older folder
/// of results, never of something else.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write(target: &Path, files: &[(String, Vec<u8>)]) -> Result<(), String> {
    let text = |error: std::io::Error| format!("{}: {error}", target.display());
    let parent = target.parent().filter(|path| !path.as_os_str().is_empty());
    let parent = parent.unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(text)?;
    let older = [RUN, CALL].iter().any(|name| target.join(name).is_file());
    if fs::symlink_metadata(target).is_ok() && !older {
        return Err(format!("{} exists and holds no results", target.display()));
    }
    let new = || {
        tempfile::Builder::new()
            .prefix(".nirs4all-")
            .tempdir_in(parent)
    };
    let stage = new().map_err(text)?;
    for (name, bytes) in files {
        let file = stage.path().join(name);
        fs::create_dir_all(file.parent().unwrap_or(parent)).map_err(text)?;
        fs::write(file, bytes).map_err(text)?;
    }
    if !older {
        return crate::publish_directory_noreplace(stage.path(), target);
    }
    let aside = new().map_err(text)?;
    let kept = aside.path().join("older");
    fs::rename(target, &kept).map_err(text)?;
    crate::publish_directory_noreplace(stage.path(), target).inspect_err(|_| {
        // The older folder comes back.
        let _ = fs::rename(&kept, target);
    })
}

/// The files of a call of `run`: its results and its models.
pub fn files_of(output: &RunOutput) -> Result<Files, String> {
    let answer = &output.record;
    if let [only] = output.stores.as_slice() {
        return files(records(answer)[0], only);
    }
    let mut call = Call::of(output);
    let mut all = Vec::new();
    for (record, store) in records(answer).into_iter().zip(&output.stores) {
        let name = run_name(&store.run.id);
        let own = files(record, store)?.into_iter();
        all.extend(own.map(|(file, bytes)| (format!("{name}/{file}"), bytes)));
        call.runs.push(name);
    }
    let text = serde_json::to_vec_pretty(&call).map_err(|error| error.to_string())?;
    all.push((CALL.into(), text));
    Ok(all)
}

/// The files of runs that were put together: each run with its model files, by the id of the model.
pub(crate) fn files_of_runs(
    runs: Vec<(Arc<RunStore>, Files)>,
    mut call: Call,
) -> Result<Files, String> {
    let single = runs.len() == 1;
    let mut all = Vec::new();
    for (store, models) in runs {
        // Predictions of one name on the same samples have one id.
        let id = run_name(&store.run.id);
        let names = std::iter::once(id.clone()).chain((2..).map(|at| format!("{id}-{at}")));
        let mut names = names.skip_while(|name| call.runs.contains(name));
        let name = names.next().expect("a number that no folder has");
        let folder = match single {
            true => String::new(),
            false => format!("{name}/"),
        };
        let models = models
            .into_iter()
            .map(|(id, bytes)| (model_file(&id), bytes));
        let own = store.files(&Parts::all())?.into_iter().chain(models);
        all.extend(own.map(|(file, bytes)| (format!("{folder}{file}"), bytes)));
        call.runs.push(name);
    }
    if !single {
        let text = serde_json::to_vec_pretty(&call).map_err(|error| error.to_string())?;
        all.push((CALL.into(), text));
    }
    Ok(all)
}

/// Write the results and the models of a call of `run`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save(output: &RunOutput, target: &Path) -> Result<(), String> {
    write(target, &files_of(output)?)
}

/// The files of results in one ZIP file. Their tables and models are compressed already.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn zipped(files: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored);
    let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in files {
        let large = bytes.len() as u64 >= zip::ZIP64_BYTES_THR;
        archive
            .start_file(name, options.large_file(large))
            .map_err(|error| error.to_string())?;
        archive.write_all(bytes).map_err(|error| error.to_string())?;
    }
    let file = archive.finish().map_err(|error| error.to_string())?;
    Ok(file.into_inner())
}

/// Where the files of [`files_of`] are: in a folder, or in memory for a page.
#[derive(Clone)]
pub enum Folder {
    Path(PathBuf),
    Files(Arc<BTreeMap<String, Vec<u8>>>),
}

impl Folder {
    /// The files of [`zipped`]. Another kind of file gives nothing.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn of_zip(bytes: &[u8], name: &str) -> Result<Option<Self>, String> {
        let text = |error: &dyn std::fmt::Display| format!("{name}: {error}");
        let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(bytes)) else {
            return Ok(None);
        };
        if ![RUN, CALL].iter().any(|name| archive.index_for_name(name).is_some()) {
            return Ok(None);
        }
        let mut files = BTreeMap::new();
        for place in 0..archive.len() {
            let mut member = archive.by_index(place).map_err(|error| text(&error))?;
            let mut bytes = Vec::new();
            member.read_to_end(&mut bytes).map_err(|error| text(&error))?;
            // A name that leaves the folder would be written elsewhere by the next save.
            let inside = member.enclosed_name();
            let inside = inside.as_ref().and_then(|path| path.to_str());
            let inside = inside.ok_or_else(|| text(&"a name in this file is not valid"))?;
            files.insert(inside.replace('\\', "/"), bytes);
        }
        Ok(Some(Self::Files(Arc::new(files))))
    }

    fn has(&self, name: &str) -> bool {
        match self {
            Self::Path(path) => path.join(name).is_file(),
            Self::Files(files) => files.contains_key(name),
        }
    }

    /// The bytes of one file.
    pub(crate) fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Self::Path(path) => {
                let path = path.join(name);
                fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
            }
            Self::Files(files) => {
                let found = files.get(name).cloned();
                found.ok_or_else(|| format!("the files of these results have no {name}"))
            }
        }
    }

    /// The results of the run in `folder`, which is empty or ends with `/`.
    fn store(&self, folder: &str) -> Result<Arc<RunStore>, String> {
        let store = match self {
            Self::Path(path) => RunStore::open_folder(path.join(folder)),
            Self::Files(files) => {
                let (files, folder) = (files.clone(), folder.to_owned());
                RunStore::open(Arc::new(move |name: &str| {
                    let found = files.get(&format!("{folder}{name}")).cloned();
                    found.ok_or_else(|| std::io::ErrorKind::NotFound.into())
                }))
            }
        };
        Ok(Arc::new(store?))
    }

    /// What the call of these runs says, with the folder of each run: empty for a single run.
    pub(crate) fn call(&self) -> Result<Call, String> {
        if self.has(RUN) {
            return Ok(Call {
                runs: vec![String::new()],
                ..Call::default()
            });
        }
        if !self.has(CALL) {
            return Err(match self {
                Self::Path(path) => format!(
                    "{} is not a folder of results: it has no {RUN}",
                    path.display()
                ),
                Self::Files(_) => format!("these files are not results: they have no {RUN}"),
            });
        }
        let mut call: Call = serde_json::from_slice(&self.read(CALL)?)
            .map_err(|error| format!("{CALL}: {error}"))?;
        for name in &mut call.runs {
            *name = format!("{}/", run_name(name));
        }
        Ok(call)
    }

    /// The results: those of one run or of one call. Their predictions are read when a question
    /// needs them.
    pub fn results(&self) -> Result<Results, String> {
        let call = self.call()?;
        let stores = call.runs.iter().map(|folder| self.store(folder));
        Ok(Results {
            stores: stores.collect::<Result<_, _>>()?,
            call: call.selection,
        })
    }

    /// The `.n4a` file that predicts for a model. Without an id, that of the model that `best`
    /// predicts with. The file of a stack also answers for its base models: the second name is then
    /// the node of the base.
    pub fn model(&self, id: Option<&str>) -> Result<(String, Option<String>), String> {
        let results = self.results()?;
        let id = match id {
            Some(id) => id.to_owned(),
            None => effective(&results)?,
        };
        for (store, folder) in results.stores.iter().zip(self.call()?.runs) {
            let Some(model) = store.models.iter().find(|model| model.id == id) else {
                continue;
            };
            let file = |id: &str| {
                Some(format!("{folder}{}", model_file(id))).filter(|name| self.has(name))
            };
            if let Some(own) = file(&id) {
                return Ok((own, None));
            }
            // A base of a stack has the file of the stack.
            let whole = store
                .models
                .iter()
                .filter(|one| one.variant == model.variant);
            let mut whole = whole.filter(|_| model.role == ModelRole::Input);
            if let Some((whole, own)) = whole.find_map(|one| Some((one, file(&one.id)?))) {
                return Ok((own, node_inside(store, whole, model)));
            }
            return Err(not_refitted(&model.name));
        }
        Err(format!("no model of these results has the id `{id}`"))
    }
}

/// The results in the folder `path`.
pub fn open(path: &Path) -> Result<Results, String> {
    Folder::Path(path.to_owned()).results()
}

/// Save a folder of results at another place, under the rules of [`write`].
#[cfg(not(target_arch = "wasm32"))]
pub fn copy(from: &Path, target: &Path) -> Result<(), String> {
    open(from)?;
    let mut files = Vec::new();
    let mut folders = vec![from.to_owned()];
    while let Some(folder) = folders.pop() {
        let text = |error: std::io::Error| format!("{}: {error}", folder.display());
        for entry in fs::read_dir(&folder).map_err(text)? {
            let path = entry.map_err(text)?.path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let name = path.strip_prefix(from).expect("a file of this folder");
            let name = name.to_string_lossy().replace('\\', "/");
            files.push((name, fs::read(&path).map_err(text)?));
        }
    }
    write(target, &files)
}

/// The path of the file of [`Folder::model`], and the node of the base of a stack.
pub fn model(path: &Path, id: Option<&str>) -> Result<(PathBuf, Option<String>), String> {
    let (name, node) = Folder::Path(path.to_owned()).model(id)?;
    Ok((path.join(name), node))
}
