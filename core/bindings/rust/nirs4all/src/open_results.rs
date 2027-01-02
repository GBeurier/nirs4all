//! What a language holds after a run, or after it opened a folder, a file or a workspace: results to
//! ask, and the fitted models behind them.
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dag_ml_results::store::{FitState, ModelRole, RunStore};
use dag_ml_results::table::Answer;
use serde_json::Value;

use crate::ask::{ask, Question, Results};
use crate::conformal_rows::PredictionCalibration;
use crate::given_results;
use crate::model_contents;
use crate::n4a::{open_owned_n4a_bytes, N4aMemoryBudget, OwnedN4a};
#[cfg(not(target_arch = "wasm32"))]
use crate::native_workspace::Pins;
use crate::open_model::OpenModel;
use crate::pipeline_workflow::dsl_pipeline::KEEP_MODELS;
use crate::run_folder::{Call, Folder};
use crate::run_output::{another_program, effective, node_inside, RunOutput};
use crate::trained::Fitted;

/// Where the fitted models of results are.
#[derive(Clone)]
enum Models {
    /// In memory, after a run.
    Run(Arc<RunOutput>),
    /// Beside the results of a call of `run`, which are the second part.
    Folder(Folder, Vec<Arc<RunStore>>),
    /// A model file, with its name for a message.
    File(Arc<OwnedN4a>, String),
    /// The file of a model of another program.
    External(Arc<Vec<u8>>),
    /// A workspace, in the state that the results were read from.
    #[cfg(not(target_arch = "wasm32"))]
    Workspace(PathBuf, Pins),
}

/// Results with their fitted models.
#[derive(Clone, Default)]
pub struct OpenResults {
    results: Results,
    models: Vec<Models>,
}

fn has_refit(run: &RunStore, model: u32) -> bool {
    let mut fits = run.fits.iter();
    fits.any(|fit| fit.model == model && fit.fold.is_none() && fit.state == FitState::Completed)
}

/// Whether the run kept the fitted models of the folds of this model.
fn has_fold_models(run: &RunStore, model: u32) -> bool {
    let chosen = run.selection.iter().any(|own| {
        own.effective == Some(model) || own.refits.iter().any(|refit| refit.model == model)
    });
    chosen && run.run.extra.contains_key(KEEP_MODELS)
}

impl OpenResults {
    pub fn of_run(output: RunOutput) -> Self {
        let results = output.results();
        let models = vec![Models::Run(Arc::new(output))];
        Self { results, models }
    }

    /// The rows after the steps of each recipe without a model, in the order of the runs.
    pub fn rows(&self) -> Vec<&Value> {
        let outputs = self.models.iter().filter_map(|models| match models {
            Models::Run(output) => Some(&output.runs),
            _ => None,
        });
        let rows = outputs.flatten().filter_map(|run| run.rows.as_ref());
        rows.collect()
    }

    /// What [`Self::save`] wrote, or a model file with the results that it holds.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            return Self::of_folder(Folder::Path(path.to_owned()));
        }
        let name = path.display().to_string();
        let bytes = std::fs::read(path).map_err(|error| format!("{name}: {error}"))?;
        match Folder::of_zip(&bytes, &name)? {
            Some(folder) => Self::of_folder(folder),
            None => Self::of_file(bytes, &name),
        }
    }

    pub fn of_folder(folder: Folder) -> Result<Self, String> {
        let results = folder.results()?;
        let models = vec![Models::Folder(folder, results.stores.clone())];
        Ok(Self { results, models })
    }

    /// The bytes of a model file, with the results that it holds. `name` is for a message.
    pub fn of_file(bytes: Vec<u8>, name: &str) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        if crate::n4a_owner_native::is_external_model(&bytes) {
            return Ok(Self {
                results: Results::default(),
                models: vec![Models::External(Arc::new(bytes))],
            });
        }
        let file = open_owned_n4a_bytes(bytes.into(), N4aMemoryBudget::host_allocator());
        let file = Arc::new(file.map_err(|error| error.for_file(name).to_string())?);
        let store = model_contents::results(&file)?;
        Ok(Self {
            results: Results {
                stores: store.into_iter().map(Arc::new).collect(),
                ..Results::default()
            },
            models: vec![Models::File(file, name.to_owned())],
        })
    }

    /// The runs of a workspace that `filter` accepts, for the readers of `pins`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn of_workspace(root: &Path, pins: &Pins, filter: &Value) -> Result<Self, String> {
        use crate::native_workspace::{results, Filter};
        let root = std::path::absolute(root).map_err(|error| error.to_string())?;
        let filter = match filter {
            Value::Null => Filter::default(),
            filter => serde::Deserialize::deserialize(filter)
                .map_err(|error: serde_json::Error| error.to_string())?,
        };
        let results = results(&root, pins, &filter);
        // A workspace can have more runs when a model is opened.
        let pins = Pins {
            expected_revision: None,
            ..pins.clone()
        };
        Ok(Self {
            results: results.map_err(|error| error.to_string())?,
            models: vec![Models::Workspace(root, pins)],
        })
    }

    /// The predictions that a workspace keeps under `name`, for the readers of `pins`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn of_saved_predictions(
        root: &Path,
        pins: &Pins,
        name: &str,
    ) -> Result<Self, String> {
        let results = crate::native_workspace::load_predictions(root, pins, name);
        Ok(Self {
            results: results.map_err(|error| error.to_string())?,
            models: Vec::new(),
        })
    }

    /// Results put together, each run once. They have no choice of their own: a question ranks
    /// them.
    pub fn join(parts: &[&Self]) -> Self {
        let mut joined = Self::default();
        let mut new = Vec::new();
        for part in parts {
            let stores = &mut joined.results.stores;
            let before = stores.len();
            for store in &part.results.stores {
                match stores.iter_mut().find(|own| same_run(own, store)) {
                    // A model file can hold a part of its run.
                    Some(own) if parts_left_out(store) < parts_left_out(own) => {
                        *own = store.clone();
                    }
                    Some(_) => {}
                    None => stores.push(store.clone()),
                }
            }
            if stores.len() > before {
                new.push(&part.results);
            }
            joined.models.extend(part.models.iter().cloned());
            for warning in &part.results.warnings {
                if !joined.results.warnings.contains(warning) {
                    joined.results.warnings.push(warning.clone());
                }
            }
        }
        joined.results.call = joined_call(new.into_iter());
        joined
    }

    /// Predictions that no run made, see [`crate::given_results`].
    pub fn of_predictions(store: RunStore) -> Self {
        Self {
            results: Results {
                stores: vec![Arc::new(store)],
                ..Results::default()
            },
            models: Vec::new(),
        }
    }

    /// These results with the predictions of another program beside their models.
    pub fn add(&self, given: &Self, said: &given_results::Said) -> Result<Self, String> {
        let [store] = &given.results.stores[..] else {
            return Err("add the predictions of one model at a time".into());
        };
        let made = given_results::beside(&self.results.stores, store, said)?;
        let mut all = self.clone();
        all.results.stores.push(Arc::new(made));
        Ok(all)
    }

    /// The only store of predictions, for what changes them.
    fn predictions(&self) -> Result<&RunStore, String> {
        match &self.results.stores[..] {
            [only] => Ok(only),
            _ => Err("this needs the predictions of one model".into()),
        }
    }

    /// The same predictions with the values that were measured after them.
    pub fn with_measured(&self, given: &Answer) -> Result<Self, String> {
        given_results::with_measured(self.predictions()?, given).map(Self::of_predictions)
    }

    /// The same predictions with the intervals of `calibration`, or its sets of classes.
    pub fn calibrated(&self, calibration: &PredictionCalibration) -> Result<Self, String> {
        given_results::calibrated(self.predictions()?, calibration).map(Self::of_predictions)
    }

    pub fn results(&self) -> &Results {
        &self.results
    }

    pub fn ask(&self, question: &Question) -> Result<Answer, String> {
        ask(&self.results, question)
    }

    /// The fitted model with this id, or the one that `best` predicts with.
    pub fn model(&self, id: Option<&str>) -> Result<OpenModel, String> {
        let model = self.find(id)?;
        let id = match (id, &self.models[..]) {
            (Some(id), _) => Some(id.to_owned()),
            // A file says which model it holds, and that one can be another than the best.
            (None, [Models::File(file, _)]) => model_contents::model_id(file)?,
            (None, _) => effective(&self.results).ok(),
        };
        Ok(match id {
            Some(id) => model.with_results(id, self.clone()),
            None => model,
        })
    }

    /// The results of the run that has the model `id`.
    pub(crate) fn run_of(&self, id: &str) -> Option<Arc<RunStore>> {
        let mut runs = self.results.stores.iter();
        let run = runs.find(|run| run.models.iter().any(|model| model.id == id));
        run.cloned()
    }

    /// The files of the other models that the run of `id` refitted, with the models of their folds
    /// or without them.
    pub(crate) fn other_refits(
        &self,
        id: &str,
        folds: bool,
    ) -> Result<Vec<(String, Vec<u8>)>, String> {
        let run = self.run_of(id);
        let Some((run, own)) = run.as_ref().and_then(|run| {
            let own = run.models.iter().find(|model| model.id == id)?;
            Some((run, own))
        }) else {
            return Ok(Vec::new());
        };
        let chosen = run.selection.iter().flat_map(|selection| &selection.refits);
        let mut files = Vec::new();
        let predicts = |model| has_refit(&run, model) || folds && has_fold_models(&run, model);
        for refit in chosen.filter(|refit| predicts(refit.model)) {
            let model = &run.models[refit.model as usize];
            // The models of the groups of one refit share a file.
            let same_file = model.group.is_some() && model.variant == own.variant;
            if model.id == id || same_file {
                continue;
            }
            match self.find(Some(&model.id)) {
                Ok(other) => {
                    let file = other.file_with(folds)?;
                    files.push((model.id.clone(), file.archive_bytes().to_vec()));
                }
                // A file does not always hold the other models of its run.
                Err(error) if error.starts_with("no model") => {}
                Err(error) => return Err(error),
            }
        }
        Ok(files)
    }

    fn find(&self, id: Option<&str>) -> Result<OpenModel, String> {
        let given = id
            .and_then(|id| self.run_of(id))
            .filter(|run| run.is_given());
        if let Some(run) = given {
            return Err(another_program(&run.run.name));
        }
        if let [only] = &self.models[..] {
            return only.model(id, &self.results);
        }
        let best;
        let id = match id {
            Some(id) => id,
            None => {
                best = effective(&self.results)?;
                &best
            }
        };
        let mut why = format!("no model of these results has the id `{id}`");
        for models in &self.models {
            match models.model(Some(id), &self.results) {
                Ok(model) => return Ok(model),
                // The place that knows the model says why it has no file.
                Err(error) if !error.starts_with("no model") => why = error,
                Err(_) => {}
            }
        }
        Err(why)
    }

    /// Whether these results are `stores` and nothing else: no run nor prediction was added.
    fn are(&self, stores: &[Arc<RunStore>]) -> bool {
        let own = &self.results.stores;
        let mut pairs = own.iter().zip(stores);
        own.len() == stores.len() && pairs.all(|(own, store)| Arc::ptr_eq(own, store))
    }

    /// The files of these results and of their models, for a page.
    pub fn files(&self) -> Result<Vec<(String, Vec<u8>)>, String> {
        match &self.models[..] {
            [Models::Run(output)] if self.are(&output.stores) => {
                crate::run_folder::files_of(output)
            }
            [Models::Folder(Folder::Files(files), stores)] if self.are(stores) => {
                let files = files.iter();
                Ok(files
                    .map(|(name, bytes)| (name.clone(), bytes.clone()))
                    .collect())
            }
            _ if self.results.stores.is_empty() => Err("there are no results to save".into()),
            _ => {
                let runs = self.results.stores.iter();
                let runs = runs.map(|run| Ok((run.clone(), self.refits_of(run)?)));
                let runs = runs.collect::<Result<_, String>>()?;
                let mut call = Call::default();
                call.selection.clone_from(&self.results.call);
                for models in &self.models {
                    match models {
                        Models::Run(output) => call.add(Call::of(output)),
                        Models::Folder(folder, _) => call.add(folder.call()?),
                        _ => {}
                    }
                }
                crate::run_folder::files_of_runs(runs, call)
            }
        }
    }

    /// The files of the models of a run that predict new rows, by their ids.
    fn refits_of(&self, run: &RunStore) -> Result<Vec<(String, Vec<u8>)>, String> {
        let fitted = |(at, model): &(u32, &dag_ml_results::store::Model)| {
            model.role == ModelRole::Candidate && (has_refit(run, *at) || has_fold_models(run, *at))
        };
        let mut files = Vec::new();
        for (_, model) in (0..).zip(&run.models).filter(fitted) {
            match self.find(Some(&model.id)) {
                Ok(own) => files.push((model.id.clone(), own.file()?.archive_bytes().to_vec())),
                // The predictions of a model do not hold it.
                Err(error) if error.starts_with("no model") => {}
                Err(error) => return Err(error),
            }
        }
        Ok(files)
    }

    /// Write these results and their models in a new folder, or in one file when `target` ends
    /// with `.zip`. With `.html` it is a page to read: the report and its charts.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self, target: &Path) -> Result<(), String> {
        use crate::publication::publish_model;
        let suffix = target.extension().and_then(|suffix| suffix.to_str());
        match suffix.map(str::to_ascii_lowercase).as_deref() {
            Some("zip") => {
                let bytes = crate::run_folder::zipped(&self.files()?)?;
                return publish_model(&bytes, target);
            }
            Some("html") => {
                let page = serde_json::json!({"ask": {
                    "what": "save", "content": {"what": "report"}, "format": "html"
                }});
                let page = serde_json::from_value(page).map_err(|error| error.to_string())?;
                let page = self.ask(&page)?;
                return publish_model(&page.files[0].1, target);
            }
            _ => {}
        }
        match &self.models[..] {
            [Models::Folder(Folder::Path(folder), stores)] if self.are(stores) => {
                crate::run_folder::copy(folder, target)
            }
            _ => crate::run_folder::write(target, &self.files()?),
        }
    }
}

/// Whether these are one run, read twice. Two runs can have one id: their dates, their models and
/// their scores then differ, or the numbers of predictions that no run made.
fn same_run(one: &Arc<RunStore>, other: &Arc<RunStore>) -> bool {
    if Arc::ptr_eq(one, other) {
        return true;
    }
    let header = |store: &RunStore| {
        let run = &store.run;
        let dates = (run.started.clone(), run.completed.clone());
        let models = store.models.iter();
        let models = models.map(|model| (model.id.clone(), model.recipe_id.clone()));
        (dates, run.recipe_id.clone(), models.collect::<Vec<_>>())
    };
    // A model file can hold no score.
    let scores = |store: &RunStore| {
        let scores = store.scores.iter();
        let scores = scores.map(|score| {
            let value = score.value.as_ref().ok().map(|value| value.to_bits());
            (score.key, score.metric.clone(), value, score.count)
        });
        Some(scores.collect::<Vec<_>>()).filter(|scores| !scores.is_empty())
    };
    let differ = || {
        scores(one)
            .zip(scores(other))
            .is_some_and(|(one, two)| one != two)
    };
    one.run.id == other.run.id
        && header(one) == header(other)
        && !differ()
        && (!one.is_given() || same_predictions(one, other))
}

fn same_predictions(one: &RunStore, other: &RunStore) -> bool {
    one.evaluations.len() == other.evaluations.len()
        && (0..one.evaluations.len()).all(|at| match (one.block(at), other.block(at)) {
            (Ok(one), Ok(other)) => one.values == other.values,
            (one, other) => one.is_err() && other.is_err(),
        })
}

/// The number of parts that the files of a run do not hold.
fn parts_left_out(store: &RunStore) -> usize {
    use dag_ml_results::files::Part::*;
    let parts = [
        Samples,
        Measured,
        Predictions,
        Folds,
        Searches,
        Identity,
        Messages,
    ];
    parts.iter().filter(|part| store.left_out(**part)).count()
}

/// The choice of the only call among `parts`: the predictions of other programs have none.
pub(crate) fn joined_call<'a>(
    parts: impl Iterator<Item = &'a Results>,
) -> Option<crate::ask::CallSelection> {
    let of_runs = |part: &&Results| !part.stores.iter().all(|run| run.is_given());
    let mut calls = parts.filter(of_runs);
    let only = calls.next()?;
    calls.next().is_none().then(|| only.call.clone())?
}

impl Models {
    /// `results` has the runs of these models.
    fn model(&self, id: Option<&str>, results: &Results) -> Result<OpenModel, String> {
        match self {
            Self::Run(output) => {
                let model = output.model(id)?;
                if let Some(Fitted::File(file)) = &model.fitted {
                    return OpenModel::of_bytes(file.to_vec(), None, "the model of this run");
                }
                Ok(OpenModel::of_run(model))
            }
            Self::Folder(folder, _) => {
                let (name, node) = folder.model(id)?;
                OpenModel::of_bytes(folder.read(&name)?, node.as_deref(), &name)
            }
            Self::File(file, name) => {
                let own = model_contents::model_id(file)?;
                let Some(id) = id.filter(|id| own.as_deref() != Some(*id)) else {
                    return OpenModel::of_file(file.clone(), None, name);
                };
                if let Some(other) = model_contents::refit(file, id) {
                    return OpenModel::of_bytes(other.to_vec(), None, id);
                }
                // A base of a stack has the file of the stack.
                let base = results.stores.iter().find_map(|run| {
                    let find = |id: &str| run.models.iter().find(|model| model.id == id);
                    let (whole, base) = (find(own.as_deref()?)?, find(id)?);
                    let inside = base.role == ModelRole::Input && base.variant == whole.variant;
                    inside.then(|| node_inside(run, whole, base))
                });
                let base = base.ok_or_else(|| {
                    format!(
                        "no model with the id `{id}` is in {name}, which holds `{}`",
                        own.as_deref().unwrap_or("one model")
                    )
                })?;
                OpenModel::of_file(file.clone(), base.as_deref(), name)
            }
            Self::External(bytes) => OpenModel::of_bytes(bytes.to_vec(), None, "this file"),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Workspace(root, pins) => {
                let id = id.map_or_else(|| effective(results), |id| Ok(id.to_owned()))?;
                let mut runs = results.stores.iter();
                let run = runs.find(|run| run.models.iter().any(|model| model.id == id));
                let run =
                    run.ok_or_else(|| format!("no model of this workspace has the id `{id}`"))?;
                crate::native_workspace::model(root, pins, &run.run.id, Some(&id))
                    .map_err(|error| error.to_string())
            }
        }
    }
}

#[cfg(test)]
#[path = "open_results_tests.rs"]
mod tests;
