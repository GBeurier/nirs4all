//! What a `.n4a` holds beside the fitted model: the parts that the user chooses. By default nothing
//! says what the samples of the training are. The results of the run are in `results/`, in the
//! files that DAG-ML writes of every run.
use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dag_ml_core::NodeKind;
use dag_ml_results::files::GIVEN_NUMBERS;
use dag_ml_results::files::{Part, Parts, Predictors, SampleColumns};
use dag_ml_results::store::{Partition, RunStore, Samples};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::conformal_rows::{CALIBRATION_ARTIFACT, CALIBRATION_MEMBER};
use crate::methods::host::HOST_ESTIMATOR_ARTIFACT_KIND;
use crate::methods::METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS;
use crate::n4a::{
    open_owned_n4a_bytes, write_n4a_update, N4aManifest, N4aMember, N4aMemberInput,
    N4aMemoryBudget, N4aStorage, OwnedN4a,
};
use crate::n4a_owner_native::{attachment, ModelFile};
#[cfg(not(target_arch = "wasm32"))]
use crate::n4a_owner_native::{recipe_archive, recipe_record};
use crate::n4a_owner_portable::{read_stored_training, RECIPE_MEMBER};
use crate::pipeline_workflow::fold_answers::{folds_of, KEEP_ALL};
#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_workflow::fold_answers::{keeps_folds, without_folds};
use crate::pipeline_workflow::PARENT;
#[cfg(not(target_arch = "wasm32"))]
use crate::run_folder::{ModelPlace, RUN};

/// The parts that come from the results of the run.
const OF_RESULTS: [&str; 10] = [
    "environment",
    "description",
    "scores",
    "selection",
    "samples",
    "measured",
    "predictions",
    "folds",
    "searches",
    "identity",
];
/// The parts that are files of the user: no run keeps them.
const OF_USER: [&str; 5] = ["data", "explanations", "robustness", "charts", "files"];
/// What a model file always says of its model, when the results of the run are there.
const WITH_MODEL: [&str; 3] = ["recipe", "environment", "description"];

const MODEL: &[&str] = &[
    "model",
    "recipe",
    "environment",
    "description",
    "scores",
    "selection",
    "calibration",
];
/// What the preset `results` adds to those of `model`. `identity` is a digest of the whole dataset:
/// of its names, its spectra and its measured values.
const RESULTS: &[&str] = &["samples", "measured", "predictions", "identity"];
const OTHERS: &[&str] = &[
    "folds",
    "refits",
    "data",
    "searches",
    "explanations",
    "robustness",
    "charts",
    "files",
];

const PARTITIONS: [(&str, Partition); 5] = [
    ("cv", Partition::Cv),
    ("validation", Partition::Validation),
    ("test", Partition::Test),
    ("train", Partition::Train),
    ("new", Partition::New),
];
const PREDICTORS: [&str; 2] = ["refit", "folds"];

/// The name of the part `results` of the archive, and the folder of its members.
const STORE: &str = "results";
/// The member that says what the other ones are.
const LIST: &str = "contents";
const LIST_MEMBER: &str = "contents.json";
const SCHEMA: &str = "nirs4all.model-contents.v1";

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn every_part() -> impl Iterator<Item = &'static str> {
    [MODEL, RESULTS, OTHERS].into_iter().flatten().copied()
}

/// The parts of a `.n4a`: a preset (`"model"`, `"results"`, `"all"`), a list of parts, or an object
/// `{part: options}`, where `true` is the whole part.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Value")]
pub struct Contents(BTreeMap<&'static str, Chosen>);

#[derive(Clone, Debug, PartialEq)]
struct Chosen {
    /// The pieces of the part that the user lists. The whole part without them.
    pieces: Option<Vec<String>>,
    /// The user named this part, so a source that does not have it is refused.
    named: bool,
}

impl Default for Contents {
    fn default() -> Self {
        Self::preset(MODEL, false)
    }
}

impl TryFrom<Value> for Contents {
    type Error = String;

    fn try_from(value: Value) -> Result<Self, String> {
        let mut chosen = Self(BTreeMap::new());
        match &value {
            Value::String(preset) => match preset.as_str() {
                "model" => chosen = Self::default(),
                "results" => {
                    chosen = Self::preset(RESULTS, true);
                    chosen.0.extend(Self::default().0);
                }
                "all" => {
                    chosen = Self::preset(&every_part().collect::<Vec<_>>(), false);
                }
                other => {
                    return Err(format!(
                        "`contents` has no preset `{other}`. Write `model`, `results` or `all`, or a list of parts: {}",
                        every_part().collect::<Vec<_>>().join(", ")
                    ))
                }
            },
            Value::Array(parts) => {
                for part in parts {
                    let part = part.as_str().ok_or("`contents` is a list of names of parts")?;
                    chosen.add(part, &Value::Bool(true))?;
                }
            }
            Value::Object(parts) => {
                for (part, options) in parts {
                    chosen.add(part, options)?;
                }
            }
            _ => {
                return Err(
                    "`contents` is `model`, `results`, `all`, a list of parts, or an object of parts with their options".into(),
                )
            }
        }
        if chosen.has("model") {
            // A model does not predict without its recipe, and the others say what it predicts.
            for part in WITH_MODEL {
                chosen.0.entry(part).or_insert(Chosen {
                    pieces: None,
                    named: false,
                });
            }
        } else if !OF_RESULTS.iter().any(|part| chosen.has(part)) {
            return Err(
                "`contents` needs the part `model`, or a part of the results such as `scores` for a file without a model"
                    .into(),
            );
        } else if chosen.has("calibration") || chosen.has("refits") {
            return Err("`calibration` and `refits` go with a model: add the part `model`".into());
        }
        Ok(chosen)
    }
}

impl Contents {
    fn preset(parts: &[&'static str], named: bool) -> Self {
        let parts = parts.iter().map(|part| {
            let chosen = Chosen {
                pieces: None,
                named,
            };
            (*part, chosen)
        });
        Self(parts.collect())
    }

    fn add(&mut self, part: &str, options: &Value) -> Result<(), String> {
        let known = every_part().find(|known| *known == part).ok_or_else(|| {
            format!(
                "a model file has no part `{part}`. Its parts are {}",
                every_part().collect::<Vec<_>>().join(", ")
            )
        })?;
        let pieces = match options {
            Value::Bool(false) => return Ok(()),
            Value::Bool(true) => None,
            Value::Array(pieces) if known == "samples" || known == "predictions" || OF_USER.contains(&known) => {
                let pieces = pieces.iter().map(|piece| piece.as_str().map(String::from));
                let pieces = pieces.collect::<Option<Vec<_>>>();
                Some(pieces.ok_or_else(|| format!("the options of `{part}` are a list of texts"))?)
            }
            _ => {
                return Err(match known {
                    "samples" => "`samples` is `true`, or a list among `name`, `group`, `repetition` and the metadata columns".into(),
                    "predictions" => predictions_options(),
                    _ if OF_USER.contains(&known) => format!("`{part}` is a list of files, as [\"note.pdf\"]"),
                    _ => format!("the part `{part}` has no options: write `true`"),
                })
            }
        };
        if known == "predictions" {
            let known = |piece: &String| {
                let mut partitions = PARTITIONS.iter().map(|(name, _)| *name);
                partitions.any(|name| name == piece) || PREDICTORS.contains(&piece.as_str())
            };
            if !pieces.iter().flatten().all(known) {
                return Err(predictions_options());
            }
        }
        let chosen = Chosen {
            pieces,
            named: true,
        };
        self.0.insert(known, chosen);
        Ok(())
    }

    fn has(&self, part: &str) -> bool {
        self.0.contains_key(part)
    }

    fn is_named(&self, part: &str) -> bool {
        self.0.get(part).is_some_and(|chosen| chosen.named)
    }

    fn pieces(&self, part: &str) -> Option<&[String]> {
        self.0.get(part)?.pieces.as_deref()
    }

    /// Whether the file names the samples of the training.
    fn names_samples(&self) -> bool {
        let pieces = self.pieces("samples");
        self.has("samples")
            && pieces.is_none_or(|pieces| pieces.iter().any(|piece| piece == "name"))
    }

    /// Whether the fitted models of the folds go in the file, when the run kept them. A file
    /// without a model does not ask for its refit.
    pub(crate) fn has_fold_models(&self) -> bool {
        self.has("folds") || !self.has("model")
    }

    /// Whether the other refitted models of the run go in the file.
    pub(crate) fn has_refits(&self) -> bool {
        self.has("refits")
    }

    /// The files of the user that this choice names, with their part.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn given(&self) -> Result<Vec<Given>, String> {
        let mut given = Vec::new();
        for part in OF_USER {
            for path in self.pieces(part).into_iter().flatten() {
                let bytes = std::fs::read(path)
                    .map_err(|error| format!("`{part}` names the file {path}: {error}"))?;
                let name = Path::new(path).file_name().unwrap_or_default();
                given.push(Given {
                    part: part.into(),
                    name: name.to_string_lossy().into_owned(),
                    bytes,
                });
            }
        }
        Ok(given)
    }

    /// What DAG-ML writes of the run.
    fn of_results(&self) -> Parts {
        let words = self.pieces("predictions");
        let asked = |name: &str| words.is_some_and(|words| words.iter().any(|word| word == name));
        let every = !PARTITIONS.iter().any(|(name, _)| asked(name));
        let partitions = PARTITIONS.iter().filter(|(name, _)| every || asked(name));
        let samples = match (self.has("samples"), self.pieces("samples")) {
            (true, None) => SampleColumns::All,
            (_, pieces) => SampleColumns::Only(pieces.unwrap_or_default().to_vec()),
        };
        Parts {
            samples,
            measured: self.has("measured"),
            predictions: match self.has("predictions") {
                true => partitions.map(|(_, partition)| *partition).collect(),
                false => Vec::new(),
            },
            predictors: match (asked("refit"), asked("folds")) {
                (true, false) => Predictors::Refit,
                (false, true) => Predictors::Folds,
                _ => Predictors::All,
            },
            folds: self.has("folds"),
            searches: self.has("searches"),
            identity: self.has("identity"),
        }
    }
}

fn predictions_options() -> String {
    "`predictions` is `true`, or a list among `cv`, `validation`, `test`, `train` and `new`, with `refit` or `folds` to keep the predictions of the refit or of the folds alone".into()
}

/// A file of the user, for one of the parts [`OF_USER`].
pub struct Given {
    pub part: String,
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Where the parts other than the model come from.
#[derive(Default)]
pub struct Extras<'a> {
    /// The results of the run of the model.
    pub store: Option<&'a RunStore>,
    /// The files of the other refitted models of the run, with their id.
    pub refits: Vec<(String, Vec<u8>)>,
    pub files: Vec<Given>,
}

/// Why a part that the user named is not there, and how to get it.
fn absent(part: &str) -> String {
    match part {
        "model" | "recipe" => "it has results alone. Export it again with the part `model`".into(),
        "calibration" => "this model has no calibration: make one with `calibrate`, which writes a file with both".into(),
        "refits" => "the run refitted no other model: run the recipe with `\"refit\": {\"top_k\": 3}`, and export from its results".into(),
        "data" => "no run keeps its spectra: give the files of the dataset, as {\"data\": [\"spectra.csv\"]}".into(),
        "scores" => "these results hold no score: export the model from the folder of its run".into(),
        "selection" => "these results do not say how the model was chosen: export it from the folder of its run".into(),
        "searches" => "the run searched no parameter, or its results come from a file without them".into(),
        "folds" => "the run has no folds, or its results come from a file without them".into(),
        part if OF_USER.contains(&part) => format!("give the files of the part `{part}`, as {{\"{part}\": [\"file.pdf\"]}}"),
        part => format!("the part `{part}` is in the results of the run, and not in the file of its model: export the model from the folder of the run, or from the result that `run` gave"),
    }
}

/// The names of the samples, of their scans and of the samples that they were made from.
fn names_of(samples: &Samples) -> BTreeSet<&str> {
    let labels = [&samples.sample, &samples.origin].into_iter().flatten();
    let labels = labels.flat_map(|labels| labels.values.iter());
    samples
        .names
        .iter()
        .chain(labels)
        .map(String::as_str)
        .collect()
}

/// Empty the texts that are the name of a sample.
fn hide(value: &mut Value, names: &BTreeSet<&str>) {
    match value {
        Value::String(text) if names.contains(text.as_str()) => *value = Value::Null,
        Value::Array(items) => items.iter_mut().for_each(|item| hide(item, names)),
        Value::Object(fields) => fields.values_mut().for_each(|item| hide(item, names)),
        _ => {}
    }
}

/// Whether Core or Methods gave this name to a fold, and not the user.
fn is_generated(fold: &str) -> bool {
    fold.split('.').all(|part| {
        let number = part.strip_prefix("fold").unwrap_or(part);
        part == "inner" || (!number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
    })
}

/// The reason of a missing score, with the number of each fold in place of its name.
fn with_number_of_fold(reason: &str, folds: &[String]) -> String {
    const BEFORE: &str = "the fold `";
    let mut pieces = reason.split(BEFORE);
    let mut text = pieces.next().unwrap_or_default().to_owned();
    for piece in pieces {
        text.push_str(BEFORE);
        let after = |name: &String| piece.strip_prefix(name.as_str())?.strip_prefix('`');
        let named = (0..)
            .zip(folds)
            .find_map(|(at, name)| Some((at, after(name)?)));
        match named {
            Some((at, rest)) => text.push_str(&format!("fold{at}`{rest}")),
            None => text.push_str(piece),
        }
    }
    text
}

/// The results without the names of the samples in the texts of the recipe: DAG-ML leaves out the
/// samples themselves and the messages. `recipe` names none of them.
fn without_names(mut run: RunStore, recipe: Value) -> RunStore {
    let samples = run.samples.clone();
    let names = names_of(&samples);
    run.run.recipe = recipe;
    run.run.extra.remove(GIVEN_NUMBERS);
    // A fold of the user can have the name of a site or of a sample.
    if !run.folds.iter().all(|fold| is_generated(&fold.name)) {
        let known: Vec<_> = run.folds.iter().map(|fold| fold.name.clone()).collect();
        for (place, fold) in run.folds.iter_mut().enumerate() {
            fold.name = format!("fold{place}");
        }
        for failure in &mut run.failures {
            let place = known
                .iter()
                .position(|name| Some(name) == failure.fold.as_ref());
            failure.fold = place.map(|place| run.folds[place].name.clone());
        }
        for score in &mut run.scores {
            if let Err(reason) = &mut score.value {
                reason.0 = with_number_of_fold(&reason.0, &known);
            }
        }
    }
    for model in &mut run.models {
        let steps = model.steps.iter_mut().map(|step| &mut step.params);
        let own = [
            &mut model.params,
            &mut model.refit_params,
            &mut model.choices,
        ];
        let every = steps.chain(own).flat_map(BTreeMap::values_mut);
        every.for_each(|value| hide(value, &names));
    }
    for fit in &mut run.fits {
        fit.params
            .values_mut()
            .for_each(|value| hide(value, &names));
    }
    run
}

/// Whether the results do not have a part: the run made none, or their files left it out.
fn lacks(run: &RunStore, part: &str) -> bool {
    match part {
        "scores" => run.scores.is_empty(),
        "selection" => run.selection.is_none(),
        "samples" => run.left_out(Part::Samples),
        "measured" => run.left_out(Part::Measured),
        "predictions" => run.left_out(Part::Predictions),
        "folds" => run.folds.is_empty() || run.left_out(Part::Folds),
        "searches" => run.searches.is_empty() || run.left_out(Part::Searches),
        "identity" => run.run.dataset_id.is_empty(),
        _ => false,
    }
}

/// The files of the part `results`.
fn results_files(
    run: &RunStore,
    contents: &Contents,
    recipe: Value,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut parts = OF_RESULTS.iter();
    if let Some(part) = parts.find(|part| contents.is_named(part) && lacks(run, part)) {
        return Err(absent(part));
    }
    // The numbers are shared with the results of the caller.
    let mut run = run.clone();
    if !contents.has("scores") {
        run.scores.clear();
    }
    if !contents.has("selection") {
        run.selection = None;
    }
    if !contents.has("identity") {
        run.run.extra.remove(PARENT);
    }
    if !contents.names_samples() {
        run = without_names(run, recipe);
    } else if !contents.has("recipe") {
        run.run.recipe = Value::Null;
    }
    let files = run.files(&contents.of_results())?.into_iter();
    Ok(files
        .map(|(name, bytes)| (format!("{STORE}/{name}"), bytes))
        .collect())
}

/// The file of a model with the parts of `contents`. `model` is its file as a run writes it, or one
/// that holds parts already, and `id` its name in the results.
pub fn archive(
    model: &OwnedN4a,
    id: &str,
    contents: &Contents,
    extras: &Extras,
) -> Result<OwnedN4a, String> {
    let budget = model.memory_budget();
    let mut manifest = model.manifest().clone();
    let holds = |part: &str| manifest.artifacts.iter().any(|own| own.id == part);
    let mut given = BTreeMap::<&str, Vec<(String, &[u8])>>::new();
    for file in extras.files.iter().filter(|file| contents.has(&file.part)) {
        let files = given.entry(file.part.as_str()).or_default();
        files.push((format!("{}/{}", file.part, file.name), &file.bytes[..]));
    }
    if contents.has("refits") {
        for (id, bytes) in &extras.refits {
            let files = given.entry("refits").or_default();
            files.push((format!("refits/{id}.n4a"), &bytes[..]));
        }
    }
    // What the source holds already stays as it is, unless the caller gives something else.
    let kept = ["refits"].into_iter().chain(OF_USER);
    let kept = kept.filter(|part| contents.has(part) && !given.contains_key(part) && holds(part));
    let kept = kept.collect::<BTreeSet<_>>();
    for part in ["refits"].into_iter().chain(OF_USER) {
        if contents.is_named(part) && !given.contains_key(part) && !kept.contains(part) {
            return Err(absent(part));
        }
    }
    let calibrated = contents.has("calibration") && holds(CALIBRATION_ARTIFACT);
    if contents.is_named("calibration") && !calibrated {
        return Err(absent("calibration"));
    }

    let recipe = match contents.has("recipe") {
        true => model.member(RECIPE_MEMBER),
        false => None,
    };
    let recipe = recipe.map(|member| serde_json::from_slice(member.bytes));
    let recipe = recipe.transpose().map_err(text)?.unwrap_or_default();
    let results = match extras.store {
        Some(run) => Some(results_files(run, contents, recipe)?),
        None => match OF_RESULTS.iter().find(|part| contents.is_named(part)) {
            Some(part) => return Err(absent(part)),
            None => None,
        },
    };

    let ours = |id: &str| [STORE, LIST, "refits"].contains(&id) || OF_USER.contains(&id);
    let with_model = contents.has("model");
    manifest.artifacts.retain(|own| match own.id.as_str() {
        CALIBRATION_ARTIFACT => calibrated,
        id if ours(id) => kept.contains(id),
        _ => with_model,
    });
    if !with_model {
        manifest.container_id = format!("results:{id}");
        manifest.links.clear();
        manifest.entrypoints.clear();
    }
    let paths = manifest
        .artifacts
        .iter()
        .flat_map(|own| match &own.storage {
            N4aStorage::Embedded { member_paths, .. } => &member_paths[..],
            N4aStorage::Reference { .. } => &[],
        });
    let paths = paths.cloned().collect::<BTreeSet<_>>();
    manifest
        .members
        .retain(|member| paths.contains(&member.path));

    let mut inputs = Vec::new();
    if let Some(files) = &results {
        let files = files.iter();
        let files = files.map(|(path, bytes)| (path.clone(), &bytes[..]));
        add(&mut manifest, &mut inputs, STORE, files.collect());
    }
    for (part, files) in given {
        add(&mut manifest, &mut inputs, part, files);
    }
    let list = json!({"model": id, "parts": held(contents, extras.store, &manifest)});
    let list = serde_json::to_vec_pretty(&list).map_err(text)?;
    add(
        &mut manifest,
        &mut inputs,
        LIST,
        vec![(LIST_MEMBER.to_owned(), &list[..])],
    );
    let inputs = inputs.iter();
    let inputs = inputs.map(|(path, bytes)| N4aMemberInput { path, bytes });
    let made = write_n4a_update(model, manifest, inputs.collect(), budget);
    let (_, bytes) = made.map_err(text)?;
    open_owned_n4a_bytes(bytes.into(), budget).map_err(text)
}

/// Declare the members of a part.
fn add<'a>(
    manifest: &mut N4aManifest,
    inputs: &mut Vec<(String, &'a [u8])>,
    part: &str,
    files: Vec<(String, &'a [u8])>,
) {
    let digests = files
        .iter()
        .map(|(_, bytes)| crate::archive_codec::sha256(bytes));
    let digest = crate::archive_codec::sha256(digests.collect::<String>().as_bytes());
    let paths = files.iter().map(|(path, _)| path.clone());
    let artifact = attachment(part, SCHEMA, paths.collect(), &digest);
    manifest.artifacts.push(artifact);
    manifest
        .members
        .extend(files.iter().map(|(path, bytes)| N4aMember {
            path: path.clone(),
            byte_length: bytes.len() as u64,
            sha256: String::new(),
        }));
    inputs.extend(files);
}

/// What the new file holds of each part: `true`, or the pieces.
fn held(contents: &Contents, run: Option<&RunStore>, manifest: &N4aManifest) -> Map<String, Value> {
    let parts = contents.0.iter().filter_map(|(part, chosen)| {
        let pieces = match *part {
            // The file itself says whether it has one, see [`parts`].
            "calibration" => return None,
            "model" | "recipe" => None,
            part if OF_RESULTS.contains(&part) => {
                run.filter(|run| !lacks(run, part))?;
                chosen.pieces.clone()
            }
            part => {
                let paths = manifest.members.iter();
                let names = paths.filter_map(|member| {
                    let name = member.path.strip_prefix(part)?.strip_prefix('/')?;
                    Some(name.to_owned())
                });
                let names = names.collect::<Vec<_>>();
                if names.is_empty() {
                    return None;
                }
                Some(names)
            }
        };
        Some((
            (*part).to_owned(),
            pieces.map_or(json!(true), |pieces| json!(pieces)),
        ))
    });
    parts.collect()
}

fn list_of(file: &OwnedN4a) -> Result<Option<Value>, String> {
    let member = file.member(LIST_MEMBER);
    let list = member.map(|member| serde_json::from_slice(member.bytes));
    list.transpose().map_err(text)
}

/// The parts that a file holds: `true` for a whole part, or its pieces.
pub fn parts(file: &OwnedN4a) -> Result<Map<String, Value>, String> {
    let mut list = list_of(file)?.unwrap_or_default();
    let mut parts = match list["parts"].take() {
        Value::Object(parts) => parts,
        // The file of a run, or a model of one fit.
        _ if ModelFile::of(file.manifest()).is_some() => {
            let own = ["model", "recipe"].into_iter();
            own.map(|part| (part.to_owned(), json!(true))).collect()
        }
        _ => Map::new(),
    };
    if file.member(CALIBRATION_MEMBER).is_some() {
        parts.insert("calibration".into(), json!(true));
    }
    Ok(parts)
}

/// Refuse a question that needs a part that the file does not hold.
pub fn need(file: &OwnedN4a, part: &str) -> Result<(), String> {
    match parts(file)?.contains_key(part) {
        true => Ok(()),
        false => Err(format!(
            "this file does not hold the part `{part}`: {}",
            absent(part)
        )),
    }
}

/// The id of the model of the file in the results of its run.
pub(crate) fn model_id(file: &OwnedN4a) -> Result<Option<String>, String> {
    let list = list_of(file)?.unwrap_or_default();
    Ok(list["model"].as_str().map(String::from))
}

/// The results in a file. Their predictions are read when a question needs them.
pub fn results(file: &Arc<OwnedN4a>) -> Result<Option<RunStore>, String> {
    let member = |name: &str| format!("{STORE}/{name}");
    if file.member(&member("run.json")).is_none() {
        return Ok(None);
    }
    let file = file.clone();
    let read = move |name: &str| {
        let found = file.member(&member(name));
        let found = found.map(|found| found.bytes.to_vec());
        found.ok_or_else(|| std::io::ErrorKind::NotFound.into())
    };
    Ok(Some(RunStore::open(Arc::new(read))?))
}

/// The file of another refitted model of the run, in the part `refits`.
pub(crate) fn refit<'a>(file: &'a OwnedN4a, id: &str) -> Option<&'a [u8]> {
    Some(file.member(&format!("refits/{id}.n4a"))?.bytes)
}

/// Whether the file has the fitted model of each fold.
fn has_fold_models(file: &OwnedN4a) -> Result<bool, String> {
    if ModelFile::of(file.manifest()) != Some(ModelFile::Run) {
        return Ok(false);
    }
    let stored = read_stored_training(file, file.memory_budget()).map_err(text)?;
    let package = stored.fit.scored().map_err(text)?;
    Ok(!folds_of(package)?.is_empty())
}

/// The steps whose fitted state is made of training rows, and the models of another library.
fn made_of_rows(model: &OwnedN4a) -> Result<[BTreeSet<String>; 2], String> {
    let (mut rows, mut hosted) = (BTreeSet::new(), BTreeSet::new());
    if ModelFile::of(model.manifest()).is_none() {
        return Ok([rows, hosted]);
    }
    let stored = read_stored_training(model, model.memory_budget()).map_err(text)?;
    for (record, state) in stored.fit.states() {
        let mut nodes = stored.fit.plan().graph_plan.graph.nodes.iter();
        let Some(node) = nodes.find(|node| node.id == record.node_id) else {
            continue;
        };
        let operator = node.operator.as_ref().and_then(Value::as_str);
        let name = operator.unwrap_or(node.id.as_str()).to_owned();
        let flags = node.params.get("unsafe_flags").and_then(Value::as_array);
        let mut flags = flags.into_iter().flatten();
        let consent = flags.any(|flag| flag == METHODS_ESTIMATOR_ALLOW_TRAINING_ROWS);
        if consent && crate::methods::contains_training_rows(state) {
            rows.insert(name);
        } else if record.artifact.kind == HOST_ESTIMATOR_ARTIFACT_KIND
            && node.kind == NodeKind::Model
        {
            hosted.insert(name);
        }
    }
    Ok([rows, hosted])
}

/// The metadata columns whose values name the branches of a recipe.
fn columns_of_branches(recipe: &Value, found: &mut BTreeSet<String>) {
    match recipe {
        Value::Array(steps) => steps
            .iter()
            .for_each(|step| columns_of_branches(step, found)),
        Value::Object(fields) => {
            let column = fields.get("by_metadata").and_then(Value::as_str);
            found.extend(column.map(String::from));
            fields
                .values()
                .for_each(|value| columns_of_branches(value, found));
        }
        _ => {}
    }
}

/// What the user has to know before the file leaves: the steps whose fitted state is made of
/// training rows, and the values of the metadata that name a branch. The model does not predict
/// without them, so they stay.
pub(crate) fn warnings(model: &OwnedN4a) -> Result<Vec<String>, String> {
    let [mut rows, mut hosted] = made_of_rows(model)?;
    for member in &model.manifest().members {
        let refit = member.path.starts_with("refits/");
        if let Some(refit) = model.member(&member.path).filter(|_| refit) {
            let bytes = refit.bytes.to_vec().into();
            let refit = open_owned_n4a_bytes(bytes, model.memory_budget()).map_err(text)?;
            let [own_rows, own_hosted] = made_of_rows(&refit)?;
            rows.extend(own_rows);
            hosted.extend(own_hosted);
        }
    }
    let list = |names: BTreeSet<String>| names.into_iter().collect::<Vec<_>>().join("`, `");
    let mut warnings = Vec::new();
    if !rows.is_empty() {
        warnings.push(format!("the fitted state of `{}` is made of training rows, so this file holds the spectra of these samples. To give a model without them, train another one, such as a PLS or a ridge", list(rows)));
    }
    if !hosted.is_empty() {
        warnings.push(format!("`{}` comes from a library outside nirs4all, which writes its fitted object as it wants: a nearest neighbour, a kernel machine or a Gaussian process holds training rows", list(hosted)));
    }
    let recipe = model.member(RECIPE_MEMBER);
    let recipe = recipe.map(|recipe| serde_json::from_slice::<Value>(recipe.bytes));
    let mut columns = BTreeSet::new();
    if let Some(recipe) = recipe.transpose().map_err(text)? {
        columns_of_branches(&recipe, &mut columns);
    }
    if !columns.is_empty() {
        warnings.push(format!("the model has a branch for each value of the metadata `{}`, and each new row finds its branch by this value: this file holds these values", list(columns)));
    }
    Ok(warnings)
}

/// `files` with those of the user that `origin` holds, except for the parts that `files` has.
pub(crate) fn with_given(origin: &OwnedN4a, mut files: Vec<Given>) -> Vec<Given> {
    let new = OF_USER.into_iter();
    let new = new.filter(|part| files.iter().all(|file| file.part != *part));
    for part in new.collect::<Vec<_>>() {
        for member in &origin.manifest().members {
            let name = member.path.strip_prefix(part);
            let name = name.and_then(|name| name.strip_prefix('/'));
            if let Some((name, member)) = name.zip(origin.member(&member.path)) {
                files.push(Given {
                    part: part.into(),
                    name: name.into(),
                    bytes: member.bytes.to_vec(),
                });
            }
        }
    }
    files
}

/// What a caller of an export is told.
pub(crate) fn receipt(file: &OwnedN4a) -> Result<Value, String> {
    let parts = parts(file)?;
    let mut warnings = warnings(file)?;
    if parts.contains_key("folds") && !has_fold_models(file)? {
        warnings.push(format!("the part `folds` says which samples each fold learns and predicts. This run did not keep the fitted models of its folds: write {KEEP_ALL}"));
    }
    Ok(json!({"model": model_id(file)?, "parts": parts, "warnings": warnings}))
}

/// A model in a file, without the models of its folds. `node` is a base of its stack: the file of
/// this base alone.
#[cfg(not(target_arch = "wasm32"))]
fn open_source(
    path: &Path,
    node: Option<&str>,
    budget: N4aMemoryBudget,
) -> Result<Arc<OwnedN4a>, String> {
    let file = crate::n4a_file::open_n4a_file(path, budget);
    let file = file.and_then(|file| file.into_owned(budget));
    let file = file.map_err(|error| error.for_file(path.display()).to_string())?;
    if node.is_none() && !has_fold_models(&file)? {
        return Ok(Arc::new(file));
    }
    let mut model = recipe_record(&file).map_err(text)?;
    if let Some(node) = node {
        model = model.with_output(&dag_ml_core::NodeId::new(node).map_err(text)?)?;
    }
    if keeps_folds(&model) {
        model = without_folds(&model)?;
    }
    Ok(Arc::new(recipe_archive(&model, budget).map_err(text)?))
}

/// The folder of the run of a file in `<run>/models`, with the id of its model.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_above(path: &Path) -> Option<(&Path, String)> {
    let run = path.parent().filter(|folder| folder.ends_with("models"))?;
    let run = run.parent().filter(|folder| folder.join(RUN).is_file())?;
    Some((run, path.file_stem()?.to_string_lossy().into_owned()))
}

/// The file of a model and the results of its run, when the file holds them or stands beside them.
/// The place is a file or a folder of results.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn open_place(
    place: ModelPlace,
    budget: N4aMemoryBudget,
) -> Result<(Arc<OwnedN4a>, Option<RunStore>), String> {
    let (path, node) = match place.path.is_dir() {
        true => crate::run_folder::model(place.path, place.id)?,
        false if place.id.is_some() => {
            let text = "give the id of a model with a folder of results, and a file without an id";
            return Err(text.into());
        }
        false => (place.path.to_owned(), None),
    };
    let file = open_source(&path, None, budget)?;
    let run = match results(&file)? {
        Some(run) => Some(run),
        None => run_above(&path)
            .map(|(run, _)| RunStore::open_folder(run))
            .transpose()?,
    };
    match node {
        Some(node) => Ok((open_source(&path, Some(&node), budget)?, run)),
        None => Ok((file, run)),
    }
}

/// Write the `.n4a` of a model with the parts of `contents`. `model` is what
/// [`crate::run_folder::model`] gives: the file of a model, whose run is the folder above, and the
/// node of a base when the file is the one of its stack.
#[cfg(not(target_arch = "wasm32"))]
pub fn export(
    model: &(PathBuf, Option<String>),
    contents: &Contents,
    target: &Path,
) -> Result<Value, String> {
    let (path, node) = model;
    let model = crate::open_model::OpenModel::open(path, None)?;
    let model = match node {
        Some(node) => model.base(node)?,
        None => model,
    };
    model.export(target, contents)
}

/// A page gives the bytes of a model, and not its place.
#[cfg(target_arch = "wasm32")]
pub(crate) fn open_place(
    _: crate::run_folder::ModelPlace,
    _: N4aMemoryBudget,
) -> Result<(Arc<OwnedN4a>, Option<RunStore>), String> {
    Err("a page cannot open a path: give the model itself".into())
}

#[cfg(test)]
#[path = "model_contents_tests.rs"]
mod tests;
