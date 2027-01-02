//! The searches of a DSL recipe, `tuning` and `finetune_params`. DAG-ML runs the
//! trials. This module gives it the Methods optimiser, or the one of a host, and the
//! controllers.
use super::*;
use crate::methods::controllers::optimizer::{create_options, create_space};
use crate::methods::host::{self, HostAction, HostCall, HostRows, HostTask};
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::hpo::{
    HpoDirection, HpoMetric, HpoOptimizerConfig, HpoParameter, HpoPruner, HpoSearchSpace,
};
use dag_ml_core::{
    DagMlError, DslTrainingRecipe, DslTuningDomain, DslTuningEngine, DslTuningOptions,
    DslTuningRangeKind, ExecutionPlan, HostHpoCheckpoint, HostHpoProgress, HostHpoProposalSource,
    HostHpoSearchStatus, KeptTrials, MetricObjective, NodeId, RuntimeControllerRegistry, ScopeHost,
    SearchCheckpoint, StructureSearch, StructureSearchOutcome, TrialNames, STRUCTURE_PARAMETER,
};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// Startup trials of the samplers and the pruners, as in the Python SDK.
const STARTUP_TRIALS: i32 = 10;
/// The language of the only host with Optuna, and the operator of its studies.
const OPTUNA: (&str, &str) = ("python", "optuna");

/// A searched parameter: its name in the step, and the operator that has it.
#[derive(Clone)]
struct Searched {
    name: String,
    method: N4mManifestMethod,
}

/// A pipeline that the proposals change.
struct Candidate {
    /// The name of the structure. None when the search has no choice of structure.
    structure: Option<String>,
    /// The searched parameters that its steps have, by path.
    parameters: BTreeMap<String, Searched>,
}

/// What both optimisers need.
struct Study {
    tuning: DslTuningOptions,
    candidates: Vec<Candidate>,
    objective: MetricObjective,
    folds: usize,
}

type Proposal = BTreeMap<String, Value>;

fn owner(error: impl std::fmt::Display) -> DagMlError {
    DagMlError::RuntimeValidation(format!("Methods optimiser: {error}"))
}

/// What receives the finished trials of a search after each new one: their file, when the run
/// has one, and the caller that follows the run.
struct Progress<'a> {
    file: Option<CheckpointFile<'a>>,
    /// The number of trials that the caller knows.
    told: usize,
    names: TrialNames,
}

impl HostHpoProgress for Progress<'_> {
    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        _: HostHpoSearchStatus,
    ) -> dag_ml_core::Result<bool> {
        if let Some(file) = &self.file {
            file.write(checkpoint)?;
        }
        // A page has no workspace.
        #[cfg(not(target_arch = "wasm32"))]
        crate::run_workspace::keep_trials(&checkpoint.trials, &self.names);
        let known = std::mem::replace(&mut self.told, checkpoint.trials.len());
        match known == self.told || crate::run_watch::tell_trials(checkpoint) {
            true => Ok(true),
            false => Err(DagMlError::RunStopped(format!(
                "the search is cancelled between trials, after {} of them",
                self.told
            ))),
        }
    }
}

/// The file of the trials of a search, and whether a run continues the trials in it.
pub(crate) struct KeptStudy {
    file: PathBuf,
    resume: bool,
}

impl KeptStudy {
    /// The file of the trials of `tuning`. A search that does not resume starts a new one.
    pub(super) fn trials_file(&self) -> Result<PathBuf, String> {
        let file = &self.file;
        if !self.resume && file.exists() {
            std::fs::remove_file(file).map_err(|error| format!("{}: {error}", file.display()))?;
        }
        Ok(file.clone())
    }

    /// Whether the folder has the file of a `tuning` or of a scope of this study.
    fn exists(&self) -> std::io::Result<bool> {
        let stem = self.file.file_stem().unwrap_or_default().to_string_lossy();
        for entry in std::fs::read_dir(self.file.parent().unwrap_or(Path::new(".")))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            let own = name.strip_prefix(&*stem);
            let own = own.and_then(|own| own.strip_prefix('.')?.strip_suffix("json"));
            let own = own.map(|own| own.split_terminator('.').collect::<Vec<_>>());
            // The scope, then the twelve digits of its name. See `of_scope`.
            if own.is_some_and(|own| {
                matches!(own[..], []) || matches!(own[..], [_, hash] if hash.len() == 12)
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `finetune_params` makes several searches, and each has its own file beside this one.
    fn of_scope(&self, scope: &str) -> dag_ml_core::Result<PathBuf> {
        let pair = crate::run_options::pair();
        let hash = dag_ml_core::stable_json_fingerprint(&(scope, pair))?;
        let fold = scope.split_whitespace().next().unwrap_or_default();
        let fold = fold.replace(|c: char| !c.is_ascii_alphanumeric(), "-");
        let name = self.file.file_stem().unwrap_or_default().to_string_lossy();
        let name = format!("{name}.{fold}.{}.json", &hash[..12]);
        Ok(self.file.with_file_name(name))
    }

    /// Read `search_checkpoint`: the path of a file, which a run that finds it continues, or
    /// `{"storage", "study_name", "resume"}`. `storage` is a folder with the files of each study.
    /// The trials of a named study are never replaced, and the text says that a study to
    /// continue is not there.
    pub(super) fn open(asked: &Value) -> Result<(Self, Option<String>), String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Study {
            storage: String,
            study_name: Option<String>,
            #[serde(default)]
            resume: bool,
        }
        if let Some(path) = asked.as_str() {
            let (file, resume) = (path.into(), true);
            return Ok((Self { file, resume }, None));
        }
        let study = Study::deserialize(asked).map_err(|e| format!("search_checkpoint: {e}"))?;
        let folder = match study.storage.split_once("://") {
            None => study.storage,
            Some(("file", path)) => decoded(path)?,
            Some((scheme, _)) => {
                return Err(format!(
                    "the trials of a search are kept in a folder, and `{scheme}:` is not one: \
                     write the path of a folder in `storage`"
                ))
            }
        };
        let named = study.study_name.is_some();
        let name = study.study_name.unwrap_or_else(|| "study".into());
        if name.is_empty() || name.contains(['/', '\\']) {
            return Err(format!(
                "`study_name` is the name of a file, and `{name}` is not one"
            ));
        }
        let failed = |error: std::io::Error| format!("`storage` {folder}: {error}");
        std::fs::create_dir_all(&folder).map_err(failed)?;
        // Each recipe on each dataset of a call with several has its own trials.
        let several = crate::run_options::has_several_pairs();
        let stem = match crate::run_options::pair().filter(|_| several) {
            Some(pair) => {
                let hash =
                    dag_ml_core::stable_json_fingerprint(&pair).map_err(|e| e.to_string())?;
                format!("{name}.{}", &hash[..12])
            }
            None => name.clone(),
        };
        let kept = Self {
            file: Path::new(&folder).join(format!("{stem}.json")),
            resume: study.resume,
        };
        let told = match named && study.resume != kept.exists().map_err(failed)? {
            false => None,
            true if study.resume => Some(format!(
                "no study `{name}` in {folder}: a new search starts"
            )),
            true => {
                return Err(format!(
                    "the study `{name}` exists in {folder}: write `resume: true` to continue it, \
                     or another `study_name`"
                ))
            }
        };
        Ok((kept, told))
    }
}

/// The keeper of the trials of one search of `finetune_params`.
struct ScopeFile(PathBuf);

impl HostHpoProgress for ScopeFile {
    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        _: HostHpoSearchStatus,
    ) -> dag_ml_core::Result<bool> {
        CheckpointFile(&self.0).write(checkpoint)?;
        Ok(true)
    }
}

/// The path of a `file:` address, which writes some bytes as `%20`.
fn decoded(path: &str) -> Result<String, String> {
    let mut bytes = Vec::new();
    let mut rest = path.as_bytes();
    while let Some((first, others)) = rest.split_first() {
        let code = others.get(..2).filter(|_| *first == b'%');
        let code = code.and_then(|code| std::str::from_utf8(code).ok());
        let code = code.and_then(|code| u8::from_str_radix(code, 16).ok());
        bytes.push(code.unwrap_or(*first));
        rest = &others[if code.is_some() { 2 } else { 0 }..];
    }
    // In file:///D:/trials the first slash belongs to the URI, not the Windows drive.
    if cfg!(windows)
        && matches!(bytes.as_slice(), [b'/', drive, b':', b'/' | b'\\', ..] if drive.is_ascii_alphabetic())
    {
        bytes.remove(0);
    }
    String::from_utf8(bytes).map_err(|_| format!("`{path}` is not the path of a folder"))
}

/// The finished trials of a search on disk, written again after each trial.
struct CheckpointFile<'a>(&'a Path);

impl CheckpointFile<'_> {
    fn error(&self, error: impl std::fmt::Display) -> DagMlError {
        DagMlError::RuntimeValidation(format!("search checkpoint {}: {error}", self.0.display()))
    }

    fn read(&self) -> dag_ml_core::Result<Option<HostHpoCheckpoint>> {
        match std::fs::read(self.0) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| self.error(error)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(self.error(error)),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn write(&self, _: &HostHpoCheckpoint) -> dag_ml_core::Result<()> {
        Err(self.error("a page has no file"))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn write(&self, checkpoint: &HostHpoCheckpoint) -> dag_ml_core::Result<()> {
        // A stop during the write leaves the file of the trial before.
        let parent = self
            .0
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let parent = parent.unwrap_or_else(|| Path::new("."));
        let write = || {
            let file = tempfile::NamedTempFile::new_in(parent)?;
            serde_json::to_writer(&file, checkpoint)?;
            file.persist(self.0)?;
            Ok::<_, std::io::Error>(())
        };
        write().map_err(|error| self.error(error))
    }
}

/// Search the structures of `request` and return the request of the winner.
pub(super) fn search(
    request: &TrainingRequest,
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
    checkpoint: Option<&Path>,
) -> Result<StructureSearchOutcome, String> {
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let run = || {
        let search = StructureSearch::new(request, recipe)?;
        let mut controllers = RuntimeControllerRegistry::new();
        crate::methods::host_metric::register(&mut controllers)?;
        let store = crate::methods::register_host_feature_store(
            &mut controllers,
            runtime,
            operand_bindings(request, provider),
            None,
            None,
            Some(&search.plan().graph_plan.graph),
        )?;
        store.bind_rows(&provider.run_relations())?;
        let mut optimizer = |search: &StructureSearch<'_>| {
            let candidates = search.structures().iter().map(|one| {
                let bindings = one.parameter_bindings.iter().map(|(path, binding)| {
                    let mut nodes = one.graph.nodes.iter();
                    let node = nodes.find(|node| node.id == binding.node_id);
                    let searched = Searched {
                        name: binding.param_path.clone(),
                        method: method(manifest, node.map(|node| &node.params))?,
                    };
                    Ok((path.clone(), searched))
                });
                Ok(Candidate {
                    structure: Some(one.recipe_id.to_string()),
                    parameters: bindings.collect::<dag_ml_core::Result<_>>()?,
                })
            });
            let candidates = candidates.collect::<dag_ml_core::Result<_>>()?;
            proposals(
                candidates,
                search.tuning(),
                search.direction(),
                search.plan(),
            )
        };
        let file = checkpoint.map(CheckpointFile);
        let finished = file.as_ref().map(CheckpointFile::read).transpose()?;
        let finished = finished.flatten();
        let told = finished.as_ref().map_or(0, |found| found.trials.len());
        let names = search.trial_names();
        let mut progress = Progress { file, told, names };
        let checkpoint = SearchCheckpoint {
            finished,
            progress: &mut progress,
        };
        let mut outcome = search.run(&mut optimizer, &controllers, provider, Some(checkpoint))?;
        // The points of a grid come from the recipe, where `8` can stand for `8.0`.
        for node in &mut outcome.request.graph.nodes {
            if let Ok(method) = method(manifest, Some(&node.params)) {
                node.params = method.typed_params(&node.params);
            }
        }
        outcome.request.request_fingerprint = outcome.request.compute_fingerprint()?;
        Ok(outcome)
    };
    run().map_err(|e: DagMlError| e.to_string())
}

/// The searches of `finetune_params`: one new optimiser for each, on the folds of its plan.
pub(crate) struct ScopeSearches {
    known: OnceLock<N4mManifest>,
    study: Option<Arc<KeptStudy>>,
}

impl ScopeSearches {
    /// `study` keeps the trials.
    pub(crate) fn new(study: Option<Arc<KeptStudy>>) -> Self {
        Self {
            known: OnceLock::new(),
            study,
        }
    }
}

impl ScopeHost for ScopeSearches {
    fn optimizer(
        &self,
        search: &DslTuningOptions,
        plan: &ExecutionPlan,
        node: &NodeId,
    ) -> dag_ml_core::Result<Box<dyn HostHpoProposalSource>> {
        if self.known.get().is_none() {
            let json = n4m::roles::manifest_json().map_err(owner)?;
            let _ = self.known.set(N4mManifest::from_json(&json)?);
        }
        let manifest = self.known.get().expect("read above");
        let model = plan.node_plans.get(node).map(|node| &node.params);
        let method = method(manifest, model)?;
        let paths = search.space.keys();
        let parameters = paths.filter_map(|path| {
            let searched = Searched {
                name: path.strip_prefix("model.")?.into(),
                method: method.clone(),
            };
            Some((path.clone(), searched))
        });
        let candidate = Candidate {
            structure: None,
            parameters: parameters.collect(),
        };
        let objective = search.direction.ok_or_else(|| owner("no direction"))?;
        proposals(vec![candidate], search, objective, plan)
    }

    fn trials(&self, scope: &str) -> dag_ml_core::Result<Option<KeptTrials>> {
        let Some(study) = &self.study else {
            return Ok(None);
        };
        let file = study.of_scope(scope)?;
        let finished = study.resume.then(|| CheckpointFile(&file).read());
        Ok(Some(KeptTrials {
            finished: finished.transpose()?.flatten(),
            progress: Box::new(ScopeFile(file)),
        }))
    }
}

/// The operator with these parameters, of Methods or of a host of the session.
fn method(
    manifest: &N4mManifest,
    params: Option<&BTreeMap<String, Value>>,
) -> dag_ml_core::Result<N4mManifestMethod> {
    let id = params.and_then(|params| params.get("method_id")?.as_str());
    let id = id.ok_or_else(|| owner("a searched step has no operator"))?;
    if let Some(method) = manifest.methods.iter().find(|one| one.method_id == id) {
        return Ok(method.clone());
    }
    let hosted = host::host_session().map(|session| host::host_method(&session, id));
    let hosted = hosted.transpose().map_err(owner)?.flatten();
    hosted.ok_or_else(|| owner(format!("no library has the operator `{id}`")))
}

fn proposals(
    candidates: Vec<Candidate>,
    tuning: &DslTuningOptions,
    objective: MetricObjective,
    plan: &ExecutionPlan,
) -> dag_ml_core::Result<Box<dyn HostHpoProposalSource>> {
    let study = Study {
        tuning: tuning.clone(),
        candidates,
        objective,
        folds: plan.fold_set.as_ref().map_or(0, |set| set.folds.len()),
    };
    Ok(match tuning.engine {
        DslTuningEngine::N4m => Box::new(Native::new(study)?),
        DslTuningEngine::Optuna => Box::new(Hosted::new(study)?),
    })
}

impl Study {
    fn phase_seed(&self, phase: u32) -> u64 {
        self.tuning.seed().wrapping_add(phase.into())
    }

    /// The names of the structures, in their order. Empty without a choice.
    fn structures(&self) -> impl Iterator<Item = &String> {
        let names = self.candidates.iter();
        names.filter_map(|one| one.structure.as_ref())
    }

    /// The proposal of a trial. `drawn` gives, by path, the place of a choice, a number
    /// or a list, and nothing for a parameter whose condition is not met.
    fn proposal(
        &self,
        structure: usize,
        drawn: impl Fn(&str) -> dag_ml_core::Result<Option<Value>>,
    ) -> dag_ml_core::Result<Proposal> {
        let one = &self.candidates[structure];
        let mut proposal = Proposal::new();
        if let Some(name) = &one.structure {
            proposal.insert(STRUCTURE_PARAMETER.into(), json!(name));
        }
        for (path, searched) in &one.parameters {
            let Some(drawn) = drawn(path)? else {
                continue;
            };
            let value = match self.tuning.space[path].choices() {
                None => drawn,
                Some(choices) => drawn
                    .as_u64()
                    .and_then(|index| choices.get(index as usize))
                    .ok_or_else(|| owner(format!("`{path}` has no choice {drawn}")))?
                    .clone(),
            };
            // `8` and `8.0` are two signed values: write the type of the operator.
            let typed = BTreeMap::from([(searched.name.clone(), value)]);
            let typed = searched.method.typed_params(&typed);
            proposal.extend(typed.into_values().map(|value| (path.clone(), value)));
        }
        Ok(proposal)
    }

    /// The parameters of the first trial, with the place of each choice.
    fn forced(&self) -> impl Iterator<Item = (&String, Value)> {
        self.tuning.force_params.iter().map(|(path, value)| {
            let choices = self.tuning.space[path].choices();
            let index = choices.and_then(|_| self.tuning.space[path].position(value));
            (path, index.map_or_else(|| value.clone(), Value::from))
        })
    }
}

/// The numbers of a trial and its score. A pruned or failed trial has no score.
type Ended = (Vec<(String, f64)>, Option<f64>);

/// The optimiser of Methods.
struct Native {
    study: Study,
    space: HpoSearchSpace,
    optimizer: n4m::Optimizer,
    phase: Option<u32>,
    /// The number that the optimiser gave to the trial.
    trial: i64,
    /// The pruner ended this trial.
    stopped: bool,
    /// Each trial that ended, for the optimiser of the next phase.
    ended: Vec<Ended>,
}

impl Native {
    fn new(study: Study) -> dag_ml_core::Result<Self> {
        let mut space = study.tuning.search_space()?;
        let ids = study.structures().cloned();
        let ids = ids
            .map(dag_ml_core::hpo::HpoCategory::String)
            .collect::<Vec<_>>();
        if !ids.is_empty() {
            // The structure is the last parameter: the order is part of the draw.
            space.parameters.push(HpoParameter::Categorical {
                name: STRUCTURE_PARAMETER.into(),
                values: ids,
            });
        }
        let phase = (!study.tuning.phases.is_empty()).then_some(0);
        let optimizer = Self::optimizer(&study, &space, phase)?;
        let forced = study.forced().map(|(path, value)| match &value {
            Value::Array(values) => {
                let values = values.iter().enumerate();
                let numbers = values.map(|(index, value)| (format!("{path}#{index}"), value));
                numbers
                    .map(|(name, value)| Some((name, value.as_f64()?)))
                    .collect::<Option<Vec<_>>>()
            }
            value => value.as_f64().map(|value| vec![(path.clone(), value)]),
        });
        let forced = forced.collect::<Option<Vec<_>>>();
        let forced = forced.ok_or_else(|| owner("`force_params` takes numbers for a range"))?;
        if !forced.is_empty() {
            enqueue(&optimizer, &forced.concat())?;
        }
        Ok(Self {
            study,
            space,
            optimizer,
            phase,
            trial: 0,
            stopped: false,
            ended: Vec::new(),
        })
    }

    /// A new optimiser, of the whole search or of one phase. Another seed for each
    /// phase: with the same one, a phase starts with the values of the phase before.
    fn optimizer(
        study: &Study,
        space: &HpoSearchSpace,
        phase: Option<u32>,
    ) -> dag_ml_core::Result<n4m::Optimizer> {
        let tuning = &study.tuning;
        let mut native = create_space(space).map_err(owner)?;
        let mut require = |path: &str, parent: &str, label: &str| {
            let (names, labels) = ([path, parent], [None, Some(label)]);
            let kind = n4m::ConstraintKind::ConditionIn;
            let added = native.add_constraint(kind, &names, &labels);
            added.map(drop).map_err(owner)
        };
        for path in tuning.space.keys() {
            // The optimiser takes one parent for each parameter: that of the recipe first.
            // `proposal` leaves out a value that the structure does not use.
            if let Some((parent, labels)) = tuning.condition(path)? {
                for label in labels {
                    require(path, parent, &label)?;
                }
                continue;
            }
            for one in &study.candidates {
                if let (Some(id), true) = (&one.structure, one.parameters.contains_key(path)) {
                    require(path, STRUCTURE_PARAMETER, id)?;
                }
            }
        }
        let of_phase = |phase| DslTuningOptions {
            phases: vec![tuning.phases[phase as usize].clone()],
            ..tuning.clone()
        };
        let (sampler, pruner) = match phase {
            Some(phase) => of_phase(phase).optimizer()?,
            None => tuning.optimizer()?,
        };
        let options = create_options(&HpoOptimizerConfig {
            sampler,
            pruner,
            direction: match study.objective {
                MetricObjective::Minimize => HpoDirection::Minimize,
                MetricObjective::Maximize => HpoDirection::Maximize,
            },
            // Not read: the direction is explicit.
            metric: HpoMetric::Rmse,
            seed: study.phase_seed(phase.unwrap_or(0)),
            n_startup_trials: STARTUP_TRIALS,
            max_resource: if pruner == HpoPruner::Hyperband {
                study.folds as i32
            } else {
                0
            },
            reduction_factor: 0,
        });
        let context = n4m::Context::new().map_err(owner)?;
        n4m::Optimizer::new(&context, &native, &options).map_err(owner)
    }

    fn end(&mut self, score: Option<f64>) {
        if let Some(last) = self.ended.last_mut() {
            last.1 = score;
        }
    }
}

fn enqueue(optimizer: &n4m::Optimizer, values: &[(String, f64)]) -> dag_ml_core::Result<()> {
    let values = values.iter().map(|(name, value)| (name.as_str(), *value));
    let values = values.collect::<Vec<_>>();
    optimizer.enqueue(&values).map_err(owner)
}

impl HostHpoProposalSource for Native {
    fn ask(&mut self, index: u32) -> dag_ml_core::Result<Option<Proposal>> {
        self.ask_in_phase(index, None)
    }

    fn ask_in_phase(
        &mut self,
        _: u32,
        phase: Option<u32>,
    ) -> dag_ml_core::Result<Option<Proposal>> {
        if phase != self.phase {
            // The new sampler learns from the trials of the phases before.
            self.optimizer = Self::optimizer(&self.study, &self.space, phase)?;
            self.phase = phase;
            for (values, score) in &self.ended {
                if let Some(score) = score {
                    enqueue(&self.optimizer, values)?;
                    let trial = self.optimizer.ask().map_err(owner)?;
                    let id = trial.id().map_err(owner)?;
                    self.optimizer.tell(id, *score).map_err(owner)?;
                }
            }
        }
        let trial = self.optimizer.ask().map_err(owner)?;
        self.trial = trial.id().map_err(owner)?;
        let choice = |name: &str| trial.category(name).map(|(index, _)| index as usize);
        let structure = match self.study.structures().next() {
            Some(_) => choice(STRUCTURE_PARAMETER).map_err(owner)?,
            None => 0,
        };
        let mut numbers = Vec::new();
        if self.study.structures().next().is_some() {
            numbers.push((STRUCTURE_PARAMETER.to_string(), structure as f64));
        }
        let mut drawn = BTreeMap::new();
        for path in self.study.candidates[structure].parameters.keys() {
            // The optimiser knows a tuple by its elements.
            let first = match &self.study.tuning.space[path].domain {
                DslTuningDomain::SortedTuple { .. } => format!("{path}#0"),
                _ => path.clone(),
            };
            if !trial.is_active(&first).map_err(owner)? {
                continue;
            }
            let mut read = |name: String, integer: bool| {
                let value = match integer {
                    true => json!(trial.int(&name).map_err(owner)?),
                    false => json!(trial.float(&name).map_err(owner)?),
                };
                numbers.push((name, value.as_f64().unwrap_or_default()));
                Ok::<_, DagMlError>(value)
            };
            let value = match &self.study.tuning.space[path].domain {
                DslTuningDomain::Choices { .. } => {
                    let index = choice(path).map_err(owner)?;
                    numbers.push((path.clone(), index as f64));
                    json!(index)
                }
                DslTuningDomain::Range(range) => {
                    read(path.clone(), range.kind == DslTuningRangeKind::Int)?
                }
                DslTuningDomain::SortedTuple { length, range } => {
                    let integer = range.kind == DslTuningRangeKind::Int;
                    let elements = 0..length.0;
                    let elements = elements.map(|index| read(format!("{path}#{index}"), integer));
                    Value::Array(elements.collect::<dag_ml_core::Result<_>>()?)
                }
            };
            drawn.insert(path.clone(), value);
        }
        let drawn = |path: &str| Ok(drawn.get(path).cloned());
        let proposal = self.study.proposal(structure, drawn)?;
        self.ended.push((numbers, None));
        Ok(Some(proposal))
    }

    fn report_intermediate(&mut self, _: u32, step: u32, score: f64) -> dag_ml_core::Result<bool> {
        let told = self
            .optimizer
            .tell_intermediate(self.trial, step as i32, score);
        self.stopped = told.map_err(owner)?;
        Ok(self.stopped)
    }

    fn tell(&mut self, _: u32, score: f64) -> dag_ml_core::Result<()> {
        self.end(Some(score));
        self.optimizer.tell(self.trial, score).map_err(owner)
    }

    fn pruned(&mut self, _: u32) -> dag_ml_core::Result<()> {
        // `tell_intermediate` closed the trial that the pruner ended, and not one that its
        // operator ended.
        if std::mem::take(&mut self.stopped) {
            return Ok(());
        }
        self.optimizer
            .tell_result(self.trial, n4m::TrialStatus::Pruned, 0.0, None)
            .map_err(owner)
    }

    fn fail(&mut self, _: u32, error: &str) -> dag_ml_core::Result<()> {
        let error = n4m::TrialError {
            code: "HPO_EVALUATION".into(),
            message: error.into(),
            retryable: false,
        };
        self.optimizer
            .tell_result(self.trial, n4m::TrialStatus::Failed, 0.0, Some(&error))
            .map_err(owner)
    }
}

/// An Optuna study in the Python host. It proposes the parameters; Core fits and scores.
struct Hosted {
    phase: u32,
    study: Study,
    host: Arc<dyn host::Host>,
    handle: u64,
}

impl Hosted {
    fn new(study: Study) -> dag_ml_core::Result<Self> {
        let session = host::host_session();
        let reference = format!("{}:{}", OPTUNA.0, OPTUNA.1);
        let host = session
            .as_ref()
            .and_then(|session| session.host(&reference));
        let host = host.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "`engine: optuna` needs the Python SDK; write `engine: n4m`, which runs in every language"
                    .into(),
            )
        })?;
        let tuning = &study.tuning;
        let parameters = tuning.space.iter().map(|(path, values)| {
            (
                path,
                json!({"values": values, "labels": values.labels(), "grid": values.grid().ok()}),
            )
        });
        let config = json!({
            "sampler": tuning.sampler(), "pruner": tuning.pruner(), "seed": study.phase_seed(0),
            "direction": study.objective, "parameters": parameters.collect::<BTreeMap<_,_>>(),
            "structures": study.candidates.len(), "force_params": study.forced().collect::<BTreeMap<_,_>>(),
        });
        let answer = call(host.as_ref(), HostAction::OpenStudy, None, config)?;
        let handle = answer.handle;
        let handle = handle.ok_or_else(|| optuna("the host gives no study"))?;
        Ok(Self {
            study,
            host,
            handle,
            phase: 0,
        })
    }

    fn suggest(
        &self,
        trial: u32,
        structure: usize,
        path: &str,
        drawn: &mut BTreeMap<String, Value>,
    ) -> dag_ml_core::Result<()> {
        if drawn.contains_key(path)
            || !self.study.candidates[structure]
                .parameters
                .contains_key(path)
        {
            return Ok(());
        }
        let tuning = &self.study.tuning;
        if !tuning.is_active(path, |parent| {
            self.suggest(trial, structure, parent, drawn)?;
            Ok(drawn
                .get(parent)
                .and_then(Value::as_u64)
                .map(|i| i as usize))
        })? {
            return Ok(());
        }
        let answer = self.call(HostAction::AskTrial, json!({"trial":trial,"name":path}))?;
        let mut value = answer.ok_or_else(|| optuna(format!("no value for `{path}`")))?;
        if let Value::Array(items) = &mut value {
            items.sort_by(|a, b| match (a.as_i64(), b.as_i64()) {
                (Some(a), Some(b)) => a.cmp(&b),
                _ => a
                    .as_f64()
                    .partial_cmp(&b.as_f64())
                    .unwrap_or(std::cmp::Ordering::Equal),
            });
        }
        drawn.insert(path.into(), value);
        Ok(())
    }

    fn call(&self, action: HostAction, params: Value) -> dag_ml_core::Result<Option<Value>> {
        let answer = call(self.host.as_ref(), action, Some(self.handle), params)?;
        Ok(answer.result)
    }
}

fn optuna(error: impl std::fmt::Display) -> DagMlError {
    DagMlError::RuntimeValidation(format!("Optuna: {error}"))
}

fn call(
    host: &dyn host::Host,
    action: HostAction,
    handle: Option<u64>,
    params: Value,
) -> dag_ml_core::Result<host::HostAnswer> {
    let params = serde_json::from_value(params)?;
    let call = HostCall {
        action,
        operator: OPTUNA.1,
        params: &params,
        task: &HostTask::default(),
        handle,
        rows: HostRows::default(),
        state: None,
    };
    host.call(&call).map_err(|error| optuna(error.message))
}

impl Drop for Hosted {
    fn drop(&mut self) {
        // The study is only memory of the host.
        let _ = self.call(HostAction::Release, json!({}));
    }
}

impl HostHpoProposalSource for Hosted {
    fn ask(&mut self, trial: u32) -> dag_ml_core::Result<Option<Proposal>> {
        self.ask_in_phase(trial, None)
    }

    fn ask_in_phase(
        &mut self,
        trial: u32,
        phase: Option<u32>,
    ) -> dag_ml_core::Result<Option<Proposal>> {
        let mut at = self.phase.max(phase.unwrap_or(0));
        let structure = loop {
            let mut request = json!({"trial": trial});
            if at != self.phase {
                let tuning = &self.study.tuning;
                let Some(next) = tuning.phases.get(at as usize) else {
                    return Ok(None);
                };
                request["sampler"] = tuning.phase_sampler(next).into();
                request["seed"] = self.study.phase_seed(at).into();
                self.phase = at;
            }
            if let Some(index) = self.call(HostAction::AskTrial, request)? {
                break index.as_u64().unwrap_or(0) as usize;
            }
            // A complete grid leaves the rest of its budget to the next phase.
            at += 1;
        };
        let mut drawn = BTreeMap::new();
        for path in self.study.candidates[structure].parameters.keys() {
            self.suggest(trial, structure, path, &mut drawn)?;
        }
        let values = |path: &str| Ok(drawn.get(path).cloned());
        self.study.proposal(structure, values).map(Some)
    }

    fn report_intermediate(
        &mut self,
        trial: u32,
        step: u32,
        score: f64,
    ) -> dag_ml_core::Result<bool> {
        let report = json!({"trial": trial, "step": step, "score": score});
        let stop = self.call(HostAction::ReportTrial, report)?;
        Ok(stop == Some(Value::Bool(true)))
    }

    fn tell(&mut self, trial: u32, score: f64) -> dag_ml_core::Result<()> {
        let told = json!({"trial": trial, "state": "complete", "score": score});
        self.call(HostAction::TellTrial, told).map(drop)
    }

    fn pruned(&mut self, trial: u32) -> dag_ml_core::Result<()> {
        let told = json!({"trial": trial, "state": "pruned"});
        self.call(HostAction::TellTrial, told).map(drop)
    }

    fn fail(&mut self, trial: u32, _: &str) -> dag_ml_core::Result<()> {
        let told = json!({"trial": trial, "state": "fail"});
        self.call(HostAction::TellTrial, told).map(drop)
    }
}
