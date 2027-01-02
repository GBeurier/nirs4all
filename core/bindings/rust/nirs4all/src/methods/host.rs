//! Operators of the libraries of a host language (scikit-learn, PyTorch, an R package).
//!
//! Core keeps the recipe, the folds, the selection and the scores. For an operator that
//! Methods does not have, it calls the [`Host`] of the session: fit on these rows, predict
//! those rows. One [`HostCall`] is one frame, some JSON fields and a few blocks of binary64
//! or bytes, so the host can be a function of this process or a worker behind a pipe.
//!
//! A fitted model stays in the host, which gives a handle. Core asks for its bytes only for
//! the model of the final refit, and never reads them.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use dag_ml_core::runtime::NumericMatrix;
use dag_ml_core::{
    ColumnCount, DagMlError, GraphSpec, NodeKind, RefitArtifactRecord, SampleId, SplitFoldIndices,
    StateBytes,
};
use nirs4all_io_core::dataset::Column;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Value};

use super::host_metric::UserMetric;
use crate::methods_contracts::{N4mManifestMethod, N4mRole, NativeParam};

/// Kind of the artifacts that hold the bytes of a host model. `plugin` names its operator, and
/// `plugin_version` the library or the own code that wrote it.
pub const HOST_ESTIMATOR_ARTIFACT_KIND: &str = "host_estimator";
/// An operator whose training is watched by some of its rows.
pub(crate) const WATCHED_TRAINING: &str = "watched_training";
pub(crate) const LABELLED_ROWS: &str = "labelled_rows";
/// An operator that can read each view of `feature_augmentation` as one channel.
pub(crate) const READS_VIEWS: &str = "reads_views";
/// An operator that was trained before the run, and that no fit trains again.
pub(crate) const TRAINED: &str = "trained";
/// The class that every host gives to these operators. Its parameter `name` is the one of the file,
/// which the results show.
pub(crate) const TRAINED_OPERATOR: &str = "TrainedOperator";
/// `kind` of a host operator beside the methods of Methods.
pub(crate) const HOST_METHOD_KIND: &str = "host";
/// Seed of the run, that Core writes for a host splitter.
pub(crate) const HOST_SEED_PARAM: &str = "host_seed";

/// The libraries of one language. `host_process::HostProgram` is the one of another program.
pub trait Host: Send + Sync {
    /// Namespace of its operators: `python` for `python:sklearn.linear_model.Ridge`.
    fn language(&self) -> &str;
    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError>;
    /// A host for one worker thread of `n_jobs`, for a language that computes one call at a
    /// time. None: this host takes the calls of several threads together.
    fn worker(&self) -> Result<Option<Arc<dyn Host>>, HostError> {
        Ok(None)
    }
    /// The path of the interpreter and its name with its version, as `R 4.4.1`.
    fn program(&self) -> Option<(PathBuf, String)> {
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HostAction {
    /// Answers `operator`, or nothing when the host does not have it. With a role in the task,
    /// the host also makes the operator of this step with its parameters, or refuses them.
    Describe,
    /// Draw `params.chart` and answer its file format in `result` and its bytes in the block.
    Render,
    /// Explain `x` against the background `y`. The first group of each row holds its base values.
    Explain,
    /// Answers `handle`, and `classes` for a classifier. With a `state`, only for an operator
    /// with the capability `warm_start`: the fit starts from the weights of this fitted model.
    /// An operator with the capability `trained` learns nothing: it checks that it can read these
    /// rows. Its `state`, when there is one, is the operator itself, as `Export` gave it.
    /// A transformer that gives the rows of its own fit another form than `Transform`, as one
    /// that learns from the target and leaves each row out of its own code, also answers these
    /// rows as a block.
    Fit,
    Transform,
    InverseTransform,
    /// Classes for a classifier.
    Predict,
    /// For a sample filter: answers one column, 0 for each row to leave out and 1 for the
    /// others.
    Mask,
    /// Answers one column for each class, or nothing when the model has no probabilities.
    PredictProba,
    /// Answers `folds`.
    Split,
    /// Answers `state`: the bytes of a fitted model.
    Export,
    /// The inverse of `Export`; answers as `Fit`.
    Load,
    /// Core does not use this handle any more.
    Release,
    /// Start an optimiser of the host: answers its `handle`. `params` holds the search.
    OpenStudy,
    /// Answers `result`: the structure and the parameters of a trial, or nothing when the
    /// study is complete.
    AskTrial,
    /// The score of one fold of a trial. Answers `result`: true stops the trial.
    ReportTrial,
    /// How a trial ended, with its score.
    TellTrial,
    /// The value of a metric of the user. `x` holds the predicted values and `y` the measured
    /// ones, a row for each sample and a column for each target. Answers `result`, a number.
    /// `Describe` with the role `metric` asks first whether the host has it.
    Score,
}

/// Where a call comes from.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HostTask {
    pub node_id: String,
    pub phase: String,
    pub variant_id: Option<String>,
    pub fold_id: Option<String>,
    /// What the step does, for an operator that has several roles. Absent when `Describe` asks
    /// for an operator without a step.
    pub role: Option<&'static str>,
    /// For an operator that draws and whose seed the user left empty: from the seed of the
    /// run and the place of the step, below 2^31 so that each language can use it.
    pub seed: Option<u64>,
}

#[derive(Serialize)]
pub struct HostCall<'a> {
    pub action: HostAction,
    /// Reference without the language.
    pub operator: &'a str,
    pub params: &'a BTreeMap<String, Value>,
    pub task: &'a HostTask,
    pub handle: Option<u64>,
    pub rows: HostRows<'a>,
    /// Block of bytes of `Load`, or the start of a `Fit`.
    #[serde(skip)]
    pub state: Option<&'a [u8]>,
}

/// Rows of one call, borrowed from the store of Core. The JSON fields hold the shapes of
/// `x` and `y`; their values are blocks. All but `x` and `sample_ids` is for `Fit`,
/// `Split` and `Mask`, and only when the dataset has it. A prediction has the names of the
/// groups and the metadata too, for an operator with `labelled_rows`.
#[derive(Default, Serialize)]
pub struct HostRows<'a> {
    #[serde(serialize_with = "shape")]
    pub x: Option<&'a NumericMatrix>,
    #[serde(serialize_with = "shape")]
    pub y: Option<&'a NumericMatrix>,
    pub sample_ids: &'a [SampleId],
    /// Some of these rows have no name of the user: their `sample_ids` are numbers.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub numbered_rows: bool,
    pub target_names: &'a [String],
    /// For a classifier whose classes have names: for each target, the name of the class 0, of the
    /// class 1...
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub class_names: Vec<&'a [String]>,
    pub groups: Option<Vec<i64>>,
    /// The groups under the names of the dataset: for a fit, and for an operator with `labelled_rows`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_names: Option<Vec<&'a str>>,
    pub sample_weight: Option<Vec<f64>>,
    #[serde(serialize_with = "cells")]
    pub metadata: BTreeMap<&'a str, Column>,
    /// Unit and position of each column. Wavelengths and wavenumbers are in nm.
    pub axis: Option<(String, Vec<f64>)>,
    /// What the columns of `x` are, in every call with rows, for an operator with the
    /// capability `reads_sources` and for a source that is not a row of numbers.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<HostSource<'a>>,
    /// For the fit of an operator with `reads_views`, when `feature_augmentation` made views: for
    /// each source, the numbers of columns of its views, in the order of the columns of `x`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<Vec<usize>>,
    /// The positions of the rows that watch the training and teach nothing, for an operator
    /// with `watched_training`. None: every row trains the model.
    pub watch: Option<Vec<usize>>,
}

/// The columns of one source.
#[derive(Serialize)]
pub struct HostSource<'a> {
    pub name: &'a str,
    pub columns: usize,
    /// The last column is 1 for the samples that the source has, and 0 for the others.
    pub presence: bool,
    /// The lengths of the axes of one sample. The last axis changes first.
    pub shape: Option<&'a [usize]>,
    /// For a table: for each column, the JSON text of each cell that is not a number, or
    /// nothing when no cell of the column has one.
    pub words: Option<Vec<Vec<Option<&'a str>>>>,
}

fn shape<S: Serializer>(matrix: &Option<&NumericMatrix>, serializer: S) -> Result<S::Ok, S::Error> {
    matrix
        .map(|matrix| [matrix.rows, matrix.cols])
        .serialize(serializer)
}

/// Each column as the list of its cells.
fn cells<S: Serializer>(
    columns: &BTreeMap<&str, Column>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let cells = |column: &Column| column.cells().map(|cell| cell.json()).collect();
    let columns = columns.iter().map(|(name, column)| (name, cells(column)));
    serializer.collect_map::<_, Vec<Value>, _>(columns)
}

/// A model with more components than its training rows have. The others are rounding errors.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FewerComponents {
    pub model: String,
    pub asked: usize,
    pub found: usize,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HostAnswer {
    pub operator: Option<HostOperator>,
    pub handle: Option<u64>,
    pub classes: Option<Vec<i64>>,
    pub folds: Vec<SplitFoldIndices>,
    /// The file format of a picture, or the answer of an optimiser. For the `Fit` of a
    /// `discretizer`, the points of its cut for each column.
    pub result: Option<Value>,
    /// What received `task.seed`: parameters, or a global generator of the library.
    pub seeded: Vec<String>,
    /// For the `Fit` of a model of components, when its rows have fewer than it was asked for.
    pub components: Option<FewerComponents>,
    /// What the user must know of this fit. The run says each text once.
    pub note: Option<String>,
    /// Rows and columns of the block, when it holds numbers.
    pub shape: Option<[usize; 2]>,
    /// Block of numbers.
    #[serde(skip)]
    pub values: Option<NumericMatrix>,
    /// Block of bytes.
    #[serde(skip)]
    pub state: Option<StateBytes>,
}

impl HostAnswer {
    /// Read one answer frame: its JSON fields and its block, little-endian binary64 for a
    /// matrix.
    pub fn from_frame(fields: &str, block: StateBytes) -> Result<Self, HostError> {
        let invalid = |message: String| HostError {
            message: format!("invalid answer of the host: {message}"),
            refused: false,
            pruned: false,
        };
        let mut answer: Self =
            serde_json::from_str(fields).map_err(|error| invalid(error.to_string()))?;
        match answer.shape {
            Some([rows, cols]) if Some(block.len()) == rows.checked_mul(cols).map(|n| n * 8) => {
                let values = block.chunks_exact(8);
                let value = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().expect("8 bytes"));
                let values = values.map(value).collect();
                answer.values = Some(NumericMatrix { rows, cols, values });
            }
            Some(shape) => return Err(invalid(format!("{} bytes for {shape:?}", block.len()))),
            None => answer.state = Some(block),
        }
        Ok(answer)
    }
}

/// What a host says of one of its operators, in the words of the Methods manifest.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostOperator {
    /// `transformer`, `augmenter`, `sample_filter`, `regressor`, `classifier` or `splitter`.
    /// A model that learns numbers or classes, as a network, has both: the task of the
    /// dataset chooses.
    /// An augmenter changes copies of the training rows: `Fit` on the originals of the fit,
    /// then `Transform` for each copy number, with its own seed.
    pub roles: Vec<N4mRole>,
    /// `inverse_transform`, `column_aligned`, and `open_params` for an operator that reads
    /// parameters which it cannot list, so that a search may name any of them. `affine` says
    /// that a model, and `affine_transform` that a transformer, answers `x B + c`: an
    /// explanation then reads its coefficients. `discretizer` says that a transformer answers
    /// the number of an interval, so a `y_processing` step with it makes classes.
    /// `watched_training` asks for the rows that watch a fit: its step takes
    /// `validation_split` and `patience`, and the default of the parameter `validation_split`
    /// is the part of a fit without them. `reads_sources`: the operator takes each source
    /// apart, in the form that it has. `stateless`: a fit learns nothing from the rows.
    /// `trained`: the operator was trained before the run, and its fits learn nothing.
    /// `labelled_rows`: the transforms or the predictions read the groups or the metadata of their rows.
    /// `reads_views`: a fit receives the widths of the views that `feature_augmentation` made.
    #[serde(default)]
    pub capabilities: BTreeSet<String>,
    /// `required`, `optional` or `none`, for `x`, `y`, `sample_weight`, `groups` and
    /// `metadata`. A filter that reads the metadata alone, with `none` for `x` and `y`,
    /// removes its rows from the run before the folds.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Every parameter. The type `any` leaves the value to the host.
    #[serde(default)]
    pub params: Vec<NativeParam>,
    /// Name and version of the library of the operator, as in `scikit-learn 1.7.2`.
    pub library: Option<String>,
    /// A digest of the code of its classes and functions that are in no library, as those
    /// of a script. A checkpoint goes on only with the same code.
    #[serde(default)]
    pub code: Option<String>,
    /// For the operator of a step: the names of its parts that share out the rows of a fit by
    /// themselves and read no groups, as a search with its own `cv`.
    #[serde(default)]
    pub inner_folds: Vec<String>,
    /// For the operator of a step that reads each source apart: the names of those that it
    /// reads. Empty: every one.
    #[serde(default)]
    pub sources: Vec<String>,
    /// For the transformer of a step: how many columns it gives. Absent: not known before a fit.
    #[serde(default)]
    pub columns: Option<HostColumns>,
}

/// How many columns a transformer of a host gives.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostColumns {
    pub form: HostColumnsForm,
    /// Absent: the number of columns that the operator receives.
    pub columns: Option<usize>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum HostColumnsForm {
    /// Every fit that works gives this number, whatever its rows and its columns are. A recipe
    /// that needs more is refused before its first fit.
    Exact,
    /// Some rows or some columns give fewer.
    AtMost,
}

impl HostColumns {
    /// The answer for these columns, as the host declares it.
    pub(crate) fn of(self, columns: usize) -> ColumnCount {
        let given = self.columns.unwrap_or(columns);
        match self.form {
            HostColumnsForm::Exact => ColumnCount::Exact(given),
            HostColumnsForm::AtMost => ColumnCount::AtMost(given),
        }
    }
}

#[derive(Debug)]
pub struct HostError {
    /// Type and text of the error of the library.
    pub message: String,
    /// The operator refused these rows or parameters: a comparison goes on without it, unless
    /// the message is about too little memory.
    pub refused: bool,
    /// The operator ended its trial of a search, as `optuna.TrialPruned` does: the trial is
    /// pruned, not failed. It implies `refused`.
    pub pruned: bool,
}

/// The class names and the texts, in lower case, of an error about too little memory. The word
/// "allocate" alone is not one: a splitter allocates samples to folds.
const TOO_LITTLE_MEMORY: [&str; 16] = [
    "memoryerror",
    "outofmemory",
    "resourceexhausted",
    "resource_exhausted",
    "bad_alloc",
    "alloc_failed",
    "out of memory",
    "not enough memory",
    "insufficient memory",
    "memory exhausted",
    "enlarge memory",
    "allocate memory",
    "oom when allocating",
    "array buffer allocation failed",
    // R names its own objects.
    "cannot allocate buffer",
    "vector memory limit",
];

/// Whether an amount of memory follows the word, as in `Unable to allocate 3.00 GiB` or
/// `cannot allocate vector of size 7.5 Gb`.
fn allocates_bytes(text: &str) -> bool {
    let Some((_, asked)) = text.split_once("allocat") else {
        return false;
    };
    let words = asked.split(|c: char| !c.is_alphanumeric() && c != '.');
    let words = words.filter(|word| !word.is_empty());
    let mut after_number = false;
    for word in words {
        let unit = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        let number = unit.len() < word.len();
        let bytes = [
            "b", "bytes", "kb", "kib", "mb", "mib", "gb", "gib", "tb", "tib",
        ];
        if (number || after_number) && bytes.contains(&unit) {
            return true;
        }
        after_number = number && unit.is_empty();
    }
    false
}

impl HostError {
    /// Whether a comparison goes on without the operator. Too little memory says nothing of these
    /// rows or parameters, whatever the type of its error is.
    pub(crate) fn is_refusal(&self) -> bool {
        let text = self.message.to_lowercase();
        let memory = TOO_LITTLE_MEMORY.iter().any(|words| text.contains(words))
            || allocates_bytes(&text)
            // The whole text of `std::bad_alloc` on Windows.
            || text.trim_end().ends_with("bad allocation");
        self.pruned || self.refused && !memory
    }
}

/// The language of a reference. The `::` of an R or a C++ name is not one.
fn language(reference: &str) -> Option<&str> {
    let (language, name) = reference.split_once(':')?;
    (!name.starts_with(':')).then_some(language)
}

/// One seed that an operator received. Each step, variant and fold has its own.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub(crate) struct ReceivedSeed {
    pub step: String,
    pub variant_id: Option<String>,
    /// None in the refit, and for a splitter.
    pub fold_id: Option<String>,
    pub operator: String,
    /// The parameters or the generators that received it.
    pub received: Vec<String>,
    pub seed: u64,
}

/// One host for each language of a run. The programs of other languages join them when a
/// recipe names them.
pub(crate) type Hosts = Arc<Mutex<Vec<Arc<dyn Host>>>>;

/// The hosts of one run or prediction, and the seeds that their operators received.
pub(crate) struct HostSession {
    /// The language of the operators that a recipe names without a language.
    caller: Option<String>,
    hosts: Hosts,
    /// Seed of the run, and whether the user gave it.
    pub(crate) run_seed: OnceLock<(u64, bool)>,
    seeds: Mutex<BTreeSet<ReceivedSeed>>,
    trained: TrainedOperators,
    /// The metrics of the user that the recipe names.
    metrics: Mutex<Vec<Arc<UserMetric>>>,
}

/// The operators with the capability `trained` of a stored model, for its training on other rows:
/// the reference, the parameters and the state of each one.
type TrainedOperators = Arc<Mutex<Vec<(String, BTreeMap<String, Value>, StateBytes)>>>;

impl HostSession {
    fn new(caller: Option<String>, hosts: Hosts) -> Arc<Self> {
        Arc::new(Self {
            caller,
            hosts,
            run_seed: OnceLock::new(),
            seeds: Mutex::default(),
            trained: TrainedOperators::default(),
            metrics: Mutex::default(),
        })
    }

    /// The metrics of the recipe that this session runs now.
    pub(crate) fn keep_metrics(&self, metrics: Vec<Arc<UserMetric>>) {
        *self.metrics.lock().unwrap_or_else(PoisonError::into_inner) = metrics;
    }

    pub(crate) fn metrics(&self) -> Vec<Arc<UserMetric>> {
        let metrics = self.metrics.lock();
        metrics.unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn hosts(&self) -> MutexGuard<'_, Vec<Arc<dyn Host>>> {
        self.hosts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A name without a language belongs to the first host of the call.
    pub(crate) fn reference(&self, name: &str) -> Option<String> {
        match (language(name), &self.caller) {
            (Some(_), _) => Some(name.into()),
            (None, Some(caller)) => Some(format!("{caller}:{name}")),
            _ => None,
        }
    }

    /// The host of the language of this reference: one of the caller, or the program that the
    /// environment names.
    pub(crate) fn host(&self, reference: &str) -> Option<Arc<dyn Host>> {
        let language = language(reference)?;
        let hosts = self.hosts();
        let known = hosts.iter().find(|host| host.language() == language);
        #[cfg(not(target_arch = "wasm32"))]
        if known.is_none() {
            let program: Arc<dyn Host> = match language {
                super::file_host::LANGUAGE => Arc::new(super::file_host::FileHost::default()),
                _ => Arc::new(super::host_process::HostProgram::of_environment(language)?),
            };
            let mut hosts = hosts;
            hosts.push(Arc::clone(&program));
            return Some(program);
        }
        known.cloned()
    }

    pub(crate) fn has_hosts(&self) -> bool {
        !self.hosts().is_empty()
    }

    /// For each step of a host: its operator, the library and the program that ran it.
    pub(crate) fn operators(&self, graph: &GraphSpec) -> Result<Value, String> {
        let mut operators = serde_json::Map::new();
        for node in &graph.nodes {
            let id = node.params.get(dag_ml_core::ESTIMATOR_METHOD_PARAM);
            let Some(id) = id.and_then(Value::as_str) else {
                continue;
            };
            let (Some(host), Some(method)) = (self.host(id), host_method(self, id)?) else {
                continue;
            };
            let (program, version) = host.program().unzip();
            operators.insert(
                node.id.to_string(),
                json!({"operator": id, "library": method.library, "code": method.code,
                    "program": program, "version": version}),
            );
        }
        Ok(operators.into())
    }

    /// Whether a prediction of this graph reads the groups or the metadata of its rows.
    pub(crate) fn reads_labels(&self, graph: &GraphSpec) -> Result<bool, String> {
        let ids = graph.nodes.iter();
        let ids = ids.filter_map(|node| node.params.get(dag_ml_core::ESTIMATOR_METHOD_PARAM));
        for id in ids.filter_map(Value::as_str) {
            let method = host_method(self, id)?;
            if method.is_some_and(|method| method.capabilities.contains(LABELLED_ROWS)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Why no host runs this reference.
    pub(crate) fn refusal(&self, reference: &str) -> String {
        #[cfg(not(target_arch = "wasm32"))]
        let advice = super::host_process::advice;
        #[cfg(target_arch = "wasm32")]
        let advice = |language: &str| format!("a web page starts no program of `{language}`");
        let Some(language) = language(reference).or(self.caller.as_deref()) else {
            // A name of R has the package before `::`.
            let language = if reference.contains("::") {
                "r"
            } else {
                "python"
            };
            return format!(
                "this session has no host for the operators of another library: write its language before its name, as in `{language}:{reference}`, and {}",
                advice(language)
            );
        };
        if self.host(&format!("{language}:")).is_some() {
            return format!(
                "the `{language}` host does not have it: check the names of its module and of its class"
            );
        }
        let hosts = self.hosts();
        let hosts = hosts.iter().map(|host| format!("`{}`", host.language()));
        let mut hosts = hosts.collect::<Vec<_>>().join(", ");
        if !hosts.is_empty() {
            hosts.insert_str(0, ", only ");
        }
        format!(
            "needs a `{language}` host: this session has no host of its language{hosts}: {}",
            advice(language)
        )
    }

    /// The hosts of one worker thread of a run.
    pub(crate) fn worker_hosts(&self) -> Result<Hosts, String> {
        let hosts = self.hosts();
        let hosts = hosts.iter().map(|host| match host.worker() {
            Ok(own) => Ok(own.unwrap_or_else(|| Arc::clone(host))),
            Err(error) => Err(error.message),
        });
        Ok(Arc::new(Mutex::new(hosts.collect::<Result<_, _>>()?)))
    }

    /// Run a part of this session on these hosts, with its own seeds.
    pub(crate) fn with<T>(&self, hosts: Hosts, run: impl FnOnce() -> T) -> T {
        let part = Self {
            caller: self.caller.clone(),
            hosts,
            run_seed: OnceLock::new(),
            seeds: Mutex::default(),
            trained: Arc::clone(&self.trained),
            metrics: Mutex::new(self.metrics()),
        };
        during(Arc::new(part), run)
    }

    /// Keep the state of a stored operator, for the fits that name it again.
    pub(crate) fn keep_trained(
        &self,
        reference: &str,
        params: &BTreeMap<String, Value>,
        state: &StateBytes,
    ) {
        let mut trained = self.trained.lock().unwrap_or_else(PoisonError::into_inner);
        trained.push((reference.into(), host_params(params), state.clone()));
    }

    /// The stored state of this operator. `params` are those of [`host_params`].
    pub(crate) fn trained(
        &self,
        reference: &str,
        params: &BTreeMap<String, Value>,
    ) -> Option<StateBytes> {
        let trained = self.trained.lock().unwrap_or_else(PoisonError::into_inner);
        let mut trained = trained.iter();
        let same = trained.find(|(id, own, _)| id == reference && own == params);
        same.map(|(_, _, state)| state.clone())
    }

    pub(crate) fn note_seed(&self, seed: ReceivedSeed) {
        let mut seeds = self.seeds.lock().unwrap_or_else(|error| error.into_inner());
        seeds.insert(seed);
    }

    /// Every seed that an operator of a host received.
    pub(crate) fn received_seeds(&self) -> Vec<ReceivedSeed> {
        let seeds = self.seeds.lock().unwrap_or_else(|error| error.into_inner());
        seeds.iter().cloned().collect()
    }

    /// One notice for the run, when an operator received a seed.
    pub(crate) fn notice(&self) -> Option<String> {
        let seeds = self.received_seeds();
        let (run, given) = self.run_seed.get().filter(|_| !seeds.is_empty())?;
        let run = match given {
            true => format!("seed {run} of the run"),
            false => format!("no random_state given: seed {run} used for the run"),
        };
        let operators = seeds.iter().map(|seed| format!("`{}`", seed.operator));
        let operators = Vec::from_iter(operators.collect::<BTreeSet<_>>()).join(", ");
        Some(format!(
            "{run}; each fit of {operators} received a seed made from it, and `random_state.fits` of the results lists them"
        ))
    }
}

thread_local! {
    static SESSION: RefCell<Option<Arc<HostSession>>> = const { RefCell::new(None) };
}

/// Run one workflow with these hosts, one for each language. The first one is the caller's:
/// it has the operators that a recipe names without a language. For another language, Core
/// starts the program that the variable `NIRS4ALL_HOST_<LANGUAGE>` names.
pub fn with_hosts<T>(hosts: Vec<Arc<dyn Host>>, run: impl FnOnce() -> T) -> T {
    let caller = hosts.first().map(|host| host.language().to_string());
    during(HostSession::new(caller, Arc::new(Mutex::new(hosts))), run)
}

fn during<T>(session: Arc<HostSession>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<HostSession>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SESSION.set(self.0.take());
        }
    }
    let _before = Restore(SESSION.replace(Some(session)));
    run()
}

pub(crate) fn host_session() -> Option<Arc<HostSession>> {
    SESSION.with_borrow(Clone::clone)
}

/// Run one workflow of several with the hosts of this session and its own seeds.
pub(crate) fn with_same_hosts<T>(run: impl FnOnce() -> T) -> T {
    match host_session() {
        Some(session) => session.with(Arc::clone(&session.hosts), run),
        None => run(),
    }
}

/// A renderer needs no fit or handle. Look up its program only when drawing.
pub(crate) fn render(name: &str, params: &BTreeMap<String, Value>) -> Result<HostAnswer, String> {
    let session = host_session().unwrap_or_else(|| HostSession::new(None, Hosts::default()));
    let reference = session
        .reference(name)
        .ok_or_else(|| session.refusal(name))?;
    let host = session
        .host(&reference)
        .ok_or_else(|| session.refusal(&reference))?;
    host.call(&HostCall {
        action: HostAction::Render,
        operator: &reference[host.language().len() + 1..],
        params,
        task: &HostTask {
            role: Some("chart_renderer"),
            ..HostTask::default()
        },
        handle: None,
        rows: HostRows::default(),
        state: None,
    })
    .map_err(|error| error.message)
}

/// The operator `reference` of a host, as a method beside those of Methods.
pub(crate) fn host_method(
    session: &HostSession,
    reference: &str,
) -> Result<Option<N4mManifestMethod>, String> {
    let Some(host) = session.host(reference) else {
        return Ok(None);
    };
    let operator = &reference[host.language().len() + 1..];
    let call = HostCall {
        action: HostAction::Describe,
        operator,
        params: &BTreeMap::new(),
        task: &HostTask::default(),
        handle: None,
        rows: HostRows::default(),
        state: None,
    };
    let answer = host.call(&call).map_err(|error| error.message)?;
    Ok(answer.operator.map(|described| {
        let mut node_kinds = Vec::<NodeKind>::new();
        node_kinds.extend(described.roles.iter().filter_map(|role| role.node_kind()));
        N4mManifestMethod {
            method_id: reference.into(),
            roles: described.roles,
            node_kinds,
            capabilities: described.capabilities,
            state_format: "any".into(),
            selection_outputs: Vec::new(),
            required_when: Vec::new(),
            params: described.params,
            kind: Some(HOST_METHOD_KIND.into()),
            inputs: described.inputs,
            library: described.library,
            code: described.code,
        }
    }))
}

/// The place of a searched parameter that the recipe does not write, whose default Core does
/// not know. A trial replaces it, or leaves it when the condition of the parameter is not met.
pub(crate) fn not_given() -> Value {
    json!({"not_given": true})
}

/// The parameters of a step that its operator reads.
pub(crate) fn operator_params(params: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    use crate::methods::{
        METHODS_ESTIMATOR_FIT_INPUTS_PARAM, METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM,
    };
    let mut params = params.clone();
    for reserved in [
        dag_ml_core::ESTIMATOR_METHOD_PARAM,
        METHODS_ESTIMATOR_FIT_INPUTS_PARAM,
        METHODS_ESTIMATOR_UNSAFE_FLAGS_PARAM,
        "native_target_index",
        crate::methods::NEAREST_CLASS,
        dag_ml_core::OPERATOR_SOURCES_PARAM,
        dag_ml_core::COMBINED_FILTERS_PARAM,
        dag_ml_core::SPLIT_STEPS_PARAM,
        dag_ml_core::GROUP_VALUES_PARAM,
        dag_ml_core::FILL_MISSING_PARAM,
    ] {
        params.remove(reserved);
    }
    params.retain(|_, value| *value != not_given());
    params
}

/// The same without the seed that Core writes beside them.
fn host_params(params: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    let mut params = operator_params(params);
    params.remove(HOST_SEED_PARAM);
    params
}

/// Before any fit: the host of `reference` makes the operator of a step and says what it
/// reads, or refuses its parameters. None for an operator of Methods.
pub(crate) fn describe_step(
    reference: &str,
    role: &'static str,
    params: &BTreeMap<String, Value>,
) -> Result<Option<HostOperator>, String> {
    let session = host_session();
    let Some(host) = session.as_ref().and_then(|session| session.host(reference)) else {
        return Ok(None);
    };
    let call = HostCall {
        action: HostAction::Describe,
        operator: &reference[host.language().len() + 1..],
        params: &operator_params(params),
        task: &HostTask {
            role: Some(role),
            ..HostTask::default()
        },
        handle: None,
        rows: HostRows::default(),
        state: None,
    };
    let answer = host.call(&call);
    let refused =
        |error: HostError| format!("`{reference}` refuses its parameters: {}", error.message);
    answer.map(|answer| answer.operator).map_err(refused)
}

/// An operator of a host that learns and answers before the folds, outside the graph.
pub(crate) struct HostRun<'a> {
    host: Arc<dyn Host>,
    reference: &'a str,
    params: &'a BTreeMap<String, Value>,
    task: HostTask,
    fitted: HostAnswer,
}

impl<'a> HostRun<'a> {
    pub(crate) fn fit(
        reference: &'a str,
        role: &'static str,
        params: &'a BTreeMap<String, Value>,
        rows: HostRows<'_>,
    ) -> Result<Self, String> {
        let session = host_session();
        let host = session.as_ref().and_then(|session| session.host(reference));
        let host = host.ok_or_else(|| format!("`{reference}` needs the host of its language"))?;
        let mut run = Self {
            host,
            reference,
            params,
            task: HostTask {
                role: Some(role),
                seed: Some(0),
                ..HostTask::default()
            },
            fitted: HostAnswer::default(),
        };
        run.fitted = run.call(HostAction::Fit, rows)?;
        Ok(run)
    }

    fn call(&self, action: HostAction, rows: HostRows<'_>) -> Result<HostAnswer, String> {
        let call = HostCall {
            action,
            operator: &self.reference[self.host.language().len() + 1..],
            params: self.params,
            task: &self.task,
            handle: self.fitted.handle,
            rows,
            state: None,
        };
        let failed = |error: HostError| {
            let reference = self.reference;
            format!("`{reference}` failed in {action:?}: {}", error.message)
        };
        self.host.call(&call).map_err(failed)
    }

    /// The numbers that the fitted operator answers for these rows.
    pub(crate) fn ask(
        &self,
        action: HostAction,
        rows: HostRows<'_>,
    ) -> Result<NumericMatrix, String> {
        let values = self.call(action, rows)?.values;
        let reference = self.reference;
        values.ok_or_else(|| format!("the host of `{reference}` gave no answer to {action:?}"))
    }

    /// What the fit says of itself.
    pub(crate) fn learned(&self) -> Option<&Value> {
        self.fitted.result.as_ref()
    }
}

impl Drop for HostRun<'_> {
    fn drop(&mut self) {
        if self.fitted.handle.is_some() {
            // A host that stopped has no handle to free.
            let _ = self.call(HostAction::Release, HostRows::default());
        }
    }
}

/// Before a prediction: refuse a fitted state whose operator this session does not have, and
/// warn of a library that has another major version than the one that wrote the state, and of
/// an operator of the user whose code changed.
pub(crate) fn admit_host_states<'a>(
    records: impl IntoIterator<Item = &'a RefitArtifactRecord>,
) -> dag_ml_core::Result<BTreeSet<String>> {
    let session = host_session();
    let mut warnings = BTreeSet::new();
    for record in records {
        let artifact = &record.artifact;
        if artifact.kind != HOST_ESTIMATOR_ARTIFACT_KIND {
            continue;
        }
        let id = artifact.plugin.as_deref().unwrap_or_default();
        let language = language(id).unwrap_or_default();
        let writer = artifact.plugin_version.as_deref().unwrap_or_default();
        let (written, code) = match writer.split_once("own code ") {
            Some((library, code)) => (library.trim_end_matches(", "), Some(code)),
            None => (writer, None),
        };
        let written = Some(written).filter(|library| !library.is_empty());
        let method = session.as_ref().map(|session| host_method(session, id));
        let method = method.transpose().map_err(DagMlError::RuntimeValidation)?;
        let Some(method) = method.flatten() else {
            let library = written.map(|library| format!(" of {library}"));
            #[cfg(not(target_arch = "wasm32"))]
            let advice = format!(
                ". From another language, {}",
                super::host_process::advice(language)
            );
            #[cfg(target_arch = "wasm32")]
            let advice = "";
            return Err(DagMlError::RuntimeValidation(format!(
                "`{id}`{} at step `{}` needs a `{language}` host that has it: predict and retrain from {language}, with this library installed{advice}. The scores, the recipe and the inventory need no host",
                library.unwrap_or_default(),
                record.node_id,
            )));
        };
        let major = |library: &str| {
            let (name, version) = library.rsplit_once(' ')?;
            let major = version.split('.').next()?;
            Some((name.to_owned(), major.to_owned()))
        };
        if let Some((_, now)) = code
            .zip(method.code.as_deref())
            .filter(|(code, now)| code != now)
        {
            warnings.insert(format!(
                "`{id}` has other code here (`{now}`) than when the model was trained: its predictions can differ. Compare them on known rows, or retrain"
            ));
        }
        if let Some((written, now)) = written.zip(method.library.as_deref()) {
            // A page knows the name of a library, and not its version.
            let both = major(written).zip(major(now));
            if both.is_some_and(|(written, now)| written != now) {
                warnings.insert(format!(
                    "`{id}` was fitted with {written} and runs here with {now}: another major version can give other predictions. Compare them on known rows, or retrain"
                ));
            }
        }
    }
    Ok(warnings)
}

/// Write the language before each reference of a recipe (`sklearn.svm.SVR` becomes
/// `python:sklearn.svm.SVR` for a Python caller), and add the operators to `found`.
pub(crate) fn bind_references(
    recipe: &mut Value,
    session: Option<&HostSession>,
    found: &mut BTreeMap<String, N4mManifestMethod>,
) -> Result<(), String> {
    dag_ml_core::for_each_named_operator(recipe, &mut |named| {
        let named = match named {
            Value::Object(fields) => fields.get_mut("class"),
            text => Some(text),
        };
        let Some(Value::String(text)) = named else {
            return Ok(());
        };
        // The short form of the splitters of Methods.
        if text.starts_with("splitters.") {
            text.insert_str(0, "n4m:");
        }
        if text.starts_with("n4m:") || !text.contains(['.', ':']) {
            return Ok(());
        }
        // A split may also name a file of folds.
        let explicit = language(text).filter(|_| !std::path::Path::new(text).is_absolute());
        let Some(session) = session else {
            if let Some(language) = explicit {
                return Err(format!(
                    "`{text}` needs a `{language}` host: run it in `with_hosts`"
                ));
            }
            return Ok(());
        };
        let Some(reference) = session.reference(text) else {
            return Ok(());
        };
        if !found.contains_key(&reference) {
            let Some(method) = host_method(session, &reference)? else {
                if explicit.is_some() {
                    return Err(format!("`{text}`: {}", session.refusal(&reference)));
                }
                return Ok(());
            };
            found.insert(reference.clone(), method);
        }
        *text = reference;
        Ok(())
    })
}
