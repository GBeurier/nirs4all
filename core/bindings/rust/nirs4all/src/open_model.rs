//! A fitted model that a language holds: a refit of a run, a file that was fitted without folds, or
//! the file of another program. The same functions for all.
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{NumericMatrix, StateBytes, StatesBeside};
use serde_json::{json, Value};

use crate::given_results;
use crate::model_contents::{self, Contents, Extras, Given};
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
#[cfg(not(target_arch = "wasm32"))]
use crate::n4a_owner_native::predict_external;
use crate::n4a_owner_native::{
    host_model, host_step, model_steps, predict_rows, recipe_archive, retrain_request,
    transform_rows, ModelFile, ModelSource, NativeActionError,
};
use crate::open_results::OpenResults;
use crate::pipeline_uncertainty as uncertainty;
use crate::pipeline_workflow as workflow;
use crate::pipeline_workflow::fold_answers::{keeps_folds, need_final_model, without_folds};
use crate::run_states::beside;
use crate::runs::RunError;

#[derive(Clone)]
pub struct OpenModel(Kind, Origin);

/// What the file of a model takes beside its fitted state.
#[derive(Clone, Default)]
struct Origin {
    /// The file that the model was read from, with the parts that it holds already.
    file: Option<Arc<OwnedN4a>>,
    /// The results that have this model, and its id there.
    results: Option<(String, OpenResults)>,
}

#[derive(Clone)]
enum Kind {
    /// The record of a run with one fitted model, and the bytes of its states.
    Run(Arc<Value>, Arc<StatesBeside>),
    Fit(Arc<OwnedN4a>),
    /// An `.onnx`.
    #[cfg(not(target_arch = "wasm32"))]
    External(Arc<Vec<u8>>),
}

/// What a training on new rows gives.
pub enum Retrained {
    /// Another run of the recipe, with its folds.
    Run(OpenResults),
    /// A model fitted once, and what its fit says to the user.
    Model(OpenModel, Vec<String>),
}

impl OpenModel {
    /// `record` is a record of a run. Its states are in `states`, or as texts in the record.
    pub(crate) fn of_run(record: Value, states: &StatesBeside) -> Self {
        let named = record["states"].as_object().into_iter().flatten();
        let own = named.filter_map(|(name, _)| Some((name.clone(), states.get(name)?.clone())));
        let own = Arc::new(own.collect());
        Self(Kind::Run(Arc::new(record), own), Origin::default())
    }

    /// The model of a file, or the one of a folder of results with this id. Without an id, a
    /// folder gives the model that `best` predicts with.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path, id: Option<&str>) -> Result<Self, String> {
        if path.is_dir() {
            return OpenResults::open(path)?.model(id);
        }
        if let Some(name) = crate::methods::file_host::own_language(path) {
            return Err(format!("{}: {name} predicts with this file alone. Every language can write its path as a step of a recipe, when it finds the program of {name}", path.display()));
        }
        match (model_contents::run_above(path), id) {
            // A file in the folder of its run has the results beside it.
            (Some((run, own)), None) => OpenResults::open(run)?.model(Some(&own)),
            _ => OpenResults::open(path)?.model(id),
        }
    }

    /// The model of the bytes of a file, see [`Self::of_file`].
    pub fn of_bytes(bytes: Vec<u8>, node: Option<&str>, name: &str) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        if crate::n4a_owner_native::is_external_model(&bytes) {
            // It opens, so that a prediction can use it.
            crate::methods::file_host::ModelBytes::open(bytes.clone())?;
            return Ok(Self(Kind::External(Arc::new(bytes)), Origin::default()));
        }
        let budget = N4aMemoryBudget::host_allocator();
        let file = crate::n4a::open_owned_n4a_bytes(bytes.into(), budget);
        let file = file.map_err(|error| error.for_file(name).to_string())?;
        Self::of_file(Arc::new(file), node, name)
    }

    /// The model of a file, for a message with its `name`. `node` is a model inside it: a base of
    /// a stack.
    pub(crate) fn of_file(
        file: Arc<OwnedN4a>,
        node: Option<&str>,
        name: &str,
    ) -> Result<Self, String> {
        let (record, states) = beside(Vec::new(), || {
            let record = ModelFile::load(&*file, name).map_err(|error| error.to_string())?;
            match node {
                Some(node) => crate::run_output::with_output(&record, node),
                None => Ok(record),
            }
        });
        let record = record?;
        Ok(match record["kind"] == "fit" {
            true => Self(Kind::Fit(file), Origin::default()),
            false => {
                let mut model = Self::of_run(record, &states);
                // The file of a stack is not the one of its base.
                model.1.file = node.is_none().then_some(file);
                model
            }
        })
    }

    /// `run` or `fit` for a model of nirs4all, `onnx` for the one of another program.
    pub fn kind(&self) -> &'static str {
        match &self.0 {
            Kind::Run(..) => "run",
            Kind::Fit(_) => "fit",
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => "onnx",
        }
    }

    /// What a language shows of the model without opening its states.
    pub fn facts(&self) -> Value {
        match &self.0 {
            Kind::Run(record, _) => {
                json!({"kind": "run", "name": crate::run_output::model_name(record),
                "config": record["config"], "class_names": classes(record)})
            }
            _ => json!({"kind": self.kind()}),
        }
    }

    /// The record of a run for `call`, whose states [`crate::run_states`] finds.
    fn on_record<T>(&self, what: &str, call: impl FnOnce(&Value) -> T) -> Result<T, String> {
        let Kind::Run(record, states) = &self.0 else {
            return Err(match &self.0 {
                #[cfg(not(target_arch = "wasm32"))]
                Kind::External(_) => {
                    "an `.onnx` model has no steps of nirs4all: use it as a step of a recipe".into()
                }
                _ => format!("`{what}` needs a model of a run with folds"),
            });
        };
        Ok(beside(states.values().cloned().collect(), || call(record)).0)
    }

    /// `call` on a request with the record of this model as its `model`.
    fn ask<T>(
        &self,
        what: &str,
        request: Value,
        call: impl FnOnce(&Value) -> Result<T, RunError>,
    ) -> Result<T, RunError> {
        crate::n4a_owner_native::model_fields(what, &request)?;
        self.on_record(what, |record| {
            if what != "predict" {
                need_final_model(record, what)?;
            }
            let mut request = request;
            request["model"] = record.clone();
            call(&request)
        })?
    }

    /// Predict the rows of `request`: a `dataset`, or `x` with its names. `x` can stand beside it.
    /// `predictor` is `refit`, `average`, `weighted_average` or the name of a fold.
    pub fn predict(
        &self,
        mut request: Value,
        x: Option<NumericMatrix>,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, RunError> {
        if !matches!(self.0, Kind::Run(..)) {
            if let Some(name) = workflow::asked_predictor(&request)?.filter(|name| *name != "refit") {
                return Err(format!("this model was fitted once and has no folds: leave `predictor` out, which is `{name}`").into());
            }
            request.as_object_mut().and_then(|fields| fields.shift_remove("predictor"));
        }
        match &self.0 {
            Kind::Run(..) => self.ask("predict", request, |request| match x {
                Some(x) => Ok(workflow::predict_pipeline_matrix(
                    request, x, library, run_id,
                )?),
                None => Ok(workflow::predict(request, library, run_id)?),
            }),
            Kind::Fit(file) => {
                let request = with_rows(request, x);
                let answer = predict_rows(file, &request, library, run_id);
                Ok(answer.map_err(|error| error.to_string())?)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(bytes) => Ok(predict_external(bytes.to_vec(), &with_rows(request, x))?),
        }
    }

    /// The answer of [`Self::predict`] as results: one model with its predictions, and their scores
    /// when the dataset has measured values.
    pub fn predictions(
        &self,
        request: Value,
        x: Option<NumericMatrix>,
        library: &Path,
        run_id: &str,
    ) -> Result<OpenResults, RunError> {
        // The names and the measured values of the rows, without their matrix.
        let mut rows = json!({"metadata": request["metadata"]});
        if let Some(given) = request["dataset"].as_object() {
            let of_run = given.iter().filter(|(name, _)| *name != "dataset");
            rows["dataset"] = of_run
                .map(|(name, one)| (name.clone(), one.clone()))
                .collect();
            let data = request["dataset"]["dataset"]
                .as_object()
                .into_iter()
                .flatten();
            let data = data.filter(|(name, _)| *name != "sources");
            rows["dataset"]["dataset"] = data
                .map(|(name, one)| (name.clone(), one.clone()))
                .collect();
        }
        let answer = self.predict(request, x, library, run_id)?;
        let run =
            (self.1.results.as_ref()).and_then(|(id, results)| Some((id, results.run_of(id)?)));
        let model = run.as_ref().and_then(|(id, run)| {
            let mut models = run.models.iter();
            models.find(|model| model.id == **id).cloned()
        });
        let run = run.map(|(_, run)| run);
        let predicting = given_results::Predicting {
            model,
            joins_scans: match &run {
                Some(run) => run.run.joins_scans.clone(),
                None => given_results::scan_rule(&rows["dataset"]["aggregate"]),
            },
            run: run.as_deref(),
        };
        let store = given_results::of_answer(&answer, &rows, predicting)?;
        Ok(OpenResults::of_predictions(store))
    }

    /// See [`workflow::training_columns`]; `request` has the sources `given`.
    pub fn training_columns(&self, mut request: Value) -> Result<Value, String> {
        request["model"] = match &self.0 {
            Kind::Run(record, _) => Value::clone(record),
            Kind::Fit(file) => ModelFile::load(&**file, "").map_err(|error| error.to_string())?,
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => return Err("an `.onnx` model does not name its columns".into()),
        };
        workflow::training_columns(&request)
    }

    /// The rows of `request` after the fitted steps, as for [`Self::predict`]. `step` names one.
    pub fn transform(
        &self,
        request: Value,
        x: Option<NumericMatrix>,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, RunError> {
        if let Kind::Fit(file) = &self.0 {
            let answer = transform_rows(file, with_rows(request, x), library, run_id);
            return Ok(answer.map_err(|error| error.to_string())?);
        }
        self.ask("transform", request, |request| match x {
            Some(x) => Ok(workflow::transform_pipeline_matrix(
                request, x, library, run_id,
            )?),
            None => Ok(workflow::transform(request, library, run_id)?),
        })
    }

    pub fn explain(&self, request: Value, library: &Path, run_id: &str) -> Result<Value, RunError> {
        self.ask("explain", request, |request| {
            Ok(workflow::explain(request, library, run_id)?)
        })
    }

    /// Whether the run of this model trained on `dataset`, the record of a dataset.
    pub fn trained_on(&self, dataset: &Value) -> Result<bool, String> {
        let known = self.on_record("trained_on", |record| {
            workflow::of_record(record).map(str::to_owned)
        })?;
        // The file of a model leaves it in its results.
        let of_run = || {
            let (id, results) = self.1.results.as_ref()?;
            let known = results.run_of(id)?.run.dataset_id.clone();
            (!known.is_empty()).then_some(known)
        };
        let known = known.or_else(of_run);
        workflow::is_dataset(known.as_deref(), dataset)
    }

    /// Train again on the `dataset` of `request`, which has also `mode`, `new_model` and
    /// `random_state`.
    pub fn retrain(
        &self,
        mut request: Value,
        library: &Path,
        run_id: &str,
    ) -> Result<Retrained, RunError> {
        self.need_final_model("retrain")?;
        let failed = |error: NativeActionError| error.to_string();
        let full = request["mode"] == "full";
        let made = match &self.0 {
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => {
                let text = "nirs4all does not train an `.onnx` model again";
                return Err(text.into());
            }
            Kind::Fit(file) => {
                retrain_request(Some(file), &request, library, run_id).map_err(failed)?
            }
            Kind::Run(record, states) if full => {
                let given = states.values().cloned().collect();
                request["model"] = (**record).clone();
                let (output, made) = beside(given, || workflow::retrain(request, library, run_id));
                return Ok(Retrained::Run(OpenResults::of_run(output?, made)));
            }
            Kind::Run(record, states) => {
                let given = states.values().cloned().collect();
                request["model"] = (**record).clone();
                let made = beside(given, || retrain_request(None, &request, library, run_id)).0;
                made.map_err(failed)?
            }
        };
        let warnings = made.warnings.clone();
        let file = made.file().map_err(failed)?;
        Ok(Retrained::Model(
            Self(Kind::Fit(Arc::new(file)), Origin::default()),
            warnings,
        ))
    }

    /// Calibrate this model on the `dataset` of `request` with its `options`, or predict the
    /// dataset with a calibration: the one of the request, or the one of the file. With a
    /// `destination`, write the model with its calibration there.
    pub fn calibrate(
        &self,
        request: Value,
        destination: Option<&Path>,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        let request = serde_json::from_value::<uncertainty::ModelCalibration>(request);
        let request = request.map_err(|error| error.to_string())?;
        self.need_final_model("calibrate")?;
        let stored = request.options.is_none() && request.calibration.is_none();
        self.beside_states(|budget| {
            let at = self.at(stored || destination.is_some())?;
            uncertainty::calibrate_model(request, at, destination, library, run_id, budget)
        })
    }

    /// The report of the predictions of this model when its spectra change.
    pub fn robustness(
        &self,
        request: Value,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        self.need_final_model("robustness")?;
        let request = serde_json::from_value(request).map_err(|error| error.to_string())?;
        self.beside_states(|budget| {
            let at = self.at(self.1.file.is_some())?;
            crate::pipeline_robustness::model_robustness(request, at, library, run_id, budget)
        })
    }

    fn beside_states<T>(
        &self,
        call: impl FnOnce(N4aMemoryBudget) -> Result<T, String>,
    ) -> Result<T, String> {
        let states = match &self.0 {
            Kind::Run(_, states) => states.values().cloned().collect(),
            _ => Vec::new(),
        };
        beside(states, || call(N4aMemoryBudget::host_allocator())).0
    }

    /// This model as its file, or as its record when it has one.
    fn at(&self, as_file: bool) -> Result<uncertainty::ModelAt<'static>, String> {
        let origin = self.1.results.as_ref();
        let run = origin.and_then(|(id, results)| results.run_of(id));
        Ok(match &self.0 {
            Kind::Run(record, _) if !as_file => {
                uncertainty::ModelAt::Record((**record).clone(), run)
            }
            _ => uncertainty::ModelAt::File(self.file_with(false)?, run),
        })
    }

    /// This model with the results that it comes from, where it has the name `id`.
    pub(crate) fn with_results(mut self, id: String, results: OpenResults) -> Self {
        self.1.results = Some((id, results));
        self
    }

    /// The file of this model: the one that it was read from, or the one of its fit alone, which
    /// names no sample of the training.
    pub(crate) fn file(&self) -> Result<Arc<OwnedN4a>, String> {
        match (&self.0, &self.1.file) {
            (Kind::Fit(file), _) | (_, Some(file)) => Ok(file.clone()),
            #[cfg(not(target_arch = "wasm32"))]
            (Kind::External(_), _) => Err("this `.onnx` is its own file: copy it".into()),
            (Kind::Run(..), None) => {
                let budget = N4aMemoryBudget::host_allocator();
                let made = self.on_record("export", |record| recipe_archive(record, budget))?;
                Ok(Arc::new(made.map_err(|error| error.to_string())?))
            }
        }
    }

    /// [`Self::file`], with the fitted models of the folds that the run kept, or without them.
    pub(crate) fn file_with(&self, folds: bool) -> Result<Arc<OwnedN4a>, String> {
        match &self.0 {
            Kind::Run(record, _) if !folds && keeps_folds(record) => {
                let made = self.on_record("export", |record| {
                    need_final_model(record, "export").map_err(|why| {
                        format!("{why}, or add the part `folds` to `contents`")
                    })?;
                    let budget = N4aMemoryBudget::host_allocator();
                    let made = recipe_archive(&without_folds(record)?, budget);
                    made.map_err(|error| error.to_string())
                })?;
                Ok(Arc::new(made?))
            }
            _ => self.file(),
        }
    }

    fn need_final_model(&self, what: &str) -> Result<(), String> {
        match &self.0 {
            Kind::Run(record, _) => need_final_model(record, what),
            _ => Ok(()),
        }
    }

    /// The `.n4a` of this model. `contents` chooses its parts, as [`Contents`] reads them, and
    /// `files` are those of the user that they name.
    pub fn archive(&self, contents: &Contents, mut files: Vec<Given>) -> Result<OwnedN4a, String> {
        let folds = contents.has_fold_models();
        let file = self.file_with(folds)?;
        if let Some(origin) = self.1.file.as_ref().filter(|own| !Arc::ptr_eq(own, &file)) {
            // The new file has those that the user gave to the first one.
            files = model_contents::with_given(origin, files);
        }
        let Some((id, results)) = &self.1.results else {
            let extras = Extras {
                files,
                ..Extras::default()
            };
            return model_contents::archive(
                &file,
                &file.manifest().container_id,
                contents,
                &extras,
            );
        };
        let store = results.run_of(id);
        let refits = match contents.has_refits() {
            true => results.other_refits(id, folds)?,
            false => Vec::new(),
        };
        let extras = Extras {
            store: store.as_deref(),
            refits,
            files,
        };
        model_contents::archive(&file, id, contents, &extras)
    }

    /// The base of this stack at `node`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn base(&self, node: &str) -> Result<Self, String> {
        let origin = self.1.results.as_ref();
        let base = origin.and_then(|(id, results)| {
            let run = results.run_of(id)?;
            let whole = run.models.iter().find(|model| model.id == *id)?;
            let mut models = run.models.iter();
            let base = models.find(|model| model.node == node && model.variant == whole.variant)?;
            Some(results.model(Some(&base.id)))
        });
        base.ok_or_else(|| format!("this model has no base `{node}`"))?
    }

    /// Write [`Self::archive`] to `path`. The answer names the parts of the file, and its warnings
    /// say what the user has to know before the file leaves.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export(&self, path: &Path, contents: &Contents) -> Result<Value, String> {
        let made = self.archive(contents, contents.given()?)?;
        let mut receipt = model_contents::receipt(&made)?;
        crate::publication::publish_model(made.archive_bytes(), path)?;
        receipt["path"] = json!(path);
        Ok(receipt)
    }

    /// The steps before the model.
    pub fn steps(&self) -> Result<Vec<Value>, String> {
        match &self.0 {
            Kind::Fit(file) => model_steps(file).map_err(|error| error.to_string()),
            _ => self.on_record("steps", workflow::pipeline_steps::steps_of)?,
        }
    }

    /// The fitted object of the step `node`, see [`host_step`].
    pub fn fitted_step(&self, node: &str) -> Result<Option<StateBytes>, String> {
        let state = match &self.0 {
            Kind::Fit(file) => host_step(ModelSource::Archive(file), node),
            _ => self.on_record("fitted_step", |record| {
                need_final_model(record, "fitted_step").map_err(NativeActionError::Record)?;
                host_step(ModelSource::Run(record), node)
            })?,
        };
        state.map_err(|error| error.to_string())
    }

    /// The fitted model without the other steps, as the host of its operator stored it. `fold`
    /// names the model of one fold.
    pub fn fitted_model(&self, fold: Option<&str>) -> Result<StateBytes, String> {
        self.on_record("export_model", |record| host_model(record, fold))?
    }
}

/// `request` with the numbers of `x` inside: the files that answer alone read one record.
fn with_rows(mut request: Value, x: Option<NumericMatrix>) -> Value {
    if let Some(x) = x {
        let rows = x.values.chunks(x.cols.max(1));
        request["x"] = json!(rows.collect::<Vec<_>>());
    }
    request
}

/// The classes of the model of the record `run`, in the order of its probabilities: names, or numbers.
/// A regression has none. A model of several targets gives one list for each.
fn classes(run: &Value) -> Vec<Value> {
    let package = &run["package"];
    let output = package["output_bindings"]
        .as_array()
        .and_then(|all| all.last());
    let names = output.and_then(|output| output["class_labels"].as_array());
    let numbers = &package["template"]["campaign"]["metadata"]["class_values"];
    let whole = |number: &Value| match number.as_f64() {
        Some(value) if value.fract() == 0.0 && value.abs() < 2f64.powi(53) => json!(value as i64),
        _ => number.clone(),
    };
    let of_target = |(target, names): (usize, &Value)| match names.as_array() {
        Some(names) if !names.is_empty() => names.clone(),
        _ => numbers[target]
            .as_array()
            .into_iter()
            .flatten()
            .map(whole)
            .collect(),
    };
    let targets = names.into_iter().flatten().enumerate().map(of_target);
    let mut targets: Vec<Vec<Value>> = targets.collect();
    match targets.len() {
        0 => Vec::new(),
        1 => targets.remove(0),
        _ => targets.into_iter().map(Value::from).collect(),
    }
}
