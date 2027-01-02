//! A fitted model that a language holds: a refit of a run, a file that was fitted without folds, or
//! the file of another program. The same functions for all.
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{NodeId, StateBytes};
use nirs4all_io_core::dataset::CheckedDataset;
use serde_json::{json, Value};

use crate::given_results;
use crate::model_contents::{self, Contents, Extras, Given};
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
#[cfg(not(target_arch = "wasm32"))]
use crate::n4a_owner_native::predict_external;
use crate::n4a_owner_native::{
    host_model, host_step, model_fields, model_steps, predict_rows, recipe_archive,
    retrain_request, transform_rows, LoadedModel, ModelFile, ModelSource, NativeActionError,
};
use crate::open_results::OpenResults;
use crate::pipeline_uncertainty::{calibrate, ModelAt};
use crate::pipeline_workflow as workflow;
use crate::pipeline_workflow::dsl_pipeline::CLASS_VALUES;
use crate::pipeline_workflow::fold_answers::{keeps_folds, need_final_model, without_folds};
use crate::request::Request;
use crate::runs::RunError;
use crate::trained::Trained;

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
    /// A model of a run with folds.
    Run(Trained),
    /// A fit without folds, which is its file.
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
    pub(crate) fn of_run(model: Trained) -> Self {
        Self(Kind::Run(model), Origin::default())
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
        let loaded = ModelFile::load(&*file, name).map_err(|error| error.to_string())?;
        let LoadedModel::Run(model) = loaded else {
            return Ok(Self(Kind::Fit(file), Origin::default()));
        };
        let Some(node) = node else {
            let origin = Origin {
                file: Some(file),
                results: None,
            };
            return Ok(Self(Kind::Run(model), origin));
        };
        // The file of a stack is not the one of its base.
        let node = NodeId::new(node).map_err(|error| error.to_string())?;
        Ok(Self::of_run(model.with_output(&node)?))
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

    /// What a language shows of the model without opening its states. `id` and `node` are its name
    /// and its step in the results that it comes from.
    pub fn facts(&self) -> Value {
        let mut facts = match &self.0 {
            Kind::Run(model) => json!({
                "kind": "run", "name": model.name(), "config": &*model.config,
                "class_names": classes(model),
            }),
            _ => json!({"kind": self.kind()}),
        };
        if let Some((id, results)) = &self.1.results {
            let run = results.run_of(id);
            let mut models = run.iter().flat_map(|run| &run.models);
            let own = models.find(|model| model.id == *id);
            // The file of a transferred model holds no results.
            if let Some(own) = own {
                facts["id"] = json!(id);
                facts["node"] = json!(own.node);
            }
        }
        facts
    }

    /// The model of a run, which `what` needs.
    fn of_folds(&self, what: &str) -> Result<&Trained, String> {
        match &self.0 {
            Kind::Run(model) => Ok(model),
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => Err(
                "an `.onnx` model has no steps of nirs4all: use it as a step of a recipe".into(),
            ),
            Kind::Fit(_) => Err(format!("`{what}` needs a model of a run with folds")),
        }
    }

    /// The model of a run that learned from all the training rows, which `what` needs.
    fn final_model(&self, what: &str, request: &Request) -> Result<&Trained, String> {
        model_fields(what, &request.fields)?;
        let model = self.of_folds(what)?;
        need_final_model(model, what)?;
        Ok(model)
    }

    /// Predict the rows of `request`: a `dataset`, or a matrix with what names its rows.
    /// `predictor` is `refit`, `average`, `weighted_average` or the name of a fold.
    pub fn predict(
        &self,
        mut request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, RunError> {
        if !matches!(self.0, Kind::Run(_)) {
            let asked = workflow::asked_predictor(&request.fields)?;
            if let Some(name) = asked.filter(|name| *name != "refit") {
                return Err(format!("this model was fitted once and has no folds: leave `predictor` out, which is `{name}`").into());
            }
            if let Some(fields) = request.fields.as_object_mut() {
                fields.shift_remove("predictor");
            }
        }
        match &self.0 {
            Kind::Run(model) => {
                model_fields("predict", &request.fields)?;
                Ok(workflow::predict(model, &request, library, run_id)?)
            }
            Kind::Fit(file) => {
                let answer = predict_rows(file, &request, library, run_id);
                Ok(answer.map_err(|error| error.to_string())?)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(bytes) => Ok(predict_external(bytes.to_vec(), &request)?),
        }
    }

    /// The answer of [`Self::predict`] as results: one model with its predictions, and their scores
    /// when the dataset has measured values.
    pub fn predictions(
        &self,
        request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<OpenResults, RunError> {
        let rows = request.clone();
        let data = rows.datasets.given(&rows.fields["dataset"])?;
        let aggregate = data.and_then(|data| data.scans.aggregate.as_ref());
        let answer = self.predict(request, library, run_id)?;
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
                None => aggregate
                    .map(|asked| {
                        let names = answer["class_names"].as_array();
                        let classes = names.is_some_and(|names| !names.is_empty());
                        workflow::dsl_aggregation::scan_rule(asked, classes)
                    })
                    .transpose()?
                    .flatten(),
            },
            run: run.as_deref(),
        };
        let store = given_results::of_answer(&answer, &rows, predicting)?;
        Ok(OpenResults::of_predictions(store))
    }

    /// See [`workflow::training_columns`]; `request` has the sources `given`.
    pub fn training_columns(&self, request: &Request) -> Result<Value, String> {
        let model = match &self.0 {
            Kind::Run(model) => Some(model),
            Kind::Fit(_) => None,
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => return Err("an `.onnx` model does not name its columns".into()),
        };
        workflow::training_columns(model, request)
    }

    /// The rows of `request` after the fitted steps, as for [`Self::predict`]. `step` names one.
    pub fn transform(
        &self,
        request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, RunError> {
        if let Kind::Fit(file) = &self.0 {
            let answer = transform_rows(file, request, library, run_id);
            return Ok(answer.map_err(|error| error.to_string())?);
        }
        let model = self.final_model("transform", &request)?;
        Ok(workflow::transform(model, &request, library, run_id)?)
    }

    /// Explain the predictions of the rows of `request`, as for [`Self::predict`], with `options`.
    pub fn explain(
        &self,
        request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, RunError> {
        let model = self.final_model("explain", &request)?;
        Ok(workflow::explain(model, &request, library, run_id)?)
    }

    /// Whether the run of this model trained on `dataset`.
    pub fn trained_on(&self, dataset: &CheckedDataset) -> Result<bool, String> {
        workflow::trained_on(self.of_folds("trained_on")?, dataset)
    }

    /// Train again on the `dataset` of `request`, which has also `mode`, `new_model` and
    /// `random_state`.
    pub fn retrain(
        &self,
        request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<Retrained, RunError> {
        self.need_final_model("retrain")?;
        let failed = |error: NativeActionError| error.to_string();
        let source = match &self.0 {
            #[cfg(not(target_arch = "wasm32"))]
            Kind::External(_) => {
                let text = "nirs4all does not train an `.onnx` model again";
                return Err(text.into());
            }
            Kind::Run(model)
                if matches!(request.fields["mode"].as_str(), Some("full" | "model")) =>
            {
                let output = workflow::retrain(model, request, library, run_id)?;
                return Ok(Retrained::Run(OpenResults::of_run(output)));
            }
            Kind::Run(model) => ModelSource::Run(model),
            Kind::Fit(file) => ModelSource::Archive(file),
        };
        let made = retrain_request(source, &request, library, run_id).map_err(failed)?;
        let made = match made.run {
            Some(run) => return Ok(Retrained::Run(OpenResults::of_run(run))),
            None => made,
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
        request: Request,
        destination: Option<&Path>,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        self.need_final_model("calibrate")?;
        let asked = ["options", "calibration"];
        let stored = asked.iter().all(|name| request.fields[*name].is_null());
        let at = self.at(stored || destination.is_some())?;
        let budget = N4aMemoryBudget::host_allocator();
        calibrate(at, &request, destination, library, run_id, budget)
    }

    /// The report of the predictions of this model when its spectra change.
    pub fn robustness(
        &self,
        request: Request,
        library: &Path,
        run_id: &str,
    ) -> Result<Value, String> {
        self.need_final_model("robustness")?;
        let at = self.at(self.1.file.is_some())?;
        let budget = N4aMemoryBudget::host_allocator();
        crate::pipeline_robustness::robustness(at, &request, library, run_id, budget)
    }

    /// This model as its file, or as it is in memory.
    pub(crate) fn at(&self, as_file: bool) -> Result<ModelAt<'static>, String> {
        let origin = self.1.results.as_ref();
        let run = origin.and_then(|(id, results)| results.run_of(id));
        Ok(match &self.0 {
            Kind::Run(model) if !as_file => ModelAt::Trained(model.clone(), run),
            _ => ModelAt::File(self.file_with(false)?, run),
        })
    }

    /// This model with the results that it comes from, where it has the name `id`.
    pub(crate) fn with_results(mut self, id: String, results: OpenResults) -> Self {
        if let Kind::Run(model) = &mut self.0 {
            let run = results
                .run_of(&id)
                .map(|store| store.run.dataset_id.clone());
            model.dataset_id = run.filter(|known| !known.is_empty());
        }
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
            (Kind::Run(model), None) => written(model),
        }
    }

    /// [`Self::file`], with the fitted models of the folds that the run kept, or without them.
    pub(crate) fn file_with(&self, folds: bool) -> Result<Arc<OwnedN4a>, String> {
        match &self.0 {
            Kind::Run(model) if !folds && keeps_folds(model) => {
                need_final_model(model, "export")
                    .map_err(|why| format!("{why}, or add the part `folds` to `contents`"))?;
                written(&without_folds(model)?)
            }
            _ => self.file(),
        }
    }

    fn need_final_model(&self, what: &str) -> Result<(), String> {
        match &self.0 {
            Kind::Run(model) => need_final_model(model, what),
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

    /// Write [`Self::archive`] to the file of `path`, see [`model_path`]. The answer names the parts of the file, and its warnings
    /// say what the user has to know before the file leaves.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export(&self, path: &Path, contents: &Contents) -> Result<Value, String> {
        let path = model_path(path)?;
        let made = self.archive(contents, contents.given()?)?;
        let mut receipt = model_contents::receipt(&made)?;
        crate::publication::publish_model(made.archive_bytes(), &path)?;
        receipt["path"] = json!(path);
        Ok(receipt)
    }

    /// The steps before the model.
    pub fn steps(&self) -> Result<Vec<Value>, String> {
        match &self.0 {
            Kind::Fit(file) => model_steps(file).map_err(|error| error.to_string()),
            _ => workflow::pipeline_steps::steps_of(self.of_folds("steps")?),
        }
    }

    /// The fitted object of the step `node`, see [`host_step`].
    pub fn fitted_step(&self, node: &str) -> Result<Option<StateBytes>, String> {
        let state = match &self.0 {
            Kind::Fit(file) => host_step(ModelSource::Archive(file), node),
            _ => {
                let model = self.of_folds("fitted_step")?;
                need_final_model(model, "fitted_step")?;
                host_step(ModelSource::Run(model), node)
            }
        };
        state.map_err(|error| error.to_string())
    }

    /// The fitted model without the other steps, as the host of its operator stored it. `fold`
    /// names the model of one fold.
    pub fn fitted_model(&self, fold: Option<&str>) -> Result<StateBytes, String> {
        host_model(self.of_folds("export_model")?, fold)
    }
}

/// The file of an exported model: `model_v1.2` is `model_v1.2.n4a`. The suffix of another
/// format is refused, as the file would not hold what its name says.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn model_path(path: &Path) -> Result<std::path::PathBuf, String> {
    let name = path.file_name().and_then(|name| name.to_str());
    let name = name.ok_or("the destination of an export must name a file")?;
    if name.ends_with(".n4a") {
        return Ok(path.to_owned());
    }
    for suffix in [".n4a.py", ".pkl", ".pickle", ".joblib", ".onnx"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Err(format!(
                "an exported model is a `.n4a` file, and not a `{suffix}` file: write '{stem}.n4a'"
            ));
        }
    }
    Ok(path.with_file_name(format!("{name}.n4a")))
}

/// The file of a model of a run.
fn written(model: &Trained) -> Result<Arc<OwnedN4a>, String> {
    let made = recipe_archive(model, N4aMemoryBudget::host_allocator());
    made.map(Arc::new).map_err(|error| error.to_string())
}

/// The classes of a model, in the order of its probabilities: names, or numbers. A regression has
/// none. A model of several targets gives one list for each.
fn classes(model: &Trained) -> Vec<Value> {
    let package = model.package().ok();
    let Some((package, output)) = package.and_then(|own| Some((own, own.output_bindings.last()?)))
    else {
        return Vec::new();
    };
    let numbers = package.template.campaign.metadata.get(CLASS_VALUES);
    let whole = |number: &Value| match number.as_f64() {
        Some(value) if value.fract() == 0.0 && value.abs() < 2f64.powi(53) => json!(value as i64),
        _ => number.clone(),
    };
    let of_target = |(target, names): (usize, &Vec<String>)| {
        if !names.is_empty() {
            return names.iter().map(|name| json!(name)).collect::<Vec<_>>();
        }
        let numbers = numbers.and_then(|all| all[target].as_array());
        numbers.into_iter().flatten().map(whole).collect()
    };
    let mut targets = output.class_labels.iter().enumerate().map(of_target);
    match output.class_labels.len() {
        1 => targets.next().unwrap_or_default(),
        _ => targets.map(Value::from).collect(),
    }
}
