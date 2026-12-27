//! Run the shared nirs4all scenarios through the public functions of the crate.
//!
//!   cargo test -p nirs4all --test conformance -- <output-dir>
//!
//! Reads each `<output-dir>/<id>/plan.json` and writes the observation next to it.
//! The owner JSON goes into the observation unchanged. Nothing is judged here: the
//! verifier of the pack does that. Start it with `run.sh`. `N4M_LIBRARY_PATH` names
//! the Methods library. Without an output directory, as in a plain `cargo test`,
//! there is nothing to run.

use std::path::{Path, PathBuf};

use nirs4all::dataset_read::read_dataset;
use nirs4all::io::core::public_dataset::dense_dataset_package;
use nirs4all::methods::configure_methods_runtime_for_source;
use nirs4all::methods::host::with_hosts;
use nirs4all::multimodal_workflow::{predict_multimodal, run_multimodal};
use nirs4all::n4a_native_package::load_native_predictor_package;
use nirs4all::pipeline_workflow::{pipeline_columns, predict_pipeline, run_pipeline};
use nirs4all::predict_methods_archive_v2_matrix_conformal_presentation_v2 as predict_calibrated;
use nirs4all::results::open_experiment_results;
use nirs4all::{conformal, tuning, DenseRegressionPreprocessing, LoadedNativePackage};
use nirs4all::{
    predict_tuning_archive_v2_matrix, MethodsArchiveMatrixPredictRequest as MatrixRequest,
};
use nirs4all::{ClassLabel, N4mRolePipeline, RolePredictions, RoleTarget};
use serde_json::{json, Value};
use support::{command, read, typed, Result};

mod support;

/// The documents `fit`, `replay` and `retrain`; `null` for an operation that did not run.
type Observed = [Value; 3];

const HOST: &str = "rust";
const SOURCE: &str = "spectra";
const RUN: &str = "run:conformance";

/// One scenario: its plan, its folder and the Methods library.
struct Scenario<'a> {
    plan: &'a Value,
    work: &'a Path,
    library: &'a Path,
}

/// A token `{"class": "n4m:<method_id>", "params": {...}}` as a step of a native recipe.
fn step(role: &str, token: &Value) -> Result<Value> {
    let class = token["class"].as_str().unwrap_or_default();
    let method = class.strip_prefix("n4m:");
    let method = method.ok_or("the Rust SDK has no public function for this recipe")?;
    let params = token.get("params").cloned().unwrap_or(json!({}));
    Ok(json!({"method_id": method, "role": role, "params": params}))
}

fn ask_workspace(folder: &Path, operation: &Value) -> Result<Value> {
    let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
    let mut answer = nirs4all::native_workspace::execute(folder, &request.to_string(), None)?;
    Ok(answer["result"].take())
}

/// The dataset record of a document `{"sample_ids", "x", "y"}`; `folds` validates each row once.
fn record(data: &Value, partition: &str, folds: &Value) -> Value {
    let ids = data["sample_ids"].as_array().cloned().unwrap_or_default();
    let (rows, labelled) = (ids.len(), !data["y"].is_null());
    let folds = folds["folds"].as_array().cloned().unwrap_or_default();
    let holds = |fold: &&Value, id| {
        let held = fold["validation_sample_ids"].as_array();
        held.is_some_and(|held| held.contains(id))
    };
    let fold_of = |id| {
        let fold = folds.iter().find(|fold| holds(fold, id));
        fold.map(|fold| &fold["fold_id"])
    };
    json!({"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": ids.iter().map(fold_of).collect::<Vec<_>>(),
        "dataset": {"schema": "nirs4all.multimodal-dataset", "schema_version": 1,
            "name": "scenario", "sample_ids": ids, "groups": null,
            "sources": [{"name": SOURCE, "sample_ids": ids, "feature_names": null,
                "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
                "axis_units": {}, "axis_coordinates": {},
                "array": {"dtype": "float64", "values": data["x"],
                    "shape": [rows, data["x"][0].as_array().map_or(0, Vec::len)]}}],
            "target_names": if labelled { json!(["y"]) } else { json!([]) },
            "y": labelled.then(|| json!({"dtype": "float64", "shape": [rows], "values": data["y"]})),
            "partitions": {"dtype": "<U5", "shape": [rows], "values": vec![partition; rows]}}})
}

/// The out-of-fold values of a training. Each row is validated once, so its average is
/// the value of its fold.
fn host_fit(outcome: &Value, folds: &Value) -> Value {
    let average = &outcome["oof_averages"][0]["predictions"];
    let ids = average["unit_ids"].as_array().into_iter().flatten();
    let values = average["values"].as_array().into_iter().flatten();
    let rows: Vec<_> = ids
        .zip(values)
        .map(|(id, row)| (&id["id"], &row[0]))
        .collect();
    let block = |held: Option<&Vec<Value>>| {
        let rows = rows
            .iter()
            .filter(|(id, _)| held.is_none_or(|held| held.contains(id)));
        let (ids, values): (Vec<_>, Vec<_>) = rows.copied().unzip();
        json!({"sample_ids": ids, "values": values})
    };
    let folds = folds["folds"].as_array().into_iter().flatten().map(|fold| {
        let mut held = block(fold["validation_sample_ids"].as_array());
        held["fold_id"] = fold["fold_id"].clone();
        held
    });
    let score = &outcome["execution_bundle"]["selections"]["selection:rmse"]["selected_score"];
    json!({"folds": folds.collect::<Vec<_>>(), "average": block(None), "rmse": score})
}

impl Scenario<'_> {
    fn runs(&self, operation: &str) -> bool {
        let operations = self.plan["operations"].as_array();
        operations.is_some_and(|list| list.iter().any(|name| name == operation))
    }

    /// The content of an input file; `null` when the scenario does not declare it.
    fn input(&self, key: &str) -> Result<Value> {
        let path = self.plan[key].as_str();
        path.map_or(Ok(Value::Null), |path| read(Path::new(path)))
    }

    /// The dataset record, read from the files of the scenario when it has some.
    fn dataset(&self) -> Result<Value> {
        let files = &self.plan["dataset_files"];
        if files.is_null() {
            return self.input("data");
        }
        let (mut item, _) = read_dataset(json!({"input": files}))?;
        Ok(item["dataset"].take())
    }

    fn file(&self, suffix: &str) -> PathBuf {
        self.work.join(format!("{HOST}.{suffix}"))
    }

    /// Export, load, retrain and predict one fitted model of a native pipeline.
    fn replay(
        &self,
        fit: Value,
        family: &str,
        mut query: Value,
        predict: fn(&Value, &Path, &str) -> std::result::Result<Value, String>,
    ) -> Result<Observed> {
        let (mut model, mut replay, mut retrain) = (fit.clone(), Value::Null, Value::Null);
        if self.runs("export") {
            let path = self.file("model.json");
            let flags = json!({"destination": path});
            command(&format!("{family}-export"), &model, &flags)?;
            model = command(&format!("{family}-load"), &read(&path)?, &json!({}))?;
        }
        if self.runs("retrain") {
            let mut input = json!({"model": model, "dataset": self.input("retrain_data")?});
            if !self.plan["operands"].is_null() {
                input["operands"] = self.input("operands")?;
            }
            let flags = json!({"methods-library": self.library, "run-id": RUN});
            retrain = command(&format!("{family}-retrain"), &input, &flags)?;
        }
        if self.runs("predict") {
            query["model"] = model;
            replay = predict(&query, self.library, RUN)?;
        }
        Ok([fit, replay, retrain])
    }

    /// The recipe of the scenario, read from its file when it has one.
    fn recipe(&self) -> Result<Value> {
        Ok(match self.plan["recipe_file"].as_str() {
            Some(path) => nirs4all::load_pipeline_definition_str(&std::fs::read_to_string(path)?)?,
            None => self.plan["recipe"].clone(),
        })
    }

    fn native(&self, recipe: &str) -> Result<Observed> {
        let mut request = json!({"dataset": self.dataset()?, (recipe): self.recipe()?});
        if !self.plan["operands"].is_null() {
            request["operands"] = self.input("operands")?;
        }
        if !self.plan["folds"].is_null() {
            request["folds"] = self.input("folds")?["folds"].take();
        }
        let shared = self.runs("workspace");
        let own = self.file("workspace");
        if shared {
            request["workspace"] = json!(own);
        }
        let fit = run_pipeline(&request, "", self.library, RUN)?;
        if shared {
            let recipe = json!({"name": "save_recipe", "recipe_id": "shared",
                "pipeline": self.plan["recipe"]});
            ask_workspace(&own, &recipe)?;
            return Ok([fit, self.read_workspaces()?, Value::Null]);
        }
        if !self.plan["query_record"].is_null() {
            let query = json!({"dataset": self.input("query_record")?});
            return self.replay(fit, "pipeline", query, predict_pipeline);
        }
        let rows = self.input("query")?;
        let mut query = json!({"x": rows["x"], "sample_ids": rows["sample_ids"]});
        if !rows["metadata"].is_null() {
            query["metadata"] = rows["metadata"].clone();
        }
        self.replay(fit, "pipeline", query, predict_pipeline)
    }

    /// What each workspace of the scenario holds, whichever language wrote it: its catalog,
    /// its run and its recipe.
    fn read_workspaces(&self) -> Result<Value> {
        let mut found = json!({});
        for entry in std::fs::read_dir(self.work)? {
            let folder = entry?.path();
            let name = folder.file_name().unwrap_or_default().to_string_lossy();
            let Some(writer) = name.strip_suffix(".workspace") else {
                continue;
            };
            let catalog = ask_workspace(&folder, &json!({"name": "list"}))?;
            let query = json!({"name": "query", "run_id": catalog["runs"][0]["run_id"]});
            let recipe = json!({"name": "read_recipe", "recipe_id": "shared"});
            found[writer] = json!({"results": ask_workspace(&folder, &query)?,
                "recipe": ask_workspace(&folder, &recipe)?, "catalog": catalog});
        }
        Ok(found)
    }

    /// A saved model that is retrained: `{"pipeline": [...], "retrain": options}`,
    /// with a list of options for several retrains in a row.
    fn host(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let retrains = match &recipe["retrain"] {
            Value::Null => {
                return Err("the Rust SDK has no public function for this recipe".into());
            }
            Value::Array(list) => list.clone(),
            one => vec![one.clone()],
        };
        configure_methods_runtime_for_source(self.library)?;
        let sha256 = nirs4all::methods_runtime_attestation()?
            .runtime
            .library_sha256;
        let runtime = json!({"run-id": RUN, "methods-library": self.library,
            "methods-library-sha256": sha256});
        let with = |extra: Value| {
            let mut flags = runtime.clone();
            let extra = extra.as_object().cloned().unwrap_or_default();
            flags.as_object_mut().unwrap().extend(extra);
            flags
        };
        let steps = recipe["pipeline"].as_array().into_iter().flatten();
        let steps = steps.map(|token| match token.get("model") {
            Some(model) => step("regressor", model),
            None => step("transformer", token),
        });
        let steps = steps.collect::<Result<Vec<_>>>()?;
        let steps = json!({"steps": steps, "candidates": [{}]});
        let (folds, file) = (self.input("folds")?, self.file("recipe.json"));
        std::fs::write(&file, steps.to_string())?;
        let mut archive = self.file("n4a");
        let made = with(
            json!({"archive": archive, "recipe": file, "source-id": SOURCE,
            "container-id": "container:first", "embed-training-record": "false"}),
        );
        let data = record(&self.input("data")?, "train", &folds);
        let mut report = command("n4a-produce", &data, &made)?;
        let fit = host_fit(&report["training_outcome"], &folds);

        let data = record(&self.input("retrain_data")?, "train", &Value::Null);
        for (position, options) in retrains.iter().enumerate() {
            let fresh = self.file(&format!("retrained.{position}.n4a"));
            let mut flags = with(json!({"archive": archive, "destination": fresh,
                "expected-archive-sha256": report["archive_sha256"], "mode": options["mode"],
                "container-id": "container:retrained", "embed-training-record": "false"}));
            if let Some(model) = options.get("new_model") {
                let file = self.file("step.json");
                std::fs::write(&file, step("regressor", model)?.to_string())?;
                flags["new-model"] = json!(file);
            }
            report = command("n4a-retrain", &data, &flags)?;
            archive = fresh;
        }
        let query = record(&self.input("query")?, "test", &Value::Null);
        let flags = with(
            json!({"archive": archive, "source-id": SOURCE, "partition": "test",
            "expected-archive-sha256": report["archive_sha256"],
            "entrypoint": "predict-external", "request-id": "predict:conformance"}),
        );
        let predicted = command("n4a-predict", &query, &flags)?;
        let values = predicted["values"].as_array().into_iter().flatten();
        let values: Vec<_> = values.map(|row| &row[0]).collect();
        let replay = json!({"sample_ids": predicted["sample_ids"], "values": values});
        Ok([fit, replay, Value::Null])
    }

    fn multimodal(&self) -> Result<Observed> {
        let mut request = self.plan["recipe"].clone();
        request["dataset"] = self.input("data")?;
        let fit = run_multimodal(&request, self.library, RUN)?;
        let query = json!({"dataset": self.input("query_record")?});
        self.replay(fit, "native-multimodal", query, predict_multimodal)
    }

    fn portable(&self) -> Result<Observed> {
        Ok([self.run_portable(self.recipe()?)?, Value::Null, Value::Null])
    }

    fn run_portable(&self, definition: Value) -> Result<Value> {
        let data = self.input("data")?;
        let request = json!({"schema_version": 1, "definition": definition, "dataset": data});
        Ok(nirs4all::portable_execution::run(&request, self.library)?)
    }

    /// Open, predict and retrain a file of an earlier release; each operation answers or refuses.
    fn saved_file(&self) -> Result<Observed> {
        let mut fit = json!({});
        for name in typed::<Vec<String>>(&self.plan["operations"])? {
            fit[&name] = match self.saved_operation(&name) {
                Ok(value) => json!({"status": "ok", "value": value}),
                Err(refusal) => json!({"status": "refused", "message": refusal.to_string()}),
            };
        }
        Ok([fit, Value::Null, Value::Null])
    }

    fn saved_operation(&self, name: &str) -> Result<Value> {
        let file = Path::new(self.plan["file"].as_str().ok_or("no saved file")?);
        let retrain = name == "retrain";
        match self.plan["kind"].as_str().unwrap_or_default() {
            "recipe" | "canonical" | "host" => self.saved_archive(name, file),
            "pipeline" => self.saved_model(name, file, "pipeline", predict_pipeline),
            "multimodal" => self.saved_model(name, file, "native-multimodal", predict_multimodal),
            "roles" => self.saved_roles(name, file),
            "experiment" => Ok(json!(open_experiment_results(file)?.native)),
            _ if retrain => {
                Err("the Rust SDK has no function that retrains a model of a workspace".into())
            }
            _ => self.saved_workspace(name, file),
        }
    }

    fn saved_archive(&self, name: &str, file: &Path) -> Result<Value> {
        let inspected = command("n4a-inspect", &Value::Null, &json!({"archive": file}))?;
        if name == "open" {
            return Ok(inspected);
        }
        if self.plan["kind"] == "recipe" {
            let folder = self.file("members");
            let flags = json!({"archive": file, "artifact": "recipe", "directory": folder});
            command("n4a-read", &Value::Null, &flags)?;
            return self.run_portable(read(&folder.join("member-000000.bin"))?);
        }
        configure_methods_runtime_for_source(self.library)?;
        let sha256 = nirs4all::methods_runtime_attestation()?
            .runtime
            .library_sha256;
        let mut flags = json!({"archive": file, "run-id": RUN, "methods-library": self.library,
            "methods-library-sha256": sha256,
            "expected-archive-sha256": inspected["readability"]["container_sha256"]});
        let (mut model, fresh) = (Value::Null, self.file("retrained.n4a"));
        if name == "retrain" {
            let mut retrain = flags.clone();
            retrain["input"] = self.plan["data"].clone();
            retrain["destination"] = json!(fresh);
            retrain["container-id"] = json!("container:retrained");
            retrain["embed-training-record"] = json!("false");
            model = command("n4a-retrain", &Value::Null, &retrain)?;
            flags["archive"] = json!(fresh);
            flags["expected-archive-sha256"] = model["archive_sha256"].clone();
        }
        flags["input"] = self.plan["query"].clone();
        flags["entrypoint"] = json!("predict-external");
        flags["source-id"] = json!(SOURCE);
        flags["partition"] = json!("test");
        flags["request-id"] = json!("predict:conformance");
        let prediction = command("n4a-predict", &Value::Null, &flags)?;
        Ok(json!({"model": model, "prediction": prediction}))
    }

    fn saved_model(
        &self,
        name: &str,
        file: &Path,
        family: &str,
        predict: fn(&Value, &Path, &str) -> std::result::Result<Value, String>,
    ) -> Result<Value> {
        let mut model = command(&format!("{family}-load"), &read(file)?, &json!({}))?;
        if name == "open" {
            return Ok(model);
        }
        if name == "retrain" {
            let input = json!({"model": model, "dataset": self.input("data")?});
            let flags = json!({"methods-library": self.library, "run-id": RUN});
            model = command(&format!("{family}-retrain"), &input, &flags)?;
        }
        let query = self.input("query")?;
        let request = match family {
            "pipeline" => {
                json!({"model": model, "x": query["x"], "sample_ids": query["sample_ids"]})
            }
            _ => json!({"model": model, "dataset": query}),
        };
        let prediction = predict(&request, self.library, RUN)?;
        Ok(json!({"model": model, "prediction": prediction}))
    }

    fn saved_roles(&self, name: &str, file: &Path) -> Result<Value> {
        configure_methods_runtime_for_source(self.library)?;
        let mut model = N4mRolePipeline::from_json(&std::fs::read_to_string(file)?)?;
        if name == "open" {
            return Ok(serde_json::from_str(&model.to_json(false)?)?);
        }
        if name == "retrain" {
            let data = self.input("data")?;
            let x: Vec<Vec<f64>> = typed(&data["x"])?;
            let labels = RoleTarget::Labels(typed(&data["y"])?);
            let (rows, cols) = (x.len(), x[0].len());
            let recipe = model.recipe().clone();
            model = N4mRolePipeline::fit_recipe(&recipe, &x.concat(), rows, cols, None, &labels)?;
        }
        let query = self.input("query")?;
        let x: Vec<Vec<f64>> = typed(&query["x"])?;
        let RolePredictions::Labels(labels) = model.predict(&x.concat(), x.len(), None)? else {
            return Err("the classifier lost its class names".into());
        };
        let values: Vec<Value> = labels
            .into_iter()
            .map(|label| match label {
                ClassLabel::Name(name) => json!(name),
                ClassLabel::Number(number) => json!(number),
            })
            .collect();
        Ok(json!({"sample_ids": query["sample_ids"], "values": values}))
    }

    fn saved_workspace(&self, name: &str, file: &Path) -> Result<Value> {
        let ask = |operation: Value| {
            let request = json!({"schema": "nirs4all.native-workspace.v1", "read_only": true,
                "operation": operation});
            nirs4all::native_workspace::execute(file, &request.to_string(), Some(self.library))
        };
        let run = &self.plan["run_id"];
        if name == "predict" {
            let query = self.input("query")?;
            return ask(json!({"name": "predict_matrix", "run_id": run,
                "x": query["x"], "sample_ids": query["sample_ids"]}));
        }
        let group = json!({"name": "read_record", "profile": "nirs4all.python.run-group.v1",
            "record_id": self.plan["interrupted_run_id"]});
        Ok(
            json!({"run": ask(json!({"name": "query", "run_id": run}))?, "interrupted": ask(group)?}),
        )
    }

    /// The prediction request of an archive for the rows of the query.
    fn matrix_request(&self, archive: &LoadedNativePackage) -> Result<MatrixRequest> {
        let query = self.input("query")?;
        let attested = nirs4all::methods_runtime_attestation()?;
        let output = &archive.predictor_package()?.output_bindings[0];
        Ok(MatrixRequest {
            sample_ids: typed(&query["sample_ids"])?,
            x: typed(&query["x"])?,
            expected_target_names: output.target_names.clone(),
            methods_library_path: self.library.into(),
            methods_library_sha256: attested.runtime.library_sha256,
            request_id: "predict:conformance".into(),
            outcome_id: "outcome:conformance:predict".into(),
            run_id: nirs4all::dag_ml::RunId::new(RUN)?,
            warnings: Vec::new(),
            diagnostics: Default::default(),
        })
    }

    fn tune(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let path = self.file("n4a");
        let outcome = tuning::run_dense_tuning(tuning::DenseTuningRequest {
            dataset: &dense_dataset_package(&self.input("data")?, SOURCE)?,
            source_id: SOURCE,
            trials: typed(&recipe["trials"])?,
            seed: typed(&recipe["seed"])?,
            sampler: typed(&json!("random"))?, // the default of the other SDKs
            metric: typed(&recipe["metric"])?,
            methods_library_path: self.library,
            checkpoint_archive: None,
            archive_path: &path,
            run_id: RUN,
        })?;
        let mut replay = Value::Null;
        if self.runs("predict") {
            let archive = load_native_predictor_package(&path)?;
            let request = self.matrix_request(&archive)?;
            replay = json!(predict_tuning_archive_v2_matrix(&archive, request)?);
        }
        Ok([json!(outcome.training), replay, Value::Null])
    }

    fn conformal(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let (model, calibrated) = (self.file("n4a"), self.file("calibrated.n4a"));
        nirs4all::run_dense_regression_workflow(nirs4all::DenseRegressionWorkflowRequest {
            dataset: &dense_dataset_package(&self.input("data")?, SOURCE)?,
            source_id: SOURCE,
            components: &typed::<Vec<u32>>(&recipe["components"])?,
            preprocessing: match recipe["preprocessing"].as_str() {
                Some("raw") => DenseRegressionPreprocessing::Raw,
                Some("snv_savgol") => DenseRegressionPreprocessing::SnvSavitzkyGolay,
                other => return Err(format!("unknown preprocessing {other:?}").into()),
            },
            methods_library_path: self.library,
            archive_path: &model,
            run_id: RUN,
        })?;
        let receipt = conformal::calibrate_archive(conformal::CalibrateArchiveRequest {
            model_archive: &model,
            calibration_record: &self.input("calibration")?,
            source_id: Some(SOURCE),
            methods_library_path: self.library,
            archive_path: &calibrated,
            run_id: RUN,
            coverages: typed(&recipe["coverages"])?,
            small_sample_policy: typed(&recipe["small_sample_policy"])?,
        })?;
        let mut fit = json!({"calibration": receipt});
        if self.runs("predict") {
            let archive = load_native_predictor_package(&calibrated)?;
            let request = self.matrix_request(&archive)?;
            fit["prediction"] = json!(predict_calibrated(&archive, request)?);
        }
        if self.runs("metrics") {
            let query = self.input("query")?;
            let labels: Vec<f64> = typed(&query["y"])?;
            let values: Vec<_> = labels.into_iter().map(|label| [label]).collect();
            let calibration = fit["calibration"]["calibration"].to_string();
            let intervals = fit["prediction"]["interval_block"].to_string();
            let metrics = |ids: &[String]| {
                let truth = json!({"sample_ids": ids, "values": values}).to_string();
                nirs4all::conformal_json::conformal_metrics_json(&calibration, &intervals, &truth)
            };
            let mut ids: Vec<String> = typed(&query["sample_ids"])?;
            fit["metrics"] = serde_json::from_str(&metrics(&ids)?)?;
            ids.reverse();
            let reversed = metrics(&ids).map_or_else(|refusal| refusal, |_| "accepted".into());
            fit["reversed_truth_refusal"] = json!(reversed);
        }
        Ok([fit, Value::Null, Value::Null])
    }

    fn conformal_rows(&self) -> Result<Observed> {
        let data = self.input("data")?;
        let call = |key: &str, rows: &Value, value: &Value| {
            conformal::conformal_request(&json!({"rows": rows, key: value}).to_string())
        };
        let fit = call("options", &data["calibration"], &self.plan["recipe"])?;
        let replay = call("calibration", &data["query"], &fit)?;
        Ok([fit, replay, Value::Null])
    }

    /// Read a file of a user: the recipe holds the other fields of the request.
    fn user_table(&self) -> Result<Observed> {
        let mut request = self.plan["recipe"].clone();
        request["input"] = self.plan["data"].clone();
        let (item, warnings) = read_dataset(request)?;
        let fit = json!({"dataset": item["dataset"], "warnings": warnings});
        Ok([fit, Value::Null, Value::Null])
    }

    fn observe(&self) -> Result<Observed> {
        match self.plan["route"].as_str().unwrap_or_default() {
            "native" => self.native("pipeline"),
            "native-stack" => self.native("stack"),
            "native-multimodal" => self.multimodal(),
            "native-tune" => self.tune(),
            "native-conformal" => self.conformal(),
            "conformal-rows" => self.conformal_rows(),
            "portable" => self.portable(),
            "archive" => self.saved_file(),
            "dataset" => self.user_table(),
            "columns" => {
                let answer = pipeline_columns(&self.plan["recipe"], "", self.library)?;
                Ok([answer, Value::Null, Value::Null])
            }
            // run_pipeline takes a fold list, for catalog models. This route asks for a model of the host.
            "fold-cv" => Err("the Rust SDK has no public function for a model of the host".into()),
            "host" => self.host(),
            route => Err(format!("unknown route {route}").into()),
        }
    }
}

fn main() -> Result<()> {
    // Cargo gives its test filters to every test program: only a folder is an output directory.
    let output = std::env::args_os().nth(1).map(PathBuf::from);
    let Some(output) = output.filter(|path| path.is_dir()) else {
        println!("SKIP: no output directory; see conformance/README.md");
        return Ok(());
    };
    let library = std::env::var_os("N4M_LIBRARY_PATH").ok_or("N4M_LIBRARY_PATH is required")?;
    let library = &std::fs::canonicalize(library)?;
    for entry in std::fs::read_dir(output)? {
        let work = &entry?.path();
        if !work.join("plan.json").is_file() {
            continue;
        }
        let plan = &read(&work.join("plan.json"))?;
        let scenario = Scenario {
            plan,
            work,
            library,
        };
        // A public API refusal is an observation.
        let observed = with_hosts(Vec::new(), || scenario.observe());
        let (status, message, [fit, replay, retrain]) = match observed {
            Ok(observed) => ("ok", String::new(), observed),
            Err(refusal) => ("refused", refusal.to_string(), Observed::default()),
        };
        let mut observation = json!({"schema": "nirs4all.test-observation.v0", "scenario": plan["id"],
            "host": HOST, "versions": {"nirs4all": env!("CARGO_PKG_VERSION")}, "status": status,
            "message": message, "fit": fit, "replay": replay, "retrain": retrain});
        if status == "ok" && !plan["dataset_files"].is_null() {
            observation["dataset"] = scenario.dataset()?;
        }
        std::fs::write(scenario.file("observation.json"), observation.to_string())?;
    }
    Ok(())
}
