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

use nirs4all::conformal;
use nirs4all::dataset_read::read_dataset;
use nirs4all::methods::configure_methods_runtime_for_source;
use nirs4all::methods::host::with_hosts;
use nirs4all::multimodal_workflow::{predict_multimodal, run_multimodal};
use nirs4all::pipeline_workflow::{pipeline_columns, predict, run};
use nirs4all::results::open_experiment_results;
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

fn ask_workspace(folder: &Path, operation: &Value) -> Result<Value> {
    let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
    let mut answer = nirs4all::native_workspace::execute(folder, &request.to_string(), None)?;
    Ok(answer["result"].take())
}

/// Read the arrays of a host scenario with the same IO request as the other SDKs.
fn arrays(data: &Value) -> Result<Value> {
    let mut rows = json!({"sample_ids": data["sample_ids"], "targets": [data["y"]]});
    for key in ["metadata", "aggregate"] {
        if let Some(value) = data.get(key) {
            rows[key] = value.clone();
        }
    }
    if let Some(train) = data["train_rows"].as_u64() {
        let ids = data["sample_ids"].as_array().unwrap();
        rows["partitions"] = ids
            .iter()
            .enumerate()
            .map(|(i, _)| json!(if i < train as usize { "train" } else { "test" }))
            .collect();
    }
    let (item, _) = read_dataset(json!({"rows": rows, "matrices": [data["x"]]}))?;
    Ok(item)
}

/// Keep each visit to a validation row and the average that Core scored.
fn host_fit(results: &Value, declared: &Value) -> Result<Value> {
    let best = nirs4all::results(results, &json!({"name": "best"}))?;
    let cv = &best[0]["cv"];
    let filters =
        json!({"partition": "val", "variant_id": cv["variant_id"], "model_name": cv["model_name"]});
    let query = json!({"name": "query", "filters": filters, "arrays": true});
    let rows = nirs4all::results(results, &query)?;
    let block = |row: &Value| json!({"sample_ids": row["sample_ids"], "values": row["y_pred"]});
    let mut folds = Vec::new();
    for fold in declared.as_array().unwrap() {
        let row = rows.iter().find(|row| row["fold_id"] == fold["fold_id"]);
        let row = row.ok_or("no validation row for the declared fold")?;
        let mut part = block(row);
        part["fold_id"] = row["fold_id"].clone();
        folds.push(part);
    }
    Ok(json!({"folds": folds, "average": block(cv), "rmse": cv["val_score"]}))
}

/// The command of an operation. The ones of a recipe have the names of the public functions.
fn named(family: &str, operation: &str) -> String {
    match (family, operation) {
        ("pipeline", "load") => "load_model".into(),
        ("pipeline", operation) => operation.into(),
        _ => format!("{family}-{operation}"),
    }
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
            command(&named(family, "export"), &model, &flags)?;
            model = command(&named(family, "load"), &read(&path)?, &json!({}))?;
        }
        if self.runs("retrain") {
            let mut input = json!({"model": model, "dataset": self.input("retrain_data")?});
            if !self.plan["operands"].is_null() {
                input["operands"] = self.input("operands")?;
            }
            let flags = json!({"methods-library": self.library, "run-id": RUN});
            if !self.plan["folds"].is_null() {
                input["folds"] = self.input("folds")?["folds"].take();
            }
            if let Some(options) = self.plan["recipe"]["retrain"].as_object() {
                input.as_object_mut().unwrap().extend(options.clone());
            }
            retrain = command(&named(family, "retrain"), &input, &flags)?;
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
        if self.runs("stale") {
            let root = self.file("workspace");
            let opened = nirs4all::create_workspace(&root, "shared")?;
            let save = json!({"name":"save_recipe","recipe_id":"a","pipeline":self.recipe()?});
            ask_workspace(&root, &save)?;
            let request = json!({"schema":"nirs4all.native-workspace.v1",
                "opened_revision":opened["revision"],"expected_workspace_id":opened["workspace_id"],
                "operation":{"name":"remove_recipe","recipe_id":"a"}});
            nirs4all::native_workspace::execute(&root, &request.to_string(), None)?;
            return Ok([Value::Null, Value::Null, Value::Null]);
        }
        let mut request = json!({"dataset": self.dataset()?, (recipe): self.recipe()?});
        if !self.plan["operands"].is_null() {
            request["operands"] = self.input("operands")?;
        }
        if !self.plan["folds"].is_null() {
            request["folds"] = self.input("folds")?["folds"].take();
        }
        if let Some(count) = request[recipe]["datasets"].as_u64() {
            let mut batch = request[recipe]["run"].take();
            batch["pipeline"] = request[recipe]["pipeline"].take();
            batch["datasets"] = vec![json!({"dataset": request["dataset"]}); count as usize].into();
            let fit = run(&batch, "", self.library, RUN)?;
            if self.runs("models") {
                let read = |name| nirs4all::read_run::read_run(&fit, &json!({"name":name}));
                let best = read("best")?[0].take();
                let keys: Vec<_> = read("models")?
                    .into_iter()
                    .map(|mut row| row["model_key"].take())
                    .collect();
                let diagram = command(
                    "chart",
                    &json!({"chart":"pipeline_diagram","result":fit,"dataset":self.plan["recipe"]["chart_dataset"]}),
                    &json!({}),
                )?;
                let summary = json!({"keys":keys,"test_missing":best["final"]["test_score"].is_null(),
                    "cv":best["cv"]["rank_score"],"diagram":diagram});
                return Ok([fit, summary, Value::Null]);
            }
            if self.runs("winner") {
                let file = self.file("winner.json");
                command("export", &fit, &json!({"destination":file}))?;
                return Ok([json!({"runs":[read(&file)?]}), Value::Null, Value::Null]);
            }
            return Ok([fit, Value::Null, Value::Null]);
        }
        let shared = self.runs("workspace");
        let own = self.file("workspace");
        if shared {
            request["workspace"] = json!(own);
        }
        if self.runs("preview") {
            let input = json!({"chart":"folds", "dataset": request["dataset"], "options":{"pipeline":request[recipe]}});
            let chart = command("chart", &input, &json!({"methods-library":self.library}))?;
            return Ok([run(&request, "", self.library, RUN)?, chart, Value::Null]);
        }
        let fit = run(&request, "", self.library, RUN)?;
        let flags = json!({"methods-library":self.library, "run-id":RUN});
        if self.runs("second_names") {
            command(
                "transform",
                &json!({"model":fit, "dataset":request["dataset"], "sample_ids":["extra"]}),
                &flags,
            )?;
        }
        if self.runs("replacement") {
            command(
                "retrain",
                &json!({"model":fit,"dataset":request["dataset"],"new_model":request[recipe]["dsl"][0]}),
                &flags,
            )?;
        }
        if self.runs("renamed") || self.runs("experiment") {
            let path = if self.runs("experiment") {
                let folder = self.file("experiment");
                nirs4all::results::save_run(&fit, &folder)?;
                folder
            } else {
                let path = self.file("model.n4a");
                command("export", &fit, &json!({"destination":path}))?;
                let renamed = self.file("model.json");
                std::fs::rename(path, &renamed)?;
                renamed
            };
            let loaded = command("load_model", &Value::Null, &json!({"archive":path}))?;
            return self.replay(loaded, "pipeline", self.input("query")?, predict);
        }
        if self.runs("extra_field") {
            let input = json!({"model": fit, "dataset": request["dataset"], "extra": true});
            command(
                "retrain",
                &input,
                &json!({"methods-library":self.library, "run-id":RUN}),
            )?;
        }
        if self.runs("changed_model") {
            let folder = self.file("experiment");
            nirs4all::results::save_run(&fit, &folder)?;
            std::fs::write(folder.join("model.n4a"), b"changed")?;
            open_experiment_results(folder)?;
        }
        if shared {
            let recipe = json!({"name": "save_recipe", "recipe_id": "shared",
                "pipeline": self.plan["recipe"]});
            ask_workspace(&own, &recipe)?;
            return Ok([fit, self.read_workspaces()?, Value::Null]);
        }
        if !self.plan["query_record"].is_null() {
            let query = json!({"dataset": self.input("query_record")?});
            return self.replay(fit, "pipeline", query, predict);
        }
        let rows = self.input("query")?;
        let mut query = json!({"x": rows["x"], "sample_ids": rows["sample_ids"]});
        if !rows["metadata"].is_null() {
            query["metadata"] = rows["metadata"].clone();
        }
        self.replay(fit, "pipeline", query, predict)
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

    /// A recipe of the user or a single Methods model on a list of folds.
    fn host(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let data = self.input("data")?;
        let mut request = if let Some(view) = recipe.get("dataset_view") {
            use nirs4all::io::core::{
                dataset_item::{dataset_item, declared_rows},
                dataset_view::DatasetView,
            };
            let rows = json!({"sample_ids":data["sample_ids"],"targets":[data["y"]]});
            let mut read = declared_rows(
                rows.as_object().unwrap().clone(),
                serde_json::from_value(json!([data["x"]])).unwrap(),
            )?;
            let (mut table, _) = DatasetView::new(read.rows)?;
            table.change("add_metadata", json!({"columns":data["metadata"]}))?;
            table.change("declare", json!({"repetition":view["column"]}))?;
            let key = view["column"].as_str().unwrap();
            let selected = table.ask("rows", &json!({"selector":{(key):view["value"]}}))?;
            if selected["sample"] != view["samples"] {
                return Err("Different sample ids".into());
            }
            read.rows = table.declared().clone();
            dataset_item(read)?.item
        } else {
            arrays(&data)?
        };
        let folds = self.input("folds")?["folds"].take();
        let steps = match recipe["method_id"].as_str() {
            Some(id) => {
                json!([{"model": {"class": format!("n4m:{id}"), "params": recipe["params"]}}])
            }
            None => recipe["pipeline"].clone(),
        };
        if !steps
            .as_array()
            .unwrap()
            .iter()
            .any(|step| step.get("split").is_some())
        {
            request["folds"] = folds.clone();
        }
        request["pipeline"] = steps;
        if let Some(options) = recipe["run"].as_object() {
            request.as_object_mut().unwrap().extend(options.clone());
        }
        let run = run(&request, "", self.library, RUN)?;
        let fit = host_fit(&run["results"], &folds)?;
        if !self.runs("export") {
            return Ok([fit, Value::Null, Value::Null]);
        }
        let file = self.file("n4a");
        command("export", &run, &json!({"destination": file}))?;
        let mut flags = json!({"archive": file, "run-id": RUN, "methods-library": self.library});
        if let Some(options) = recipe.get("retrain") {
            let data = arrays(&self.input("retrain_data")?)?;
            let turns = match options {
                Value::Array(list) => list.as_slice(),
                one => std::slice::from_ref(one),
            };
            for (position, options) in turns.iter().enumerate() {
                let mut input = options.clone();
                input["dataset"] = data["dataset"].clone();
                let mut retrain = flags.clone();
                retrain["destination"] = json!(self.file(&format!("retrained.{position}.n4a")));
                command("retrain", &input, &retrain)?;
                flags["archive"] = retrain["destination"].take();
            }
        }
        let answer = command("predict", &self.input("query")?, &flags)?;
        let predicted = &answer["outputs"][0]["predictions"][0];
        let values = predicted["values"].as_array().into_iter().flatten();
        let values: Vec<_> = values.map(|row| &row[0]).collect();
        let replay = json!({"sample_ids": predicted["sample_ids"], "values": values});
        Ok([fit, replay, Value::Null])
    }

    fn multimodal(&self) -> Result<Observed> {
        let mut request = self.plan["recipe"].clone();
        request["dataset"] = self.input("data")?;
        request.as_object_mut().unwrap().remove("retrain");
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
            "host" if name == "open" => self.saved_archive(name, file),
            "recipe" | "canonical" => self.saved_archive(name, file),
            "pipeline" | "host" => self.saved_model(name, file, "pipeline", predict),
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
        if name == "open" {
            return command("inspect_n4a", &Value::Null, &json!({"archive": file}));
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
            "expected-archive-sha256": self.plan["sha256"]});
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
        let mut model = command("load_model", &Value::Null, &json!({"archive": file}))?;
        if name == "open" {
            return Ok(model);
        }
        if name == "retrain" {
            let input = json!({"model": model, "dataset": self.input("data")?});
            let flags = json!({"methods-library": self.library, "run-id": RUN});
            model = command(&named(family, "retrain"), &input, &flags)?;
        }
        let query = self.input("query")?;
        let request = if query.get("x").is_some() {
            json!({"model": model, "x": query["x"], "sample_ids": query["sample_ids"]})
        } else {
            json!({"model": model, "dataset": query})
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
        ask(json!({"name": "query", "run_id": run}))
    }

    fn conformal(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let (model, calibrated) = (self.file("n4a"), self.file("calibrated.n4a"));
        let request = json!({"dataset": self.dataset()?, "pipeline": recipe["pipeline"]});
        let run = run(&request, "", self.library, RUN)?;
        command("export", &run, &json!({"destination": model}))?;
        let options = json!({"coverages": recipe["coverages"], "small_sample_policy": recipe["small_sample_policy"]});
        let mut flags = json!({"archive": model, "destination": calibrated, "methods-library": self.library, "run-id": RUN});
        let data = json!({"dataset": self.input("calibration")?, "options": options});
        let receipt = command("calibrate", &data, &flags)?;
        let mut fit = json!({"calibration": receipt});
        if self.runs("predict") {
            flags = json!({"archive": calibrated, "methods-library": self.library, "run-id": RUN});
            let query = json!({"dataset": self.input("query_record")?});
            fit["prediction"] = command("calibrate", &query, &flags)?;
        }
        if self.runs("metrics") {
            let query = self.input("query")?;
            let prediction = &fit["prediction"];
            let labels: Vec<f64> = typed(&query["y"])?;
            let truth: Vec<_> = labels.into_iter().map(|label| [label]).collect();
            let rows = json!({"truth": truth, "sample_ids": prediction["sample_ids"], "predictions": prediction["predictions"]});
            let metrics = |ids: &[String]| {
                let request = json!({"rows": rows, "given_ids": ids});
                command(
                    "apply_calibration",
                    &request,
                    &json!({"archive": calibrated}),
                )
            };
            let mut ids: Vec<String> = typed(&query["sample_ids"])?;
            fit["metrics"] = metrics(&ids)?;
            ids.reverse();
            let reversed =
                metrics(&ids).map_or_else(|error| error.to_string(), |_| "accepted".into());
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
        if self.runs("conformal_metrics") {
            let query = &data["query"];
            let mut rows = json!({"predictions": query["predictions"], "groups": query["groups"], "unit_ids": query["unit_ids"]});
            let prediction = conformal::conformal_request(
                &json!({"view": "intervals", "calibration": fit,
                "rows": rows, "given_ids": query["sample_ids"]})
                .to_string(),
            )?;
            rows = json!({"predictions": query["predictions"], "truth": query["truth"], "sample_ids": prediction["sample_ids"]});
            let saved: Value =
                serde_json::from_str(prediction["calibration_json"].as_str().unwrap()).unwrap();
            let metrics = conformal::conformal_request(
                &json!({"view": "metrics", "calibration": saved,
                "rows": rows, "calibration_columns": prediction["calibration_columns"]})
                .to_string(),
            )?;
            let coverage: Vec<_> = metrics["results"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| &m["unit_coverage"])
                .collect();
            let open = prediction["intervals"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|band| {
                    band["lower"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(band["upper"].as_array().unwrap())
                })
                .filter(|(lo, hi)| *lo == "-Infinity" && *hi == "Infinity")
                .count();
            return Ok([
                fit,
                json!({"unit_coverage": coverage, "unbounded": open}),
                Value::Null,
            ]);
        }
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

    /// The public commands have the names in the table. Rust keeps the matrix beside the view.
    fn dataset_calls(&self) -> Result<Observed> {
        use nirs4all::io::core::dataset_view::DatasetView;

        let recipe = &self.plan["recipe"];
        let data = &recipe["dataset"];
        let mut x = data["X"].as_array().unwrap().clone();
        let rows = json!({"sample_ids":data["sample_ids"], "wavelengths":data["wavelengths"], "targets":[data["y"]]});
        let mut view =
            read_dataset(json!({"rows":rows, "matrices":[x], "editable":true}))?.0["view"].take();
        let mut answers = json!({});
        let mut rmse = Value::Null;
        for step in recipe["steps"].as_array().unwrap() {
            let name = step["call"].as_str().unwrap();
            let mut args = step["args"].clone();
            let mut flags = json!({});
            let mut value = if step["first"] == "data" {
                let options = args.as_object_mut().unwrap();
                if let Some(more) = options.remove("X") {
                    if let Some(indexes) = options.remove("indexes") {
                        options.extend(indexes.as_object().unwrap().clone());
                    }
                    let more = more.as_array().unwrap();
                    options.insert(
                        "shapes".into(),
                        json!([[more.len(), more[0].as_array().unwrap().len()]]),
                    );
                    x.extend_from_slice(more);
                } else if let Some(settings) = options.remove("settings") {
                    args = settings;
                } else if let Some(columns) = options.remove("metadata") {
                    args = json!({"columns":columns});
                } else if options.contains_key("name") && options.contains_key("sample_ids") {
                    args["sample"] = args["sample_ids"].take();
                } else if options.len() == 1 && options.contains_key("values") {
                    args = json!({"columns":[args["values"]]});
                }
                let request = json!({"view":view, "options":args, "matrices":[x]});
                let mut answer = command(name, &request, &flags)?;
                if step["result"] == "Dataset" {
                    view = answer["view"].take();
                    continue;
                }
                answer.get_mut("answer").map(Value::take).unwrap_or(answer)
            } else {
                let dataset = || -> Result<Value> {
                    let table: DatasetView = serde_json::from_str(view.as_str().unwrap())?;
                    Ok(read_dataset(json!({"rows":table.declared(), "matrices":[x]}))?.0)
                };
                match step["first"].as_str().unwrap() {
                    "name" if name == "chart" => {
                        args = json!({"chart": args["name"], "dataset": dataset()?})
                    }
                    "datasets" => {
                        args["datasets"] = json!([dataset()?["dataset"]]);
                        flags["methods-library"] = json!(self.library);
                    }
                    "prediction" => {
                        let mut request = dataset()?;
                        request["pipeline"] = recipe["pipeline"].clone();
                        let model = run(&request, "", self.library, RUN)?;
                        let best = nirs4all::results(&model["results"], &json!({"name":"best"}))?;
                        rmse = best[0]["cv"]["rank_score"].clone();
                        let rows = &args["prediction"];
                        let query = read_dataset(json!({"rows":{"wavelengths":rows["wavelengths"]}, "matrices":[rows["X"]]}))?.0;
                        let query = json!({"model":model, "dataset":query["dataset"]});
                        args["prediction"] = predict(&query, self.library, RUN)?;
                    }
                    "raw" => {
                        let entries = |sets: Value| -> Value {
                            sets.as_object()
                                .unwrap()
                                .iter()
                                .map(|(name, rows)| json!([name, rows]))
                                .collect()
                        };
                        args["raw"] = entries(args["raw"].take());
                        args["preprocessed"] = args["preprocessed"]
                            .as_object()
                            .unwrap()
                            .iter()
                            .map(|(name, sets)| json!([name, entries(sets.clone())]))
                            .collect();
                        flags["methods-library"] = json!(self.library);
                    }
                    "choices" => args["strategy"] = json!("cartesian"),
                    _ => {}
                }
                let mut answer = command(name, &args, &flags)?;
                match step["result"].as_str().unwrap() {
                    "Datasets" => {
                        answer["datasets"][0]["dataset"]["sources"][0]["array"]["values"].take()
                    }
                    "Variants" => answer["variants"]
                        .as_array_mut()
                        .unwrap()
                        .iter_mut()
                        .map(|plan| {
                            let mut choices = plan["choices"].take();
                            for choice in choices.as_object_mut().unwrap().values_mut() {
                                *choice = choice["value"].take();
                            }
                            choices
                        })
                        .collect(),
                    "Record" => answer["scoring"].take(),
                    _ => answer,
                }
            };
            if let Some(fields) = step["fields"].as_array() {
                value
                    .as_object_mut()
                    .unwrap()
                    .retain(|key, _| fields.contains(&json!(key)));
            }
            answers[step["answer"].as_str().unwrap()] = value;
        }
        Ok([answers, rmse, Value::Null])
    }

    fn workspace_rows(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let folder = self.file("workspace");
        let mut datasets = Vec::new();
        for (name, y) in recipe["targets"].as_object().unwrap() {
            let item = json!({"rows":{"name":name,"targets":[y],"sample_ids":recipe["sample_ids"]}, "matrices":[recipe["x"]]});
            datasets.push(read_dataset(item)?.0);
        }
        let request = json!({"datasets":datasets, "workspace":folder, "save_charts":false,
            "pipeline":recipe["pipeline"], "refit":recipe["refit"]});
        run(&request, "", self.library, RUN)?;
        let results = ask_workspace(&folder, &json!({"name":"query"}))?;
        let rows = nirs4all::results(&results, &json!({"name":"top","group_by":["dataset"]}))?;
        let data = arrays(&recipe["query"])?["dataset"].take();
        let flags = json!({"methods-library":self.library,"run-id":RUN});
        let mut found = json!({});
        for row in rows {
            let key = format!(
                "{}{}",
                row["dataset"].as_str().unwrap(),
                row["params"]["alpha"].as_f64().unwrap()
            );
            let path = self.file(&format!("{key}.n4a"));
            ask_workspace(
                &folder,
                &json!({"name":"export_model","run_id":row["run_id"],"row":row,"destination":path}),
            )?;
            let model = command("load_model", &Value::Null, &json!({"archive":path}))?;
            let query = json!({"model":model,"dataset":data});
            let prediction = command("predict", &query, &flags)?;
            let again = self.file("again.n4a");
            command("export", &model, &json!({"destination":again}))?;
            let replay = |path: &Path| {
                let mut options = flags.clone();
                options["archive"] = json!(path);
                command("predict", &json!({"dataset":data}), &options)
            };
            let loaded = replay(&again)?;
            let why = command(
                "explain",
                &json!({"model":model,"dataset":data,"options":{"method":"exact"}}),
                &flags,
            )?;
            let cal = command(
                "calibrate",
                &json!({"model":model,"dataset":data,"options":{"coverages":[0.5]}}),
                &flags,
            )?;
            let report = command(
                "robustness",
                &json!({"model":model,"dataset":data,"scenarios":[]}),
                &flags,
            )?;
            let mut options = flags.clone();
            options["destination"] = json!(again);
            command(
                "retrain",
                &json!({"model":model,"dataset":data,"mode":"transfer"}),
                &options,
            )?;
            found[key] = json!([
                prediction["y_pred"][0],
                loaded["y_pred"][0],
                why["prediction"][0][0],
                cal["calibrators"][0]["[]"]["radii"][0]["value"],
                report["reference"]["metrics"][0]["metrics"]["rmse"],
                replay(&again)?["y_pred"][0]
            ]);
        }
        Ok([found, Value::Null, Value::Null])
    }

    fn observe(&self) -> Result<Observed> {
        match self.plan["route"].as_str().unwrap_or_default() {
            "importance" => {
                let recipe = &self.plan["recipe"];
                let mut request = arrays(recipe)?;
                request["pipeline"] = recipe["pipeline"].clone();
                let model = run(&request, "", self.library, RUN)?;
                let mut query = json!({"model":model, "dataset":request["dataset"]});
                let mut fit = json!({});
                for method in recipe["methods"].as_array().unwrap() {
                    query["options"] = json!({"method":method});
                    let why = nirs4all::pipeline_workflow::explain(&query, self.library, RUN)?;
                    fit[method.as_str().unwrap()] = why["values"].clone();
                }
                Ok([fit, Value::Null, Value::Null])
            }
            "workspace-rows" => self.workspace_rows(),
            "workspace-record" => {
                let mut flags = json!({"workspace": self.file("workspace")});
                let mut request = self.recipe()?;
                request["result"] = self.input("data")?;
                let saved = command("save_workspace_calibrated_result", &request, &flags)?;
                flags["record-id"] = saved["record_id"].clone();
                let found = command("load_workspace_calibrated_result", &Value::Null, &flags)?;
                Ok([found, Value::Null, Value::Null])
            }
            "native" => self.native("pipeline"),
            "native-stack" => self.native("stack"),
            "native-multimodal" => self.multimodal(),
            "native-conformal" => self.conformal(),
            "native-robustness" => {
                let mut recipe = self.recipe()?;
                if self.runs("callback") {
                    recipe["callback"] = json!(0);
                } else {
                    let pipeline = recipe.as_object_mut().unwrap().remove("pipeline");
                    let run = json!({"dataset": self.dataset()?, "pipeline": pipeline});
                    recipe["model"] = nirs4all::run(&run, "", self.library, RUN)?;
                }
                recipe["dataset"] = self.input("query_record")?;
                if !self.plan["calibration"].is_null() {
                    let coverages = recipe.as_object_mut().unwrap().remove("coverages");
                    recipe["calibration"] = json!({"dataset": self.input("calibration")?, "options": {"coverages":coverages}});
                }
                let mut answers = Vec::new();
                loop {
                    let report = nirs4all::pipeline_robustness::robustness(
                        &recipe.to_string(),
                        None,
                        self.library,
                        RUN,
                        Default::default(),
                    )?;
                    let Some(batches) = report["predict"].as_array() else {
                        return Ok([report, Value::Null, Value::Null]);
                    };
                    for rows in batches {
                        let count = rows["x"].as_array().unwrap().len();
                        let values = vec![[answers.len() + 1]; count];
                        let mut ids = rows["sample_ids"].clone();
                        if self.runs("reversed") {
                            ids.as_array_mut().unwrap().reverse();
                        }
                        answers.push(json!({"sample_ids": ids, "values": values}));
                    }
                    recipe["callback"] = report
                        .get("next")
                        .cloned()
                        .unwrap_or_else(|| json!(answers));
                }
            }
            "conformal-rows" => self.conformal_rows(),
            "portable" => self.portable(),
            "archive" => self.saved_file(),
            "dataset-calls" => self.dataset_calls(),
            "dataset-records" => {
                use nirs4all::io::core::{
                    dataset_item::{dataset_item, declared_rows},
                    dataset_view::DatasetView,
                };
                let recipe = &self.plan["recipe"];
                let mut records = json!({});
                let mut replay = Value::Null;
                let cases = recipe["cases"].as_object().unwrap();
                let file = |key: &str| {
                    read_dataset(json!({"input": self.plan[key]}))
                        .map(|(mut item, _)| item["dataset"].take())
                };
                for (name, case) in cases {
                    if case["files"] == true {
                        records[name] = file("query")?;
                        continue;
                    }
                    let mut rows = case["options"].as_object().cloned().unwrap_or_default();
                    rows.entry("name").or_insert(json!("dataset"));
                    if let Some(parts) = rows.remove("partition") {
                        rows.insert("partitions".into(), parts);
                    }
                    if case["integer64"] == true {
                        for id in rows["sample_ids"].as_array_mut().unwrap() {
                            *id = json!(id.as_str().unwrap().parse::<i64>()?);
                        }
                    }
                    if let Some(columns) = case.get("columns") {
                        rows.insert("sources".into(), json!([{"columns": columns}]));
                    }
                    let mut x = recipe["x"].as_array().unwrap().clone();
                    let mut y = recipe["y"].as_array().unwrap().clone();
                    if case["append"] == true {
                        let more = &recipe["append"];
                        let n = x.len();
                        for (i, pair) in more["x"].as_array().unwrap().iter().enumerate() {
                            x.push(json!([pair[1], pair[0]]));
                            y.push(json!([more["a"][i], more["b"][i]]));
                        }
                        let parts: Value = (0..x.len())
                            .map(|i| json!(if i < n { "train" } else { "test" }))
                            .collect();
                        rows.insert("partitions".into(), parts);
                    }
                    if let Some(columns) = case["targets"].as_object() {
                        rows.insert("targets".into(), columns.values().cloned().collect());
                        rows.insert("target_names".into(), columns.keys().cloned().collect());
                    } else {
                        let columns = (0..y[0].as_array().unwrap().len())
                            .map(|i| y.iter().map(|row| row[i].clone()).collect::<Value>())
                            .collect::<Value>();
                        rows.insert("targets".into(), json!(columns));
                    }
                    let mut read = match declared_rows(rows, serde_json::from_value(json!([x]))?) {
                        Ok(read) => read,
                        Err(reason) => {
                            records[name] = json!({"refusal": reason});
                            continue;
                        }
                    };
                    let (mut view, _) = DatasetView::new(read.rows)?;
                    if let Some(columns) = case.get("metadata") {
                        view.change("add_metadata", json!({"columns":columns}))?;
                    }
                    if let Some(fields) = case.get("declare") {
                        view.change("declare", fields.clone())?;
                    }
                    read.rows = view.declared().clone();
                    records[name] = dataset_item(read)?.item["dataset"].take();
                }
                if self.runs("run") {
                    for (name, case) in cases {
                        let data = &records[name];
                        let train = if case["train_file"] == true {
                            file("data")?
                        } else {
                            let y = recipe["train"]["y"].as_array().unwrap();
                            let columns = (0..y[0].as_array().unwrap().len())
                                .map(|i| y.iter().map(|row| row[i].clone()).collect::<Value>())
                                .collect::<Value>();
                            read_dataset(json!({"rows":{"targets":columns}, "matrices":[recipe["train"]["x"]]}))?.0["dataset"].take()
                        };
                        let steps = &recipe["pipeline"];
                        let model = run(
                            &json!({"dataset":train, "pipeline":steps, "test_data":data}),
                            "",
                            self.library,
                            RUN,
                        )?;
                        let search = run(
                            &json!({"dataset":train, "pipeline":[steps[1]], "tuning":recipe["tuning"], "score_data":data}),
                            "",
                            self.library,
                            RUN,
                        )?;
                        let query =
                            json!({"model":model, "dataset":data, "options":{"coverages":[0.5]}});
                        let cal = nirs4all::pipeline_uncertainty::calibrate(
                            &query.to_string(),
                            None,
                            None,
                            self.library,
                            RUN,
                            Default::default(),
                        )?;
                        let query = json!({"model":model, "dataset":data, "scenarios":[]});
                        let report = nirs4all::pipeline_robustness::robustness(
                            &query.to_string(),
                            None,
                            self.library,
                            RUN,
                            Default::default(),
                        )?;
                        let best = nirs4all::results(&model["results"], &json!({"name":"best"}))?;
                        replay[name] = json!([
                            best[0]["final"]["test_score"],
                            search["training_outcome"]["variant_records"][0]["score"],
                            cal["calibrators"][0]["[]"]["radii"][0]["value"],
                            report["reference"]["metrics"][0]["metrics"]["rmse"]
                        ]);
                    }
                }
                Ok([records, replay, Value::Null])
            }
            "dataset" => self.user_table(),
            "columns" => {
                let answer = pipeline_columns(&self.plan["recipe"], "", self.library)?;
                Ok([answer, Value::Null, Value::Null])
            }
            "fold-cv" | "host" => self.host(),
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
