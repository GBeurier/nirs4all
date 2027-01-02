//! Run the shared nirs4all scenarios through the public functions of the crate.
//!
//!   cargo test -p nirs4all --test conformance -- <output-dir> <id>...
//!
//! Reads each `<output-dir>/<id>/plan.json` and writes the observation next to it, in the forms of
//! `conformance/README.md`. Nothing is judged here: the verifier of the pack does that. Start it
//! with `run.sh`. `N4M_LIBRARY_PATH` names the Methods library. Without an output directory, as in a
//! plain `cargo test`, there is nothing to run.

use std::path::{Path, PathBuf};

use data::{columns_of, declared, folds_chart, on, read_file, value, Edited};
use nirs4all::conformal;
use nirs4all::conformal_rows::PredictionCalibration;
use nirs4all::dataset_read::read_dataset;
use nirs4all::io::core::dataset::CheckedDataset;
use nirs4all::methods::host::with_hosts;
use nirs4all::model_contents::Contents;
use nirs4all::open_model::{OpenModel, Retrained};
use nirs4all::open_results::OpenResults;
use nirs4all::pipeline_uncertainty::ModelAt;
use nirs4all::pipeline_workflow::pipeline_columns;
use nirs4all::request::Request;
use results::{answers, ask, predicted};
use serde_json::{json, Value};
use support::{read, typed, Result};

mod calls;
mod data;
mod datasets;
mod results;
mod support;

/// The documents `fit`, `replay` and `retrain`; `null` for an operation that did not run.
type Observed = [Value; 3];

const HOST: &str = "rust";
const RUN: &str = "run:conformance";

/// One scenario: its plan, its folder and the Methods library.
struct Scenario<'a> {
    plan: &'a Value,
    work: &'a Path,
    library: &'a Path,
}

/// Run an operation that the crate offers only through its archive command.
/// `flags` is an object: the name of each flag without its dashes, and its text.
/// A `null` input is left out: the operation has none, or `flags` names its file.
fn command(operation: &str, input: &Value, flags: &Value) -> Result<Value> {
    let input = match input {
        Value::Null => String::new(),
        input => input.to_string(),
    };
    let answer = command_on_bytes(operation, input.as_bytes(), flags)?;
    Ok(serde_json::from_slice(&answer)?)
}

/// [`command`] for an input and an answer that can be frames. An empty input is left out.
fn command_on_bytes(operation: &str, input: &[u8], flags: &Value) -> Result<Vec<u8>> {
    let folder = tempfile::tempdir()?;
    let (source, output) = (folder.path().join("in"), folder.path().join("out"));
    let mut args = vec![operation.into(), "--output".into(), output.clone().into()];
    if !input.is_empty() {
        std::fs::write(&source, input)?;
        args.extend(["--input".into(), source.into()]);
    }
    for (name, value) in flags.as_object().into_iter().flatten() {
        let value = value.as_str().ok_or("a flag needs a text")?;
        args.extend([format!("--{name}").into(), value.into()]);
    }
    nirs4all::archive_command::execute_archive_command(args)?;
    Ok(std::fs::read(&output)?)
}

fn ask_workspace(folder: &Path, operation: &Value) -> Result<Value> {
    let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
    let mut answer = nirs4all::native_workspace::execute(folder, &request.to_string(), None)?;
    Ok(answer["result"].take())
}

/// What a user declares of the rows of a host scenario, with a list of folds when there is one.
fn rows_of(data: &Value, folds: Value) -> Value {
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
    if !folds.is_null() {
        rows["folds"] = folds;
    }
    rows
}

/// The dataset of the arrays of a host scenario.
fn arrays(data: &Value) -> Result<CheckedDataset> {
    declared(rows_of(data, Value::Null), &data["x"])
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

    /// The training dataset, read from the files of the scenario when it has some.
    fn dataset(&self) -> Result<CheckedDataset> {
        let files = !self.plan["dataset_files"].is_null();
        self.training(if files { "dataset_files" } else { "data" })
    }

    /// The dataset of an input, with the folds and the operands of the scenario.
    fn training(&self, key: &str) -> Result<CheckedDataset> {
        let mut request = json!({"input": self.plan[key], "operands": self.input("operands")?});
        if !self.plan["folds"].is_null() {
            request["rows"] = json!({"folds": self.input("folds")?["folds"]});
        }
        Ok(read_dataset(request)?.0)
    }

    /// New rows for a model: a table `x` with its names, or a dataset.
    fn rows(&self, key: &str) -> Result<Request> {
        let rows = self.input(key)?;
        if rows.get("x").is_none() {
            return on(&read_file(&self.plan[key])?, json!({}));
        }
        let fields = json!({"x": rows["x"], "sample_ids": rows["sample_ids"],
            "metadata": rows["metadata"]});
        Ok(Request::of_json(fields)?)
    }

    fn query(&self) -> Result<Request> {
        let record = !self.plan["query_record"].is_null();
        self.rows(if record { "query_record" } else { "query" })
    }

    fn file(&self, suffix: &str) -> PathBuf {
        self.work.join(format!("{HOST}.{suffix}"))
    }

    fn run(&self, request: &Request) -> Result<OpenResults> {
        Ok(OpenResults::of_run(nirs4all::run(
            request,
            "",
            self.library,
            RUN,
        )?))
    }

    fn answers(&self, results: &OpenResults) -> Result<Value> {
        answers(results, &self.plan["columns"])
    }

    /// The predictions of new rows.
    fn predict(&self, model: &OpenModel, rows: Request) -> Result<Value> {
        let results = model.predictions(rows, self.library, RUN)?;
        predicted(&results, &json!([]), &json!({}))
    }

    /// Export and open the model of `results` again, train it again and predict with it, as far as
    /// the scenario asks. `fit` has the answers of the run.
    fn replay(&self, fit: Value, results: &OpenResults) -> Result<Observed> {
        let (mut replay, mut retrain) = (Value::Null, Value::Null);
        let uses = ["export", "retrain", "predict"];
        if !uses.iter().any(|operation| self.runs(operation)) {
            return Ok([fit, replay, retrain]);
        }
        let mut model = results.model(None)?;
        if self.runs("export") {
            let path = self.file("n4a");
            model.export(&path, &Contents::default())?;
            model = OpenModel::open(&path, None)?;
        }
        if self.runs("retrain") {
            let mut request = json!({"mode": "full"});
            self.add_operands(&mut request)?;
            for (name, value) in self.plan["recipe"]["retrain"]
                .as_object()
                .into_iter()
                .flatten()
            {
                request[name] = value.clone();
            }
            let request = on(&self.training("retrain_data")?, request)?;
            retrain = match model.retrain(request, self.library, RUN)? {
                Retrained::Run(results) => self.answers(&results)?,
                Retrained::Model(..) => return Err("a full training gives results".into()),
            };
        }
        if self.runs("predict") {
            replay = self.predict(&model, self.query()?)?;
        }
        Ok([fit, replay, retrain])
    }

    /// The operands that a run takes beside its dataset.
    fn add_operands(&self, request: &mut Value) -> Result<()> {
        if !self.plan["operands"].is_null() {
            request["operands"] = self.input("operands")?;
        }
        Ok(())
    }

    /// The recipe of the scenario, read from its file when it has one.
    fn recipe(&self) -> Result<Value> {
        Ok(match self.plan["recipe_file"].as_str() {
            Some(path) => nirs4all::load_pipeline_definition_str(&std::fs::read_to_string(path)?)?,
            None => self.plan["recipe"].clone(),
        })
    }

    /// Two readers of one workspace: the first one removes the recipe that the other one saved.
    fn stale(&self) -> Result<Observed> {
        let root = self.file("workspace");
        let opened = nirs4all::create_workspace(&root, "shared")?;
        let save = json!({"name": "save_recipe", "recipe_id": "a", "recipe": self.recipe()?});
        ask_workspace(&root, &save)?;
        let request = json!({
            "schema": "nirs4all.native-workspace.v1", "opened_revision": opened["revision"],
            "expected_workspace_id": opened["workspace_id"],
            "operation": {"name": "remove_recipe", "recipe_id": "a"},
        });
        nirs4all::native_workspace::execute(&root, &request.to_string(), None)?;
        Ok(Observed::default())
    }

    /// Several recipes or datasets in one call.
    fn batch(&self, count: u64) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let mut request = recipe["run"].clone();
        request["pipeline"] = recipe["pipeline"].clone();
        request["datasets"] = vec![json!({"dataset": {"frame": 0}}); count as usize].into();
        let request = Request::new(request, vec![self.dataset()?])?;
        let mut results = self.run(&request)?;
        let mut replay = Value::Null;
        if self.runs("diagram") {
            let select = json!([{"op": "filter", "where": {"dataset": recipe["chart_dataset"]}}]);
            let chart = json!({"what": "chart", "name": "pipeline_diagram"});
            replay = ask(&results, &select, chart)?.record;
        }
        if self.runs("export_results") {
            let file = self.file("n4a");
            let contents = Contents::try_from(json!("results"))?;
            results.model(None)?.export(&file, &contents)?;
            results = OpenResults::open(&file)?;
        }
        Ok([self.answers(&results)?, replay, Value::Null])
    }

    fn native(&self) -> Result<Observed> {
        if self.runs("stale") {
            return self.stale();
        }
        if let Some(count) = self.plan["recipe"]["datasets"].as_u64() {
            return self.batch(count);
        }
        let (data, recipe) = (self.dataset()?, self.recipe()?);
        let mut request = json!({ "pipeline": recipe });
        self.add_operands(&mut request)?;
        let own = self.file("workspace");
        if self.runs("workspace") {
            request["workspace"] = json!(own);
        }
        let mut chart = Value::Null;
        if self.runs("preview") {
            let asked = json!({"chart": "folds", "options": {"pipeline": recipe}});
            chart = folds_chart(&on(&data, asked)?, self.library)?;
        }
        let results = self.run(&on(&data, request)?)?;
        let fit = self.answers(&results)?;
        if self.runs("preview") {
            return Ok([fit, chart, Value::Null]);
        }
        if self.runs("second_names") {
            let rows = on(&data, json!({"sample_ids": ["extra"]}))?;
            results.model(None)?.transform(rows, self.library, RUN)?;
        }
        if self.runs("replacement") {
            let input = json!({"mode": "full", "new_model": recipe["dsl"][0]});
            let input = on(&data, input)?;
            results.model(None)?.retrain(input, self.library, RUN)?;
        }
        if self.runs("extra_field") {
            let (file, rows) = (self.file("n4a"), self.file("dataset"));
            results.model(None)?.export(&file, &Contents::default())?;
            std::fs::write(&rows, data.frame().frame().write())?;
            let input = json!({"dataset": {"frame": 0}, "mode": "full", "extra": true});
            let flags = json!({"archive": file, "data": rows, "destination": self.file("again"),
                "methods-library": self.library, "run-id": RUN});
            command("retrain", &input, &flags)?;
        }
        if self.runs("renamed") {
            let path = self.file("model.n4a");
            results.model(None)?.export(&path, &Contents::default())?;
            let renamed = self.file("model.json");
            std::fs::rename(path, &renamed)?;
            return self.replay(fit, &OpenResults::open(&renamed)?);
        }
        if self.runs("save") || self.runs("changed_model") {
            let folder = self.file("results");
            results.save(&folder)?;
            if self.runs("changed_model") {
                for file in std::fs::read_dir(folder.join("models"))? {
                    std::fs::write(file?.path(), b"changed")?;
                }
                let model = OpenResults::open(&folder)?.model(None)?;
                self.predict(&model, on(&data, json!({}))?)?;
            }
            return self.replay(fit, &OpenResults::open(&folder)?);
        }
        if self.runs("workspace") {
            let save = json!({"name": "save_recipe", "recipe_id": "shared",
                "recipe": self.plan["recipe"]});
            ask_workspace(&own, &save)?;
            return Ok([fit, self.read_workspaces()?, Value::Null]);
        }
        self.replay(fit, &results)
    }

    /// What a workspace holds.
    fn stored(&self, folder: &Path) -> Result<Value> {
        let results = OpenResults::of_workspace(folder, &Default::default(), &Value::Null)?;
        let recipe = json!({"name": "read_recipe", "recipe_id": "shared"});
        Ok(json!({"results": self.answers(&results)?, "recipe": ask_workspace(folder, &recipe)?}))
    }

    /// What each workspace of the scenario holds, whichever language wrote it.
    fn read_workspaces(&self) -> Result<Value> {
        let mut found = json!({});
        for entry in std::fs::read_dir(self.work)? {
            let folder = entry?.path();
            let name = folder.file_name().unwrap_or_default().to_string_lossy();
            let Some(writer) = name.strip_suffix(".workspace") else {
                continue;
            };
            found[writer] = self.stored(&folder)?;
        }
        Ok(found)
    }

    /// The arrays of a host scenario, with the metadata and the scans declared after them.
    fn edited(&self, data: &Value, view: &Value, folds: Value) -> Result<CheckedDataset> {
        let mut rows = json!({"sample_ids": data["sample_ids"], "targets": [data["y"]]});
        if !folds.is_null() {
            rows["folds"] = folds;
        }
        let mut edited = Edited::new(json!({ "rows": rows }), &data["x"])?;
        edited.change("add_metadata", columns_of(&data["metadata"]), None)?;
        edited.change("declare", json!({"repetition": view["column"]}), None)?;
        let column = view["column"].as_str().ok_or("a column has a name")?;
        let selector = json!({"selector": {column: view["value"]}});
        let selected = value("rows", &edited.call("rows", selector)?)?;
        if selected["sample"] != view["samples"] {
            return Err("Different sample ids".into());
        }
        edited.dataset()
    }

    /// A recipe of the user or a single Methods model on a list of folds.
    fn host(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let data = self.input("data")?;
        let steps = match recipe["method_id"].as_str() {
            Some(id) => {
                json!([{"model": {"class": format!("n4m:{id}"), "params": recipe["params"]}}])
            }
            None => recipe["pipeline"].clone(),
        };
        let mut list = steps.as_array().into_iter().flatten();
        let folds = match list.any(|step| step.get("split").is_some()) {
            true => Value::Null,
            false => self.input("folds")?["folds"].take(),
        };
        let data = match recipe.get("dataset_view") {
            Some(view) => self.edited(&data, view, folds)?,
            None => declared(rows_of(&data, folds), &data["x"])?,
        };
        let mut request = json!({ "pipeline": steps });
        if let Some(options) = recipe["run"].as_object() {
            request.as_object_mut().unwrap().extend(options.clone());
        }
        let request = on(&data, request)?;
        let results = self.run(&request)?;
        let fit = self.answers(&results)?;
        if !self.runs("export") {
            return Ok([fit, Value::Null, Value::Null]);
        }
        let (mut file, mut retrain) = (self.file("n4a"), Value::Null);
        results.model(None)?.export(&file, &Contents::default())?;
        if let Some(options) = recipe.get("retrain") {
            let data = arrays(&self.input("retrain_data")?)?;
            let turns = match options {
                Value::Array(list) => list.as_slice(),
                one => std::slice::from_ref(one),
            };
            for (position, options) in turns.iter().enumerate() {
                let input = on(&data, options.clone())?;
                let model = OpenModel::open(&file, None)?;
                let model = match model.retrain(input, self.library, RUN)? {
                    Retrained::Run(results) => {
                        retrain = self.answers(&results)?;
                        results.model(None)?
                    }
                    Retrained::Model(model, _) => model,
                };
                file = self.file(&format!("retrained.{position}.n4a"));
                model.export(&file, &Contents::default())?;
            }
        }
        let model = OpenModel::open(&file, None)?;
        let replay = self.predict(&model, self.query()?)?;
        Ok([fit, replay, retrain])
    }

    /// Open and predict with a file that another language wrote; each operation answers or refuses.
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
        if name == "predict" {
            return self.predict(&OpenModel::open(file, None)?, self.query()?);
        }
        match self.plan["kind"].as_str().unwrap_or_default() {
            "host" => command("inspect_n4a", &Value::Null, &json!({"archive": file})),
            "workspace" => self.stored(file),
            _ => self.answers(&OpenResults::open(file)?),
        }
    }

    fn conformal(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let request = on(&self.dataset()?, json!({"pipeline": recipe["pipeline"]}))?;
        let (model, calibrated) = (self.file("n4a"), self.file("calibrated.n4a"));
        let results = self.run(&request)?;
        results.model(None)?.export(&model, &Contents::default())?;
        let model = OpenModel::open(&model, None)?;
        let options = json!({"coverages": recipe["coverages"], "small_sample_policy": recipe["small_sample_policy"]});
        let data = read_file(&self.plan["calibration"])?;
        let data = on(&data, json!({ "options": options }))?;
        let record = model.calibrate(data, Some(&calibrated), self.library, RUN)?;
        let calibration = PredictionCalibration::open(json!(calibrated))?;
        let mut fit = json!({ "calibration": record });
        if !self.runs("predict") {
            return Ok([fit, Value::Null, Value::Null]);
        }
        let model = OpenModel::open(&calibrated, None)?;
        let new = model.predictions(self.rows("query_record")?, self.library, RUN)?;
        let new = predicted(&new.calibrated(&calibration)?, &json!([]), &json!({}))?;
        if self.runs("metrics") {
            let query = self.input("query")?;
            let rows = |values: &Value| -> Value {
                let values = values.as_array().into_iter().flatten();
                values.map(|value| json!([value])).collect()
            };
            let rows = json!({"truth": rows(&query["y"]), "sample_ids": new["table"]["sample_ids"],
                "predictions": rows(&new["table"]["predicted"])});
            let metrics = |ids: &[String]| {
                let request = json!({"view": "metrics", "calibration": calibration, "rows": rows,
                    "given_ids": ids});
                conformal::conformal_request(&request.to_string())
            };
            let mut ids: Vec<String> = typed(&query["sample_ids"])?;
            fit["metrics"] = metrics(&ids)?["results"].take();
            ids.reverse();
            let reversed =
                metrics(&ids).map_or_else(|error| error.to_string(), |_| "accepted".into());
            fit["reversed_truth_refusal"] = json!(reversed);
        }
        fit["prediction"] = new["table"].clone();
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
        let (dataset, warnings) = read_dataset(request)?;
        let fit = json!({"dataset": dataset.record(), "warnings": warnings});
        Ok([fit, Value::Null, Value::Null])
    }

    fn robustness(&self) -> Result<Observed> {
        let mut request = self.recipe()?;
        let fields = request.as_object_mut().ok_or("a request has names")?;
        let pipeline = fields.remove("pipeline");
        let mut datasets = vec![read_file(&self.plan["query_record"])?];
        if !self.plan["calibration"].is_null() {
            let options = json!({ "coverages": fields.remove("coverages") });
            request["calibration"] = json!({"dataset": {"frame": 1}, "options": options});
            datasets.push(read_file(&self.plan["calibration"])?);
        }
        request["dataset"] = json!({"frame": 0});
        let mut request = Request::new(request, datasets)?;
        if !self.runs("callback") {
            let run = on(&self.dataset()?, json!({ "pipeline": pipeline }))?;
            let model = self.run(&run)?.model(None)?;
            let report = model.robustness(request, self.library, RUN)?;
            return Ok([report, Value::Null, Value::Null]);
        }
        // A predictor of the host: it answers the number of its call for each row.
        request.fields["callback"] = json!(0);
        let mut answers = Vec::new();
        loop {
            let report = nirs4all::pipeline_robustness::robustness(
                ModelAt::Host,
                &request,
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
            let next = report.get("next").cloned();
            request.fields["callback"] = next.unwrap_or_else(|| json!(answers));
        }
    }

    fn workspace_rows(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let folder = self.file("workspace");
        let mut datasets = Vec::new();
        for (name, y) in recipe["targets"].as_object().unwrap() {
            let rows = json!({"name":name, "targets":[y], "sample_ids":recipe["sample_ids"]});
            datasets.push(declared(rows, &recipe["x"])?);
        }
        let frames = (0..datasets.len()).map(|number| json!({"dataset":{"frame":number}}));
        let request = json!({"datasets":frames.collect::<Value>(), "workspace":folder, "save_charts":false,
            "pipeline":recipe["pipeline"], "refit":recipe["refit"]});
        self.run(&Request::new(request, datasets)?)?;
        let results = OpenResults::of_workspace(&folder, &Default::default(), &Value::Null)?;
        let models = ask(&results, &json!([]), json!({"what": "models"}))?.record;
        let data = arrays(&recipe["query"])?;
        let mut found = json!({});
        for row in models["models"].as_array().unwrap() {
            let key = format!(
                "{}{}",
                row["dataset"].as_str().unwrap(),
                row["params"]["alpha"].as_f64().unwrap()
            );
            let path = self.file(&format!("{key}.n4a"));
            let predicted = |model: &OpenModel| -> Result<Value> {
                let rows = on(&data, json!({}))?;
                Ok(self.predict(model, rows)?["table"]["predicted"][0].take())
            };
            let model = results.model(row["id"].as_str())?;
            model.export(&path, &Contents::default())?;
            let file = OpenModel::open(&path, None)?;
            let request = on(&data, json!({"options":{"method":"exact"}}))?;
            let why = model.explain(request, self.library, RUN)?;
            let request = on(&data, json!({"options":{"coverages":[0.5]}}))?;
            let cal = model.calibrate(request, None, self.library, RUN)?;
            let request = on(&data, json!({"scenarios":[]}))?;
            let report = model.robustness(request, self.library, RUN)?;
            let request = on(&data, json!({"mode":"transfer"}))?;
            let Retrained::Model(transferred, _) = model.retrain(request, self.library, RUN)?
            else {
                return Err("a transfer gives one model".into());
            };
            let again = self.file("again.n4a");
            transferred.export(&again, &Contents::default())?;
            found[key] = json!([
                predicted(&model)?,
                predicted(&file)?,
                why["prediction"][0][0],
                cal["calibrators"][0]["[]"]["radii"][0]["value"],
                report["reference"]["metrics"][0]["metrics"]["rmse"],
                predicted(&OpenModel::open(&again, None)?)?
            ]);
        }
        Ok([found, Value::Null, Value::Null])
    }

    fn observe(&self) -> Result<Observed> {
        match self.plan["route"].as_str().unwrap_or_default() {
            "importance" => {
                let recipe = &self.plan["recipe"];
                let data = arrays(recipe)?;
                let request = on(&data, json!({"pipeline": recipe["pipeline"]}))?;
                let model = self.run(&request)?.model(None)?;
                let mut fit = json!({});
                for method in recipe["methods"].as_array().unwrap() {
                    let query = on(&data, json!({"options":{"method":method}}))?;
                    let why = model.explain(query, self.library, RUN)?;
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
            "native" => self.native(),
            "calls" => Ok([self.calls()?, Value::Null, Value::Null]),
            "native-conformal" => self.conformal(),
            "native-robustness" => self.robustness(),
            "conformal-rows" => self.conformal_rows(),
            "archive" => self.saved_file(),
            "dataset-calls" => self.dataset_calls(),
            "dataset-records" => self.dataset_records(),
            "dataset" => self.user_table(),
            "columns" => {
                let recipe = Request::of_json(self.plan["recipe"].clone())?;
                let answer = pipeline_columns(&recipe, "", self.library)?;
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
    for id in std::env::args_os().skip(2) {
        let work = &output.join(id);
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
        let mut observation = json!({"schema": "nirs4all.test-observation.v1", "scenario": plan["id"],
            "host": HOST, "versions": {"nirs4all": env!("CARGO_PKG_VERSION")}, "status": status,
            "message": message, "fit": fit, "replay": replay, "retrain": retrain});
        if status == "ok" && !plan["dataset_files"].is_null() {
            observation["dataset"] = scenario.dataset()?.record();
        }
        std::fs::write(scenario.file("observation.json"), observation.to_string())?;
    }
    Ok(())
}
