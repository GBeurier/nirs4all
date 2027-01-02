//! Run the shared nirs4all scenarios through the public functions of the crate.
//!
//!   cargo test -p nirs4all --test conformance -- <output-dir> <id>...
//!
//! Reads each `<output-dir>/<id>/plan.json` and writes the observation next to it.
//! The owner JSON goes into the observation unchanged, and the results of a run under the
//! names that the scenarios give them. Nothing is judged here: the verifier of the pack does that. Start it with `run.sh`. `N4M_LIBRARY_PATH` names
//! the Methods library. Without an output directory, as in a plain `cargo test`,
//! there is nothing to run.

use std::path::{Path, PathBuf};

use dag_ml_results::store::{Column, RunStore};
use dag_ml_results::table::Table;
use nirs4all::ask::{ask_json, Results};
use nirs4all::conformal;
use nirs4all::dataset_read::read_dataset;
use nirs4all::methods::host::with_hosts;
use nirs4all::model_contents::Contents;
use nirs4all::open_model::{OpenModel, Retrained};
use nirs4all::open_results::OpenResults;
use nirs4all::pipeline_workflow::{pipeline_columns, run};
use nirs4all::run_folder;
use nirs4all::run_output::RunOutput;
use serde_json::{json, Map, Value};
use support::{read, typed, Result};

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
    let folder = tempfile::tempdir()?;
    let (source, output) = (folder.path().join("in"), folder.path().join("out"));
    let mut args = vec![operation.into(), "--output".into(), output.clone().into()];
    if !input.is_null() {
        std::fs::write(&source, input.to_string())?;
        args.extend(["--input".into(), source.into()]);
    }
    for (name, value) in flags.as_object().into_iter().flatten() {
        let value = value.as_str().ok_or("a flag needs a text")?;
        args.extend([format!("--{name}").into(), value.into()]);
    }
    nirs4all::archive_command::execute_archive_command(args)?;
    read(&output)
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

/// The results of a run with its fitted models.
fn opened(output: &RunOutput) -> OpenResults {
    OpenResults::of_run(output.clone(), Default::default())
}

/// The model that the run chose, with its scores.
fn best(results: &Results) -> Result<Value> {
    let mut answer = ask_json(results, r#"{"ask": {"what": "best"}}"#)?;
    Ok(answer.record["models"][0].take())
}

/// One score of the model that the run chose.
fn score(results: &Results, select: &Value, name: &str) -> Result<Value> {
    let question = json!({"select": select, "ask": {"what": "score", "score": name}});
    let mut answer = ask_json(results, &question.to_string())?;
    Ok(answer.record["value"].take())
}

/// The columns of a table by their names.
fn columns(table: &Table) -> Map<String, Value> {
    let cells = |column: &Column| -> Value {
        let cell = |row: usize| match column {
            Column::Number(cells) => json!(cells[row]),
            Column::Integer(cells) => json!(cells[row]),
            Column::Bool(cells) => json!(cells[row]),
            Column::Text(cells) => json!(cells.values.get(cells.codes[row] as usize)),
        };
        (0..table.rows).map(cell).collect()
    };
    let columns = table.columns.iter();
    columns
        .map(|(name, column)| (name.clone(), cells(column)))
        .collect()
}

/// The facts of a run: its recipe and dataset, its candidates, its refits and its searches.
fn manifest(run: &RunStore) -> Value {
    let variant = |model: u32| &run.models[model as usize].variant;
    let mut variants: Vec<_> = run.models.iter().map(|model| &model.variant).collect();
    variants.dedup();
    let variants: Vec<_> = variants
        .into_iter()
        .map(|variant| json!({"variant_id": variant}))
        .collect();
    let refits = run.selection.iter().flat_map(|selection| &selection.refits);
    let refits: Vec<_> = refits.map(|refit| variant(refit.model)).collect();
    let searches = run.searches.iter().map(|search| {
        let trials = search.trials.iter();
        let trials = trials.map(|trial| json!({"params": trial.params, "score": trial.score}));
        json!({"trials": trials.collect::<Vec<_>>()})
    });
    let searches: Vec<_> = searches.collect();
    json!({"run_id": run.run.id, "run": {
        "pipeline": run.run.name, "dataset": run.run.dataset, "started_at": run.run.started,
        "completed_at": run.run.completed, "variants": variants, "refits": refits,
        "searches": searches,
    }})
}

/// The names of the outputs of each prediction of a run.
fn prediction_names(run: &RunStore) -> Value {
    let blocks = run.evaluations.iter().map(|one| {
        let output = &run.models[one.model as usize].outputs[one.output as usize];
        let targets = output.targets.iter();
        let names = targets.map(|target| &run.samples.targets[*target as usize].name);
        json!({"prediction_names": names.collect::<Vec<_>>()})
    });
    blocks.collect()
}

/// The records of a call, each one with the facts of its run. A recipe without a model has none.
fn with_manifests(output: RunOutput) -> Value {
    let RunOutput { mut record, stores } = output;
    let runs = if record.get("runs").is_some() {
        record["runs"].as_array_mut().unwrap().as_mut_slice()
    } else {
        std::slice::from_mut(&mut record)
    };
    for (run, store) in runs.iter_mut().zip(&stores) {
        run["results"] = json!({"manifest": manifest(store)});
        if run.get("training_outcome").is_none() {
            run["blocks"] = prediction_names(store);
        }
    }
    record
}

/// The results of one saved run. The ids of its models are left out: two runs never have the same.
fn saved_results(results: &OpenResults) -> Result<Value> {
    let [run] = &results.results().stores[..] else {
        return Err("one run is expected".into());
    };
    let mut found = json!({"manifest": manifest(run)});
    for (name, ask) in [
        ("scores", json!({"what": "scores", "each": "fold"})),
        (
            "predictions",
            json!({"what": "predictions", "partition": ["cv", "validation", "test", "train"]}),
        ),
    ] {
        let question = json!({ "ask": ask });
        let answer = ask_json(results.results(), &question.to_string())?;
        let mut table = columns(&answer.tables[0]);
        table.remove("model");
        found[name] = table.into();
    }
    Ok(found)
}

/// Keep each visit to a validation row and the average of its visits, with the score of the averages.
fn host_fit(results: &Results, declared: &Value) -> Result<Value> {
    // The observation has a line for each scan, also when the run joins them for its score.
    let select = json!([
        {"op": "get", "models": [best(results)?["id"]]}, {"op": "score_on", "unit": "scan"}
    ]);
    let block = |predictor: &Value| -> Result<Value> {
        let ask = json!({"what": "predictions", "partition": "cv", "predictor": predictor});
        let question = json!({"select": select, "ask": ask});
        let table = columns(&ask_json(results, &question.to_string())?.tables[0]);
        // `scan_ids` is there when several scans have the same sample.
        let names = table.get("scan_ids").unwrap_or(&table["sample_ids"]);
        Ok(json!({"sample_ids": names, "values": table["predicted"]}))
    };
    let mut folds = Vec::new();
    for fold in declared.as_array().unwrap() {
        let mut part = block(&fold["fold_id"])?;
        part["fold_id"] = fold["fold_id"].clone();
        folds.push(part);
    }
    Ok(json!({"folds": folds, "average": block(&json!("average"))?,
        "rmse": score(results, &select, "cv_average.rmse")?}))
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

    /// Export, load, retrain and predict the model of `results`. `fit` is the record of its run.
    fn replay(&self, fit: Value, results: &OpenResults, query: Value) -> Result<Observed> {
        let (mut replay, mut retrain) = (Value::Null, Value::Null);
        let uses = ["export", "retrain", "predict"];
        if !uses.iter().any(|operation| self.runs(operation)) {
            return Ok([fit, replay, retrain]);
        }
        let mut model = results.model(None)?;
        let exported = self.runs("export").then(|| self.file("n4a"));
        if let Some(path) = &exported {
            model.export(path, &Contents::default())?;
            model = OpenModel::open(path, None)?;
        }
        if self.runs("retrain") {
            let trained = match &exported {
                Some(path) => {
                    let bytes = std::fs::read(path)?;
                    let file =
                        nirs4all::n4a::open_owned_n4a_bytes(bytes.into(), Default::default())?;
                    nirs4all::load_model(&file)?
                }
                None => fit.clone(),
            };
            let mut input = json!({"model": trained, "dataset": self.input("retrain_data")?});
            if !self.plan["operands"].is_null() {
                input["operands"] = self.input("operands")?;
            }
            if !self.plan["folds"].is_null() {
                input["folds"] = self.input("folds")?["folds"].take();
            }
            if let Some(options) = self.plan["recipe"]["retrain"].as_object() {
                input.as_object_mut().unwrap().extend(options.clone());
            }
            retrain = nirs4all::retrain(input, self.library, RUN)?.record;
        }
        if self.runs("predict") {
            replay = model.predict(query, None, self.library, RUN)?;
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

    fn native(&self) -> Result<Observed> {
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
        let mut request = json!({"dataset": self.dataset()?, "pipeline": self.recipe()?});
        if !self.plan["operands"].is_null() {
            request["operands"] = self.input("operands")?;
        }
        if !self.plan["folds"].is_null() {
            request["folds"] = self.input("folds")?["folds"].take();
        }
        if let Some(count) = request["pipeline"]["datasets"].as_u64() {
            let mut batch = request["pipeline"]["run"].take();
            batch["pipeline"] = request["pipeline"]["pipeline"].take();
            batch["datasets"] = vec![json!({"dataset": request["dataset"]}); count as usize].into();
            let fit = run(&batch, "", self.library, RUN)?;
            if self.runs("models") {
                let results = fit.results();
                let models = ask_json(&results, r#"{"ask": {"what": "models"}}"#)?.record;
                let models = models["models"].as_array().into_iter().flatten();
                let keys: Vec<_> = models.map(|model| model["run"].clone()).collect();
                let best = best(&results)?;
                let of_dataset = json!({"dataset": self.plan["recipe"]["chart_dataset"]});
                let question = json!({"select": [{"op": "filter", "where": of_dataset}],
                    "ask": {"what": "chart", "name": "pipeline_diagram"}});
                let diagram = ask_json(&results, &question.to_string())?.record;
                let summary = json!({"keys": keys, "diagram": diagram,
                    "test_missing": best["scores"]["test.rmse"].is_null(),
                    "cv": best["scores"]["cv.rmse"]});
                return Ok([with_manifests(fit), summary, Value::Null]);
            }
            if self.runs("winner") {
                let file = self.file("n4a");
                let contents = Contents::try_from(json!("results"))?;
                opened(&fit).model(None)?.export(&file, &contents)?;
                let saved = OpenResults::open(&file)?;
                let runs = saved.results().stores.iter();
                let runs: Vec<_> = runs
                    .map(|run| json!({"results": {"manifest": manifest(run)}}))
                    .collect();
                return Ok([json!({ "runs": runs }), Value::Null, Value::Null]);
            }
            return Ok([with_manifests(fit), Value::Null, Value::Null]);
        }
        let shared = self.runs("workspace");
        let own = self.file("workspace");
        if shared {
            request["workspace"] = json!(own);
        }
        if self.runs("preview") {
            let input = json!({"chart":"folds", "dataset": request["dataset"], "options":{"pipeline":request["pipeline"]}});
            let chart = command("chart", &input, &json!({"methods-library":self.library}))?;
            let fit = run(&request, "", self.library, RUN)?;
            return Ok([fit.record, chart, Value::Null]);
        }
        let fit = run(&request, "", self.library, RUN)?;
        let results = opened(&fit);
        if self.runs("second_names") {
            let rows = json!({"dataset": request["dataset"], "sample_ids": ["extra"]});
            let model = results.model(None)?;
            model.transform(rows, None, self.library, RUN)?;
        }
        if self.runs("replacement") {
            let input = json!({"dataset": request["dataset"], "mode": "full",
                "new_model": request["pipeline"]["dsl"][0]});
            results.model(None)?.retrain(input, self.library, RUN)?;
        }
        if self.runs("extra_field") {
            let input = json!({"dataset": request["dataset"], "mode": "full", "extra": true});
            results.model(None)?.retrain(input, self.library, RUN)?;
        }
        if self.runs("renamed") {
            let path = self.file("model.n4a");
            results.model(None)?.export(&path, &Contents::default())?;
            let renamed = self.file("model.json");
            std::fs::rename(path, &renamed)?;
            let loaded = OpenResults::open(&renamed)?;
            return self.replay(fit.record, &loaded, self.input("query")?);
        }
        if self.runs("experiment") {
            let folder = self.file("experiment");
            run_folder::save(&fit, &folder)?;
            let loaded = OpenResults::open(&folder)?;
            return self.replay(fit.record, &loaded, self.input("query")?);
        }
        if self.runs("changed_model") {
            let folder = self.file("experiment");
            run_folder::save(&fit, &folder)?;
            let (model, _) = run_folder::model(&folder, None)?;
            std::fs::write(model, b"changed")?;
            OpenModel::open(&folder, None)?;
        }
        if shared {
            let recipe = json!({"name": "save_recipe", "recipe_id": "shared",
                "pipeline": self.plan["recipe"]});
            ask_workspace(&own, &recipe)?;
            return Ok([with_manifests(fit), self.read_workspaces()?, Value::Null]);
        }
        if !self.plan["query_record"].is_null() {
            let query = json!({"dataset": self.input("query_record")?});
            return self.replay(fit.record, &results, query);
        }
        let rows = self.input("query")?;
        let mut query = json!({"x": rows["x"], "sample_ids": rows["sample_ids"]});
        if !rows["metadata"].is_null() {
            query["metadata"] = rows["metadata"].clone();
        }
        self.replay(fit.record, &results, query)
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
            let recipe = json!({"name": "read_recipe", "recipe_id": "shared"});
            let results = OpenResults::of_workspace(&folder, &Value::Null)?;
            found[writer] = json!({"results": saved_results(&results)?,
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
        let fit = host_fit(&run.results(), &folds)?;
        if !self.runs("export") {
            return Ok([fit, Value::Null, Value::Null]);
        }
        let mut file = self.file("n4a");
        opened(&run)
            .model(None)?
            .export(&file, &Contents::default())?;
        if let Some(options) = recipe.get("retrain") {
            let data = arrays(&self.input("retrain_data")?)?;
            let turns = match options {
                Value::Array(list) => list.as_slice(),
                one => std::slice::from_ref(one),
            };
            for (position, options) in turns.iter().enumerate() {
                let mut input = options.clone();
                input["dataset"] = data["dataset"].clone();
                let model = OpenModel::open(&file, None)?;
                let model = match model.retrain(input, self.library, RUN)? {
                    Retrained::Run(results) => results.model(None)?,
                    Retrained::Model(model, _) => model,
                };
                file = self.file(&format!("retrained.{position}.n4a"));
                model.export(&file, &Contents::default())?;
            }
        }
        let model = OpenModel::open(&file, None)?;
        let answer = model.predict(self.input("query")?, None, self.library, RUN)?;
        let predicted = &answer["outputs"][0]["predictions"][0];
        let values = predicted["values"].as_array().into_iter().flatten();
        let values: Vec<_> = values.map(|row| &row[0]).collect();
        let replay = json!({"sample_ids": predicted["sample_ids"], "values": values});
        Ok([fit, replay, Value::Null])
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
        match self.plan["kind"].as_str().unwrap_or_default() {
            "host" if name == "open" => {
                command("inspect_n4a", &Value::Null, &json!({"archive": file}))
            }
            "pipeline" | "host" => self.saved_model(name, file),
            "experiment" if name == "open" => saved_results(&OpenResults::open(file)?),
            "experiment" => self.saved_model(name, file),
            _ => self.saved_workspace(file),
        }
    }

    fn saved_model(&self, name: &str, file: &Path) -> Result<Value> {
        let model = OpenModel::open(file, None)?;
        if name == "open" {
            return Ok(model.facts());
        }
        let query = self.input("query")?;
        let request = if query.get("x").is_some() {
            json!({"x": query["x"], "sample_ids": query["sample_ids"]})
        } else {
            json!({ "dataset": query })
        };
        let prediction = model.predict(request, None, self.library, RUN)?;
        Ok(json!({ "prediction": prediction }))
    }

    fn saved_workspace(&self, file: &Path) -> Result<Value> {
        let run = json!({"run": self.plan["run_id"]});
        saved_results(&OpenResults::of_workspace(file, &run)?)
    }

    fn conformal(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let (model, calibrated) = (self.file("n4a"), self.file("calibrated.n4a"));
        let request = json!({"dataset": self.dataset()?, "pipeline": recipe["pipeline"]});
        let run = run(&request, "", self.library, RUN)?;
        opened(&run)
            .model(None)?
            .export(&model, &Contents::default())?;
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
                        let fit = run(&request, "", self.library, RUN)?;
                        rmse = score(&fit.results(), &json!([]), "cv.rmse")?;
                        let rows = &args["prediction"];
                        let query = read_dataset(json!({"rows":{"wavelengths":rows["wavelengths"]}, "matrices":[rows["X"]]}))?.0;
                        let query = json!({"dataset":query["dataset"]});
                        let model = opened(&fit).model(None)?;
                        args["prediction"] = model.predict(query, None, self.library, RUN)?;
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
        let results = OpenResults::of_workspace(&folder, &Value::Null)?;
        let models = ask_json(results.results(), r#"{"ask": {"what": "models"}}"#)?.record;
        let data = arrays(&recipe["query"])?["dataset"].take();
        let mut found = json!({});
        for row in models["models"].as_array().unwrap() {
            let key = format!(
                "{}{}",
                row["dataset"].as_str().unwrap(),
                row["params"]["alpha"].as_f64().unwrap()
            );
            let path = self.file(&format!("{key}.n4a"));
            ask_workspace(
                &folder,
                &json!({"name":"export_model","run":row["run"],"model":row["id"],"destination":path}),
            )?;
            let predicted = |model: &OpenModel| -> Result<Value> {
                let rows = json!({ "dataset": data });
                let mut answer = model.predict(rows, None, self.library, RUN)?;
                Ok(answer["y_pred"][0].take())
            };
            let model = results.model(row["id"].as_str())?;
            let file = OpenModel::open(&path, None)?;
            let request = json!({"dataset":data, "options":{"method":"exact"}});
            let why = model.explain(request, self.library, RUN)?;
            let request = json!({"dataset":data, "options":{"coverages":[0.5]}});
            let cal = model.calibrate(request, None, self.library, RUN)?;
            let request = json!({"dataset":data, "scenarios":[]});
            let report = model.robustness(request, self.library, RUN)?;
            let request = json!({"dataset":data, "mode":"transfer"});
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
                let mut request = arrays(recipe)?;
                request["pipeline"] = recipe["pipeline"].clone();
                let model = opened(&run(&request, "", self.library, RUN)?).model(None)?;
                let mut fit = json!({});
                for method in recipe["methods"].as_array().unwrap() {
                    let query = json!({"dataset":request["dataset"], "options":{"method":method}});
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
            "native-conformal" => self.conformal(),
            "native-robustness" => {
                let mut recipe = self.recipe()?;
                if self.runs("callback") {
                    recipe["callback"] = json!(0);
                } else {
                    let pipeline = recipe.as_object_mut().unwrap().remove("pipeline");
                    let run = json!({"dataset": self.dataset()?, "pipeline": pipeline});
                    recipe["model"] = nirs4all::run(&run, "", self.library, RUN)?.record;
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
                        let query = json!({"model":model.record, "dataset":data, "options":{"coverages":[0.5]}});
                        let cal = nirs4all::pipeline_uncertainty::calibrate(
                            &query.to_string(),
                            None,
                            None,
                            self.library,
                            RUN,
                            Default::default(),
                        )?;
                        let query = json!({"model":model.record, "dataset":data, "scenarios":[]});
                        let report = nirs4all::pipeline_robustness::robustness(
                            &query.to_string(),
                            None,
                            self.library,
                            RUN,
                            Default::default(),
                        )?;
                        replay[name] = json!([
                            score(&model.results(), &json!([]), "test.rmse")?,
                            search.record["training_outcome"]["variant_records"][0]["score"],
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
