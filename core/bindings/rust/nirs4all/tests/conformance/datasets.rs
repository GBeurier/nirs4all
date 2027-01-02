//! The scenarios that read, build and edit datasets.

use nirs4all::dataset_read::read_dataset;
use serde_json::{json, Value};

use crate::results::{ask, columns, score};
use crate::support::Result;
use crate::{command, Observed, Scenario, RUN};

impl Scenario<'_> {
    /// The public commands have the names in the table. Rust keeps the matrix beside the view.
    pub fn dataset_calls(&self) -> Result<Observed> {
        use nirs4all::io::core::dataset_view::DatasetView;

        let recipe = &self.plan["recipe"];
        let data = &recipe["dataset"];
        let mut x = data["X"].as_array().unwrap().clone();
        let rows = json!({"sample_ids":data["sample_ids"], "wavelengths":data["wavelengths"], "targets":[data["y"]]});
        let mut view =
            read_dataset(json!({"rows":rows, "matrices":[x], "editable":true}))?.0["view"].take();
        let mut answers = json!({});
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
        let table: DatasetView = serde_json::from_str(view.as_str().unwrap())?;
        let mut request = read_dataset(json!({"rows": table.declared(), "matrices": [x]}))?.0;
        request["pipeline"] = recipe["pipeline"].clone();
        let rmse = score(&self.run(&request)?, "cv.rmse")?;
        Ok([answers, rmse, Value::Null])
    }

    /// The record of each dataset of a user, and with the operation `run` what a model finds there.
    pub fn dataset_records(&self) -> Result<Observed> {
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
                    read_dataset(
                        json!({"rows":{"targets":columns}, "matrices":[recipe["train"]["x"]]}),
                    )?
                    .0["dataset"]
                        .take()
                };
                let steps = &recipe["pipeline"];
                let results =
                    self.run(&json!({"dataset": train, "pipeline": steps, "test_data": data}))?;
                let search = self.run(&json!({"dataset": train, "pipeline": [steps[1]], "tuning": recipe["tuning"], "score_data": data}))?;
                let trials = ask(&search, &json!([]), json!({"what": "searches"}))?;
                let model = results.model(None)?;
                let options = json!({"dataset": data, "options": {"coverages": [0.5]}});
                let calibration = model.calibrate(options, None, self.library, RUN)?;
                let report = model.robustness(
                    json!({"dataset": data, "scenarios": []}),
                    self.library,
                    RUN,
                )?;
                replay[name] = json!([
                    score(&results, "test.rmse")?,
                    columns(&trials.tables[0])["score"][0],
                    calibration["calibrators"][0]["[]"]["radii"][0]["value"],
                    report["reference"]["metrics"][0]["metrics"]["rmse"]
                ]);
            }
        }
        Ok([records, replay, Value::Null])
    }
}
