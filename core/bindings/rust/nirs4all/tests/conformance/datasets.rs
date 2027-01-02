//! The scenarios that read, build and edit datasets.

use nirs4all::io::core::dataset::CheckedDataset;
use nirs4all::pipeline_robustness::change_spectra;
use nirs4all::request::Request;
use serde_json::{json, Map, Value};

use crate::data::{
    columns_of, declared, folds_chart, on, options, read_file, transposed, value, Edited,
};
use crate::results::{ask, columns, score};
use crate::support::Result;
use crate::{command, Observed, Scenario, RUN};

/// An object as a list of pairs, which keeps its order.
fn pairs(object: &Value) -> Vec<(&String, &Value)> {
    object.as_object().into_iter().flatten().collect()
}

impl Scenario<'_> {
    /// The steps of a user on one dataset, by the commands with the names of the public functions.
    pub fn dataset_calls(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let data = &recipe["dataset"];
        let rows = json!({"sample_ids": data["sample_ids"], "wavelengths": data["wavelengths"],
            "targets": [data["y"]]});
        let mut edited = Edited::new(json!({ "rows": rows }), &data["X"])?;
        let mut answers = json!({});
        for step in recipe["steps"].as_array().into_iter().flatten() {
            let name = step["call"].as_str().ok_or("a step calls a function")?;
            let args = &step["args"];
            let mut found = if step["first"] != "data" {
                self.dataset_question(name, args, &edited)?
            } else if step["result"] == "Dataset" {
                edited.change(name, options(name, args)?, args["X"].as_array())?;
                continue;
            } else {
                value(name, &edited.call(name, options(name, args)?)?)?
            };
            if let Some(fields) = step["fields"].as_array() {
                let found = found.as_object_mut().ok_or("the answer has names")?;
                found.retain(|key, _| fields.contains(&json!(key)));
            }
            answers[step["answer"].as_str().ok_or("an answer has a name")?] = found;
        }
        let request = on(&edited.dataset()?, json!({"pipeline": recipe["pipeline"]}))?;
        let rmse = score(&self.run(&request)?, "cv.rmse")?;
        Ok([answers, rmse, Value::Null])
    }

    /// A function that reads a whole dataset, or none.
    fn dataset_question(&self, name: &str, args: &Value, edited: &Edited) -> Result<Value> {
        let mut args = args.clone();
        Ok(match name {
            "chart" => {
                let request = on(&edited.dataset()?, json!({"chart": args["name"]}))?;
                folds_chart(&request, self.library)?
            }
            "change_spectra" => {
                args["datasets"] = json!([{"frame": 0}]);
                let request = Request::new(args, vec![edited.dataset()?])?;
                let mut changed = change_spectra(&request, self.library)?;
                changed["datasets"][0]["dataset"]["sources"][0]["array"]["values"].take()
            }
            "compare_preprocessings" => {
                let sets = pairs(&args["preprocessed"]).into_iter();
                let sets = sets.map(|(name, sets)| json!([name, pairs(sets)]));
                let sets = sets.collect::<Value>();
                args["raw"] = json!(pairs(&args["raw"]));
                args["preprocessed"] = sets;
                command(name, &args, &json!({"methods-library": self.library}))?
            }
            "generate" | "generate_variants" => {
                if name == "generate" {
                    args["strategy"] = json!("cartesian");
                }
                let answer = command(name, &args, &json!({}))?;
                let plans = answer["variants"].as_array().into_iter().flatten();
                match name {
                    "generate" => plans.map(chosen).collect(),
                    _ => answer,
                }
            }
            _ => return Err(format!("no step calls `{name}`").into()),
        })
    }

    /// The record of each dataset of a user, and with the operation `run` what a model finds there.
    pub fn dataset_records(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let (mut records, mut replay) = (json!({}), Value::Null);
        for (name, case) in pairs(&recipe["cases"]) {
            let data = match case["files"] == true {
                true => read_file(&self.plan["query"])?,
                false => {
                    let (record, x) = case_rows(recipe, case)?;
                    let mut edited = match Edited::new(record, &x) {
                        Ok(edited) => edited,
                        Err(reason) => {
                            records[name] = json!({"refusal": reason.to_string()});
                            continue;
                        }
                    };
                    if let Some(metadata) = case.get("metadata") {
                        edited.change("add_metadata", columns_of(metadata), None)?;
                    }
                    if let Some(settings) = case.get("declare") {
                        edited.change("declare", settings.clone(), None)?;
                    }
                    edited.dataset()?
                }
            };
            records[name] = data.record();
            if self.runs("run") {
                let train = match case["train_file"] == true {
                    true => read_file(&self.plan["data"])?,
                    false => {
                        let train = &recipe["train"];
                        let targets = transposed(&train["y"])?;
                        declared(json!({ "targets": targets }), &train["x"])?
                    }
                };
                replay[name] = self.scores_on(&train, &data)?;
            }
        }
        Ok([records, replay, Value::Null])
    }

    /// The four scores that `data` gives to a model that learned from `train`.
    fn scores_on(&self, train: &CheckedDataset, data: &CheckedDataset) -> Result<Value> {
        let (recipe, both) = (&self.plan["recipe"], || vec![train.clone(), data.clone()]);
        let steps = &recipe["pipeline"];
        let (first, second) = (json!({"frame": 0}), json!({"frame": 1}));
        let tested = json!({"dataset": first, "pipeline": steps, "test_data": second});
        let results = self.run(&Request::new(tested, both())?)?;
        let search = json!({"dataset": first, "pipeline": [steps[1]], "tuning": recipe["tuning"],
            "score_data": second});
        let search = self.run(&Request::new(search, both())?)?;
        let trials = ask(&search, &json!([]), json!({"what": "searches"}))?;
        let model = results.model(None)?;
        let options = on(data, json!({"options": {"coverages": [0.5]}}))?;
        let calibration = model.calibrate(options, None, self.library, RUN)?;
        let audit = on(data, json!({"scenarios": []}))?;
        let report = model.robustness(audit, self.library, RUN)?;
        Ok(json!([
            score(&results, "test.rmse")?,
            columns(&trials.tables[0])["score"][0],
            calibration["calibrators"][0]["[]"]["radii"][0]["value"],
            report["reference"]["metrics"][0]["metrics"]["rmse"]
        ]))
    }
}

/// The choices of a variant, by their names.
fn chosen(plan: &Value) -> Value {
    let choices = pairs(&plan["choices"]).into_iter();
    let choices = choices.map(|(name, choice)| (name.clone(), choice["value"].clone()));
    Value::Object(choices.collect())
}

/// What the user of a case declares, and the table.
fn case_rows(recipe: &Value, case: &Value) -> Result<(Value, Value)> {
    let mut rows = case["options"].as_object().cloned().unwrap_or_default();
    rows.entry("name").or_insert(json!("dataset"));
    if let Some(parts) = rows.remove("partition") {
        rows.insert("partitions".into(), parts);
    }
    if case["integer64"] == true {
        let ids = rows["sample_ids"].as_array_mut().into_iter().flatten();
        for id in ids {
            *id = json!(id.as_str().ok_or("a name is a text")?.parse::<i64>()?);
        }
    }
    let list = |name: &str| recipe[name].as_array().cloned().unwrap_or_default();
    let (mut x, mut y) = (list("x"), list("y"));
    if case["append"] == true {
        let (more, count) = (&recipe["append"], x.len());
        for (i, pair) in more["x"].as_array().into_iter().flatten().enumerate() {
            x.push(json!([pair[1], pair[0]]));
            y.push(json!([more["a"][i], more["b"][i]]));
        }
        let part = |row| json!(if row < count { "train" } else { "test" });
        rows.insert("partitions".into(), (0..x.len()).map(part).collect());
    }
    let (names, targets): (Vec<_>, Vec<_>) = pairs(&case["targets"]).into_iter().unzip();
    if names.is_empty() {
        rows.insert("targets".into(), transposed(&y.into())?);
    } else {
        rows.insert("target_names".into(), json!(names));
        rows.insert("targets".into(), json!(targets));
    }
    let mut record = Map::from_iter([("rows".to_owned(), rows.into())]);
    if let Some(columns) = case.get("columns") {
        let source = json!({"columns": columns, "values": {"array": 0}});
        record.insert("sources".into(), json!([source]));
    }
    Ok((record.into(), x.into()))
}
