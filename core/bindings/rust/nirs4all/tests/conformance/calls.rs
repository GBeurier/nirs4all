//! The scenarios `calls`: steps on the results of a run.

use std::collections::BTreeMap;
use std::path::PathBuf;

use nirs4all::given_results;
use nirs4all::model_contents::Contents;
use nirs4all::open_model::OpenModel;
use nirs4all::open_results::OpenResults;
use serde_json::{json, Value};

use crate::results::{ask, columns, predicted, table};
use crate::support::{typed, Result};
use crate::{Scenario, RUN};

/// What a step can keep: results and the models or rows that the links before selected there.
#[derive(Clone)]
struct Kept {
    results: OpenResults,
    select: Vec<Value>,
    /// The rows of an object `Predictions`.
    rows: Value,
}

impl Kept {
    fn of(results: OpenResults) -> Self {
        Self {
            results,
            select: Vec::new(),
            rows: Value::Null,
        }
    }

    fn select(&self) -> Value {
        json!(self.select)
    }

    fn then(mut self, operation: Value) -> Self {
        self.select.push(operation);
        self
    }

    /// The only model of the selection.
    fn model(&self) -> Result<Value> {
        let mut answer = ask(&self.results, &self.select(), json!({"what": "models"}))?;
        Ok(answer.record["models"][0].take())
    }

    /// The selection with this model alone, whatever the operations before selected.
    fn only(&self, ids: Value) -> Self {
        Self::of(self.results.clone()).then(json!({"op": "get", "models": ids}))
    }

    /// These rows as results of their own, as a prediction or another program gives them.
    fn alone(&self) -> Result<OpenResults> {
        if self.select.is_empty() && self.rows == json!({}) {
            return Ok(self.results.clone());
        }
        Err("a step on predictions takes those of `predict` or of `predictions`".into())
    }
}

/// An object, or the value that ends a chain.
enum Found {
    Object(Kept),
    Value(Value),
}

impl Scenario<'_> {
    pub fn calls(&self) -> Result<Value> {
        let recipe = &self.plan["recipe"];
        let mut request = match recipe["datasets"].as_u64() {
            Some(count) => {
                json!({"datasets": vec![json!({"dataset": self.dataset()?}); count as usize]})
            }
            None => json!({"dataset": self.dataset()?}),
        };
        if !self.plan["folds"].is_null() {
            request["folds"] = self.input("folds")?["folds"].take();
        }
        request["pipeline"] = recipe["pipeline"].clone();
        for (name, value) in recipe["run"].as_object().into_iter().flatten() {
            request[name] = value.clone();
        }
        let mut kept = BTreeMap::from([("results".to_owned(), Kept::of(self.run(&request)?))]);
        let mut answers = json!({});
        for step in recipe["steps"].as_array().into_iter().flatten() {
            let found = self.step(step, &kept);
            if step["refusal"] == true {
                let message = match found {
                    Ok(_) => "accepted".into(),
                    Err(refusal) => refusal.to_string(),
                };
                answers[step["answer"].as_str().unwrap_or_default()] = json!(message);
                continue;
            }
            match (found?, step["keep"].as_str(), step["answer"].as_str()) {
                (Found::Object(object), Some(name), _) => {
                    kept.insert(name.into(), object);
                }
                (Found::Object(object), None, Some(name)) => {
                    answers[name] = predicted(&object.results, &object.select(), &object.rows)?;
                }
                (Found::Value(value), _, Some(name)) => answers[name] = value,
                _ => {}
            }
        }
        Ok(answers)
    }

    fn step(&self, step: &Value, kept: &BTreeMap<String, Kept>) -> Result<Found> {
        let mut found = match step["call"].as_str() {
            Some(name) => self.function(name, &step["args"])?,
            None => {
                let name = step["from"].as_str().unwrap_or_default();
                Found::Object(kept.get(name).ok_or("no step kept this object")?.clone())
            }
        };
        for link in step["chain"].as_array().into_iter().flatten() {
            let Found::Object(object) = found else {
                return Err("a value has no method".into());
            };
            found = self.link(object, link, kept)?;
        }
        Ok(found)
    }

    fn function(&self, name: &str, args: &Value) -> Result<Found> {
        let results = match name {
            "open_results" => OpenResults::open(&self.place(&args["path"])?)?,
            "load_model" => {
                let results = OpenResults::open(&self.place(&args["path"])?)?;
                let all = Kept::of(results.clone());
                // A file without results has one model and no name for it.
                let best = ask(&results, &json!([]), json!({"what": "best"}));
                return Ok(Found::Object(match best {
                    Ok(mut answer) => all.only(json!([answer.record["models"][0]["id"].take()])),
                    Err(_) => all,
                }));
            }
            "predictions" => {
                let given = [
                    ("sample_ids", &args["sample_ids"]),
                    ("predicted", &args["predicted"]),
                    ("measured", &args["measured"]),
                ];
                let store = given_results::of_frame(&table(&given, Value::Null))?;
                let mut made = Kept::of(OpenResults::of_predictions(store));
                made.rows = json!({});
                return Ok(Found::Object(made));
            }
            _ => return Err(format!("no step calls `{name}`").into()),
        };
        Ok(Found::Object(Kept::of(results)))
    }

    /// The path of a file `{"file": name}` of this host.
    fn place(&self, path: &Value) -> Result<PathBuf> {
        let name = path["file"].as_str().ok_or("a path names a file")?;
        Ok(self.file(name))
    }

    fn link(&self, from: Kept, link: &Value, kept: &BTreeMap<String, Kept>) -> Result<Found> {
        let args = &link["args"];
        let name = link["name"].as_str().unwrap_or_default();
        if !link["select"].is_null() {
            return Ok(Found::Object(from.then(link["select"].clone())));
        }
        if !from.rows.is_null() {
            return self.of_predictions(from, name, link);
        }
        Ok(match name {
            "models" => Found::Object(from),
            "best" => {
                let mut answer = ask(&from.results, &json!([]), json!({"what": "best"}))?;
                Found::Object(from.only(json!([answer.record["models"][0]["id"].take()])))
            }
            "inputs" => Found::Object(from.only(from.model()?["inputs"].take())),
            "predictions" => {
                let mut made = from;
                made.rows = args.clone();
                Found::Object(made)
            }
            "add" => {
                let (mut said, given) = (args.clone(), &args["predictions"]["kept"]);
                let fields = said.as_object_mut().ok_or("arguments have names")?;
                fields.remove("predictions");
                let given = match given.as_str() {
                    Some(name) => kept.get(name).ok_or("no such predictions")?.alone()?,
                    None => OpenResults::of_predictions(given_results::of_frame(&table(
                        &[],
                        said.clone(),
                    ))?),
                };
                Found::Object(Kept::of(from.results.add(&given, &typed(&said)?)?))
            }
            "export" => {
                let contents = match &args["contents"] {
                    Value::Null => Contents::default(),
                    contents => Contents::try_from(contents.clone())?,
                };
                let path = self.place(&args["path"])?;
                self.fitted(&from)?.export(&path, &contents)?;
                Found::Value(Value::Null)
            }
            "predict" => {
                let name = args["data"]["input"]
                    .as_str()
                    .ok_or("the rows are an input")?;
                let query = self.rows(name)?;
                let made = self
                    .fitted(&from)?
                    .predictions(query, None, self.library, RUN)?;
                let mut made = Kept::of(made);
                made.rows = json!({});
                Found::Object(made)
            }
            _ => self.answer(&from, link)?,
        })
    }

    /// The fitted model of a selection of one model, or the best one.
    fn fitted(&self, from: &Kept) -> Result<OpenModel> {
        if from.select.is_empty() {
            return Ok(from.results.model(None)?);
        }
        Ok(from.results.model(from.model()?["id"].as_str())?)
    }

    fn of_predictions(&self, mut from: Kept, name: &str, link: &Value) -> Result<Found> {
        let args = &link["args"];
        Ok(match name {
            "filter" => {
                from.rows["filter"] = args["conditions"].clone();
                Found::Object(from)
            }
            "with_measured" => {
                let given = table(&[("measured", &args["values"])], Value::Null);
                let mut made = Kept::of(from.alone()?.with_measured(&given)?);
                made.rows = json!({});
                Found::Object(made)
            }
            "average_scans" => {
                let mut operation = args.clone();
                operation["op"] = json!("average_scans");
                Found::Object(from.then(operation))
            }
            "table" => {
                let mut answer = predicted(&from.results, &from.select(), &from.rows)?;
                Found::Value(answer["table"].take())
            }
            _ => self.answer(&from, link)?,
        })
    }

    /// The value of a link that asks Core.
    fn answer(&self, from: &Kept, link: &Value) -> Result<Found> {
        if link["ask"].is_null() {
            return Err(format!("no step has the link {}", link["name"]).into());
        }
        let mut question = json!({"select": from.select, "ask": link["ask"]});
        if !from.rows.is_null() {
            question["predictions"] = from.rows.clone();
        }
        let mut answer = nirs4all::ask::ask_json(from.results.results(), &question.to_string())?;
        Ok(Found::Value(match answer.tables.first() {
            Some(table) => columns(table),
            None => answer.record["value"].take(),
        }))
    }
}
