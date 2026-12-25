//! Direct call, pipeline and saved model agree for every Methods node.
//!
//!   cargo test --release -p nirs4all --test node_battery -- <output-dir> [<part of a case ID>]
//!
//! The nodes, cases, fixtures and declared refusals are data: `NIRS4ALL_NODE_BATTERY` names
//! the folder (default: conformance/batteries, whose README defines the rules).
//! `N4M_LIBRARY_PATH` names the Methods library. Every comparison is exact unless
//! hosts/rust.json gives a tolerance and its cause. `<output-dir>/rust-status.tsv` gets the
//! status of each case. Without an output directory, as in a plain `cargo test`, nothing runs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use n4m::roles::{method_info, run_procedure, Estimator, FitInputs, ParamType, ParamValue, Params};
use n4m::{Context, Matrix};
use nirs4all::pipeline_workflow::{predict_pipeline, run_pipeline};
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use support::{command, read, typed, Result};

mod support;

type Rows = Vec<Vec<f64>>;
type ById = BTreeMap<String, Vec<f64>>;
/// The training and the validation samples of each fold.
type Folds = BTreeSet<[BTreeSet<String>; 2]>;

const RUN: &str = "run:battery";

fn text(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

fn items(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().into_iter().flatten()
}

fn has(list: &Value, name: &str) -> bool {
    items(list).any(|item| item == name)
}

fn select<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&row| values[row].clone()).collect()
}

fn matrix(rows: &[Vec<f64>]) -> Matrix {
    let (data, cols) = (rows.concat(), rows.first().map_or(0, Vec::len));
    let rows = rows.len();
    Matrix { data, rows, cols }
}

fn rows(matrix: Matrix) -> Rows {
    let rows = matrix.data.chunks(matrix.cols);
    rows.map(<[f64]>::to_vec).collect()
}

/// A fixture.
struct Cohort {
    raw: Value,
    ids: Vec<String>,
    columns: Vec<String>,
    x: Rows,
    y: Rows,
    feature_groups: Vec<i64>,
    train: Vec<usize>,
    test: Vec<usize>,
}

impl Cohort {
    fn new(raw: Value) -> Result<Self> {
        let labels: Option<Vec<Value>> = typed(&raw["labels"])?;
        let y = match labels {
            // A pipeline takes integer classes: text labels are numbered in sorted order.
            Some(labels) if labels[0].is_string() => {
                let sorted: BTreeSet<_> = labels.iter().map(text).collect();
                let code = |label| vec![sorted.range(..text(label)).count() as f64];
                labels.iter().map(code).collect()
            }
            Some(labels) => typed(&labels.into_iter().map(|label| vec![label]).collect())?,
            None if raw["y"][0].is_array() => typed(&raw["y"])?,
            None => typed::<Vec<f64>>(&raw["y"])?
                .into_iter()
                .map(|value| vec![value])
                .collect(),
        };
        let part = |name| {
            let rows = items(&raw["partition"]).enumerate();
            rows.filter(move |(_, part)| *part == name)
                .map(|(row, _)| row)
        };
        let (train, test) = (part("train").collect(), part("test").collect());
        let x: Rows = typed(&raw["x"])?;
        let blocks = items(&raw["blocks"]).filter_map(Value::as_u64).zip(0..);
        Ok(Self {
            ids: typed(&raw["sample_ids"])?,
            columns: (0..x[0].len()).map(|j| format!("f{j}")).collect(),
            feature_groups: blocks.flat_map(|(n, k)| vec![k; n as usize]).collect(),
            raw,
            x,
            y,
            train,
            test,
        })
    }

    /// A field of the fixture for the given rows; empty when the fixture has none.
    fn field<T: DeserializeOwned>(&self, name: &str, rows: &[usize]) -> Result<Vec<T>> {
        let rows = rows.iter().filter_map(|&row| self.raw[name].get(row));
        rows.map(typed).collect()
    }

    /// The rows as an IO dataset record. A target domain is a second source.
    fn record(&self, item: &Value, training: bool) -> Result<Value> {
        let rows = if training { &self.train } else { &self.test };
        let (ids, y, n) = (select(&self.ids, rows), select(&self.y, rows), rows.len());
        let (width, labels) = (y[0].len(), self.raw.get("labels").is_some());
        let source = |name: &str, ids: Vec<String>, x: Rows| {
            json!({"name": name, "sample_ids": ids, "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": self.columns,
                "axis_units": {"wavelength": "nm"},
                "axis_coordinates": {"wavelength": self.raw["axis"]["values"]},
                "array": {"dtype": "float64", "shape": [n, self.columns.len()], "values": x}})
        };
        let mut sources = vec![source("spectra", ids.clone(), select(&self.x, rows))];
        if training && item["inputs"].get("target_domain").is_some() {
            let rows: Vec<_> = rows.iter().rev().copied().collect();
            let (ids, x) = (select(&self.ids, &rows), self.field("x_target", &rows)?);
            sources.push(source("reference", ids, x));
        }
        let y = if labels {
            let codes: Vec<_> = y.iter().map(|row| row[0] as i64).collect();
            json!({"dtype": "int64", "shape": [n], "values": codes})
        } else if width == 1 {
            json!({"dtype": "float64", "shape": [n], "values": y.concat()})
        } else {
            json!({"dtype": "float64", "shape": [n, width], "values": y})
        };
        let grouped = training && item["inputs"].get("groups").is_some();
        let groups: Vec<Value> = self.field("groups", rows)?;
        let groups = json!({"dtype": "int64", "shape": [n], "values": groups});
        let folded = training && item["role"] != "splitter";
        let folds = self.field::<Value>("fold", rows)?.into_iter();
        let folds = folds.map(|fold| folded.then(|| format!("fold.{fold}")));
        let partitions = vec![if training { "train" } else { "predict" }; n];
        let dataset = json!({"schema": "nirs4all.multimodal-dataset", "schema_version": 1,
            "name": "battery", "sample_ids": ids, "sources": sources,
            "task_type": if labels { "classification" } else { "regression" },
            "target_names": (0..width).map(|j| format!("y{j}")).collect::<Vec<_>>(),
            "y": training.then_some(y), "groups": grouped.then_some(groups),
            "partitions": {"dtype": "<U7", "shape": [n], "values": partitions}});
        let folds: Vec<_> = folds.collect();
        Ok(json!({"schema": "nirs4all.dataset.v1", "schema_version": 1,
            "origin_ids": ids, "fold_ids": folds, "dataset": dataset}))
    }
}

/// Parameters for the Methods binding, each with the type that Methods declares.
fn native(context: &Context, id: &str, values: &Map<String, Value>) -> Result<Params> {
    let (mut params, declared) = (Params::new(context, id)?, method_info(id)?.params);
    for (name, value) in values {
        let parameter = declared.iter().find(|p| &p.name == name);
        let value = match parameter.ok_or(format!("unknown {name}"))?.param_type {
            ParamType::Int => ParamValue::Int(typed(value)?),
            ParamType::Double => ParamValue::Double(typed(value)?),
            ParamType::Bool => ParamValue::Bool(typed(value)?),
            ParamType::Enum => ParamValue::Enum(typed(value)?),
            ParamType::IntArray => ParamValue::IntArray(typed(value)?),
            ParamType::DoubleArray => ParamValue::DoubleArray(typed(value)?),
        };
        params.set(name, &value)?;
    }
    Ok(params)
}

#[derive(Clone, Copy)]
struct Case<'a> {
    node: &'a Value,
    item: &'a Value,
    data: &'a Cohort,
    downstream: &'a Value,
    /// A negative control: each fold is fitted on all training rows.
    leak: bool,
}

/// The reference, from direct calls of the Methods binding.
impl<'a> Case<'a> {
    fn with(self, item: &'a Value) -> Self {
        Self { item, ..self }
    }

    /// Every declared default that is active, given explicitly, plus the values of the case.
    fn parameters(&self) -> Result<Map<String, Value>> {
        let given: Map<_, _> = typed(&self.item["parameters"])?;
        let declared = || items(&self.node["parameters"]).map(|p| (text(&p["name"]), p));
        let mut all = given.clone();
        for (name, p) in declared().filter(|(_, p)| !p["default"].is_null()) {
            all.entry(name).or_insert_with(|| p["default"].clone());
        }
        let mut active = all.clone();
        for (name, p) in declared().filter(|(name, _)| !given.contains_key(*name)) {
            if let Some(rule) = p.get("active_when") {
                let current = all.get(text(&rule["parameter"]));
                if !items(&rule["values"]).any(|value| Some(value) == current) {
                    active.remove(name);
                }
            }
        }
        Ok(active)
    }

    /// Call Methods with the inputs of the case for the given rows.
    fn call<T>(&self, fit: &[usize], run: impl FnOnce(&FitInputs) -> Result<T>) -> Result<T> {
        let data = self.data;
        let (x, y) = (matrix(&select(&data.x, fit)), matrix(&select(&data.y, fit)));
        let target = matrix(&data.field("x_target", fit)?);
        let labels: Vec<_> = y.data.iter().map(|label| *label as i64).collect();
        let groups: Vec<i64> = data.field("groups", fit)?;
        let weight: Vec<f64> = data.field("sample_weight", fit)?;
        let axis: Vec<f64> = typed(&data.raw["axis"]["values"])?;
        let blocks: Option<Vec<i64>> = typed(&data.raw["blocks"])?;
        let blocks = blocks.unwrap_or_default();
        let mut inputs = FitInputs::new(x.as_ref());
        for (name, _) in self.item["inputs"].as_object().into_iter().flatten() {
            inputs = match name.as_str() {
                "y" => inputs.y(y.as_ref()),
                "labels" => inputs.labels(&labels),
                "groups" => inputs.groups(&groups),
                "sample_weight" => inputs.sample_weight(&weight),
                "axis" => inputs.axis(&axis),
                "blocks" => inputs.blocks(&blocks),
                "feature_groups" => inputs.feature_groups(&data.feature_groups),
                "target_domain" => inputs.x_target(target.as_ref()),
                other => return Err(format!("unknown input {other}").into()),
            };
        }
        run(&inputs)
    }

    fn fit_predict(&self, params: &Params, fit: &[usize], query: &[usize]) -> Result<Rows> {
        let (mut x, mut y) = (select(&self.data.x, fit), select(&self.data.y, fit));
        let mut probe = matrix(&select(&self.data.x, query));
        let (ctx, id) = (&Context::new()?, params.method_id());
        let role = text(&self.item["role"]);
        let takes_y = self.item["inputs"].get("y").is_some();
        if role == "augmenter" {
            let run = |inputs: &FitInputs| Ok(run_procedure(ctx, id, Some(params), inputs)?);
            let made = self.call(fit, run)?;
            x.extend(rows(made.double_matrix("X")?));
            let children = takes_y.then(|| made.double_matrix("Y")).transpose()?;
            y.extend(children.map_or(y.clone(), rows));
        } else if role != "splitter" {
            let mut model = Estimator::new(ctx, id, Some(params))?;
            self.call(fit, |inputs| Ok(model.fit(ctx, inputs)?))?;
            if role == "classifier" {
                let labels = model.predict_labels(ctx, probe.as_ref())?.into_iter();
                return Ok(labels.map(|label| vec![label as f64]).collect());
            } else if role == "filter" {
                let target = takes_y.then(|| matrix(&y));
                let target = target.as_ref().map(Matrix::as_ref);
                let keep = model.apply_mask(ctx, matrix(&x).as_ref(), target)?;
                let kept: Vec<_> = (0..keep.len()).filter(|&row| keep[row]).collect();
                (x, y) = (select(&x, &kept), select(&y, &kept));
            } else if has(&self.item["compare"], "transform") {
                x = rows(model.transform(ctx, matrix(&x).as_ref())?);
                probe = model.transform(ctx, probe.as_ref())?;
            } else {
                return Ok(rows(model.predict(ctx, probe.as_ref())?));
            }
        }
        let id = text(&self.downstream["method_id"]);
        let params = native(ctx, id, &typed(&self.downstream["parameters"])?)?;
        let mut ridge = Estimator::new(ctx, id, Some(&params))?;
        let (x, y) = (matrix(&x), matrix(&y));
        ridge.fit(ctx, &FitInputs::new(x.as_ref()).y(y.as_ref()))?;
        Ok(rows(ridge.predict(ctx, probe.as_ref())?))
    }

    /// The folds, the predictions out of fold (averaged over repeats) and those after a refit.
    fn direct(&self) -> Result<(Folds, ById, ById)> {
        let (ctx, data, id) = (&Context::new()?, self.data, text(&self.node["id"]));
        let params = &native(ctx, id, &self.parameters()?)?;
        let folds: Vec<i64> = data.field("fold", &data.train)?;
        let part = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
            let places = (0..folds.len()).filter(|&place| keep(place));
            places.map(|place| data.train[place]).collect()
        };
        let declared = |k| [part(&|at| folds[at] != k), part(&|at| folds[at] == k)];
        let mut splits: Vec<_> = (0..4).map(declared).collect();
        let drawn = self.item["role"] == "splitter";
        if drawn {
            let run = |inputs: &FitInputs| Ok(run_procedure(ctx, id, Some(params), inputs)?);
            let made = self.call(&data.train, run)?.folds()?;
            // The rows stay in the order of the splitter: the last bits of a fit depend on it.
            let split = |rows: &Vec<i64>| rows.iter().map(|&at| data.train[at as usize]).collect();
            let made = made.iter().map(|fold| [&fold.train, &fold.test].map(split));
            splits = made.collect();
        }
        let mut visits: BTreeMap<usize, Rows> = BTreeMap::new();
        for [fit, held] in &splits {
            let fit = if self.leak { &data.train } else { fit };
            let values = self.fit_predict(params, fit, held)?;
            for (&row, value) in held.iter().zip(values) {
                visits.entry(row).or_default().push(value);
            }
        }
        let mean = |rows: Rows| -> Vec<f64> {
            let sum = |j| rows.iter().map(|row| row[j]).sum::<f64>();
            let sums = (0..rows[0].len()).map(sum);
            sums.map(|sum| sum / rows.len() as f64).collect()
        };
        let oof = visits.into_iter();
        let oof = oof.map(|(row, values)| (data.ids[row].clone(), mean(values)));
        // One declared fold is a hold-out: the model is the one fitted on its training rows.
        let holdout = drawn && splits.len() == 1;
        let refit = if holdout { &splits[0][0] } else { &data.train };
        let test = self.fit_predict(params, refit, &data.test)?;
        let test = select(&data.ids, &data.test).into_iter().zip(test);
        let named = |rows: &Vec<usize>| select(&data.ids, rows).into_iter().collect();
        let folds = splits.iter().map(|fold| fold.each_ref().map(named));
        Ok((folds.collect(), oof.collect(), test.collect()))
    }
}

/// The same case through the public functions of the crate.
impl Case<'_> {
    /// The case as a recipe: only its own parameters, no default.
    fn recipe(&self) -> Result<Value> {
        let (data, node) = (self.data, self.node);
        let transforms = has(&self.item["compare"], "transform");
        let role = match text(&self.item["role"]) {
            "transform" if has(&node["roles"], "selector") => "selector",
            "transform" | "multi_source" if transforms => "transformer",
            "multi_source" => "regressor",
            "filter" => "sample_filter",
            role => role,
        };
        let params = &self.item["parameters"];
        let mut step = json!({"method_id": node["id"], "role": role, "params": params});
        if has(&node["capabilities"], "retains_training_rows") {
            step["allow_training_rows_in_artifact"] = json!(true);
        }
        if role == "augmenter" {
            let policy = json!({"sample_scope": "train_only", "feature_scope": "none"});
            step["augmentation_policy"] = policy;
        }
        for (name, _) in self.item["inputs"].as_object().into_iter().flatten() {
            let (name, value) = match name.as_str() {
                "axis" => ("axis", json!({"source": true, "unit": "nm"})),
                "groups" => ("groups", json!({"relations": true})),
                "blocks" => ("blocks", data.raw["blocks"].clone()),
                "sample_weight" => {
                    let weight = data.field::<f64>("sample_weight", &data.train)?;
                    let ids = select(&data.ids, &data.train).into_iter();
                    let values: BTreeMap<_, _> = ids.zip(weight).collect();
                    ("sample_weight", json!({ "values": values }))
                }
                "feature_groups" => {
                    let groups = data.columns.iter().zip(&data.feature_groups);
                    let groups: BTreeMap<_, _> = groups.collect();
                    ("feature_groups", json!({ "features": groups }))
                }
                "target_domain" => ("target_source", json!(1)),
                _ => continue,
            };
            step["fit_inputs"][name] = value;
        }
        let mut steps = vec![step];
        if !["regressor", "classifier"].contains(&role) {
            steps.push(
                json!({"method_id": self.downstream["method_id"], "role": "regressor",
                "params": self.downstream["parameters"]}),
            );
        }
        Ok(json!({"steps": steps, "candidates": [{}]}))
    }

    /// Compare the case with its direct call, then with its saved files in a new process.
    /// False when Methods refuses the case, as declared.
    fn run(&self, library: &Path, limit: &Value, stage: &mut &str) -> Result<bool> {
        let declared = &self.item["direct"];
        let refused = declared["outcome"] == "refused";
        *stage = "direct";
        let expected = match self.direct() {
            Ok(_) if refused => return Err("Methods accepted a declared refusal".into()),
            Err(error) if refused && mentions(&*error, declared) => None,
            result => Some(result?),
        };
        *stage = "pipeline";
        let (record, recipe) = (self.data.record(self.item, true)?, self.recipe()?);
        // A survival model predicts a risk, which is not its response (time and event).
        let survival = self.data.raw.get("y_columns").is_some();
        let mut request = json!({"dataset": record, "pipeline": recipe});
        if survival {
            request["prediction_names"] = json!(["risk"]);
        }
        let model = match run_pipeline(&request, "spectra", library, RUN) {
            Ok(_) if refused => return Err("the pipeline accepted what Methods refuses".into()),
            Err(error) if refused && mentions(&error, declared) => return Ok(false),
            result => result?,
        };
        let (folds, oof, test) = expected.ok_or("no reference")?;
        let (found_folds, found) = reported(&model)?;
        compare(&found, &oof, limit)?;
        if found_folds.is_some_and(|found| found != folds) {
            return Err("the folds differ from the direct folds".into());
        }
        *stage = "export";
        let folder = tempfile::tempdir()?;
        let file = |name: &str| folder.path().join(name);
        if !survival {
            let flags = json!({"destination": file("model.json")});
            command("pipeline-export", &model, &flags)?;
        }
        std::fs::write(file("recipe.json"), recipe.to_string())?;
        let mut flags = json!({"archive": file("model.n4a"), "recipe": file("recipe.json"),
            "source-id": "spectra", "run-id": RUN, "container-id": "container:battery",
            "methods-library": library, "methods-library-sha256": library_sha256()?,
            "embed-training-record": "false"});
        if survival {
            flags["prediction-names"] = json!(r#"["risk"]"#);
        }
        let archive = &command("n4a-produce", &record, &flags)?["archive_sha256"];
        let query = self.data.record(self.item, false)?;
        let saved = json!({"query": query, "test": test, "limit": limit, "archive": archive});
        std::fs::write(file("saved.json"), saved.to_string())?;
        *stage = "replay";
        let mut process = std::process::Command::new(std::env::current_exe()?);
        let done = process.arg(folder.path()).arg("--replay").output()?;
        if !done.status.success() {
            return Err(String::from_utf8_lossy(&done.stderr).into());
        }
        Ok(true)
    }
}

fn library_sha256() -> Result<String> {
    let attested = nirs4all::methods_runtime_attestation()?;
    Ok(attested.runtime.library_sha256)
}

/// The message holds the status and the detail that Methods declares.
fn mentions(message: &(impl ToString + ?Sized), declared: &Value) -> bool {
    let message = message.to_string();
    let status = text(&declared["status"]).to_lowercase().replace('_', "");
    let words = message.to_lowercase().replace([' ', '_'], "");
    words.contains(&status) && message.contains(text(&declared["detail"]))
}

fn by_id(block: &Value) -> Result<ById> {
    let ids = items(block.get("unit_ids").unwrap_or(&block["sample_ids"]));
    let ids = ids.map(|unit| text(unit.get("id").unwrap_or(unit)).to_owned());
    Ok(ids.zip(typed::<Rows>(&block["values"])?).collect())
}

/// What the pipeline reports: folds and out-of-fold predictions, by sample ID.
fn reported(model: &Value) -> Result<(Option<Folds>, ById)> {
    let mut oof = ById::new();
    for block in items(&model["blocks"]).filter(|block| !block["fold_id"].is_null()) {
        oof.extend(by_id(block)?);
    }
    if !oof.is_empty() {
        return Ok((None, oof));
    }
    let outcome = &model["training_outcome"];
    let mut averages = items(&outcome["oof_averages"]).map(|entry| &entry["predictions"]);
    let average = averages.find(|b| b["partition"] == "validation" && b["fold_id"] == "avg");
    let folds = items(&outcome["effective_plan"]["fold_set"]["folds"]);
    let folds = folds.map(|fold| {
        let (train, validation) = (&fold["train_sample_ids"], &fold["validation_sample_ids"]);
        Ok([typed(train)?, typed(validation)?])
    });
    let folds = folds.collect::<Result<_>>()?;
    Ok((Some(folds), by_id(average.ok_or("no average")?)?))
}

/// The same sample IDs with equal values, in every bit or within the declared tolerance.
fn compare(actual: &ById, expected: &ById, limit: &Value) -> Result<()> {
    let part = |name: &str| limit[name].as_f64().unwrap_or(0.0);
    let (rtol, atol) = (part("rtol"), part("atol"));
    let close = |(a, b): (&f64, &f64)| a == b || (a - b).abs() <= atol + rtol * b.abs();
    let same = |id: &&String| match (actual.get(*id), expected.get(*id)) {
        (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(close),
        _ => false,
    };
    let ids: BTreeSet<_> = actual.keys().chain(expected.keys()).collect();
    let differ: Vec<_> = ids.into_iter().filter(|id| !same(id)).collect();
    let Some(&id) = differ.first() else {
        return Ok(());
    };
    let (a, b) = (actual.get(id), expected.get(id));
    Err(format!("{} rows differ: {id}: {a:?} != {b:?}", differ.len()).into())
}

/// In a new process: predict the test rows of a case from its saved files only.
fn replay(folder: &Path, library: &Path) -> Result<()> {
    let saved = read(&folder.join("saved.json"))?;
    let (query, test) = (&saved["query"], typed(&saved["test"])?);
    let check = |block: &Value| compare(&by_id(block)?, &test, &saved["limit"]);
    let package = folder.join("model.json");
    if package.is_file() {
        let model = command("pipeline-load", &read(&package)?, &json!({}))?;
        let x = &query["dataset"]["sources"][0]["array"]["values"];
        let request = json!({"model": model, "sample_ids": query["origin_ids"], "x": x});
        let reply = predict_pipeline(&request, library, RUN)?;
        check(&reply["outputs"][0]["predictions"][0])?;
    }
    let flags = json!({"archive": folder.join("model.n4a"), "source-id": "spectra",
        "expected-archive-sha256": saved["archive"], "entrypoint": "predict-external",
        "partition": "predict", "request-id": "predict:battery", "run-id": RUN,
        "methods-library": library, "methods-library-sha256": library_sha256()?});
    check(&command("n4a-predict", query, &flags)?)
}

/// Methods names a missing required input or parameter.
fn check_refusals(case: Case) -> Vec<String> {
    let mut problems = Vec::new();
    for refusal in items(&case.node["refusals"]) {
        let mut item = case.item.clone();
        for part in ["input", "parameter"] {
            if let Some(values) = item[format!("{part}s")].as_object_mut() {
                values.remove(text(&refusal[format!("without_{part}")]));
            }
        }
        let found = case.with(&item).direct();
        let message = found.map_or_else(|error| error.to_string(), |_| "accepted".into());
        if !mentions(&message, refusal) {
            problems.push(format!("{}: {refusal}: {message}", case.node["id"]));
        }
    }
    problems
}

/// The comparison must see a leak, shuffled rows, another parameter and another fitted state.
fn negative_controls(case: Case) -> Result<()> {
    let mut item = case.item.clone();
    item["parameters"]["n_components"] = json!(1);
    let (_, oof, test) = case.direct()?;
    let (_, leak, _) = Case { leak: true, ..case }.direct()?;
    let (_, other, state) = case.with(&item).direct()?;
    let next = oof.values().cycle().skip(1).cloned();
    let shuffled = oof.keys().cloned().zip(next).collect();
    let same = |changed: &ById, good: &ById| compare(changed, good, &Value::Null).is_ok();
    if [&leak, &shuffled, &other]
        .iter()
        .any(|changed| same(changed, &oof))
        || same(&state, &test)
    {
        return Err("a negative control is not seen".into());
    }
    println!("negative controls: leak, shuffled rows, parameter and fitted state are seen");
    Ok(())
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    // Cargo gives its test filters to every test program: only a folder or an absolute path is an
    // output directory. A missing folder is created: a skip would look like a battery that passed.
    let output = arguments.first().map(PathBuf::from);
    if let Some(path) = output.as_ref().filter(|path| path.is_absolute()) {
        std::fs::create_dir_all(path)?;
    }
    let Some(output) = output.filter(|path| path.is_dir()) else {
        println!("SKIP: no output directory; see conformance/batteries/README.md");
        return Ok(());
    };
    let library = std::env::var_os("N4M_LIBRARY_PATH").ok_or("N4M_LIBRARY_PATH is required")?;
    let library = &std::fs::canonicalize(library)?;
    nirs4all::methods::configure_methods_runtime_for_source(library)?;
    let selected = arguments.get(1).map_or("", String::as_str);
    if selected == "--replay" {
        return replay(&output, library);
    }
    let default = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../conformance/batteries");
    let pack = std::env::var_os("NIRS4ALL_NODE_BATTERY").map_or(default, PathBuf::from);
    let battery = read(&pack.join("nodes.v0.json"))?;
    let host = read(&pack.join("hosts/rust.json"))?;
    let mut fixtures = BTreeMap::new();
    for path in std::fs::read_dir(pack.join("fixtures"))? {
        let raw = read(&path?.path())?;
        fixtures.insert(text(&raw["id"]).to_owned(), Cohort::new(raw)?);
    }
    let mut table = String::from("library\tcase\trole\tstatus\tdetail\n");
    let (mut counts, mut problems) = (BTreeMap::new(), Vec::new());
    let cases = items(&battery["nodes"])
        .flat_map(|node| items(&node["cases"]).map(move |item| (node, item)));
    for (node, item) in cases.filter(|(_, item)| text(&item["id"]).contains(selected)) {
        let (id, role) = (text(&item["id"]), text(&item["role"]));
        let case = Case {
            node,
            item,
            data: &fixtures[text(&item["fixture"])],
            downstream: &battery["downstream"]["regression"],
            leak: false,
        };
        if item == &node["cases"][0] {
            problems.extend(check_refusals(case));
        }
        if id == "models.pls.pls_regression#regressor" {
            negative_controls(case)?;
        }
        let limit = host["tolerances"].get(id);
        let limit = limit.unwrap_or(&host["tolerances"][format!("role:{role}")]);
        let (refusal, mut stage) = (&host["refusals"][id], "");
        let outcome = case.run(library, limit, &mut stage);
        let outcome = outcome.map_err(|error| error.to_string());
        let declared =
            |error: &str| refusal["stage"] == stage && error.contains(text(&refusal["message"]));
        let (status, detail) = match outcome {
            Err(error) if declared(&error) && refusal["kind"] == "defect" => ("defect", error),
            Err(error) if declared(&error) => ("refused by the SDK", error),
            Err(error) => ("failed", format!("{stage}: {error}")),
            Ok(_) if !refusal.is_null() => ("failed", "the declared refusal is not seen".into()),
            Ok(false) => ("refused by Methods", String::new()),
            Ok(true) if limit.is_null() => ("equal", String::new()),
            Ok(true) => ("equal within tolerance", text(&limit["reason"]).into()),
        };
        if status == "failed" {
            problems.push(format!("{id}: {detail}"));
        }
        *counts.entry(status).or_insert(0) += 1;
        let detail = detail.replace(char::is_whitespace, " ");
        table += &format!("methods\t{id}\t{role}\t{status}\t{detail}\n");
    }
    std::fs::write(output.join("rust-status.tsv"), table)?;
    println!("{counts:?}");
    if problems.is_empty() {
        return Ok(());
    }
    Err(problems.join("\n").into())
}
