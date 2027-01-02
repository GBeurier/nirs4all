//! Recipes with operators of a host language. The numbers of scikit-learn are checked by the
//! `host.*` scenarios and by the tests of the Python binding.
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use super::*;
use crate::methods::host::{
    with_hosts, FewerComponents, Host, HostAction, HostAnswer, HostCall, HostError, HostOperator,
};
use crate::pipeline_workflow::dsl_metadata_filter::REASON;
use crate::pipeline_workflow::dsl_rows::EXCLUDED_ROWS;
use dag_ml_core::runtime::NumericMatrix;
use dag_ml_core::FitObservation;
use dag_ml_results::store::{Partition, RowRole, Search};
use nirs4all_io_core::dataset::Cell;

#[path = "recipe_archive_tests.rs"]
mod archive;
#[path = "dsl_explain_tests.rs"]
mod explain;
#[path = "dsl_jobs_tests.rs"]
mod jobs;
#[path = "pipeline_steps_tests.rs"]
mod steps;

const LINE: &str = "toy:lib.Line";
const CENTER: &str = "toy:lib.Center";

/// `lib.Center` subtracts the column means, `lib.Line` is a line on the first column, whose
/// `warm_start` goes half of the way from the slope of the start to its own,
/// `lib.Shift` adds its seed to each cell of its copies, `lib.Low` keeps the rows whose
/// first cell is below the mean, `lib.Root` is a square root and `lib.LowTarget` those whose target is,
/// `lib.Noise` predicts its seed, `lib.Nearest` is a classifier with the nearest class
/// mean, `lib.Net` is one of these two after its role, `lib.Halves` splits in two,
/// `lib.Broken` refuses. `lib.Few` is a line that was asked for two components. `lib.Own` doubles the rows of its fit and leaves the others. `lib.Read` makes the sum of an image, or the number and one mark for
/// "clay" of each row of a table. `lib.Fusion` is a line that takes its sources apart.
/// `lib.Labelled` takes its slope from the name and group and its offset from metadata.
pub(crate) struct Toy {
    language: &'static str,
    /// Version of `toy-lib`; 3 does not read an older state.
    version: &'static str,
    /// Digest of the code of its operators.
    code: &'static str,
    models: Mutex<BTreeMap<u64, Vec<f64>>>,
    calls: Mutex<Vec<Value>>,
    /// The samples and the columns of each fit.
    tables: Mutex<Vec<(Vec<String>, NumericMatrix)>>,
    study: Mutex<BTreeMap<String, Value>>,
    prunes: bool,
    /// Those of `n_jobs`.
    workers: Mutex<Vec<Arc<Toy>>>,
}

pub(crate) fn toy(language: &'static str) -> Arc<Toy> {
    Arc::new(Toy {
        language,
        version: "1.4.0",
        code: "a1",
        models: Mutex::default(),
        calls: Mutex::default(),
        tables: Mutex::default(),
        study: Mutex::default(),
        prunes: language == "python",
        workers: Mutex::default(),
    })
}

fn operator(name: &str) -> Option<Value> {
    let (role, capabilities, inputs) = match name {
        "lib.Center" | "lib.Log" => (
            "transformer",
            json!(["inverse_transform", "column_aligned"]),
            json!({}),
        ),
        "lib.Shift" => ("augmenter", json!([]), json!({"y": "optional"})),
        "lib.Root" | "lib.Read" | "lib.Own" | "lib.Best" | "lib.Kept" => {
            ("transformer", json!([]), json!({}))
        }
        "lib.Fusion" => (
            "regressor",
            json!(["reads_sources"]),
            json!({"y": "required"}),
        ),
        "lib.Cut" => ("transformer", json!(["discretizer"]), json!({})),
        "lib.Low" => ("sample_filter", json!([]), json!({})),
        "lib.LowTarget" => ("sample_filter", json!([]), json!({"y": "required"})),
        "lib.Site" => (
            "sample_filter",
            json!([]),
            json!({"x": "none", "y": "none", "metadata": "required"}),
        ),
        "lib.Line" | "lib.Few" | "lib.Noise" | "lib.Broken" => (
            "regressor",
            json!(["warm_start"][usize::from(name != "lib.Line")..]),
            json!({"y": "required", "sample_weight": "optional", "groups": "optional"}),
        ),
        "lib.Labelled" => (
            "regressor",
            json!(["labelled_rows"]),
            json!({"y": "required"}),
        ),
        "lib.Nearest" => (
            "classifier",
            json!(["predict_proba"]),
            json!({"y": "required"}),
        ),
        "lib.Net" => {
            return Some(json!({
                "roles": ["regressor", "classifier"],
                "capabilities": ["open_params", "reads_views", "watched_training"], "inputs": {"y": "required"},
            }))
        }
        // A metric has no place in a graph, so no role of a step.
        "lab.Worst" | "lab.Fails" => return Some(json!({"roles": [], "params": []})),
        "lib.Halves" => ("splitter", json!([]), json!({"x": "none", "y": "optional"})),
        _ => return None,
    };
    let mut answer = json!({
        "roles": [role], "capabilities": capabilities, "inputs": inputs,
        "params": [{"name": "slope", "type": "any", "default": 1}],
    });
    match name {
        "lib.Site" => answer["params"][0]["name"] = json!("drop"),
        "lib.Center" | "lib.Log" => answer["columns"] = json!({"form": "exact"}),
        "lib.Best" => answer["columns"] = json!({"form": "exact", "columns": 3}),
        "lib.Fusion" => {
            let reads = json!({"name": "reads", "type": "any", "default": []});
            answer["params"].as_array_mut().unwrap().push(reads);
        }
        "lib.Kept" => answer["columns"] = json!({"form": "at_most"}),
        "lib.Shift" => {
            let scope = json!({"name": "variation_scope", "type": "any", "default": "batch"});
            answer["params"].as_array_mut().unwrap().push(scope);
        }
        _ => (),
    }
    Some(answer)
}

/// The operator that does the work of a call.
fn acting<'a>(call: &HostCall<'a>) -> &'a str {
    match (call.operator, call.task.role) {
        ("lib.Net", Some("classifier")) => "lib.Nearest",
        ("lib.Net", Some("regressor")) | ("lib.Fusion" | "lib.Few", _) => "lib.Line",
        ("lib.Net", role) => panic!("{role:?}"),
        (operator, _) => operator,
    }
}

fn mean(values: impl Iterator<Item = f64> + Clone) -> f64 {
    values.clone().sum::<f64>() / values.count() as f64
}

fn column(x: &NumericMatrix, col: usize) -> impl Iterator<Item = f64> + Clone + '_ {
    x.values.iter().skip(col).step_by(x.cols).copied()
}

impl Toy {
    fn fit(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        let x = call.rows.x.unwrap();
        let ids = call.rows.sample_ids.iter().map(ToString::to_string);
        let table = (ids.collect(), x.clone());
        self.tables.lock().unwrap().push(table);
        let mut answer = HostAnswer::default();
        let model = match acting(call) {
            "lib.Shift" => vec![(call.task.seed.unwrap() % 7) as f64 + mean(column(x, 0))],
            "lib.Root" | "lib.Log" | "lib.Read" | "lib.Site" | "lib.Labelled" => vec![],
            "lib.Own" => {
                let values = x.values.iter().map(|v| 2. * v).collect();
                answer.values = Some(NumericMatrix { values, ..*x });
                vec![]
            }
            "lib.Low" => vec![mean(column(x, 0))],
            "lib.Cut" => {
                let point = mean(column(x, 0));
                answer.result = Some(json!([[point]]));
                vec![point]
            }
            "lib.LowTarget" => vec![mean(call.rows.y.unwrap().values.iter().copied())],
            "lib.Center" => (0..x.cols).map(|col| mean(column(x, col))).collect(),
            "lib.Line" => {
                let y = &call.rows.y.unwrap().values;
                let (mx, my) = (mean(column(x, 0)), mean(y.iter().copied()));
                let products = column(x, 0).zip(y).map(|(x, y)| (x - mx) * (y - my));
                let slope = products.sum::<f64>()
                    / column(x, 0).map(|x| (x - mx).powi(2)).sum::<f64>()
                    * call.params.get("slope").map_or(1., |v| v.as_f64().unwrap());
                let start = call.state.map(|state| state[..8].try_into().unwrap());
                let start = start.map_or(slope, f64::from_le_bytes);
                let slope = (start + slope) / 2.;
                vec![slope, my - slope * mx]
            }
            "lib.Noise" => {
                answer.seeded = vec!["random_state".into()];
                vec![0., (call.task.seed.unwrap() % 1000) as f64]
            }
            "lib.Nearest" => {
                let y = &call.rows.y.unwrap().values;
                let classes = y.iter().map(|v| *v as i64).collect::<BTreeSet<_>>();
                answer.classes = Some(classes.iter().copied().collect());
                let of = |class: i64| {
                    let rows = column(x, 0)
                        .zip(y)
                        .filter(move |(_, y)| **y as i64 == class);
                    mean(rows.map(|(x, _)| x))
                };
                classes
                    .iter()
                    .flat_map(|class| [*class as f64, of(*class)])
                    .collect()
            }
            _ => {
                return Err(HostError {
                    message: "ValueError: too few rows".into(),
                    refused: true,
                    pruned: false,
                })
            }
        };
        answer.components = (call.operator == "lib.Few").then(|| FewerComponents {
            model: "Few".into(),
            asked: 2,
            found: 1,
        });
        answer.note = (!call.rows.views.is_empty()).then(|| "Net reads views.".into());
        let mut models = self.models.lock().unwrap();
        // A handle stays unique after a release.
        let handle = self.calls.lock().unwrap().len() as u64;
        models.insert(handle, model);
        answer.handle = Some(handle);
        Ok(answer)
    }

    fn apply(&self, call: &HostCall<'_>) -> NumericMatrix {
        let (x, model) = (
            call.rows.x.unwrap(),
            self.models.lock().unwrap()[&call.handle.unwrap()].clone(),
        );
        let low = |v: f64| f64::from(u8::from(v < model[0]));
        let (cols, values) = match (acting(call), call.action) {
            ("lib.Shift", _) => (x.cols, x.values.iter().map(|v| v + model[0]).collect()),
            ("lib.Own", _) => (x.cols, x.values.clone()),
            ("lib.Log", action) => {
                let transform = if action == HostAction::InverseTransform {
                    f64::exp
                } else {
                    f64::ln
                };
                (x.cols, x.values.iter().copied().map(transform).collect())
            }
            ("lib.Root", _) => (x.cols, x.values.iter().map(|v| v.sqrt()).collect()),
            ("lib.Read", _) => {
                let [source] = call.rows.sources.as_slice() else {
                    panic!("one source")
                };
                let clay = |row: usize| source.words.as_ref()?[1][row];
                let rows = x.values.chunks(x.cols);
                match source.shape {
                    Some(shape) => {
                        assert_eq!(shape, [2, 2]);
                        (1, rows.map(|row| row.iter().sum()).collect())
                    }
                    None => {
                        let clay = |row| f64::from(clay(row) == Some(r#""clay""#));
                        let cells = |(i, row): (usize, &[f64])| [row[0], clay(i)];
                        (2, rows.enumerate().flat_map(cells).collect())
                    }
                }
            }
            ("lib.Low", _) => (1, column(x, 0).map(low).collect()),
            ("lib.Cut", _) => (1, column(x, 0).map(|v| 1. - low(v)).collect()),
            ("lib.Site", _) => {
                let dropped = &call.params["drop"];
                let kept = |cell: Cell| f64::from(u8::from(cell.json() != *dropped));
                (1, call.rows.metadata["site"].cells().map(kept).collect())
            }
            ("lib.LowTarget", _) => {
                let y = call.rows.y.unwrap();
                (1, y.values.iter().copied().map(low).collect())
            }
            ("lib.Center", action) => {
                let sign = f64::from(action == HostAction::InverseTransform) * 2. - 1.;
                let shift = |(i, v): (usize, &f64)| v + sign * model[i % x.cols];
                (x.cols, x.values.iter().enumerate().map(shift).collect())
            }
            ("lib.Labelled", _) => {
                let rows = &call.rows;
                let predict = |(i, value): (usize, f64)| {
                    let name = rows.sample_ids[i].as_str();
                    let group = rows.group_names.as_ref().unwrap()[i];
                    let slope = name[1..].parse::<f64>().unwrap() + group.parse::<f64>().unwrap();
                    let Cell::Text(offset) = rows.metadata["offset"].cell(i) else {
                        panic!("a text")
                    };
                    slope * value + offset.parse::<f64>().unwrap()
                };
                (1, column(x, 0).enumerate().map(predict).collect())
            }
            ("lib.Nearest", action) => {
                let pairs = model.chunks(2).collect::<Vec<_>>();
                let rows = column(x, 0).map(|x| {
                    let near = |pair: &&[f64]| (x - pair[1]).abs();
                    let best = (0..pairs.len())
                        .min_by(|a, b| near(&pairs[*a]).total_cmp(&near(&pairs[*b])));
                    best.unwrap()
                });
                match action {
                    HostAction::Predict => (1, rows.map(|best| pairs[best][0]).collect()),
                    _ => {
                        let share = |best: usize| {
                            (0..pairs.len()).map(move |i| f64::from(u8::from(i == best)))
                        };
                        (pairs.len(), rows.flat_map(share).collect())
                    }
                }
            }
            _ => (1, column(x, 0).map(|x| model[0] * x + model[1]).collect()),
        };
        NumericMatrix {
            rows: x.rows,
            cols,
            values,
        }
    }
}

impl Host for Toy {
    fn language(&self) -> &str {
        self.language
    }

    fn worker(&self) -> Result<Option<Arc<dyn Host>>, HostError> {
        let worker = toy(self.language);
        self.workers.lock().unwrap().push(Arc::clone(&worker));
        Ok(Some(worker))
    }

    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        self.calls
            .lock()
            .unwrap()
            .push(serde_json::to_value(call).unwrap());
        let mut answer = HostAnswer::default();
        match call.action {
            HostAction::Describe if call.params.get("slope") == Some(&json!("steep")) => {
                return Err(HostError {
                    message: "TypeError: slope is a number".into(),
                    refused: true,
                    pruned: false,
                })
            }
            HostAction::Describe => {
                let library = Some(format!("toy-lib {}", self.version));
                answer.operator = operator(call.operator).map(|value| HostOperator {
                    library,
                    code: Some(self.code.into()),
                    ..serde_json::from_value(value).unwrap()
                });
                // The filter of a step says what it reads, and its class does not.
                if let (None, Some(class)) = (call.task.role, &mut answer.operator) {
                    class.inputs.remove("metadata");
                }
                if let (Some(reads), Some(step)) = (call.params.get("reads"), &mut answer.operator)
                {
                    step.sources = serde_json::from_value(reads.clone()).unwrap();
                }
            }
            HostAction::Fit => return self.fit(call),
            HostAction::Split => {
                let half = call.rows.x.unwrap().rows / 2;
                let fold = |held: std::ops::Range<usize>| {
                    let train = (0..2 * half).filter(|row| !held.contains(row));
                    json!({"train": train.collect::<Vec<_>>(), "validation": held.collect::<Vec<_>>()})
                };
                let folds = json!([fold(0..half), fold(half..2 * half)]);
                answer.folds = serde_json::from_value(folds).unwrap();
            }
            HostAction::Export => {
                let model = &self.models.lock().unwrap()[&call.handle.unwrap()];
                let state: Vec<_> = model.iter().flat_map(|v| v.to_le_bytes()).collect();
                answer.state = Some(state.into());
            }
            HostAction::Load if self.version.starts_with('3') => {
                return Err(HostError {
                    message: "this library cannot read the state".into(),
                    refused: false,
                    pruned: false,
                })
            }
            HostAction::Load => {
                let values = call.state.unwrap().chunks_exact(8);
                let model = values.map(|v| f64::from_le_bytes(v.try_into().unwrap()));
                let model = model.collect::<Vec<_>>();
                if call.operator == "lib.Nearest" {
                    answer.classes = Some(model.chunks(2).map(|pair| pair[0] as i64).collect());
                }
                let handle = self.calls.lock().unwrap().len() as u64;
                self.models.lock().unwrap().insert(handle, model);
                answer.handle = Some(handle);
            }
            // A study that goes through the choices of each parameter from the last one.
            HostAction::OpenStudy => {
                let handle = self.calls.lock().unwrap().len() as u64;
                self.models.lock().unwrap().insert(handle, Vec::new());
                self.study.lock().unwrap().clone_from(call.params);
                answer.handle = Some(handle);
            }
            HostAction::AskTrial => {
                let study = self.study.lock().unwrap();
                let trial = call.params["trial"].as_u64().unwrap() as usize;
                if let Some(name) = call.params.get("name") {
                    let parameter = &study["parameters"][name.as_str().unwrap()];
                    let count = parameter["labels"].as_array().unwrap().len();
                    answer.result = Some(json!(count - 1 - trial % count));
                } else if study["sampler"] != "grid"
                    || trial != 2
                    || call.params.contains_key("sampler")
                {
                    answer.result = Some(json!(
                        trial % study["structures"].as_u64().unwrap() as usize
                    ));
                }
            }
            HostAction::ReportTrial => {
                let stops = call.params["trial"] == 1;
                answer.result = Some(json!(self.prunes && stops));
            }
            HostAction::TellTrial => {}
            HostAction::Score if call.operator == "lab.Fails" => {
                return Err(HostError {
                    message: "ZeroDivisionError: no spread".into(),
                    refused: false,
                    pruned: false,
                })
            }
            // The largest error, which costs more when the prediction is too high.
            HostAction::Score => {
                let (truth, made) = (call.rows.y.unwrap(), call.rows.x.unwrap());
                let high = call
                    .params
                    .get("high")
                    .map_or(1.0, |high| high.as_f64().unwrap());
                let errors = made.values.iter().zip(truth.values.iter());
                let costs = errors.map(|(made, truth)| match made > truth {
                    true => (made - truth) * high,
                    false => truth - made,
                });
                answer.result = Some(json!(costs.fold(0.0, f64::max)));
            }
            HostAction::Release => {
                let freed = self.models.lock().unwrap().remove(&call.handle.unwrap());
                assert!(freed.is_some(), "a handle is released once");
            }
            _ => answer.values = Some(self.apply(call)),
        }
        Ok(answer)
    }
}

fn with_toys<T>(toys: &[&Arc<Toy>], run: impl FnOnce() -> T) -> T {
    let hosts = toys.iter().map(|toy| Arc::clone(toy) as Arc<dyn Host>);
    let answer = with_hosts(hosts.collect(), run);
    for toy in toys {
        let kept = toy.models.lock().unwrap();
        assert!(kept.is_empty(), "a finished run releases every model");
    }
    answer
}

fn hosted(toy: &Arc<Toy>, dsl: Value, data: &Value, extra: Value) -> Result<Run, String> {
    with_toys(&[toy], || run_with(dsl, data, extra))
}

/// Predict one new row with the model of the refit.
fn later(toys: &[&Arc<Toy>], model: &Trained) -> Result<f64, String> {
    let stored = crate::native_pipeline_contract::read_pipeline(model).unwrap();
    let rows = request(json!({"sample_ids": ["new"], "x": [[1., 2., 3., 4., 5., 6., 7.]]}));
    let answer = with_toys(toys, || {
        crate::pipeline_workflow::predict(&stored, &rows, &library(), "later")
    })?;
    let value = &answer["outputs"][0]["predictions"][0]["values"][0][0];
    Ok(value.as_f64().unwrap())
}

fn calls(toy: &Toy, action: &str) -> Vec<Value> {
    let calls = toy.calls.lock().unwrap();
    let kept = calls.iter().filter(|call| call["action"] == action);
    kept.cloned().collect()
}

/// The object that the host fitted in each fold predicts and leaves alone.
#[test]
fn the_models_of_a_host_stay_for_each_fold() {
    use crate::n4a_owner_native::host_model;
    use crate::run_store::tests::{data, folds, TEST};
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, host) = (data(), toy("toy"));
    let extra = json!({"keep_models": "all", "folds": folds()});
    let record = hosted(&host, json!([CENTER, LINE]), &data, extra).unwrap();
    let folds = ["f0", "f1", "f2"];
    let states = folds.map(|fold| host_model(&record, Some(fold)).unwrap());
    assert!(states[0] != states[1] && states[1] != states[2]);
    assert!(!states.contains(&host_model(&record, None).unwrap()));
    let x = TEST.map(|row| data["dataset"]["sources"][0]["array"]["values"][row].clone());
    for fold in folds
        .into_iter()
        .chain(["average", "weighted_average", "refit"])
    {
        let rows = request(json!({"x": x, "predictor": fold}));
        let answer = with_toys(&[&host], || {
            crate::pipeline_workflow::predict(&record, &rows, &library(), "later")
        });
        let wanted = record.line(json!({"partition": "test", "fold": fold}));
        assert_eq!(answer.unwrap()["y_pred"], wanted["predicted"], "{fold}");
    }
    let native = run(json!([{"class": SCALE}, ridge()]), &data).unwrap();
    let error = host_model(&native, Some("f0")).unwrap_err();
    assert!(error.contains("`keep_models=\"all\"`"), "{error}");
}

/// The search of the final model.
fn last_search(run: &Run) -> &Search {
    let mut searches = run.store().searches.iter();
    searches.find(|one| one.fold.is_none()).unwrap()
}

fn close(left: &Trained, right: &Trained) {
    for (left, right) in oof(left).iter().zip(&oof(right)) {
        assert_eq!(left.len(), right.len());
        for (id, values) in left {
            for (a, b) in values.iter().zip(&right[id]) {
                assert!((a - b).abs() < 1e-10, "{id}: {a} {b}");
            }
        }
    }
}

/// Without a scale, a ridge gives the same numbers on centered columns, whoever centers them.
const FREE_RIDGE: &str =
    r#"{"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5, "scale_x": false}}"#;

fn ridge() -> Value {
    serde_json::from_str(FREE_RIDGE).unwrap()
}

#[test]
fn a_host_step_takes_every_place_of_a_step() {
    let data = data();
    let plain = run(json!([ridge()]), &data).unwrap();
    for steps in [
        json!([CENTER, ridge()]),
        // The language is optional.
        json!(["lib.Center", ridge()]),
        json!([CENTER, {"class": "n4m:preprocessing.scaling.standard_scale", "params": {"with_std": false}}, ridge()]),
        json!([{"y_processing": CENTER}, ridge()]),
        json!([{"_or_": [CENTER]}, ridge()]),
    ] {
        let toy = toy("toy");
        let hosted = hosted(&toy, steps.clone(), &data, json!({}));
        close(
            &hosted.unwrap_or_else(|error| panic!("{steps}: {error}")),
            &plain,
        );
        assert!(!calls(&toy, "transform").is_empty());
    }
}

#[test]
fn a_model_with_fewer_components_than_asked_is_named_with_its_fits() {
    let record = hosted(&toy("toy"), json!(["toy:lib.Few"]), &data(), json!({})).unwrap();
    let said = warnings(&record);
    let said = said.iter().find(|text| text.starts_with("Few"));
    let expected = "Few(n_components=2) finds only 1 component in its training rows: in fold 0, in fold 1, in fold 2, in the final model. ";
    assert!(said.unwrap().starts_with(expected), "{said:?}");
}

/// An operator without the key of its step has the one of its role.
#[test]
fn an_operator_alone_takes_the_step_of_its_role() {
    let (halves, line) = (
        "toy:lib.Halves",
        json!({"class": LINE, "params": {"slope": 2}}),
    );
    let split = json!({"split": halves});
    let model = json!({"model": line});
    let other = json!({"model": ridge()});
    for (bare, whole) in [
        (
            json!([halves, CENTER, {"_or_": [line, ridge()]}]),
            json!([split, CENTER, {"_or_": [model, other]}]),
        ),
        (
            json!([{"name": "cut", "step": halves}, {"name": "line", "step": line}]),
            json!([{"name": "cut", "split": halves}, {"name": "line", "model": line}]),
        ),
        (
            json!([split, {"branch": {"a": [CENTER, line], "b": [ridge()]}}, {"merge": "predictions"}, line]),
            json!([split, {"branch": {"a": [CENTER, model], "b": [other]}}, {"merge": "predictions"}, model]),
        ),
    ] {
        let mut data = data();
        data["fold_ids"] = json!(vec![Value::Null; 12]);
        let run = |steps: &Value| hosted(&toy("toy"), steps.clone(), &data, json!({}));
        let one = run(&bare).unwrap_or_else(|error| panic!("{bare}: {error}"));
        let two = run(&whole).unwrap_or_else(|error| panic!("{whole}: {error}"));
        assert_eq!(one.config, two.config);
        assert_eq!(oof(&one), oof(&two), "{bare}");
    }
}

/// The next step learns from the rows of the fit as the operator answers them. The validation
/// rows, and the training rows of a score, go through `transform`.
#[test]
fn a_model_learns_from_the_rows_that_the_fit_answers() {
    let (data, toy) = (data(), toy("toy"));
    let record = hosted(&toy, json!(["toy:lib.Own", LINE]), &data, json!({})).unwrap();
    let known = &data["dataset"];
    let cell = |row: usize| {
        known["sources"][0]["array"]["values"][row][0]
            .as_f64()
            .unwrap()
    };
    let target = |row: usize| known["y"]["values"][row].as_f64().unwrap();
    for (row, id) in known["sample_ids"].as_array().unwrap().iter().enumerate() {
        let taught = (0..12).filter(|other| data["fold_ids"][*other] != data["fold_ids"][row]);
        let taught = taught.collect::<Vec<_>>();
        let (mx, my) = (
            mean(taught.iter().map(|row| 2. * cell(*row))),
            mean(taught.iter().map(|row| target(*row))),
        );
        let pairs = taught
            .iter()
            .map(|row| (2. * cell(*row) - mx, target(*row) - my));
        let slope =
            pairs.clone().map(|(x, y)| x * y).sum::<f64>() / pairs.map(|(x, _)| x * x).sum::<f64>();
        let found = oof(&record)[0][id.as_str().unwrap()][0];
        assert!(
            (found - (my + slope * (cell(row) - mx))).abs() < 1e-10,
            "{id}"
        );
    }
    for call in calls(&toy, "transform") {
        assert_eq!(call["task"]["role"], "transformer");
    }
    assert_eq!(calls(&toy, "fit").len(), 2 * 4);
}

/// A copy has the seed of its number and learns from the originals of its fit only.
#[test]
fn a_host_transform_makes_copies() {
    let data = data();
    let steps = |augmenter: Value, count: usize| json!([{"sample_augmentation": {"transformers": [augmenter], "count": count}}, ridge()]);
    let toy = toy("toy");
    let record = hosted(&toy, steps(json!("toy:lib.Shift"), 2), &data, json!({})).unwrap();
    let (fits, copies) = (calls(&toy, "fit"), calls(&toy, "transform"));
    assert_eq!((fits.len(), copies.len()), (8, 8));
    let folds = outcome(&record).effective_plan.fold_set.as_ref().unwrap();
    let folds = json!(folds.folds);
    let mut seeds = BTreeSet::new();
    for (fit, copy) in fits.iter().zip(&copies) {
        let fold = &fit["task"]["fold_id"];
        let held = folds.as_array().unwrap().iter();
        let held = held.filter(|one| one["fold_id"] == *fold);
        let held = held.flat_map(|one| one["validation_sample_ids"].as_array().unwrap());
        let held = held.collect::<Vec<_>>();
        for call in [fit, copy] {
            let ids = call["rows"]["sample_ids"].as_array().unwrap();
            assert_eq!(ids.len(), 12 - held.len());
            assert!(held.iter().all(|id| !ids.contains(id)), "{fold}");
        }
        assert_eq!(copy["rows"]["y"], Value::Null);
        seeds.insert(fit["task"]["seed"].as_u64().unwrap());
    }
    // The same two seeds in each fold.
    assert_eq!(seeds.len(), 2);
    later(&[&toy], &record).unwrap();
    assert!(record.score("cv.rmse").is_finite());
}

/// The scope that the operator of a host writes is before the one of its step.
#[test]
fn a_host_augmenter_keeps_its_own_scope() {
    // 8, 8, 8 and 12 rows learn: one call for each fit, or one for each row.
    for (own, step, expected) in [
        (None, None, 4),
        (None, Some("sample"), 36),
        (Some("sample"), None, 36),
        (Some("sample"), Some("batch"), 36),
        (Some("batch"), Some("sample"), 4),
    ] {
        let params = own.map_or(json!({}), |own| json!({"variation_scope": own}));
        let shift = json!({"class": "toy:lib.Shift", "params": params});
        let mut options = json!({"transformers": [shift], "count": 1});
        if let Some(step) = step {
            options["variation_scope"] = json!(step);
        }
        let toy = toy("toy");
        let steps = json!([{"sample_augmentation": options}, ridge()]);
        hosted(&toy, steps, &data(), json!({})).unwrap();
        let copies = calls(&toy, "transform");
        assert_eq!(copies.len(), expected, "{own:?} in {step:?}");
        let given = &copies[0]["params"]["variation_scope"];
        assert_eq!(given.as_str(), own, "{own:?} in {step:?}");
    }
}

/// The square root of two test rows does not exist. The run ends without them.
#[test]
fn a_run_ends_without_the_test_rows_that_a_step_cannot_compute() {
    use crate::run_store::tests::{run as scored, TEST};
    use crate::test_results::{line_score, numbers};
    let toy = toy("toy");
    let dsl = json!(["toy:lib.Root", {"model": {"_or_": [ridge(), {"class": LINE}]}}]);
    let run = |data: &Value| with_toys(&[&toy], || scored(dsl.clone(), data));
    let mut data = crate::run_store::tests::data();
    for row in 0..12 {
        for cell in 0..7 {
            let cell = &mut data["dataset"]["sources"][0]["array"]["values"][row][cell];
            *cell = json!(cell.as_f64().unwrap().abs() + 1.0);
        }
    }
    let without = |rows: &[usize]| {
        let mut data = data.clone();
        for row in rows {
            data["dataset"]["sources"][0]["array"]["values"][*row][0] = json!(-1.0);
        }
        run(&data)
    };
    let tests = |record: &Run| record.lines(json!({"partition": "test"}));
    let names = |model: &Trained| {
        let left = outcome(model).test_rows_without_prediction.keys();
        Vec::from_iter(left.map(ToString::to_string))
    };
    let (whole, some) = (without(&[]), without(&[5, 11]));
    assert_eq!(names(&some), ["s11", "s5"]);
    let tested = some.store().evaluations.iter();
    let tested = tested.filter(|one| one.partition == Partition::Test);
    for one in tested {
        let lost = Vec::from_iter(one.unpredicted.iter().map(|(row, _)| *row));
        assert_eq!(lost, [5, 11]);
        assert!(one.unpredicted.iter().all(|(_, why)| !why.is_empty()));
    }
    let (every, rows) = (tests(&whole), tests(&some));
    // Three folds and two averages of each model, and the final one.
    assert_eq!((every.len(), rows.len()), (11, 11));
    for (all, line) in every.iter().zip(&rows) {
        assert_eq!(
            (&line["model"], &line["fold"]),
            (&all["model"], &all["fold"])
        );
        assert_eq!(line["places"], json!([2]));
        let own = numbers(&line["predicted"])[0];
        assert_eq!(numbers(&all["predicted"])[0], own);
        let error = (numbers(&line["measured"])[0] - own).abs();
        let score = line_score(some.store(), line, "rmse").unwrap();
        assert!((score - error).abs() < 1e-12);
    }
    let said = warnings(&some).join("\n");
    assert!(
        said.contains("2 of 3 test rows have no prediction"),
        "{said}"
    );
    assert!(said.contains("s11 (`"), "{said}");
    // No test row is left, and the model is the same.
    let none = without(&TEST);
    assert!(tests(&none).is_empty());
    assert_eq!(names(&none).len(), 3);
    assert!(TEST
        .iter()
        .all(|row| none.store().samples.role[*row] == RowRole::Test));
    let value = later(&[&toy], &none).unwrap();
    assert_eq!(value, later(&[&toy], &whole).unwrap());
    // A training row has no such way out.
    let mut bad = data.clone();
    bad["dataset"]["sources"][0]["array"]["values"][0][0] = json!(-1.0);
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&bad)));
    assert!(refused.is_err());
}

/// Such a row does not change the data that the checkpoint of a search belongs to.
#[test]
fn a_search_continues_when_a_step_cannot_compute_a_test_row() {
    let toy = toy("toy");
    let folder = tempfile::tempdir().unwrap();
    let mut data = crate::run_store::tests::data();
    let rows = data["dataset"]["sources"][0]["array"]["values"].as_array_mut();
    for (index, row) in rows.unwrap().iter_mut().enumerate() {
        for cell in row.as_array_mut().unwrap() {
            *cell = json!(cell.as_f64().unwrap().abs() + 1.0);
        }
        if index == 5 {
            row[0] = json!(-1.0);
        }
    }
    let search = |count: usize, checkpoint: &str| {
        let tuning = json!({"engine": "n4m", "n_trials": count, "sampler": "random", "seed": 3,
            "space": {"model.alpha": {"type": "float", "low": 0.01, "high": 10.0}}});
        let record = json!({"dataset": data,
            "search_checkpoint": folder.path().join(checkpoint),
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "tuning": tuning,
                "dsl": ["toy:lib.Root", {"model": ridge()}]}});
        with_toys(&[&toy], || {
            crate::test_results::run(&record, "spectra", &library(), "search-test")
        })
    };
    let whole = search(4, "whole").unwrap();
    search(2, "parts").unwrap();
    let resumed = search(4, "parts").unwrap();
    let trials = |model: &Trained| {
        let trials = outcome(model).variant_records.iter();
        let trials = trials.map(|one| (one.params.clone(), one.score));
        trials.collect::<Vec<_>>()
    };
    assert_eq!(trials(&whole).len(), 4);
    assert_eq!(trials(&resumed), trials(&whole));
    let left = outcome(&resumed).test_rows_without_prediction.keys();
    assert!(left.map(|id| id.as_str()).eq(["s5"]));
}

#[test]
fn a_host_filter_removes_or_marks_rows() {
    let data = data();
    let x = &data["dataset"]["sources"][0]["array"]["values"];
    let y = &data["dataset"]["y"]["values"];
    let number = |value: &Value| {
        let value = value.get(0).unwrap_or(value);
        value.as_f64().unwrap()
    };
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let row = |id: &Value| ids.iter().position(|one| one == id).unwrap();
    for (filter, cells) in [("toy:lib.Low", x), ("toy:lib.LowTarget", y)] {
        let toy = toy("toy");
        let record = hosted(
            &toy,
            json!([{"exclude": filter}, ridge()]),
            &data,
            json!({}),
        );
        let record = record.unwrap();
        let mut seen = 0;
        let outcome = outcome(&record);
        let folds = &outcome.effective_plan.fold_set.as_ref().unwrap().folds;
        for node in &outcome.lineage {
            let Some(FitObservation::SampleFilter {
                removed_sample_ids: removed,
            }) = &node.fit_observation
            else {
                continue;
            };
            let held = folds.iter();
            let held = held.filter(|fold| Some(&fold.fold_id) == node.fold_id.as_ref());
            let held = held.flat_map(|fold| &fold.validation_sample_ids);
            let held = held.map(|id| json!(id)).collect::<Vec<_>>();
            let own = ids.iter().filter(|id| !held.contains(id));
            let own = own
                .map(|id| (id, number(&cells[row(id)])))
                .collect::<Vec<_>>();
            let middle = mean(own.iter().map(|(_, value)| *value));
            let expected = own.iter().filter(|(_, value)| *value >= middle);
            let expected = expected.map(|(id, _)| (*id).clone()).collect::<Vec<_>>();
            assert_eq!(json!(removed), json!(expected));
            seen += 1;
        }
        assert_eq!(seen, 4);
    }
    // The marks of a filter that reads X send new rows to the branches too.
    let toy = toy("toy");
    let branches = json!([{"branch": {"by_filter": "toy:lib.Low", "names": ["low", "high"],
            "steps": {"low": [{"class": SCALE}], "high": [{"class": SNV}]}}},
        {"merge": "features"}, ridge()]);
    let record = hosted(&toy, branches, &data, json!({})).unwrap();
    assert!(later(&[&toy], &record).unwrap().is_finite());
}

#[test]
fn fold_chart_previews_a_metadata_filter_without_fitting_the_model() {
    let toy = toy("toy");
    let mut data = data();
    data["dataset"]["metadata"] = json!({"site": vec!["A"; 12]});
    data["dataset"]["metadata"]["site"][0] = json!("B");
    let exclude = json!({"exclude": {"class": "toy:lib.Site", "params": {"drop": "B"}}});
    let steps = json!([exclude, {"split":"kfold", "n_splits":3}, {"model":LINE}]);
    let preview = json!({"chart":"folds", "dataset":data, "options":{"pipeline":steps}});
    let chart = with_toys(&[&toy], || {
        let asked = crate::charts::ChartRequest::read(&request(preview))?;
        crate::charts::describe(&asked, None)
    })
    .unwrap();
    assert!(!calls(&toy, "fit")
        .iter()
        .any(|call| call["operator"] == "lib.Line"));
    let record = hosted(&toy, steps, &data, json!({})).unwrap();
    assert_eq!(chart.folds, super::validation_rows::shown_folds(&record));
    assert!(!chart.folds.to_string().contains("s03"));
}

/// A filter that reads the metadata alone gives the run of a dataset without its rows. The
/// cut of the target learns nothing from them either.
#[test]
fn a_metadata_filter_removes_its_rows_before_the_folds() {
    let mut data = data();
    let sites = ["A", "B", "A", "C", "A", "C", "B", "A", "C", "A", "A", "C"];
    data["dataset"]["metadata"] = json!({"site": sites});
    let parts = |dropped: &[&str]| {
        let part = |(row, site): (usize, &&str)| match (row % 5, dropped.contains(site)) {
            (1, _) => "test",
            (_, true) => "predict",
            _ => "train",
        };
        let values = sites.iter().enumerate().map(part).collect::<Vec<_>>();
        json!({"dtype": "<U7", "shape": [12], "values": values})
    };
    // The rows 1, 6 and 11 are test rows, and two of them are of the site `B`.
    let folds = |data: &mut Value| {
        for row in 0..12 {
            if data["dataset"]["partitions"]["values"][row] != "train" {
                data["fold_ids"][row] = Value::Null;
            }
        }
    };
    data["dataset"]["partitions"] = parts(&[]);
    folds(&mut data);
    let without = |dropped: &[&str]| {
        let mut data = data.clone();
        data["dataset"]["partitions"] = parts(dropped);
        folds(&mut data);
        data
    };
    let site = |name: &str| json!({"class": "toy:lib.Site", "params": {"drop": name}});
    let tested = |record: &Run| {
        let lines = record.lines(json!({"partition": "test"})).into_iter();
        Vec::from_iter(lines.map(|line| line["predicted"].clone()))
    };
    let bins = json!({"y_processing": {"class": "n4m:preprocessing.resampling.kbins_discretizer",
        "params": {"n_bins": 2}}});
    let classes = json!({"model": {"class": "n4m:models.classification.pls_lda",
        "params": {"n_components": 1}}});
    for (filters, mode, dropped) in [
        (json!(site("C")), "any", vec!["C"]),
        (json!([site("C"), site("B")]), "any", vec!["B", "C"]),
        // No row is of two sites.
        (json!([site("C"), site("B")]), "all", vec![]),
    ] {
        let exclude = json!({"exclude": filters, "mode": mode});
        for model in [json!([{"model": ridge()}]), json!([bins, classes])] {
            let steps = [
                std::slice::from_ref(&exclude),
                model.as_array().unwrap().as_slice(),
            ]
            .concat();
            let record = hosted(&toy("toy"), json!(steps), &data, json!({})).unwrap();
            let expected = run(model, &without(&dropped)).unwrap();
            assert_eq!(oof(&record), oof(&expected));
            assert_eq!(tested(&record), tested(&expected));
            assert_eq!(tested(&record)[0].as_array().unwrap().len(), 3);
            let told = warnings(&record).join(" ");
            let text = "of 9 training rows take no part in the run";
            let reason = "that `exclude` removes by their metadata";
            assert_eq!(told.contains(text), !dropped.is_empty(), "{told}");
            assert_eq!(told.contains(reason), !dropped.is_empty(), "{told}");
            // A new training reads the recipe as written.
            assert_eq!(record.config["pipeline"]["dsl"], json!(steps));
        }
    }
    // Asked for, the rows stay in the validation of each fold.
    let exclude = json!({"exclude": site("C"), "keep_in_oof": true});
    let steps = json!([exclude, ridge()]);
    let record = hosted(&toy("toy"), steps, &data, json!({})).unwrap();
    assert_eq!(oof(&record)[0].len(), 9);
}

#[test]
fn a_metadata_filter_leaves_the_score_rows_alone() {
    let mut train = data();
    train["fold_ids"] = json!(vec![Value::Null; 12]);
    train["dataset"]["metadata"] = json!({"site": vec!["A"; 12]});
    train["dataset"]["metadata"]["site"][0] = json!("B");
    let mut score = train.clone();
    score["numbered_rows"] = json!(true);
    score["dataset"]["y"]["values"][0] = json!(0.5);
    let exclude = json!({"exclude": {"class": "toy:lib.Site", "params": {"drop": "B"}}});
    let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]}});
    let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "tuning": tuning,
        "dsl": [exclude, {"model": ridge()}]});
    let run = |score: &Value| {
        hosted(
            &toy("toy"),
            json!([]),
            &train,
            json!({"pipeline": pipeline, "score_data": score}),
        )
        .unwrap()
    };
    let record = run(&score);
    let metadata = &outcome(&record).effective_plan.campaign.metadata;
    assert_eq!(metadata[EXCLUDED_ROWS], json!({"s03": REASON}));
    score["dataset"]["metadata"]["site"][0] = json!("A");
    assert_eq!(oof(&record), oof(&run(&score)));
    assert_eq!(oof(&record)[0].len(), 12);
}

#[test]
fn a_host_model_takes_every_place_of_a_model() {
    let data = data();
    let other = json!({"model": ridge()});
    for steps in [
        json!([SNV, LINE]),
        json!([{"branch": {"a": [SNV], "b": [CENTER]}}, {"merge": "features"}, {"model": LINE}]),
        json!([{"branch": [[SNV, {"model": LINE}], [other]]}, {"merge": "predictions"}, {"model": LINE}]),
        json!([{"branch": [[SNV, {"model": LINE}], [other]]},
               {"merge": {"predictions": "all", "aggregate": "mean"}}]),
        json!([{"residual": {"base": LINE, "learner": ridge(), "gate": false}}]),
        json!([{"residual": {"base": ridge(), "learner": LINE, "gate": false}}]),
        json!([{"model": {"_or_": [LINE, ridge()]}}]),
        json!([{"_grid_": {"slope": [0.5, 1.0]}, "model": LINE}]),
        json!([{"split": "lib.Halves"}, {"model": LINE}]),
        json!([SNV, {"split": "lib.Halves"}, {"model": LINE}]),
        json!([CENTER, {"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}}, {"model": LINE}]),
    ] {
        let toy = toy("toy");
        let mut data = data.clone();
        if steps.to_string().contains("split") {
            data["fold_ids"] = json!(vec![Value::Null; 12]);
        }
        let record = hosted(&toy, steps.clone(), &data, json!({}))
            .unwrap_or_else(|error| panic!("{steps}: {error}"));
        let fits = calls(&toy, "fit");
        assert!(!fits.is_empty(), "{steps}");
        let seeded = fits.iter().all(|call| call["task"]["seed"].is_u64());
        assert!(seeded, "{steps}");
        // The model of the refit predicts later in the session, and no other fit runs.
        let before = calls(&toy, "fit").len();
        let value = later(&[&toy], &record).unwrap_or_else(|error| panic!("{steps}: {error}"));
        assert!(value.is_finite(), "{steps}");
        assert_eq!(calls(&toy, "fit").len(), before);
    }
}

#[test]
fn a_recipe_mixes_the_operators_of_two_languages() {
    let data = data();
    let branch = |language: &str, step: &str| json!([{"class": step}, {"model": {"class": format!("{language}:lib.Line")}}]);
    for (steps, one) in [
        // One after the other: a name without a language is of the first host.
        (
            json!(["lib.Center", {"model": "beta:lib.Line"}]),
            json!([CENTER, LINE]),
        ),
        (
            json!([{"branch": [branch("alpha", SNV), branch("beta", SCALE)]},
                   {"merge": "predictions"}, {"model": ridge()}]),
            json!([{"branch": [branch("toy", SNV), branch("toy", SCALE)]},
                   {"merge": "predictions"}, {"model": ridge()}]),
        ),
    ] {
        let (alpha, beta, only) = (toy("alpha"), toy("beta"), toy("toy"));
        let toys = [&alpha, &beta];
        let record = with_toys(&toys, || run(steps.clone(), &data)).unwrap();
        let expected = hosted(&only, one, &data, json!({})).unwrap();
        close(&record, &expected);
        // Each host has its own models, in the refit and in a later prediction.
        let fits = toys.map(|toy| calls(toy, "fit").len());
        assert!(fits[0] > 0 && fits[1] > 0, "{fits:?}");
        assert_eq!(fits[0] + fits[1], calls(&only, "fit").len());
        let value = later(&toys, &record).unwrap();
        assert!((value - later(&[&only], &expected).unwrap()).abs() < 1e-10);
        assert_eq!(value, later(&[&beta, &alpha], &record).unwrap());
        for toy in toys {
            assert!(!calls(toy, "load").is_empty());
        }
        let error = later(&[&alpha], &record).unwrap_err();
        assert!(
            error.contains("`beta:lib.Line` of toy-lib 1.4.0 at step `")
                && error.contains("needs a `beta` host"),
            "{error}"
        );
    }
    // An absent language is refused before any fit.
    let (alpha, beta) = (toy("alpha"), toy("beta"));
    let steps = json!(["lib.Center", {"model": "gamma:lib.Line"}]);
    let error = with_toys(&[&alpha, &beta], || run(steps, &data)).unwrap_err();
    let text = "this session has no host of its language, only `alpha`, `beta`";
    assert!(error.contains(text), "{error}");
    assert!(calls(&alpha, "fit").is_empty());
}

#[test]
fn the_host_reads_the_rows_of_the_fit_only() {
    let (data, toy) = (data(), toy("toy"));
    let ids = data["origin_ids"].as_array().unwrap();
    let weights = ids
        .iter()
        .zip(1..)
        .map(|(id, weight)| (id.as_str().unwrap(), f64::from(weight)));
    let weights = weights.collect::<BTreeMap<_, _>>();
    let extra = json!({"operands": {"metadata": {"w": weights}}});
    let fit_inputs = json!({"sample_weight": {"metadata": "w"}});
    let steps =
        json!([{"model": {"class": LINE, "params": {"slope": 0.5, "fit_inputs": fit_inputs}}}]);
    hosted(&toy, steps, &data, extra).unwrap();
    let fits = calls(&toy, "fit");
    let folds = fits.iter().map(|fit| fit["task"]["fold_id"].as_str());
    assert_eq!(
        folds.collect::<BTreeSet<_>>(),
        [
            Some("fold:declared:0"),
            Some("fold:declared:1"),
            Some("fold:declared:2"),
            None
        ]
        .into()
    );
    for fit in &fits {
        let fold = fit["task"]["fold_id"].as_str();
        let fold = fold.map(|fold| fold.replace("fold:declared:", "f"));
        let rows = (0..12).filter(|row| data["fold_ids"][*row].as_str() != fold.as_deref());
        let rows = rows.collect::<BTreeSet<_>>();
        let given = fit["rows"]["sample_ids"].as_array().unwrap();
        let position = |id: &Value| ids.iter().position(|other| other == id).unwrap();
        let given = given.iter().map(position).collect::<Vec<_>>();
        assert_eq!(given.iter().copied().collect::<BTreeSet<_>>(), rows);
        assert_eq!(
            json!(given
                .iter()
                .map(|row| (*row + 1) as f64)
                .collect::<Vec<_>>()),
            fit["rows"]["sample_weight"]
        );
        assert_eq!(fit["rows"]["x"], json!([rows.len(), 7]));
        assert_eq!(fit["rows"]["y"], json!([rows.len(), 1]));
        assert_eq!(
            fit["rows"]["metadata"]["w"],
            json!(given
                .iter()
                .map(|row| (*row + 1) as f64)
                .collect::<Vec<_>>())
        );
        assert_eq!(fit["params"], json!({"slope": 0.5}));
        assert_eq!(fit["operator"], "lib.Line");
    }
}

/// The names that IO writes for the rows are no groups and no metadata of the dataset.
#[test]
fn a_host_receives_the_groups_and_the_metadata_that_the_dataset_has() {
    let ids = data()["origin_ids"].clone();
    let lots = json!((0..12)
        .map(|row| format!("lot {}", row / 2))
        .collect::<Vec<_>>());
    let cases = [
        (Value::Null, json!({}), Value::Null),
        (
            lots.clone(),
            json!({"lot": lots}),
            json!([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]),
        ),
        // Columns of the user with the names of the rows.
        (ids.clone(), json!({"sample_id": ids}), Value::Null),
    ];
    for (names, metadata, codes) in cases {
        let (mut data, toy) = (data(), toy("toy"));
        data["fold_ids"] = json!(vec![Value::Null; 12]);
        if !names.is_null() {
            data["dataset"]["groups"] = json!({"dtype": "<U8", "shape": [12], "values": names});
            data["dataset"]["metadata"] = metadata.clone();
        }
        let steps = json!([{"model": {"class": LINE, "params": {"slope": 0.5}}}]);
        hosted(&toy, steps, &data, json!({})).unwrap();
        let fits = calls(&toy, "fit");
        let last = fits.iter().find(|fit| fit["task"]["fold_id"].is_null());
        let fit = &last.unwrap()["rows"];
        assert_eq!(fit["metadata"], metadata);
        assert_eq!(fit["group_names"], names);
        assert_eq!(fit["groups"].is_null(), names.is_null());
        assert!(codes.is_null() || fit["groups"] == codes);
    }
}

/// Rows beside the dataset can have columns that it lacks, and the dataset others. A call has the
/// columns that each of its rows was given.
#[test]
fn a_host_receives_only_the_columns_that_all_the_rows_of_a_call_were_given() {
    let steps = json!([{"name": "line", "model": {"class": LINE, "params": {"slope": 0.5}}}]);
    let cells = |name: &str| {
        (0..12)
            .map(|row| format!("{name}{}", row / 2))
            .collect::<Value>()
    };
    let mut own = data();
    own["fold_ids"] = json!(vec![Value::Null; 12]);
    own["dataset"]["metadata"] = json!({"both": cells("b"), "own": cells("c")});
    let mut more = own.clone();
    let others = (0..12)
        .map(|row| format!("other {row}"))
        .collect::<Vec<_>>();
    more["origin_ids"] = json!(others);
    more["dataset"]["sample_ids"] = json!(others);
    more["dataset"]["sources"][0]["sample_ids"] = json!(others);
    more["dataset"]["metadata"] = json!({"both": cells("b"), "new": cells("d")});
    // With the same targets they would be the same rows.
    let target = more.pointer_mut("/dataset/y/values/0").unwrap();
    *target = json!(target.as_f64().unwrap() + 1.0);
    for grouped in [0, 1, 2] {
        let (mut own, mut more) = (own.clone(), more.clone());
        own["numbered_rows"] = json!(true);
        for (data, name) in [(&mut more, "e"), (&mut own, "g")]
            .into_iter()
            .take(grouped)
        {
            data["dataset"]["groups"] =
                json!({"dtype": "<U8", "shape": [12], "values": cells(name)});
        }
        let toy = toy("toy");
        let tuning = json!({"sampler": "grid", "space": {"line.slope": [0.5, 1.0]}});
        let record = json!({"dataset": own, "score_data": more,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "tuning": tuning, "dsl": steps}});
        let run = || crate::test_results::run(&record, "spectra", &library(), "columns");
        with_toys(&[&toy], run).unwrap();
        let fits = calls(&toy, "fit");
        assert!(!fits.is_empty());
        for fit in fits {
            let rows = &fit["rows"];
            let metadata = rows["metadata"].as_object().unwrap();
            assert!(metadata.keys().eq(["both", "own"]));
            assert_eq!(rows["groups"].is_null(), grouped < 2);
            assert_eq!(rows["group_names"].is_null(), grouped < 2);
            assert_eq!(rows["numbered_rows"], true);
        }
    }
}

#[test]
fn retraining_names_the_missing_host_of_a_splitter() {
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let steps = json!([{"split": "toy:lib.Halves"}, {"model": LINE}]);
    let model = hosted(&toy("toy"), steps, &data, json!({})).unwrap();
    let asked = request(json!({ "dataset": data }));
    let again = || crate::retrain(&model, asked, &library(), "again");
    let error = with_toys(&[], again).unwrap_err();
    assert!(error.contains("needs a `toy` host"), "{error}");
}

/// The rows of every call say when their names are numbers, and a splitter that reads no groups
/// takes them from the folds and not from the model.
#[test]
fn a_host_knows_the_numbers_of_the_rows_and_the_groups_that_no_fold_reads() {
    let lots = (0..12).map(|row| format!("lot {}", row / 2));
    let lots = lots.collect::<Vec<_>>();
    let steps =
        json!([{"split": "lib.Halves"}, {"model": {"class": LINE, "params": {"slope": 0.5}}}]);
    let mut plain = None;
    for (numbered, grouped) in [(false, false), (true, true)] {
        let (mut data, toy) = (data(), toy("toy"));
        data["fold_ids"] = json!(vec![Value::Null; 12]);
        if numbered {
            data["numbered_rows"] = json!(true);
        }
        if grouped {
            data["dataset"]["groups"] = json!({"dtype": "<U8", "shape": [12], "values": lots});
        }
        let record = hosted(&toy, steps.clone(), &data, json!({})).unwrap();
        close(&record, plain.get_or_insert_with(|| record.clone()));
        let mark = |call: &Value| call["rows"]["numbered_rows"] == true;
        for call in [calls(&toy, "fit"), calls(&toy, "predict")].concat() {
            assert_eq!(mark(&call), numbered);
        }
        for fit in calls(&toy, "fit") {
            let rows = &fit["rows"];
            assert_eq!(rows["groups"].is_null(), !grouped);
            let ids = rows["sample_ids"].as_array().unwrap().iter();
            let every = data["dataset"]["sample_ids"].as_array().unwrap();
            let place = |id: &Value| every.iter().position(|own| own == id).unwrap();
            let own = ids.map(|id| &lots[place(id)]).collect::<Vec<_>>();
            assert!(!grouped || rows["group_names"] == json!(own));
        }
        let toy = self::toy("toy");
        later(&[&toy], &record).unwrap();
        assert!(!calls(&toy, "predict").iter().any(mark), "`new` is a name");
    }
}

#[test]
fn a_host_classifier_gives_its_classes_and_probabilities() {
    let (mut data, toy) = (data(), toy("toy"));
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"] = json!({"dtype": "int64", "shape": [12],
        "values": (0..12).map(|row| if row % 4 < 2 { 3 } else { 7 }).collect::<Vec<_>>()});
    let record = hosted(&toy, json!(["lib.Nearest"]), &data, json!({})).unwrap();
    for values in oof(&record)[0].values() {
        assert!([3., 7.].contains(&values[0]));
    }
    assert!(!calls(&toy, "predict_proba").is_empty());
    let probabilities = serde_json::to_string(outcome(&record)).unwrap();
    assert!(probabilities.contains("classification_probabilities"));
}

/// Classes keep their numbers in a stack, a mean and a branch by group of host models.
#[test]
fn host_classifiers_take_the_places_of_a_merge() {
    let (mut data, toy) = (data(), toy("toy"));
    let classes = (0..12).map(|row| if row % 4 < 2 { 3 } else { 7 });
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"] = json!({"dtype": "int64", "shape": [12],
        "values": classes.collect::<Vec<_>>()});
    let alone = oof(&hosted(&toy, json!(["lib.Nearest"]), &data, json!({})).unwrap()).clone();
    let two = json!({"branch": [["lib.Nearest"], ["lib.Nearest"]]});
    let mean = hosted(&toy, json!([two, {"merge": "mean"}]), &data, json!({})).unwrap();
    assert_eq!(oof(&mean)[0], alone[0]);
    let last = "n4m:models.classification.pls_logistic";
    let last = json!({"model": {"class": last, "params": {"n_components": 1}}});
    for last in [json!({"model": "lib.Nearest"}), last] {
        let steps = json!([two, {"merge": "predictions"}, last]);
        let record = hosted(&toy, steps, &data, json!({})).unwrap();
        for values in oof(&record)[0].values() {
            assert!([3., 7.].contains(&values[0]));
        }
        let later = later(&[&toy], &record).unwrap();
        assert!([3., 7.].contains(&later));
    }
}

#[test]
fn the_task_of_the_dataset_gives_the_role_of_a_network() {
    let (mut data, line) = (data(), toy("toy"));
    let net = toy("toy");
    let record = hosted(&net, json!([{"model": "lib.Net"}]), &data, json!({})).unwrap();
    let expected = hosted(&line, json!([LINE]), &data, json!({})).unwrap();
    close(&record, &expected);
    // The loaded model keeps its role.
    assert_eq!(later(&[&net], &record), later(&[&line], &expected));
    // The operator lists no parameter, and a search names one.
    let recipe = json!([{"model": "lib.Net", "finetune_params":
        {"sampler": "grid", "model_params": {"slope": [0.5, 1.0]}}}]);
    let record = hosted(&toy("toy"), recipe, &data, json!({})).unwrap();
    assert_eq!(json!(last_search(&record).params), json!({"slope": 1.0}));

    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"] = json!({"dtype": "int64", "shape": [12],
        "values": (0..12).map(|row| if row % 4 < 2 { 3 } else { 7 }).collect::<Vec<_>>()});
    let record = hosted(&toy("toy"), json!([{"model": "lib.Net"}]), &data, json!({})).unwrap();
    let expected = hosted(&toy("toy"), json!(["lib.Nearest"]), &data, json!({})).unwrap();
    close(&record, &expected);
}

/// The rows that stop a training early are training rows of the fit, drawn with its seed.
#[test]
fn a_network_receives_the_rows_that_watch_its_training() {
    let mut data = data();
    // Two rows of each group.
    let groups = (0..12)
        .map(|row| format!("g{}", row % 6))
        .collect::<Vec<_>>();
    data["dataset"]["groups"] = json!({"dtype": "<U2", "shape": [12], "values": groups});
    data["fold_ids"] = json!((0..12)
        .map(|row| format!("f{}", row % 3))
        .collect::<Vec<_>>());
    let ids = data["dataset"]["sample_ids"].clone();
    let group = |id: &Value| {
        let row = ids.as_array().unwrap().iter().position(|one| one == id);
        row.unwrap() % 6
    };
    let network = |params: Value| json!([{"model": {"class": "toy:lib.Net", "params": params}}]);
    let run = |params: Value| {
        let toy = toy("toy");
        let record = hosted(&toy, network(params), &data, json!({}));
        (record, calls(&toy, "fit"))
    };
    let (record, fits) = run(json!({"validation_split": 0.25}));
    assert_eq!(fits.len(), 4);
    let mut drawn = BTreeSet::new();
    for fit in &fits {
        let rows = fit["rows"]["sample_ids"].as_array().unwrap();
        let watch: Vec<usize> = serde_json::from_value(fit["rows"]["watch"].clone()).unwrap();
        // One group of the 8 rows of a fold, and two of the 12 rows of the final fit.
        assert_eq!(watch.len(), if rows.len() == 8 { 2 } else { 4 });
        let sides = (0..rows.len()).map(|row| (group(&rows[row]), watch.contains(&row)));
        let sides = sides.collect::<BTreeSet<_>>();
        let groups = rows.iter().map(group).collect::<BTreeSet<_>>();
        assert_eq!(sides.len(), groups.len(), "a group is on one side");
        drawn.insert(sides);
    }
    let random_state = record.unwrap().store().run.random_state.clone();
    for seed in random_state["fits"].as_array().unwrap() {
        assert_eq!(seed["received"], json!(["validation_split"]));
    }
    let again = run(json!({"validation_split": 0.25})).1;
    let watch = |fits: &[Value]| {
        fits.iter()
            .map(|fit| fit["rows"]["watch"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(watch(&fits), watch(&again));
    assert!(watch(&run(json!({"patience": 5})).1)
        .iter()
        .all(Value::is_array));
    assert!(watch(&run(json!({})).1).iter().all(Value::is_null));
    let refused = run(json!({"patience": 5, "validation_split": 0}))
        .0
        .unwrap_err();
    assert!(
        refused.contains("`patience` needs rows that watch"),
        "{refused}"
    );
}

#[test]
fn a_run_without_a_seed_is_repeated_and_says_the_seed() {
    let data = data();
    let steps = json!([{"model": "lib.Noise"}]);
    let run = |dsl: Value| {
        let toy = toy("toy");
        let record = hosted(&toy, dsl, &data, json!({})).unwrap();
        let seeds = calls(&toy, "fit").into_iter();
        let seeds = seeds.map(|fit| fit["task"]["seed"].as_u64().unwrap());
        (record, seeds.collect::<Vec<_>>())
    };
    let ((first, seeds), (second, again)) = (run(steps.clone()), run(steps.clone()));
    assert_eq!((&seeds, oof(&first)), (&again, oof(&second)));
    // Each fold and the refit have their own.
    assert_eq!(seeds.iter().collect::<BTreeSet<_>>().len(), 4);
    let warnings = |model: &Trained| outcome(model).warnings.join("\n");
    let notice = warnings(&first);
    assert!(
        notice.contains("no random_state given: seed 91"),
        "{notice}"
    );
    let named = "each fit of `toy:lib.Noise` received a seed made from it";
    assert!(notice.contains(named), "{notice}");
    let told = &first.store().run;
    assert!(told.warnings.is_empty());
    assert_eq!(told.notices[0], outcome(&first).warnings[0]);
    // The results give the seed of every fit.
    let fits = &told.random_state["fits"];
    let mut stored = Vec::new();
    for fit in fits.as_array().unwrap() {
        stored.push(fit["seed"].as_u64().unwrap());
    }
    assert_eq!(
        stored.iter().collect::<BTreeSet<_>>(),
        seeds.iter().collect::<BTreeSet<_>>()
    );
    let whole = serde_json::to_string(outcome(&first)).unwrap();
    assert!(whole.contains("host_seed"));

    let (chosen, other) = run(json!({"pipeline": steps, "root_seed": 7}));
    assert_ne!(seeds, other);
    let notice = warnings(&chosen);
    assert!(notice.contains("seed 7 of the run"), "{notice}");
    assert!(!notice.contains("no random_state given"), "{notice}");
    // An operator that draws nothing gives no notice.
    let (record, _) = run(json!([LINE]));
    assert!(!warnings(&record).contains("seed"));
}

#[test]
fn an_error_of_the_host_names_the_step_and_the_fold() {
    let data = data();
    let run = |steps: Value| hosted(&toy("toy"), steps, &data, json!({}));
    let error = run(json!(["lib.Broken"])).unwrap_err();
    for part in [
        "`toy:lib.Broken` failed in Fit",
        "fold `fold:declared:0`",
        "ValueError: too few rows",
    ] {
        assert!(error.contains(part), "{error}");
    }
    // A choice goes on with the others, as with the operators of Methods.
    let record = run(json!([{"model": {"_or_": ["lib.Broken", LINE]}}])).unwrap();
    let warnings = warnings(&record).join("\n");
    assert!(warnings.contains("too few rows"), "{warnings}");
}

#[test]
fn an_operator_that_no_library_has_is_refused() {
    let data = data();
    let error = run(json!(["lib.Line"]), &data).unwrap_err();
    let without = "has no host for the operators of another library";
    assert!(error.contains(without), "{error}");
    let toy = toy("toy");
    let error = hosted(&toy, json!(["lib.Absent"]), &data, json!({})).unwrap_err();
    assert!(error.contains("the `toy` host does not have it"), "{error}");
}

/// Every operator of every pipeline is made before the first fit.
/// A machine with too little memory is no answer about the rows, in any language.
#[test]
fn too_little_memory_is_no_refusal() {
    let refuses = |message: &str, pruned| {
        let error = HostError {
            message: message.into(),
            refused: true,
            pruned,
        };
        error.is_refusal()
    };
    for message in [
        "MemoryError: Unable to allocate 3.00 GiB for an array with shape (20000, 20000)",
        "RuntimeError: [enforce fail at alloc_cpu.cpp:114] DefaultCPUAllocator: can't allocate memory",
        "RuntimeError: CUDA error: out of memory",
        "InternalError: failed to allocate memory",
        "XlaRuntimeError: RESOURCE_EXHAUSTED: Failed to allocate request for 2.0GiB",
        "cannot allocate vector of size 7.5 Gb",
        "RangeError: Array buffer allocation failed",
        "RuntimeError: std::bad_alloc",
        "ValueError: [Errno 12] Cannot allocate memory",
        "ValueError: Unable to allocate 3 GiB",
        "_ArrayMemoryError: Unable to allocate 512. MiB for an array with shape (8192, 8192) and data type float64",
        "OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB (GPU 0; 7.79 GiB total capacity)",
        "RuntimeError: DefaultCPUAllocator: not enough memory: you tried to allocate 8000000000 bytes.",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate",
        "RuntimeError: MPS backend out of memory (MPS allocated: 9.00 GB)",
        "ResourceExhaustedError: {{function_node __wrapped__MatMul}} OOM when allocating tensor with shape[9,9]",
        "XlaRuntimeError: INTERNAL: Failed to allocate 2147483648 bytes for new constant",
        "XGBoostError: bad allocation",
        "cannot allocate buffer",
        "vector memory exhausted (limit reached?)",
        "vector memory limit of 16.0 Gb reached, see mem.maxVSize()",
        "'Calloc' could not allocate memory (1000 of 8 bytes)",
        "WebAssembly.Memory(): could not allocate memory",
        "Aborted(Cannot enlarge memory arrays to size 2147483648 bytes (OOM))",
    ] {
        assert!(!refuses(message, false), "{message}");
        assert!(refuses(message, true), "{message}");
    }
    // A word alone says nothing of the memory: these are about the rows.
    for message in [
        "ValueError: too few rows",
        "ValueError: cannot allocate samples to three folds",
        "ValueError: unable to allocate 3 samples to 5 bins",
        "RuntimeError: failed to allocate groups to folds",
        "ValueError: bad allocation of observations",
        "ValueError: allocation failed for class 2",
    ] {
        assert!(refuses(message, false), "{message}");
    }
}

#[test]
fn a_wrong_choice_is_refused_before_any_fit() {
    let data = data();
    let steep = json!({"class": "lib.Line", "params": {"slope": "steep"}});
    for (choice, message) in [
        (
            steep,
            "`toy:lib.Line` refuses its parameters: TypeError: slope is a number",
        ),
        (json!("lib.Absent"), "the `toy` host does not have it"),
    ] {
        let toy = toy("toy");
        let steps = json!([{"model": {"_or_": ["lib.Line", choice]}}]);
        let error = hosted(&toy, steps, &data, json!({})).unwrap_err();
        assert!(error.contains(message), "{error}");
        assert!(calls(&toy, "fit").is_empty());
    }
}

/// A network shows its training when `train_params` ask for it, and another model has no text.
/// The searched epochs keep their step.
#[test]
fn a_network_receives_the_verbose_of_its_training_and_whole_steps_of_epochs() {
    let data = data();
    let search = json!({"engine": "n4m", "sampler": "random", "n_trials": 6, "seed": 1,
        "model_params": {"slope": [1.0, 2.0]},
        "train_params": {"epochs": {"type": "int", "low": 5, "high": 20, "step": 5}, "verbose": 0}});
    let recipe = |class: &str, search: Value| json!([{"model": class, "train_params": {"verbose": 2}, "finetune_params": search}]);
    let host = toy("toy");
    let record = hosted(&host, recipe("lib.Net", search), &data, json!({})).unwrap();
    let fits = calls(&host, "fit");
    let shown = |verbose: u32| {
        let own = move |call: &&Value| call["params"]["verbose"] == json!(verbose);
        fits.iter().filter(own).count()
    };
    // Six trials for each search on its inner folds, then the three folds and the final model.
    assert_eq!((shown(0), shown(2)), (6 * (3 * 2 + 3), 4));
    let epochs = fits.iter().map(|call| call["params"]["epochs"].as_i64());
    let epochs = epochs.collect::<Option<BTreeSet<_>>>().unwrap();
    assert!(epochs.len() > 1 && epochs.iter().all(|n| [5, 10, 15, 20].contains(n)));
    let chosen = last_search(&record).params.keys();
    assert_eq!(chosen.collect::<Vec<_>>(), ["epochs", "slope"]);

    let host = toy("toy");
    let search = json!({"sampler": "grid", "model_params": {"slope": [1.0, 2.0]}, "train_params": {"verbose": 1}});
    hosted(&host, recipe("lib.Line", search), &data, json!({})).unwrap();
    let fits = calls(&host, "fit");
    assert!(fits.iter().all(|call| call["params"]["verbose"].is_null()));
}

#[test]
fn a_complete_grid_gives_the_remaining_trials_to_the_next_phase() {
    let host = toy("python");
    let recipe = json!([{"model":"lib.Line","finetune_params":{
        "engine":"optuna","seed":2,"phases":[{"n_trials":4,"sampler":"grid"},{"n_trials":2,"sampler":"random"}],
        "model_params":{"slope":[0.5,1.0]}}}]);
    hosted(&host, recipe, &data(), json!({})).unwrap();
    let asked = calls(&host, "ask_trial");
    let switches = asked
        .iter()
        .map(|call| &call["params"])
        .filter(|p| p.get("sampler").is_some())
        .collect::<Vec<_>>();
    assert_eq!(
        switches,
        vec![&json!({"trial":2,"sampler":"random","seed":3}); 4]
    );
    assert_eq!(calls(&host, "tell_trial").len(), 24);
}

#[test]
fn a_host_optimiser_proposes_the_trials_that_core_scores() {
    let data = data();
    let line = |slope: f64| json!([{"model": {"class": "lib.Line", "params": {"slope": slope}}}]);
    let recipe = json!([{"model": "lib.Line", "finetune_params": {
        "engine": "optuna", "n_trials": 3, "sampler": "random", "seed": 11, "force_params": {"slope": 1.0},
        "model_params": {"slope": [0.5, 1.0, 1.5]}}}]);
    let host = toy("python");
    let record = hosted(&host, recipe.clone(), &data, json!({})).unwrap();
    let folds = record.store().searches.iter().map(|one| one.fold);
    assert_eq!(Vec::from_iter(folds), [Some(0), Some(1), Some(2), None]);
    let last = last_search(&record);
    assert_eq!(
        (&last.optimizer["engine"], &last.optimizer["seed"]),
        (&json!("optuna"), &json!(11))
    );
    assert_eq!(last.trials.len(), 3);
    for (trial, slope) in last.trials.iter().zip([1.5, 1.0, 0.5]) {
        assert_eq!(json!(trial.params), json!({"slope": slope}));
        assert_eq!(trial.state, "completed");
    }
    // The line of least squares is the best one on held-out rows too.
    assert_eq!(json!(last.params), json!({"slope": 1.0}));
    let plain = hosted(&toy("python"), line(1.0), &data, json!({})).unwrap();
    assert_eq!(later(&[&host], &record), later(&[&host], &plain));
    let opened = calls(&host, "open_study");
    assert_eq!(opened.len(), 4);
    let forced = &opened[0]["params"]["force_params"];
    assert_eq!(
        forced,
        &json!({"model.slope": 1}),
        "the place of the choice 1.0"
    );
    let told = calls(&host, "tell_trial");
    let best = told.last().unwrap();
    assert_eq!(best["params"]["score"].as_f64(), last.trials[2].score);

    // A study can stop a trial, which then has no score and never wins.
    let mut pruned = recipe.clone();
    pruned[0]["finetune_params"]["pruner"] = json!("median");
    let record = hosted(&toy("python"), pruned, &data, json!({})).unwrap();
    let last = last_search(&record);
    let stopped = &last.trials[1];
    assert_eq!((stopped.state.as_str(), stopped.score), ("pruned", None));
    assert_eq!(json!(last.params), json!({"slope": 0.5}));

    // Another language has no study.
    let error = hosted(&toy("toy"), recipe, &data, json!({})).unwrap_err();
    assert!(
        error.contains("`engine: optuna` needs the Python SDK"),
        "{error}"
    );
}

/// Core finds the parameters of a host model by their names, and a grid needs no optimiser.
#[test]
fn a_grid_searches_the_parameters_of_a_host_model() {
    let data = data();
    let recipe = json!([{"model": "lib.Line", "refit_params": {"slope": 2.0},
        "finetune_params": {"sampler": "grid", "model_params": {"slope": [0.5, 1.0]}}}]);
    let host = toy("toy");
    let mut wrong = recipe.clone();
    wrong[0]["train_params"] = json!({"slpoe": 2.0});
    let error = hosted(&host, wrong, &data, json!({})).unwrap_err();
    assert!(error.contains("slpoe"), "{error}");
    assert!(calls(&host, "fit").is_empty());
    let record = hosted(&host, recipe, &data, json!({})).unwrap();
    let last = last_search(&record);
    assert_eq!(json!(last.params), json!({"slope": 1.0}));
    assert_eq!(
        (&last.optimizer["sampler"], &last.optimizer["grid_points"]),
        (&json!("grid"), &json!(2))
    );
    // The final model has the parameters of `refit_params`.
    let double = json!([{"model": {"class": "lib.Line", "params": {"slope": 2.0}}}]);
    let double = hosted(&toy("toy"), double, &data, json!({})).unwrap();
    assert_eq!(later(&[&host], &record), later(&[&host], &double));
}

/// The winner of a search is found among its trials, which also have the fixed values.
#[test]
fn the_best_trial_is_told_beside_fixed_values() {
    let search = json!({"sampler": "grid", "model_params": {"slope": [0.5, 1.0]},
        "train_params": {"verbose": 0}});
    let recipe = json!([{"model": "lib.Line", "finetune_params": search}]);
    let record = hosted(&toy("toy"), recipe, &data(), json!({})).unwrap();
    let found = record.ask(json!([]), json!({"what": "searches"})).unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&found, name);
    let lines = cells("fold").into_iter().zip(cells("best"));
    let lines = lines.zip(cells("params.slope")).collect::<Vec<_>>();
    let searches = &record.store().searches;
    assert_eq!(lines.len(), 2 * searches.len());
    for (search, lines) in searches.iter().zip(lines.chunks(2)) {
        let mut best = lines.iter().filter(|((_, best), _)| *best == json!(true));
        let (_, slope) = best.next().unwrap();
        assert_eq!(*slope, search.params["slope"]);
        assert!(best.next().is_none());
    }
}

/// The library behind each step, and the seed that it received in each fold.
#[test]
fn the_results_tell_the_library_of_each_step_and_the_seeds_of_the_folds() {
    use crate::native_workspace::runs::tests::cells;
    let recipe = json!([CENTER, {"model": "lib.Noise"}]);
    let record = hosted(&toy("toy"), recipe, &data(), json!({})).unwrap();
    let ask = |what: Value| record.ask(json!([]), what).unwrap();
    let found = ask(json!({"what": "provenance"}));
    // The model first, then the step before it.
    for (name, expected) in [
        ("operator", ["lib.Noise", "lib.Center"]),
        ("language", ["toy", "toy"]),
        ("library", ["toy-lib", "toy-lib"]),
        ("version", ["1.4.0", "1.4.0"]),
    ] {
        assert_eq!(cells(&found, name), expected, "{name}");
    }
    let model = &record.store().models[0];
    assert_eq!(cells(&found, "node")[0], json!(model.node));
    assert_eq!(cells(&found, "model"), [&*model.id, &*model.id]);
    let fits = record.store().run.random_state["fits"].clone();
    let fits = fits.as_array().unwrap();
    let scores = ask(json!({"what": "scores", "each": "fold"}));
    let lines = cells(&scores, "fold")
        .into_iter()
        .zip(cells(&scores, "seed"));
    let mut seeds = BTreeSet::new();
    for (fold, seed) in lines {
        assert_eq!(fold.is_null(), seed.is_null());
        if let Some(seed) = seed.as_u64() {
            assert!(fits
                .iter()
                .any(|fit| fit["seed"] == seed && !fit["fold_id"].is_null()));
            seeds.insert((fold.to_string(), seed));
        }
    }
    assert_eq!(seeds.len(), record.store().folds.len());

    // Methods has no library beside it, and no seed of a host.
    let record = hosted(&toy("toy"), json!([CENTER, ridge()]), &data(), json!({})).unwrap();
    let ask = |what: Value| record.ask(json!([]), what).unwrap();
    let found = ask(json!({"what": "provenance"}));
    assert_eq!(
        cells(&found, "operator"),
        [Value::Null, json!("lib.Center")]
    );
    let scores = ask(json!({"what": "scores", "each": "fold"}));
    let names = scores.tables[0].columns.iter().map(|(name, _)| name);
    assert!(!names.collect::<Vec<_>>().contains(&&"seed".to_owned()));
}

/// The fold that `warm_start_fold` names gives its fitted model to the final fit, of the same
/// recipe among several.
#[test]
fn the_final_fit_starts_from_the_fitted_model_of_a_fold() {
    let data = data();
    let source = &data["dataset"]["sources"][0]["array"]["values"];
    let y = data["dataset"]["y"]["values"].as_array().unwrap();
    let line = |rows: Vec<usize>, factor: f64| {
        let x = |row: &usize| source[*row][0].as_f64().unwrap();
        let y = |row: &usize| y[*row].as_f64().unwrap();
        let (mx, my) = (mean(rows.iter().map(x)), mean(rows.iter().map(y)));
        let up = rows.iter().map(|row| (x(row) - mx) * (y(row) - my));
        let down = rows.iter().map(|row| (x(row) - mx).powi(2));
        (up.sum::<f64>() / down.sum::<f64>() * factor, mx, my)
    };
    let refit = json!({"slope": 3.0, "warm_start": true, "warm_start_fold": "fold1"});
    let recipe = json!([{"_grid_": {"slope": [0.1, 1.0]}, "model": LINE, "refit_params": refit}]);
    let host = toy("toy");
    let record = hosted(&host, recipe.clone(), &data, json!({})).unwrap();
    let (start, ..) = line((0..12).filter(|row| row % 3 != 1).collect(), 1.0);
    let (own, mx, my) = line((0..12).collect(), 3.0);
    // The new row has 1 in its first column.
    let expected = my + (start + own) / 2. * (1. - mx);
    let found = later(&[&host], &record).unwrap();
    assert!((found - expected).abs() < 1e-10, "{found} {expected}");
    let started = |call: &Value| call["params"].get("warm_start").is_some();
    assert!(!calls(&host, "fit").iter().any(started));

    for (from, to, text) in [
        (
            "fold1",
            "last",
            "there is no fold `last`; the folds are fold0, fold1, fold2",
        ),
        (
            LINE,
            "toy:lib.Noise",
            "`toy:lib.Noise` cannot do it. A neural network can",
        ),
    ] {
        let recipe = serde_json::from_str(&recipe.to_string().replace(from, to)).unwrap();
        let host = toy("toy");
        let error = hosted(&host, recipe, &data, json!({})).unwrap_err();
        assert!(error.contains(text), "{error}");
        assert!(calls(&host, "fit").is_empty());
    }
}

/// With one holdout fold, the final model reads the rows of the fold: the model of the fold is
/// the final one, also with the same copies. A model that uses its seed, and a final model with
/// other rows or parameters, have a fit of their own.
#[test]
fn the_model_of_the_only_fold_is_the_final_model() {
    let mut data = data();
    for fold in data["fold_ids"].as_array_mut().unwrap() {
        *fold = Value::Null;
    }
    let ids = &data["dataset"]["sample_ids"].as_array().unwrap()[..12];
    let folds = |scope: &str| {
        let fold = json!({"fold_id": "fold0", "train_sample_ids": &ids[4..],
            "validation_sample_ids": &ids[..4]});
        json!({"folds": [fold], "refit_scope": scope})
    };
    let line = |params: Value| json!([{"model": {"class": LINE, "params": params}}]);
    let run = |steps: &Value, scope: &str| {
        let host = toy("toy");
        let record = hosted(&host, steps.clone(), &data, folds(scope)).unwrap();
        let fits = calls(&host, "fit").len();
        let found = record.store().run.extra.get("final_model_of_fold");
        let found = found.map(|found| found["fold_id"].clone());
        (
            fits,
            found.unwrap_or_default(),
            later(&[&host], &record).unwrap(),
            record,
        )
    };
    let one = run(&line(json!({"slope": 2.0})), "holdout_train");
    assert_eq!((one.0, &one.1), (1, &json!("fold0")));
    // Two pipelines have a final fit. The winner is that of the run above.
    let two = run(
        &line(json!({"slope": {"_or_": [2.0, 9.0]}})),
        "holdout_train",
    );
    let refit = [3, usize::from(two.2 == one.2)];
    assert_eq!((refit, &two.1), ([3, 1], &Value::Null));
    let of = |model: &Trained| {
        let reports = outcome(model).score_set.reports.iter();
        let reports = reports.filter(|one| one.fold_id.is_none());
        reports.map(|one| one.metrics.clone()).collect::<Vec<_>>()
    };
    assert_eq!(of(&one.3), of(&two.3));
    let [alone, chosen] = [&one.3, &two.3].map(|run| run.score("validation.rmse"));
    assert_eq!(alone, chosen);

    let copies = json!({"sample_augmentation": {"transformers": ["toy:lib.Shift"], "count": 1}});
    let copied = run(&json!([copies, {"model": LINE}]), "holdout_train");
    assert_eq!((copied.0, copied.1), (3, json!("fold0")));
    let changed = json!([{"model": LINE, "refit_params": {"slope": 3.0}}]);
    for (steps, scope, fits) in [
        (line(json!({})), "full_train", 2),
        (json!([{"model": "toy:lib.Noise"}]), "holdout_train", 2),
        (changed, "holdout_train", 2),
    ] {
        let found = run(&steps, scope);
        assert_eq!((found.0, found.1), (fits, Value::Null), "{steps}");
    }
}

/// The spectra as two sources with these columns.
fn two_sources(swir: std::ops::Range<usize>, nir: std::ops::Range<usize>) -> Value {
    let mut two = data();
    let whole = two["dataset"]["sources"][0].clone();
    let sources = [("swir", swir), ("nir", nir)].map(|(name, columns)| {
        let mut source = whole.clone();
        source["name"] = json!(name);
        source["feature_names"] = Value::Null;
        source["array"]["shape"][1] = json!(columns.len());
        for row in source["array"]["values"].as_array_mut().unwrap() {
            *row = json!(row.as_array().unwrap()[columns.clone()]);
        }
        source
    });
    two["dataset"]["sources"] = json!(sources);
    two
}

/// A host step learns from each source alone, as a step of Methods.
#[test]
fn a_host_step_reads_each_source_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let two = two_sources(0..3, 3..7);
    let host = toy("toy");
    let steps = json!([{"class": CENTER}, {"class": SNV}, {"model": ridge()}]);
    let record =
        json!({"dataset": two, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}});
    let fit = || crate::test_results::run(&record, "", &library(), "host-sources");
    let record = with_toys(&[&host], fit).unwrap();
    let widths = calls(&host, "fit").into_iter();
    let mut widths = widths
        .map(|call| call["rows"]["x"][1].clone())
        .collect::<Vec<_>>();
    widths.sort_by_key(Value::to_string);
    assert_eq!(json!(widths), json!([3, 3, 3, 3, 4, 4, 4, 4]));
    let new = request(json!({ "dataset": two }));
    with_toys(&[&host], || {
        crate::pipeline_workflow::predict(&record, &new, &library(), "host-replay")
    })
    .unwrap();
}

/// The table after `merge: all`: the columns of each branch in the written order, then the
/// predictions in the same order.
#[test]
fn merge_all_keeps_the_written_order_of_the_branches() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let snv = json!({"class": SNV});
    // The spread of its predictions tells a model: 1, 100 or 10000 times that of the line.
    let line = |slope: f64| json!({"model": {"class": LINE, "params": {"slope": slope}}});
    let neutral = super::stack::neutral();
    let (r, s) = ("raw", "snv");
    for (branches, columns, slopes) in [
        (
            json!([[line(100.)], [snv, line(1.)], [line(1e4)]]),
            vec![r, s, r],
            vec![1, 0, 2],
        ),
        (
            json!([[snv, line(1e4)], [line(1.)]]),
            vec![s, r],
            vec![2, 0],
        ),
        (
            json!([[line(1.)], [snv, line(1e4)]]),
            vec![r, s],
            vec![0, 2],
        ),
        (
            json!({"b": [line(1e4)], "a": [snv, line(1.)]}),
            vec![r, s],
            vec![2, 0],
        ),
    ] {
        for between in [None, Some(&neutral)] {
            let host = toy("toy");
            let mut dsl = vec![json!({"branch": branches}), json!({"merge": "all"})];
            dsl.extend(between.cloned());
            dsl.push(line(1.));
            hosted(&host, json!(dsl), &data, json!({})).unwrap();
            let width = 7 * columns.len() + slopes.len();
            let tables = host.tables.lock().unwrap();
            let read = tables.iter().filter(|(_, table)| table.cols > 7);
            let read = Vec::from_iter(read);
            assert!(read.len() > 1, "the folds and the refit");
            for (ids, table) in read {
                assert_eq!(table.cols, width);
                for (id, found) in ids.iter().zip(table.values.chunks(width)) {
                    let at = (0..12).find(|at| row(*at) == *id).unwrap();
                    let raw = values(&data, at);
                    for (name, block) in columns.iter().zip(found.chunks(7)) {
                        // SNV gives each row the mean 0.
                        let own = block.iter().zip(&raw).all(|(a, b)| (a - b).abs() < 1e-12);
                        let centred = block.iter().sum::<f64>().abs() < 1e-9;
                        assert_eq!((own, centred), (*name == r, *name == s), "{branches}");
                    }
                }
                let spread = |col: usize| {
                    let centre = mean(column(table, col));
                    let far = column(table, col).map(|v| (v - centre).abs());
                    far.fold(0., f64::max)
                };
                let mut order = Vec::from_iter(0..slopes.len());
                order.sort_by(|a, b| {
                    spread(width - slopes.len() + a).total_cmp(&spread(width - slopes.len() + b))
                });
                let mut expected = Vec::from_iter(0..slopes.len());
                expected.sort_by_key(|at| slopes[*at]);
                assert_eq!(order, expected, "{branches}");
            }
        }
    }
}

/// A stack gives an array of sources x columns to an operator that reads it, and a list keeps
/// the sources that it names.
#[test]
fn a_merge_stacks_or_chooses_the_sources() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let host = toy("toy");
    let run = |merge: Value, model: Value, two: &Value| {
        let steps = json!([{"class": SNV}, {"merge": {"sources": merge}}, {"model": model}]);
        let record = json!({"dataset": two,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}});
        with_toys(&[&host], || {
            crate::test_results::run(&record, "", &library(), "host-merge")
        })
    };
    let even = two_sources(0..3, 3..6);
    let fusion = json!("toy:lib.Fusion");
    let record = run(json!("stack"), fusion.clone(), &even).unwrap();
    let read = |calls: Vec<Value>| calls[0]["rows"]["sources"].clone();
    let array = json!([{"name": "merged", "columns": 6, "presence": false, "shape": [2, 3], "words": null}]);
    assert_eq!(read(calls(&host, "fit")), array);
    let new = request(json!({ "dataset": even }));
    let replayed = with_toys(&[&host], || {
        crate::pipeline_workflow::predict(&record, &new, &library(), "host-merge")
    });
    replayed.unwrap();
    // A splitter reads the rows when no step comes before the stack.
    host.calls.lock().unwrap().clear();
    let split = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 2}}});
    let steps = json!([split, {"merge": {"sources": "stack"}}, {"model": fusion}]);
    let split =
        json!({"dataset": even, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}});
    with_toys(&[&host], || {
        crate::test_results::run(&split, "", &library(), "host-merge")
    })
    .unwrap();
    assert_eq!(read(calls(&host, "fit")), array);
    let options = json!({"strategy": "stack", "sources": ["nir", "swir"], "output_name": "pair"});
    host.calls.lock().unwrap().clear();
    run(options, fusion.clone(), &even).unwrap();
    assert_eq!(read(calls(&host, "fit"))[0]["name"], "pair");
    for merge in [json!(["nir"]), json!({"sources": [1]})] {
        host.calls.lock().unwrap().clear();
        run(merge, fusion.clone(), &two_sources(0..3, 3..7)).unwrap();
        let sources = read(calls(&host, "fit"));
        assert_eq!(
            (&sources[0]["name"], &sources[0]["columns"]),
            (&json!("nir"), &json!(4))
        );
        assert!(sources[1].is_null());
    }
    let widths = run(json!("stack"), fusion, &two_sources(0..3, 3..7)).unwrap_err();
    assert!(
        widths
            .message
            .contains("needs sources of one width, and theirs are [3, 4]"),
        "{widths}"
    );
    let native = run(json!("stack"), ridge(), &even).unwrap_err();
    assert!(
        native.message.contains("an array of 2 x 3 values"),
        "{native}"
    );
}

/// The views of `feature_augmentation` reach the fit of a network with their widths, source by
/// source. The columns that a merge or `concat_transform` joins are one view.
#[test]
fn a_network_receives_the_widths_of_the_views_of_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (one, two) = (data(), two_sources(0..3, 3..7));
    let (snv, center) = (json!({"class": SNV}), json!({"class": CENTER}));
    let views = |action| json!({"feature_augmentation": [snv, center], "action": action});
    let join = json!({"concat_transform": [snv, center]});
    let merge = json!({"merge": {"sources": "concat"}});
    let branch = json!({"branch": [[snv], [center]]});
    for (data, steps, widths) in [
        (&one, json!([views("extend")]), json!([[7, 7, 7]])),
        (&one, json!([views("extend"), center]), json!([[7, 7, 7]])),
        (&one, json!([views("replace")]), json!([[7, 7]])),
        (&one, json!([views("extend"), join]), json!([[14, 14, 14]])),
        (
            &two,
            json!([views("extend")]),
            json!([[3, 3, 3], [4, 4, 4]]),
        ),
        (&two, json!([views("extend"), views("add")]), {
            json!([[3, 3, 3, 3, 3, 3, 3, 3, 3], [4, 4, 4, 4, 4, 4, 4, 4, 4]])
        }),
        (&two, json!([merge, views("extend")]), json!([[7, 7, 7]])),
        (&one, json!([join]), Value::Null),
        (&one, json!([branch, {"merge": "features"}]), Value::Null),
        (&two, json!([]), Value::Null),
        (&two, json!([merge]), Value::Null),
    ] {
        let host = toy("toy");
        let mut dsl = steps.as_array().unwrap().clone();
        dsl.push(json!({"model": "toy:lib.Net"}));
        let record = json!({"dataset": data,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}});
        let run = || crate::test_results::run(&record, "", &library(), "host-views");
        let record = with_toys(&[&host], run).unwrap();
        let fits = calls(&host, "fit").into_iter();
        let fits = Vec::from_iter(fits.filter(|call| call["operator"] == "lib.Net"));
        assert_eq!(fits.len(), 4, "the folds and the refit");
        for fit in fits {
            assert_eq!(fit["rows"]["views"], widths, "{steps}");
        }
        let said = warnings(&record)
            .iter()
            .filter(|text| *text == "Net reads views.")
            .count();
        assert_eq!(said, usize::from(!widths.is_null()), "{steps}");
    }
}

/// A model of numbers has no layout to choose.
#[test]
fn only_a_network_reads_another_layout_than_a_table() {
    let model = |class: &str| json!([{"model": class, "force_layout": "3d"}]);
    let refused = hosted(&toy("toy"), model("toy:lib.Line"), &data(), json!({})).unwrap_err();
    assert!(
        refused.contains("`force_layout: \"3d\"` is for a network"),
        "{refused}"
    );
}

#[test]
fn a_host_says_how_many_columns_its_operators_give() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let toy = toy("toy");
    let gives = |steps: Value, columns: u32| {
        let asked = request(json!({"columns": columns,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}}));
        let ask = || super::super::pipeline_columns(&asked, "", &library());
        let answer = with_toys(&[&toy], ask).unwrap();
        assert_eq!(answer["refusal"], Value::Null);
        let steps = answer["steps"].as_array().unwrap().clone();
        let gives = steps.iter().map(|step| step["gives"].clone());
        gives.take(steps.len() - 1).collect::<Vec<_>>()
    };
    let (exact, most) = (
        |n: u32| json!({"form": "exact", "columns": n}),
        |n: u32| json!({"form": "at_most", "columns": n}),
    );
    let steps = json!([{"class": "lib.Center"}, {"class": "lib.Best"}, {"class": "lib.Kept"},
        {"class": "lib.Root"}, {"class": "lib.Best"}, {"model": ridge()}]);
    let unknown = json!({"form": "unknown"});
    let expected = [exact(7), exact(3), most(3), unknown.clone(), unknown];
    assert_eq!(gives(steps, 7), expected);
    // A promise of the host holds for more columns than the step receives, too.
    let steps = json!([{"class": "lib.Best"}, {"model": ridge()}]);
    assert_eq!(gives(steps, 2), [exact(3)]);
    assert!(calls(&toy, "fit").is_empty());
}

/// A run needs the rows and the columns of the sources that its recipe reads, and no other.
#[test]
fn a_source_that_nothing_reads_can_be_absent() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let host = toy("toy");
    let mut complete = two_sources(0..3, 3..7);
    let partition = |row| if row < 9 { "train" } else { "test" };
    complete["dataset"]["partitions"]["values"] = (0..12).map(partition).collect();
    for row in 9..12 {
        complete["fold_ids"][row] = Value::Null;
    }
    let some = sources::lacking(complete.clone(), &[1, 4]);
    let run = |steps: Value, data: &Value| {
        let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        let record = json!({"dataset": data, "pipeline": pipeline});
        with_toys(&[&host], || {
            crate::test_results::run(&record, "", &library(), "host-unread")
        })
    };
    let reads = |names: Value| json!({"class": "toy:lib.Fusion", "params": {"reads": names}});
    let predicted = |model: &Trained, data: &Value| {
        let rows = request(json!({ "dataset": data }));
        let answer = with_toys(&[&host], || {
            crate::pipeline_workflow::predict(model, &rows, &library(), "host-unread")
        });
        answer.map(|answer| answer["outputs"][0]["predictions"][0]["values"].clone())
    };
    let snv = json!({"class": SNV});
    let read = json!({"model": reads(json!(["swir"]))});
    let swir = json!({"merge": {"sources": ["swir"]}});
    let views = json!({"feature_augmentation": [snv]});
    let ask = json!({"auto_transfer_preproc": {
        "preprocessing_spec": [snv, SCALE], "n_components": 2, "depth": 1, "top_k": 1}});
    let choice = |model: &Trained| {
        let metadata = &model.package().unwrap().template.campaign.metadata;
        metadata.get("transfer_choice").cloned()
    };
    // A search reads what its trials read, whatever the written model reads.
    let tuned = |space: &Value| {
        let options = json!({"n_trials": 2, "sampler": "random", "seed": 1, "model_params": space});
        json!({"model": reads(json!(["swir"])), "finetune_params": options})
    };
    let slopes = json!({"slope": ["float", 0.5, 2.0]});
    let both = json!({"slope": [1, 2], "reads": [["swir"]]});
    let many = (1..=1001).map(f64::from).collect::<Vec<_>>();
    let many = json!({"slope": many, "reads": [["swir"]]});
    let mut alone = complete.clone();
    alone["dataset"]["sources"].as_array_mut().unwrap().pop();
    for (steps, on_one) in [
        (json!([swir, ridge()]), json!([ridge()])),
        (json!([snv, swir, ridge()]), json!([snv, ridge()])),
        (json!([read]), json!([read])),
        (json!([views, read]), json!([views, read])),
        (json!([ask, swir, ridge()]), json!([ask, ridge()])),
        (json!([ask, read]), json!([ask, read])),
        (json!([views, ask, read]), json!([views, ask, read])),
        (json!([ask, tuned(&slopes)]), json!([ask, tuned(&slopes)])),
        (json!([ask, tuned(&both)]), json!([ask, tuned(&both)])),
        (json!([ask, tuned(&many)]), json!([ask, tuned(&many)])),
    ] {
        let model = run(steps.clone(), &some).unwrap_or_else(|e| panic!("{steps}: {e}"));
        let expected = run(on_one, &alone).unwrap();
        assert_eq!(choice(&model), choice(&expected), "{steps}");
        assert_eq!(oof(&model), oof(&expected), "{steps}");
        let all = predicted(&model, &complete).unwrap();
        assert_eq!(predicted(&model, &alone).unwrap(), all, "{steps}");
        assert_eq!(predicted(&model, &some).unwrap(), all, "{steps}");
    }
    let spxy = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 2}}});
    let low = json!({"exclude": {"class": "toy:lib.Low"}});
    let mut final_model = tuned(&slopes);
    final_model["refit_params"] = json!({"reads": ["swir", "nir"]});
    for steps in [
        json!([ridge()]),
        json!([ask, ridge()]),
        json!([{"model": reads(json!([]))}]),
        json!([{"model": reads(json!(["nir"]))}]),
        json!([{"_or_": [read, {"model": reads(json!(["nir"]))}]}]),
        // One of the trials can read the other source, or every one, or nobody knows.
        json!([tuned(&json!({"reads": [["swir"], ["nir"]]}))]),
        json!([tuned(&json!({"reads": [["swir"], []]}))]),
        json!([tuned(&json!({"slope": [1, "steep"]}))]),
        json!([tuned(
            &json!({"slope": {"type": "sorted_tuple", "length": 2, "low": 0, "high": 1}})
        )]),
        json!([final_model]),
        json!([{"_grid_": {"reads": [["swir"], ["nir"]]}, "model": "toy:lib.Fusion"}]),
        // A step that joins the sources leaves none of them alone.
        json!([{"merge": {"sources": "concat"}}, {"class": SCALE}, read]),
        // The folds or the training rows come from the spectra of both.
        json!([spxy, read]),
        json!([spxy, ask, swir, ridge()]),
        json!([low, swir, ridge()]),
    ] {
        let error = run(steps.clone(), &some).unwrap_err().to_string();
        assert!(
            error.contains(r#""nir" has no row for 2 sample(s)"#),
            "{steps}: {error}"
        );
    }
}

/// The error of such a metric is the failure of its recipe: the other recipes of the call go on.
#[test]
fn a_metric_that_fails_leaves_the_other_recipes() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let recipe = |metric: &str| {
        let selection = json!({"metric": {"class": metric}, "direction": "minimize"});
        json!({"schema": "dag-ml.pipeline-dsl.v1", "selection": selection,
            "dsl": crate::run_store::tests::ridges()})
    };
    let of = |pipelines: Value| {
        let asked = json!({"datasets": [{"dataset": data()}], "pipelines": pipelines});
        with_toys(&[&toy("python")], || {
            crate::test_results::run(&asked, "spectra", &library(), "metrics")
        })
    };
    let text = "ZeroDivisionError: no spread";
    let error = of(json!([recipe("lab.Fails")])).unwrap_err();
    assert!(error.message.contains(text), "{error}");
    let run = of(json!([recipe("lab.Fails"), recipe("lab.Worst")])).unwrap();
    assert_eq!(run.0.failed[0]["pipeline"], 0);
    assert!(run.0.stores[0].failures[0].message.contains(text));
    assert!(!run.0.stores[1].models.is_empty());
}

#[test]
fn a_metric_of_the_user_chooses_the_model_and_scores_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let toy = toy("python");
    let metric = json!({"class": "lab.Worst", "name": "cost", "params": {"high": 3.0}});
    let selection = json!({"metric": metric, "direction": "minimize"});
    let run = hosted(
        &toy,
        crate::run_store::tests::ridges(),
        &data(),
        json!({"selection": selection}),
    )
    .unwrap();
    let results = crate::open_results::OpenResults::of_run(run.0.clone());
    let ask = |question: Value| {
        let question = serde_json::from_value(question).unwrap();
        with_toys(&[&toy], || results.ask(&question))
    };
    let models = ask(json!({"ask": {"what": "table", "columns": ["id", "cv.cost", "chosen"]}}));
    let models = models.unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&models, name);
    let costs = cells("cv.cost");
    let costs = costs
        .iter()
        .map(|cost| cost.as_f64().unwrap())
        .collect::<Vec<_>>();
    assert!(costs.len() > 1);
    for (id, cost) in cells("id").iter().zip(&costs) {
        let select = json!([{"op": "get", "models": [id]}]);
        let rows =
            ask(json!({"select": select, "ask": {"what": "predictions", "partition": "cv"}}));
        let rows = rows.unwrap();
        let cells = |name| crate::native_workspace::runs::tests::cells(&rows, name);
        let errors = cells("predicted").into_iter().zip(cells("measured"));
        let errors = errors.map(|(made, truth)| made.as_f64().unwrap() - truth.as_f64().unwrap());
        let worst = errors.map(|error| if error > 0.0 { 3.0 * error } else { -error });
        assert!((worst.fold(0.0, f64::max) - cost).abs() < 1e-9);
    }
    let least = costs.iter().copied().fold(f64::INFINITY, f64::min);
    let chosen = cells("chosen")
        .iter()
        .position(|own| own == &json!(true))
        .unwrap();
    assert_eq!(costs[chosen], least);

    // After the run: the same metric, then another one, on any partition.
    let score = |metric: Value, partition: Value| {
        let ask_score = json!({"what": "score", "metric": metric, "partition": partition});
        ask(json!({"ask": ask_score})).unwrap().record["value"]
            .as_f64()
            .unwrap()
    };
    assert_eq!(score(metric, Value::Null), least);
    let plain = json!("lab.Worst");
    let folds = score(plain.clone(), json!("cv_mean"));
    assert!(folds <= score(plain.clone(), json!("cv")));
    let of_rows =
        json!({"predictions": {"partition": "train"}, "ask": {"what": "score", "metric": plain}});
    let of_rows = ask(of_rows).unwrap().record["value"].as_f64().unwrap();
    assert_eq!(of_rows, score(plain, json!("train")));
    let absent = ask(json!({"ask": {"what": "score", "metric": "lab.Absent"}})).unwrap_err();
    assert!(absent.contains("lab.Absent"), "{absent}");
}
