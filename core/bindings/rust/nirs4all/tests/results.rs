//! Results in a folder and in a workspace, as a program that uses this library reads them.
use std::path::{Path, PathBuf};

use dag_ml_results::table::Answer;
use nirs4all::ask::frame;
use nirs4all::native_workspace;
use nirs4all::open_results::OpenResults;
use nirs4all::request::{self, Request};
use nirs4all::run_folder;
use nirs4all::run_output::RunOutput;
use serde_json::{json, Value};

#[path = "../src/test_fixture.rs"]
#[allow(dead_code)]
mod test_fixture;

const RUN: &str = "run:results:qualification";

fn library() -> PathBuf {
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library");
    PathBuf::from(library).canonicalize().unwrap()
}

/// A run of two PLS models, and its folder in `root`.
fn trained(root: &Path) -> (RunOutput, PathBuf) {
    let request = test_fixture::request(json!({"dataset": test_fixture::dense_training_record(),
    "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl":[
        {"model":{"class":"n4m:models.pls.pls_regression", "params":{
            "solver":"nipals", "scale_x":true, "scale_y":true, "n_components":{"_or_":[1,2]}
        }}}
    ]}}));
    let run = nirs4all::pipeline_workflow::run(&request, "spectra", &library(), RUN).unwrap();
    let folder = root.join("run");
    run_folder::save(&run, &folder).unwrap();
    (run, folder)
}

fn ask(results: &OpenResults, select: Value, what: Value) -> Result<Answer, String> {
    let question = json!({"select": select, "ask": what});
    results.ask(&serde_json::from_value(question).unwrap())
}

/// The scores of the models and every line of their predictions, as a language receives them.
fn answers(results: &OpenResults) -> Result<[Vec<u8>; 2], String> {
    let models = ask(results, json!([]), json!({"what": "table"}))?;
    let predictions = ask(results, json!([]), json!({"what": "predictions"}))?;
    assert_eq!((models.tables[0].rows, predictions.tables[0].rows), (2, 24));
    Ok([frame(&models), frame(&predictions)])
}

/// A workspace in `root` with the run of this folder.
fn workspace(root: &Path, folder: &Path) -> impl Fn(Value) -> Result<Value, String> {
    let (root, library) = (root.to_owned(), library());
    let call = move |operation: Value| {
        let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
        native_workspace::execute(&root, &request.to_string(), Some(&library))
            .map(|receipt| receipt["result"].clone())
            .map_err(|error| error.to_string())
    };
    call(json!({"name": "create", "project_id": "results"})).unwrap();
    call(json!({"name": "add", "results": folder})).unwrap();
    call
}

#[test]
fn a_folder_and_its_copy_have_the_results_of_the_run() {
    let root = tempfile::tempdir().unwrap();
    let (run, folder) = trained(root.path());
    let live = OpenResults::of_run(run);
    let expected = answers(&live).unwrap();

    let opened = OpenResults::open(&folder).unwrap();
    assert_eq!(answers(&opened).unwrap(), expected);
    let absent = json!([{"op": "get", "models": ["absent"]}]);
    assert!(ask(&opened, absent, json!({"what": "table"})).is_err());
    let absent = json!({"what": "predictions", "partition": "absent"});
    assert!(ask(&opened, json!([]), absent).is_err());

    let copy = root.path().join("copy");
    opened.save(&copy).unwrap();
    let copied = OpenResults::open(&copy).unwrap();
    assert_eq!(answers(&copied).unwrap(), expected);
    let [own, other] = [&folder, &copy].map(|place| {
        let (file, _) = run_folder::model(place, None).unwrap();
        std::fs::read(file).unwrap()
    });
    assert_eq!(own, other);
    std::fs::write(copy.join("run.json"), b"{}").unwrap();
    assert!(OpenResults::open(&copy).is_err());
}

#[test]
fn a_workspace_answers_as_the_run_and_refuses_a_changed_byte() {
    let temp = tempfile::tempdir().unwrap();
    let (_, folder) = trained(temp.path());
    let root = temp.path().join("project");
    let call = workspace(&root, &folder);
    let of_folder = || answers(&OpenResults::open(&folder)?);
    let of_workspace = || {
        answers(&OpenResults::of_workspace(
            &root,
            &Default::default(),
            &json!({"run": RUN}),
        )?)
    };
    let expected = of_folder().unwrap();
    assert_eq!(of_workspace().unwrap(), expected);

    let members = call(json!({"name": "list"})).unwrap()["runs"][0]["members"].clone();
    let members = members.as_object().unwrap();
    assert!(members.keys().any(|name| name.ends_with(".n4a")));
    for (name, hash) in members {
        let object = root.join("objects").join(hash.as_str().unwrap());
        for path in [object, folder.join(name)] {
            let original = std::fs::read(&path).unwrap();
            let mut changed = original.clone();
            *changed.last_mut().unwrap() ^= 1;
            std::fs::write(&path, changed).unwrap();
            // A question does not read the models.
            let of_model = name.ends_with(".n4a");
            if path.starts_with(&root) {
                assert!(call(json!({"name": "list", "verify_objects": true})).is_err());
                assert_eq!(of_workspace().is_ok(), of_model, "{name}");
            } else {
                assert_eq!(of_folder().is_ok(), of_model, "{name}");
                let model = OpenResults::open(&folder).and_then(|own| own.model(None));
                assert!(!of_model || model.is_err(), "{name}");
            }
            std::fs::write(&path, original).unwrap();
        }
    }
    assert_eq!(of_workspace().unwrap(), expected);
}

#[test]
fn a_workspace_predicts_rows_under_their_names() {
    let temp = tempfile::tempdir().unwrap();
    let (_, folder) = trained(temp.path());
    let call = workspace(&temp.path().join("project"), &folder);
    let record = test_fixture::dense_training_record();
    let x = &record["dataset"]["sources"][0]["array"]["values"]
        .as_array()
        .unwrap()[..3];
    let ids = ["new2", "new0", "new1"];
    let ask = json!({"name": "predict_matrix", "run": RUN, "x": x, "sample_ids": ids});
    let answer = call(ask).unwrap();
    let answer = &answer["outputs"][0]["predictions"][0];
    assert_eq!(answer["sample_ids"], json!(ids));
    // The same model from its file, with the rows as a host sends them.
    let (file, _) = run_folder::model(&folder, None).unwrap();
    let bytes = std::fs::read(file).unwrap();
    let file = nirs4all::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
    let rows = Request::of_json(json!({"x": x, "sample_ids": ids})).unwrap();
    let read = nirs4all::n4a_owner_native::predict_rows(&file, &rows, &library(), "run:rows");
    let block = read.unwrap()["outputs"][0]["predictions"][0].take();
    assert_eq!(
        (&block["sample_ids"], &block["values"]),
        (&answer["sample_ids"], &answer["values"])
    );
}

fn thirty_rows(ids: &[String]) -> Value {
    let x: Vec<[f64; 3]> = (0..30)
        .map(f64::from)
        .map(|i| [(i * 1.7).sin(), (i * 0.9).cos(), (i * i).sin()])
        .collect();
    let y: Vec<f64> = (0..30)
        .map(|i| 2.0 * x[i][0] - x[i][1] + 0.3 * (i as f64 * 3.1).cos())
        .collect();
    json!({"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":ids,"fold_ids":vec![None::<String>;30],
        "dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"rows","sample_ids":ids,
            "sources":[{"name":"spectra","sample_ids":ids,"representation_id":"tabular_numeric","axes":["sample","feature"],
                "feature_names":null,"axis_units":{},"axis_coordinates":{},"array":{"dtype":"float64","shape":[30,3],"values":x}}],
            "y":{"dtype":"float64","shape":[30],"values":y},"groups":null,
            "partitions":{"dtype":"<U5","shape":[30],"values":vec!["train";30]},"task_type":"regression"}})
}

/// Default folds and scores follow the rows of the dataset, whatever the names.
#[test]
fn sample_names_change_neither_the_default_folds_nor_the_scores() {
    // `s10` sorts before `s2`; the last names are sorted.
    let names: [Vec<String>; 3] = [
        (0..30).map(|i| format!("s{i}")).collect(),
        (0..30).map(|i| format!("s{}", i * 7 % 30)).collect(),
        (0..30).map(|i| format!("s{i:02}")).collect(),
    ];
    let recipe = json!([{"model":{"class":"n4m:models.regularized.ridge",
        "params":{"alpha":0.5,"scale_x":false}}}]);
    let mut scores = Vec::new();
    for ids in &names {
        let record = thirty_rows(ids);
        let run = nirs4all::pipeline_workflow::run(
            &test_fixture::request(json!({"dataset":record,"pipeline":recipe})),
            "spectra",
            &library(),
            "run:rows:pipeline",
        )
        .unwrap();
        let outcome = run.runs[0].models[0].outcome.as_ref().unwrap();
        let folds = &outcome.effective_plan.fold_set.as_ref().unwrap().folds;
        assert_eq!(folds.len(), 2);
        for (number, fold) in folds.iter().enumerate() {
            let held = fold.validation_sample_ids.iter().map(|id| id.as_str());
            assert!(held.eq(ids.iter().skip(number).step_by(2)));
        }
        let reports = outcome.score_set.reports.iter();
        scores.push(reports.map(|one| one.metrics["rmse"]).collect::<Vec<_>>());
    }
    assert_eq!(scores[0], scores[1]);
    assert_eq!(scores[0], scores[2]);
    // scikit-learn: cross_val_predict(Ridge(0.5), x, y, cv=PredefinedSplit(arange(30) % 2)).
    assert!(scores[0]
        .iter()
        .any(|rmse| (rmse - 0.4881710927281768).abs() < 1e-12));
}

#[test]
fn a_chart_of_an_opened_folder_shows_its_stored_scores() {
    let root = tempfile::tempdir().unwrap();
    let (_, folder) = trained(root.path());
    let opened = OpenResults::open(&folder).unwrap();
    let options = json!({"partition": "cv", "score": "cv.rmse"});
    let chart = json!({"what": "chart", "name": "measured_predicted", "options": options});
    let chart = ask(&opened, json!([]), chart).unwrap().record;
    let chart: nirs4all::charts::Chart = serde_json::from_value(chart).unwrap();
    let points = &chart.panels[0].series[0];
    assert_eq!(points.color, nirs4all::charts::Color::Category("cv".into()));
    let nirs4all::charts::Marks::Points { x, y, .. } = &points.marks else {
        panic!("the points of the folds");
    };
    let squares: f64 = x.iter().zip(y).map(|(x, y)| (x - y).powi(2)).sum();
    let rmse = (squares / x.len() as f64).sqrt();
    let title = &chart.panels[0].title;
    assert!(title.ends_with(&format!("cv.rmse {rmse:.4}")), "{title}");
}
