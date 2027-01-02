//! The commands that R and Octave chain: a run in a folder, then what its models give.
use super::*;
use crate::run_store::tests::{data, ridges, TEST};
use crate::test_results::numbers;

struct Shell(tempfile::TempDir);

impl Shell {
    fn at(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    fn call(&self, command: &str, input: Value, more: &[(&str, &Path)]) -> Result<Value> {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (asked, answer) = (
            self.at(&format!("{call}.in")),
            self.at(&format!("{call}.out")),
        );
        std::fs::write(&asked, input.to_string())?;
        let mut words = vec![OsString::from(command)];
        let files = [("--input", asked.as_path()), ("--output", answer.as_path())];
        for (name, value) in files.iter().chain(more) {
            words.extend([OsString::from(name), value.as_os_str().to_owned()]);
        }
        crate::archive_command::execute_archive_command(words)?;
        Ok(serde_json::from_slice(&std::fs::read(answer)?)?)
    }

    fn ask(&self, folder: &str, ask: Value) -> Value {
        let asked = json!({"results": [self.at(folder)], "question": {"ask": ask}});
        std::fs::write(self.at("ask.in"), asked.to_string()).unwrap();
        let (input, output) = (self.at("ask.in"), self.at(&format!("{folder}.frame")));
        let _ = std::fs::remove_file(&output);
        let words = ["ask".into(), "--input".into(), input.into_os_string()];
        let words = words
            .into_iter()
            .chain(["--output".into(), output.clone().into_os_string()]);
        crate::archive_command::execute_archive_command(words).unwrap();
        let bytes = std::fs::read(output).unwrap();
        dag_ml_results::frame::read_frame(&bytes).unwrap().record
    }
}

#[test]
fn a_folder_of_results_gives_its_models_to_each_command() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let shell = Shell(tempfile::tempdir().unwrap());
    let library = PathBuf::from(std::env::var("NIRS4ALL_METHODS_LIB").unwrap());
    let id = Path::new("first");
    let uses = [("--methods-library", library.as_path()), ("--run-id", id)];
    // A new training reads the folds of the dataset.
    let mut data = data();
    let fold = |row: usize| (!TEST.contains(&row)).then(|| format!("f{}", row % 3));
    data["fold_ids"] = json!((0..12).map(fold).collect::<Vec<_>>());
    let written = |data: &Value| crate::test_fixture::dataset(data);
    let recipe =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges(), "refit": {"top_k": 2}});
    let asked = json!({"dataset": {"frame": 0}, "pipeline": recipe});
    let corn = shell.at("corn.n4f");
    std::fs::write(&corn, written(&data).frame().frame().write()).unwrap();
    let run = shell.at("run");
    let with = |more: &[(&'static str, &Path)]| {
        let given = more.iter().map(|(name, path)| (*name, path.to_path_buf()));
        let uses = uses.iter().map(|(name, path)| (*name, path.to_path_buf()));
        given.chain(uses).collect::<Vec<_>>()
    };
    let call = |command: &str, input: Value, more: Vec<(&str, PathBuf)>| {
        let more = more
            .iter()
            .map(|(name, path)| (*name, path.as_path()))
            .collect::<Vec<_>>();
        shell.call(command, input, &more)
    };
    let more = with(&[("--data", &corn), ("--destination", &run)]);
    let made = call("run", asked, more).unwrap();
    assert_eq!(made, json!({"results": run, "charts": [], "rows": []}));
    let models = shell.ask("run", json!({"what": "models"}));
    let models = models["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);

    // The second model, and not the best one.
    let second = models.iter().find(|one| one["chosen"] == false).unwrap();
    let name = PathBuf::from(second["id"].as_str().unwrap());
    let test = json!({"what": "score", "score": "test.rmse"});
    let chosen = [("--archive", run.as_path()), ("--model", name.as_path())];
    let of_model = |more: &[(&'static str, &Path)]| with(&[&chosen[..], more].concat());
    let expected = second["scores"]["test.rmse"].as_f64().unwrap();

    // Its predictions of a dataset with measured values have the same score on the same rows.
    let mut rows = data.clone();
    for (row, partition) in rows["dataset"]["partitions"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *partition = json!(if TEST.contains(&row) { "test" } else { "train" });
    }
    let asked = json!({"dataset": written(&rows).record()});
    let made = shell.at("made");
    call(
        "predict",
        asked.clone(),
        of_model(&[("--destination", &made)]),
    )
    .unwrap();
    let facts = shell.ask("made", json!({"what": "models"}));
    assert_eq!(facts["models"][0]["name"], second["name"]);

    // Its file, without the data of the laboratory, then with its results.
    let file = shell.at("second.n4a");
    let only = |more: &[(&'static str, &Path)]| {
        let more = [&chosen[..], more].concat();
        more.iter()
            .map(|(name, path)| (*name, path.to_path_buf()))
            .collect::<Vec<_>>()
    };
    call("export", json!({}), only(&[("--destination", &file)])).unwrap();
    let values = |path: &Path, id: Option<&Path>| {
        let mut more = vec![("--archive", path.to_path_buf())];
        more.extend(id.map(|id| ("--model", id.to_path_buf())));
        more.extend(with(&[]));
        let answer = call("predict", asked.clone(), more).unwrap();
        let rows = answer["outputs"][0]["predictions"][0]["values"]
            .as_array()
            .unwrap();
        rows.iter().flat_map(numbers).collect::<Vec<_>>()
    };
    let own = values(&run, Some(&name));
    assert!(!own.is_empty());
    assert_eq!(values(&file, None), own);
    assert_ne!(values(&run, None), own, "the best model predicts otherwise");
    let whole = shell.at("whole.n4a");
    let contents = json!({"contents": "results"});
    call("export", contents, only(&[("--destination", &whole)])).unwrap();
    let kept = json!({"select": [{"op": "get", "models": [second["id"]]}], "ask": test});
    let kept = json!({"results": [whole], "question": kept});
    std::fs::write(shell.at("kept.in"), kept.to_string()).unwrap();
    let out = shell.at("kept.frame");
    let words = [
        "ask".into(),
        "--input".into(),
        shell.at("kept.in").into_os_string(),
        "--output".into(),
        out.clone().into_os_string(),
    ];
    crate::archive_command::execute_archive_command(words).unwrap();
    let kept = dag_ml_results::frame::read_frame(&std::fs::read(out).unwrap()).unwrap();
    assert!((kept.record["value"].as_f64().unwrap() - expected).abs() < 1e-12);

    // A new training runs the whole recipe again, so on the same rows each model has its score.
    let again = shell.at("again");
    let request = json!({"dataset": {"frame": 0}, "mode": "full"});
    let more = of_model(&[("--data", &corn), ("--destination", &again)]);
    let made = call("retrain", request, more).unwrap();
    assert_eq!(made["results"], json!(again));
    let again = shell.ask("again", json!({"what": "models"}));
    for (new, old) in again["models"].as_array().unwrap().iter().zip(models) {
        assert_eq!(new["params"], old["params"]);
        let score = |model: &Value| model["scores"]["test.rmse"].as_f64().unwrap();
        assert!((score(new) - score(old)).abs() < 1e-9);
    }

    // A workspace stands where a folder does.
    let lab = shell.at("lab");
    super::super::project::create_workspace(&lab, "lab").unwrap();
    let add = json!({"name": "add", "results": run});
    crate::native_workspace::runs::tests::call(&lab, add).unwrap();
    assert_eq!(values(&lab, Some(&name)), own);
    assert_eq!(values(&lab, None), values(&run, None));
    let copy = shell.at("copy");
    let of_lab = json!({"workspace": lab, "filter": {"dataset": "native-qualification"}});
    call("save", of_lab, vec![("--destination", copy.clone())]).unwrap();
    assert_eq!(values(&copy, Some(&name)), own);

    // A model of Methods is no object of a language.
    let words = ["export_model", "--archive"].map(OsString::from);
    let words = words.into_iter().chain([
        lab.clone().into_os_string(),
        "--destination".into(),
        shell.at("ridge").into_os_string(),
    ]);
    let refused = crate::archive_command::execute_archive_command(words).unwrap_err();
    assert!(
        refused.to_string().contains("a model of Methods"),
        "{refused}"
    );
    assert!(!shell.at("ridge").exists());

    // A writer removes the run. A reader of the first state is told, and never reads another one.
    let opened = crate::native_workspace::runs::tests::call(&lab, json!({"name": "list"})).unwrap();
    let pins = json!({"at_revision": opened["revision"],
        "expected_workspace_id": opened["workspace_id"]});
    let revision = PathBuf::from(opened["revision"].to_string());
    let workspace = PathBuf::from(opened["workspace_id"].as_str().unwrap());
    let seen = |revision: &Path, more: &[(&'static str, &Path)]| {
        let own = [
            ("--archive", lab.as_path()),
            ("--model", name.as_path()),
            ("--at-revision", revision),
            ("--workspace-id", workspace.as_path()),
        ];
        let own = own.iter().chain(more);
        own.map(|(option, value)| (*option, value.to_path_buf()))
            .collect::<Vec<_>>()
    };
    let export = |revision: &Path, file: &str| {
        let words = seen(revision, &[("--destination", &shell.at(file))]).into_iter();
        let words = words.flat_map(|(option, value)| [option.into(), value.into_os_string()]);
        let output = [
            "--output".into(),
            shell.at(&format!("{file}.json")).into_os_string(),
        ];
        let words = std::iter::once(OsString::from("export"))
            .chain(words)
            .chain(output);
        crate::archive_command::execute_archive_command(words)
    };
    // The file of a name without a suffix, and the usual parts without an input.
    export(&revision, "model_v1.2").unwrap();
    assert_eq!(values(&shell.at("model_v1.2.n4a"), None), own);
    let refused = export(&revision, "model.onnx").unwrap_err().to_string();
    assert!(refused.contains("write 'model.n4a'"), "{refused}");
    let gone = json!({"schema": crate::native_workspace::SCHEMA, "expected_revision": opened["revision"],
        "operation": {"name": "remove_run", "run": "first", "workspace_id": opened["workspace_id"]}});
    crate::native_workspace::execute(&lab, &gone.to_string(), None).unwrap();
    assert!(export(&revision, "later").is_err());
    let asked = json!({"workspace": lab, "pins": {"expected_revision": opened["revision"]}});
    let later = shell.at("later");
    let refused = call("save", asked, vec![("--destination", later.clone())]).unwrap_err();
    assert!(refused.to_string().contains("revision"), "{refused}");
    let mut other = pins;
    other["expected_workspace_id"] = json!("other");
    let asked = json!({"workspace": lab, "pins": other});
    let refused = call("save", asked, vec![("--destination", later)]).unwrap_err();
    assert!(
        refused.to_string().contains("workspace_identity_mismatch"),
        "{refused}"
    );
}

#[test]
fn a_run_answers_the_charts_and_the_rows_of_its_recipe() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let shell = Shell(tempfile::tempdir().unwrap());
    let library = PathBuf::from(std::env::var("NIRS4ALL_METHODS_LIB").unwrap());
    let corn = shell.at("corn.n4f");
    let data = crate::test_fixture::dataset(&data());
    std::fs::write(&corn, data.frame().frame().write()).unwrap();
    let call = |name: &str, steps: Value| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        let asked = json!({"dataset": {"frame": 0}, "charts": true, "pipeline": recipe});
        let folder = shell.at(name);
        let more = [
            ("--data", corn.as_path()),
            ("--destination", folder.as_path()),
            ("--methods-library", library.as_path()),
            ("--run-id", Path::new(name)),
        ];
        shell.call("run", asked, &more).unwrap()
    };
    let snv = json!({"class": "n4m:preprocessing.scatter.snv"});
    let ridge = ridges()[1].clone();
    let drawn = call("drawn", json!([{"chart_2d": {}}, snv, ridge]));
    assert_eq!(drawn["results"], json!(shell.at("drawn")));
    assert_eq!(drawn["rows"], json!([]));
    let [run] = &drawn["charts"].as_array().unwrap()[..] else {
        panic!("one run")
    };
    assert_eq!(run["run"], "drawn");
    assert_eq!(run["charts"][0]["keyword"], "chart_2d");
    assert!(run["charts"][0]["description"].is_object());

    let rows = call("rows", json!([snv]));
    assert_eq!(rows["charts"], json!([]));
    assert_eq!(rows["rows"][0]["run"], "rows");
    assert!(!rows["rows"][0]["rows"].is_null());
}

#[test]
fn a_calibration_is_scored_on_the_measured_values_of_a_folder() {
    use dag_ml_results::store::Column;
    let shell = Shell(tempfile::tempdir().unwrap());
    let options = json!({"coverages": [0.5], "training_ids": []});
    let rows = json!({"sample_ids": ["c1", "c2", "c3"], "predictions": [[1.0], [2.0], [3.0]],
        "truth": [[1.1], [2.2], [3.3]]});
    let calibration = json!({"rows": rows, "options": options});
    let calibration = shell
        .call("calibrate_predictions", calibration, &[])
        .unwrap();
    let names = ["a", "b"].map(|name| Some(name.to_owned()));
    let names = Column::Text(crate::run_store::labels(names.into_iter()).unwrap());
    let columns = |measured: bool| {
        let mut columns = vec![
            ("sample_ids".to_owned(), names.clone()),
            ("predicted".to_owned(), Column::Number([10.0, 20.0].into())),
        ];
        if measured {
            let cells = Column::Number([10.1, 30.0].into());
            columns.push(("measured".to_owned(), cells));
        }
        columns
    };
    for (name, measured) in [("new", false), ("known", true)] {
        let table = dag_ml_results::table::Table {
            name: "predictions".into(),
            columns: columns(measured),
            rows: 2,
            notes: Vec::new(),
        };
        let given = dag_ml_results::table::Answer {
            record: json!({}),
            tables: vec![table],
            ..Default::default()
        };
        let store = crate::given_results::of_frame(&given).unwrap();
        OpenResults::of_predictions(store)
            .save(&shell.at(name))
            .unwrap();
    }
    // Half of the intervals, 0.2 on each side, have their measured value.
    let asked = |place: Value| {
        let asked = json!({"predictions": place, "calibration": calibration});
        shell.call("conformal_metrics", asked, &[])
    };
    let metrics = asked(json!(shell.at("known"))).unwrap();
    assert_eq!(metrics[0]["coverage"], 0.5);
    assert_eq!(metrics[0]["unit_coverage"], 0.5);
    let why = asked(json!(shell.at("new"))).unwrap_err().to_string();
    assert!(
        why.contains("conformal_metrics needs the measured truth"),
        "{why}"
    );

    // The same predictions in a workspace.
    let lab = shell.at("lab");
    super::super::project::create_workspace(&lab, "lab").unwrap();
    let keep =
        json!({"name": "save_predictions", "predictions": shell.at("known"), "saved_as": "may"});
    crate::native_workspace::runs::tests::call(&lab, keep).unwrap();
    let saved = json!({"workspace": lab, "saved_predictions": "may"});
    assert_eq!(asked(saved.clone()).unwrap(), metrics);
    let sure = shell.at("sure");
    let asked = json!({"predictions": saved, "calibration": calibration});
    let more = [("--destination", sure.as_path())];
    shell.call("predict_calibrated", asked, &more).unwrap();
    assert_eq!(OpenResults::open(&sure).unwrap().results().stores.len(), 1);
}
