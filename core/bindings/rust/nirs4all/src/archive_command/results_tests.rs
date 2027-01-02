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
    let recipe =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges(), "refit": {"top_k": 2}});
    let record = json!({"dataset": data, "pipeline": recipe});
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
    call("run", record, with(&[("--destination", &run)])).unwrap();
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
    let asked = json!({"dataset": rows});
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
    let request = json!({"dataset": data, "mode": "full"});
    let made = call("retrain", request, of_model(&[("--destination", &again)])).unwrap();
    assert_eq!(made["results"], json!(again));
    let again = shell.ask("again", json!({"what": "models"}));
    for (new, old) in again["models"].as_array().unwrap().iter().zip(models) {
        assert_eq!(new["params"], old["params"]);
        let score = |model: &Value| model["scores"]["test.rmse"].as_f64().unwrap();
        assert!((score(new) - score(old)).abs() < 1e-9);
    }
}
