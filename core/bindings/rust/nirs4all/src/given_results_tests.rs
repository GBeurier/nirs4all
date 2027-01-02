use super::*;
use crate::open_model::OpenModel;
use crate::open_results::OpenResults;
use crate::run_store::tests::{data, ridges, run, SCALE, TEST};
use crate::test_fixture::request;
use crate::test_results::{numbers as values, score_of};

fn number(cells: &[f64]) -> Column {
    Column::Number(cells.into())
}

fn text(cells: &[&str]) -> Column {
    Column::Text(labels(cells.iter().map(|cell| Some((*cell).to_owned()))).unwrap())
}

fn frame(said: Value, columns: &[(&str, Column)]) -> Answer {
    let rows = columns.first().map_or(0, |(_, cells)| length(cells));
    let columns = columns
        .iter()
        .map(|(name, cells)| ((*name).to_owned(), cells.clone()));
    let table = Table {
        name: "predictions".into(),
        columns: columns.collect(),
        rows,
        notes: Vec::new(),
    };
    Answer {
        record: said,
        tables: if table.columns.is_empty() {
            Vec::new()
        } else {
            vec![table]
        },
        ..Answer::default()
    }
}

fn given(said: Value, columns: &[(&str, Column)]) -> RunStore {
    of_frame(&frame(said, columns)).unwrap()
}

#[track_caller]
fn near(found: f64, expected: f64) {
    assert!((found - expected).abs() < 1e-9, "{found} {expected}");
}

/// The column of an answer to a question on predictions.
fn asked(results: &OpenResults, ask: Value, name: &str) -> Vec<Value> {
    let question = serde_json::from_value(json!({"ask": ask})).unwrap();
    crate::native_workspace::runs::tests::cells(&results.ask(&question).unwrap(), name)
}

#[test]
fn the_predictions_of_a_program_have_scores() {
    // Errors 1, -1 and 2.
    let store = given(
        json!({"name": "Unscrambler"}),
        &[
            ("sample_ids", text(&["a", "b", "c"])),
            ("predicted", number(&[2.0, 1.0, 5.0])),
            ("measured", number(&[1.0, 2.0, 3.0])),
            ("metadata.site", text(&["north", "south", "north"])),
        ],
    );
    near(score_of(&store, 0, "test.rmse").unwrap(), 2f64.sqrt());
    near(score_of(&store, 0, "test.bias").unwrap(), 2.0 / 3.0);
    let results = OpenResults::of_predictions(store);
    let north = json!({"what": "predictions", "filter": {"metadata": {"site": "north"}}});
    assert_eq!(
        asked(&results, north.clone(), "sample_ids"),
        [json!("a"), json!("c")]
    );
    assert_eq!(asked(&results, north, "residual"), [json!(1.0), json!(2.0)]);
    let error = results.model(None).map(|_| ()).unwrap_err();
    assert!(error.contains("another program"), "{error}");
}

#[test]
fn without_measured_values_the_samples_are_new() {
    let store = given(json!({}), &[("predicted", number(&[2.0, 1.0]))]);
    assert_eq!(store.evaluations[0].partition, Partition::New);
    assert_eq!(
        *store.samples.names,
        ["predict:1", "predict:2"].map(String::from)
    );
    // The values come later, in another order.
    let later = frame(
        json!({}),
        &[
            ("sample_ids", text(&["predict:2", "predict:1"])),
            ("measured", number(&[3.0, 2.0])),
        ],
    );
    let measured = with_measured(&store, &later).unwrap();
    assert_eq!(measured.evaluations[0].partition, Partition::Test);
    // Errors 0 and -2.
    near(score_of(&measured, 0, "test.rmse").unwrap(), 2f64.sqrt());
    let short = frame(json!({}), &[("measured", number(&[3.0]))]);
    assert!(with_measured(&store, &short)
        .unwrap_err()
        .contains("sample_ids"));
}

#[test]
fn a_missing_prediction_is_told_and_left_out_of_the_scores() {
    let store = given(
        json!({}),
        &[
            ("predicted", number(&[2.0, f64::NAN, 5.0])),
            ("measured", number(&[1.0, 2.0, f64::NAN])),
        ],
    );
    let one = &store.evaluations[0];
    assert_eq!(*one.rows, [0, 2]);
    assert_eq!(one.unpredicted.len(), 1);
    // The third row has no measured value.
    near(score_of(&store, 0, "test.rmse").unwrap(), 1.0);
}

#[test]
fn classes_are_names_and_numbers_are_in_their_order() {
    let store = given(
        json!({}),
        &[
            ("measured", text(&["soft", "hard", "hard", "soft"])),
            ("probability.soft", number(&[0.9, 0.2, 0.6, 0.7])),
            ("probability.hard", number(&[0.1, 0.8, 0.4, 0.3])),
        ],
    );
    // The third is wrong: half of `hard` and all of `soft`.
    near(score_of(&store, 0, "test.accuracy").unwrap(), 0.75);
    near(score_of(&store, 0, "test.balanced_accuracy").unwrap(), 0.75);
    let results = OpenResults::of_predictions(store);
    let found = asked(&results, json!({"what": "predictions"}), "predicted");
    assert_eq!(
        found,
        ["soft", "hard", "soft", "soft"].map(|one| json!(one))
    );

    let counted = given(
        json!({"task": "classification"}),
        &[
            ("predicted", number(&[10.0, 2.0, 2.0])),
            ("measured", number(&[10.0, 2.0, 10.0])),
        ],
    );
    let names = counted.samples.targets[0].classes.as_ref().unwrap();
    assert_eq!(names, &["2", "10"]);
    near(score_of(&counted, 0, "test.accuracy").unwrap(), 2.0 / 3.0);
}

#[test]
fn a_name_that_comes_back_is_a_sample_with_scans() {
    let store = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "a", "b"])),
            ("predicted", number(&[1.0, 3.0, 5.0])),
            ("measured", number(&[2.0, 2.0, 4.0])),
        ],
    );
    near(score_of(&store, 0, "test.rmse").unwrap(), 1.0);
    let results = OpenResults::of_predictions(store);
    let question = json!({"select": [{"op": "average_scans"}], "ask": {"what": "score", "score": "test.rmse"}});
    let answer = results
        .ask(&serde_json::from_value(question).unwrap())
        .unwrap();
    // The mean of `a` is exact, and `b` has an error of 1.
    near(answer.record["value"].as_f64().unwrap(), 0.5f64.sqrt());
}

#[test]
fn a_table_of_predictions_reads_again() {
    let store = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "b"])),
            ("predicted.ash", number(&[1.0, 2.0])),
            ("predicted.oil", number(&[3.0, 4.0])),
            ("measured.oil", number(&[3.0, 6.0])),
            ("lower.0.9.ash", number(&[0.0, 1.0])),
            ("upper.0.9.ash", number(&[2.0, 3.0])),
            ("lower.0.9.oil", number(&[2.0, 3.0])),
            ("upper.0.9.oil", number(&[4.0, 5.0])),
            ("group", text(&["g", "h"])),
            ("metadata.year", Column::Integer([Some(2025), None].into())),
        ],
    );
    let results = OpenResults::of_predictions(store.clone());
    let question = json!({"ask": {"what": "predictions"}});
    let answer = results
        .ask(&serde_json::from_value(question).unwrap())
        .unwrap();
    let again = Answer {
        record: json!({"partition": "test"}),
        ..answer
    };
    let again = of_frame(&again).unwrap();
    assert_eq!(again.samples, store.samples);
    assert_eq!(again.evaluations, store.evaluations);
}

#[test]
fn a_wrong_table_says_what_to_write() {
    let refused =
        |said: Value, columns: &[(&str, Column)]| of_frame(&frame(said, columns)).unwrap_err();
    let one = || number(&[1.0]);
    assert!(refused(json!({}), &[("y_pred", one())]).contains("Their columns"));
    assert!(refused(json!({}), &[("predicted", one()), ("fold", one())]).contains("partition"));
    assert!(refused(json!({}), &[("measured", one())]).contains("no predictions of `y`"));
    let half = [("predicted", one()), ("lower.0.9", one())];
    assert!(refused(json!({}), &half).contains("its upper limits"));
    let odds = |cells: [f64; 2]| {
        let [soft, hard] = cells.map(|cell| number(&[cell]));
        vec![
            ("predicted", text(&["soft"])),
            ("probability.soft", soft),
            ("probability.hard", hard),
        ]
    };
    let classes = json!({"classes": ["soft", "hard"]});
    assert!(of_frame(&frame(classes.clone(), &odds([0.67, 0.34]))).is_ok());
    for cells in [[-0.1, 1.1], [0.5, 0.75], [0.5, 0.2], [0.5, f64::NAN]] {
        assert!(refused(classes.clone(), &odds(cells)).contains("class probabilities"));
    }
    // A column for a part of the classes.
    assert!(of_frame(&frame(classes.clone(), &odds([0.3, 0.7])[..2])).is_ok());
    assert!(refused(
        classes,
        &[("predicted", text(&["ripe"])), odds([0.3, 0.7]).remove(1)]
    )
    .contains("no column of probabilities"));
    assert!(refused(
        json!({"classes": ["a", "a"]}),
        &[("predicted", text(&["a"]))]
    )
    .contains("twice"));
    assert!(refused(json!({}), &[("predicted", number(&[]))]).contains("no rows"));
    let unnamed = [("predicted", one()), ("predicted.ash", one())];
    assert!(refused(json!({}), &unnamed).contains("its own"));
    assert!(of_frame(&frame(json!({}), &[])).is_err());
}

/// What the model of a run gives for its test rows, with an error of 0.5 on each one.
fn beside_a_run(results: &OpenResults, said: Value) -> Result<OpenResults, String> {
    let y = values(&data()["dataset"]["y"]["values"]);
    let names = TEST.map(|row| format!("s{row}"));
    let names = names.iter().rev().map(String::as_str).collect::<Vec<_>>();
    let predicted = TEST
        .iter()
        .rev()
        .map(|row| y[*row] + 0.5)
        .collect::<Vec<_>>();
    let own = given(
        json!({"name": "Unscrambler"}),
        &[
            ("sample_ids", text(&names)),
            ("predicted", number(&predicted)),
        ],
    );
    let said = serde_json::from_value(said).unwrap();
    results.add(&OpenResults::of_predictions(own), &said)
}

#[test]
fn predictions_stand_beside_the_models_of_a_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let output = run(ridges(), &data()).0;
    let results = OpenResults::of_run(output);
    let best = |results: &OpenResults| {
        let question = serde_json::from_value(json!({"ask": {"what": "best"}})).unwrap();
        results.ask(&question).unwrap().record["models"][0]["id"].take()
    };
    let more = beside_a_run(&results, json!({})).unwrap();
    // The choice of the run does not change.
    assert_eq!(best(&more), best(&results));
    let table = json!({"what": "table", "columns": ["name", "test.rmse", "refitted"]});
    assert_eq!(asked(&more, table.clone(), "name").len(), 3);
    assert_eq!(asked(&more, table.clone(), "name")[2], "Unscrambler");
    near(asked(&more, table, "test.rmse")[2].as_f64().unwrap(), 0.5);
    let again = beside_a_run(&more, json!({})).map(|_| ()).unwrap_err();
    assert!(again.contains("another `name`"), "{again}");
    let other = beside_a_run(&results, json!({"dataset": "barley"}));
    assert!(other
        .map(|_| ())
        .unwrap_err()
        .contains("no dataset `barley`"));

    // The model of a run still answers, and the added one says that it cannot.
    let id = best(&more);
    assert!(more.model(id.as_str()).is_ok());
    let added = more.results().stores[1].models[0].id.clone();
    let why = more.model(Some(&added)).map(|_| ()).unwrap_err();
    assert!(why.contains("another program"), "{why}");
}

#[test]
fn the_rows_and_values_of_the_run_are_checked() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let output = run(ridges(), &data()).0;
    let runs = output.stores;
    let own = |names: &[&str], extra: &[(&str, Column)]| {
        let mut columns = vec![
            ("sample_ids", text(names)),
            ("predicted", number(&vec![1.0; names.len()])),
        ];
        columns.extend(extra.iter().cloned());
        given(json!({"name": "other"}), &columns)
    };
    let said = Said::default();
    let unknown = beside(&runs, &own(&["s2", "zz"], &[]), &said).unwrap_err();
    assert!(
        unknown.contains("1 of 2") && unknown.contains("zz"),
        "{unknown}"
    );
    // A training row can be predicted by a fold or by the model that learned it.
    let learned = own(&["s0", "s1"], &[]);
    assert!(beside(&runs, &learned, &said).unwrap_err().contains("`cv`"));
    let cv = Said {
        partition: Some(Partition::Cv),
        ..Said::default()
    };
    assert_eq!(
        beside(&runs, &learned, &cv).unwrap().evaluations[0].partition,
        Partition::Cv
    );
    let wrong = own(&["s2", "s5"], &[("measured", number(&[1e6, 1e6]))]);
    let told = beside(&runs, &wrong, &said).unwrap().run.warnings;
    assert!(told[0].starts_with("2 measured values"), "{told:?}");
}

#[test]
fn scores_without_predictions_are_shown_as_given() {
    let article = given(
        json!({"name": "Smith 2020", "scores": {"test.rmse": 0.31}}),
        &[],
    );
    let results = OpenResults::of_predictions(article);
    let table = json!({"what": "table", "columns": ["name", "test.rmse"]});
    near(
        asked(&results, table, "test.rmse")[0].as_f64().unwrap(),
        0.31,
    );
    assert!(results.results().stores[0].run.warnings[0].contains("given by the user"));
}

/// An article gives its predictions of the test samples, and its error of cross-validation.
#[test]
fn scores_stand_beside_predictions_of_rows() {
    let run = given(
        json!({"name": "first"}),
        &[
            ("sample_ids", text(&["a", "b"])),
            ("predicted", number(&[1.0, 2.0])),
            ("measured", number(&[1.0, 2.0])),
        ],
    );
    let runs = [Arc::new(run)];
    let article = |scores: Value| {
        given(
            json!({"name": "Smith 2020", "scores": scores}),
            &[
                ("sample_ids", text(&["a", "b"])),
                ("predicted", number(&[1.5, 2.5])),
            ],
        )
    };
    let told = |store: &RunStore| {
        let given = store.run.warnings.iter();
        given
            .filter(|text| text.contains("given by the user"))
            .count()
    };
    let said =
        |scores: Value| -> Said { serde_json::from_value(json!({"scores": scores})).unwrap() };
    let cv = json!({"cv.rmse": 0.31});
    let with_table = beside(&runs, &article(cv.clone()), &Said::default()).unwrap();
    let with_call = beside(&runs, &article(json!({})), &said(cv.clone())).unwrap();
    let twice = beside(&runs, &article(cv.clone()), &said(cv)).unwrap();
    for store in [&with_table, &with_call, &twice] {
        near(score_of(store, 0, "cv.rmse").unwrap(), 0.31);
        near(score_of(store, 0, "test.rmse").unwrap(), 0.5);
        assert_eq!(told(store), 1);
        // No run made them.
        assert!(store.is_given());
    }
    let why = beside(&runs, &article(json!({})), &said(json!({"test.rmse": 0.1})));
    assert!(why.unwrap_err().contains("they have their score"));
    // The values that are measured later leave the given score.
    let measured = frame(json!({}), &[("measured", number(&[1.0, 2.0]))]);
    let article = article(json!({"cv.rmse": 0.31}));
    let later = with_measured(&article, &measured).unwrap();
    near(score_of(&later, 0, "cv.rmse").unwrap(), 0.31);
    near(score_of(&later, 0, "test.rmse").unwrap(), 0.5);
    assert_eq!(told(&later), 1);
}

#[test]
fn a_model_predicts_as_results() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let recipe = json!([{"class": SCALE}, ridges()[1]]);
    let record = json!({"dataset": data(), "folds": crate::run_store::tests::folds(),
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": recipe}});
    let record = request(record);
    let output = crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:own");
    let output = output.unwrap();
    let stored = output.stores[0].clone();
    let results = OpenResults::of_run(output);
    let model: OpenModel = results.model(None).unwrap();
    let rows = request(json!({"dataset": data()}));
    let made = model.predictions(rows, library.as_ref(), "run:new");
    let made = made.unwrap();
    let store = &made.results().stores[0];
    // The dataset has the measured values: the score is the one that the run gave.
    let id = &store.models[0].id;
    let at = stored.models.iter().position(|one| one.id == *id).unwrap();
    assert_eq!(store.evaluations[0].partition, Partition::Test);
    let all = score_of(store, 0, "test.rmse").unwrap();
    let rows = &store.evaluations[0].rows;
    if rows.len() == TEST.len() {
        near(all, score_of(&stored, at as u32, "test.rmse").unwrap());
    } else {
        // Every row of the dataset was predicted.
        assert_eq!(rows.len(), 12);
    }
    assert_eq!(store.models[0].steps, stored.models[at].steps);
}

#[test]
fn a_calibration_adds_its_intervals() {
    let options = json!({"coverages": [0.5], "training_ids": []});
    let rows = json!({"sample_ids": ["c1", "c2", "c3"], "predictions": [[1.0], [2.0], [3.0]],
        "truth": [[1.1], [2.2], [3.3]]});
    let calibration = crate::calibrate_predictions(
        &serde_json::from_value(rows).unwrap(),
        &serde_json::from_value(options).unwrap(),
    )
    .unwrap();
    let store = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "b"])),
            ("predicted", number(&[10.0, 20.0])),
        ],
    );
    let results = OpenResults::of_predictions(store)
        .calibrated(&calibration)
        .unwrap();
    // The second of three scores: 2 is the ceiling of (3 + 1) * 0.5.
    let asked = |name| values(&asked(&results, json!({"what": "predictions"}), name).into());
    for (found, expected) in asked("lower.0.5").into_iter().zip([9.8, 19.8]) {
        near(found, expected);
    }
    for (found, expected) in asked("upper.0.5").into_iter().zip([10.2, 20.2]) {
        near(found, expected);
    }
    let same = given(
        json!({}),
        &[
            ("sample_ids", text(&["c1", "b"])),
            ("predicted", number(&[10.0, 20.0])),
        ],
    );
    let why = OpenResults::of_predictions(same)
        .calibrated(&calibration)
        .map(|_| ());
    assert!(why.unwrap_err().contains("used to calibrate: c1"));
    let classes = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "b"])),
            ("predicted", text(&["low", "high"])),
        ],
    );
    let why = calibrated(&classes, &calibration).map(|_| ());
    assert!(why
        .unwrap_err()
        .contains("need predictions that are numbers"));

    // The intervals have a half-width of 0.2: the first measured value is in its own.
    let rows = |more: &[(&str, Column)]| {
        let mut columns = vec![
            ("sample_ids", text(&["a", "b"])),
            ("predicted", number(&[10.0, 20.0])),
        ];
        columns.extend(more.iter().cloned());
        conformal_metrics(&given(json!({}), &columns), &calibration)
    };
    let found = rows(&[("measured", number(&[10.1, 21.0]))]).unwrap();
    assert_eq!(found.as_array().unwrap().len(), 1);
    assert_eq!(found[0]["coverage"], json!(0.5));
    assert_eq!(found[0]["unit_coverage"], json!(0.5));
    assert!(found[0]["row_metrics"].is_object());
    assert_eq!(
        rows(&[]).unwrap_err(),
        "conformal_metrics needs the measured truth"
    );
    let some = rows(&[("measured", number(&[10.1, f64::NAN]))]).unwrap_err();
    assert!(some.contains("truth of row 1 is not a number"), "{some}");
}

/// The commands that R and Octave call.
#[test]
fn commands_keep_predictions_in_folders() {
    let folder = tempfile::tempdir().unwrap();
    let at = |name: &str| folder.path().join(name);
    let call = |command: &str, input: &str, destination: &str| {
        let mut words = vec![command.into()];
        words.extend(["--input".into(), at(input).into_os_string()]);
        words.extend([
            "--output".into(),
            at(&format!("{destination}.out")).into_os_string(),
        ]);
        if command != "ask" {
            words.extend(["--destination".into(), at(destination).into_os_string()]);
        }
        crate::archive_command::execute_archive_command(words).map_err(|error| error.to_string())
    };
    let write = |name: &str, bytes: Vec<u8>| std::fs::write(at(name), bytes).unwrap();
    let table = |said: Value, columns: &[(&str, Column)]| {
        dag_ml_results::frame::write_frame(&frame(said, columns))
    };
    let names = || ("sample_ids", text(&["a", "b"]));
    write(
        "first.frame",
        table(
            json!({"name": "first"}),
            &[names(), ("predicted", number(&[1.0, 3.0]))],
        ),
    );
    call("predictions", "first.frame", "new").unwrap();
    let measured = table(
        json!({"predictions": at("new")}),
        &[("measured", number(&[1.0, 1.0]))],
    );
    write("measured.frame", measured);
    call("with_measured", "measured.frame", "first").unwrap();
    write(
        "second.frame",
        table(
            json!({"name": "second"}),
            &[names(), ("predicted", number(&[1.0, 2.0]))],
        ),
    );
    call("predictions", "second.frame", "second").unwrap();
    let added = json!({"results": [at("first")], "predictions": at("second"), "said": {"partition": "test"}});
    write("add.json", added.to_string().into());
    call("add_predictions", "add.json", "added").unwrap();
    let question = json!({"select": [{"op": "sort", "by": "test.rmse"}], "ask": {"what": "table", "columns": ["name", "test.rmse"]}});
    let ask = json!({"results": [at("first"), at("added")], "question": question});
    write("ask.json", ask.to_string().into());
    call("ask", "ask.json", "answer").unwrap();
    let answer = std::fs::read(at("answer.out")).unwrap();
    let answer = dag_ml_results::frame::read_frame(&answer).unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&answer, name);
    assert_eq!(cells("name"), [json!("second"), json!("first")]);
    near(cells("test.rmse")[0].as_f64().unwrap(), 0.5f64.sqrt());
    near(cells("test.rmse")[1].as_f64().unwrap(), 2f64.sqrt());
    // Two folders become one.
    write(
        "save.json",
        json!({"results": [at("first"), at("added")]})
            .to_string()
            .into(),
    );
    call("save", "save.json", "both").unwrap();
    assert_eq!(
        OpenResults::open(&at("both"))
            .unwrap()
            .results()
            .stores
            .len(),
        2
    );
}

#[test]
fn predictions_answer_for_their_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let trained = run(ridges(), &data());
    let results = OpenResults::of_run(trained.0.clone());
    let best = [json!({"op": "top", "n": 1})];
    let ask = |rows: Value, ask: Value| {
        let question = json!({"select": best, "predictions": rows, "ask": ask});
        results.ask(&serde_json::from_value(question).unwrap())
    };
    let score = |rows: Value, score: &str| {
        let answer = ask(rows, json!({"what": "score", "score": score})).unwrap();
        answer.record["value"].as_f64().unwrap()
    };
    near(score(json!({}), "rmse"), trained.score("cv.rmse"));
    near(
        score(json!({"partition": "test"}), "r2"),
        trained.score("test.r2"),
    );
    let average = json!({"partition": "test", "predictor": "average"});
    near(score(average, "rmse"), trained.score("test_average.rmse"));
    // The rows of a fold alone, and three samples of several folds.
    let all = json!({"select": best, "ask": {"what": "predictions", "partition": "cv"}});
    let all = results.ask(&serde_json::from_value(all).unwrap()).unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&all, name);
    let lines = cells("sample_ids").into_iter().zip(cells("fold"));
    let lines = lines
        .zip(values(&cells("residual").into()))
        .collect::<Vec<_>>();
    let rmse = |keep: &dyn Fn(&Value, &Value) -> bool| {
        let own = lines.iter().filter(|((name, fold), _)| keep(name, fold));
        let own = own.map(|(_, error)| error * error).collect::<Vec<_>>();
        (own.iter().sum::<f64>() / own.len() as f64).sqrt()
    };
    near(
        score(json!({"filter": {"fold": "f1"}}), "rmse"),
        rmse(&|_, fold| fold == "f1"),
    );
    let names = json!(["s0", "s1", "s3"]);
    let three = json!({"filter": {"sample_ids": names}});
    let of_three = rmse(&|name, _| names.as_array().unwrap().contains(name));
    near(score(three.clone(), "rmse"), of_three);
    let table = ask(three, json!({"what": "scores"})).unwrap();
    let metrics = crate::native_workspace::runs::tests::cells(&table, "metric");
    assert!(metrics.contains(&json!("rmse")));
    assert!(ask(json!({}), json!({"what": "score", "score": "cv.rmse"}))
        .unwrap_err()
        .contains("`rmse`"));
    assert!(ask(json!({}), json!({"what": "best"})).is_err());
    let chart = json!({"what": "chart", "name": "residuals"});
    assert!(ask(json!({"filter": {"fold": "f1"}}), chart.clone()).is_ok());
    assert!(ask(json!({"partition": "test"}), chart).is_ok());
}

#[test]
fn a_missing_prediction_hides_its_own_target() {
    // The first target has the errors 10 and 0, and the second one has the error 0 alone.
    let store = given(
        json!({"name": "other"}),
        &[
            ("sample_ids", text(&["a", "b"])),
            ("predicted.fat", number(&[10.0, 0.0])),
            ("predicted.water", number(&[f64::NAN, 0.0])),
            ("measured.fat", number(&[0.0, 0.0])),
            ("measured.water", number(&[0.0, 0.0])),
        ],
    );
    let check = |store: RunStore| {
        let told = store.run.warnings.clone();
        assert_eq!(
            told,
            ["1 of 2 measured values of `water` have no prediction and are left out of its scores: a"]
        );
        let results = OpenResults::of_predictions(store);
        let of = |target: &str, name: &str| {
            let question = json!({"ask": {"what": "score", "score": name},
                "select": [{"op": "score_on", "target": target}]});
            let question = serde_json::from_value(question).unwrap();
            results.ask(&question).unwrap().record["value"]
                .as_f64()
                .unwrap()
        };
        near(of("fat", "test.rmse"), 50f64.sqrt());
        near(of("water", "test.rmse"), 0.0);
        let column = |name| asked(&results, json!({"what": "scores", "each": "target"}), name);
        let (metrics, targets) = (column("metric"), column("target"));
        let count = |name: &str| {
            let mut lines = metrics.iter().zip(&targets);
            let at = lines.position(|(metric, target)| metric == "rmse" && target == name);
            column("count")[at.unwrap()].clone()
        };
        assert_eq!([count("fat"), count("water")], [json!(2), json!(1)]);
        let lines = json!({"what": "predictions"});
        assert_eq!(
            asked(&results, lines.clone(), "predicted.water"),
            [json!(null), json!(0.0)]
        );
        assert_eq!(
            asked(&results, lines, "residual.fat"),
            [json!(10.0), json!(0.0)]
        );
        results
    };
    let results = check(store);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("other.zip");
    results.save(&path).unwrap();
    let opened = OpenResults::open(&path).unwrap();
    check((*opened.results().stores[0]).clone());
}

#[test]
fn a_missing_class_is_no_class() {
    // The second sample has no prediction of `taste`. The others are right.
    let store = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "b", "c"])),
            ("predicted.taste", {
                let cells = [Some("soft"), None, Some("hard")];
                Column::Text(labels(cells.iter().map(|cell| cell.map(str::to_owned))).unwrap())
            }),
            ("predicted.colour", text(&["red", "red", "green"])),
            ("measured.taste", text(&["soft", "hard", "hard"])),
            ("measured.colour", text(&["red", "green", "green"])),
        ],
    );
    let results = OpenResults::of_predictions(store);
    let question = json!({"ask": {"what": "scores", "each": "class"},
        "select": [{"op": "score_on", "target": "taste"}]});
    let question = serde_json::from_value(question).unwrap();
    let answer = results.ask(&question).unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&answer, name);
    let lines = cells("class").into_iter().zip(cells("metric"));
    let lines = lines.zip(cells("value")).zip(cells("count"));
    for (((class, metric), value), count) in lines {
        // One sample of each class has a prediction, and it is the right one.
        if ["precision", "recall", "f1"]
            .iter()
            .any(|own| metric == *own)
        {
            assert_eq!((value, count), (json!(1.0), json!(1)), "{class} {metric}");
        }
    }
}

#[test]
fn the_sets_of_classes_follow_their_rows() {
    let mut store = given(
        json!({}),
        &[
            ("sample_ids", text(&["a", "b", "c"])),
            ("predicted", text(&["hard", "soft", "hard"])),
        ],
    );
    let sets = json!([{"coverage": 0.9, "sets": [["hard"], ["soft"], ["hard", "soft"]]}]);
    store.run.extra.insert(CLASS_SETS.into(), sets);
    let results = OpenResults::of_predictions(store.clone());
    let sets = |results: &OpenResults, ask: Value| {
        let question = serde_json::from_value(json!({"ask": ask})).unwrap();
        results.ask(&question).unwrap().record["class_sets"][0]["sets"].take()
    };
    let all = json!({"what": "predictions"});
    assert_eq!(
        sets(&results, all),
        json!([["hard"], ["soft"], ["hard", "soft"]])
    );
    let some = json!({"what": "predictions", "filter": {"sample_ids": ["c", "b"]}});
    assert_eq!(sets(&results, some), json!([["soft"], ["hard", "soft"]]));

    // Beside a run that has the samples in another order.
    let run = given(
        json!({"name": "first"}),
        &[
            ("sample_ids", text(&["c", "d", "a", "b"])),
            ("predicted", text(&["hard", "soft", "hard", "soft"])),
            ("measured", text(&["hard", "soft", "hard", "soft"])),
        ],
    );
    let more = OpenResults::of_predictions(run);
    let more = more.add(
        &OpenResults::of_predictions(store),
        &Said {
            name: Some("second".into()),
            ..Said::default()
        },
    );
    let more = OpenResults::of_predictions((*more.unwrap().results().stores[1]).clone());
    assert_eq!(
        asked(&more, json!({"what": "predictions"}), "sample_ids"),
        ["c", "a", "b"]
    );
    assert_eq!(
        sets(&more, json!({"what": "predictions"})),
        json!([["hard", "soft"], ["hard"], ["soft"]])
    );
}
