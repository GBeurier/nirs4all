//! `auto_transfer_preproc`: the test rows come from another instrument, whose spectra are
//! 1.3 times those of the first one, plus 0.7. SNV gives the same numbers for both.
use super::*;

const FIRST: &str = "n4m:preprocessing.derivatives.first_derivative";

/// The rows 6 to 11 are the rows 0 to 5 seen by the other instrument.
fn two_instruments() -> Value {
    let mut data = data();
    let source = &mut data["dataset"]["sources"][0]["array"]["values"];
    let first: Vec<Vec<f64>> = serde_json::from_value(source.clone()).unwrap();
    for row in 6..12 {
        source[row] = json!(first[row - 6]
            .iter()
            .map(|v| 1.3 * v + 0.7)
            .collect::<Vec<_>>());
    }
    let partition = |row| if row < 6 { "train" } else { "test" };
    data["dataset"]["partitions"]["values"] = json!((0..12).map(partition).collect::<Vec<_>>());
    for row in 6..12 {
        data["fold_ids"][row] = Value::Null;
    }
    data
}

fn search(options: Value) -> Value {
    json!([{"auto_transfer_preproc": options}, {"model": {"class": RIDGE, "params": {"alpha": 0.5}}}])
}

fn listed(more: Value) -> Value {
    let mut options =
        json!({"preprocessing_spec": [{"class": FIRST}, {"class": SNV}], "n_components": 3});
    for (name, value) in more.as_object().unwrap() {
        options[name] = value.clone();
    }
    search(options)
}

fn choice(model: &Trained) -> Value {
    model.package().unwrap().template.campaign.metadata["transfer_choice"].clone()
}

#[test]
fn the_steps_that_align_the_instruments_take_the_place_of_the_search() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two_instruments();
    let record = run(listed(json!({"top_k": 1})), &data).unwrap();
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let written = run(json!([{"class": SNV}, ridge]), &data).unwrap();
    assert_eq!(oof(&record), oof(&written));
    assert_eq!(
        record.config["pipeline"]["dsl"],
        written.config["pipeline"]["dsl"]
    );
    assert_eq!(predict(&record), predict(&written));
    let notices = |run: &Run| run.store().run.notices.join("\n");
    let told = "`auto_transfer_preproc` chose `snv` from the spectra of the training rows and of the 6 test rows, without any target";
    assert!(notices(&record).contains(told));
    // The model of the result shows the chosen step.
    assert_eq!(record.store().models[0].preprocessings, "snv");
    assert!(!notices(&written).contains("auto_transfer_preproc"));
    let choice = choice(&record);
    assert_eq!(
        (&choice["n_train"], &choice["n_test"]),
        (&json!(6), &json!(6))
    );
    let ranking = choice["ranking"].as_array().unwrap();
    // The two candidates, and no step at all.
    assert_eq!(ranking.len(), 3);
    assert_eq!(choice["chosen"], json!([[{"class": SNV}]]));
    assert!(ranking[0]["score"].as_f64() > ranking[1]["score"].as_f64());
    let raw = ranking
        .iter()
        .find(|ranked| ranked["steps"] == json!([]))
        .unwrap();
    assert_eq!(raw["measures"], choice["raw"]);
}

/// The question `choices` has the chosen chains and the whole comparison.
#[test]
fn the_choices_of_the_results_have_the_comparison_of_the_chains() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(listed(json!({"top_k": 1})), &two_instruments()).unwrap();
    let found = record.ask(json!([]), json!({"what": "choices"})).unwrap();
    let cells = |name| crate::native_workspace::runs::tests::cells(&found, name);
    let lines = cells("method").into_iter().zip(cells("entry"));
    let lines = lines.zip(cells("value")).collect::<Vec<_>>();
    let entry = |name: &str| {
        let mut own = lines
            .iter()
            .filter(|((method, entry), _)| method == "auto_transfer_preproc" && entry == name);
        own.next().unwrap().1.as_str().unwrap().to_owned()
    };
    assert_eq!(entry("chosen"), "[snv]");
    let choice = choice(&record);
    let ranking = choice["ranking"].as_array().unwrap();
    let names = entry("ranking");
    assert!(names.starts_with("[snv, "), "{names}");
    assert!(names.contains("no step"), "{names}");
    let score = serde_json::from_str::<Vec<f64>>(&entry("score")).unwrap();
    assert_eq!(score.len(), ranking.len());
    for (score, ranked) in score.iter().zip(ranking) {
        assert_eq!(ranked["score"], *score);
    }
    for (measure, value) in choice["raw"].as_object().unwrap() {
        let values = serde_json::from_str::<Vec<Value>>(&entry(measure)).unwrap();
        assert_eq!(values.len(), ranking.len());
        assert_eq!(ranking[0]["measures"][measure].as_f64(), values[0].as_f64());
        let name = format!("raw.{measure}");
        match value.as_f64() {
            Some(value) => assert_eq!(entry(&name).parse::<f64>().unwrap(), value),
            None => assert!(!cells("entry").contains(&json!(name))),
        }
    }
    assert_eq!(
        (entry("n_train"), entry("n_test")),
        ("6".into(), "6".into())
    );
}

#[test]
fn no_target_has_a_part_in_the_choice() {
    let data = two_instruments();
    let mut other = data.clone();
    for (row, value) in other["dataset"]["y"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *value = json!((row * 7 % 5) as f64);
    }
    let options = || listed(json!({"depth": 2}));
    let (one, two) = (
        run(options(), &data).unwrap(),
        run(options(), &other).unwrap(),
    );
    assert_ne!(oof(&one), oof(&two));
    assert_eq!(choice(&one), choice(&two));
    // Two chains of the two candidates.
    assert_eq!(choice(&one)["ranking"].as_array().unwrap().len(), 5);
}

#[test]
fn the_folds_choose_between_the_best_chains_or_the_model_reads_them_together() {
    let data = two_instruments();
    let several = run(listed(json!({"top_k": 2})), &data).unwrap();
    assert_eq!(oof(&several).len(), 2);
    // The third chain is no step at all: the folds, on the first instrument, cannot judge it.
    let default = run(listed(json!({})), &data).unwrap();
    assert_eq!(oof(&default), oof(&several));
    let merged = run(listed(json!({"top_k": 2, "merge": true})), &data).unwrap();
    let chosen = choice(&merged)["chosen"].clone();
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let written = run(
        json!([{"branch": chosen}, {"merge": "features"}, ridge]),
        &data,
    )
    .unwrap();
    assert_eq!(oof(&merged), oof(&written));
}

/// A chain that takes the instruments further apart never runs, and the raw spectra run when they
/// are the closest.
#[test]
fn the_folds_never_choose_raw_spectra_that_the_instruments_do_not_share() {
    let one = |spec: Value| {
        let options = json!({"preprocessing_spec": [spec], "n_components": 3});
        choice(&run(search(options), &two_instruments()).unwrap())
    };
    let snv = one(json!({"class": SNV}));
    assert_eq!(snv["ranking"].as_array().unwrap().len(), 2);
    assert_eq!(snv["chosen"], json!([[{"class": SNV}]]));
    let mut same = two_instruments();
    let values = &mut same["dataset"]["sources"][0]["array"]["values"];
    for row in 6..12 {
        values[row] = values[row - 6].clone();
    }
    // SNV has the same score as no step: it brings nothing.
    for class in [FIRST, SNV] {
        let options = json!({"preprocessing_spec": [{"class": class}], "n_components": 3});
        let raw = choice(&run(search(options), &same).unwrap());
        assert_eq!(raw["chosen"], json!([[]]), "{raw}");
    }
}

/// The steps before the search come before its candidates.
#[test]
fn the_candidates_follow_the_steps_before_them() {
    let data = two_instruments();
    let mut steps = listed(json!({}));
    steps
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"class": SNV}));
    let after = choice(&run(steps, &data).unwrap());
    // After SNV the instruments are the same, so the raw rows have no distance.
    assert!(after["raw"]["centroid_distance"].as_f64().unwrap() < 1e-9);
}

/// A candidate changes each view of `feature_augmentation` alone, in the choice and in the run.
#[test]
fn the_candidates_change_each_view_before_them() {
    let data = two_instruments();
    let scatter = |ddof: usize| json!({"class": SNV, "params": {"ddof": ddof}});
    let options = json!({"top_k": 1, "depth": 1, "preprocessing_spec": [scatter(0)]});
    let views = json!({"feature_augmentation": [scatter(1)]});
    let mut steps = listed(options);
    steps.as_array_mut().unwrap().insert(0, views.clone());
    let record = run(steps.clone(), &data).unwrap();
    assert_eq!(choice(&record)["chosen"], json!([[scatter(0)]]));
    let written = run(json!([views, scatter(0), steps[2]]), &data).unwrap();
    assert_eq!(oof(&record), oof(&written));
    assert_eq!(predict(&record), predict(&written));
    let ranking = choice(&record)["ranking"].as_array().unwrap().clone();
    let measures = |steps: Value| {
        let found = ranking.iter().find(|one| one["steps"] == steps);
        found.unwrap()["measures"].clone()
    };
    let raw = |row: &[f64]| [row.to_vec(), snv(row, 1)].concat();
    assert_same_measures(&measures(json!([])), &data, raw);
    let changed = |row: &[f64]| [snv(row, 0), snv(&snv(row, 1), 0)].concat();
    assert_same_measures(&measures(json!([scatter(0)])), &data, changed);
}

/// The columns of the second sensor.
fn second(row: &[f64]) -> Vec<f64> {
    let cut = row.iter().take(4).enumerate();
    cut.map(|(at, v)| v * v + at as f64).collect()
}

/// The two instruments with a sensor `nir` and a sensor `mir`.
fn two_sensors() -> Value {
    let mut data = two_instruments();
    let mut source = data["dataset"]["sources"][0].clone();
    let rows: Vec<Vec<f64>> = serde_json::from_value(source["array"]["values"].clone()).unwrap();
    let rows = rows.iter().map(|row| second(row)).collect::<Vec<_>>();
    source["array"]["shape"][1] = json!(rows[0].len());
    source["array"]["values"] = json!(rows);
    source["feature_names"] = Value::Null;
    source["axis_coordinates"] = json!({});
    source["axis_units"] = json!({});
    source["name"] = json!("mir");
    let sources = data["dataset"]["sources"].as_array_mut().unwrap();
    sources[0]["name"] = json!("nir");
    sources.push(source);
    data
}

/// Without a name of a source: the run reads all.
fn trained(steps: Value, data: &Value) -> Result<Run, crate::runs::RunError> {
    let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let record = json!({"dataset": data, "pipeline": pipeline});
    crate::test_results::run(&record, "", &library(), "dsl-test")
}

/// One choice for all the sources: a candidate changes each one alone, as in the run.
#[test]
fn the_candidates_change_each_source() {
    let mut data = two_sensors();
    let centred = json!({"class": SNV, "params": {"ddof": 0}});
    let steps = listed(json!({"top_k": 1, "depth": 1, "preprocessing_spec": [centred]}));
    let record = trained(steps.clone(), &data).unwrap();
    assert_eq!(choice(&record)["chosen"], json!([[centred]]));
    let written = trained(json!([centred, steps[1]]), &data).unwrap();
    assert_eq!(oof(&record), oof(&written));
    let changed = |row: &[f64]| [snv(row, 0), snv(&second(row), 0)].concat();
    let ranking = choice(&record)["ranking"].as_array().unwrap().clone();
    let picked = ranking.iter().find(|one| one["steps"] == json!([centred]));
    data["dataset"]["sources"].as_array_mut().unwrap().pop();
    data["dataset"]["sources"][0]["name"] = json!("spectra");
    assert_same_measures(&picked.unwrap()["measures"], &data, changed);
}

/// The sensor that no model reads has no part in the choice.
#[test]
fn the_choice_reads_the_sources_that_reach_the_model() {
    let data = two_sensors();
    let mut nir = data.clone();
    nir["dataset"]["sources"].as_array_mut().unwrap().pop();
    let views = json!({"feature_augmentation": [{"class": FIRST}]});
    let search = listed(json!({"depth": 1, "top_k": 1}));
    let (ask, model) = (&search[0], &search[1]);
    let first = json!({"merge": {"sources": {"strategy": "concat", "sources": [0]}}});
    let both = json!({"merge": {"sources": "concat"}});
    let apart = json!({"branch": {"by_source": true, "steps": {"nir": [model], "mir": [model]}}});
    let one = |branch: Value| json!({"merge": {"predictions": [{"branch": branch}]}});
    let lists = json!({"branch": [[first, model], [both, model]]});
    let alone = choice(&trained(json!([views, ask, model]), &nir).unwrap());
    for (steps, is_alone) in [
        (json!([views, ask, first, model]), true),
        (json!([views, ask, {"class": SNV}, first, model]), true),
        (json!([views, ask, {"_or_": [first, "both"]}, model]), false),
        (json!([views, ask, {"_or_": [first, first]}, model]), true),
        (json!([views, ask, both, model]), false),
        (json!([views, ask, model]), false),
        (json!([views, ask, apart, one(json!("nir")), model]), true),
        (json!([views, ask, lists, one(json!(0)), model]), true),
        (json!([views, ask, lists, one(json!(1)), model]), false),
        (
            json!([views, ask, apart, {"merge": "predictions"}, model]),
            false,
        ),
    ] {
        let steps: Value =
            serde_json::from_str(&steps.to_string().replace("\"both\"", &both.to_string()))
                .unwrap();
        let found = trained(steps.clone(), &data);
        let found = choice(&found.unwrap_or_else(|error| panic!("{steps}: {error}")));
        assert_eq!(found["raw"] == alone["raw"], is_alone, "{steps}");
        assert_eq!(found["ranking"] == alone["ranking"], is_alone, "{steps}");
    }
}

#[test]
fn a_default_candidate_that_needs_more_columns_is_left_out() {
    let record = run(search(json!({"n_components": 3})), &two_instruments()).unwrap();
    let warnings = warnings(&record);
    assert!(
        warnings
            .iter()
            .any(|text| text.contains("\"window_length\":15")),
        "{warnings:?}"
    );
    assert!(choice(&record)["ranking"].as_array().unwrap().len() > 8);
}

#[test]
fn a_search_that_cannot_run_says_what_to_change() {
    let data = two_instruments();
    let wide = json!({"class": SAVGOL, "params": {"window_length": 15, "polyorder": 3}});
    let scaled = "n4m:models.regularized.ridge";
    let step = listed(json!({}))[0].clone();
    let model = listed(json!({}))[1].clone();
    for (steps, data, words) in [
        (
            search(json!({"preprocessing_spec": [wide]})),
            &data,
            "take it out of `preprocessing_spec`",
        ),
        (
            search(json!({"preprocessing_spec": [{"class": scaled}]})),
            &data,
            "not a transformer",
        ),
        (search(json!({"run_stage2": true})), &data, "run_stage2"),
        (
            search(json!({"top_k": 0})),
            &data,
            "`top_k` and `side_by_side` start at 1",
        ),
        (
            json!([{"_or_": [step, {"class": SNV}]}, model]),
            &data,
            "of a generator",
        ),
        (listed(json!({})), &super::data(), "other instrument"),
    ] {
        let error = run(steps.clone(), data).unwrap_err();
        assert!(error.contains(words), "{steps}: {error}");
    }
}

/// The comparison alone gives the choice of the run, and its steps.
#[test]
fn the_comparison_alone_is_the_one_of_the_run() {
    let data = two_instruments();
    let options = listed(json!({"top_k": 2, "merge": true}))[0]["auto_transfer_preproc"].clone();
    let request = crate::test_fixture::request(json!({"dataset": data, "options": options}));
    let mut alone = crate::pipeline_workflow::transfer_choice(&request, &library()).unwrap();
    let alone = alone.as_object_mut().unwrap();
    assert_eq!(alone.remove("warnings").unwrap(), json!([]));
    let mut steps = alone
        .remove("pipeline")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    steps.push(json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}}));
    let record = run(
        json!([{"auto_transfer_preproc": options}, steps.last()]),
        &data,
    )
    .unwrap();
    assert_eq!(json!(alone), choice(&record));
    assert_eq!(record.store().run.extra["transfer_choice"], choice(&record));
    assert_eq!(oof(&run(json!(steps), &data).unwrap()), oof(&record));
}

/// The steps of each ranked candidate.
fn ranked(model: &Trained) -> Vec<Value> {
    let ranking = choice(model)["ranking"].as_array().unwrap().clone();
    ranking.iter().map(|one| one["steps"].clone()).collect()
}

#[test]
fn sets_of_chains_side_by_side_are_ranked_with_the_others() {
    let (data, step) = (two_instruments(), "concat_transform");
    let alone = listed(json!({"top_k": 1, "depth": 2}));
    let sets = listed(json!({"top_k": 1, "depth": 2, "side_by_side": 3}));
    let [alone, sets] = [alone, sets].map(|steps| choice(&run(steps, &data).unwrap()));
    let ranking = |choice: &Value| choice["ranking"].as_array().unwrap().clone();
    let (chains, every) = (ranking(&alone), ranking(&sets));
    let (pairs, others): (Vec<_>, Vec<_>) = every
        .iter()
        .cloned()
        .partition(|one| !one["steps"][0][step].is_null());
    assert_eq!(others, chains);
    // The four chains that have a step give six pairs and four sets of three.
    assert_eq!((chains.len(), pairs.len()), (5, 10));
    let scores = every.iter().map(|one| one["score"].as_f64().unwrap());
    assert!(Vec::from_iter(scores).is_sorted_by(|a, b| a >= b));
    // The recipe can have the same set as a candidate, with the same score.
    let pair = pairs[0]["steps"].clone();
    let options = json!({"preprocessing_spec": [pair], "n_components": 3});
    let written = ranking(&choice(&run(search(options), &data).unwrap()));
    let same = written.iter().find(|one| one["steps"] == pairs[0]["steps"]);
    assert_eq!(same.unwrap(), &pairs[0]);
}

#[test]
fn a_preset_gives_the_options_that_the_recipe_does_not() {
    let data = two_instruments();
    let ranking = |options| choice(&run(listed(options), &data).unwrap());
    for (preset, options) in [
        ("fast", json!({"depth": 1, "top_k": 1})),
        ("balanced", json!({"depth": 2, "keep": 5, "top_k": 1})),
        (
            "thorough",
            json!({"depth": 2, "side_by_side": 2, "top_k": 1}),
        ),
        (
            "full",
            json!({"depth": 2, "keep": 10, "side_by_side": 2, "top_k": 10}),
        ),
        (
            "exhaustive",
            json!({"depth": 3, "keep": 2, "side_by_side": 3, "top_k": 50}),
        ),
    ] {
        assert_eq!(
            ranking(json!({"preset": preset})),
            ranking(options),
            "{preset}"
        );
    }
    let changed = ranking(json!({"preset": "thorough", "side_by_side": 1, "depth": 1}));
    assert_eq!(changed, ranking(json!({"preset": "fast"})));
    // A text is a preset, and `true` takes every default.
    for (short, long) in [
        (json!("balanced"), json!({"preset": "balanced"})),
        (json!(true), json!({})),
    ] {
        let of = |options| run(search(options), &data).map(|record| choice(&record));
        assert_eq!(of(short), of(long));
    }
    let error = run(listed(json!({"preset": "best"})), &data).unwrap_err();
    assert!(
        error.contains("`fast`, `balanced`, `thorough`, `full`, `exhaustive`"),
        "{error}"
    );
}

#[test]
fn a_generator_gives_its_candidates_and_no_other() {
    let data = two_instruments();
    let step = |class: &str| json!({"class": class});
    let (snv, first, msc) = (
        step(SNV),
        step(FIRST),
        step("n4m:preprocessing.scatter.msc"),
    );
    let ordered = json!({"_or_": [snv, first, msc], "arrange": 2, "_mutex_": [[snv, msc]]});
    let any = json!({"_or_": [snv, msc]});
    for (spec, expected) in [
        (any, json!([[], [snv], [msc]])),
        (
            ordered,
            json!([[], [snv, first], [first, snv], [first, msc], [msc, first]]),
        ),
    ] {
        let record = run(
            listed(json!({"preprocessing_spec": spec, "depth": 1})),
            &data,
        )
        .unwrap();
        let found = ranked(&record);
        let expected = expected.as_array().unwrap();
        assert_eq!(found.len(), expected.len(), "{found:?}");
        assert!(expected.iter().all(|one| found.contains(one)), "{found:?}");
    }
}

#[test]
fn short_names_are_candidates() {
    let data = two_instruments();
    let found = |spec: Value| {
        let options = json!({"preprocessing_spec": spec, "depth": 1});
        run(listed(options), &data).map(|record| ranked(&record))
    };
    let (snv, first) = (json!({"class": SNV}), json!({"class": FIRST}));
    let short = found(json!(["snv", "identity", "snv>d1", ["d1", "snv"]])).unwrap();
    let written = json!([[snv], [], [snv, first], [first, snv]]);
    assert_eq!(short, found(written).unwrap());
    let error = found(json!(["snv", "wav_sym5"])).unwrap_err();
    assert!(error.contains("unknown candidate `wav_sym5`"), "{error}");
}

/// The advice of each refusal names a word that the step reads.
#[test]
fn an_option_of_an_older_version_is_refused_with_the_new_word() {
    let data = two_instruments();
    for (given, advice) in [
        (json!({"run_stage2": true}), "write `depth: 2`"),
        (json!({"stage2_top_k": 5}), "write `keep`"),
        (json!({"stage3_max_order": 2}), "write `side_by_side`"),
        (json!({"stage4_top_k": 5}), "write `top_k`"),
        (json!({"metric_weights": {"cka": 1}}), "write `weights`"),
        (json!({"weights": {"cka": 1}}), "write `covariance`"),
        (json!({"use_augmentation": true}), "write `merge: true`"),
    ] {
        let error = run(listed(given), &data).unwrap_err();
        assert!(error.contains(advice), "{error}");
    }
}

/// `pick` gives steps that read the same spectra, as in a branch: their columns side by side.
#[test]
fn picked_steps_are_views_side_by_side() {
    let data = two_instruments();
    let scatter = |ddof: usize| json!({"class": SNV, "params": {"ddof": ddof}});
    let views = json!([scatter(0), scatter(1)]);
    let spec = json!({"_or_": views, "pick": 2});
    let options = json!({"preprocessing_spec": spec, "depth": 1, "top_k": 2});
    let record = run(listed(options), &data).unwrap();
    let ranking = choice(&record)["ranking"].as_array().unwrap().clone();
    let together = json!([{"concat_transform": views}]);
    let picked = ranking.iter().find(|one| one["steps"] == together);
    let picked = picked.unwrap_or_else(|| panic!("{:?}", ranked(&record)));

    let views = |row: &[f64]| [snv(row, 0), snv(row, 1)].concat();
    assert_same_measures(&picked["measures"], &data, views);
}

fn snv(row: &[f64], ddof: usize) -> Vec<f64> {
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    let square = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    let spread = (square / (row.len() - ddof) as f64).sqrt();
    row.iter().map(|v| (v - mean) / spread).collect()
}

/// `measures` are those of the columns that `made` gives by hand for each row.
fn assert_same_measures(measures: &Value, data: &Value, made: impl Fn(&[f64]) -> Vec<f64>) {
    let mut joined = data.clone();
    let source = &mut joined["dataset"]["sources"][0];
    let read: Vec<Vec<f64>> = serde_json::from_value(source["array"]["values"].clone()).unwrap();
    let rows: Vec<_> = read.iter().map(|row| made(row)).collect();
    source["array"]["shape"][1] = json!(rows[0].len());
    source["array"]["values"] = json!(rows);
    source["feature_names"] = Value::Null;
    source["axis_coordinates"] = json!({});
    source["axis_units"] = json!({});
    let options = json!({"preprocessing_spec": [{"class": SNV}], "depth": 1});
    let raw = choice(&run(listed(options), &joined).unwrap())["raw"].clone();
    // The measures that compare with the spectra before the steps have no value for these.
    let raw = raw.as_object().unwrap().iter();
    let raw: Vec<_> = raw.filter(|(_, value)| value.is_f64()).collect();
    assert!(raw.len() > 2, "{raw:?}");
    for (name, value) in raw {
        let (found, value) = (measures[name].as_f64().unwrap(), value.as_f64().unwrap());
        // The angle of two equal planes is the arc cosine of a number near 1.
        let close = if name == "grassmann_distance" {
            1e-6
        } else {
            1e-9
        };
        assert!((found - value).abs() < close, "{name}: {found}, {value}");
    }
}
