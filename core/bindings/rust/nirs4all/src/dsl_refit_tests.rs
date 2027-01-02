//! The final models that a recipe asks for with `refit`.
use super::*;
use crate::run_store::tests::{data, ridges, rmse};
use crate::test_results::score_of;

fn run(dsl: Value, refit: Value) -> Result<Run, String> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "refit": refit});
    let record = json!({"dataset": data(), "pipeline": recipe});
    let run = crate::test_results::run(&record, "spectra", &library(), "run:refit-test");
    run.map_err(String::from)
}

fn finals(run: &Run) -> Vec<Value> {
    run.lines(json!({"fold": "refit"}))
}

/// The number of `.n4a` files that the folder of the run has.
fn archives(run: &Run) -> usize {
    let files = crate::run_folder::files_of(&run.0).unwrap();
    let names = files.iter().map(|(name, _)| name);
    names.filter(|name| name.ends_with(".n4a")).count()
}

#[test]
fn a_run_without_refit_has_its_scores_and_no_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (with, without) = (
        run(ridges(), json!(true)).unwrap(),
        run(ridges(), json!(false)).unwrap(),
    );
    assert!(finals(&without).is_empty() && !finals(&with).is_empty());
    // The folds do not change.
    let mut folds = with.lines(json!({}));
    folds.retain(|line| line["fold"] != "refit");
    assert_eq!(without.lines(json!({})), folds);
    let (scores, all) = (&without.store().scores, &with.store().scores);
    assert!(!scores.is_empty() && scores.iter().all(|score| all.contains(score)));
    let [own, other] = [&without, &with].map(|run| run.store().selection.as_ref().unwrap());
    assert_eq!((own.chosen, &own.ranked), (other.chosen, &other.ranked));
    assert!(own.refits.is_empty());
    assert_eq!(without["package"], Value::Null);
    assert_eq!((archives(&without), archives(&with)), (0, 1));
    let question = json!({"model": without, "sample_ids": ["q"], "x": [vec![0.5; 7]]});
    let refusal = crate::pipeline_workflow::predict(&question, &library(), "none").unwrap_err();
    assert!(refusal.contains("no fitted model") && refusal.contains("`refit: true`"));
}

#[test]
fn a_ranked_refit_gives_each_of_the_best_pipelines_as_a_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let dsl = |alpha: Value| json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": alpha}}}]);
    let alphas = [0.1, 100.0, 3.0];
    let record = run(dsl(json!({"_or_": alphas})), json!({"top_k": 2})).unwrap();
    // Each pipeline alone gives its CV score and its final model.
    let mut alone = alphas.map(|alpha| {
        let one = run(dsl(json!(alpha)), json!(true)).unwrap();
        (one.score("cv.rmse"), one)
    });
    alone.sort_by(|a, b| a.0.total_cmp(&b.0));
    let store = record.store();
    let selection = store.selection.as_ref().unwrap();
    let models = [&*record, &record["other_refits"][0]];
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    assert_eq!(selection.refits.len(), 2);
    for (rank, (model, refit)) in models.into_iter().zip(&selection.refits).enumerate() {
        let (score, one) = &alone[rank];
        assert_eq!(predict(model), predict(one), "rank {}", rank + 1);
        assert_eq!(refit.selected_by, "cv.rmse");
        assert_eq!(score_of(store, refit.model, "cv.rmse"), Ok(*score));
        let id = &store.models[refit.model as usize].id;
        let own = record.lines(json!({"model": id, "fold": "refit"}));
        let expected = finals(one);
        assert_eq!(
            (own.len(), expected.len()),
            (2, 2),
            "one line for the training rows and one for the test rows"
        );
        for (line, expected) in own.iter().zip(&expected) {
            assert_eq!(line["partition"], expected["partition"]);
            assert_eq!(line["predicted"], expected["predicted"]);
            let name = format!("{}.rmse", line["partition"].as_str().unwrap());
            let found = score_of(store, refit.model, &name).unwrap();
            assert!((found - rmse(line)).abs() < 1e-12, "{name}");
        }
    }
    // Every pipeline has the mean of its fold models on the test rows, also one without a refit.
    let averages = record.lines(json!({"fold": "average", "partition": "test"}));
    let averages = averages.iter().map(|line| line["model"].as_str().unwrap());
    let all = store.models.iter().map(|model| model.id.as_str());
    let all = all.collect::<BTreeSet<_>>();
    assert_eq!(all.len(), alphas.len());
    assert_eq!(averages.collect::<BTreeSet<_>>(), all);
    assert!(store.models.iter().all(|model| model.branch.is_empty()));
    assert_eq!(archives(&record), 2);
    // The best one predicts.
    let first = selection.refits[0].model;
    assert_eq!(
        (selection.chosen, selection.effective),
        (Some(first), Some(first))
    );
}

/// The search of each final model takes the one fold of the recipe, whatever its rank.
#[test]
fn a_ranked_refit_keeps_the_final_search_of_the_winner() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let search = json!({"engine": "n4m", "sampler": "grid", "approach": "single", "seed": 3,
        "model_params": {"alpha": [0.01, 1.0, 100.0]}});
    let dsl = json!([{"_or_": [{"class": SNV}, {"class": SCALE}]},
        {"model": {"class": RIDGE}, "finetune_params": search}]);
    let last = |refit: Value| {
        let record = run(dsl.clone(), refit).unwrap();
        let outcome = &record["training_outcome"];
        let searches = outcome["fold_searches"].as_array().unwrap();
        let last = searches.last().unwrap();
        assert_eq!(last["fold_id"], Value::Null);
        let last = [last["params"].clone(), last["score"].clone()];
        (
            outcome["selected_variant_id"].clone(),
            last,
            predict(&record),
        )
    };
    assert_eq!(last(json!({"top_k": 2})), last(json!(true)));
}

#[test]
fn a_ranked_refit_needs_several_pipelines_of_a_sweep() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(ridges(), json!({"top_k": 5})).unwrap();
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    assert_eq!(record.store().selection.as_ref().unwrap().refits.len(), 2);
    let warnings = record.store().run.warnings.join("\n");
    assert!(warnings.contains("the 5 best pipelines, but the cross-validation ranks 2"));
    let refusal = run(ridges(), json!({"ranking": "median"})).unwrap_err();
    assert!(refusal.contains("`mean_val`"), "{refusal}");
}

/// Models one after the other are two models of the user: each has its final model. The variants
/// of one model give the best of them only.
#[test]
fn each_model_of_the_recipe_has_a_final_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = |class: &str, params: Value| json!({"model": {"class": class, "params": params}});
    let sweep = model(RIDGE, json!({"alpha": {"_or_": [0.1, 100.0, 3.0]}}));
    let pls = model(PLS, json!({"n_components": 2}));
    let record = run(json!([{"class": SCALE}, sweep, pls]), json!(true)).unwrap();
    let rows = finals(&record);
    let names = rows.iter().map(|line| line["name"].as_str().unwrap());
    assert_eq!(
        names.collect::<BTreeSet<_>>(),
        BTreeSet::from(["pls_regression", "ridge"])
    );
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    // The final PLS is the one of its recipe alone.
    let alone = run(json!([{"class": SCALE}, pls]), json!(true)).unwrap();
    let train = |run: &Run| {
        let wanted = json!({"name": "pls_regression", "fold": "refit", "partition": "train"});
        run.line(wanted)["predicted"].clone()
    };
    assert_eq!(train(&record), train(&alone));
}
