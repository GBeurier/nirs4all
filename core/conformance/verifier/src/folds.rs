//! Cross-validation on a list of folds that the user gives. A row can be held out several times,
//! once or never. A fold fitted on other rows gives other predictions, so the values of each fold
//! prove which rows it learned.

use crate::data::Ids;
use crate::metrics;
use crate::results::{lines, Results};
use crate::table::Table;
use crate::values::{list, numbers, push, strings, within, worst_by_id, Checks};
use serde_json::Value;
use std::collections::BTreeMap;

pub fn check(
    observation: &Value,
    anchor: &Value,
    data: &Value,
    folds: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let results = Results::of(&observation["fit"]);
    let chosen = results.chosen().unwrap_or("");
    let labels: BTreeMap<String, Option<f64>> = strings(&data["sample_ids"])
        .into_iter()
        .zip(numbers(&data["y"]))
        .collect();
    let mut visits = results.predicted(&results.predictions, chosen, "cv", &[]);
    for line in &mut visits {
        line.measured = vec![labels.get(&line.id).copied().flatten()];
    }

    let declared = list(&folds["folds"]);
    let found = results.split();
    let names = found.iter().map(|fold| Some(fold.name.as_str()));
    let ok = !declared.is_empty() && names.eq(declared.iter().map(|fold| fold["fold_id"].as_str()));
    push(
        checks,
        "folds.declared",
        ok,
        format!("{} folds", found.len()),
    );
    let mut held_out = Ids::new();
    for (fold, own) in declared.iter().zip(metrics::of_folds(&visits, &found)) {
        let name = fold["fold_id"].as_str().unwrap_or("");
        let held: Ids = strings(&fold["validation_sample_ids"])
            .into_iter()
            .collect();
        let rows: Ids = own.iter().map(|line| line.id.clone()).collect();
        let ok = rows == held && own.len() == held.len();
        push(
            checks,
            "folds.validation_rows",
            ok,
            format!("{name}: {} rows", own.len()),
        );
        let rows = own
            .iter()
            .map(|line| (line.id.as_str(), line.predicted.as_slice()));
        let (ok, detail) = within(worst_by_id(rows, &anchor["folds"][name]), atol);
        push(
            checks,
            "folds.values_by_id",
            ok,
            format!("{name}: {detail}"),
        );
        held_out.extend(held);
    }

    let average = results.predicted(&results.average, chosen, "cv", &[]);
    let rows: Ids = average.iter().map(|line| line.id.clone()).collect();
    push(
        checks,
        "average.validated_rows_only",
        rows == held_out,
        format!("{} rows", rows.len()),
    );
    let values = || {
        average
            .iter()
            .map(|line| (line.id.as_str(), line.predicted.as_slice()))
    };
    let means = metrics::averaged(&visits, |line| line.id.clone());
    let named = means
        .iter()
        .map(|line| (line.id.clone(), line.predicted[0].into()));
    let (ok, detail) = within(worst_by_id(values(), &Value::Object(named.collect())), atol);
    push(checks, "average.mean_of_visits", ok, detail);
    let (ok, detail) = within(worst_by_id(values(), &anchor["average"]), atol);
    push(checks, "average.values_by_id", ok, detail);

    // The rows of each repetition have their score. When a row is held out several times, its mean
    // prediction has another one.
    let repeated = metrics::of_repetitions(&visits, &found);
    let mut scores = vec![("cv.rmse", "rmse", repeated)];
    if visits.len() > means.len() {
        scores.push((
            "cv_average.rmse",
            "average_rmse",
            vec![means.iter().collect()],
        ));
    }
    for (name, key, groups) in scores {
        let scores = [
            results.score(chosen, name),
            metrics::mean_score("rmse", &groups, None, &[]),
        ];
        let want = anchor[key].as_f64();
        // A dataset with `aggregate` shows the score of its samples. The rows here are its scans.
        let shown = anchor[format!("{key}_by_sample")].as_f64().or(want);
        let near = |(score, want): (&Option<f64>, Option<f64>)| {
            score
                .zip(want)
                .is_some_and(|(score, want)| (score - want).abs() <= atol)
        };
        let wanted = [shown, want];
        let detail = format!("{scores:?}, expected {wanted:?}, atol {atol}");
        push(
            checks,
            &format!("score.{name}"),
            scores.iter().zip(wanted).all(near),
            detail,
        );
    }

    let replay = Table::of(&observation["replay"]["table"]);
    let replayed = lines(&replay, &[]);
    let rows = replayed
        .iter()
        .map(|line| (line.id.as_str(), line.predicted.as_slice()));
    let (ok, detail) = within(worst_by_id(rows, &anchor["replay"]), atol);
    push(checks, "replay.refit_on_every_row", ok, detail);
}
