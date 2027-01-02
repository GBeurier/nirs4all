//! Verifier of the shared nirs4all test scenarios.
//!
//! Each SDK launcher runs a scenario through its public API and writes an
//! observation that embeds the owner documents unchanged (DAG-ML
//! TrainingOutcome and ReplayOutcome, or the portable selection result). This
//! program is the only place that interprets them, so the judgement is written
//! once. It is a test tool: no released crate depends on it.
//!
//! Commands:
//!   plan <scenario.yaml>                    normalized JSON plan for launchers
//!   check <scenario.yaml> <observation.json> verdict for one host
//!   compare <scenario.yaml> <observation.json>...  cross-host equivalence

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

type Checks = Vec<Value>;

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("invalid JSON {}: {e}", path.display()))
}

fn read_scenario(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let value: Value = serde_yaml::from_str(&text)
        .unwrap_or_else(|e| panic!("invalid YAML {}: {e}", path.display()));
    assert_eq!(
        value["schema"],
        "nirs4all.test-scenario.v0",
        "unsupported scenario schema in {}",
        path.display()
    );
    value
}

fn relative(scenario: &Path, value: &Value) -> Option<PathBuf> {
    value.as_str().map(|name| {
        let base = scenario.parent().unwrap_or(Path::new("."));
        std::fs::canonicalize(base.join(name)).unwrap_or_else(|_| base.join(name))
    })
}

fn push(checks: &mut Checks, name: &str, ok: bool, detail: impl Into<String>) {
    checks.push(json!({"check": name, "ok": ok, "detail": detail.into()}));
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Array(items) if items.len() == 1 => number(&items[0]),
        _ => None,
    }
}

fn numbers(value: &Value) -> Vec<Option<f64>> {
    match value {
        Value::Array(items) => items.iter().map(number).collect(),
        other => vec![number(other)],
    }
}

/// Every number of a (nested) array in reading order; None marks a non-number.
fn flat(value: &Value) -> Vec<Option<f64>> {
    match value {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        other => vec![other.as_f64()],
    }
}

fn max_abs(left: &[Option<f64>], right: &[Option<f64>]) -> Option<f64> {
    if left.is_empty() || left.len() != right.len() {
        return None;
    }
    let mut worst: f64 = 0.0;
    for (a, b) in left.iter().zip(right) {
        worst = worst.max((a.as_ref()? - b.as_ref()?).abs());
    }
    Some(worst)
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// Unwrap a native pipeline envelope or a bare TrainingOutcome.
fn training_outcome(fit: &Value) -> &Value {
    if fit.get("training_outcome").is_some() {
        &fit["training_outcome"]
    } else if fit.get("outcome").is_some() && fit.get("oof_averages").is_none() {
        &fit["outcome"]
    } else {
        fit
    }
}

/// Declared population: training rows, rows no fit may use, and the
/// validation rows of each fold.
struct Partition {
    train: BTreeSet<String>,
    excluded: BTreeSet<String>,
    folds: BTreeMap<String, BTreeSet<String>>,
}

impl Partition {
    /// Rows that get an out-of-fold prediction: the union of the validation rows.
    fn scored(&self) -> BTreeSet<String> {
        if self.folds.is_empty() {
            self.train.clone()
        } else {
            self.folds.values().flatten().cloned().collect()
        }
    }
}

/// The partition a scenario expects. Folds come from the data (`declared`),
/// from the default rule (`interleaved`: training rows dealt in turn, in dataset
/// order), or from the anchor (`anchor`) or the plan (`recorded`) when a splitter chooses them.
fn expected_partition(outcome: &Value, data: &Value, spec: &Value, anchor: &Value) -> Partition {
    let mut part = partition(data);
    match spec["folds"].as_str() {
        Some("interleaved") => {
            let mut rows: Vec<String> = strings(&data["dataset"]["sample_ids"]);
            rows.retain(|id| part.train.contains(id));
            generated_folds(
                &mut part,
                &rows,
                spec["count"].as_u64().unwrap_or(2) as usize,
            )
        }
        Some("anchor") => {
            part.folds = anchor["folds"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(index, rows)| {
                    (
                        format!("anchor.{index}"),
                        strings(rows).into_iter().collect(),
                    )
                })
                .collect();
        }
        // A splitter without an anchor: the checks of the groups judge the folds of the plan.
        Some("recorded") => {
            for fold in outcome["effective_plan"]["fold_set"]["folds"]
                .as_array()
                .into_iter()
                .flatten()
            {
                part.folds.insert(
                    fold["fold_id"].as_str().unwrap_or("").to_owned(),
                    strings(&fold["validation_sample_ids"])
                        .into_iter()
                        .collect(),
                );
            }
        }
        // The rows of the partition `val` are the only fold.
        Some("validation") => {
            let parts = strings(&data["dataset"]["partitions"]["values"]);
            let rows = strings(&data["dataset"]["sample_ids"])
                .into_iter()
                .zip(parts);
            let held: BTreeSet<String> = rows
                .filter(|(_, part)| part == "val")
                .map(|(id, _)| id)
                .collect();
            part.excluded.retain(|id| !held.contains(id));
            part.train.extend(held.iter().cloned());
            part.folds = BTreeMap::from([("fold0".to_owned(), held)]);
        }
        // A fold list by sample ID. A row that no fold names must not be fitted.
        Some("listed") => {
            for fold in data["listed_folds"].as_array().into_iter().flatten() {
                let rows = strings(&fold["validation_sample_ids"])
                    .into_iter()
                    .collect();
                part.folds
                    .insert(fold["fold_id"].as_str().unwrap_or("").to_owned(), rows);
            }
            let named: BTreeSet<String> = data["listed_folds"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|fold| {
                    [
                        strings(&fold["train_sample_ids"]),
                        strings(&fold["validation_sample_ids"]),
                    ]
                    .concat()
                })
                .collect();
            part.excluded.extend(part.train.difference(&named).cloned());
            part.train = named;
        }
        _ => {}
    }
    // A training row without a target takes no part in the run.
    if spec["unlabelled"] == "left_out" {
        let mask = data["dataset"]["target_mask"]["values"]
            .as_array()
            .or(data["dataset"]["target_mask"].as_array());
        for (id, observed) in strings(&data["dataset"]["sample_ids"])
            .iter()
            .zip(mask.into_iter().flatten())
        {
            if observed == &json!(false) && part.train.remove(id) {
                part.excluded.insert(id.clone());
                part.folds.values_mut().for_each(|rows| {
                    rows.remove(id);
                });
            }
        }
    }
    part
}

/// An anchor of `derive_repeated_cv.py` in the form of the native anchors.
fn native_anchor(mut anchor: Value, query: &Value) -> Value {
    if anchor["average"].is_object() {
        let ids = strings(&query["sample_ids"]);
        let values: Vec<Value> = ids.iter().map(|id| anchor["replay"][id].clone()).collect();
        anchor["oof"] = anchor["average"].clone();
        anchor["selection"] = json!({"ranked_scores": [anchor["rmse"]]});
        anchor["replay"] = json!({"sample_ids": ids, "values": values});
    }
    anchor
}

/// Rebuild the declared training population, folds and excluded rows from data.
fn partition(data: &Value) -> Partition {
    let dataset = &data["dataset"];
    let ids = strings(&dataset["sample_ids"]);
    let roles = strings(&dataset["partitions"]["values"]);
    let folds = data["fold_ids"].as_array().cloned().unwrap_or_default();
    let mut out = Partition {
        train: BTreeSet::new(),
        excluded: BTreeSet::new(),
        folds: BTreeMap::new(),
    };
    for (index, id) in ids.iter().enumerate() {
        // A copy is in no fold and no score. It trains with its row, which the values prove.
        if !data["copy_of"][index].is_null() {
            continue;
        }
        if roles.get(index).map(String::as_str) == Some("train") {
            out.train.insert(id.clone());
            if let Some(label) = folds.get(index).and_then(Value::as_str) {
                out.folds
                    .entry(label.to_owned())
                    .or_default()
                    .insert(id.clone());
            }
        } else {
            out.excluded.insert(id.clone());
        }
    }
    out
}

/// Folds a profile generates itself when the data declares none: the
/// unshuffled K-fold over the ordered training IDs, fold k = ids[k::K].
fn generated_folds(part: &mut Partition, rows: &[String], count: usize) {
    part.folds.clear();
    for (index, id) in rows.iter().enumerate() {
        part.folds
            .entry(format!("generated.{}", index % count))
            .or_default()
            .insert(id.clone());
    }
}

/// Dependence unit of every physical row: `origin` reads the record's
/// `origin_ids`, `unit` its `independent_unit_ids`, `declared` the dataset's `groups`.
/// `joined` merges the groups that share an origin and names each one after its first row.
fn unit_ids(data: &Value, source: &Value) -> Option<BTreeMap<String, String>> {
    let units = match source.as_str()? {
        "origin" => strings(&data["origin_ids"]),
        "unit" => strings(&data["dataset"]["independent_unit_ids"]),
        "joined" => {
            let origins = strings(&data["origin_ids"]);
            let mut groups = strings(&data["dataset"]["groups"]["values"]);
            for row in 0..groups.len() {
                let first = origins
                    .iter()
                    .position(|origin| *origin == origins[row])
                    .unwrap();
                let (from, to) = (groups[row].clone(), groups[first].clone());
                groups
                    .iter_mut()
                    .filter(|group| **group == from)
                    .for_each(|group| *group = to.clone());
            }
            groups
        }
        _ => strings(&data["dataset"]["groups"]["values"]),
    };
    Some(
        strings(&data["dataset"]["sample_ids"])
            .into_iter()
            .zip(units)
            .collect(),
    )
}

fn check_fit_scope(
    outcome: &Value,
    data: &Value,
    part: &Partition,
    spec: &Value,
    checks: &mut Checks,
) {
    let groups = unit_ids(data, &spec["groups"]);
    // A single holdout (`refit: fold_train`) refits on the rows it trained on.
    let refit_rows = if spec["refit"] == "fold_train" {
        part.train.difference(&part.scored()).cloned().collect()
    } else {
        part.train.clone()
    };
    // No specimen, origin or independent unit on both sides of a recorded fold.
    for units in [
        groups.clone(),
        unit_ids(data, &json!("origin")),
        unit_ids(data, &json!("unit")),
    ]
    .iter()
    .flatten()
    {
        if groups.is_none() || units.is_empty() {
            break;
        }
        for fold in outcome["effective_plan"]["fold_set"]["folds"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let side = |key: &str| -> BTreeSet<Option<String>> {
                strings(&fold[key])
                    .iter()
                    .map(|id| units.get(id).cloned())
                    .collect()
            };
            let (fitted, held) = (side("train_sample_ids"), side("validation_sample_ids"));
            let shared: Vec<_> = fitted.intersection(&held).cloned().collect();
            push(
                checks,
                "fit_scope.groups_not_split",
                shared.is_empty() && !held.is_empty(),
                format!("{}: {shared:?}", fold["fold_id"]),
            );
        }
    }
    let membership: BTreeSet<Vec<String>> = part
        .folds
        .values()
        .map(|rows| rows.iter().cloned().collect())
        .collect();
    let recorded: BTreeSet<Vec<String>> = outcome["effective_plan"]["fold_set"]["folds"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|fold| {
            strings(&fold["validation_sample_ids"])
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        })
        .collect();
    push(
        checks,
        "fit_scope.recorded_folds",
        recorded == membership,
        format!("{} folds", recorded.len()),
    );
    let entries = outcome["training_influence"]["entries"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    push(
        checks,
        "fit_scope.entries",
        !entries.is_empty(),
        format!("{} fit records", entries.len()),
    );
    let mut held_out = BTreeSet::new();
    let mut refitted = false;
    for entry in &entries {
        let scope = entry["scope_id"].as_str().unwrap_or("");
        let fitted: BTreeSet<String> = strings(&entry["physical_sample_ids"]).into_iter().collect();
        let leaked: Vec<_> = fitted.intersection(&part.excluded).cloned().collect();
        let label = format!(
            "{} {} {}",
            entry["kind"].as_str().unwrap_or(""),
            scope,
            entry["node_id"]
        );
        if !leaked.is_empty() {
            push(
                checks,
                "fit_scope.no_excluded_rows",
                false,
                format!("{label} fitted {leaked:?}"),
            );
            continue;
        }
        if let Some(origin) = &groups {
            // Every fit record names the origins of exactly the rows it fitted.
            let want: BTreeSet<String> = fitted
                .iter()
                .filter_map(|id| origin.get(id).cloned())
                .collect();
            let got: BTreeSet<String> = strings(&entry["group_ids"]).into_iter().collect();
            if got != want {
                push(
                    checks,
                    "fit_scope.group_ids",
                    false,
                    format!("{label}: {got:?} != {want:?}"),
                );
            }
        }
        if scope.starts_with("refit:") {
            refitted = true;
            push(
                checks,
                "fit_scope.refit_population",
                fitted == refit_rows,
                label,
            );
        } else if scope.starts_with("fit_cv:") {
            let fold = part.folds.iter().find(|(_, rows)| {
                let expected: BTreeSet<String> = part.train.difference(rows).cloned().collect();
                expected == fitted
            });
            match fold {
                Some((name, _)) => {
                    held_out.insert(name.clone());
                }
                None => push(
                    checks,
                    "fit_scope.fold_population",
                    false,
                    format!("{label}: {fitted:?}"),
                ),
            }
        } else if !fitted.is_subset(&part.train) {
            push(checks, "fit_scope.train_subset", false, label);
        }
    }
    let declared: BTreeSet<String> = part.folds.keys().cloned().collect();
    push(
        checks,
        "fit_scope.every_declared_fold_held_out",
        held_out == declared,
        format!("held out {held_out:?} of declared {declared:?}"),
    );
    if outcome["refit"]["status"] == "completed" {
        push(
            checks,
            "fit_scope.refit_recorded",
            refitted,
            "a completed refit names its training rows",
        );
    }
}

/// Ranking rule: scores ordered by the objective, equal scores in any order,
/// each declared candidate at most once, consecutive ranks, and the first one selected.
fn check_ranking(outcome: &Value, selection: &Value, checks: &mut Checks) {
    let candidates = selection["ranked_candidates"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let sign = if selection["objective"] == "maximize" {
        -1.0
    } else {
        1.0
    };
    let variants = outcome["effective_plan"]["variants"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let known = |id: &str| id.contains(":trial:") || variants.iter().any(|v| v["variant_id"] == id);
    let keys: Option<Vec<f64>> = candidates
        .iter()
        .map(|c| number(&c["score"]).map(|score| sign * score))
        .collect();
    let names: BTreeSet<&str> = candidates
        .iter()
        .filter_map(|c| c["candidate_id"].as_str())
        .filter(|id| known(id))
        .collect();
    let ordered = names.len() == candidates.len()
        && keys
            .as_ref()
            .is_some_and(|k| !k.is_empty() && k.windows(2).all(|w| w[0] <= w[1]));
    let ranks = candidates
        .iter()
        .enumerate()
        .all(|(i, c)| c["rank"].as_u64() == Some(i as u64 + 1));
    let ties = keys.map_or(0, |k| k.windows(2).filter(|w| w[0] == w[1]).count());
    push(
        checks,
        "selection.ranking_rule",
        ordered && ranks,
        format!("{} candidates, {ties} ties", candidates.len()),
    );
    let chosen = &selection["selected_candidate_id"];
    let best = candidates
        .first()
        .map_or(&Value::Null, |c| &c["candidate_id"]);
    push(
        checks,
        "selection.first_ranked_wins",
        !chosen.is_null() && chosen == best,
        format!("{chosen}"),
    );
}

/// The model of the recipe, or the entry of its `_or_` list that the selected variant names.
fn chosen_model<'a>(outcome: &Value, recipe: &'a Value) -> Option<&'a Value> {
    let model = recipe["dsl"]
        .as_array()?
        .iter()
        .find_map(|step| step.get("model"))?;
    let Some(choices) = model.get("_or_") else {
        return Some(model);
    };
    let variants = outcome["effective_plan"]["variants"].as_array()?;
    let selected = variants
        .iter()
        .find(|variant| variant["variant_id"] == outcome["selected_variant_id"])?;
    let label = selected["choices"].as_object()?.values().next()?["label"].as_str()?;
    choices.get(label.rsplit_once("choice")?.1.parse::<usize>().ok()?)
}

fn check_selection(
    outcome: &Value,
    recipe: &Value,
    anchor: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let selections = outcome["execution_bundle"]["selections"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let Some(selection) = selections.values().next() else {
        push(checks, "selection.present", false, "no selection record");
        return;
    };
    for (field, key) in [
        ("metric", "metric_name"),
        ("objective", "objective"),
        ("scope", "evaluation_scope"),
    ] {
        if let Some(want) = spec.get(field) {
            push(
                checks,
                &format!("selection.{field}"),
                &selection[key] == want,
                format!("{}", selection[key]),
            );
        }
    }
    check_ranking(outcome, selection, checks);
    let ranked: Vec<Option<f64>> = selection["ranked_candidates"]
        .as_array()
        .map(|c| c.iter().map(|r| number(&r["score"])).collect())
        .unwrap_or_default();
    let want = numbers(&anchor["selection"]["ranked_scores"]);
    let diff = max_abs(&ranked, &want);
    push(
        checks,
        "selection.ranked_scores",
        diff.is_some_and(|d| d <= atol),
        format!("max abs {diff:?}, atol {atol}"),
    );
    if let Some(expected) = anchor["selection"]["selected_patch"]
        .as_object()
        .filter(|patch| !patch.is_empty())
    {
        let chosen = chosen_model(outcome, recipe);
        for (name, value) in expected {
            let found = chosen.and_then(|model| model["params"].get(name));
            // Numbers compare by value (4 and 4.0 agree); other values exactly.
            let ok = found.is_some_and(|found| match (number(found), number(value)) {
                (Some(a), Some(b)) => a == b,
                _ => found == value,
            });
            push(
                checks,
                &format!("selection.selected_patch.{name}"),
                ok,
                format!("{found:?}"),
            );
        }
    }
}

/// Whether the numbers agree to `atol` and everything else is equal. JavaScript writes 1.0 as 1.
fn close(found: &Value, want: &Value, atol: f64) -> bool {
    if let (Some(found), Some(want)) = (number(found), number(want)) {
        return (found - want).abs() <= atol;
    }
    match (found, want) {
        (Value::Object(found), Value::Object(want)) => {
            found.len() == want.len()
                && want.iter().all(|(key, value)| {
                    found
                        .get(key)
                        .is_some_and(|found| close(found, value, atol))
                })
        }
        (Value::Array(found), Value::Array(want)) => {
            found.len() == want.len()
                && found
                    .iter()
                    .zip(want)
                    .all(|(found, want)| close(found, want, atol))
        }
        _ => found == want,
    }
}

/// Every trial of a search: its steps, its parameters, its status and its score.
fn check_search(outcome: &Value, anchor: &Value, spec: &Value, checks: &mut Checks) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let trials = outcome["variant_records"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let expected = anchor["trials"].as_array().cloned().unwrap_or_default();
    let count = !expected.is_empty() && trials.len() == expected.len();
    let first = |same: &dyn Fn(&Value, &Value) -> bool| {
        trials
            .iter()
            .zip(&expected)
            .position(|(found, want)| !same(found, want))
    };
    let other = first(&|found, want| {
        let steps = found["choices"].as_array().cloned().unwrap_or_default();
        let operators: Vec<&Value> = steps.iter().map(|step| &step["operator"]).collect();
        let params = steps.last().map_or(&Value::Null, |model| &model["params"]);
        operators
            .into_iter()
            .eq(want["steps"].as_array().into_iter().flatten())
            && want["params"].as_object().is_some_and(|wanted| {
                wanted
                    .iter()
                    .all(|(name, value)| close(&params[name], value, 1e-12))
            })
    });
    push(
        checks,
        "search.proposals",
        count && other.is_none(),
        format!("{} trials, first other trial {other:?}", trials.len()),
    );
    let other = first(&|found, want| {
        found["status"] == want["status"] && close(&found["score"], &want["score"], atol)
    });
    push(
        checks,
        "search.scores",
        count && other.is_none(),
        format!("first other trial {other:?}, atol {atol}"),
    );
    let summary = &outcome["diagnostics"]["tuning"];
    let best = &anchor["best_trial"];
    let score = &expected
        .get(best.as_u64().unwrap_or(0) as usize)
        .unwrap_or(&Value::Null)["score"];
    let ok = !best.is_null()
        && &summary["best_trial"] == best
        && close(&summary["best_value"], score, atol);
    push(
        checks,
        "search.best_trial",
        ok,
        format!("{} {}", summary["best_trial"], summary["best_value"]),
    );
}

/// The search inside each fold, then that of the final model: the winner, its score and
/// every trial. The anchor names a fold by its held-out rows, so owner fold names do not matter.
fn check_fold_searches(outcome: &Value, anchor: &Value, spec: &Value, checks: &mut Checks) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let list = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let folds = list(&outcome["effective_plan"]["fold_set"]["folds"]);
    // No row for the final model, and none at all for a fold that the plan does not have.
    let held = |search: &Value| -> Option<BTreeSet<String>> {
        let fold = &search["fold_id"];
        if fold.is_null() {
            return Some(BTreeSet::new());
        }
        folds
            .iter()
            .find(|f| &f["fold_id"] == fold)
            .map(|f| strings(&f["validation_sample_ids"]).into_iter().collect())
    };
    let (found, wanted) = (
        list(&outcome["fold_searches"]),
        list(&anchor["fold_searches"]),
    );
    push(
        checks,
        "fold_searches.count",
        !wanted.is_empty() && found.len() == wanted.len(),
        format!("{} searches", found.len()),
    );
    for want in &wanted {
        let rows: BTreeSet<String> = strings(&want["held_out"]).into_iter().collect();
        let search = found
            .iter()
            .find(|search| held(search).as_ref() == Some(&rows))
            .unwrap_or(&Value::Null);
        let label = rows.first().map_or("refit", String::as_str);
        push(
            checks,
            &format!("fold_searches.winner[{label}]"),
            search["params"] == want["params"],
            format!("{}, expected {}", search["params"], want["params"]),
        );
        let detail = format!(
            "{}, expected {}, atol {atol}",
            search["score"], want["score"]
        );
        push(
            checks,
            &format!("fold_searches.score[{label}]"),
            close(&search["score"], &want["score"], atol),
            detail,
        );
        // Values can be tried twice and in any order, but each one is tried.
        let (trials, values) = (list(&search["trials"]), list(&want["trials"]));
        let tried: BTreeSet<Option<usize>> = trials
            .iter()
            .map(|trial| {
                let params = &trial["choices"]
                    .as_array()
                    .and_then(|steps| steps.last())
                    .unwrap_or(&Value::Null)["params"];
                values.iter().position(|value| {
                    let same = |(name, wanted): (&String, &Value)| &params[name] == wanted;
                    value["params"]
                        .as_object()
                        .is_some_and(|wanted| wanted.iter().all(same))
                        && close(&trial["score"], &value["score"], atol)
                })
            })
            .collect();
        let complete = !values.is_empty() && tried == (0..values.len()).map(Some).collect();
        push(
            checks,
            &format!("fold_searches.trials[{label}]"),
            complete,
            format!(
                "{} trials of {} values, atol {atol}",
                trials.len(),
                values.len()
            ),
        );
    }
}

/// The names of the classes of one target, and how many of them the training rows have.
/// The names of the observed training rows come first, then the others, each part in
/// code point order. Empty when the classes are numbers.
fn class_names(data: &Value, target: Option<usize>) -> (Vec<String>, usize) {
    let ds = &data["dataset"];
    let cell = |values: &Value, row: usize| match &values[row] {
        Value::Array(cells) => cells
            .get(target.unwrap_or(0))
            .cloned()
            .unwrap_or(Value::Null),
        other => other.clone(),
    };
    let (mut trained, mut others) = (BTreeSet::new(), BTreeSet::new());
    for (row, part) in strings(&ds["partitions"]["values"]).iter().enumerate() {
        if let (Value::String(name), true) = (
            cell(&ds["y"]["values"], row),
            cell(&ds["target_mask"]["values"], row) != false,
        ) {
            if part == "train" {
                trained.insert(name)
            } else {
                others.insert(name)
            };
        }
    }
    let count = trained.len();
    (
        trained
            .iter()
            .chain(others.difference(&trained))
            .cloned()
            .collect(),
        count,
    )
}

/// A model of named classes keeps the training names, and a prediction gives them back.
fn check_names(
    outcome: &Value,
    replay: &Value,
    data: &Value,
    target: Option<usize>,
    checks: &mut Checks,
) {
    let (mut names, count) = class_names(data, target);
    names.truncate(count);
    if names.is_empty() {
        return;
    }
    let stored = &outcome["outputs"][0]["binding"]["class_labels"];
    push(
        checks,
        "names.model",
        *stored == json!([names]),
        format!("{stored}"),
    );
    let columns = &replay["class_labels"];
    push(
        checks,
        "names.replay_columns",
        *columns == json!(names),
        format!("{columns}"),
    );
    let numbers = numbers(&replay["outputs"][0]["predictions"][0]["values"]);
    let want: Vec<Option<&String>> = numbers
        .iter()
        .map(|n| names.get(n.unwrap_or(f64::MAX) as usize))
        .collect();
    push(
        checks,
        "names.replay_labels",
        !want.is_empty() && replay["labels"] == json!(want),
        format!("{}", replay["labels"]),
    );
}

/// Declared label of one row; None when the mask marks it unobserved.
type Labels = BTreeMap<String, Vec<Option<f64>>>;

/// Labels by sample ID. `target` picks one column of a multi-target record.
fn labels(data: &Value, target: Option<usize>) -> Labels {
    let ds = &data["dataset"];
    let row = |value: &Value| -> Vec<Value> {
        value
            .as_array()
            .cloned()
            .unwrap_or_else(|| vec![value.clone()])
    };
    let (names, _) = class_names(data, target);
    let class = |value: &Value| match value.as_str() {
        Some(name) => names
            .iter()
            .position(|other| other == name)
            .map(|place| place as f64),
        None => number(value),
    };
    strings(&ds["sample_ids"])
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let values = row(&ds["y"]["values"][i]);
            let mask = row(&ds["target_mask"]["values"][i]);
            let cells = values
                .iter()
                .enumerate()
                .filter(|(t, _)| target.is_none_or(|want| want == *t))
                .map(|(t, v)| {
                    if mask.get(t) == Some(&Value::Bool(false)) {
                        None
                    } else {
                        class(v)
                    }
                })
                .collect();
            (id, cells)
        })
        .collect()
}

fn unit_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x["id"].as_str().map(str::to_owned))
        .collect()
}

/// The averaged block of the output node; the other nodes of a composed model have their own.
fn average_block(outcome: &Value) -> Option<&Value> {
    let output = &outcome["outputs"][0]["binding"]["node_id"];
    let mut averages = outcome["oof_averages"]
        .as_array()?
        .iter()
        .filter(|b| b["predictions"]["fold_id"] == "avg");
    let first = averages.clone().next();
    averages
        .find(|b| b["predictions"]["producer_node"] == *output)
        .or(first)
}

fn check_oof(
    outcome: &Value,
    anchor: &Value,
    labels: &Labels,
    part: &Partition,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let Some(block) = average_block(outcome) else {
        push(checks, "oof.present", false, "no averaged OOF block");
        return;
    };
    let predictions = &block["predictions"];
    let ids = unit_list(&predictions["unit_ids"]);
    let covered: BTreeSet<String> = ids.iter().cloned().collect();
    // With one model for each group, no fold may predict some rows: the scenario counts them.
    let scored = part.scored();
    let lost = spec["unpredicted_rows"].as_u64().unwrap_or(0) as usize;
    let covers = covered.is_subset(&scored) && covered.len() + lost == scored.len();
    push(
        checks,
        "oof.covers_training_population",
        covers,
        format!("{} rows", ids.len()),
    );
    let expected = anchor["oof"].as_object().cloned().unwrap_or_default();
    let worst = worst_by_id(&ids, &predictions["values"], &expected);
    push(
        checks,
        "oof.values_by_id",
        worst.is_some_and(|w| w <= atol),
        format!("max abs {worst:?}, atol {atol}"),
    );
    // The labels scored next to the predictions are the declared ones, with their mask.
    let truth = &block["y_true"];
    let aligned = unit_list(&truth["unit_ids"]) == ids
        && !ids.is_empty()
        && ids.iter().enumerate().all(|(i, id)| {
            let got = flat(&truth["values"][i]);
            let seen = truth["validity_masks"][i]
                .as_array()
                .cloned()
                .unwrap_or_default();
            labels.get(id).is_some_and(|want| {
                want.len() == got.len()
                    && want.iter().zip(&got).enumerate().all(|(t, (w, g))| {
                        let observed = seen.get(t).and_then(Value::as_bool).unwrap_or(true);
                        observed == w.is_some() && (w.is_none() || w == g)
                    })
            })
        });
    push(
        checks,
        "oof.declared_labels",
        aligned,
        format!("{} rows", ids.len()),
    );
}

/// Scores recomputed from the averaged OOF predictions and the declared
/// labels. With several responses, a score is the uniform mean of the score of
/// each response over its observed rows.
fn oof_scores(
    outcome: &Value,
    labels: &Labels,
    names: &[String],
    classification: bool,
) -> Option<Vec<(String, f64)>> {
    let width = names.len();
    let mut scores: Vec<(String, f64)> = Vec::new();
    let mut means: Vec<(&'static str, f64)> = Vec::new();
    for (target, name) in names.iter().enumerate() {
        for (index, (metric, value)) in
            target_scores(outcome, labels, target, width, classification)?
                .into_iter()
                .enumerate()
        {
            scores.push((format!("{metric}:{name}"), value));
            if target == 0 {
                means.push((metric, 0.0));
            }
            means[index].1 += value / width as f64;
        }
    }
    scores.extend(
        means
            .into_iter()
            .map(|(metric, value)| (metric.to_owned(), value)),
    );
    (!scores.is_empty()).then_some(scores)
}

fn target_scores(
    outcome: &Value,
    labels: &Labels,
    target: usize,
    width: usize,
    classification: bool,
) -> Option<Vec<(&'static str, f64)>> {
    let predictions = &average_block(outcome)?["predictions"];
    let mut pairs = Vec::new();
    for (id, row) in unit_list(&predictions["unit_ids"])
        .iter()
        .zip(predictions["values"].as_array()?)
    {
        let truth = labels.get(id)?;
        let row = flat(row);
        if truth.len() != width || row.len() != width {
            return None;
        }
        if let Some(t) = truth[target] {
            pairs.push((t, row[target]?));
        }
    }
    let n = pairs.len() as f64;
    if pairs.is_empty() {
        return None;
    }
    if !classification {
        let mse = pairs.iter().map(|(t, p)| (t - p).powi(2)).sum::<f64>() / n;
        let mae = pairs.iter().map(|(t, p)| (t - p).abs()).sum::<f64>() / n;
        return Some(vec![("rmse", mse.sqrt()), ("mse", mse), ("mae", mae)]);
    }
    let count =
        |f: &dyn Fn(f64, f64) -> bool| pairs.iter().filter(|(t, p)| f(*t, *p)).count() as f64;
    let mut classes: Vec<f64> = pairs.iter().map(|(t, _)| *t).collect();
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    let (mut recall, mut f1) = (0.0, 0.0);
    for c in &classes {
        let hit = count(&|t, p| t == *c && p == *c);
        let support = count(&|t, _| t == *c);
        let predicted = count(&|_, p| p == *c);
        recall += hit / support;
        // Weighted by support; a class that is never predicted scores 0.
        f1 += support / n * 2.0 * hit / (support + predicted);
    }
    Some(vec![
        ("accuracy", count(&|t, p| t == p) / n),
        ("balanced_accuracy", recall / classes.len() as f64),
        ("f1", f1),
    ])
}

/// The selected score and the reported OOF metrics must be what the OOF
/// predictions and the declared labels give, computed here from their definitions.
/// One prediction for each unit: the mean over its rows, which have one label.
fn by_unit(outcome: &Value, data: &Value, column: &str) -> Value {
    let units = strings(&data["dataset"][column]);
    let unit_of: BTreeMap<String, String> = strings(&data["dataset"]["sample_ids"])
        .into_iter()
        .zip(units)
        .collect();
    let block = &average_block(outcome).unwrap_or(&Value::Null)["predictions"];
    let mut rows: BTreeMap<&str, (String, Vec<f64>)> = BTreeMap::new();
    for (id, value) in unit_list(&block["unit_ids"])
        .into_iter()
        .zip(numbers(&block["values"]))
    {
        if let (Some(unit), Some(value)) = (unit_of.get(&id), value) {
            rows.entry(unit).or_insert((id, Vec::new())).1.push(value);
        }
    }
    let ids: Vec<Value> = rows
        .values()
        .map(|(id, _)| json!({"level": "sample", "id": id}))
        .collect();
    let means: Vec<[f64; 1]> = rows
        .values()
        .map(|(_, values)| [values.iter().sum::<f64>() / values.len() as f64])
        .collect();
    let predictions = json!({"fold_id": "avg", "producer_node": block["producer_node"], "target_names": block["target_names"], "unit_ids": ids, "values": means});
    json!({"oof_averages": [{"predictions": predictions}]})
}

fn check_scores(outcome: &Value, data: &Value, labels: &Labels, spec: &Value, checks: &mut Checks) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let names =
        strings(&average_block(outcome).unwrap_or(&Value::Null)["predictions"]["target_names"]);
    let units = spec["by"]
        .as_str()
        .map(|column| by_unit(outcome, data, column));
    let Some(scores) = oof_scores(
        units.as_ref().unwrap_or(outcome),
        labels,
        &names,
        spec["kind"] == "classification",
    ) else {
        push(
            checks,
            "scores.computable",
            false,
            "OOF rows do not match the declared labels",
        );
        return;
    };
    let near = |got: Option<f64>, want: f64| got.is_some_and(|g| (g - want).abs() <= atol);
    let variant = &outcome["selected_variant_id"];
    let node = &average_block(outcome).unwrap_or(&Value::Null)["predictions"]["producer_node"];
    let report = outcome["score_set"]["reports"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|r| {
            r["partition"] == "validation"
                && r["fold_id"] == "avg"
                && r["producer_node"] == *node
                && (units.is_none() || r["level"] == "group")
                && (&r["variant_id"] == variant || r["variant_id"].is_null())
        });
    for (name, want) in &scores {
        let got = report.and_then(|r| number(&r["metrics"][name.as_str()]));
        push(
            checks,
            &format!("scores.{name}"),
            near(got, *want),
            format!("{got:?}, recomputed {want}"),
        );
    }
    if let Some(selection) = outcome["execution_bundle"]["selections"]
        .as_object()
        .and_then(|s| s.values().next())
    {
        let want = scores
            .iter()
            .find(|(name, _)| selection["metric_name"] == name.as_str())
            .map(|(_, v)| *v);
        let got = number(&selection["selected_score"]);
        push(
            checks,
            "scores.selected",
            want.is_some_and(|w| near(got, w)),
            format!("{got:?}, recomputed {want:?}"),
        );
    }
}

/// The record that the host read from files has the rows of `data`, bit for bit.
fn check_dataset(read: &Value, data: &Value, checks: &mut Checks) {
    let (read, data) = (&read["dataset"], &data["dataset"]);
    for (name, field) in [
        ("sample_ids", &["sample_ids"][..]),
        ("partitions", &["partitions", "values"]),
    ] {
        let of = |record: &Value| strings(field.iter().fold(record, |value, key| &value[key]));
        push(
            checks,
            &format!("dataset.{name}"),
            !of(read).is_empty() && of(read) == of(data),
            format!("{:?}", of(read)),
        );
    }
    let bits = |array: &Value| -> Vec<Option<u64>> {
        flat(&array["values"])
            .into_iter()
            .map(|v| v.map(f64::to_bits))
            .collect()
    };
    let same = |a: &Value, b: &Value| {
        a["shape"] == b["shape"] && !bits(a).contains(&None) && bits(a) == bits(b)
    };
    push(
        checks,
        "dataset.targets",
        same(&read["y"], &data["y"]),
        short(&read["y"]["values"]),
    );
    let sources = |record: &Value| record["sources"].as_array().cloned().unwrap_or_default();
    let (found, want) = (sources(read), sources(data));
    let ok = found.len() == want.len()
        && found
            .iter()
            .zip(&want)
            .all(|(a, b)| same(&a["array"], &b["array"]));
    push(
        checks,
        "dataset.sources",
        ok,
        format!("{} sources", found.len()),
    );
}

/// Class values of the observed training labels, in increasing order.
fn vocabulary(labels: &Labels, part: &Partition) -> Vec<f64> {
    let mut classes: Vec<f64> = part
        .train
        .iter()
        .filter_map(|id| *labels.get(id)?.first()?)
        .collect();
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    classes
}

/// Class probabilities of a prediction block: the training classes in order, one
/// simplex row per predicted sample, the largest class as its label, and the values.
fn check_probabilities(
    block: &Value,
    emitted: &BTreeMap<String, Option<f64>>,
    expected: &Value,
    classes: &[f64],
    atol: f64,
    prefix: &str,
    checks: &mut Checks,
) {
    let named: Vec<f64> = flat(&block["class_labels"]).into_iter().flatten().collect();
    push(
        checks,
        &format!("{prefix}.class_labels"),
        !named.is_empty() && named == classes,
        format!("{named:?}"),
    );
    let ids = strings(&block["sample_ids"]);
    let rows = block["values"].as_array().cloned().unwrap_or_default();
    let (mut simplex, mut argmax) = (
        !rows.is_empty() && rows.len() == ids.len(),
        rows.len() == emitted.len(),
    );
    for (id, row) in ids.iter().zip(&rows) {
        let row: Vec<f64> = flat(row).into_iter().flatten().collect();
        simplex &= row.len() == named.len()
            && row.iter().all(|p| (0.0..=1.0).contains(p))
            && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-12;
        let best = row
            .iter()
            .enumerate()
            .fold(0, |b, (i, p)| if *p > row[b] { i } else { b });
        argmax &= emitted.get(id).copied().flatten() == named.get(best).copied();
    }
    push(
        checks,
        &format!("{prefix}.simplex"),
        simplex,
        format!("{} rows", rows.len()),
    );
    push(
        checks,
        &format!("{prefix}.argmax_is_label"),
        argmax,
        format!("{} rows", rows.len()),
    );
    let worst = worst_by_id(
        &ids,
        &block["values"],
        &expected.as_object().cloned().unwrap_or_default(),
    );
    push(
        checks,
        &format!("{prefix}.values_by_id"),
        worst.is_some_and(|w| w <= atol),
        format!("max abs {worst:?}, atol {atol}"),
    );
}

/// Rows each model fit really used: the fold's training rows, minus the rows
/// its sample filters removed (`anchor.excluded`, one list per filter in step
/// order), plus the generated rows (`appended` per fit row, or the copies of each
/// original in `anchor.generated`, one map per step). Also the number of rows whose
/// label is observed.
fn check_fit_rows(
    outcome: &Value,
    anchor: &Value,
    labels: &Labels,
    part: &Partition,
    spec: &Value,
    checks: &mut Checks,
) {
    let appended = spec["appended"].as_u64().unwrap_or(0) as usize;
    let holdout = spec["refit"] == "fold_train";
    let folds = outcome["effective_plan"]["fold_set"]["folds"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mut models = 0;
    for entry in outcome["lineage"].as_array().into_iter().flatten() {
        let fold = &entry["fold_id"];
        let refit = entry["phase"] == "REFIT";
        if !refit && entry["phase"] != "FIT_CV" {
            continue;
        }
        // The scope is named by its held-out rows, so owner fold names do not matter.
        let held: BTreeSet<String> = if refit {
            if holdout {
                part.scored()
            } else {
                BTreeSet::new()
            }
        } else {
            folds
                .iter()
                .find(|f| &f["fold_id"] == fold)
                .map(|f| strings(&f["validation_sample_ids"]).into_iter().collect())
                .unwrap_or_default()
        };
        let label = if refit {
            "refit".to_owned()
        } else {
            held.iter().next().cloned().unwrap_or_default()
        };
        let mut fit_rows: BTreeSet<String> = part.train.difference(&held).cloned().collect();
        let removals: Vec<BTreeSet<String>> = anchor["excluded"][&label]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| strings(r).into_iter().collect())
            .collect();
        let node = entry["node_id"].as_str().unwrap_or("");
        let observation = &entry["fit_observation"];
        if observation["kind"] == "sample_filter" {
            let got: BTreeSet<String> = strings(&observation["removed_sample_ids"])
                .into_iter()
                .collect();
            let filters: BTreeSet<&str> = outcome["lineage"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|e| e["fit_observation"]["kind"] == "sample_filter")
                .filter_map(|e| e["node_id"].as_str())
                .collect();
            let want = filters
                .iter()
                .position(|n| *n == node)
                .and_then(|i| removals.get(i));
            push(
                checks,
                &format!("fit_rows.removed[{label}][{node}]"),
                want == Some(&got),
                format!("{got:?}, expected {want:?}"),
            );
        }
        for removed in &removals {
            fit_rows = fit_rows.difference(removed).cloned().collect();
        }
        let generated: Vec<BTreeMap<String, u64>> = if spec["generated"] == "anchor" {
            serde_json::from_value(anchor["generated"][&label].clone()).unwrap_or_default()
        } else {
            vec![fit_rows
                .iter()
                .map(|id| (id.clone(), appended as u64))
                .collect()]
        };
        if observation["kind"] == "sample_augmentation" && spec["generated"] == "anchor" {
            let steps: BTreeSet<&str> = outcome["lineage"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|e| e["fit_observation"]["kind"] == "sample_augmentation")
                .filter_map(|e| e["node_id"].as_str())
                .collect();
            let want = steps
                .iter()
                .position(|n| *n == node)
                .and_then(|i| generated.get(i));
            // Without `origins`, the step gives one copy of each original, in their order.
            let mut got: BTreeMap<String, u64> = BTreeMap::new();
            if observation.get("origins").is_some() {
                strings(&observation["origins"])
                    .into_iter()
                    .for_each(|id| *got.entry(id).or_default() += 1);
            } else {
                got.extend(fit_rows.iter().map(|id| (id.clone(), 1)));
            }
            let count = observation["generated_count"].as_u64() == Some(got.values().sum());
            push(
                checks,
                &format!("fit_rows.generated[{label}][{node}]"),
                want == Some(&got) && count,
                format!(
                    "{} {got:?}, expected {want:?}",
                    observation["generated_count"]
                ),
            );
        } else if observation["kind"] == "sample_augmentation" {
            let want = appended * fit_rows.len();
            push(
                checks,
                &format!("fit_rows.generated[{label}][{node}]"),
                observation["generated_count"].as_u64() == Some(want as u64),
                format!("{}, expected {want}", observation["generated_count"]),
            );
        }
        if entry["metrics"].get("native_fit_rows").is_some() {
            models += 1;
            let observed = |id: &String| {
                labels
                    .get(id)
                    .is_some_and(|row| row.iter().all(Option::is_some))
            };
            let copies: Vec<(&String, &u64)> = generated.iter().flatten().collect();
            let want = [
                fit_rows.len() as u64 + copies.iter().map(|(_, n)| *n).sum::<u64>(),
                fit_rows.iter().filter(|id| observed(id)).count() as u64
                    + copies
                        .iter()
                        .filter(|(id, _)| observed(id))
                        .map(|(_, n)| *n)
                        .sum::<u64>(),
            ];
            let got = ["native_fit_rows", "native_observed_target_rows"]
                .map(|k| number(&entry["metrics"][k]));
            push(
                checks,
                &format!("fit_rows.model[{label}]"),
                got == want.map(|w| Some(w as f64)),
                format!("{got:?}, expected {want:?}"),
            );
        }
    }
    let candidates = outcome["effective_plan"]["variants"]
        .as_array()
        .map_or(1, Vec::len)
        .max(1);
    push(
        checks,
        "fit_rows.every_fit_recorded",
        models >= part.folds.len() + 1,
        format!("{models} model fits, {candidates} candidates"),
    );
}

fn check_replay(
    replay: &Value,
    anchor: &Value,
    classes: &[f64],
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    push(
        checks,
        "replay.phase_predict",
        replay["phase"]
            .as_str()
            .is_some_and(|p| p.eq_ignore_ascii_case("predict")),
        format!("{}", replay["phase"]),
    );
    let block = &replay["outputs"][0]["predictions"][0];
    let ids = strings(&block["sample_ids"]);
    let want_ids = strings(&anchor["replay"]["sample_ids"]);
    push(
        checks,
        "replay.ordered_ids",
        ids == want_ids,
        format!("{ids:?}"),
    );
    let diff = max_abs(&flat(&block["values"]), &flat(&anchor["replay"]["values"]));
    push(
        checks,
        "replay.values",
        diff.is_some_and(|d| d <= atol),
        format!("max abs {diff:?}, atol {atol}"),
    );
    if let Some(atol) = spec["probabilities"].as_f64() {
        let emitted = ids.into_iter().zip(numbers(&block["values"])).collect();
        check_probabilities(
            &replay["classification_probabilities"][0],
            &emitted,
            &anchor["replay"]["probabilities"],
            classes,
            atol,
            "replay.probabilities",
            checks,
        );
    }
}

/// Worst absolute difference of values keyed by sample ID; None if an ID or value is
/// missing or repeated, or if there is nothing to compare.
/// Every workspace of the scenario, whichever language wrote it: one finished run with its
/// dates, the scores and the predictions of the run of this host, and the recipe as it was given.
fn check_workspaces(
    outcome: &Value,
    read: &Value,
    host: &str,
    recipe: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let own = &read[host];
    push(
        checks,
        "workspace.own",
        own.is_object(),
        format!(
            "workspaces of {:?}",
            read.as_object().map(|all| all.keys().collect::<Vec<_>>())
        ),
    );
    for (writer, found) in read.as_object().into_iter().flatten() {
        let catalog = &found["catalog"];
        let runs = catalog["runs"].as_array().map_or(0, Vec::len);
        push(
            checks,
            &format!("workspace.{writer}.runs"),
            runs == 1 && catalog.get("failed_runs").is_none(),
            format!("{runs} finished runs"),
        );
        let run = &found["results"]["manifest"]["run"];
        let dates =
            [&run["started_at"], &run["completed_at"]].map(|date| date.as_str().unwrap_or(""));
        push(
            checks,
            &format!("workspace.{writer}.dates"),
            !dates[0].is_empty() && dates[0] <= dates[1],
            format!("{dates:?}"),
        );
        let mut same = |name: &str, wanted: &Value, value: &Value| {
            let mut diffs = Vec::new();
            equal(wanted, value, atol, "", &mut diffs);
            diffs.truncate(4);
            push(
                checks,
                &format!("workspace.{writer}.{name}"),
                diffs.is_empty() && !value.is_null(),
                format!("{diffs:?}"),
            );
        };
        same(
            "scores",
            &outcome["score_set"]["reports"],
            &found["results"]["score_set"]["reports"],
        );
        same(
            "predictions",
            &own["results"]["predictions"],
            &found["results"]["predictions"],
        );
        same("recipe", recipe, &found["recipe"]["pipeline"]);
    }
}

fn worst_by_id(ids: &[String], values: &Value, expected: &Map<String, Value>) -> Option<f64> {
    let unique: BTreeSet<&String> = ids.iter().collect();
    let values = values.as_array()?;
    if ids.is_empty() || ids.len() != values.len() || unique.len() != ids.len() {
        return None;
    }
    let mut worst = 0.0_f64;
    for (id, value) in ids.iter().zip(values) {
        worst = worst.max(max_abs(&flat(value), &flat(expected.get(id)?))?);
    }
    Some(worst)
}

/// Refit outputs on the training population (`partition: final`), by sample ID.
fn check_final(
    outcome: &Value,
    anchor: &Value,
    part: &Partition,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let blocks: Vec<&Value> = outcome["outputs"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|o| o["predictions"].as_array().into_iter().flatten())
        .collect();
    // The refit predicts its training rows, the declared Test rows, or both.
    let rows = |block: &Value| match block["partition"].as_str() {
        Some("final") => Some(&part.train),
        Some("test") => Some(&part.excluded),
        _ => None,
    };
    let kinds: BTreeSet<&str> = blocks
        .iter()
        .filter_map(|b| b["partition"].as_str())
        .collect();
    push(
        checks,
        "final.one_block_per_partition",
        !blocks.is_empty() && kinds.len() == blocks.len(),
        format!("{kinds:?}"),
    );
    let want = anchor["final"].as_object().cloned().unwrap_or_default();
    for block in blocks {
        let ids = strings(&block["sample_ids"]);
        let covered: BTreeSet<String> = ids.iter().cloned().collect();
        push(
            checks,
            "final.covers_its_partition",
            rows(block).is_some_and(|rows| !rows.is_empty() && covered == *rows),
            format!("{} {} rows", block["partition"], ids.len()),
        );
        let worst = worst_by_id(&ids, &block["values"], &want);
        push(
            checks,
            "final.values_by_id",
            worst.is_some_and(|w| w <= atol),
            format!("max abs {worst:?}, atol {atol}"),
        );
    }
}

/// Retraining a loaded model on data that differs from the training data only in
/// excluded (non-train) rows must reproduce the training evidence exactly.
fn check_retrain(
    fit: &Value,
    retrain: &Value,
    data: &Value,
    retrain_data: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let rows = |record: &Value| -> BTreeMap<String, (Value, Value)> {
        let ds = &record["dataset"];
        let ids = strings(&ds["sample_ids"]);
        let roles = strings(&ds["partitions"]["values"]);
        ids.iter()
            .enumerate()
            .filter(|(i, _)| roles.get(*i).map(String::as_str) == Some("train"))
            .map(|(i, id)| {
                (
                    id.clone(),
                    (
                        ds["sources"][0]["array"]["values"][i].clone(),
                        ds["y"]["values"][i].clone(),
                    ),
                )
            })
            .collect()
    };
    let differs = data != retrain_data;
    push(
        checks,
        "retrain.only_excluded_rows_differ",
        differs
            && rows(data) == rows(retrain_data)
            && partition(data).excluded == partition(retrain_data).excluded,
        "training rows identical, excluded rows changed",
    );
    // The run must have read the new data: a copy of the first fit is not a retrain.
    let content = |run: &Value| -> Vec<Value> {
        run["data_identities"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|d| d["data_content_fingerprint"].clone())
            .collect()
    };
    let (before, after) = (training_outcome(fit), training_outcome(retrain));
    let (old, new) = (content(before), content(after));
    push(
        checks,
        "retrain.reads_new_data",
        !new.is_empty() && old != new,
        format!("{} data identities", new.len()),
    );
    push(
        checks,
        "retrain.refit_completed",
        after["refit"]["status"] == "completed",
        format!("{}", after["refit"]["status"]),
    );
    for field in spec["invariant"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        let mut diffs = Vec::new();
        // Predictions of the excluded rows, and the identity of those rows, follow the new values.
        let evidence = |run: &Value| {
            let mut value = run[field].clone();
            if field == "outputs" {
                for output in value.as_array_mut().into_iter().flatten() {
                    output["refit_test_cohort"] = Value::Null;
                    if let Some(blocks) = output["predictions"].as_array_mut() {
                        blocks.retain(|b| b["partition"] != "test");
                    }
                }
            }
            value
        };
        equal(&evidence(before), &evidence(after), atol, field, &mut diffs);
        let present = !before[field].is_null();
        diffs.truncate(4);
        push(
            checks,
            &format!("retrain.invariant.{field}"),
            present && diffs.is_empty(),
            format!("{diffs:?}"),
        );
    }
}

/// First row of a per-target list. Host decoders may unbox a single-target
/// list to its only object (R `auto_unbox`, Octave `jsondecode`), as `number`
/// already accepts for singleton numbers.
fn first(value: &Value) -> &Value {
    match value {
        Value::Array(items) if items.len() == 1 => &items[0],
        other => other,
    }
}

/// Split conformal: quantile ranks and radii, bands and metrics derived from
/// the calibration labels and the anchored base-model points. The calibration
/// residuals are known by construction (labels = points + chosen errors), so
/// the expectation does not pass through the conformal implementation.
/// The rows come in the order of the query.
fn check_conformal(
    fit: &Value,
    anchor: &Value,
    scenario: &Value,
    scenario_path: &Path,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let calibration = relative(scenario_path, &scenario["calibration"])
        .map(|p| read_json(&p))
        .unwrap_or(Value::Null);
    let query = relative(scenario_path, &scenario["query"])
        .map(|p| read_json(&p))
        .unwrap_or(Value::Null);
    let cal_ids = strings(&calibration["dataset"]["sample_ids"]);
    let cal_y = numbers(&calibration["dataset"]["y"]["values"]);
    let cal_points = anchor["calibration_points"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let mut residuals: Vec<f64> = cal_ids
        .iter()
        .zip(&cal_y)
        .filter_map(|(id, y)| Some((y.as_ref()? - number(cal_points.get(id)?)?).abs()))
        .collect();
    residuals.sort_by(f64::total_cmp);
    let n = residuals.len();
    push(
        checks,
        "conformal.calibration_rows",
        n == cal_ids.len() && n > 0,
        format!("{n} residuals"),
    );
    let coverages = numbers(&scenario["recipe"]["coverages"]);
    // Finite-sample rank ceil((n + 1) c); a band exists only when rank <= n.
    let radius = |c: f64| -> (u64, Option<f64>) {
        let rank = ((n as f64 + 1.0) * c - 1e-9).ceil() as u64;
        (
            rank,
            (rank as usize <= n).then(|| residuals[rank as usize - 1]),
        )
    };
    let receipt = &fit["calibration"];
    let quantiles = &receipt["calibrators"][0]["[]"]["radii"];
    push(
        checks,
        "conformal.calibration_ids",
        strings(&receipt["sample_ids"]) == cal_ids,
        format!("{n} samples"),
    );
    let (ids, truth) = (strings(&query["sample_ids"]), numbers(&query["y"]));
    let prediction = &fit["prediction"];
    let points: Vec<Option<f64>> = ids
        .iter()
        .map(|id| anchor["points"].get(id).and_then(number))
        .collect();
    push(
        checks,
        "conformal.prediction_ids",
        strings(&prediction["sample_ids"]) == ids,
        format!("{} rows", ids.len()),
    );
    let diff = max_abs(&numbers(&prediction["predictions"]), &points);
    push(
        checks,
        "conformal.points",
        diff.is_some_and(|d| d <= atol),
        format!("max abs {diff:?}, atol {atol}"),
    );
    let intervals = prediction["results"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let metrics = fit["metrics"]["results"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for (index, c) in coverages.iter().enumerate() {
        let Some(c) = *c else { continue };
        let (rank, band) = radius(c);
        let q = quantiles.get(index).unwrap_or(&Value::Null);
        let bound = q;
        let quantile_ok = number(&receipt["options"]["coverages"][index]) == Some(c)
            && match band {
                Some(r) => {
                    bound["status"] == "finite"
                        && number(&bound["value"]).is_some_and(|v| (v - r).abs() <= atol)
                }
                None => bound["status"] == "unbounded",
            };
        push(
            checks,
            &format!("conformal.quantile[{c}]"),
            quantile_ok,
            format!("rank {rank}, radius {band:?}: {}", short(q)),
        );
        let interval = intervals.get(index).unwrap_or(&Value::Null);
        let cells: Vec<&Value> = interval["cells"]
            .as_array()
            .into_iter()
            .flatten()
            .map(first)
            .collect();
        let mut worst: Option<f64> = Some(0.0);
        let mut statuses = cells.len() == points.len() && number(&interval["coverage"]) == Some(c);
        for (cell, point) in cells.iter().zip(&points) {
            match (band, point) {
                (Some(r), Some(p)) => {
                    statuses &= cell["status"] == "finite";
                    worst = match (worst, number(&cell["lower"]), number(&cell["upper"])) {
                        (Some(w), Some(lo), Some(hi)) => {
                            Some(w.max((lo - (p - r)).abs()).max((hi - (p + r)).abs()))
                        }
                        _ => None,
                    };
                }
                (None, _) => statuses &= **cell == json!({"status": "unbounded"}),
                _ => worst = None,
            }
        }
        push(
            checks,
            &format!("conformal.band[{c}]"),
            statuses && worst.is_some_and(|w| w <= atol),
            format!("{} cells, max abs {worst:?}", cells.len()),
        );
        if spec["metrics"] == true {
            let Some(r) = band else { continue };
            let errors: Vec<Option<f64>> = truth
                .iter()
                .zip(&points)
                .map(|(t, p)| Some((t.as_ref()? - p.as_ref()?).abs()))
                .collect();
            let errors: Vec<f64> = errors
                .into_iter()
                .collect::<Option<_>>()
                .unwrap_or_default();
            let count = errors.len() as f64;
            let covered = errors.iter().filter(|e| **e <= r).count() as f64 / count;
            let penalty = errors.iter().map(|e| (e - r).max(0.0)).sum::<f64>() / count;
            let want = [
                covered,
                covered - c,
                2.0 * r,
                2.0 * r,
                2.0 * r + 2.0 * penalty / (1.0 - c),
            ];
            let entry = metrics.get(index).unwrap_or(&Value::Null);
            let row = &entry["row_metrics"];
            let got: Vec<Option<f64>> = [
                "observed_coverage",
                "coverage_gap",
                "mean_width",
                "median_width",
                "mean_interval_score",
            ]
            .iter()
            .map(|k| number(&row[*k]))
            .collect();
            let diff = max_abs(&got, &want.map(Some));
            push(
                checks,
                &format!("conformal.metrics[{c}]"),
                number(&entry["coverage"]) == Some(c) && diff.is_some_and(|d| d <= atol),
                format!("max abs {diff:?}, atol {atol}"),
            );
        }
    }
    if let Some(want) = spec["reversed_truth_refusal"].as_str() {
        let message = fit["reversed_truth_refusal"].as_str().unwrap_or("");
        push(
            checks,
            "conformal.reversed_truth_refused",
            message.contains(want),
            message.chars().take(160).collect::<String>(),
        );
    }
}

/// Calibration from the predictions of any model. Everything follows from the rows of
/// the data file: one score for each unit, the rank of each group, then the cells or the
/// class sets of the new rows and the share of new units that are covered.
fn check_conformal_rows(
    observation: &Value,
    recipe: &Value,
    data: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    if let Some(want) = spec.get("metrics") {
        let found = &observation["replay"];
        push(
            checks,
            "conformal_rows.metrics",
            close(found, want, 0.0),
            format!("expected {want}, got {found}"),
        );
        return;
    }
    let classes = strings(&recipe["classes"]);
    let policies = strings(&recipe["group_by"]);
    let units = |rows: &Value| {
        strings(if recipe["unit"].is_string() {
            &rows["unit_ids"]
        } else {
            &rows["sample_ids"]
        })
    };
    let groups = |rows: &Value| -> Vec<String> {
        let columns: Vec<Vec<String>> = policies
            .iter()
            .map(|name| strings(&rows["groups"][name]))
            .collect();
        (0..units(rows).len())
            .map(|row| {
                json!(columns
                    .iter()
                    .map(|column| &column[row])
                    .collect::<Vec<_>>())
                .to_string()
            })
            .collect()
    };
    let matrix = |value: &Value| -> Vec<Vec<f64>> {
        value
            .as_array()
            .into_iter()
            .flatten()
            .map(|row| flat(row).into_iter().flatten().collect())
            .collect()
    };
    let above =
        |row: &[f64], class: usize| row.iter().filter(|p| **p > row[class]).sum::<f64>().abs();
    let observed = |rows: &Value| -> Vec<usize> {
        rows["truth"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| {
                classes
                    .iter()
                    .position(|c| t[0] == c.as_str())
                    .unwrap_or(usize::MAX)
            })
            .collect()
    };
    let (calibration, query) = (&data["calibration"], &data["query"]);
    let (points, new) = (
        matrix(&calibration["predictions"]),
        matrix(&query["predictions"]),
    );
    let width = points.first().map_or(0, Vec::len);
    let parts: Vec<Vec<usize>> =
        if recipe["multi_target_policy"] == "joint_max" || !classes.is_empty() {
            vec![(0..width).collect()]
        } else {
            (0..width).map(|c| vec![c]).collect()
        };
    // Error of each row: the largest over the targets, or the mass above the observed class.
    let errors = |rows: &Value, points: &[Vec<f64>], part: &[usize]| -> Vec<f64> {
        if !classes.is_empty() {
            return points
                .iter()
                .zip(observed(rows))
                .map(|(row, class)| above(row, class))
                .collect();
        }
        points
            .iter()
            .zip(matrix(&rows["truth"]))
            .map(|(p, t)| {
                part.iter()
                    .map(|c| (p[*c] - t[*c]).abs())
                    .fold(0.0, f64::max)
            })
            .collect()
    };
    let coverages: Vec<f64> = numbers(&recipe["coverages"])
        .into_iter()
        .flatten()
        .collect();
    let results = observation["replay"]["results"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    push(
        checks,
        "conformal_rows.results",
        results.len() == parts.len() * coverages.len() && !new.is_empty(),
        format!("{} results", results.len()),
    );
    for (index, result) in results.iter().enumerate() {
        let (Some(part), c) = (
            parts.get(index / coverages.len()),
            coverages[index % coverages.len()],
        ) else {
            continue;
        };
        let mut scores: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for ((group, unit), error) in groups(calibration)
            .into_iter()
            .zip(units(calibration))
            .zip(errors(calibration, &points, part))
        {
            let largest = scores.entry(group).or_default().entry(unit).or_insert(0.0);
            *largest = largest.max(error);
        }
        let radius = |group: &String| -> f64 {
            let mut own: Vec<f64> = scores
                .get(group)
                .map(|s| s.values().copied().collect())
                .unwrap_or_default();
            own.sort_by(f64::total_cmp);
            let rank = ((own.len() as f64 + 1.0) * c - 1e-9).ceil() as usize;
            own.get(rank - 1).copied().unwrap_or(f64::INFINITY)
        };
        let radii: Vec<f64> = groups(query).iter().map(radius).collect();
        let name = if parts.len() > 1 {
            format!("{c}, target {}", part[0])
        } else {
            c.to_string()
        };
        let (key, want) = if classes.is_empty() {
            let cell = |p: f64, r: f64| {
                if r.is_finite() {
                    json!({"status": "finite", "lower": p - r, "upper": p + r})
                } else {
                    json!({"status": "unbounded"})
                }
            };
            (
                "cells",
                json!(new
                    .iter()
                    .zip(&radii)
                    .map(|(row, r)| part.iter().map(|c| cell(row[*c], *r)).collect::<Vec<_>>())
                    .collect::<Vec<_>>()),
            )
        } else {
            (
                "sets",
                json!(new
                    .iter()
                    .zip(&radii)
                    .map(|(row, r)| (0..width)
                        .map(|class| above(row, class) <= *r)
                        .collect::<Vec<_>>())
                    .collect::<Vec<_>>()),
            )
        };
        let mut differences = Vec::new();
        equal(&result[key], &want, 0.0, key, &mut differences);
        push(
            checks,
            &format!("conformal_rows.{key}[{name}]"),
            differences.is_empty() && number(&result["coverage"]) == Some(c),
            format!("radii {radii:?} {differences:?}"),
        );
        // A unit with rows in two groups counts once in each.
        let mut covered: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();
        for (((group, unit), error), r) in groups(query)
            .into_iter()
            .zip(units(query))
            .zip(errors(query, &new, part))
            .zip(&radii)
        {
            *covered
                .entry(group)
                .or_default()
                .entry(unit)
                .or_insert(true) &= error <= *r;
        }
        let share = |parts: &[&BTreeMap<String, bool>]| {
            let (kept, count) = parts.iter().fold((0, 0), |sum, part| {
                (
                    sum.0 + part.values().filter(|c| **c).count(),
                    sum.1 + part.len(),
                )
            });
            json!({"n_covered_units": kept, "n_units": count, "unit_coverage": kept as f64 / count as f64})
        };
        let all = share(&covered.values().collect::<Vec<_>>());
        let ok = all
            .as_object()
            .into_iter()
            .flatten()
            .all(|(key, value)| close(&result[key], value, 0.0));
        push(
            checks,
            &format!("conformal_rows.unit_coverage[{name}]"),
            ok,
            format!("want {all}"),
        );
        if !policies.is_empty() {
            let want: BTreeMap<&String, Value> = covered
                .iter()
                .map(|(group, units)| (group, share(&[units])))
                .collect();
            push(
                checks,
                &format!("conformal_rows.group_coverage[{name}]"),
                close(&result["groups"], &json!(want), 0.0),
                format!("want {}", json!(want)),
            );
        }
    }
    let messages = strings(&observation["fit"]["warnings"]);
    let wanted = strings(&spec["warnings"]);
    push(
        checks,
        "conformal_rows.warnings",
        messages.len() == wanted.len()
            && messages
                .iter()
                .zip(&wanted)
                .all(|(m, w)| m.contains(w.as_str())),
        format!("{messages:?}"),
    );
    let status = &spec["guarantee"];
    push(
        checks,
        "conformal_rows.guarantee",
        observation["fit"]["guarantee"] == *status && observation["replay"]["guarantee"] == *status,
        format!("want {status}"),
    );
}

/// Cross-validation on a fold set given by the user, where a row can be
/// validated several times, once or never. A fold fitted on other rows gives
/// other predictions, so the values by fold and sample ID prove the fit scope.
fn check_fold_cv(
    observation: &Value,
    anchor: &Value,
    data: &Value,
    fold_set: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let fit = &observation["fit"];
    let block_ids = |block: &Value| strings(&block["sample_ids"]);
    let expected = |value: &Value| value.as_object().cloned().unwrap_or_default();
    let close = |worst: Option<f64>| {
        (
            worst.is_some_and(|w| w <= atol),
            format!("max abs {worst:?}, atol {atol}"),
        )
    };

    let folds = fit["folds"].as_array().cloned().unwrap_or_default();
    let declared = fold_set["folds"].as_array().cloned().unwrap_or_default();
    let names = |list: &[Value]| -> Vec<String> {
        list.iter()
            .filter_map(|f| f["fold_id"].as_str().map(str::to_owned))
            .collect()
    };
    push(
        checks,
        "folds.declared",
        !declared.is_empty() && names(&folds) == names(&declared),
        format!("{:?}", names(&folds)),
    );
    // The visits of each row, as the host reports them.
    let mut visits: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (got, want) in folds.iter().zip(&declared) {
        let name = want["fold_id"].as_str().unwrap_or("");
        let ids = block_ids(got);
        let rows: BTreeSet<String> = ids.iter().cloned().collect();
        let held: BTreeSet<String> = strings(&want["validation_sample_ids"])
            .into_iter()
            .collect();
        push(
            checks,
            "folds.validation_rows",
            rows == held,
            format!("{name}: {} rows", ids.len()),
        );
        let (ok, detail) = close(worst_by_id(
            &ids,
            &got["values"],
            &expected(&anchor["folds"][name]),
        ));
        push(
            checks,
            "folds.values_by_id",
            ok,
            format!("{name}: {detail}"),
        );
        for (id, value) in ids.into_iter().zip(flat(&got["values"])) {
            visits.entry(id).or_default().extend(value);
        }
    }

    let ids = block_ids(&fit["average"]);
    let values = &fit["average"]["values"];
    let rows: BTreeSet<String> = ids.iter().cloned().collect();
    let visited: BTreeSet<String> = declared
        .iter()
        .flat_map(|f| strings(&f["validation_sample_ids"]))
        .collect();
    push(
        checks,
        "average.validated_rows_only",
        rows == visited,
        format!(
            "{} of {} rows",
            ids.len(),
            strings(&data["sample_ids"]).len()
        ),
    );
    let means: Map<String, Value> = visits
        .iter()
        .map(|(id, list)| {
            (
                id.clone(),
                json!(list.iter().sum::<f64>() / list.len() as f64),
            )
        })
        .collect();
    let (ok, detail) = close(worst_by_id(&ids, values, &means));
    push(checks, "average.mean_of_visits", ok, detail);
    let (ok, detail) = close(worst_by_id(&ids, values, &expected(&anchor["average"])));
    push(checks, "average.values_by_id", ok, detail);

    // RMSE of the averaged rows: each row counts once, whatever its visits.
    let labels: BTreeMap<String, Option<f64>> = strings(&data["sample_ids"])
        .into_iter()
        .zip(numbers(&data["y"]))
        .collect();
    let errors: Option<Vec<f64>> = ids
        .iter()
        .zip(flat(values))
        .map(|(id, value)| Some((value? - (*labels.get(id)?)?).powi(2)))
        .collect();
    let rmse = errors
        .filter(|e| !e.is_empty())
        .map(|e| (e.iter().sum::<f64>() / e.len() as f64).sqrt());
    let got = number(&fit["rmse"]);
    let worst = got
        .zip(rmse)
        .map(|(a, b)| (a - b).abs())
        .zip(got.zip(number(&anchor["rmse"])).map(|(a, b)| (a - b).abs()));
    let (ok, detail) = close(worst.map(|(a, b)| a.max(b)));
    push(checks, "score.rmse_of_averages", ok, detail);

    let replay = &observation["replay"];
    let (ok, detail) = close(worst_by_id(
        &block_ids(replay),
        &replay["values"],
        &expected(&anchor["replay"]),
    ));
    push(checks, "replay.refit_on_every_row", ok, detail);
}

/// Every check of one DAG-ML TrainingOutcome against its anchor.
fn check_outcome(
    outcome: &Value,
    recipe: &Value,
    anchor: &Value,
    data: &Value,
    labels: &Labels,
    expect: &Value,
    checks: &mut Checks,
) {
    let scope = &expect["fit_scope"];
    let part = expected_partition(outcome, data, scope, anchor);
    let wanted = |field: &str| expect.get(field).filter(|v| !v.is_null());
    if let Some(spec) = wanted("selection") {
        check_selection(outcome, recipe, anchor, spec, checks);
    }
    if let Some(spec) = wanted("search") {
        check_search(outcome, anchor, spec, checks);
    }
    if let Some(spec) = wanted("fold_searches") {
        check_fold_searches(outcome, anchor, spec, checks);
    }
    if let Some(want) = wanted("warnings") {
        push(
            checks,
            "outcome.warnings",
            &outcome["warnings"] == want,
            format!("{}", outcome["warnings"]),
        );
    }
    if let Some(spec) = wanted("oof") {
        check_oof(outcome, anchor, labels, &part, spec, checks);
    }
    if let Some(spec) = wanted("scores") {
        check_scores(outcome, data, labels, spec, checks);
    }
    if let Some(spec) = wanted("probabilities") {
        let block = average_block(outcome).unwrap_or(&Value::Null);
        let emitted = unit_list(&block["predictions"]["unit_ids"])
            .into_iter()
            .zip(numbers(&block["predictions"]["values"]))
            .collect();
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        check_probabilities(
            &block["classification_probabilities"],
            &emitted,
            &anchor["probabilities"],
            &vocabulary(labels, &part),
            atol,
            "probabilities",
            checks,
        );
    }
    if let Some(spec) = wanted("final") {
        check_final(outcome, anchor, &part, spec, checks);
    }
    // `declared_folds` is the pilot form; a mapping names another fold source or group checks.
    if !scope.is_null() {
        check_fit_scope(outcome, data, &part, scope, checks);
    }
    if let Some(spec) = wanted("fit_rows") {
        check_fit_rows(outcome, anchor, labels, &part, spec, checks);
    }
}

/// Refusal text expected from one host: one substring for every host, or a
/// mapping with a `default` when hosts validate at different boundaries.
fn host_text<'a>(value: &'a Value, host: &str) -> Option<&'a str> {
    value.as_str().or_else(|| {
        value
            .get(host)
            .or_else(|| value.get("default"))
            .and_then(Value::as_str)
    })
}

/// Known gap of one host, declared under `hosts.<host>.pending`. The run must
/// show exactly the declared symptom: a refusal containing `refused`, or
/// failures of the checks named by `failing` (prefixes) and of no other. A gap
/// that closes, or that changes shape, fails the scenario.
fn host_pending(rule: &Value, status: &str, message: &str, checks: &Checks) -> (bool, String) {
    if let Some(want) = rule["refused"].as_str() {
        return (
            status == "refused" && message.contains(want),
            message.chars().take(240).collect(),
        );
    }
    let prefixes = strings(&rule["failing"]);
    let failed: Vec<&str> = checks
        .iter()
        .filter(|c| c["ok"] == false)
        .filter_map(|c| c["check"].as_str())
        .collect();
    let explained = failed
        .iter()
        .all(|name| prefixes.iter().any(|p| name.starts_with(p.as_str())));
    let all_seen = !prefixes.is_empty()
        && prefixes
            .iter()
            .all(|p| failed.iter().any(|name| name.starts_with(p.as_str())));
    (
        status == "ok" && explained && all_seen,
        format!("failed checks {failed:?}"),
    )
}

fn verdict(scenario_path: &Path, observation_path: &Path) -> (Value, bool) {
    let scenario = read_scenario(scenario_path);
    let observation = read_json(observation_path);
    let host = observation["host"].as_str().unwrap_or("");
    let status = observation["status"].as_str().unwrap_or("");
    let message = observation["message"].as_str().unwrap_or("");
    let pending = &scenario["hosts"][host]["pending"];
    let mut checks = Checks::new();
    push(
        &mut checks,
        "observation.scenario",
        observation["scenario"] == scenario["id"],
        format!("{}", observation["scenario"]),
    );
    let outcome = &scenario["expect"]["outcome"];
    let (name, ok) = if !pending.is_null() {
        if status == "ok" {
            check_run(&scenario, scenario_path, &observation, &mut checks);
        }
        let (ok, detail) = host_pending(pending, status, message, &checks);
        // The failures the gap explains are reported in the detail, not as failures.
        checks.retain(|c| c["ok"] == true || !ok);
        push(&mut checks, "host.pending", ok, detail);
        ("pending", ok)
    } else if let Some(gap) = outcome.get("pending") {
        let ok = status == "refused"
            && host_text(&gap["refused"], host).is_some_and(|want| message.contains(want));
        push(
            &mut checks,
            "pending.refusal",
            ok,
            message.chars().take(240).collect::<String>(),
        );
        ("pending", ok)
    } else if let Some(refused) = outcome.get("refused") {
        let ok = status == "refused"
            && host_text(refused, host).is_some_and(|want| message.contains(want));
        push(
            &mut checks,
            "refusal.message",
            ok,
            message.chars().take(240).collect::<String>(),
        );
        ("pass", ok)
    } else if status != "ok" {
        push(
            &mut checks,
            "outcome.run",
            false,
            message.chars().take(400).collect::<String>(),
        );
        ("pass", false)
    } else {
        check_run(&scenario, scenario_path, &observation, &mut checks);
        ("pass", true)
    };
    let ok = ok && checks.iter().all(|c| c["ok"] == true);
    let name = if ok { name } else { "fail" };
    (
        json!({"scenario": scenario["id"], "host": host, "verdict": name, "checks": checks}),
        ok,
    )
}

/// The record of a table against the cells of its file, column by column.
fn check_table(fit: &Value, file: &Path, spec: &Value, checks: &mut Checks) {
    let text = std::fs::read_to_string(file)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
    let mut rows = text.lines().map(|line| line.split(';').collect::<Vec<_>>());
    let header = rows.next().unwrap_or_default();
    let rows: Vec<Vec<&str>> = rows.collect();
    let column = |name: &str| {
        let place = header
            .iter()
            .position(|own| *own == name)
            .unwrap_or_else(|| panic!("the file has no column {name}"));
        rows.iter().map(|row| row[place]).collect::<Vec<_>>()
    };
    let cells = |name: &str| {
        column(name)
            .iter()
            .map(|cell| cell.parse::<f64>().ok())
            .collect::<Vec<_>>()
    };
    let (data, features) = (&fit["dataset"]["dataset"], strings(&spec["features"]));
    let source = &data["sources"][0];
    push(
        checks,
        "dataset.features",
        source["feature_names"] == spec["features"],
        source["feature_names"].to_string(),
    );
    let columns: Vec<_> = features.iter().map(|name| cells(name)).collect();
    let expected: Vec<Option<f64>> = (0..rows.len())
        .flat_map(|row| columns.iter().map(move |column| column[row]))
        .collect();
    push(
        checks,
        "dataset.values",
        flat(&source["array"]["values"]) == expected,
        format!("{} cells", expected.len()),
    );
    let target = cells(spec["target"].as_str().unwrap_or(""));
    push(
        checks,
        "dataset.targets",
        flat(&data["y"]["values"]) == target,
        data["y"]["values"].to_string(),
    );
    let metadata = strings(&spec["metadata"])
        .into_iter()
        .map(|name| (name.clone(), json!(column(&name))));
    push(
        checks,
        "dataset.metadata",
        data["metadata"] == Value::Object(metadata.collect()),
        data["metadata"].to_string(),
    );
    let (found, wanted) = (strings(&fit["warnings"]), strings(&spec["warnings"]));
    let said = found.len() == wanted.len()
        && wanted
            .iter()
            .all(|want| found.iter().any(|one| one.contains(want)));
    push(checks, "dataset.warnings", said, format!("{found:?}"));
}

/// The columns of each step, against those of the scenario.
fn check_columns(fit: &Value, spec: &Value, checks: &mut Checks) {
    let named = |rows: &Value| {
        let one = |row: &Value| {
            [
                "step", "sources", "variants", "branch", "reads", "gives", "refusal",
            ]
            .map(|name| row[name].clone())
        };
        rows.as_array()
            .into_iter()
            .flatten()
            .map(one)
            .collect::<Vec<_>>()
    };
    push(
        checks,
        "columns.steps",
        named(&fit["steps"]) == named(&spec["steps"]),
        fit["steps"].to_string(),
    );
    push(
        checks,
        "columns.refusal",
        fit["refusal"] == spec["refusal"],
        fit["refusal"].to_string(),
    );
}

/// Keep the same tolerances against the definition and between hosts.
fn dataset_differences(expect: &Value, found: &Value, want: &Value, diffs: &mut Vec<String>) {
    let atol = expect["cross_host"]["numeric_atol"].as_f64().unwrap();
    let spectra = expect["spectra"].as_array().unwrap();
    for key in expect["answers"].as_object().unwrap().keys() {
        let tolerance = if spectra.contains(&json!(key)) {
            atol
        } else {
            0.0
        };
        match (found["fit"].get(key), want["fit"].get(key)) {
            (Some(value), Some(expected)) => equal(value, expected, tolerance, key, diffs),
            _ => diffs.push(format!("missing answer {key}")),
        }
    }
    equal(&found["replay"], &want["replay"], atol, "rmse", diffs);
}

/// Judge an executed run.
fn check_run(scenario: &Value, scenario_path: &Path, observation: &Value, checks: &mut Checks) {
    let expect = &scenario["expect"];
    if let Some(batch) = expect.get("batch") {
        // One pipeline on one dataset gives its run alone.
        let fit = &observation["fit"];
        let runs = fit["runs"]
            .as_array()
            .map_or(std::slice::from_ref(fit), Vec::as_slice);
        let facts = |run: &Value| match run.get("results") {
            Some(results) => results["manifest"]["run"]["pipeline"].clone(),
            None => run["config"]["pipeline"]["dsl"]["id"].clone(),
        };
        let names = Value::Array(runs.iter().map(facts).collect());
        push(
            checks,
            "batch.pipelines",
            names == batch["pipelines"],
            names.to_string(),
        );
        let replay = &observation["replay"];
        if let Some(count) = batch.get("models") {
            let keys = replay["keys"].as_array().map_or(&[][..], Vec::as_slice);
            let all = runs
                .iter()
                .all(|run| keys.contains(&run["results"]["manifest"]["run_id"]));
            push(
                checks,
                "batch.models",
                json!(keys.len()) == *count && all,
                format!("{keys:?}"),
            );
            push(
                checks,
                "batch.validation_only",
                replay["test_missing"] == true && close(&replay["cv"], &batch["cv_score"], 1e-12),
                replay["cv"].to_string(),
            );
        }
        if let Some(step) = batch["diagram"].as_str() {
            push(
                checks,
                "batch.diagram",
                replay["diagram"].to_string().contains(step),
                step,
            );
        }
        for (index, run) in runs.iter().enumerate() {
            if let Some(count) = batch.get("trials") {
                let searches = &run["results"]["manifest"]["run"]["searches"];
                let trials = searches[0]["trials"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                let one = searches.as_array().is_some_and(|items| items.len() == 1);
                let scored = trials.iter().all(|trial| trial["score"].is_number());
                push(
                    checks,
                    &format!("batch.{index}.trials"),
                    one && scored && json!(trials.len()) == *count,
                    format!("{} trials", trials.len()),
                );
            }
            if batch["refit"] == false {
                let status = &run["training_outcome"]["refit"]["status"];
                push(
                    checks,
                    &format!("batch.{index}.refit"),
                    status == "skipped",
                    status.to_string(),
                );
            }
            if let Some(want) = batch["refits"].as_array() {
                // The places of the final models among the variants, in the order of their rank.
                let facts = &run["results"]["manifest"]["run"];
                let variants = facts["variants"].as_array().map_or(&[][..], Vec::as_slice);
                let refits = facts["refits"].as_array().into_iter().flatten();
                let found: Vec<_> = refits
                    .map(|id| json!(variants.iter().position(|one| one["variant_id"] == *id)))
                    .collect();
                push(
                    checks,
                    &format!("batch.{index}.refits"),
                    found == *want,
                    format!("{found:?}"),
                );
            }
            if let Some(path) = batch["rows"].as_str() {
                let want = read_json(&scenario_path.parent().unwrap().join(path));
                let atol = batch["atol"].as_f64().unwrap_or(0.0);
                let block = &run["blocks"][0];
                let mut diffs = Vec::new();
                for (name, found) in [("training", block), ("held_out", &block["held_out"])] {
                    equal(
                        &found["sample_ids"],
                        &want[name]["sample_ids"],
                        0.0,
                        name,
                        &mut diffs,
                    );
                    equal(
                        &found["values"],
                        &want[name]["values"],
                        atol,
                        name,
                        &mut diffs,
                    );
                }
                let one = run["blocks"]
                    .as_array()
                    .is_some_and(|blocks| blocks.len() == 1);
                push(
                    checks,
                    &format!("batch.{index}.rows"),
                    one && diffs.is_empty(),
                    diffs.join("; "),
                );
            }
            if batch["charts"] == false {
                push(
                    checks,
                    &format!("batch.{index}.charts"),
                    run["charts"].is_null(),
                    "no chart requested",
                );
            }
        }
        return;
    }
    if let Some(names) = expect.get("prediction_names") {
        let runs = observation["fit"]["runs"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        push(
            checks,
            "batch.count",
            json!(runs.len()) == scenario["recipe"]["datasets"],
            format!("{}", runs.len()),
        );
        for (index, run) in runs.iter().enumerate() {
            let blocks = run["blocks"].as_array().into_iter().flatten();
            let found: Vec<_> = blocks.map(|block| &block["prediction_names"]).collect();
            push(
                checks,
                &format!("batch.{index}.names"),
                !found.is_empty() && found.iter().all(|given| *given == names),
                format!("{found:?}"),
            );
        }
        return;
    }
    if scenario["route"] == "dataset-calls" {
        let want = json!({"fit":expect["answers"], "replay":expect["rmse"]});
        let mut diffs = Vec::new();
        dataset_differences(expect, observation, &want, &mut diffs);
        push(checks, "dataset.calls", diffs.is_empty(), diffs.join(", "));
        return;
    }
    if scenario["route"] == "importance" {
        let mut diffs = Vec::new();
        equal(
            &observation["fit"],
            &expect["profiles"],
            expect["cross_host"]["numeric_atol"].as_f64().unwrap(),
            "profiles",
            &mut diffs,
        );
        push(checks, "importance", diffs.is_empty(), format!("{diffs:?}"));
        return;
    }
    if scenario["route"] == "workspace-rows" {
        let mut diffs = Vec::new();
        equal(
            &observation["fit"],
            &expect["rows"],
            expect["cross_host"]["numeric_atol"].as_f64().unwrap(),
            "rows",
            &mut diffs,
        );
        push(
            checks,
            "workspace.rows",
            diffs.is_empty(),
            format!("{diffs:?}"),
        );
        return;
    }
    if scenario["route"] == "dataset-records" {
        for (name, case) in scenario["recipe"]["cases"].as_object().unwrap() {
            let record = &observation["fit"][name];
            if let Some(scores) = expect.get("scores") {
                let found = &observation["replay"][name];
                push(
                    checks,
                    &format!("dataset.{name}.scores"),
                    close(
                        found,
                        scores,
                        expect["cross_host"]["numeric_atol"].as_f64().unwrap(),
                    ),
                    found.to_string(),
                );
            }
            if case["append"] == true {
                let recipe = &scenario["recipe"];
                let mut expected = recipe["y"].as_array().unwrap().clone();
                let more = &recipe["append"];
                for i in 0..more["x"].as_array().unwrap().len() {
                    expected.push(json!([more["a"][i], more["b"][i]]));
                }
                let targets = &record["dataset"]["y"]["values"];
                push(
                    checks,
                    &format!("dataset.{name}.targets"),
                    close(targets, &json!(expected), 0.0),
                    targets.to_string(),
                );
            }
            if let Some(reason) = case.get("refusal") {
                push(
                    checks,
                    &format!("dataset.{name}.refusal"),
                    record["refusal"] == *reason,
                    record["refusal"].to_string(),
                );
            } else {
                let schema = format!(
                    "nirs4all.dataset.v{}",
                    case["version"].as_u64().unwrap_or(1)
                );
                push(
                    checks,
                    &format!("dataset.{name}"),
                    record["schema"] == schema,
                    record["schema"].to_string(),
                );
            }
        }
        return;
    }
    // The only route whose data is a file of a user.
    if scenario["route"] == "dataset" {
        let file = relative(scenario_path, &scenario["data"]).unwrap_or_default();
        return check_table(&observation["fit"], &file, &expect["dataset"], checks);
    }
    if scenario["route"] == "columns" {
        return check_columns(&observation["fit"], &expect["columns"], checks);
    }
    let input = |value: &Value| {
        relative(scenario_path, value)
            .map(|p| read_json(&p))
            .unwrap_or(Value::Null)
    };
    if scenario["route"] == "workspace-record" {
        push(
            checks,
            "workspace.result",
            observation["fit"] == input(&scenario["data"]),
            observation["fit"].to_string(),
        );
        return;
    }
    // A host with a declared difference has its own expected values.
    let difference = &scenario["hosts"][observation["host"].as_str().unwrap_or("")]["difference"];
    let own = &difference["anchor"];
    let anchor = input(if own.is_null() {
        &expect["anchor"]
    } else {
        own
    });
    // One row for each sample, when the recipe puts the repeated rows of `data` side by side.
    let samples = &scenario["sample_rows"];
    let mut data = input(if samples.is_null() {
        &scenario["data"]
    } else {
        samples
    });
    match scenario["route"].as_str() {
        Some("native") => {
            data["listed_folds"] = input(&scenario["folds"])["folds"].clone();
            let anchor = native_anchor(anchor, &input(&scenario["query"]));
            let outcome = training_outcome(&observation["fit"]);
            if expect["preview"] == true {
                // The preview has the names of the results: `fold0`, `fold1`…
                let mut folds = outcome["effective_plan"]["fold_set"]["folds"].clone();
                for (at, fold) in folds.as_array_mut().into_iter().flatten().enumerate() {
                    fold["fold_id"] = json!(format!("fold{at}"));
                }
                let preview = &observation["replay"]["folds"];
                push(
                    checks,
                    "preview.folds",
                    folds.is_array() && *preview == folds,
                    short(preview),
                );
            }
            check_outcome(
                outcome,
                &scenario["recipe"],
                &anchor,
                &data,
                &labels(&data, None),
                expect,
                checks,
            );
            if expect.get("dataset").is_some() {
                check_dataset(&observation["dataset"], &data, checks);
            }
            if expect.get("replay").is_some() {
                check_replay(
                    &observation["replay"],
                    &anchor,
                    &vocabulary(&labels(&data, None), &partition(&data)),
                    &expect["replay"],
                    checks,
                );
                check_names(outcome, &observation["replay"], &data, None, checks);
            }
            if expect.get("workspace").is_some() {
                let host = observation["host"].as_str().unwrap_or("");
                check_workspaces(
                    outcome,
                    &observation["replay"],
                    host,
                    &scenario["recipe"],
                    &expect["workspace"],
                    checks,
                );
            }
            if expect["retrain"]["same_folds"] == true {
                let mut again = Checks::new();
                check_outcome(
                    training_outcome(&observation["retrain"]),
                    &scenario["recipe"],
                    &anchor,
                    &data,
                    &labels(&data, None),
                    expect,
                    &mut again,
                );
                for mut check in again {
                    check["check"] =
                        json!(format!("retrain.{}", check["check"].as_str().unwrap_or("")));
                    checks.push(check);
                }
            } else if expect.get("retrain").is_some() {
                check_retrain(
                    &observation["fit"],
                    &observation["retrain"],
                    &data,
                    &input(&scenario["retrain_data"]),
                    &expect["retrain"],
                    checks,
                );
            }
        }
        Some("native-robustness") => {
            let fields = anchor
                .as_object()
                .expect("expected report fields by JSON pointer");
            let report = &observation["fit"];
            push(
                checks,
                "robustness.mode",
                !fields.is_empty() && report["mode"] == scenario["recipe"]["mode"],
                short(&report["mode"]),
            );
            for (path, want) in fields {
                let found = report.pointer(path).unwrap_or(&Value::Null);
                push(
                    checks,
                    path,
                    close(found, want, 1e-10),
                    format!("expected {want}, got {found}"),
                );
            }
        }
        Some("conformal-rows") => check_conformal_rows(
            observation,
            &scenario["recipe"],
            &data,
            &expect["conformal_rows"],
            checks,
        ),
        Some("native-conformal") => check_conformal(
            &observation["fit"],
            &anchor,
            scenario,
            scenario_path,
            &expect["conformal"],
            checks,
        ),
        Some("fold-cv") => check_fold_cv(
            observation,
            &anchor,
            &data,
            &input(&scenario["folds"]),
            &expect["repeated_cv"],
            checks,
        ),
        Some("host") => check_fold_cv(
            observation,
            &anchor,
            &data,
            &input(&scenario["folds"]),
            &expect["host_run"],
            checks,
        ),
        other => push(checks, "route", false, format!("unknown route {other:?}")),
    }
}

/// Fields that must be identical for every host of one scenario.
fn projection(scenario: &Value, observation: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    let fields = scenario["expect"]["cross_host"]["fields"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    match scenario["route"].as_str() {
        Some("native") if scenario["expect"].get("batch").is_some() => {
            for (index, run) in observation["fit"]["runs"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                let facts = &run["results"]["manifest"]["run"];
                let trials = facts["searches"][0]["trials"]
                    .as_array()
                    .into_iter()
                    .flatten();
                let scores: Vec<_> = trials
                    .map(|trial| [&trial["params"], &trial["score"]])
                    .collect();
                out.insert(format!("run.{index}"), json!({
                    "dataset": facts["dataset"], "pipeline": facts["pipeline"], "trials": scores,
                    "oof_averages": training_outcome(run)["oof_averages"],
                }));
            }
        }
        Some("native-conformal") => {
            let fit = &observation["fit"];
            out.insert("points".into(), fit["prediction"]["predictions"].clone());
            out.insert("intervals".into(), fit["prediction"]["results"].clone());
            out.insert("metrics".into(), fit["metrics"]["results"].clone());
        }
        // The names of the dataset and of its file in the warnings belong to the host.
        Some("dataset") => {
            let data = &observation["fit"]["dataset"]["dataset"];
            for field in [
                "sources",
                "y",
                "target_names",
                "metadata",
                "sample_ids",
                "partitions",
            ] {
                out.insert(field.into(), data[field].clone());
            }
        }
        Some("dataset-calls")
        | Some("importance")
        | Some("workspace-rows")
        | Some("dataset-records")
        | Some("fold-cv")
        | Some("host")
        | Some("conformal-rows")
        | Some("native-robustness") => {
            out.insert("fit".into(), observation["fit"].clone());
            out.insert("replay".into(), observation["replay"].clone());
        }
        _ => {
            let outcome = training_outcome(&observation["fit"]);
            for field in fields.iter().filter_map(Value::as_str) {
                out.insert(field.into(), outcome[field].clone());
            }
            out.insert("oof_averages".into(), outcome["oof_averages"].clone());
            out.insert(
                "ranked".into(),
                outcome["execution_bundle"]["selections"].clone(),
            );
            out.insert(
                "replay".into(),
                observation["replay"]["outputs"][0]["predictions"].clone(),
            );
        }
    }
    out
}

fn equal(a: &Value, b: &Value, atol: f64, path: &str, diffs: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (
                x.as_f64().unwrap_or(f64::NAN),
                y.as_f64().unwrap_or(f64::NAN),
            );
            if (x - y).abs() > atol {
                diffs.push(format!("{path}: {x} != {y}"));
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                equal(p, q, atol, &format!("{path}[{i}]"), diffs);
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                match (x.get(key), y.get(key)) {
                    (Some(p), Some(q)) => equal(p, q, atol, &format!("{path}.{key}"), diffs),
                    _ => diffs.push(format!("{path}.{key}: present on one host only")),
                }
            }
        }
        _ if a == b => {}
        _ => diffs.push(format!("{path}: {} != {}", short(a), short(b))),
    }
}

fn short(value: &Value) -> String {
    value.to_string().chars().take(80).collect()
}

fn compare(scenario_path: &Path, observations: &[PathBuf]) -> (Value, bool) {
    let scenario = read_scenario(scenario_path);
    let atol = scenario["expect"]["cross_host"]["numeric_atol"]
        .as_f64()
        .unwrap_or(0.0);
    let all: Vec<Value> = observations
        .iter()
        .map(|p| read_json(p))
        .filter(|o| o["status"] != "skipped")
        .collect();
    if scenario["expect"]["outcome"] != "run" {
        // Refusals carry no result to compare; every host must refuse.
        let refused = all.iter().filter(|o| o["status"] == "refused").count();
        let ok = refused == all.len() && refused > 0;
        return (
            json!({"scenario": scenario["id"], "hosts": all.len(), "equivalent": ok, "refused": refused, "pairs": []}),
            ok,
        );
    }
    // A host with a declared gap or difference is judged by `check`, not compared. Every other host must have run.
    let compared = |o: &Value| {
        let host = &scenario["hosts"][o["host"].as_str().unwrap_or("")];
        host["pending"].is_null() && host["difference"].is_null()
    };
    let loaded: Vec<Value> = all.into_iter().filter(compared).collect();
    let mut rows = Vec::new();
    let mut ok =
        observations.len() >= 2 && !loaded.is_empty() && loaded.iter().all(|o| o["status"] == "ok");
    if let Some(first) = loaded.first() {
        let reference = Value::Object(projection(&scenario, first));
        for other in &loaded[1..] {
            let mut diffs = Vec::new();
            let found = Value::Object(projection(&scenario, other));
            if scenario["route"] == "dataset-calls" {
                dataset_differences(&scenario["expect"], &found, &reference, &mut diffs);
            } else {
                equal(&reference, &found, atol, "", &mut diffs);
            }
            ok &= diffs.is_empty();
            diffs.truncate(8);
            rows.push(
                json!({"reference": first["host"], "host": other["host"], "differences": diffs}),
            );
        }
    }
    let result =
        json!({"scenario": scenario["id"], "hosts": loaded.len(), "equivalent": ok, "pairs": rows});
    (result, ok)
}

// Positional hosts use the argument order of the public table. The first argument
// tells each host whether to pass the current dataset or call a package function.
fn dataset_calls(recipe: &mut Value) {
    let api: Value = serde_yaml::from_str(include_str!("../../api.yaml")).unwrap();
    for step in recipe["steps"].as_array_mut().unwrap() {
        let name = step["call"].as_str().unwrap();
        let function = &api["functions"][name];
        let signature = strings(&function["arguments"]);
        let mut names = signature
            .iter()
            .map(|arg| arg.split_once(':').unwrap().0)
            .peekable();
        let first = *names.peek().unwrap();
        if matches!(first, "data" | "datasets") {
            names.next();
        }
        let given = step["args"].as_object().unwrap();
        assert!(
            names.take(given.len()).eq(given.keys()),
            "arguments of {name}"
        );
        step["first"] = json!(first);
        step["result"] = function["result"].clone();
    }
}

fn plan(scenario_path: &Path) -> Value {
    let mut scenario = read_scenario(scenario_path);
    if scenario["route"] == "dataset-calls" {
        dataset_calls(&mut scenario["recipe"]);
    }
    let absolute =
        |key: &str| relative(scenario_path, &scenario[key]).map(|p| p.display().to_string());
    json!({
        "id": scenario["id"],
        "route": scenario["route"],
        "operations": scenario["operations"],
        "recipe": scenario["recipe"],
        "data": absolute("data"),
        // A dataset configuration whose files the host reads in place of `data`.
        "dataset_files": absolute("dataset_files"),
        "query": absolute("query"),
        // Optional inputs: operands, retraining data and an unchanged recipe file
        // (JSON or YAML) passed by path.
        "operands": absolute("operands"),
        // A DAG-ML FoldSet given by the user.
        "folds": absolute("folds"),
        "retrain_data": absolute("retrain_data"),
        "recipe_file": absolute("recipe_file"),
        // Conformal: calibration cohort. The query as an IO record, for hosts whose
        // calibrated prediction takes a record.
        "calibration": absolute("calibration"),
        "query_record": absolute("query_record"),
        "hosts": scenario.get("hosts").cloned().unwrap_or(json!({"default": "run"})),
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let (output, ok) = match args.get(1).map(String::as_str) {
        Some("plan") if args.len() == 3 => (plan(Path::new(&args[2])), true),
        Some("check") if args.len() == 4 => verdict(Path::new(&args[2]), Path::new(&args[3])),
        Some("compare") if args.len() >= 4 => compare(
            Path::new(&args[2]),
            &args[3..].iter().map(PathBuf::from).collect::<Vec<_>>(),
        ),
        _ => {
            eprintln!("usage: n4t-verify plan <scenario> | check <scenario> <observation> | compare <scenario> <observation>...");
            return ExitCode::from(2);
        }
    };
    println!(
        "{}",
        serde_json::to_string(&output).expect("serializable verdict")
    );
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
