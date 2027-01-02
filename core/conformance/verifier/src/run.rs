//! The checks of a run against its data and its anchor.

use crate::data::{by_id, class_names, class_number, unit_ids, vocabulary, Ids, Labels, Partition};
use crate::metrics;
use crate::results::{class_columns, lines, Line, Results};
use crate::table::Table;
use crate::values::{
    close, list, max_abs, members, number, numbers, push, strings, within, worst_by_id, Checks,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// What the checks of a run read.
pub struct Judge<'a> {
    pub results: Results<'a>,
    pub anchor: &'a Value,
    pub data: &'a Value,
    pub labels: Labels,
    pub names: Vec<String>,
    pub part: Partition,
}

impl<'a> Judge<'a> {
    pub fn new(
        answers: &'a Value,
        anchor: &'a Value,
        data: &'a Value,
        labels: Labels,
        scope: &Value,
    ) -> Self {
        let results = Results::of(answers);
        let part = Partition::expected(&results.split(), data, scope, anchor);
        let (names, _) = class_names(data, 0);
        Self {
            results,
            anchor,
            data,
            labels,
            names,
            part,
        }
    }

    fn chosen(&self) -> &'a str {
        self.results.chosen().unwrap_or("")
    }

    /// The mean prediction of each row that the folds of the chosen model predict.
    fn average(&self) -> Vec<Line> {
        let partition = self.results.choosing_partition();
        self.results
            .predicted(&self.results.average, self.chosen(), partition, &self.names)
    }

    fn lines(&self, model: &str, partition: &str) -> Vec<Line> {
        self.results
            .predicted(&self.results.predictions, model, partition, &self.names)
    }

    /// Every check that the scenario names.
    pub fn check(&self, expect: &Value, checks: &mut Checks) {
        let wanted = |field: &str| expect.get(field).filter(|spec| !spec.is_null());
        if let Some(spec) = wanted("selection") {
            self.check_selection(spec, wanted("search").is_some(), checks);
        }
        if let Some(spec) = wanted("search") {
            self.check_search(spec, checks);
        }
        if let Some(spec) = wanted("fold_searches") {
            self.check_fold_searches(spec, checks);
        }
        if let Some(want) = wanted("warnings") {
            let found = self.results.warnings();
            push(
                checks,
                "run.warnings",
                found == strings(want),
                format!("{found:?}"),
            );
        }
        if let Some(spec) = wanted("oof") {
            self.check_oof(spec, checks);
        }
        if let Some(spec) = wanted("scores") {
            self.check_scores(spec, checks);
        }
        if let Some(spec) = wanted("probabilities") {
            let atol = spec["atol"].as_f64().unwrap_or(0.0);
            let lines = self.average();
            let classes = class_columns(&self.results.average);
            let expected = &self.anchor["probabilities"];
            self.check_probabilities(&lines, &classes, expected, atol, "probabilities", checks);
        }
        if let Some(spec) = wanted("final") {
            self.check_final(spec, checks);
        }
        if let Some(scope) = wanted("fit_scope") {
            self.check_fit_scope(scope, checks);
        }
        // New rows need the final model.
        if wanted("replay").is_some() {
            let refitted = self.results.field(self.chosen(), "refitted");
            push(
                checks,
                "refit.present",
                refitted == true,
                refitted.to_string(),
            );
        }
    }

    /// The ranking follows the scores, the first model wins, and the scores are those expected.
    fn check_selection(&self, spec: &Value, searched: bool, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let (results, runs) = (&self.results, &self.results.runs);
        let name = spec["score"].as_str().unwrap_or("");
        let said = runs.text(0, "score");
        push(
            checks,
            "selection.score",
            said == Some(name),
            format!("{said:?}"),
        );

        let metric = name.split_once('.').map_or("", |(_, metric)| metric);
        let sign = if metrics::is_error(metric) { 1.0 } else { -1.0 };
        let scores = results.candidates().into_iter();
        let scores = scores.filter_map(|id| Some((id, sign * results.score(id, name)?)));
        let scores: BTreeMap<&str, f64> = scores.collect();
        let ranking = &results.ranking;
        let ranked = ranking.lines().filter_map(|line| ranking.text(line, "id"));
        let ranked: Vec<&str> = ranked.collect();
        let ranks = ranking
            .lines()
            .all(|line| ranking.number(line, "rank") == Some(line as f64 + 1.0));
        let once: BTreeSet<&&str> = ranked.iter().collect();
        let complete = once.len() == ranked.len() && once.len() == scores.len();
        let keys: Option<Vec<f64>> = ranked.iter().map(|id| scores.get(id).copied()).collect();
        let keys = keys.unwrap_or_default();
        // Equal scores can come in any order.
        let ordered = !keys.is_empty() && keys.windows(2).all(|pair| pair[0] <= pair[1]);
        let detail = format!("{} candidates with a score, ranked {keys:?}", scores.len());
        push(
            checks,
            "selection.ranking_rule",
            ranks && complete && ordered,
            detail,
        );

        let chosen = results.chosen();
        let flags = results
            .models
            .column("chosen")
            .into_iter()
            .filter(|flag| **flag == true);
        let first = ranked.first().copied();
        // The search chooses by its own score.
        let wins = chosen.is_some() && (searched || chosen == first) && flags.count() == 1;
        let detail = format!("{chosen:?}, first {first:?}");
        push(
            checks,
            "selection.first_ranked_wins",
            wins && runs.text(0, "best") == chosen,
            detail,
        );

        let want = numbers(&self.anchor["selection"]["ranked_scores"]);
        let found: Vec<Option<f64>> = if searched {
            vec![chosen.and_then(|id| results.score(id, name))]
        } else {
            keys.iter().map(|key| Some(sign * key)).collect()
        };
        let (ok, detail) = within(max_abs(&found, &want), atol);
        push(checks, "selection.ranked_scores", ok, detail);
        // A dataset with `aggregate` ranks on its scans and shows the scores of its samples.
        let ranked_by = self.anchor["selection"]["value"].as_f64();
        let (ok, detail) = within(
            max_abs(
                &[runs.number(0, "value")],
                &[ranked_by.or(want.first().copied().flatten())],
            ),
            atol,
        );
        push(checks, "selection.value_of_the_run", ok, detail);

        for (name, want) in members(&self.anchor["selection"]["selected_patch"]) {
            let found = &results.facts(self.chosen())["params"][name];
            let check = format!("selection.params.{name}");
            push(checks, &check, close(found, want, 0.0), format!("{found}"));
        }
    }

    /// Every trial of a search: its steps, its parameters, its state and its score.
    fn check_search(&self, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let searches = &self.results.searches;
        let trials: Vec<usize> = searches.lines().collect();
        let expected = list(&self.anchor["trials"]);
        let numbered = trials
            .iter()
            .all(|line| searches.number(*line, "trial") == Some(*line as f64 + 1.0));
        let count = !expected.is_empty() && trials.len() == expected.len() && numbered;
        let first = |same: &dyn Fn(usize, &Value) -> bool| {
            let mut pairs = trials.iter().zip(expected);
            pairs.position(|(line, want)| !same(*line, want))
        };
        let other = first(&|line, want| {
            let steps = searches.text(line, "steps").into_iter();
            let steps = steps.flat_map(|steps| steps.split(", "));
            let steps = steps.chain(searches.text(line, "operator"));
            let wanted = list(&want["steps"]).iter().filter_map(Value::as_str);
            let params = |(name, value): (&String, &Value)| {
                let mut own = searches.names().filter(|own| is_param(own, name));
                own.any(|own| close(searches.cell(line, own), value, 1e-12))
            };
            steps.eq(wanted) && members(&want["params"]).all(params)
        });
        let detail = format!("{} trials, first other trial {other:?}", trials.len());
        push(checks, "search.proposals", count && other.is_none(), detail);
        let other = first(&|line, want| {
            let state = match want["status"].as_str() {
                Some("scored") => "completed",
                state => state.unwrap_or(""),
            };
            searches.text(line, "state") == Some(state)
                && close(searches.cell(line, "score"), &want["score"], atol)
        });
        let detail = format!("first other trial {other:?}, atol {atol}");
        push(checks, "search.scores", count && other.is_none(), detail);

        let best: Vec<usize> = trials
            .iter()
            .copied()
            .filter(|line| searches.cell(*line, "best") == true)
            .collect();
        let want = self.anchor["best_trial"].as_u64().map(|at| at as usize);
        let won = want.and_then(|at| searches.text(at, "operator"));
        let chosen = self.results.field(self.chosen(), "operator").as_str();
        let ok = want.is_some_and(|at| best == [at]) && won == chosen;
        push(
            checks,
            "search.best_trial",
            ok,
            format!("{best:?}, expected {want:?}"),
        );
    }

    /// The search inside each fold, then that of the final model: the winner, its score and every
    /// trial. The anchor names a fold by its held-out rows.
    fn check_fold_searches(&self, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let searches = &self.results.searches;
        let folds = self.results.split();
        let mut found: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for line in searches.lines() {
            found
                .entry(searches.text(line, "fold").unwrap_or(""))
                .or_default()
                .push(line);
        }
        let wanted = list(&self.anchor["fold_searches"]);
        let count = !wanted.is_empty() && found.len() == wanted.len();
        push(
            checks,
            "fold_searches.count",
            count,
            format!("{} searches", found.len()),
        );
        for want in wanted {
            let rows: Ids = strings(&want["held_out"]).into_iter().collect();
            let fold = folds.iter().find(|fold| fold.predicted == rows);
            let name = if rows.is_empty() {
                "refit"
            } else {
                fold.map_or("", |fold| &fold.name)
            };
            let trials = found.get(name).cloned().unwrap_or_default();
            let label = rows.first().map_or("refit", String::as_str);
            let params = |line: usize, wanted: &Value| {
                let same = |(name, value): (&String, &Value)| {
                    close(searches.cell(line, &format!("params.{name}")), value, 0.0)
                };
                members(wanted).all(same)
            };
            let best: Vec<usize> = trials
                .iter()
                .copied()
                .filter(|line| searches.cell(*line, "best") == true)
                .collect();
            let won = best
                .first()
                .is_some_and(|line| params(*line, &want["params"]));
            let detail = format!("trials {best:?}, expected {}", want["params"]);
            push(
                checks,
                &format!("fold_searches.winner[{label}]"),
                won,
                detail,
            );
            let score = best
                .first()
                .map_or(&Value::Null, |line| searches.cell(*line, "score"));
            let detail = format!("{score}, expected {}, atol {atol}", want["score"]);
            let ok = close(score, &want["score"], atol);
            push(checks, &format!("fold_searches.score[{label}]"), ok, detail);
            // Values can be tried twice and in any order, but each one is tried.
            let values = list(&want["trials"]);
            let tried = trials.iter().map(|line| {
                let same = |value: &Value| {
                    params(*line, &value["params"])
                        && close(searches.cell(*line, "score"), &value["score"], atol)
                };
                values.iter().position(same)
            });
            let tried: BTreeSet<Option<usize>> = tried.collect();
            let complete = !values.is_empty() && tried == (0..values.len()).map(Some).collect();
            let detail = format!(
                "{} trials of {} values, atol {atol}",
                trials.len(),
                values.len()
            );
            push(
                checks,
                &format!("fold_searches.trials[{label}]"),
                complete,
                detail,
            );
        }
    }

    /// Whether the measured values of the lines are the declared ones, with their mask.
    fn have_declared_labels(&self, lines: &[Line]) -> bool {
        let same = |line: &Line| self.labels.get(&line.id) == Some(&line.measured);
        !lines.is_empty() && lines.iter().all(same)
    }

    /// The mean prediction of each row by the folds that did not learn from it.
    fn check_oof(&self, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let lines = self.average();
        let covered: Ids = lines.iter().map(|line| line.id.clone()).collect();
        // With one model for each group, no fold may predict some rows: the scenario counts them.
        let scored = self.part.scored();
        let lost = spec["unpredicted_rows"].as_u64().unwrap_or(0) as usize;
        let covers = covered.is_subset(&scored) && covered.len() + lost == scored.len();
        push(
            checks,
            "oof.covers_training_population",
            covers,
            format!("{} rows", lines.len()),
        );
        let rows = lines
            .iter()
            .map(|line| (line.id.as_str(), line.predicted.as_slice()));
        let (ok, detail) = within(worst_by_id(rows, &self.anchor["oof"]), atol);
        push(checks, "oof.values_by_id", ok, detail);
        let visits = self.lines(self.chosen(), self.results.choosing_partition());
        let declared = self.have_declared_labels(&lines) && self.have_declared_labels(&visits);
        push(
            checks,
            "oof.declared_labels",
            declared,
            format!("{} rows", lines.len()),
        );
        // Each fold predicts the rows that it holds out, and no other.
        let folds = self.results.split();
        let held = metrics::of_folds(&visits, &folds)
            .into_iter()
            .zip(&folds)
            .all(|(lines, fold)| {
                let rows: Ids = lines.iter().map(|line| line.id.clone()).collect();
                lines.len() == rows.len() && rows.is_subset(&fold.predicted)
            });
        push(
            checks,
            "oof.held_out_rows",
            held && !folds.is_empty(),
            format!("{} folds", folds.len()),
        );
        if self.names.is_empty() {
            let means = metrics::averaged(&visits, |line| line.id.clone());
            let means = means
                .iter()
                .map(|line| (line.id.clone(), line.predicted.clone()));
            let means: BTreeMap<String, Vec<Option<f64>>> = means.collect();
            let worst = lines
                .iter()
                .map(|line| max_abs(means.get(&line.id)?, &line.predicted));
            let worst = worst
                .collect::<Option<Vec<f64>>>()
                .and_then(|all| all.into_iter().reduce(f64::max));
            let is_number = self.results.field(self.chosen(), "task") != "classification";
            if is_number {
                let (ok, detail) = within(worst, atol);
                push(checks, "oof.mean_of_visits", ok, detail);
            }
        }
    }

    /// Every score that a run keeps, of every model, computed again from the predicted rows: of
    /// each fold, of all the folds together, their mean, and that of the mean predictions.
    fn check_scores(&self, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let (results, table) = (&self.results, &self.results.scores);
        let scales = metrics::scales(&self.labels, &self.part.train);
        let folds = results.split();
        // The scans of a sample give one prediction, their mean, and the sample has one label.
        let units = spec["by"].as_str().map(|column| {
            let rows = strings(&self.data["dataset"]["sample_ids"]).into_iter();
            let own = [&self.data["dataset"][column], &self.data[column]];
            let own = own.into_iter().find(|own| own.is_array());
            rows.zip(own.map(strings).unwrap_or_default())
                .collect::<BTreeMap<_, _>>()
        });
        let joined = |lines: Vec<Line>| match &units {
            None => lines,
            Some(units) => {
                let sample = |id: &str| units.get(id).cloned().unwrap_or_default();
                let key = |line: &Line| format!("{:?} {}", line.fold, sample(&line.id));
                metrics::averaged(&lines, key)
            }
        };
        let unit = if units.is_some() { "sample" } else { "scan" };
        let same = table
            .lines()
            .all(|line| table.text(line, "unit") == Some(unit));
        push(checks, "scores.unit", same && !table.is_empty(), unit);

        let columns = results.predictions.names();
        let targets: Vec<&str> = columns
            .filter_map(|name| name.strip_prefix("predicted."))
            .collect();
        let (mut counts, mut wrong) = (BTreeMap::<String, usize>::new(), Vec::new());
        for model in results.candidates() {
            for partition in ["cv", "validation", "test", "train"] {
                let found = self.lines(model, partition);
                if found.is_empty() {
                    continue;
                }
                if !self.have_declared_labels(&found) {
                    wrong.push(format!(
                        "{partition}: the measured values are not the declared ones"
                    ));
                }
                // The refit answers alone on the rows of the test, so the host gives the mean there.
                let by_folds = found.iter().any(|line| line.fold.is_some());
                let means = match by_folds && (units.is_some() || self.names.is_empty()) {
                    true if results.field(model, "task") != "classification" => {
                        metrics::averaged(&found, |line| line.id.clone())
                    }
                    _ => results.predicted(&results.average, model, partition, &self.names),
                };
                let means = joined(
                    means
                        .into_iter()
                        .map(|line| Line { fold: None, ..line })
                        .collect(),
                );
                let found = joined(found);
                for line in table.lines() {
                    let text = |column| table.text(line, column).unwrap_or("");
                    if text("model") != model
                        || text("partition") != partition
                        || !metrics::is_known(text("metric"))
                    {
                        continue;
                    }
                    let target = targets.iter().position(|name| *name == text("target"));
                    let groups = match (text("basis"), table.text(line, "fold")) {
                        ("pooled", None) => metrics::of_repetitions(&found, &folds),
                        ("pooled", Some(fold)) => {
                            let own = found
                                .iter()
                                .filter(|line| line.fold.as_deref() == Some(fold));
                            vec![own.collect()]
                        }
                        ("mean", None) => metrics::of_folds(&found, &folds),
                        ("average", None) => vec![means.iter().collect()],
                        _ => continue,
                    };
                    if groups.iter().all(Vec::is_empty) {
                        continue; // the predictions of the folds on these rows are not kept
                    }
                    let want = metrics::mean_score(text("metric"), &groups, target, &scales);
                    let got = table.number(line, "value");
                    let ok = match (got, want) {
                        (Some(got), Some(want)) => (got - want).abs() <= atol,
                        (got, want) => got.is_none() && want.is_none(),
                    };
                    let name = format!("{partition}_{}.{}", text("basis"), text("metric"));
                    if !ok {
                        let place = format!("{} {}", text("fold"), text("target"));
                        wrong.push(format!("{name} {place}: {got:?}, recomputed {want:?}"));
                    }
                    *counts.entry(name).or_default() += 1;
                }
            }
        }
        wrong.truncate(6);
        push(
            checks,
            "scores.recomputed",
            !counts.is_empty() && wrong.is_empty(),
            format!("{wrong:?} in {counts:?}"),
        );
        let partition = results.choosing_partition();
        for basis in ["pooled", "mean"] {
            let metric = if spec["kind"] == "classification" {
                "accuracy"
            } else {
                "rmse"
            };
            let name = format!("{partition}_{basis}.{metric}");
            push(
                checks,
                &format!("scores.has_{basis}"),
                counts.contains_key(&name),
                name,
            );
        }
    }

    /// The training classes in order, one simplex row for each predicted row, the largest class as
    /// its label, and the values.
    pub fn check_probabilities(
        &self,
        lines: &[Line],
        columns: &[&str],
        expected: &Value,
        atol: f64,
        prefix: &str,
        checks: &mut Checks,
    ) {
        let named = columns
            .iter()
            .map(|name| class_number(&Value::from(*name), &self.names));
        let named: Vec<f64> = named.flatten().collect();
        let classes = vocabulary(&self.labels, &self.part);
        let ok = !named.is_empty() && named == classes;
        push(
            checks,
            &format!("{prefix}.classes"),
            ok,
            format!("{columns:?}"),
        );
        let simplex = |line: &Line| {
            let row: Option<Vec<f64>> = line.probabilities.iter().copied().collect();
            row.is_some_and(|row| {
                row.iter().all(|p| (0.0..=1.0).contains(p))
                    && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-12
            })
        };
        let ok = !lines.is_empty() && lines.iter().all(simplex);
        push(
            checks,
            &format!("{prefix}.simplex"),
            ok,
            format!("{} rows", lines.len()),
        );
        let largest = |line: &Line| {
            let row = line
                .probabilities
                .iter()
                .map(|p| p.unwrap_or(f64::NAN))
                .collect::<Vec<_>>();
            let best =
                (0..row.len()).fold(0, |best, at| if row[at] > row[best] { at } else { best });
            named.get(best).copied() == line.predicted.first().copied().flatten()
        };
        let ok = !lines.is_empty() && lines.iter().all(largest);
        push(
            checks,
            &format!("{prefix}.argmax_is_label"),
            ok,
            format!("{} rows", lines.len()),
        );
        let rows = lines
            .iter()
            .map(|line| (line.id.as_str(), line.probabilities.as_slice()));
        let (ok, detail) = within(worst_by_id(rows, expected), atol);
        push(checks, &format!("{prefix}.values_by_id"), ok, detail);
    }

    /// The predictions of the final model on the training rows and on the declared test rows.
    fn check_final(&self, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let want = &self.anchor["final"];
        let mut compared = 0;
        for (partition, rows) in [("train", &self.part.train), ("test", &self.part.excluded)] {
            let lines = self.lines(self.chosen(), partition);
            // The anchor has the rows of the partitions that the scenario judges.
            let known = by_id(want).iter().any(|(id, _)| rows.contains(id));
            if !known {
                continue;
            }
            compared += 1;
            let covered: Ids = lines.iter().map(|line| line.id.clone()).collect();
            let ok = covered == *rows && lines.len() == rows.len();
            push(
                checks,
                &format!("final.covers.{partition}"),
                ok,
                format!("{} rows", lines.len()),
            );
            let rows = lines
                .iter()
                .map(|line| (line.id.as_str(), line.predicted.as_slice()));
            let (ok, detail) = within(worst_by_id(rows, want), atol);
            push(
                checks,
                &format!("final.values_by_id.{partition}"),
                ok,
                detail,
            );
        }
        push(
            checks,
            "final.present",
            compared > 0,
            format!("{compared} partitions"),
        );
    }

    /// The declared folds, no excluded row in a fit, no group on both sides of a fold, and the
    /// number of rows of the final model.
    fn check_fit_scope(&self, spec: &Value, checks: &mut Checks) {
        let (part, folds) = (&self.part, self.results.split());
        for source in ["groups", "origin", "unit"] {
            let asked = &spec["groups"];
            let source = if source == "groups" {
                asked.clone()
            } else {
                Value::from(source)
            };
            let Some(units) =
                unit_ids(self.data, &source).filter(|units| !asked.is_null() && !units.is_empty())
            else {
                continue;
            };
            for fold in &folds {
                let side = |rows: &Ids| {
                    rows.iter()
                        .map(|id| units.get(id).cloned())
                        .collect::<BTreeSet<_>>()
                };
                let (fitted, held) = (side(&fold.learned), side(&fold.predicted));
                let shared: Vec<_> = fitted.intersection(&held).collect();
                let detail = format!("{}: {shared:?}", fold.name);
                push(
                    checks,
                    "fit_scope.groups_not_split",
                    shared.is_empty() && !held.is_empty(),
                    detail,
                );
            }
        }
        // The folds are named by their rows, so their names do not matter.
        let declared: BTreeSet<&Ids> = part.folds.values().collect();
        let recorded: BTreeSet<&Ids> = folds.iter().map(|fold| &fold.predicted).collect();
        let ok = recorded == declared && !folds.is_empty();
        push(
            checks,
            "fit_scope.recorded_folds",
            ok,
            format!("{} folds", folds.len()),
        );
        for fold in &folds {
            let leaked: Vec<_> = fold.learned.intersection(&part.excluded).collect();
            let detail = format!("{} learned {leaked:?}", fold.name);
            push(
                checks,
                "fit_scope.no_excluded_rows",
                leaked.is_empty(),
                detail,
            );
            let want: Ids = part.train.difference(&fold.predicted).cloned().collect();
            let detail = format!("{}: {} rows", fold.name, fold.learned.len());
            push(
                checks,
                "fit_scope.fold_population",
                fold.learned == want,
                detail,
            );
        }

        // The rows that the filters of the recipe removed, in the order of the filters.
        let removed = |label: &str| -> Ids {
            list(&self.anchor["excluded"][label])
                .iter()
                .flat_map(strings)
                .collect()
        };
        let chosen = self.chosen();
        let table = &self.results.folds;
        for fold in &folds {
            let mut lines = table.lines();
            let line = lines.find(|line| {
                table.text(*line, "model") == Some(chosen)
                    && table.text(*line, "fold") == Some(&fold.name)
            });
            // A model that predicts no row of a fold has no line for it.
            let own = self.lines(chosen, self.results.choosing_partition());
            if line.is_none() && !own.iter().any(|row| row.fold.as_ref() == Some(&fold.name)) {
                continue;
            }
            let label = fold.predicted.first().map_or("", String::as_str);
            let want = fold.learned.difference(&removed(label)).count();
            let found = line.and_then(|line| table.number(line, "n_train"));
            let detail = format!("{found:?}, expected {want}");
            push(
                checks,
                &format!("fit_scope.n_train[{label}]"),
                found == Some(want as f64),
                detail,
            );
        }
        if self.results.field(chosen, "refitted") != true {
            return;
        }
        // No call names the copies of rows that a dataset holds, and they train too.
        if self.data["copy_of"].is_array() {
            return;
        }
        // The only fold of held-out rows stays outside the final model.
        let mut population = part.train.clone();
        if spec["refit"] == "fold_train" {
            population.retain(|id| !part.scored().contains(id));
        }
        let gone = removed("refit").intersection(&population).count();
        for (name, want) in [("n_train", population.len() - gone), ("n_excluded", gone)] {
            let found = number(self.results.field(chosen, name));
            let detail = format!("{found:?}, expected {want}");
            push(
                checks,
                &format!("fit_scope.refit.{name}"),
                found == Some(want as f64),
                detail,
            );
        }
    }

    /// The predictions of new rows: their names in order, the values, and the class
    /// probabilities when the scenario has them.
    pub fn check_replay(&self, replay: &Value, spec: &Value, checks: &mut Checks) {
        let atol = spec["atol"].as_f64().unwrap_or(0.0);
        let (table, anchor) = (Table::of(&replay["table"]), &self.anchor["replay"]);
        let lines = lines(&table, &self.names);
        let ids: Vec<&String> = lines.iter().map(|line| &line.id).collect();
        let ok = ids.iter().copied().eq(&strings(&anchor["sample_ids"]));
        push(checks, "replay.ordered_ids", ok, format!("{ids:?}"));
        let found: Vec<Option<f64>> = lines
            .iter()
            .flat_map(|line| line.predicted.clone())
            .collect();
        let (ok, detail) = within(
            max_abs(&found, &crate::values::flat(&anchor["values"])),
            atol,
        );
        push(checks, "replay.values", ok, detail);
        if let Some(atol) = spec["probabilities"].as_f64() {
            let classes = class_columns(&table);
            self.check_probabilities(
                &lines,
                &classes,
                &anchor["probabilities"],
                atol,
                "replay.probabilities",
                checks,
            );
        }

        // A model of named classes has the training names first, and a prediction gives a name.
        let (names, count) = class_names(self.data, 0);
        if count == 0 {
            return;
        }
        let (learned, others) = names.split_at(count);
        let known = |classes: &Value| {
            let classes = strings(classes);
            let rest = classes.strip_prefix(learned);
            rest.is_some_and(|rest| rest.iter().all(|name| others.contains(name)))
        };
        let classes = &self.results.facts(self.chosen())["classes"];
        push(checks, "names.model", known(classes), format!("{classes}"));
        let classes = &replay["classes"];
        push(checks, "names.replay", known(classes), format!("{classes}"));
        let cells = table.column("predicted");
        let is_learned = |cell: &&Value| {
            cell.as_str()
                .is_some_and(|name| learned.iter().any(|one| one == name))
        };
        let ok = !cells.is_empty() && cells.iter().all(is_learned);
        push(checks, "names.replay_labels", ok, format!("{cells:?}"));
    }
}

/// Whether a column has this parameter of a step: `params.alpha`, or `params.model.alpha`.
fn is_param(column: &str, name: &str) -> bool {
    let own = column.strip_prefix("params.");
    own.is_some_and(|own| own.rsplit('.').next() == Some(name))
}
