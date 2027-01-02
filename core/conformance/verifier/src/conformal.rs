//! Prediction intervals and class sets, computed from the calibration rows.

use crate::table::Table;
use crate::values::{close, equal, flat, max_abs, number, numbers, push, short, strings, Checks};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Split conformal calibration of a model: the rank and the radius of each coverage, the limits of
/// the new rows and their metrics. The labels of the calibration rows are the anchored predictions
/// plus chosen errors, so the radii are known without any calibration program. The rows come in
/// the order of the query.
pub fn check_model(
    fit: &Value,
    anchor: &Value,
    recipe: &Value,
    calibration: &Value,
    query: &Value,
    spec: &Value,
    checks: &mut Checks,
) {
    let atol = spec["atol"].as_f64().unwrap_or(0.0);
    let near =
        |found: Option<f64>, want: f64| found.is_some_and(|found| (found - want).abs() <= atol);
    let rows = &calibration["dataset"];
    let names = strings(&rows["sample_ids"]);
    let errors = names.iter().zip(numbers(&rows["y"]["values"]));
    let errors = errors
        .filter_map(|(id, y)| Some((y? - number(anchor["calibration_points"].get(id)?)?).abs()));
    let mut errors: Vec<f64> = errors.collect();
    errors.sort_by(f64::total_cmp);
    let count = errors.len();
    push(
        checks,
        "conformal.calibration_rows",
        count == names.len() && count > 0,
        format!("{count} errors"),
    );
    let receipt = &fit["calibration"];
    let ok = strings(&receipt["sample_ids"]) == names;
    push(
        checks,
        "conformal.calibration_ids",
        ok,
        format!("{count} samples"),
    );

    let prediction = Table::of(&fit["prediction"]);
    let (ids, truth) = (strings(&query["sample_ids"]), numbers(&query["y"]));
    let points: Vec<Option<f64>> = ids.iter().map(|id| number(&anchor["points"][id])).collect();
    let found = prediction.column("sample_ids");
    let ok = found
        .iter()
        .map(|id| id.as_str())
        .eq(ids.iter().map(|id| Some(id.as_str())));
    push(
        checks,
        "conformal.prediction_ids",
        ok,
        format!("{} rows", found.len()),
    );
    let cells = |name: &str| {
        prediction
            .column(name)
            .into_iter()
            .map(number)
            .collect::<Vec<_>>()
    };
    let worst = max_abs(&cells("predicted"), &points);
    let ok = worst.is_some_and(|worst| worst <= atol);
    push(
        checks,
        "conformal.points",
        ok,
        format!("max abs {worst:?}, atol {atol}"),
    );

    for (index, coverage) in numbers(&recipe["coverages"])
        .into_iter()
        .flatten()
        .enumerate()
    {
        // The rank is ceil((n + 1) x coverage). Without so many rows, no finite limit keeps the coverage.
        let rank = ((count as f64 + 1.0) * coverage - 1e-9).ceil() as usize;
        let radius = errors.get(rank - 1).copied();
        let own = &receipt["calibrators"][0]["[]"]["radii"][index];
        let ok = match radius {
            Some(radius) => own["status"] == "finite" && near(number(&own["value"]), radius),
            None => own["status"] == "unbounded",
        };
        let ok = ok && number(&receipt["options"]["coverages"][index]) == Some(coverage);
        let detail = format!("rank {rank}, radius {radius:?}: {}", short(own));
        push(
            checks,
            &format!("conformal.quantile[{coverage}]"),
            ok,
            detail,
        );

        let (lower, upper) = (format!("lower.{coverage}"), format!("upper.{coverage}"));
        let limits = cells(&lower).into_iter().zip(cells(&upper));
        let ok = prediction.has(&lower)
            && limits
                .zip(&points)
                .all(|((low, high), point)| match (radius, point) {
                    (Some(radius), Some(point)) => {
                        near(low, point - radius) && near(high, point + radius)
                    }
                    (None, _) => low.is_none() && high.is_none(),
                    _ => false,
                });
        push(
            checks,
            &format!("conformal.band[{coverage}]"),
            ok,
            format!("{} rows", points.len()),
        );

        let (true, Some(radius)) = (spec["metrics"] == true, radius) else {
            continue;
        };
        let missed = truth
            .iter()
            .zip(&points)
            .map(|(truth, point)| Some(((*truth)? - (*point)?).abs()));
        let missed = missed.collect::<Option<Vec<f64>>>().unwrap_or_default();
        let rows = missed.len() as f64;
        let covered = missed.iter().filter(|error| **error <= radius).count() as f64 / rows;
        let penalty = missed
            .iter()
            .map(|error| (error - radius).max(0.0))
            .sum::<f64>()
            / rows;
        let width = 2.0 * radius;
        let want = json!({
            "observed_coverage": covered, "coverage_gap": covered - coverage, "mean_width": width,
            "median_width": width, "mean_interval_score": width + 2.0 * penalty / (1.0 - coverage),
        });
        let entry = &fit["metrics"][index];
        let same = |(name, want): (&String, &Value)| close(&entry["row_metrics"][name], want, atol);
        let ok = want.as_object().unwrap().iter().all(same)
            && number(&entry["coverage"]) == Some(coverage);
        let detail = format!("want {want}, got {}", entry["row_metrics"]);
        push(
            checks,
            &format!("conformal.metrics[{coverage}]"),
            ok,
            detail,
        );
    }
    if let Some(want) = spec["reversed_truth_refusal"].as_str() {
        let message = fit["reversed_truth_refusal"].as_str().unwrap_or("");
        push(
            checks,
            "conformal.reversed_truth_refused",
            message.contains(want),
            message,
        );
    }
}

/// Calibration from the predictions of any model. Everything follows from the rows of
/// the data file: one score for each unit, the rank of each group, then the cells or the
/// class sets of the new rows and the share of new units that are covered.
pub fn check_rows(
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
