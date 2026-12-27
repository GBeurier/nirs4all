//! Compare the scores of a result: two rows on the samples that both predict, or groups of rows
//! by the mean and the spread of their scores.
use super::results_common_rows::{has_samples, known, mixed_datasets, needs_arrays};
use super::*;

/// Every pair of these rows, scored again on the samples that both predict.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Comparison {
    /// Two rows or more, each by filters that accept one row.
    rows: Vec<Filters>,
    /// The selection metric of the run, when absent.
    metric: Option<String>,
    #[serde(default = "validation")]
    partition: String,
    /// One prediction for each sample before the score. A run that scores its samples or its
    /// groups does it always.
    aggregate: Option<BySample>,
}

/// The mean and the spread of the scores of each group of rows, the best mean first.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Summary {
    /// The rows with one value of these row fields are a group.
    #[serde(default = "by_branch")]
    by: Vec<String>,
    /// The first metric ranks the groups. The selection metric of the run, when absent.
    #[serde(default)]
    metrics: Vec<String>,
    #[serde(default = "validation")]
    partition: String,
    #[serde(default = "single_folds")]
    scope: RankScope,
    #[serde(default)]
    filters: Filters,
}

fn by_branch() -> Vec<String> {
    vec!["branch_name".into()]
}

fn single_folds() -> RankScope {
    RankScope::Folds
}

/// The canonical name of a metric with its direction.
fn directed(asked: &str) -> Result<(&str, bool), String> {
    let known = describe_score_metric(asked);
    let objective = known.and_then(|metric| metric.objective);
    let objective = objective.ok_or_else(|| {
        format!("`{asked}` is no metric with a best direction, such as `rmse` or `r2`")
    })?;
    let name = known.map_or(asked, |metric| metric.canonical_name);
    Ok((name, objective == MetricObjective::Minimize))
}

/// The one metric that selected the models of these runs.
pub(super) fn common_metric<'a>(
    views: impl Iterator<Item = &'a NativeResultsView>,
) -> Result<String, String> {
    let metrics = views.map(selection_metric).collect::<BTreeSet<_>>();
    match Vec::from_iter(metrics).as_slice() {
        [one] => Ok((*one).into()),
        several => Err(format!(
            "the runs have different metrics ({}); give `metric`, or the `dataset` to rank",
            several.join(", ")
        )),
    }
}

impl Summary {
    pub(super) fn read(&self, views: &[NativeResultsView]) -> Result<Vec<Value>, String> {
        let mut groups = BTreeMap::<Vec<String>, (Map<String, Value>, Vec<_>)>::new();
        let mut found = Vec::new();
        for view in views {
            let rows = candidates(view, self.scope, &self.partition, false).into_iter();
            let rows = rows.filter(|row| {
                self.filters.matches(view, row) && model(view, row)["feeds_model"] != true
            });
            for row in rows {
                let value = shown(view, row, false)?;
                let mut names = Map::new();
                for field in &self.by {
                    let value = value.get(field);
                    let value = value.ok_or_else(|| format!("a row has no field `{field}`"))?;
                    names.insert(field.clone(), value.clone());
                }
                let key = names.values().map(Value::to_string).collect();
                let group = groups.entry(key).or_insert_with(|| (names, Vec::new()));
                group.1.push(found.len());
                found.push((view, row));
            }
        }
        let asked = match self.metrics.as_slice() {
            [] if found.is_empty() => return Ok(Vec::new()),
            [] => vec![common_metric(found.iter().map(|(view, _)| *view))?],
            given => given.to_vec(),
        };
        let metrics = asked.iter().map(|one| directed(one));
        let metrics = metrics.collect::<Result<Vec<_>, _>>()?;
        let (first, ascending) = metrics[0];
        let compared = Compared::of(&found, &self.partition, true)?;
        let mixed = mixed_datasets(found.iter().map(|(_, row)| *row), first);
        let mut lines = Vec::new();
        for (names, places) in groups.into_values() {
            let mut line = Value::Object(names);
            line["count"] = json!(places.len());
            line["partition"] = json!(self.partition);
            for (metric, _) in &metrics {
                let scores = places.iter().map(|place| found[*place].1);
                let scores = scores
                    .filter_map(|row| row.scores.get(&self.partition)?.get(*metric)?.as_f64());
                line["scores"][*metric] = spread(&scores.collect::<Vec<_>>());
            }
            // The scores of held-out rows do not count beside those of folds.
            let held = places.iter().all(|place| compared.held[*place]);
            let ranked = places.iter().copied();
            let ranked = ranked.filter(|at| !compared.left_out[*at] && compared.held[*at] == held);
            let ranked = ranked.map(|place| compared.score(place, found[place].1, first));
            let ranked = ranked.filter_map(Result::transpose);
            let mean = spread(&ranked.collect::<Result<Vec<_>, _>>()?)["mean"].as_f64();
            if compared.on_common_rows {
                line["rank_score_common"] = json!(mean);
            }
            lines.push(((held, mean, places[0]), line));
        }
        lines.sort_by(|((held, left, place), _), ((other, right, next), _)| {
            let scores = compare(ascending, *left, *right);
            held.cmp(other).then(scores).then(place.cmp(next))
        });
        let lines = lines.into_iter().enumerate();
        let lines = lines.map(|(place, ((_, mean, _), mut line))| {
            line["rank"] = json!(mean.map(|_| place + 1));
            compared.tell(&mut line, mixed.as_ref());
            line
        });
        Ok(lines.collect())
    }
}

/// `sd` is the population value. One score has no spread.
fn spread(scores: &[f64]) -> Value {
    let count = scores.len() as f64;
    let mean = (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / count);
    let sd = mean.filter(|_| scores.len() > 1).map(|mean| {
        let squares = scores.iter().map(|score| (score - mean).powi(2));
        (squares.sum::<f64>() / count).sqrt()
    });
    json!({"count": scores.len(), "mean": mean, "sd": sd,
        "min": scores.iter().copied().reduce(f64::min), "max": scores.iter().copied().reduce(f64::max)})
}

impl Comparison {
    pub(super) fn read(&self, views: &[NativeResultsView]) -> Result<Vec<Value>, String> {
        if self.rows.len() < 2 {
            return Err("`rows` of a comparison names two rows or more".into());
        }
        let rows = self.rows.iter().map(|filters| self.row(views, filters));
        let rows = rows.collect::<Result<Vec<_>, _>>()?;
        let asked = match &self.metric {
            Some(metric) => metric.clone(),
            None => common_metric(rows.iter().map(|(view, _)| *view))?,
        };
        let metric = directed(&asked)?;
        let mut lines = Vec::new();
        for (place, first) in rows.iter().enumerate() {
            for second in &rows[place + 1..] {
                lines.push(self.pair(*first, *second, metric)?);
            }
        }
        Ok(lines)
    }

    /// The row of these filters: without `fold_id`, the average over the folds, or the refitted
    /// model for the other partitions.
    fn row<'a>(
        &self,
        views: &'a [NativeResultsView],
        filters: &Filters,
    ) -> Result<Found<'a>, String> {
        let mut filters = filters.clone();
        filters.partition = Some(self.partition.clone());
        let named = serde_json::to_value(&filters).map_err(|error| error.to_string())?;
        let named = named.as_object().into_iter().flatten();
        let named = named.filter(|(_, value)| !value.is_null());
        let named = named.map(|(name, value)| format!("{name}={value}"));
        let named = Vec::from_iter(named).join(", ");
        let rows = views.iter().flat_map(|view| {
            let rows = match (&filters.fold_id, self.partition.as_str()) {
                (None, "val") => candidates(view, RankScope::Cv, "val", false),
                (fold, _) => {
                    let fold = fold.as_deref().unwrap_or(REFIT);
                    let rows = view.predictions.iter();
                    rows.filter(|row| row.fold_id == fold).collect()
                }
            };
            rows.into_iter().map(move |row| (view, row))
        });
        let rows = rows.filter(|(view, row)| {
            model(view, row)["feeds_model"] != true && filters.matches(view, row)
        });
        match Vec::from_iter(rows).as_slice() {
            [(view, row)] if has_samples(row) => Ok((view, row)),
            [(_, row)] if !row.arrays_present => Err(format!(
                "the row with {named} has no predictions of its own: name one fold with `fold_id`"
            )),
            [_] => Err(needs_arrays(&format!("the row with {named}"))),
            [] => Err(format!("no row has {named}")),
            several => {
                let names = several
                    .iter()
                    .map(|(_, row)| format!("`{}` of `{}`", row.model_name, row.variant_id));
                Err(format!(
                    "{} rows have {named} ({}): add `model_name`, `variant_id`, `branch_name` or `dataset` to name one",
                    several.len(),
                    names.collect::<Vec<_>>().join(", ")
                ))
            }
        }
    }

    fn pair(
        &self,
        first: Found<'_>,
        second: Found<'_>,
        (metric, ascending): (&str, bool),
    ) -> Result<Value, String> {
        if first.1.dataset != second.1.dataset {
            return Err(format!(
                "a comparison needs one dataset, and these rows have `{}` and `{}`",
                first.1.dataset, second.1.dataset
            ));
        }
        let other = known(second.1).collect::<BTreeSet<_>>();
        let common = known(first.1).filter(|sample| other.contains(sample));
        let common = common.map(|(id, _)| id).collect::<BTreeSet<_>>();
        if common.is_empty() {
            return Err("the two rows predict no common sample with a true value".into());
        }
        if let Some(reason) = incomparable(&[first, second]) {
            return Err(reason);
        }
        let (left, right) = (cut(first.1, &common), cut(second.1, &common));
        let units = units(first.0, &left);
        let scores = [(first.0, left), (second.0, right)].map(|(view, row)| {
            let score = score(view, row, self.aggregate.as_ref(), metric)?;
            score.ok_or_else(|| format!("a row has no `{metric}` on the common samples"))
        });
        let [left, right] = scores;
        let (left, right) = (left?, right?);
        let named = |(view, row): Found<'_>| -> Result<Value, String> {
            let value = shown(view, row, false)?;
            let names = [
                "run_id",
                "variant_id",
                "model_id",
                "model_name",
                "branch_name",
                "fold_id",
            ];
            Ok(names
                .into_iter()
                .map(|name| (name.to_string(), value[name].clone()))
                .collect())
        };
        let order = compare(ascending, Some(left), Some(right));
        Ok(json!({
            "first": named(first)?, "second": named(second)?,
            "dataset": first.1.dataset, "partition": self.partition, "metric": metric,
            "first_score": left, "second_score": right, "difference": left - right,
            "better": match order {
                Ordering::Less => json!("first"),
                Ordering::Greater => json!("second"),
                Ordering::Equal => Value::Null,
            },
            "n_rows": common.len(), "n_units": units,
        }))
    }
}

/// DAG-ML scores the row again, one prediction for each sample with `aggregate`.
pub(super) fn score(
    view: &NativeResultsView,
    mut row: NativePredictionRow,
    aggregate: Option<&BySample>,
    metric: &str,
) -> Result<Option<f64>, String> {
    // A run that scores independent units does it here too.
    let units = &view.manifest["independent_units"];
    let method = &units["policy"]["method"];
    let method = match row.independent_units.take() {
        Some(_) => RowReduction::deserialize(method).map_err(|error| error.to_string())?,
        None => RowReduction::default(),
    };
    let ids = row.sample_ids.iter().flatten();
    let unit = |id: &String| {
        units["unit_by_sample"][id]
            .as_str()
            .unwrap_or(id)
            .to_string()
    };
    let units = AggregationUnits {
        by: "sample".into(),
        unit_by_sample: ids.map(|id| (id.clone(), unit(id))).collect(),
        method,
        exclude_outliers: false,
    };
    // The samples of the run are many, and only a column of them needs them here.
    let manifest = view.manifest.as_object().into_iter().flatten();
    let manifest = manifest.filter(|(name, _)| *name != "run" || aggregate.is_some());
    let mut one = NativeResultsView {
        manifest: manifest
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
        score_set: Value::Null,
        predictions: vec![row],
    };
    let scored = match aggregate {
        Some(by) => by.view(&one)?,
        None => {
            one.aggregate(&units).map_err(|error| error.to_string())?;
            one.add_further_scores();
            one
        }
    };
    let made = scored.predictions.iter().rev();
    let mut made = made.filter(|row| row.aggregation.is_some());
    let made = made.next().ok_or("the row has no score")?;
    Ok(made.scores[&made.partition][metric].as_f64())
}

/// The row with these samples only.
pub(super) fn cut(row: &NativePredictionRow, common: &BTreeSet<&String>) -> NativePredictionRow {
    let ids = row.sample_ids.iter().flatten();
    let kept = Vec::from_iter(ids.map(|id| common.contains(id)));
    fn keep<T: Clone>(values: &[T], kept: &[bool]) -> Vec<T> {
        let width = values.len() / kept.len();
        let rows = values.chunks(width.max(1)).zip(kept);
        let rows = rows.filter(|(_, kept)| **kept);
        rows.flat_map(|(cells, _)| cells.to_vec()).collect()
    }
    let shape = |shape: &[i64]| {
        let mut shape = shape.to_vec();
        if let Some(rows) = shape.first_mut() {
            *rows = kept.iter().filter(|kept| **kept).count() as i64;
        }
        shape
    };
    NativePredictionRow {
        sample_indices: keep(&row.sample_indices, &kept),
        sample_ids: Some(keep(row.sample_ids.as_deref().unwrap_or_default(), &kept)),
        y_true: keep(&row.y_true, &kept),
        y_true_mask: row.y_true_mask.as_ref().map(|mask| keep(mask, &kept)),
        y_pred: keep(&row.y_pred, &kept),
        y_proba: keep(&row.y_proba, &kept),
        y_true_shape: shape(&row.y_true_shape),
        y_pred_shape: shape(&row.y_pred_shape),
        y_proba_shape: shape(&row.y_proba_shape),
        weights: Vec::new(),
        ..row.clone()
    }
}

/// The number of independent samples, which DAG-ML counts: the rows of one group, of one
/// repeated sample or of one unit count once.
fn units(view: &NativeResultsView, row: &NativePredictionRow) -> usize {
    let samples = &view.manifest["run"]["samples"];
    let declared = &view.manifest["independent_units"]["unit_by_sample"];
    let ids = row.sample_ids.iter().flatten().zip(&row.sample_indices);
    let labels = ids.map(|(id, at)| {
        let cell = |name: &str| samples[name][*at as usize].as_str();
        let named = [
            ("sample", Some(id.as_str())),
            ("sample", cell("repetition")),
            ("group", cell("group")),
            ("unit", declared[id].as_str()),
        ];
        let named = named.into_iter();
        named
            .filter_map(|(kind, label)| Some((kind, label?)))
            .collect()
    });
    dag_ml_core::independent_samples(&Vec::from_iter(labels))
}
