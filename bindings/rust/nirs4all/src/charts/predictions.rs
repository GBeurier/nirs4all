//! Charts of stored predictions, ranked by the scores of the run and by those that DAG-ML
//! computes from the predictions.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::selection::MetricObjective;
use dag_ml_results::{NativePredictionRow as Row, NativeResultsView};
use serde_json::Value;

use super::*;
use crate::results_read::{model, node, output, Output};

/// The stored rows of a run, with the reports of DAG-ML when the rows hold no score.
pub(super) struct Results {
    pub view: NativeResultsView,
    classes: Value,
    /// Metrics by variant, producer, fold and partition.
    pub reports: BTreeMap<[String; 4], Value>,
    /// Readable model and configuration of each variant and producer.
    names: BTreeMap<[String; 2], [String; 2]>,
}

/// Read the answer of a pipeline run or of an opened experiment.
pub(super) fn read(result: &Value) -> Result<Results> {
    let outcome = &result["training_outcome"];
    // The answer of a run holds the table that its experiment stores, with the test rows.
    let table = &result["results"];
    let mut source = if table.is_object() { table } else { result }.clone();
    if outcome.is_object() && !table.is_object() {
        let parsed = crate::run_states::outcome(result)?;
        let kind = &outcome["outputs"][0]["binding"]["prediction_kind"];
        let class = kind.as_str().is_some_and(|kind| kind.starts_with("class"));
        source["score_set"] = outcome["score_set"].clone();
        source["predictions"] =
            Value::Array(crate::result_projection::project_training_predictions(
                &parsed,
                result["config"]["source_id"].as_str().unwrap_or_default(),
                if class {
                    "classification"
                } else {
                    "regression"
                },
            )?);
    }
    let mut predictions: Vec<Row> = serde_json::from_value(source["predictions"].take())
        .map_err(|_| "this chart needs the `result` of a run or of an experiment")?;
    predictions
        .iter_mut()
        .for_each(|row| row.independent_units = None);
    let mut results = Results {
        view: NativeResultsView {
            manifest: source["manifest"].take(),
            score_set: source["score_set"].take(),
            predictions,
        },
        classes: outcome["outputs"][0]["binding"]["class_labels"][0].clone(),
        reports: BTreeMap::new(),
        names: BTreeMap::new(),
    };
    let rows = &results.view.predictions;
    if rows
        .iter()
        .all(|row| row.scores.is_empty() && row.val_score.is_none())
    {
        let selected = rows.iter().find(|row| row.refit_context == "cv_ensemble");
        let selected = selected.map_or("", |row| &row.variant_id);
        for report in items(&results.view.score_set["reports"]) {
            let text = |key: &str| report[key].as_str().unwrap_or_default();
            if text("level") == "sample" {
                let variant = report["variant_id"].as_str().unwrap_or(selected);
                let (partition, fold) = place(text("partition"), text("fold_id"));
                let key = [variant, text("producer_node"), fold, partition].map(str::to_owned);
                results.reports.insert(key, report["metrics"].clone());
            }
        }
        results.name_variants(outcome);
    }
    results.view.add_further_scores();
    Ok(results)
}

/// DAG-ML's partition and fold in the words of the charts.
fn place<'a>(partition: &'a str, fold: &'a str) -> (&'a str, &'a str) {
    let fold = fold.rsplit(':').next().filter(|fold| !fold.is_empty());
    let fold = fold.unwrap_or("final");
    match partition {
        "validation" => ("val", fold),
        "final" => ("train", "final"),
        _ => (partition, fold),
    }
}

pub(super) fn place_of(row: &Row) -> (&str, &str) {
    place(&row.partition, &row.fold_id)
}

pub(super) fn in_scope(scope: &str, fold: &str, refit_context: bool) -> Result<bool> {
    Ok(match scope {
        "refit" => fold == "final",
        "average" => fold == "avg",
        // `fold0.inner.fold1` is a fold inside the first one, for the inputs of a stack.
        "cv" => {
            let outer = !["final", "avg", "w_avg"].contains(&fold) && !fold.contains(".inner.");
            outer && !refit_context
        }
        "all" => true,
        _ => return Err(format!("unknown scope `{scope}`")),
    })
}

/// Whether a larger score is better, by the metric definitions of DAG-ML.
pub(super) fn larger_is_better(metric: &str) -> Result<bool> {
    dag_ml_core::metrics::describe_score_metric(metric)
        .and_then(|known| known.objective)
        .map(|objective| objective == MetricObjective::Maximize)
        .ok_or_else(|| format!("metric `{metric}` gives no order"))
}

/// The steps before the model of a row, when the result records them.
pub(super) fn steps(view: &NativeResultsView, row: &Row) -> Option<String> {
    let steps = model(view, row)["steps"].as_array()?;
    let names = steps.iter().filter_map(|step| step["name"].as_str());
    let names = names.collect::<Vec<_>>().join(" > ");
    Some(if names.is_empty() {
        "none".into()
    } else {
        names
    })
}

/// Dataset, name and output of the model of a row.
fn identity(row: &Row) -> (&str, &str, Output<'_>) {
    (&row.dataset, &row.model_name, output(row))
}

fn is_class(row: &Row) -> bool {
    row.task_type.contains("class")
}

impl ChartOptions {
    /// Whether the option `dataset` is this one.
    pub(super) fn names_dataset(&self, name: &str) -> bool {
        let asked = self.dataset.as_ref();
        asked.is_some_and(|asked| asked.eq_ignore_ascii_case(name))
    }

    pub(super) fn keeps(&self, dataset: &str, model: &str) -> bool {
        let same = |asked: &Option<String>, name: &str| {
            asked
                .as_ref()
                .is_none_or(|asked| asked.eq_ignore_ascii_case(name))
        };
        same(&self.dataset, dataset) && same(&self.model, model)
    }

    pub(super) fn rank(&self) -> &str {
        self.rank_partition.as_deref().unwrap_or("val")
    }
}

impl Results {
    /// These rows and those of another run, whose nodes can have the same names.
    pub(super) fn with(mut self, mut other: Self, number: usize) -> Result<Self> {
        let own = |node: &str| format!("{node}.run{number}");
        for row in &mut other.view.predictions {
            let links = row.score_links.iter_mut();
            let links = links.flat_map(|links| [&mut links.train, &mut links.val, &mut links.test]);
            for link in links.flatten() {
                let node = own(link.report.producer_node.as_str());
                link.report.producer_node =
                    dag_ml_core::NodeId::new(node).map_err(|error| error.to_string())?;
            }
        }
        self.view.predictions.append(&mut other.view.predictions);
        let models = other.view.manifest["run"]["models"].take();
        for (node, model) in models.as_object().into_iter().flatten() {
            self.view.manifest["run"]["models"][own(node)] = model.clone();
        }
        let axes = &mut self.view.manifest["classification_axes"];
        let mut all = items(axes).to_vec();
        for axis in items(&other.view.manifest["classification_axes"]) {
            let mut axis = axis.clone();
            axis["producer_node"] = own(axis["producer_node"].as_str().unwrap_or_default()).into();
            all.push(axis);
        }
        *axes = all.into();
        Ok(self)
    }

    /// The scored rows, or with `by` the rows by sample in their place.
    pub(super) fn level(mut self, by: Option<&crate::results_read::Repetition>) -> Result<Self> {
        // The rows by sample of the run say how it joins them.
        if let Some(by) = by {
            self.view = by.view(&self.view)?;
        }
        let rows = &mut self.view.predictions;
        rows.retain(|row| row.aggregation.is_some() == by.is_some());
        for row in rows {
            row.fold_id = row.fold_id.trim_end_matches("_agg").into();
        }
        Ok(self)
    }

    pub(super) fn metric(&self, options: &ChartOptions) -> String {
        let class = self.view.predictions.iter().all(is_class);
        let default = if class { "balanced_accuracy" } else { "rmse" };
        let selection = [
            &self.view.score_set["selection_metric"],
            &self.view.manifest["run"]["metric"],
        ];
        let mut selection = selection.into_iter().filter_map(Value::as_str);
        options
            .metric
            .as_deref()
            .or(selection.find(|metric| !metric.is_empty()))
            .unwrap_or(default)
            .to_lowercase()
    }

    pub(super) fn score(&self, row: &Row, partition: &str, metric: &str) -> Option<f64> {
        if !self.reports.is_empty() {
            let (_, fold) = place_of(row);
            let key = [&row.variant_id, &row.model_name, fold, partition].map(str::to_owned);
            return self.reports.get(&key)?[metric].as_f64();
        }
        let own = match partition {
            _ if row.metric != metric => None,
            "train" => row.train_score,
            "val" => row.val_score,
            _ => row.test_score,
        };
        own.or_else(|| row.scores.get(partition)?[metric].as_f64())
    }

    /// Model and configuration names.
    pub(super) fn name(&self, variant: &str, model: &str, config: &str) -> [String; 2] {
        let known = self.names.get(&[variant, model].map(str::to_owned));
        known.cloned().unwrap_or([model.into(), config.into()])
    }

    /// Name a model by its operator, and a variant by its steps and the parameters it changes.
    fn name_variants(&mut self, outcome: &Value) {
        let short = |step: &Value| {
            let name = step["operator"].as_str().unwrap_or_default();
            name.rsplit(['.', ':'])
                .next()
                .unwrap_or_default()
                .to_owned()
        };
        let nodes = items(&outcome["effective_plan"]["graph_plan"]["graph"]["nodes"]);
        let records = items(&outcome["variant_records"]);
        for [variant, producer, ..] in self.reports.keys() {
            let record = records
                .iter()
                .find(|record| record["variant_id"] == variant.as_str());
            let choices = record.map_or(&[][..], |record| items(&record["choices"]));
            let mut steps = Vec::new();
            for (at, choice) in choices.iter().enumerate() {
                let changed = |(name, value): &(&String, &Value)| {
                    records
                        .iter()
                        .map(|other| &other["choices"][at])
                        .any(|other| {
                            other["operator"] == choice["operator"]
                                && other["params"][name] != **value
                        })
                };
                let params = choice["params"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter(changed);
                let params: Vec<String> = params.map(|(name, v)| format!("{name}={v}")).collect();
                let params = if params.is_empty() {
                    "".into()
                } else {
                    format!("({})", params.join(", "))
                };
                steps.push(short(choice) + &params);
            }
            let node = nodes.iter().find(|node| node["id"] == producer.as_str());
            if let Some(model) = node.or(choices.last()).map(short) {
                let config = if steps.is_empty() {
                    model.clone()
                } else {
                    steps.join(" > ")
                };
                self.names
                    .insert([variant.clone(), producer.clone()], [model, config]);
            }
        }
    }

    /// The best rows by the rank partition, one for each variant of each model. They come from the first
    /// partition and scope that has some, among those of the options or of the chart.
    fn best(
        &self,
        o: &ChartOptions,
        partitions: &[&str],
        scopes: &[&str],
        class: bool,
        k: usize,
    ) -> Result<Vec<&Row>> {
        let (metric, rank) = (self.metric(o), o.rank());
        let larger = larger_is_better(&metric)?;
        let scopes = o
            .scope
            .as_ref()
            .map_or(scopes.to_vec(), |scope| vec![scope]);
        for (partition, scope) in partitions
            .iter()
            .flat_map(|p| scopes.iter().map(move |s| (*p, *s)))
        {
            in_scope(scope, "", false)?;
            let mut found: Vec<(f64, &Row)> = Vec::new();
            for row in &self.view.predictions {
                let ((own, fold), [model, _]) = (
                    place_of(row),
                    self.name(&row.variant_id, &row.model_name, ""),
                );
                let score = self
                    .score(row, rank, &metric)
                    .map(|score| if larger { -score } else { score });
                // A refit model has no validation rows, so it needs no rank score.
                let score = score.or((fold == "final").then_some(f64::INFINITY));
                if let Some(score) = score.filter(|_| {
                    own == partition
                        && is_class(row) == class
                        && !row.y_true.is_empty()
                        && o.keeps(&row.dataset, &model)
                        && in_scope(scope, fold, !row.refit_context.is_empty()) == Ok(true)
                }) {
                    found.push((score, row));
                }
            }
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut seen = BTreeSet::new();
            found.retain(|(_, row)| seen.insert(identity(row)));
            if !found.is_empty() {
                return Ok(found.into_iter().take(k).map(|(_, row)| row).collect());
            }
        }
        let task = if class { "class" } else { "number" };
        Err(format!(
            "no {task} prediction with a {metric} score in {} [{}]",
            partitions.join("/"),
            scopes.join("/")
        ))
    }

    /// The name of the model and its scores. Models of the same name among those `shown` add
    /// what tells them apart: their dataset, steps, configuration or node.
    fn title(&self, row: &Row, shown: &[&Row], partitions: &[&str], metric: &str) -> String {
        let [model, config] = self.name(&row.variant_id, &row.model_name, &row.config_name);
        let same = shown.iter().filter(|other| other.model_name == model);
        let same: Vec<&Row> = same.copied().collect();
        // DAG-ML numbers the branches of a list, and their steps say more.
        let named = |name: &&str| !name.starts_with("branch_");
        let branch = |row: &Row| self::model(&self.view, row)["branch"].as_str();
        let marks: [&dyn Fn(&Row) -> String; 5] = [
            &|row| row.dataset.clone(),
            &|row| branch(row).filter(named).unwrap_or_default().to_owned(),
            &|row| steps(&self.view, row).unwrap_or_default(),
            &|row| row.config_name.clone(),
            &|row| node(row).unwrap_or_default().to_owned(),
        ];
        let distinct = |mark: &&&dyn Fn(&Row) -> String| {
            same.iter()
                .map(|row| mark(row))
                .collect::<BTreeSet<_>>()
                .len()
                == same.len()
        };
        let mut title = if !self.reports.is_empty() {
            config
        } else if same.len() == 1 {
            model
        } else {
            let mark = marks.iter().find(distinct).unwrap_or(&marks[4]);
            format!("{model} [{}]", mark(row))
        };
        for partition in partitions {
            if let Some(score) = self.score(row, partition, metric) {
                title += &format!(" | {metric} {score:.4} [{partition}]");
            }
        }
        title
    }

    /// Observed against predicted values (`fit`) and residuals (`rest`) of the best models.
    pub(super) fn models(&self, o: &ChartOptions, fit: bool, rest: bool) -> Result<Chart> {
        let (metric, k) = (
            self.metric(o),
            if fit && rest { o.k.unwrap_or(5) } else { 1 },
        );
        // A refitted model has test rows and no validation rows.
        let partitions = [o.rank(), "test", "train"];
        let best = self.best(o, &partitions, &["cv", "average", "refit"], false, k)?;
        let mut panels = Vec::new();
        for row in &best {
            let (mut observed, mut residuals, mut all) = (Vec::new(), Vec::new(), Vec::new());
            for partition in ["train", "val", "test"] {
                let same = |other: &&Row| {
                    place_of(other) == (partition, place_of(row).1)
                        && identity(other) == identity(row)
                };
                let rows = self.view.predictions.iter().filter(same);
                let Some(part) = rows.max_by_key(|other| other.y_true.len()) else {
                    continue;
                };
                let pairs = pairs(part);
                let x: Vec<f64> = pairs.iter().map(|pair| pair.0).collect();
                let y: Vec<f64> = pairs.iter().map(|pair| pair.1).collect();
                let names: Vec<String> = pairs.into_iter().map(|pair| pair.2).collect();
                let rest = y
                    .iter()
                    .zip(&x)
                    .map(|(predicted, observed)| predicted - observed);
                let color = if partition == "val" {
                    "validation"
                } else {
                    partition
                };
                residuals.push(series(
                    Marks::Points {
                        y: rest.collect(),
                        x: x.clone(),
                    },
                    color,
                    names.clone(),
                ));
                all.push([x.clone(), y.clone()]);
                observed.push(series(Marks::Points { x, y }, color, names));
            }
            let mut panel = |label: &str, mut points: Vec<Series>, x: Vec<f64>, y: [f64; 2]| {
                let y = vec![y.map(Some).to_vec()];
                points.push(series(
                    Marks::Lines { x, y, dashed: true },
                    "ideal",
                    vec!["ideal".into()],
                ));
                panels.push(Panel {
                    title: self.title(row, &best, &["train", "val", "test"], &metric),
                    x: axis("True values", None),
                    y: axis(label, None),
                    color_scale: None,
                    series: points,
                });
            };
            let (low, high) = range(all.iter().flatten().flatten().copied()).unwrap_or_default();
            if fit {
                panel("Predicted values", observed, vec![low, high], [low, high]);
            }
            let (low, high) =
                range(all.iter().flat_map(|part| part[0].clone())).unwrap_or_default();
            if rest {
                panel(
                    "Residuals (predicted - true)",
                    residuals,
                    vec![low, high],
                    [0.0, 0.0],
                );
            }
        }
        let title = match (fit, rest) {
            (true, true) => format!("Top {} models by {metric} [{}]", best.len(), o.rank()),
            (true, false) => "Observed and predicted values".into(),
            _ => "Residuals".into(),
        };
        Ok(figure(title, if fit && rest { 2 } else { 1 }, panels))
    }

    pub(super) fn confusion_matrix(&self, o: &ChartOptions) -> Result<Chart> {
        let shown = o
            .partition
            .as_deref()
            .map_or(vec!["test", "val", "train"], |p| vec![p]);
        let best = self.best(
            o,
            &shown,
            &["refit", "average", "cv"],
            true,
            o.k.unwrap_or(5),
        )?;
        let mut panels = Vec::new();
        for row in &best {
            let mut pairs = pairs(row);
            let observed: BTreeSet<u64> = pairs.iter().map(|pair| pair.0.to_bits()).collect();
            let shares = pairs.iter().all(|pair| (0.0..=1.0).contains(&pair.1));
            if observed.len() == 2 && shares && pairs.iter().any(|pair| pair.1.fract() != 0.0) {
                pairs
                    .iter_mut()
                    .for_each(|pair| pair.1 = f64::from(pair.1 > 0.5));
            }
            let mut codes: Vec<f64> = pairs.iter().flat_map(|pair| [pair.0, pair.1]).collect();
            codes.sort_by(f64::total_cmp);
            codes.dedup();
            let at = |code: f64| codes.partition_point(|other| *other < code);
            let mut counts = vec![vec![0; codes.len()]; codes.len()];
            pairs
                .iter()
                .for_each(|pair| counts[at(pair.0)][at(pair.1)] += 1);
            let axes = self.view.classification_axis(row);
            let classes = axes.map_or(strings(&self.classes), |axes| {
                [
                    strings(&axes["label_names"]),
                    strings(&axes["held_out_label_names"]),
                ]
                .concat()
            });
            let name = |code: &f64| {
                let known = classes
                    .get(*code as usize)
                    .filter(|_| *code >= 0.0 && code.fract() == 0.0);
                known.cloned().unwrap_or_else(|| code.to_string())
            };
            let names: Vec<String> = codes.iter().map(name).collect();
            let values: Vec<_> = counts
                .iter()
                .flatten()
                .map(|count| Some(f64::from(*count)))
                .collect();
            let texts = counts
                .iter()
                .map(|row| row.iter().map(i32::to_string).collect())
                .collect();
            let (partition, fold) = place_of(row);
            let mut title = self.title(row, &best, &[partition], &self.metric(o));
            if in_scope("cv", fold, false)? {
                title += &format!(" | {fold}");
            }
            panels.push(Panel {
                title,
                x: axis("Predicted label", Some(names.clone())),
                y: Axis {
                    reversed: true,
                    ..axis("True label", Some(names))
                },
                color_scale: Some(ColorScale {
                    label: "Samples".into(),
                    palette: Palette::Blues,
                    low: 0.0,
                    high: values.iter().flatten().copied().fold(0.0, f64::max),
                }),
                series: vec![Series {
                    marks: Marks::Cells { texts },
                    color: Color::Values(values),
                    names: Vec::new(),
                }],
            });
        }
        let title = format!("Confusion matrix [{}]", place_of(best[0]).0);
        Ok(figure(
            title,
            (panels.len() as f64).sqrt().ceil() as usize,
            panels,
        ))
    }
}

/// Observed value, predicted value and sample, for each observed target.
fn pairs(row: &Row) -> Vec<(f64, f64, String)> {
    let width = row
        .y_true_shape
        .get(1)
        .map_or(1, |width| (*width).max(1) as usize);
    let known = |at: &usize| row.y_true_mask.as_ref().is_none_or(|mask| mask[*at]);
    let name = |at: usize| {
        let id = row.sample_ids.as_ref().and_then(|ids| ids.get(at)).cloned();
        id.or_else(|| Some(row.sample_indices.get(at)?.to_string()))
            .unwrap_or_default()
    };
    let count = row.y_true.len().min(row.y_pred.len());
    (0..count)
        .filter(known)
        .map(|at| (row.y_true[at], row.y_pred[at], name(at / width)))
        .collect()
}
