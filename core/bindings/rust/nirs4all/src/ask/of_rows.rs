//! Questions on predictions: their scores, their charts, and the files of these. Each run keeps its
//! folds, its repetitions and its scans: a question on some rows leaves the others out of the
//! predictions, and is then answered as the one on all of them.
use dag_ml_results::store::{Basis, Column, Labels, Partition};
use dag_ml_results::table::{Answer, Table};
use serde_json::json;

use super::question::{Ask, Operation, PredictionsOf, Question};
use super::select::Selected;
use super::{ask, formats, predictions, Results, ScoreName};

pub fn ask_rows(
    results: &Results,
    question: &Question,
    rows: &PredictionsOf,
) -> Result<Answer, String> {
    match &question.ask {
        Ask::Predictions(_) | Ask::Models | Ask::Best | Ask::Folds => {
            return Err("ask the models, and not their predictions".into())
        }
        // It comes back here with the question of its content.
        Ask::Save(asked) => return formats::save(results, question, asked),
        Ask::Score {
            score: Some(score), ..
        } if score.contains('.') => {
            return Err(format!(
                "`{score}`: the predictions have their partition, so write the metric alone: `{}`",
                score.rsplit('.').next().unwrap_or_default()
            ));
        }
        _ => {}
    }
    let selected = Selected::of(results, &question.select)?;
    let names = rows.partition.as_ref().map(|names| names.to_vec());
    let partitions = match names.filter(|names| !names.is_empty()) {
        Some(names) => {
            let names = names.iter().map(|name| name.parse::<Partition>());
            names.collect::<Result<Vec<_>, _>>()?
        }
        None => vec![usual_score(&selected)?.partition],
    };
    let basis = match rows.predictor.as_deref() {
        None => Some(Basis::Pooled),
        Some("average") => Some(Basis::Average),
        Some("weighted_average") => Some(Basis::WeightedAverage),
        Some(_) => None,
    };
    // The scores of a whole partition are among those of the models.
    let all = basis.filter(|_| rows.conditions.is_empty());
    let all = all.filter(|basis| match &question.ask {
        Ask::Score { .. } | Ask::Scores { .. } => true,
        Ask::Chart { .. } => *basis == Basis::Pooled,
        Ask::Text => rows.partition.is_none() && rows.predictor.is_none(),
        _ => false,
    });
    if let Some(basis) = all {
        return of_partitions(results, &question.select, &question.ask, &partitions, basis);
    }
    let sealed = !matches!(question.ask, Ask::Score { .. } | Ask::Chart { .. });
    let (own, models) = predictions::kept(&selected, rows, &partitions, sealed)?;
    let mut select = vec![Operation::Get { models }];
    for operation in &question.select {
        match operation {
            Operation::ScoreOn(_) => select.push(operation.clone()),
            Operation::AverageScans(options) => {
                let mut options = options.clone();
                if basis.is_some_and(|basis| basis != Basis::Pooled) {
                    // The mean of the folds has one prediction for each sample: nothing to weigh.
                    options.weights = None;
                }
                select.push(Operation::AverageScans(options));
            }
            _ => {}
        }
    }
    of_partitions(&own, &select, &question.ask, &partitions, Basis::Pooled)
}

/// The answer on these partitions alone.
fn of_partitions(
    results: &Results,
    select: &[Operation],
    asked: &Ask,
    partitions: &[Partition],
    basis: Basis,
) -> Result<Answer, String> {
    let of_models = |asked: Ask| {
        let question = Question {
            select: select.to_vec(),
            predictions: None,
            ask: asked,
        };
        ask(results, &question)
    };
    match asked {
        Ask::Score { score, metric, .. } => {
            let [partition] = partitions else {
                return Err(
                    "a score is on one `partition`: `scores` has a line for each of several".into(),
                );
            };
            of_models(Ask::Score {
                score: score.clone(),
                partition: Some(match basis {
                    Basis::Pooled => partition.to_string(),
                    _ => format!("{partition}_{basis}"),
                }),
                metric: metric.clone(),
            })
        }
        Ask::Scores { .. } => {
            let mut answer = of_models(asked.clone())?;
            let names = partitions.iter().map(Partition::to_string);
            let names = names.collect::<Vec<_>>();
            for table in &mut answer.tables {
                keep(table, "partition", &names);
                keep(table, "basis", &[basis.to_string()]);
            }
            Ok(answer)
        }
        Ask::Chart {
            name,
            options,
            format,
        } => {
            let mut options = options.clone();
            let partitions = match partitions {
                [only] => json!(only),
                several => json!(several),
            };
            options.entry("partition".into()).or_insert(partitions);
            of_models(Ask::Chart {
                name: name.clone(),
                options,
                format: format.clone(),
            })
        }
        _ => of_models(asked.clone()),
    }
}

/// The score that chose the models: its partition is the one of the predictions that a question
/// does not name.
fn usual_score<'a>(selected: &'a Selected) -> Result<&'a ScoreName, String> {
    let place = selected.models.first().ok_or("no model is selected")?;
    Ok(selected.usual_score(*place))
}

/// Keep the lines whose cell in the column `name` is one of these.
fn keep(table: &mut Table, name: &str, texts: &[String]) {
    let Some((_, Column::Text(own))) = table.columns.iter().find(|(own, _)| own == name) else {
        return;
    };
    let is_kept = |code: &u32| *code != Labels::NONE && texts.contains(&own.values[*code as usize]);
    let rows = own.codes.iter().enumerate();
    let rows = rows.filter(|(_, code)| is_kept(code)).map(|(row, _)| row);
    let rows = rows.collect::<Vec<_>>();
    table.rows = rows.len();
    for (_, cells) in &mut table.columns {
        *cells = crate::given_results::taken(cells, &rows);
    }
}
