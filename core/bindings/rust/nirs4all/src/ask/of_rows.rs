//! Questions on predictions: their scores, their charts, and the files of these. Those of a whole
//! partition are answered by their model, whose scores know the folds. Some lines of them, or those
//! of one predictor, become results of their own.
use std::sync::Arc;

use dag_ml_results::store::{Basis, Column, Labels, Partition};
use dag_ml_results::table::{Answer, Table};
use serde_json::json;

use super::question::{Ask, OneOrMore, PredictionsOf, Question};
use super::select::Selected;
use super::{ask, predictions, Results, ScoreName};

pub fn ask_rows(
    results: &Results,
    question: &Question,
    rows: &PredictionsOf,
) -> Result<Answer, String> {
    let of_models = |ask: Ask| Question {
        select: question.select.clone(),
        predictions: None,
        ask,
    };
    if let Ask::Score {
        score: Some(score), ..
    } = &question.ask
    {
        if score.contains('.') {
            return Err(format!(
                "`{score}`: the predictions have their partition, so write the metric alone: `{}`",
                score.rsplit('.').next().unwrap_or_default()
            ));
        }
    }
    let selected = Selected::of(results, &question.select)?;
    let partition = match &rows.partition {
        Some(OneOrMore::One(name)) => Some(name.parse::<Partition>()?),
        Some(OneOrMore::More(names)) => match &names[..] {
            [only] => Some(only.parse()?),
            [] => Some(usual_score(&selected)?.partition),
            _ => None,
        },
        None => Some(usual_score(&selected)?.partition),
    };
    let basis = match rows.predictor.as_deref() {
        None => Some(Basis::Pooled),
        Some("average") => Some(Basis::Average),
        Some("weighted_average") => Some(Basis::WeightedAverage),
        Some(_) => None,
    };
    let whole = partition.zip(basis).filter(|_| rows.conditions.is_empty());
    match (&question.ask, whole) {
        (Ask::Predictions(_) | Ask::Models | Ask::Best | Ask::Folds, _) => {
            Err("ask the models, and not their predictions".into())
        }
        (Ask::Score { score, metric, .. }, Some((partition, basis))) => {
            let first = match basis {
                Basis::Pooled => partition.to_string(),
                _ => format!("{partition}_{basis}"),
            };
            let score = Ask::Score {
                score: score.clone(),
                partition: Some(first),
                metric: metric.clone(),
            };
            ask(results, &of_models(score))
        }
        (Ask::Scores { each }, Some((partition, basis))) => {
            let mut answer = ask(results, &of_models(Ask::Scores { each: each.clone() }))?;
            for table in &mut answer.tables {
                keep(table, "partition", &partition.to_string());
                keep(table, "basis", &basis.to_string());
            }
            Ok(answer)
        }
        (
            Ask::Chart {
                name,
                options,
                format,
            },
            Some((partition, Basis::Pooled)),
        ) => {
            let mut options = options.clone();
            options
                .entry("partition".into())
                .or_insert_with(|| json!(partition));
            ask(
                results,
                &of_models(Ask::Chart {
                    name: name.clone(),
                    options,
                    format: format.clone(),
                }),
            )
        }
        _ => {
            let long = PredictionsOf {
                layout: None,
                ..rows.clone()
            };
            let lines = predictions::predictions(&selected, &long)?;
            let label = |id: &str| {
                let mut models = selected.models.iter().map(|place| selected.model(*place));
                models
                    .find(|model| model.id == id)
                    .map(|model| model.name.clone())
            };
            let stores = crate::given_results::of_lines(lines, label)?;
            let own = Results {
                stores: stores.into_iter().map(Arc::new).collect(),
                call: None,
            };
            let question = Question {
                ask: question.ask.clone(),
                ..Question::default()
            };
            ask(&own, &question)
        }
    }
}

/// The score that chose the models: its partition is the one of the predictions that a question
/// does not name.
fn usual_score<'a>(selected: &'a Selected) -> Result<&'a ScoreName, String> {
    let place = selected.models.first().ok_or("no model is selected")?;
    Ok(selected.usual_score(*place))
}

/// Keep the lines whose cell in the column `name` is `text`.
fn keep(table: &mut Table, name: &str, text: &str) {
    let Some((_, Column::Text(own))) = table.columns.iter().find(|(own, _)| own == name) else {
        return;
    };
    let is_kept = |code: &u32| *code != Labels::NONE && own.values[*code as usize] == text;
    let rows = own
        .codes
        .iter()
        .enumerate()
        .filter(|(_, code)| is_kept(code));
    let rows = rows.map(|(row, _)| row).collect::<Vec<_>>();
    table.rows = rows.len();
    for (_, cells) in &mut table.columns {
        *cells = crate::given_results::taken(cells, &rows);
    }
}
