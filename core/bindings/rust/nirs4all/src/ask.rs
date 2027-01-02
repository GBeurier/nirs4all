//! Questions on results: a selection of models, then one question on them. Every language sends
//! the same small record and gets the same tables.
use std::sync::Arc;

pub(crate) use dag_ml_results::common;
pub(crate) use dag_ml_results::names::ScoreName;
pub(crate) use dag_ml_results::read::{JoinBy, Joining, Reader, Rows, Scans, Wanted};
pub(crate) use dag_ml_results::store::ScanMethod;
use dag_ml_results::store::{RunStore, Selection};
use dag_ml_results::table::Answer;
pub(crate) use index::refit;
pub(crate) use select::{failure, OUTLIER_LEVEL};
use serde::{Deserialize, Serialize};

mod charts;
mod compare;
mod consensus;
mod formats;
mod index;
mod models;
mod of_rows;
mod predictions;
pub mod question;
mod ranking;
mod report;
#[cfg(test)]
#[path = "ask/run_tests.rs"]
mod run_tests;
mod select;
mod summary;
mod table;
#[cfg(test)]
mod tests;

/// The bytes of an answer, the same for every language.
pub use dag_ml_results::frame::{read_frame, write_frame as frame};
pub use question::{Ask, Operation, Question};
use ranking::{rank, Order};
use select::{Place, Selected};

/// What a language holds: the stores of one answer of `run`, of a workspace or of a file.
#[derive(Clone, Default)]
pub struct Results {
    pub stores: Vec<Arc<RunStore>>,
    /// The choice between the runs of one call of `run`. Results that are put together later have
    /// none.
    pub call: Option<CallSelection>,
    /// What the call says beside the warnings of its runs: the recipes that failed.
    pub warnings: Vec<String>,
}

/// The choice of one call of `run` between its runs. Each run keeps its own choice.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallSelection {
    /// The score that ranks: `cv.rmse`.
    pub score: String,
    /// The best model of each run, best first.
    pub ranked: Vec<RankedRun>,
    /// Those that the choice left out, with the reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRun>,
    pub chosen: String,
    /// The model that predicts. Another one than `chosen` when the refit of that one failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RankedRun {
    pub run: String,
    /// The id of its best model.
    pub model: String,
    /// On the rows in common.
    pub value: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExcludedRun {
    pub run: String,
    pub model: String,
    pub reason: String,
}

impl Results {
    /// The answer of one call of `run`, with its choice between the runs when they compare.
    pub fn of_call(stores: Vec<Arc<RunStore>>) -> Self {
        let mut results = Self {
            stores,
            ..Self::default()
        };
        if results.stores.len() > 1 {
            results.call = CallSelection::of(&results).ok();
        }
        results
    }
}

impl CallSelection {
    /// Rank the best models of runs on one dataset with one criterion. The error says why they
    /// have no single order.
    pub fn of(results: &Results) -> Result<Self, String> {
        let of_runs = |model: fn(&Selection) -> Option<u32>| {
            let stores = results.stores.iter().enumerate();
            let models = stores.filter_map(|(store, run)| {
                let model = model(run.selection.as_ref()?)?;
                Some(Place { store, model })
            });
            let mut selected = Selected::of(results, &[])?;
            selected.models = models.collect();
            let ranking = rank(&selected, &Order::default())?;
            let [group] = &ranking.groups[..] else {
                return Err("the runs have no single ranking".to_owned());
            };
            Ok::<_, String>(group.clone())
        };
        let ids = |place: Place| {
            let store = &results.stores[place.store];
            (
                store.run.id.clone(),
                store.models[place.model as usize].id.clone(),
            )
        };
        let chosen = of_runs(|selection| selection.chosen)?;
        let first = chosen.ranked.first().ok_or("no run has a score")?.place;
        let refitted = of_runs(|selection| selection.effective).ok();
        // The refit of the chosen model failed: the best of those that can predict.
        let of_first = results.stores[first.store].selection.as_ref();
        let effective = match of_first.and_then(|selection| selection.effective) {
            Some(model) if model == first.model => Some(first),
            _ => refitted.and_then(|group| Some(group.ranked.first()?.place)),
        };
        let ranked = chosen.ranked.iter().map(|one| {
            let (run, model) = ids(one.place);
            RankedRun {
                run,
                model,
                value: one.value,
            }
        });
        let excluded = chosen.excluded.iter().map(|one| {
            let (run, model) = ids(one.place);
            ExcludedRun {
                run,
                model,
                reason: one.reason.clone(),
            }
        });
        Ok(Self {
            score: chosen.score.to_string(),
            ranked: ranked.collect(),
            excluded: excluded.collect(),
            chosen: ids(first).1,
            effective: effective.map(|place| ids(place).1),
        })
    }
}

/// Answer a question.
pub fn ask(results: &Results, question: &Question) -> Result<Answer, String> {
    if let Some(rows) = &question.predictions {
        return of_rows::ask_rows(results, question, rows);
    }
    let mut selected = Selected::of(results, &question.select)?;
    if let Ask::Chart { name, .. } = &question.ask {
        // The branches of a stack are in the models that it reads.
        if name == "branch_summary" {
            selected.take_branches();
        }
    }
    let selected = &selected;
    match &question.ask {
        Ask::Table(asked) => table::table(selected, asked),
        Ask::Models => Ok(models::models(selected)),
        Ask::Best => models::best(selected),
        Ask::Score {
            score,
            partition,
            metric,
        } => models::score(
            selected,
            score.as_deref(),
            partition.as_deref(),
            metric.as_ref(),
        ),
        Ask::Scores { each } => models::scores(selected, each.as_ref()),
        Ask::Folds => models::folds(selected),
        Ask::Predictions(asked) => predictions::predictions(selected, asked),
        Ask::SampleErrors { partition } => {
            predictions::sample_errors(selected, partition.as_deref())
        }
        Ask::Compare(asked) => compare::compare(selected, asked),
        Ask::Summary(asked) => summary::summary(selected, asked),
        Ask::Consensus { by, over, method } => {
            consensus::consensus(selected, by.as_deref(), over.as_deref(), method.as_deref())
        }
        Ask::Report { vocabulary } => report::report(selected, vocabulary.as_deref()),
        Ask::TopPreprocessings { n, by, exclude } => {
            report::top_preprocessings(selected, *n, by.as_deref(), exclude.as_ref())
        }
        Ask::Chart {
            name,
            options,
            format,
        } => charts::chart(selected, name, options, format.as_deref()),
        Ask::Save(asked) => formats::save(results, question, asked),
        Ask::Runs => Ok(models::runs(selected)),
        Ask::Datasets => Ok(models::datasets(selected)),
        Ask::Failures => Ok(models::failures(selected)),
        Ask::Searches => Ok(models::searches(selected)),
        Ask::Choices => Ok(models::choices(selected)),
        Ask::FoldSamples => Ok(models::fold_samples(selected)),
        Ask::Timings => Ok(models::timings(selected)),
        Ask::Provenance => Ok(models::provenance(selected)),
        Ask::Facts => Ok(models::facts(selected)),
        Ask::Validate { threshold } => models::validate(selected, *threshold),
        Ask::Text => report::text(selected),
    }
}

/// A question as a language sends it.
pub fn ask_json(results: &Results, question: &str) -> Result<Answer, String> {
    let question =
        serde_json::from_str(question).map_err(|error| format!("the question: {error}"))?;
    ask(results, &question)
}
