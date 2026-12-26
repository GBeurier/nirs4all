//! `auto_transfer_preproc`: choose the steps that bring the spectra of another instrument,
//! the test rows, close to those of the training rows. Methods gives the numbers
//! (`utilities.transfer_metrics`), and the choice reads no target, neither of the training
//! nor of the test rows. It is made once, before the folds: the recipe that runs, and that
//! the model keeps, has the chosen steps in place of `auto_transfer_preproc`. With several
//! steps to compare (`top_k`), the cross-validation of the recipe chooses between them.
use std::collections::BTreeMap;
use std::path::Path;

use dag_ml_core::runtime::NumericMatrix;
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::methods::apply_steps;

const STEP: &str = "auto_transfer_preproc";
const METRICS: &str = "utilities.transfer_metrics";
const MEASURES: [&str; 9] = [
    "centroid_distance",
    "cka_similarity",
    "covariance_similarity",
    "grassmann_distance",
    "rv_coefficient",
    "procrustes_disparity",
    "spread_distance",
    "evr_source",
    "evr_target",
];
/// Below this, a distance or a share of variance is nothing.
const NOTHING: f64 = 1e-10;

/// The part of each measure in the score. They need not have the sum 1.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Weights {
    /// The two centers come closer.
    centroid: f64,
    /// The two covariances are alike.
    covariance: f64,
    /// The two spreads come closer.
    spread: f64,
    /// The first components keep their share of the variance of the training rows.
    evr: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            centroid: 0.4,
            covariance: 0.3,
            spread: 0.2,
            evr: 0.1,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Options {
    /// The candidates: steps, lists of steps, or a generator of them.
    preprocessing_spec: Option<Value>,
    /// Longest chain made of the best candidates.
    depth: usize,
    /// Number of the best candidates that make these chains.
    keep: usize,
    /// Number of chains given to the recipe.
    top_k: usize,
    /// Give the `top_k` chains together, side by side, in place of comparing them.
    merge: bool,
    n_components: usize,
    weights: Weights,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            preprocessing_spec: None,
            depth: 1,
            keep: 5,
            top_k: 1,
            merge: false,
            n_components: 10,
            weights: Weights::default(),
        }
    }
}

/// The candidates when the recipe names none. One that needs more columns is left out.
fn default_candidates() -> Vec<Value> {
    let step = |method: &str, params: Value| json!({"class": format!("n4m:preprocessing.{method}"), "params": params});
    let savgol = |window: u8, deriv: u8| {
        let params =
            json!({"window_length": window, "polyorder": 3, "deriv": deriv, "mode": "interp"});
        step("derivatives.savitzky_golay", params)
    };
    vec![
        step("scatter.snv", json!({})),
        step("scatter.robust_snv", json!({})),
        step("scatter.msc", json!({})),
        step("scatter.emsc", json!({})),
        step("scatter.area_normalization", json!({})),
        step("baselines.detrend", json!({})),
        step("derivatives.first_derivative", json!({})),
        step("derivatives.second_derivative", json!({})),
        savgol(11, 0),
        savgol(15, 0),
        savgol(11, 1),
        savgol(15, 1),
        savgol(11, 2),
        step("smoothing.gaussian", json!({"order": 1, "sigma": 2})),
        step("smoothing.gaussian", json!({"order": 2, "sigma": 2})),
        step("wavelets.haar", json!({})),
        step("wavelets.wavelet", json!({"family": "sym4"})),
        step("wavelets.wavelet", json!({"family": "coif1"})),
    ]
}

/// The steps of a candidate, one after the other. An empty step does nothing.
fn chain(candidate: &Value) -> Vec<Value> {
    match candidate {
        Value::Null => Vec::new(),
        Value::Array(steps) => steps.iter().flat_map(chain).collect(),
        Value::String(class) => vec![json!({"class": class})],
        step => vec![step.clone()],
    }
}

fn candidates(given: &Value) -> Result<Vec<Vec<Value>>, String> {
    let given = match given {
        Value::Array(items) => items.clone(),
        one => vec![one.clone()],
    };
    let mut chains = Vec::new();
    for item in given {
        let request = json!({"template": item, "recipe": true}).to_string();
        let page = crate::generation::expand_recipe_json(&request)?;
        let page: Value = serde_json::from_str(&page).map_err(|error| error.to_string())?;
        let variants = page["variants"].as_array().into_iter().flatten();
        chains.extend(variants.map(|variant| chain(&variant["value"])));
    }
    Ok(chains)
}

/// The measures of Methods between the training rows and the test rows.
fn measure(
    train: &NumericMatrix,
    test: &NumericMatrix,
    options: &Options,
) -> Result<BTreeMap<String, f64>, String> {
    let error = |error: n4m::Error| error.to_string();
    fn view(x: &NumericMatrix) -> Result<n4m::MatrixRef<'_>, String> {
        n4m::MatrixRef::row_major(&x.values, x.rows, x.cols).map_err(|error| error.to_string())
    }
    let context = n4m::Context::new().map_err(error)?;
    let mut params = n4m::roles::Params::new(&context, METRICS).map_err(error)?;
    let components = n4m::roles::ParamValue::Int(options.n_components as i64);
    params.set("n_components", &components).map_err(error)?;
    // It describes a projection and has no part in the score.
    let trust = n4m::roles::ParamValue::Bool(false);
    params.set("compute_trust", &trust).map_err(error)?;
    let inputs = crate::methods::NativeInputs {
        target: Some(view(test)?),
        ..Default::default()
    };
    let inputs = inputs.bind(view(train)?);
    let result =
        n4m::roles::run_procedure(&context, METRICS, Some(&params), &inputs).map_err(error)?;
    let read = |name: &str| Ok((name.to_owned(), result.scalar(name).map_err(error)?));
    MEASURES.into_iter().map(read).collect()
}

/// Higher is better; the raw spectra have about the weight of `covariance` times their own
/// likeness, and the one of `evr`. A distance counts by the part of it that the steps
/// remove, from -1 to 1. None when a measure is not finite.
fn score(
    own: &BTreeMap<String, f64>,
    raw: &BTreeMap<String, f64>,
    weights: &Weights,
) -> Option<f64> {
    let read = |from: &BTreeMap<String, f64>, name: &str| {
        from.get(name).copied().filter(|value| value.is_finite())
    };
    let removed = |name: &str| {
        let (own, raw) = (read(own, name)?, read(raw, name)?);
        Some(match raw < NOTHING {
            true => -own.min(1.0),
            false => ((raw - own) / raw).clamp(-1.0, 1.0),
        })
    };
    let (evr, raw_evr) = (read(own, "evr_source")?, read(raw, "evr_source")?);
    let kept = if raw_evr < NOTHING {
        0.0
    } else {
        (evr / raw_evr).min(1.0)
    };
    let alike = read(own, "covariance_similarity").unwrap_or_default();
    Some(
        weights.centroid * removed("centroid_distance")?
            + weights.covariance * alike
            + weights.spread * removed("spread_distance")?
            + weights.evr * kept,
    )
}

struct Ranked {
    steps: Vec<Value>,
    score: f64,
    measures: BTreeMap<String, f64>,
}

/// The rows of a partition of the source, without a target.
fn rows(record: &Value, source: &Value, partition: &str) -> Result<NumericMatrix, String> {
    let partitions = record["dataset"]["partitions"]["values"].as_array();
    let is = |row: usize| match partitions {
        Some(partitions) => partitions.get(row).is_some_and(|value| value == partition),
        None => partition == "train",
    };
    let values = source["array"]["values"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate();
    let kept = values
        .filter(|(row, _)| is(*row))
        .map(|(_, row)| row.clone());
    let kept: Vec<Vec<f64>> = serde_json::from_value(kept.collect()).map_err(|_| {
        format!("`{STEP}` needs spectra with the same columns in every row and no empty cell")
    })?;
    Ok(NumericMatrix {
        rows: kept.len(),
        cols: kept.first().map_or(0, Vec::len),
        values: kept.concat(),
    })
}

pub(super) struct Choice {
    /// What was compared, for the metadata of the run.
    pub record: Value,
    pub warnings: Vec<String>,
}

/// The steps of a recipe that is a list, or has the list in `pipeline`.
fn steps(dsl: &mut Value) -> Option<&mut Vec<Value>> {
    match dsl {
        Value::Array(steps) => Some(steps),
        dsl => dsl.get_mut("pipeline")?.as_array_mut(),
    }
}

/// Whether the recipe has the step, wherever a branch or a generator put it.
fn holds(recipe: &Value) -> bool {
    match recipe {
        Value::Object(fields) => fields.contains_key(STEP) || fields.values().any(holds),
        Value::Array(items) => items.iter().any(holds),
        _ => false,
    }
}

/// Replace the step `auto_transfer_preproc` of the recipe by the steps that it chooses.
pub(super) fn choose(
    dsl: &mut Value,
    dataset: &Value,
    source_id: &str,
    library: &Path,
) -> Result<Option<Choice>, String> {
    if !holds(dsl) {
        return Ok(None);
    }
    let own = |step: &Value| step.get(STEP).is_some();
    let list = steps(dsl).filter(|list| list.iter().filter(|step| own(step)).count() == 1);
    let Some((list, at)) = list.and_then(|list| list.iter().position(own).map(|at| (list, at)))
    else {
        return Err(format!(
            "`{STEP}` is one step of the pipeline itself, not of a branch or of a generator"
        ));
    };
    let options = match &list[at][STEP] {
        Value::Null => json!({}),
        options => options.clone(),
    };
    let options: Options =
        serde_json::from_value(options).map_err(|error| format!("`{STEP}`: {error}"))?;
    if [
        options.depth,
        options.keep,
        options.top_k,
        options.n_components,
    ]
    .contains(&0)
    {
        return Err(format!(
            "`{STEP}`: `depth`, `keep`, `top_k` and `n_components` start at 1"
        ));
    }
    // The candidates are compared after the steps before them.
    let mut before = Vec::new();
    for step in &list[..at] {
        let fields = step.as_object();
        if step.is_null()
            || fields.is_some_and(|f| f.contains_key("split") || f.contains_key("y_processing"))
        {
            continue;
        }
        if step.is_string() || step.is_array() || step["class"].is_string() {
            before.extend(chain(step));
        } else {
            return Err(format!(
                "`{STEP}` compares its candidates after plain steps only; write it before {step}"
            ));
        }
    }

    let record = io::normalize_dataset(dataset)?;
    let sources = record["dataset"]["sources"].as_array();
    let sources = sources
        .into_iter()
        .flatten()
        .filter(|source| source_id.is_empty() || source["name"] == source_id);
    let sources = sources.collect::<Vec<_>>();
    let [source] = sources.as_slice() else {
        return Err(format!(
            "`{STEP}` compares the rows of one source; name the source to read with `source_id`"
        ));
    };
    let (train, test) = (
        rows(&record, source, "train")?,
        rows(&record, source, "test")?,
    );
    if train.rows < 2 || test.rows < 2 {
        return Err(format!(
            "`{STEP}` compares the training rows with the test rows, which come from the other instrument, and needs two of each; this dataset has {} and {}",
            train.rows, test.rows
        ));
    }
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let applied = |steps: &[Value], train: &NumericMatrix, test: &NumericMatrix| {
        apply_steps(steps, train, test).map_err(|error| error.to_string())
    };
    let (train, test) = applied(&before, &train, &test)?;
    let raw = measure(&train, &test, &options)?;

    let mut warnings = Vec::new();
    let mut ranking: Vec<Ranked> = Vec::new();
    let try_chain = |steps: Vec<Value>| -> Result<Ranked, String> {
        let (train, test) = applied(&steps, &train, &test)?;
        let measures = measure(&train, &test, &options)?;
        let score =
            score(&measures, &raw, &options.weights).ok_or("a measure of it is not finite")?;
        Ok(Ranked {
            steps,
            score,
            measures,
        })
    };
    let given = options.preprocessing_spec.as_ref();
    let mut first = given.map_or_else(
        || Ok(default_candidates().iter().map(chain).collect()),
        candidates,
    )?;
    // No step at all is always a candidate.
    first.retain(|steps| !steps.is_empty());
    first.push(Vec::new());
    for steps in first {
        let name = json!(steps);
        match try_chain(steps) {
            Ok(ranked) => ranking.push(ranked),
            Err(reason) if given.is_none() => {
                warnings.push(format!("`{STEP}` leaves out the candidate {name}: {reason}"));
            }
            Err(reason) => {
                return Err(format!(
                    "`{STEP}` cannot compare the candidate {name}: {reason}; change it or take it out of `preprocessing_spec`"
                ))
            }
        }
    }
    let sort = |ranking: &mut Vec<Ranked>| ranking.sort_by(|a, b| b.score.total_cmp(&a.score));
    sort(&mut ranking);
    let best = ranking
        .iter()
        .filter(|ranked| !ranked.steps.is_empty())
        .take(options.keep);
    let best = best.map(|ranked| ranked.steps.clone()).collect::<Vec<_>>();
    let mut longest = best.clone();
    for _ in 1..options.depth {
        let mut longer = Vec::new();
        for start in &longest {
            for next in best
                .iter()
                .filter(|next| !next.iter().all(|step| start.contains(step)))
            {
                let steps = [start.clone(), next.clone()].concat();
                // A candidate that a chain cannot take, as a window after a wavelet, is no chain.
                if let Ok(ranked) = try_chain(steps.clone()) {
                    ranking.push(ranked);
                    longer.push(steps);
                }
            }
        }
        longest = longer;
    }
    sort(&mut ranking);

    let chosen = ranking
        .iter()
        .take(options.top_k)
        .map(|ranked| &ranked.steps)
        .collect::<Vec<_>>();
    let new = match chosen.as_slice() {
        [steps] => (*steps).clone(),
        _ if options.merge => vec![json!({"branch": chosen}), json!({"merge": "features"})],
        _ => vec![json!({"_or_": chosen})],
    };
    let described = ranking.iter().map(
        |ranked| json!({"steps": ranked.steps, "score": ranked.score, "measures": ranked.measures}),
    );
    let record = json!({
        "n_train": train.rows, "n_test": test.rows, "raw": raw,
        "chosen": chosen, "ranking": described.collect::<Vec<_>>(),
    });
    list.splice(at..=at, new);
    Ok(Some(Choice { record, warnings }))
}

/// Compare the candidates alone, without a run: `dataset`, `options` of the step and the
/// name of a source in `source_id`. The answer also has the steps to write in a recipe.
#[cfg(not(target_arch = "wasm32"))]
pub fn transfer_choice(request: &Value, library: &Path) -> Result<Value, String> {
    let mut keys = request
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, _)| key);
    if let Some(key) = keys.find(|key| !["dataset", "options", "source_id"].contains(&key.as_str()))
    {
        return Err(format!(
            "transfer-choice takes `dataset`, `options` and `source_id`, not `{key}`"
        ));
    }
    let mut steps = json!([{STEP: request["options"]}]);
    let source_id = request["source_id"].as_str().unwrap_or_default();
    let choice = choose(&mut steps, &request["dataset"], source_id, library)?;
    let Choice {
        mut record,
        warnings,
    } = choice.ok_or("no step to choose")?;
    record["pipeline"] = steps;
    record["warnings"] = json!(warnings);
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measures(centroid: f64, spread: f64, evr: f64) -> BTreeMap<String, f64> {
        let names = ["centroid_distance", "spread_distance", "evr_source"];
        let values = names.map(String::from).into_iter();
        values.zip([centroid, spread, evr]).collect()
    }

    /// A distance counts by the part that the steps remove, and the variance by the part kept.
    #[test]
    fn each_measure_is_compared_with_the_one_of_the_raw_spectra() {
        let raw = measures(4.0, 2.0, 0.8);
        let only = |centroid, spread, evr| Weights {
            centroid,
            spread,
            evr,
            covariance: 0.0,
        };
        for (distance, expected) in [
            (0.0, 1.0),
            (0.5, 0.75),
            (2.0, 0.0),
            (4.0, -1.0),
            (9.0, -1.0),
        ] {
            let own = measures(4.0, distance, 0.8);
            assert_eq!(score(&own, &raw, &only(0.0, 1.0, 0.0)), Some(expected));
            let own = measures(2.0 * distance, 2.0, 0.8);
            assert_eq!(score(&own, &raw, &only(1.0, 0.0, 0.0)), Some(expected));
        }
        for (evr, expected) in [(0.0, 0.0), (0.4, 0.5), (0.8, 1.0), (1.0, 1.0)] {
            let own = measures(4.0, 2.0, evr);
            assert_eq!(score(&own, &raw, &only(0.0, 0.0, 1.0)), Some(expected));
        }
        let unknown = measures(f64::NAN, 2.0, 0.8);
        assert_eq!(score(&unknown, &raw, &Weights::default()), None);
    }
}
