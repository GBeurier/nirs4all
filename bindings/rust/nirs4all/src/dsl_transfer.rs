//! `auto_transfer_preproc`: choose the steps that bring the spectra of another instrument,
//! the test rows, close to those of the training rows. Methods makes the longer chains and
//! ranks them; Core fits each one. The choice reads no target, neither of the training nor
//! of the test rows. It is made once, before the folds: the recipe that runs, and that the
//! model keeps, has the chosen steps in place of `auto_transfer_preproc`. With several
//! steps to compare (`top_k`), the cross-validation of the recipe chooses between them.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::runtime::NumericMatrix;
use dag_ml_core::DslTransferStep;
use n4m::transfer::{default_candidates, Measures, TransferChoiceOptions, MEASURE_NAMES};
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::methods::apply_steps;

const STEP: &str = "auto_transfer_preproc";
/// Steps that read the same spectra, with their columns side by side.
const TOGETHER: &str = "concat_transform";

/// The part of each measure in the score, by its name in the recipe. They need not have the
/// sum 1. Methods has the default of each one.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Weights {
    /// The two centers come closer.
    centroid: Option<f64>,
    /// The two covariances are alike.
    covariance: Option<f64>,
    /// The two spreads come closer.
    spread: Option<f64>,
    /// The first components keep their share of the variance of the training rows.
    evr: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Options {
    /// The candidates: steps, lists of steps, or a generator of them.
    preprocessing_spec: Option<Value>,
    /// Longest chain made of the best candidates.
    depth: Option<i64>,
    /// Number of the best candidates that make these chains.
    keep: Option<i64>,
    /// Largest number of chains given to the recipe. The measures of the spectra can prefer steps
    /// that remove the signal of the target; the folds see it, so they compare three by default.
    top_k: usize,
    /// Give the `top_k` chains together, side by side, in place of comparing them.
    merge: bool,
    n_components: Option<i64>,
    weights: Weights,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            preprocessing_spec: None,
            depth: None,
            keep: None,
            top_k: 3,
            merge: false,
            n_components: None,
            weights: Weights::default(),
        }
    }
}

impl Options {
    fn settings(&self) -> Result<TransferChoiceOptions, n4m::Error> {
        let mut settings = TransferChoiceOptions::new()?;
        for (given, setting) in [
            (self.n_components, &mut settings.n_components),
            (self.depth, &mut settings.depth),
            (self.keep, &mut settings.keep),
        ] {
            *setting = given.unwrap_or(*setting);
        }
        let weights = &self.weights;
        for (given, setting) in [
            (weights.centroid, &mut settings.centroid_weight),
            (weights.covariance, &mut settings.covariance_weight),
            (weights.spread, &mut settings.spread_weight),
            (weights.evr, &mut settings.evr_weight),
        ] {
            *setting = given.unwrap_or(*setting);
        }
        Ok(settings)
    }
}

/// The candidates of Methods, when the recipe names none.
fn usual(context: &n4m::Context) -> Result<Vec<Vec<Value>>, String> {
    let step = |text: String| {
        let step: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
        let class = format!("n4m:{}", step["method_id"].as_str().unwrap_or_default());
        Ok(vec![json!({"class": class, "params": step["params"]})])
    };
    let texts = default_candidates(context).map_err(|error| error.to_string())?;
    texts.into_iter().map(step).collect()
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

/// A chain with the names that the results show. An empty chain reads the spectra as they are.
fn chain_text(chain: &[Value]) -> String {
    let names = names(chain);
    match names.is_empty() {
        true => "no step".to_owned(),
        false => format!("`{names}`"),
    }
}

fn names(chain: &[Value]) -> String {
    let names = chain.iter().map(|step| match step[TOGETHER].as_array() {
        Some(parts) => {
            let parts = parts.iter().map(|part| names(&self::chain(part)));
            parts.collect::<Vec<_>>().join("+")
        }
        None => {
            let class = step["class"].as_str().unwrap_or_default();
            let name = class.rsplit(['.', ':']).next();
            name.unwrap_or_default().to_owned()
        }
    });
    names.collect::<Vec<_>>().join(">")
}

/// `steps` fitted on the first rows and applied to both.
fn applied(
    steps: &[Value],
    train: &NumericMatrix,
    test: &NumericMatrix,
) -> Result<(NumericMatrix, NumericMatrix), String> {
    let mut rows = (train.clone(), test.clone());
    for step in steps {
        rows = match step[TOGETHER].as_array() {
            None => {
                let step = std::slice::from_ref(step);
                apply_steps(step, &rows.0, &rows.1).map_err(|error| error.to_string())?
            }
            Some(parts) => {
                let parts = parts.iter();
                let parts = parts.map(|part| applied(&chain(part), &rows.0, &rows.1));
                let (train, test): (Vec<_>, Vec<_>) =
                    parts.collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
                (beside(&train), beside(&test))
            }
        };
    }
    Ok(rows)
}

/// The columns of all the parts, row by row.
fn beside(parts: &[NumericMatrix]) -> NumericMatrix {
    let rows = parts.first().map_or(0, |part| part.rows);
    let row = |row| {
        let parts = parts.iter();
        parts.flat_map(move |part| &part.values[row * part.cols..(row + 1) * part.cols])
    };
    NumericMatrix {
        rows,
        cols: parts.iter().map(|part| part.cols).sum(),
        values: (0..rows).flat_map(row).copied().collect(),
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
        // `pick` chooses steps that read the same spectra, and `arrange` steps in their order.
        chains.extend(variants.map(|variant| match variant["value"].as_array() {
            Some(picked) if picked.len() > 1 && !item["pick"].is_null() => {
                vec![json!({TOGETHER: picked})]
            }
            _ => chain(&variant["value"]),
        }));
    }
    Ok(chains)
}

fn view(x: &NumericMatrix) -> Result<n4m::MatrixRef<'_>, n4m::Error> {
    n4m::MatrixRef::row_major(&x.values, x.rows, x.cols)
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
        .filter(|(row, _)| is(*row) && record["copy_of"][*row].is_null())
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
    /// The steps to write in the recipe.
    pub steps: Vec<Value>,
    /// The chosen chains for a reader: `snv>detrend`, `msc`, no step.
    pub chosen: String,
    /// What was compared, for the metadata of the run.
    pub record: Value,
    pub warnings: Vec<String>,
}

/// Compare the steps that can take the place of `auto_transfer_preproc`. `read` gives the sources
/// that the models read, or nothing for a recipe that the run refuses with its reason.
pub(super) fn choose(
    asked: &DslTransferStep,
    dataset: &Value,
    source_id: &str,
    library: &Path,
    read: &dyn Fn(&[String]) -> BTreeSet<String>,
) -> Result<Choice, String> {
    let options = match &asked.options {
        Value::Null => json!({}),
        options => options.clone(),
    };
    let options: Options =
        serde_json::from_value(options).map_err(|error| format!("`{STEP}`: {error}"))?;
    if options.top_k == 0 {
        return Err(format!("`{STEP}`: `top_k` starts at 1"));
    }
    let record = io::normalize_dataset(dataset)?;
    let sources = record["dataset"]["sources"].as_array();
    let sources = sources
        .into_iter()
        .flatten()
        .filter(|source| source_id.is_empty() || source["name"] == source_id)
        .collect::<Vec<_>>();
    let names = sources.iter().filter_map(|source| source["name"].as_str());
    let names = names.map(str::to_owned).collect::<Vec<_>>();
    let read = read(&names);
    let is_read = |source: &&Value| {
        let name = source["name"].as_str();
        name.is_some_and(|name| read.contains(name))
    };
    let sources = sources.into_iter().filter(is_read);
    let sources = sources.map(|source| {
        Ok((
            rows(&record, source, "train")?,
            rows(&record, source, "test")?,
        ))
    });
    let sources = sources.collect::<Result<Vec<_>, String>>()?;
    let Some((train, test)) = sources.first() else {
        return Err(format!("`{STEP}`: the dataset has no source {source_id:?}"));
    };
    if train.rows < 2 || test.rows < 2 {
        return Err(format!(
            "`{STEP}` compares the training rows with the test rows, which come from the other instrument, and needs two of each; this dataset has {} and {}",
            train.rows, test.rows
        ));
    }
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    // The candidates are compared after the steps before them. As in the run, they change each
    // source, and each view of `feature_augmentation`, alone.
    let views = sources.iter().flat_map(|(train, test)| {
        asked.views.iter().map(move |steps| {
            let steps = steps.iter().flat_map(chain).collect::<Vec<_>>();
            applied(&steps, train, test)
        })
    });
    let views = views.collect::<Result<Vec<_>, _>>()?;
    let after = |steps: &[Value]| {
        let views = views.iter().map(|(x, y)| applied(steps, x, y));
        let (x, y): (Vec<_>, Vec<_>) = views.collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
        Ok::<_, String>((beside(&x), beside(&y)))
    };
    let (train, test) = after(&[])?;
    let refused = |error: n4m::Error| format!("`{STEP}`: {error}");
    let context = n4m::Context::new().map_err(refused)?;
    let given = options.preprocessing_spec.as_ref();
    let candidates = given.map_or_else(|| usual(&context), candidates)?;
    // Methods knows each step by its number in this list.
    let mut steps: Vec<Value> = Vec::new();
    let mut number = |step: &Value| {
        let known = steps.iter().position(|known| known == step);
        known.unwrap_or_else(|| {
            steps.push(step.clone());
            steps.len() - 1
        })
    };
    let candidates = candidates.iter();
    let candidates: Vec<Vec<usize>> = candidates
        .map(|chain| chain.iter().map(&mut number).collect())
        .collect();
    let written = |chain: &[usize]| {
        chain
            .iter()
            .map(|at| steps[*at].clone())
            .collect::<Vec<_>>()
    };
    let owned = |x: NumericMatrix| n4m::Matrix {
        data: x.values,
        rows: x.rows,
        cols: x.cols,
    };
    let found = n4m::transfer::transfer_choice(
        &context,
        view(&train).map_err(refused)?,
        view(&test).map_err(refused)?,
        &candidates,
        &options.settings().map_err(refused)?,
        |chain| after(&written(chain)).map(|(x, y)| (owned(x), owned(y))),
    )
    .map_err(refused)?;
    let mut warnings = Vec::new();
    for (chain, reason) in &found.left_out {
        let name = json!(written(chain));
        if given.is_some() {
            return Err(format!(
                "`{STEP}` cannot compare the candidate {name}: {reason}; change it or take it out of `preprocessing_spec`"
            ));
        }
        warnings.push(format!(
            "`{STEP}` leaves out the candidate {name}: {reason}"
        ));
    }

    // The folds have rows of the first instrument alone and would prefer the raw spectra, which fit
    // it best. So they compare the chains with a better score than no step at all, or no step runs
    // alone.
    let raw = found.chains.iter().find(|ranked| ranked.steps.is_empty());
    let closer = found.chains.iter();
    let closer = closer.take_while(|ranked| raw.is_none_or(|raw| ranked.score > raw.score));
    let mut chosen = closer
        .take(options.top_k)
        .map(|ranked| written(&ranked.steps))
        .collect::<Vec<_>>();
    if chosen.is_empty() {
        chosen.push(Vec::new());
    }
    let texts = chosen.iter().map(|chain| chain_text(chain));
    let texts = texts.collect::<Vec<_>>().join(", ");
    let new = match chosen.as_slice() {
        [steps] => steps.clone(),
        _ if options.merge => vec![json!({"branch": chosen}), json!({"merge": "features"})],
        _ => vec![json!({"_or_": chosen})],
    };
    let named = |measures: &Measures| {
        MEASURE_NAMES
            .into_iter()
            .zip(*measures)
            .collect::<BTreeMap<_, _>>()
    };
    let described = found.chains.iter().map(|ranked| {
        json!({"steps": written(&ranked.steps), "score": ranked.score, "measures": named(&ranked.measures)})
    });
    let record = json!({
        "n_train": train.rows, "n_test": test.rows, "raw": named(&found.raw),
        "chosen": chosen, "ranking": described.collect::<Vec<_>>(),
    });
    Ok(Choice {
        steps: new,
        chosen: texts,
        record,
        warnings,
    })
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
    let asked = DslTransferStep {
        options: request["options"].clone(),
        views: vec![Vec::new()],
    };
    let source_id = request["source_id"].as_str().unwrap_or_default();
    let Choice {
        steps,
        mut record,
        warnings,
        ..
    } = choose(&asked, &request["dataset"], source_id, library, &|names| {
        names.iter().cloned().collect()
    })?;
    record["pipeline"] = json!(steps);
    record["warnings"] = json!(warnings);
    Ok(record)
}
