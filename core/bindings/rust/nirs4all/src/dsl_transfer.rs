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
use nirs4all_io_core::dataset::{CheckedDataset, Source};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::methods::apply_steps;
#[cfg(not(target_arch = "wasm32"))]
use crate::request::Request;

const STEP: &str = "auto_transfer_preproc";
/// What to write in place of the options of nirs4all 1.6.
const RENAMED: [(&str, &str); 23] = [
    ("run_stage2", "write `depth: 2`"),
    ("stage2_max_depth", "write `depth`"),
    ("stage2_top_k", "write `keep`"),
    (
        "stage2_exhaustive",
        "write `keep` with the number of candidates, or `preset: exhaustive`",
    ),
    ("run_stage3", "write `side_by_side: 2`"),
    ("stage3_max_order", "write `side_by_side`"),
    ("stage3_top_k", "write `keep`"),
    (
        "run_stage4",
        "write `top_k` with 2 or more: the folds of the recipe compare the best chains",
    ),
    ("stage4_top_k", "write `top_k`"),
    (
        "stage4_cv_folds",
        "the folds of the recipe compare the best chains: write its splitter",
    ),
    (
        "stage4_models",
        "the models of the recipe compare the best chains",
    ),
    ("metric_weights", "write `weights`"),
    ("use_augmentation", "write `merge: true`"),
    ("preprocessings", "write `preprocessing_spec`"),
    (
        "source_partition",
        "the first instrument gives the training rows of the dataset",
    ),
    (
        "target_partition",
        "the second instrument gives the test rows of the dataset",
    ),
    (
        "apply_recommendation",
        "the command `transfer-choice` compares the candidates without a run",
    ),
    (
        "applicability_checks",
        "write the candidates that fit your spectra in `preprocessing_spec`",
    ),
    (
        "use_generator",
        "write the generator in `preprocessing_spec`",
    ),
    ("k_neighbors", "remove it"),
    ("random_state", "remove it: the choice draws no number"),
    ("n_jobs", "remove it"),
    (
        "verbose",
        "remove it: the results have the rank of each chain",
    ),
];

/// The candidates that a recipe can name with one word, with their method and its parameters.
fn short_step(name: &str) -> Option<Value> {
    let savgol = |window: usize, deriv: usize| {
        let params =
            json!({"window_length": window, "polyorder": 3, "deriv": deriv, "mode": "interp"});
        ("derivatives.savitzky_golay", params)
    };
    let gaussian = |order: usize| ("smoothing.gaussian", json!({"order": order, "sigma": 2}));
    let (method, params) = match name {
        "snv" => ("scatter.snv", json!({})),
        "rsnv" => ("scatter.robust_snv", json!({})),
        "msc" => ("scatter.msc", json!({})),
        "emsc" => ("scatter.emsc", json!({})),
        "area_norm" => ("scatter.area_normalization", json!({})),
        "detrend" => ("baselines.detrend", json!({})),
        "d1" => ("derivatives.first_derivative", json!({})),
        "d2" => ("derivatives.second_derivative", json!({})),
        "savgol" => savgol(11, 0),
        "savgol_15" => savgol(15, 0),
        "savgol_d1" => savgol(11, 1),
        "savgol_d2" => savgol(11, 2),
        "savgol15_d1" => savgol(15, 1),
        "gaussian" => gaussian(1),
        "gaussian2" => gaussian(2),
        "haar" => ("wavelets.haar", json!({})),
        _ => return None,
    };
    let mut step = json!({"class": format!("n4m:preprocessing.{method}")});
    if params != json!({}) {
        step["params"] = params;
    }
    Some(step)
}

/// A candidate with its short names replaced: `snv`, `snv>d1` or `identity`.
fn named(candidate: &Value) -> Result<Value, String> {
    let words = match candidate {
        Value::Array(steps) => return steps.iter().map(named).collect(),
        Value::String(text) if !text.contains([':', '.']) => text.split('>'),
        _ => return Ok(candidate.clone()),
    };
    let steps = words.filter(|word| *word != "identity").map(|word| {
        short_step(word).ok_or_else(|| {
            format!("`{STEP}`: unknown candidate `{word}`. Write a class, or one of `snv`, `rsnv`, `msc`, `emsc`, `area_norm`, `detrend`, `d1`, `d2`, `savgol`, `savgol_15`, `savgol_d1`, `savgol_d2`, `savgol15_d1`, `gaussian`, `gaussian2`, `haar` and `identity`")
        })
    });
    let mut steps = steps.collect::<Result<Vec<_>, String>>()?;
    Ok(match steps.len() {
        1 => steps.remove(0),
        _ => json!(steps),
    })
}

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

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Options {
    /// The name of a set of values for the options that the recipe does not give.
    preset: Option<Preset>,
    /// The candidates: steps, lists of steps, or a generator of them.
    preprocessing_spec: Option<Value>,
    /// Longest chain made of the best candidates.
    depth: Option<i64>,
    /// Number of the best candidates that make these chains.
    keep: Option<i64>,
    /// Also compare up to this number of the `keep` best chains with their columns side by side.
    side_by_side: Option<usize>,
    /// Largest number of chains given to the recipe. The measures of the spectra can prefer steps
    /// that remove the signal of the target; the folds see it, so they compare three by default.
    top_k: Option<usize>,
    /// Give the `top_k` chains together, side by side, in place of comparing them.
    merge: bool,
    n_components: Option<i64>,
    weights: Weights,
}

/// From a few seconds to the longest search. The first three choose with the measures alone.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Preset {
    /// Each candidate alone.
    Fast,
    /// And chains of two.
    Balanced,
    /// And pairs side by side.
    Thorough,
    /// More candidates, and the folds compare the ten best ones.
    Full,
    /// Chains of three and three side by side, of every candidate.
    Exhaustive,
}

impl Options {
    /// The options of the preset where the recipe gives none.
    fn filled(mut self, candidates: usize) -> Self {
        let (depth, keep, side_by_side, top_k) = match self.preset {
            None => return self,
            Some(Preset::Fast) => (1, 5, 1, 1),
            Some(Preset::Balanced) => (2, 5, 1, 1),
            Some(Preset::Thorough) => (2, 5, 2, 1),
            Some(Preset::Full) => (2, 10, 2, 10),
            Some(Preset::Exhaustive) => {
                self.n_components.get_or_insert(30);
                (3, i64::try_from(candidates).unwrap_or(i64::MAX), 3, 50)
            }
        };
        self.depth.get_or_insert(depth);
        self.keep.get_or_insert(keep);
        self.side_by_side.get_or_insert(side_by_side);
        self.top_k.get_or_insert(top_k);
        self
    }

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
    let names = chain_names(chain);
    match names.is_empty() {
        true => "no step".to_owned(),
        false => format!("`{names}`"),
    }
}

/// The names of the steps of a chain: `snv>detrend`.
pub(crate) fn chain_names(chain: &[Value]) -> String {
    let names = chain.iter().map(|step| match step[TOGETHER].as_array() {
        Some(parts) => {
            let parts = parts.iter().map(|part| chain_names(&self::chain(part)));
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
    if let [part] = parts {
        return part.clone();
    }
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

/// Every set of `size` chains, in their order.
fn sets(chains: &[Value], size: usize) -> Vec<Vec<Value>> {
    if size == 0 {
        return vec![Vec::new()];
    }
    let first = (0..chains.len()).flat_map(|at| {
        let others = sets(&chains[at + 1..], size - 1).into_iter();
        others.map(move |others| [vec![chains[at].clone()], others].concat())
    });
    first.collect()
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
        for variant in variants {
            let steps = named(&variant["value"])?;
            chains.push(match steps.as_array() {
                Some(picked) if picked.len() > 1 && !item["pick"].is_null() => {
                    vec![json!({TOGETHER: picked})]
                }
                _ => chain(&steps),
            });
        }
    }
    Ok(chains)
}

fn view(x: &NumericMatrix) -> Result<n4m::MatrixRef<'_>, n4m::Error> {
    n4m::MatrixRef::row_major(&x.values, x.rows, x.cols)
}

/// These rows of a source that has one row of numbers for each sample.
fn spectra(source: &Source, rows: &[u32]) -> Result<NumericMatrix, String> {
    let refused =
        || format!("`{STEP}` needs spectra with the same columns in every row and no empty cell");
    if source.axes.len() != 1 || source.is_series() || source.has_words() {
        return Err(refused());
    }
    let cells = source.matrix(rows)?;
    if cells.values().iter().any(|cell| cell.is_nan()) {
        return Err(refused());
    }
    Ok(NumericMatrix {
        rows: cells.len(),
        cols: cells.width(),
        values: cells.into_numbers(),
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
    data: &CheckedDataset,
    source_id: &str,
    library: &Path,
    read: &dyn Fn(&[String]) -> BTreeSet<String>,
) -> Result<Choice, String> {
    let options = match &asked.options {
        Value::Null => json!({}),
        options => options.clone(),
    };
    if let Some((name, advice)) = (RENAMED.iter()).find(|(name, _)| options.get(name).is_some()) {
        return Err(format!("`{STEP}` has no option `{name}`: {advice}"));
    }
    if options["weights"].get("cka").is_some() {
        return Err(format!(
            "`{STEP}`: `weights` has no `cka`: write `covariance`"
        ));
    }
    let options: Options =
        serde_json::from_value(options).map_err(|error| format!("`{STEP}`: {error}"))?;
    if options.top_k == Some(0) || options.side_by_side == Some(0) {
        return Err(format!("`{STEP}`: `top_k` and `side_by_side` start at 1"));
    }
    let sources = data.sources.iter();
    let sources = sources.filter(|source| source_id.is_empty() || *source.name == *source_id);
    let mut sources = sources.collect::<Vec<_>>();
    let names = sources.iter().map(|source| source.name.to_string());
    let read = read(&names.collect::<Vec<_>>());
    sources.retain(|source| read.contains(&*source.name));
    // The rows that every source has, without the copies.
    let [train, test] = ["train", "test"].map(|partition| {
        let mut rows = data.rows.of_partition(partition);
        rows.retain(|row| {
            let row = *row as usize;
            let mut sources = sources.iter();
            data.rows.copied(row).is_none() && sources.all(|source| source.line(row).is_some())
        });
        rows
    });
    let sources = sources.into_iter();
    let sources = sources.map(|source| Ok((spectra(source, &train)?, spectra(source, &test)?)));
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
    let is_given = given.is_some();
    let options = options.filled(candidates.len());
    let top_k = options.top_k.unwrap_or(3);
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
        data: x.values.into_vec(),
        rows: x.rows,
        cols: x.cols,
    };
    let mut settings = options.settings().map_err(refused)?;
    let compare =
        |candidates: &[Vec<usize>], settings: &_, written: &dyn Fn(&[usize]) -> Vec<Value>| {
            n4m::transfer::transfer_choice(
                &context,
                view(&train).map_err(refused)?,
                view(&test).map_err(refused)?,
                candidates,
                settings,
                |chain| after(&written(chain)).map(|(x, y)| (owned(x), owned(y))),
            )
            .map_err(refused)
        };
    let found = compare(&candidates, &settings, &written)?;
    let mut warnings = Vec::new();
    for (chain, reason) in &found.left_out {
        let name = json!(written(chain));
        if is_given {
            return Err(format!(
                "`{STEP}` cannot compare the candidate {name}: {reason}; change it or take it out of `preprocessing_spec`"
            ));
        }
        warnings.push(format!(
            "`{STEP}` leaves out the candidate {name}: {reason}"
        ));
    }

    let ranked = |found: Vec<n4m::transfer::RankedChain>,
                  written: &dyn Fn(&[usize]) -> Vec<Value>| {
        let chains = found.into_iter();
        Vec::from_iter(chains.map(|one| (written(&one.steps), one.score, one.measures)))
    };
    let mut chains = ranked(found.chains, &written);
    if let Some(largest @ 2..) = options.side_by_side {
        // A set has its own place in the same ranking: each score compares with the raw spectra.
        let best = chains.iter().filter(|(steps, ..)| !steps.is_empty());
        let keep = usize::try_from(settings.keep).unwrap_or_default();
        let best = Vec::from_iter(best.take(keep).map(|(steps, ..)| json!(steps)));
        let sets = Vec::from_iter((2..=largest).flat_map(|size| sets(&best, size)));
        settings.depth = 1;
        let numbers = Vec::from_iter((0..sets.len()).map(|at| vec![at]));
        let written = |chain: &[usize]| {
            let steps = chain.iter().map(|at| json!({TOGETHER: sets[*at]}));
            steps.collect::<Vec<_>>()
        };
        if !sets.is_empty() {
            let found = compare(&numbers, &settings, &written)?;
            let sets = ranked(found.chains, &written).into_iter();
            chains.extend(sets.filter(|(steps, ..)| !steps.is_empty()));
            chains.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }

    // The folds have rows of the first instrument alone and would prefer the raw spectra, which fit
    // it best. So they compare the chains with a better score than no step at all, or no step runs
    // alone.
    let raw = chains.iter().find(|(steps, ..)| steps.is_empty());
    let closer = chains.iter();
    let closer = closer.take_while(|(_, score, _)| raw.is_none_or(|raw| *score > raw.1));
    let mut chosen = closer
        .take(top_k)
        .map(|(steps, ..)| steps.clone())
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
    let described = chains.iter().map(
        |(steps, score, measures)| json!({"steps": steps, "score": score, "measures": named(measures)}),
    );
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
pub fn transfer_choice(request: &Request, library: &Path) -> Result<Value, String> {
    let fields = &request.fields;
    let mut keys = fields.as_object().into_iter().flatten().map(|(key, _)| key);
    if let Some(key) = keys.find(|key| !["dataset", "options", "source_id"].contains(&key.as_str()))
    {
        return Err(format!(
            "transfer-choice takes `dataset`, `options` and `source_id`, not `{key}`"
        ));
    }
    let asked = DslTransferStep {
        options: fields["options"].clone(),
        views: vec![Vec::new()],
    };
    let source_id = fields["source_id"].as_str().unwrap_or_default();
    let Choice {
        steps,
        mut record,
        warnings,
        ..
    } = choose(
        &asked,
        request.dataset("dataset")?,
        source_id,
        library,
        &|names| names.iter().cloned().collect(),
    )?;
    record["pipeline"] = json!(steps);
    record["warnings"] = json!(warnings);
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_workflow::dsl_rows::tests::rows;
    use nirs4all_io_core::dataset::Values;

    #[test]
    fn spectra_have_one_number_in_every_cell() {
        let data = rows(&["a", "b", "c"], &["train"; 3]);
        let found = spectra(&data.sources[0], &[2, 0]).unwrap();
        assert_eq!((found.rows, found.cols), (2, 1));
        assert_eq!(found.values.to_vec(), [2.0, 0.0]);
        let cells = dag_ml_core::Matrix::new(vec![1.0, f64::NAN, 2.0], 3).unwrap();
        let empty = Source {
            values: Values::Numbers(cells.into()),
            ..data.sources[0].clone()
        };
        let refused = spectra(&empty, &[0, 1]).unwrap_err();
        assert!(
            refused.ends_with("in every row and no empty cell"),
            "{refused}"
        );
    }
}
