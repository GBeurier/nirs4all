//! Host option adaptation to native variant enumeration and seeded sampling, and the
//! expansion of recipe generators by DAG-ML for every host.

use dag_ml_core::generation::template::{
    resolve_presets, unmatched_constraint_members, OrderedTemplate, TemplatePage, TemplateSpec,
    TemplateValue, ORDERED_PYTHON_V1,
};
use dag_ml_core::{
    step_words, variant_changes, DslTrainingRecipe, GenerationChoice, GenerationConstraints,
    GenerationDimension, GenerationSpec, GenerationStrategy,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    strategy: String,
    choices: BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    constraints: GenerationConstraints,
    #[serde(default)]
    count: Option<usize>,
    #[serde(default)]
    random_state: u64,
    #[serde(default = "limit")]
    max_variants: usize,
}

fn limit() -> usize {
    10_000
}

/// Generate exact native VariantPlans from user choices, including array shapes.
/// Constraints use native `{dimension, label:"choice:N"}` references.
pub fn generate_variants_json(input: &str) -> Result<String, String> {
    let request: Request = serde_json::from_str(input).map_err(|error| error.to_string())?;
    let strategy = match request.strategy.as_str() {
        "cartesian" | "random" => GenerationStrategy::Cartesian,
        "zip" => GenerationStrategy::Zip,
        _ => return Err("strategy must be cartesian, zip or random".into()),
    };
    let spec = GenerationSpec {
        strategy,
        max_variants: Some(request.max_variants),
        constraints: request.constraints,
        dimensions: request
            .choices
            .into_iter()
            .map(|(name, values)| GenerationDimension {
                name,
                choices: values
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| GenerationChoice {
                        label: format!("choice:{index}"),
                        value,
                        param_overrides: vec![],
                        active_subsequence: None,
                    })
                    .collect(),
            })
            .collect(),
    };
    let variants = if request.strategy == "random" {
        dag_ml_core::generation::sample_generation_variants(
            &spec,
            request.random_state,
            request.count.ok_or("random generation requires count")?,
        )
    } else {
        if request.count.is_some() {
            return Err("count is used only for random generation".into());
        }
        dag_ml_core::enumerate_variants(&spec, Some(request.random_state))
    }
    .map_err(|error| error.to_string())?;
    serde_json::to_string(&variants).map_err(|error| error.to_string())
}

/// Seed of a random generator when neither the recipe nor the host gives one: the one that
/// the run gets too.
const DEFAULT_SEED: u64 = dag_ml_core::DEFAULT_ROOT_SEED;

/// Give a recipe with an unseeded draw the seed of its run, or else the default one. The
/// request signs it, and the notice of the run names it.
pub(crate) fn seed_draws(recipe: &mut DslTrainingRecipe) -> Result<(), String> {
    let unseeded = |recipe: &DslTrainingRecipe| recipe.draws_unseeded().map_err(|e| e.to_string());
    if recipe.generation.entropy.is_some() || !unseeded(recipe)? {
        return Ok(());
    }
    let dsl = serde_json::to_value(&recipe.dsl).map_err(|e| e.to_string())?;
    let run = dsl.get("root_seed").and_then(Value::as_u64);
    let seed = recipe.generation.seed.or(run).unwrap_or(DEFAULT_SEED);
    recipe.generation.seed = Some(seed);
    // `_seed_: null` refuses the seed of the run.
    if unseeded(recipe)? {
        recipe.generation.entropy = Some(seed);
    }
    Ok(())
}

/// A template to expand. `recipe` applies the rules of a run, see
/// [`OrderedTemplate::compile_recipe`]. `sample` keeps that number of variants, drawn at random.
/// `changes` adds in words the steps of the first variant, and what each variant changes from it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpansionRequest {
    template: TemplateValue,
    #[serde(default)]
    presets: Option<TemplateValue>,
    #[serde(default)]
    recipe: bool,
    #[serde(default)]
    random_state: Option<u64>,
    #[serde(default)]
    constraint_key: Option<String>,
    #[serde(default)]
    sample: Option<usize>,
    #[serde(default)]
    changes: bool,
    #[serde(default)]
    start: usize,
    #[serde(default)]
    stop: Option<usize>,
}

fn strict<T: serde::de::DeserializeOwned>(input: &str) -> Result<T, String> {
    dag_ml_core::parse_typed_json(input).map_err(|error| error.to_string())?;
    // Through `Value`, the keys would lose their written order.
    serde_json::from_str(input).map_err(|error| error.to_string())
}

/// The variants of a template, which a host reads page by page.
pub struct RecipeExpansion {
    template: OrderedTemplate,
    /// The drawn variants, when the request samples them.
    sample: Option<Vec<usize>>,
    /// The first page of the request.
    window: (usize, Option<usize>),
    changes: bool,
    warnings: Vec<String>,
}

#[derive(Serialize)]
struct ExpansionPage<'a> {
    #[serde(flatten)]
    page: TemplatePage,
    warnings: &'a [String],
}

impl RecipeExpansion {
    pub fn new(input: &str) -> Result<Self, String> {
        let request: ExpansionRequest = strict(input)?;
        let template = match &request.presets {
            Some(presets) => resolve_presets(&request.template, presets)?,
            None => request.template,
        };
        let compile = match request.recipe {
            true => OrderedTemplate::compile_recipe,
            false => OrderedTemplate::compile,
        };
        let compile = |seed| {
            compile(TemplateSpec {
                profile: ORDERED_PYTHON_V1.into(),
                template: template.clone(),
                constraint_key: request.constraint_key.clone(),
                seed,
                entropy: seed.unwrap_or(DEFAULT_SEED),
            })
        };
        let mut expanded = compile(request.random_state)?;
        let drawn = request.sample.is_some() || expanded.draws_unseeded();
        let unseeded = drawn && request.random_state.is_none();
        if unseeded && expanded.draws_unseeded() {
            expanded = compile(Some(DEFAULT_SEED))?;
        }
        let sample = request.sample.map(|count| expanded.reservoir(count));
        let warnings = unseeded.then(|| {
            format!(
                "A generator draws at random and has no seed, so the seed {DEFAULT_SEED} is used: \
                 the same recipe gives the same choices again. Give a seed, or write `_seed_` \
                 beside the generator, for other choices."
            )
        });
        Ok(Self {
            template: expanded,
            sample,
            window: (request.start, request.stop),
            changes: request.changes,
            warnings: warnings.into_iter().collect(),
        })
    }

    pub fn total_count(&self) -> usize {
        self.sample.as_ref().map_or(self.template.len(), Vec::len)
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Variants `start` to `stop`, excluded, as JSON with their choices.
    pub fn page_json(&self, start: usize, stop: Option<usize>) -> Result<String, String> {
        let page = self.page(start, stop)?;
        let warnings = &self.warnings;
        let page = ExpansionPage { page, warnings };
        let text = |error: serde_json::Error| error.to_string();
        if !self.changes {
            return serde_json::to_string(&page).map_err(text);
        }
        let mut page = serde_json::to_value(&page).map_err(text)?;
        let first = self.page(0, Some(1))?;
        let first = serde_json::to_value(first.variants.first().map(|one| &one.value));
        let first = first.map_err(text)?;
        page["first"] = step_words(&first).into();
        for variant in page["variants"].as_array_mut().into_iter().flatten() {
            variant["changes"] = variant_changes(&first, &variant["value"]).into();
        }
        serde_json::to_string(&page).map_err(text)
    }

    fn page(&self, start: usize, stop: Option<usize>) -> Result<TemplatePage, String> {
        Ok(match &self.sample {
            None => self.template.page(start, stop)?,
            Some(drawn) => {
                let stop = stop.unwrap_or(drawn.len()).min(drawn.len());
                let mut page = self.template.page(0, Some(0))?;
                for index in drawn.get(start..stop).unwrap_or_default() {
                    let one = self.template.page(*index, Some(index + 1))?;
                    page.variants.extend(one.variants);
                }
                page
            }
        })
    }
}

/// Expand a template: `{"template", "presets"?, "recipe"?, "random_state"?, "sample"?, "start"?, "stop"?}`.
pub fn expand_recipe_json(input: &str) -> Result<String, String> {
    let expansion = RecipeExpansion::new(input)?;
    let (start, stop) = expansion.window;
    expansion.page_json(start, stop)
}

/// Expand the generators of a value, without the implicit sweeps of a full recipe.
pub fn generate_variants(
    recipe: Value,
    random_state: Option<u64>,
    sample: Option<usize>,
    start: usize,
    stop: Option<usize>,
) -> Result<Vec<Value>, String> {
    let request = serde_json::json!({"template": recipe, "recipe": false, "random_state": random_state, "sample": sample, "start": start, "stop": stop});
    let page: Value = serde_json::from_str(&expand_recipe_json(&request.to_string())?)
        .map_err(|error| error.to_string())?;
    Ok(page["variants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|variant| variant["value"].clone())
        .collect())
}

/// The number of variants of a template before its constraints remove some of them.
pub fn count_recipe(template: &str, recipe: bool) -> Result<usize, String> {
    match recipe {
        true => OrderedTemplate::estimate_recipe(template, ORDERED_PYTHON_V1),
        false => OrderedTemplate::estimate(template, ORDERED_PYTHON_V1),
    }
}

/// Replace the `_preset_` names of a template by their definitions.
pub fn resolve_presets_json(template: &str, presets: &str) -> Result<String, String> {
    let resolved = resolve_presets(&strict(template)?, &strict(presets)?)?;
    serde_json::to_string(&resolved).map_err(|error| error.to_string())
}

/// The texts about constraints that name no choice of their generator.
pub fn recipe_warnings(template: &str) -> Result<Vec<String>, String> {
    Ok(unmatched_constraint_members(&strict(template)?))
}

/// Keep the steps a host operator left unchanged before the generator. A prediction
/// merge goes with its model because `pick` can put several choices in sequence.
pub fn choice_steps<T, E>(
    mut before: Vec<T>,
    mut choices: Vec<Vec<T>>,
    same: impl Fn(&T, &T) -> bool,
    merge: impl Fn(&T) -> Result<Value, E>,
) -> Result<(Vec<T>, Vec<Vec<T>>), E> {
    let mut shared = 0;
    for (i, step) in before.iter().enumerate() {
        if choices
            .iter()
            .any(|one| one.get(i).is_none_or(|other| !same(step, other)))
        {
            break;
        }
        shared += 1;
    }
    if shared > 0 && dag_ml_core::reads_predictions(&merge(&before[shared - 1])?) {
        shared -= 1;
    }
    before.truncate(shared);
    for one in &mut choices {
        one.drain(..shared);
    }
    Ok((before, choices))
}

/// The words of the recipe language, as DAG-ML publishes them.
pub fn recipe_keywords_json() -> Result<String, String> {
    serde_json::to_string(&dag_ml_core::recipe_keywords()).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expanded(request: &str) -> (Vec<String>, Vec<String>) {
        let page: Value = serde_json::from_str(&expand_recipe_json(request).unwrap()).unwrap();
        let values = page["variants"].as_array().unwrap().iter();
        let warnings = page["warnings"].as_array().unwrap().iter();
        let text = |value: &Value| value.to_string();
        (
            values.map(|variant| text(&variant["value"])).collect(),
            warnings.map(text).collect(),
        )
    }

    #[test]
    fn a_draw_without_seed_uses_the_default_one_and_says_so() {
        let request = |more: &str| {
            format!(r#"{{"template":{{"_or_":[1,2,3,4,5,6,7,8],"count":3}},"recipe":true{more}}}"#)
        };
        assert!(RecipeExpansion::new(&request(r#","random_state":-3"#)).is_err());
        assert!(RecipeExpansion::new(&request(r#","random_state":"run""#)).is_err());
        let (values, warnings) = expanded(&request(""));
        assert_eq!(values.len(), 3);
        assert!(warnings.len() == 1 && warnings[0].contains("the seed 91 is used"));
        assert_eq!(
            expanded(&request(r#","random_state":91"#)),
            (values, vec![])
        );
        // `random.Random(5).sample(range(1, 9), 3)` of Python.
        assert_eq!(
            expanded(&request(r#","random_state":5"#)),
            (vec!["5".into(), "6".into(), "3".into()], vec![])
        );
        let ordered = expanded(r#"{"template":{"_or_":[1,2]}}"#);
        assert_eq!(ordered, (vec!["1".into(), "2".into()], vec![]));
    }

    #[test]
    fn a_sample_of_the_variants_is_read_by_page() {
        let request = r#"{"template":{"_range_":[1,50]},"sample":4,"random_state":9}"#;
        let all = expanded(request).0;
        let expansion = RecipeExpansion::new(request).unwrap();
        assert_eq!((expansion.total_count(), all.len()), (4, 4));
        let last: Value = serde_json::from_str(&expansion.page_json(3, None).unwrap()).unwrap();
        assert_eq!(last["variants"][0]["value"].to_string(), all[3]);
        assert_eq!(last["total_count"], 50);
    }

    #[test]
    fn each_variant_of_a_page_compares_with_the_first_of_all() {
        let template =
            r#"[{"_or_":["snv","msc"]},{"model":{"class":"r","params":{"alpha":{"_or_":[1,2]}}}}]"#;
        let request =
            format!(r#"{{"template":{template},"recipe":true,"changes":true,"start":1}}"#);
        let page: Value = serde_json::from_str(&expand_recipe_json(&request).unwrap()).unwrap();
        assert_eq!(page["first"], serde_json::json!(["snv", "r(alpha=1)"]));
        let changes = page["variants"].as_array().unwrap().iter();
        let changes = changes.map(|variant| variant["changes"].to_string());
        assert_eq!(
            changes.collect::<Vec<_>>(),
            [
                r#"["step 2 (r): alpha 2, was 1"]"#,
                r#"["step 1: msc, was snv"]"#,
                r#"["step 1: msc, was snv","step 2 (r): alpha 2, was 1"]"#,
            ]
        );
    }

    #[test]
    fn presets_and_the_rules_of_a_run_reach_the_owner() {
        let template = r#"{"model":{"class":"A","params":{"z":1}},"_grid_":{"_preset_":"g"}}"#;
        let request = format!(
            r#"{{"template":{template},"presets":{{"g":{{"b":[1,2],"a":[0]}}}},"recipe":true}}"#
        );
        // The written order of the keys stays.
        assert!(expand_recipe_json(&request)
            .unwrap()
            .contains(r#"{"model":{"class":"A","params":{"z":1,"b":2,"a":0}}}"#));
        let resolved = resolve_presets_json(template, r#"{"g":{"b":[1,2],"a":[0]}}"#).unwrap();
        assert_eq!(count_recipe(&resolved, true).unwrap(), 2);
        assert!(recipe_keywords_json()
            .unwrap()
            .contains(r#""name":"_preset_""#));
        let unmatched = r#"{"_or_":["A"],"_mutex_":[["B"]]}"#;
        assert!(recipe_warnings(unmatched).unwrap()[0].contains("'B' not in choices"));
    }

    #[test]
    fn an_unseeded_draw_of_a_run_takes_its_seed_from_the_run() {
        let recipe = |more: &str, dsl: &str| -> DslTrainingRecipe {
            serde_json::from_str(&format!(
                r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{dsl},
                    "generation":{{"profile":"ordered-python-v1"{more}}}}}"#
            ))
            .unwrap()
        };
        let draw = r#"[{"_or_":["a","b","c"],"count":1}]"#;
        let run = r#"{"root_seed":7,"pipeline":[{"_or_":["a","b","c"],"count":1}]}"#;
        let own = r#"[{"_or_":["a","b","c"],"count":1,"_seed_":null}]"#;
        for (mut recipe, seeds) in [
            (recipe("", draw), (Some(91), None)),
            (recipe("", run), (Some(7), None)),
            (recipe(r#","seed":3"#, draw), (Some(3), None)),
            (recipe(r#","seed":3"#, own), (Some(3), Some(3))),
            (recipe("", r#"[{"_or_":["a","b"]}]"#), (None, None)),
        ] {
            seed_draws(&mut recipe).unwrap();
            let generation = &recipe.generation;
            assert_eq!((generation.seed, generation.entropy), seeds);
        }
    }

    #[test]
    fn constrained_shaped_random_choices_keep_native_identities() {
        let request = serde_json::json!({"strategy":"cartesian", "random_state":17,
            "choices":{"shape":[[2,3],[4,5]],"selection":["one","two"]},
            "constraints":{"exclude":[[{"dimension":"shape","label":"choice:1"},
                {"dimension":"selection","label":"choice:1"}]]}});
        let all: Vec<Value> =
            serde_json::from_str(&generate_variants_json(&request.to_string()).unwrap()).unwrap();
        assert_eq!(all.len(), 3);
        let mut random = request.clone();
        random["strategy"] = "random".into();
        random["count"] = 2.into();
        let result = generate_variants_json(&random.to_string()).unwrap();
        assert_eq!(result, generate_variants_json(&random.to_string()).unwrap());
        let sampled: Vec<Value> = serde_json::from_str(&result).unwrap();
        assert_eq!(sampled.len(), 2);
        assert_ne!(sampled[0]["variant_id"], sampled[1]["variant_id"]);
        assert!(sampled.iter().all(|variant| all.contains(variant)));
        random["count"] = 4.into();
        for seed in [17, 0] {
            random["random_state"] = seed.into();
            assert!(generate_variants_json(&random.to_string()).is_err());
        }
    }
}
