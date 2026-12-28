// A recipe as JSON. Core reads it: nothing is interpreted here.
import { ask, call, fullPath, isPath, needsNode, warned } from './core.js';
import { exactJson, optional } from './json.js';
import { members, check_options } from './dataset.js';

/** A step of a recipe: the name of a method and its parameters. Without a language, `name` is a
 * controller of JavaScript, `./model.mjs#ridge`: see `controller`. */
export function operator(name, params = {}) {
  return { class: /^[a-z0-9]+:[^:]/.test(name) ? name : `javascript:${name}`, params };
}

// A model of @nirs4all/methods stands for its method and its parameters.
function steps(value) {
  if (typeof value === 'function') throw new TypeError(`A recipe names its models: write operator('./file.mjs#${value.name || 'model'}')`);
  if (Array.isArray(value)) return value.map(steps);
  if (value === null || typeof value !== 'object' || ArrayBuffer.isView(value)) return value;
  if (typeof value.methodId === 'string') return { class: `n4m:${value.methodId}`, params: value.params ?? {} };
  const { method_id: method, ...rest } = value;
  const step = method === undefined || value.role !== undefined || value.bases ? value : { class: `n4m:${method}`, ...rest };
  return JSON.rawJSON && JSON.isRawJSON(step) ? step : Object.fromEntries(Object.entries(step).map(([name, part]) => [name, steps(part)]));
}

/** The JSON text of a recipe: a value, its JSON text, or a file in JSON or YAML. */
export async function recipeText(recipe) {
  if (typeof recipe !== 'string') return exactJson(steps(recipe), true);
  if (!isPath(recipe)) return recipe;
  needsNode('a recipe file');
  return (await ask('recipe-read', undefined, { flags: { input: await fullPath(recipe) } })).text;
}

const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const isStep = (value) => isObject(value) && ('class' in value || 'method_id' in value || typeof value.methodId === 'string');

/** Whether an item of a list is a recipe, and not a step. */
export const isRecipe = (value) => !isStep(value) && (typeof value === 'string' || Array.isArray(value)
  || isObject(value) && ['pipeline', 'steps', 'schema', 'dsl', 'candidates', 'bases'].some((name) => name in value));

const expand = async (recipe, whole, options) => {
  const { random_state, sample, start = 0, stop, changes = false } = check_options(options, ['random_state', 'sample', 'start', 'stop', ...(whole ? ['changes'] : [])]);
  return warned(await call('expand_recipe', { template: await recipeText(recipe), recipe: String(whole), random_state: optional(random_state), sample: optional(sample),
    start: optional(start), stop: optional(stop), changes: optional(changes) }));
};

/** The recipes that the generators of `recipe` give, without a run. `start` and `stop` are places from
 * 0. `changes` says in words the steps of the first one and what each variant changes. */
export const expand_recipe = (recipe, options) => expand(recipe, true, options);

/** The same as plain values: `_or_`, `_range_` and the other generators of any object. */
export const generate_variants = async (recipe, options) => (await expand(recipe, false, options)).variants.map(({ value }) => value);

/** The number of columns that each step of `recipe` receives and gives, without a fit. `data` is a dataset, a
 * number of columns, or the number of each source, as `{ nir: 200, raman: 900 }`. In an item of `steps`, `reads` and
 * `gives` have the `form` `exact`, `at_most` or `unknown`, with the number `columns`. `refusal` says why no pipeline of the
 * recipe can be fitted. */
export async function pipeline_columns(recipe, data, options) {
  const { source_id } = check_options(options, ['source_id']), text = await recipeText(recipe);
  const isCount = (value) => typeof value === 'number', counted = isCount(data) || isObject(data) && Object.values(data).every(isCount);
  return call('pipeline_columns', { ...counted ? { columns: exactJson(data) } : await members(data), pipeline: text }, { flags: { source_id } });
}

/** The words of a recipe, with their place, their status and their meaning. */
export const get_keyword_registry = () => call('get_keyword_registry');

/** Combine named lists of choices, preserving array values. */
export async function generate(choices, options) {
  const { strategy = 'cartesian', constraints, count, random_state = 0, max_variants = 10000 } =
    check_options(options, ['strategy', 'constraints', 'count', 'random_state', 'max_variants']);
  return (await call('generate', exactJson({ choices, strategy, constraints, count, random_state, max_variants }, true))).variants;
}
