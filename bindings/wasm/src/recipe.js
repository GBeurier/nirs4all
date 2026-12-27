// A recipe as the record that Core reads. Core knows the words of a recipe; this file knows its outside.
import { ask, call, fullPath, isPath, needsNode, warned } from './core.js';
import { exactJson, object, optional, tokens } from './json.js';
import { members, options } from './dataset.js';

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
export const isComplete = (recipe) => isObject(recipe) && ['schema', 'candidates', 'bases'].some((name) => name in recipe);
export const isStep = (value) => isObject(value) && ('class' in value || 'method_id' in value || typeof value.methodId === 'string');

/** One recipe of a run as `{ text, stack, own }`: `own` says that it is a complete recipe without a schema. */
export async function recipeRecord(recipe, { name, randomState, refit = true, selection, tuning }) {
  const text = await recipeText(recipe), read = tokens(text);
  if (isComplete(read)) {
    if (name !== undefined || randomState !== undefined || refit !== true || selection || tuning)
      throw new TypeError('This recipe names its schema, so it holds its own name, seed, refit, selection and tuning: write them in it');
    return { text, stack: 'bases' in read, own: !('schema' in read) };
  }
  let root = {}, list = isStep(read) ? [read] : read;
  if (isObject(read) && !isStep(read)) {
    const { pipeline, steps: other, name: own, _comment, random_state: seed, selection: rule, ...rest } = read;
    if ((pipeline === undefined) === (other === undefined)) throw new TypeError('A recipe is a list of steps, or has this list under pipeline');
    list = pipeline ?? other; root = rest; randomState ??= seed; selection ??= rule;
  }
  const dsl = { ...root, id: name, root_seed: randomState, pipeline: list };
  return { stack: false, own: false, text: object({
    schema: '"dag-ml.pipeline-dsl.v1"', dsl: exactJson(dsl, true), refit: exactJson(refit ?? false), selection: optional(selection), tuning: optional(tuning),
  }) };
}

const expand = async (recipe, whole, given) => {
  const { seed, sample, start = 0, stop, changes } = options(given, ['seed', 'sample', 'start', 'stop', 'changes']);
  return warned(await call('recipe-expand', { template: await recipeText(recipe), recipe: String(whole), seed: optional(seed), sample: optional(sample),
    start: optional(start), stop: optional(stop), changes: optional(changes) }));
};

/** The recipes that the generators of `recipe` give, without a run. `start` and `stop` are places from
 * 0. `changes` says in words the steps of the first one and what each variant changes. */
export const expandRecipe = (recipe, given) => expand(recipe, true, given);

/** The same as plain values: `_or_`, `_range_` and the other generators of any object. */
export const generateVariants = async (recipe, given) => (await expand(recipe, false, given)).variants.map(({ value }) => value);

/** The number of columns that each step of `recipe` receives and gives, without a fit. `data` is a dataset, a
 * number of columns, or the number of each source, as `{ nir: 200, raman: 900 }`. In an item of `steps`, `reads` and
 * `gives` have the `form` `exact`, `at_most` or `unknown`, with the number `columns`. `refusal` says why no pipeline of the
 * recipe can be fitted. */
export async function pipelineColumns(recipe, data, given) {
  const { sourceId } = options(given, ['sourceId']), { text } = await recipeRecord(recipe, {});
  const isCount = (value) => typeof value === 'number', counted = isCount(data) || isObject(data) && Object.values(data).every(isCount);
  return call('pipeline-columns', { ...counted ? { columns: exactJson(data) } : await members(data), pipeline: text }, { flags: { source_id: sourceId } });
}

/** The words of a recipe, with their place, their status and their meaning. */
export const getKeywordRegistry = () => call('recipe-keywords');
