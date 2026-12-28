// Every command of Core, its charts and its runtimes.
import { ask, call, fullPath, isPath, onPage } from './core.js';
import { datasetText } from './dataset.js';
import { answered, exactJson, optional, textOf } from './json.js';
import { Model, asModel, native_json } from './model.js';

/** Run a command of Core by its name: `console.log(await command('help'))` lists them. The options `{ run_id: 'a' }`
 * are `--run-id a`. `record` is what the command reads in `--input`: a value, or JSON text. */
export async function command(name, options = {}, record) {
  const request = record === undefined || typeof record === 'string' ? record : exactJson(record, true);
  const { archive, ...flags } = options, { text } = await ask(name, request, { archive, flags });
  return /^\s*[\[{"0-9tfn-]/.test(text) ? answered(text) : text;
}

/** A chart of a result or of a dataset, drawn by Core. `name` is the name of a chart, as `top_k`, or a
 * description that this function gave. The options are `result`, `dataset`, `renderer`, `file`, `format` and
 * those of the chart. The answer is the path, the SVG or HTML text, or without both the description.
 * A page writes no file and starts no host program. */
export async function chart(name, { result, dataset, file, format, ...rest } = {}) {
  if (file && onPage()) throw new TypeError("A page writes no file: leave out `file`, and `format: 'svg'` gives the text of the picture");
  if (format !== undefined && (file || !['svg', 'html'].includes(format))) throw new TypeError("`format` is 'svg' or 'html', the text of the picture; for a picture file, give the path in `file` alone");
  if (onPage() && (rest.renderer !== undefined || format && name.renderer))
    throw new TypeError("A page cannot start a chart renderer: use Node.js, or pass the description to your function in the page");
  if (typeof rest.renderer === 'function') throw new TypeError("Name an exported renderer, as javascript:./draw.js#bars, in Node.js");
  const isName = typeof dataset === 'string' && isPath(dataset) && (onPage() || !(await import('node:fs')).existsSync(dataset));
  const request = typeof name !== 'string' ? textOf(rest.renderer === undefined ? name : { ...name, renderer: rest.renderer }) : {
    chart: optional(name), options: exactJson(isName ? { ...rest, dataset } : rest, true),
    result: result && (isPath(result) || !(result instanceof Model) && result.kind === undefined ? (await asModel(result)).text : native_json(result)),
    dataset: dataset === undefined || isName ? undefined : await datasetText(dataset),
  };
  if (format) return (await ask('chart', request, { flags: { format } })).text;
  if (!file) return call('chart', request);
  const output = await fullPath(file);
  await ask('chart', request, { output, flags: { format: /[^.]*$/.exec(output)[0].toLowerCase() } });
  return output;
}

/** Lock the packages of a Python, or of an R, for a recipe. */
export const resolve_python_runtime = (requirements, python, uv, wheelhouse) => command('resolve_python_runtime', { python, uv, wheelhouse }, requirements);
export const resolve_r_runtime = (requirements, bundle) => command('resolve_r_runtime', { bundle }, requirements);
/** Install them in a new folder, without the network. */
export const prepare_python_runtime = (lock, destination, python, uv, wheelhouse, restore_inventory_sha256) =>
  command('prepare_python_runtime', { destination, python, uv, wheelhouse, restore_inventory_sha256 }, lock);
export const prepare_r_runtime = (lock, destination, bundle, restore_inventory_sha256) =>
  command('prepare_r_runtime', { destination, bundle, restore_inventory_sha256 }, lock);
/** Name the prepared runtimes of a training in its request. */
export const bind_training_runtimes = (training_request, request) => command('bind_training_runtimes', { training_request }, request);
/** Install again the runtimes that a workspace names. */
export const restore_runtimes = (workspace, request, destination) => command('restore_runtimes', { workspace, destination }, request);
