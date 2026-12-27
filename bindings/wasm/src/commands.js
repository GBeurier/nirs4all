// Every command of Core, its charts and its runtimes.
import { ask, call, fullPath, isPath, onPage } from './core.js';
import { datasetText } from './dataset.js';
import { answered, exactJson, optional, snake, textOf } from './json.js';
import { Model, asModel, nativeJSON } from './model.js';

/** Run a command of Core by its name: `console.log(await command('help'))` lists them. The options `{ runId: 'a' }`
 * are `--run-id a`. `record` is what the command reads in `--input`: a value, or JSON text. */
export async function command(name, given = {}, record) {
  const request = record === undefined || typeof record === 'string' ? record : exactJson(record, true);
  const { archive, ...flags } = snake(given), { text } = await ask(name, request, { archive, flags });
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
    chart: optional(name), options: exactJson(snake(isName ? { ...rest, dataset } : rest), true),
    result: result && (isPath(result) || !(result instanceof Model) && result.kind === undefined ? (await asModel(result)).text : nativeJSON(result)),
    dataset: dataset === undefined || isName ? undefined : await datasetText(dataset),
  };
  if (format) return (await ask('chart', request, { flags: { format } })).text;
  if (!file) return call('chart', request);
  const output = await fullPath(file);
  await ask('chart', request, { output, flags: { format: /[^.]*$/.exec(output)[0].toLowerCase() } });
  return output;
}

/** Lock the packages of a Python, or of an R, for a recipe. */
export const resolvePythonRuntime = (requirements, python, uv, wheelhouse) => command('runtime-resolve-python', { python, uv, wheelhouse }, requirements);
export const resolveRRuntime = (requirements, bundle) => command('runtime-resolve-r', { bundle }, requirements);
/** Install them in a new folder, without the network. */
export const preparePythonRuntime = (lock, destination, python, uv, wheelhouse, restoreInventorySha256) =>
  command('runtime-prepare-python', { destination, python, uv, wheelhouse, restoreInventorySha256 }, lock);
export const prepareRRuntime = (lock, destination, bundle, restoreInventorySha256) =>
  command('runtime-prepare-r', { destination, bundle, restoreInventorySha256 }, lock);
/** Name the prepared runtimes of a training in its request. */
export const bindTrainingRuntimes = (trainingRequest, request) => command('runtime-bind-training', { trainingRequest }, request);
/** Install again the runtimes that a workspace names. */
export const restoreRuntimes = (workspace, request, destination) => command('runtime-restore', { workspace, destination }, request);
