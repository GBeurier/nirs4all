// Every command of Core, its charts and its runtimes.
import { ask, call, isPath, Request, writeAnswer } from './core.js';
import { asDataset, check_options, matrix, rowsIn } from './dataset.js';
import { answered, exactJson, optional, textOf, tokens } from './json.js';
import { pictureFormat } from './question.js';
import { recipeText } from './recipe.js';

/** Run a command of Core by its name: `console.log(await command('help'))` lists them. The options `{ run_id: 'a' }`
 * are `--run-id a`. `record` is what the command reads in `--input`: a value, or JSON text. */
export async function command(name, options = {}, record) {
  const request = record === undefined || typeof record === 'string' ? record : exactJson(record, true);
  const { archive, ...flags } = options, { text } = await ask(name, request, { archive, flags });
  return /^\s*[\[{"0-9tfn-]/.test(text) ? answered(text) : text;
}

/** Compare named matrices before and after each preprocessing. Keep samples in the same order.
 * The summary ranks the mean fraction of the raw distance removed, omitting zero denominators. */
export async function compare_preprocessings(raw, preprocessed, options) {
  const { components = 10, neighbors = 10, metric = 'centroid_improvement' } = check_options(options, ['components', 'neighbors', 'metric']);
  const rows = sets => Object.entries(sets).map(([name, X]) => [name, rowsIn(matrix(X))]);
  return call('compare_preprocessings', exactJson({
    raw: rows(raw), preprocessed: Object.entries(preprocessed).map(([name, sets]) => [name, rows(sets)]), components, neighbors, metric,
  }, true));
}

/** A chart of an explanation or of a dataset, drawn by Core. Results, models and predictions have their own method
 * `chart`. `name` is the name of a chart, as `spectra`, or a description that this function gave. The options are
 * `explanation`, also for the answer of `compare_preprocessings`, `dataset`, `results`, `renderer`, `file`, `format` and
 * those of the chart. The answer is the path, the SVG or HTML text, or without both the description.
 * For `folds`, give a `dataset`, `pipeline` and optional `random_state` to read the assignments before training. For
 * `exclusion_chart`, give a `dataset` and the `results` of a run on it.
 * A page writes no file and starts no host program. */
export async function chart(name, { explanation, dataset, results, file, format, ...rest } = {}) {
  const picture = pictureFormat({ file, format, renderer: rest.renderer ?? (format && name.renderer) });
  if (rest.pipeline !== undefined) rest.pipeline = tokens(await recipeText(rest.pipeline));
  let request = textOf(rest.renderer === undefined ? name : { ...name, renderer: rest.renderer });
  if (typeof name === 'string') {
    request = new Request({ chart: optional(name), options: exactJson(rest, true), result: explanation && textOf(explanation) });
    request.fields.dataset = dataset === undefined || isPath(dataset) ? optional(dataset) : request.named((await asDataset(dataset)).kept);
  }
  const answer = await (results ? results.handle.chart(request, picture) : ask('chart', request, { flags: { format: picture } }));
  if (file) return writeAnswer(file, answer.bytes);
  return picture ? answer.text : answered(answer.text);
}
