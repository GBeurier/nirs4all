// The functions on the results and the models of a run. Core reads the exact text of a run.
import { exactJson } from './methods/browser-operations.mjs';
import { NativePipeline } from './native-pipeline.js';
import { ask, pathOf } from './pipeline-transport.js';

// Core reads a record as it is. The reader of IO makes one from anything else.
const recordOf = async (value, options) => {
  if (value?.schema === 'nirs4all.dataset.v1' && typeof value.toJSON !== 'function') return exactJson(value);
  const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
  return exactJson(io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON());
};
const json = (value) => (value === undefined || value === null ? undefined : exactJson(value, true));
const list = (value) => (value === undefined || value === null ? undefined : exactJson(Array.isArray(value) ? value : [value]));
const warned = (text) => {
  const answer = JSON.parse(text);
  for (const warning of answer.warnings ?? []) console.warn(warning);
  return answer;
};
const settings = (model, options) => ({ ...model?.options, ...options });

/** Several recipes on several datasets. `failed` has the recipes whose operator failed in
 * cross-validation, with places from 0. */
export class PipelineRuns {
  #text; #parsed;
  constructor(text, options) {
    this.#text = text; this.#parsed = JSON.parse(text);
    Object.defineProperty(this, 'options', { value: options });
  }
  get runIds() { return this.#parsed.runs.map((run) => run.results.manifest.run_id); }
  get failed() { return this.#parsed.failed; }
  get warnings() { return this.#parsed.warnings; }
  toNativeJSON() { return this.#text; }
}

/** Run each recipe on each dataset, and rank them together. An item of `datasets` has
 * `dataset`, and optional `folds`, `operands`, `aggregate` and `refit_scope`. */
export async function runPipelines(datasets, recipes, options = {}) {
  const items = await Promise.all(datasets.map(async ({ dataset, ...more }) =>
    `{"dataset":${await recordOf(dataset, options)}${Object.entries(more).map(([name, value]) => `,"${name}":${json(value)}`).join('')}}`));
  const { text } = await ask('pipeline-run', {
    datasets: `[${items}]`, pipelines: json(recipes), n_jobs: json(options.nJobs), checkpoint: json(options.checkpoint),
    workspace: json(options.workspace), results_path: json(options.resultsPath),
  }, options, { library: true, flags: { source_id: options.sourceId ?? '' } });
  return new PipelineRuns(text, options);
}

const shaped = (row) => {
  if (!row || typeof row !== 'object') return row;
  const made = { ...row };
  if (made.y_true && made.y_true_mask) made.y_true = made.y_true.map((value, place) => (made.y_true_mask[place] ? value : null));
  for (const name of ['y_true', 'y_pred', 'y_proba']) {
    const [rows, width] = made[`${name}_shape`] ?? [];
    if (made[name] && width !== undefined && (width > 1 || name === 'y_proba'))
      made[name] = Array.from({ length: rows }, (_, row) => made[name].slice(row * width, (row + 1) * width));
  }
  return made;
};

/** Read the scored rows of a run or of several: `top`, `best`, `query`, `report`, `models`,
 * `notes`, `validate`, `classes` (those of the final model, in the order of its probabilities) or
 * `steps` (its steps before the models, with their operators and parameters). */
export async function pipelineResults(object, name = 'top', request = {}) {
  const asked = { ...request, name };
  if (typeof asked.group_by === 'string') asked.group_by = [asked.group_by];
  if (name === 'top' || name === 'query') asked.arrays ??= true;
  const { text } = await ask('results-read', { model: object.toNativeJSON(), request: json(asked) }, settings(object), { of: object });
  const { rows } = JSON.parse(text);
  if (name === 'best') return Object.fromEntries(Object.entries(rows[0]).map(([part, row]) => [part, shaped(row)]));
  if (name === 'classes') return rows[0].classes;
  if (name === 'notes' || name === 'validate') return rows[0];
  if (name === 'models') return rows.map((entry) => ({ ...entry, cv_entry: shaped(entry.cv_entry), final_entry: shaped(entry.final_entry) }));
  return name === 'steps' ? rows : rows.map(shaped);
}

/** The final model of the pipeline that a row of `pipelineResults` names. `row` is also one of
 * `runIds`. Without it, the run of the best model. */
export async function pipelineModel(object, row) {
  const names = ['run_id', 'variant_id', 'model_id', 'model_name'].filter((name) => row?.[name] !== undefined);
  const named = typeof row === 'string' ? { run_id: row } : Object.fromEntries(names.map((name) => [name, row[name]]));
  const { text, load } = await ask('pipeline-model', { model: object.toNativeJSON(), row: row === undefined ? undefined : json(named) },
    settings(object), { of: object });
  return load ? load(text) : new NativePipeline(text, object.options);
}

/** Save the results and the model of a run as an experiment, which a workspace imports. */
export async function pipelineSave(model, directory) {
  const { text } = await ask('pipeline-save', model.toNativeJSON(), settings(model), { of: model, flags: { destination: directory } });
  return JSON.parse(text);
}

// The member `model` of a request, or the archive that the command reads.
async function source(model) {
  if (model instanceof PipelineRuns) model = await pipelineModel(model);
  if (model instanceof FittedModel) throw new TypeError('Give a run or its .n4a file: a model of one fit has no recipe');
  if (typeof model === 'string' || model instanceof Uint8Array) return { files: { archive: model } };
  if (typeof model?.toNativeJSON !== 'function') throw new TypeError('The model is the result of a run, or its .n4a file');
  return { model, member: model.toNativeJSON(), files: { of: model } };
}

async function audit(command, model, members, options, archive) {
  const from = await source(model);
  if (archive !== undefined && !from.files.archive)
    throw new TypeError('Write the model to a .n4a file with export, and give this file as the model');
  return ask(command, { model: from.member, ...members }, settings(from.model, options),
    { ...from.files, library: true, flags: { destination: archive } });
}

async function rowsOf(X, options) {
  if (!Array.isArray(X)) {
    if (options.sampleIds !== undefined || options.metadata !== undefined)
      throw new TypeError('A dataset holds the sample names and the metadata');
    return { dataset: await recordOf(X, options) };
  }
  return { x: exactJson(X), sample_ids: json(options.sampleIds ?? X.map((_, row) => `predict:${row}`)), metadata: json(options.metadata) };
}

/** New rows after the fitted steps of a model, given as for `pipelineExplain`: `tables` has the
 * rows as each model of the pipeline reads them, or, with `step`, the name or the `node` of one of
 * `pipelineResults(run, 'steps')`, as this step gives them. A table has `sample_ids`, `values`, and
 * the names and the wavelengths of its columns in `sources`. */
export async function pipelineTransform(model, X, options = {}) {
  const stored = model instanceof FittedModel ? model.toBytes() : model;
  const { text } = await audit('pipeline-transform', stored, { ...await rowsOf(X, options), step: json(options.step) },
    stored === model ? options : { ...model.options, ...options });
  return warned(text);
}

/** SHAP values of the predictions of a run or of its `.n4a` file, in a `nirs4all.explanation.v1`
 * record. The rows are a matrix with `sampleIds`, or a dataset. */
export async function pipelineExplain(model, X, options = {}) {
  const { text } = await audit('pipeline-explain', model, { ...await rowsOf(X, options), options: json(options.explain ?? {}) }, options);
  return warned(text);
}

/** A model of one fit: the steps and the last model, without folds and scores. */
export class FittedModel {
  #archive;
  constructor(archive, options = {}) {
    this.#archive = archive;
    Object.defineProperty(this, 'options', { value: options });
  }
  /** The bytes of its `.n4a` file, which every language reads. */
  toBytes() { return this.#archive.slice(); }
  async predict(X, options = {}) {
    const { text } = await ask('model-predict', await rowsOf(X, options), settings(this, options), { archive: this.#archive, library: true });
    return warned(text);
  }
  async export(path) {
    if (typeof process === 'undefined' || !process.versions?.node) throw new TypeError('A page has no folder to write in: use toBytes');
    const { writeFile } = await import('node:fs/promises');
    await writeFile(path, this.#archive);
    return path;
  }
  /** Fit every step again. */
  retrain(dataset, options = {}) { return trained(this, dataset, 'full', undefined, options); }
}

async function trained(model, dataset, mode, newModel, options) {
  const fitted = model instanceof FittedModel, merged = settings(model, options);
  const { archive } = await ask('model-retrain', {
    mode: json(mode), model: fitted ? undefined : model.toNativeJSON(), dataset: await recordOf(dataset, merged), new_model: json(newModel),
  }, merged, { archive: fitted ? model.toBytes() : undefined, of: model, library: true, makes: true });
  return new FittedModel(archive, merged);
}

/** Read the `.n4a` file of a run or of one fit, by its path or its bytes. `null` when another part
 * of the ecosystem wrote it. */
export async function loadModel(file, options = {}) {
  const { text } = await ask('model-file', undefined, options, { archive: file });
  const { kind } = JSON.parse(text);
  if (kind === 'run') {
    const { text: record, load } = await ask('pipeline-load', undefined, options, { archive: file });
    return load ? load(record) : new NativePipeline(record, options);
  }
  if (kind !== 'fit') return null;
  if (file instanceof Uint8Array) return new FittedModel(file.slice(), options);
  const { readFile } = await import('node:fs/promises');
  return new FittedModel(new Uint8Array(await readFile(pathOf(file))), options);
}

/** Keep the fitted steps of a model and fit its last model once on `dataset`. `options.newModel`
 * is a step of the recipe language in place of the last model. */
export async function transfer(model, dataset, options = {}) {
  if (model instanceof PipelineRuns) model = await pipelineModel(model);
  if (typeof model === 'string' || model instanceof Uint8Array) model = await loadModel(model, options);
  if (typeof model?.toNativeJSON !== 'function' && !(model instanceof FittedModel))
    throw new TypeError('The model is a run, or what loadModel reads');
  const { newModel, ...others } = options;
  return trained(model, dataset, 'transfer', newModel, others);
}

/** Whether a run trained on `dataset`: the same samples, names, values and partitions. */
export async function trainedOn(model, dataset) {
  const { text } = await ask('pipeline-trained-on', { model: model.toNativeJSON(), dataset: await recordOf(dataset, settings(model)) },
    settings(model), { of: model });
  return JSON.parse(text).trained_on;
}

/** The columns of each source of `data`, from 0, that hold the bands of a training, in its order.
 * `trained` is a run or the dataset of a training. A missing band is refused. */
export async function trainingColumns(data, trained, options = {}) {
  const run = typeof trained?.toNativeJSON === 'function', merged = settings(run ? trained : undefined, options);
  const { text } = await ask('training-columns', {
    given: await recordOf(data, merged), [run ? 'model' : 'trained']: run ? trained.toNativeJSON() : await recordOf(trained, merged),
  }, merged, { of: run ? trained : undefined });
  return warned(text).columns;
}

/** The recipes that the generators of `recipe` stand for, without a run. `start` and `stop` are
 * places from 0, the last one left out. `changes` adds in words the steps of the `first` one, and
 * the `changes` of each variant from it. */
export async function expandRecipe(recipe, options = {}) {
  const { seed, sample, start, stop, changes } = options;
  const { text } = await ask('recipe-expand', { template: json(recipe), recipe: 'true', seed: json(seed), sample: json(sample),
    start: json(start), stop: json(stop), changes: json(changes) }, options);
  return warned(text);
}

/** The words of the recipe language, with their place, status and meaning. */
export async function recipeKeywords(options = {}) {
  return JSON.parse((await ask('recipe-keywords', undefined, options)).text);
}

const calibrationOptions = ({ coverages, multiTargetPolicy, smallSamplePolicy, unit, groupBy, trainingUnitIds }) =>
  `{${Object.entries({ coverages: list(coverages), multi_target_policy: json(multiTargetPolicy), small_sample_policy: json(smallSamplePolicy),
    unit: json(unit), group_by: list(groupBy), training_unit_ids: list(trainingUnitIds) })
    .filter(([, value]) => value !== undefined).map(([name, value]) => `"${name}":${value}`)}}`;

/** Calibrate the intervals or class sets of the model of a recipe on a labelled dataset that it
 * never saw. With `archive`, the `.n4a` file `model` is written there with its calibration. */
export async function calibratePipeline(model, data, options = {}) {
  const { text } = await audit('conformal-pipeline', model, {
    dataset: await recordOf(data, options), partition: json(options.partition), options: calibrationOptions(options),
  }, options, options.archive);
  return warned(text);
}

/** Intervals or class sets of the predictions of a model, with their coverage when `data` has
 * targets. A `.n4a` file that holds its calibration does not need `calibration`. */
export async function predictIntervals(model, data, calibration, options = {}) {
  const { text } = await audit('conformal-pipeline', model, {
    dataset: await recordOf(data, options), partition: json(options.partition), calibration: json(calibration),
  }, options);
  return warned(text);
}

async function auditMembers({ mode, partition, sliceBy, trainingIds, calibration }, options) {
  const made = calibration?.dataset === undefined;
  const cohort = made ? undefined : `{"dataset":${await recordOf(calibration.dataset, options)},"options":${calibrationOptions(calibration)}`
    + `${calibration.partition === undefined ? '' : `,"partition":${json(calibration.partition)}`}}`;
  return { mode: json(mode), partition: json(partition), slice_by: list(sliceBy), training_ids: list(trainingIds),
    calibration: cohort, calibrated: made ? json(calibration) : undefined };
}

/** Errors of a model on `data`, as it is and after each change of its spectra. */
export async function pipelineRobustness(model, data, scenarios, options = {}) {
  const { text } = await audit('robustness-pipeline', model, {
    dataset: await recordOf(data, options), scenarios: json(scenarios), sources: list(options.sources), operands: json(options.operands),
    training: options.training === undefined ? undefined : await recordOf(options.training, options), ...await auditMembers(options, options),
  }, options);
  return warned(text);
}

/** The records of `datasets` after one change of their spectra, for a model outside a recipe.
 * Give together the datasets of one scenario: each row then has its own draw. */
export async function changeSpectra(datasets, scenario, options = {}) {
  const texts = await Promise.all(datasets.map((dataset) => recordOf(dataset, options)));
  const { text } = await ask('robustness-datasets', { datasets: `[${texts}]`, scenario: json(scenario), sources: list(options.sources) },
    options, { library: true });
  return JSON.parse(text).datasets;
}

/** The robustness report of a model outside a recipe, from its predictions: `points` and, with a
 * calibration, `calibration`, both with `sample_ids`, `values` and the `classes` of probabilities.
 * Each item of `scenarios` also has its `scenario`. */
export async function robustnessReport(data, reference, scenarios, options = {}) {
  const { text } = await ask('robustness-predictions', {
    dataset: await recordOf(data, options), reference: json(reference), scenarios: json(scenarios), ...await auditMembers(options, options),
  }, options, { library: true });
  return warned(text);
}
