// The model of a run: train, predict, train again, read the results, save and load.
import { ask, call, fullPath, isPath, needsNode, onPage, warned } from './core.js';
import { asDataset, dataset, datasetText, members, newRows, options } from './dataset.js';
import { answered, exactJson, isAnswer, list, object, optional, snake, textOf, tokens } from './json.js';
import { isRecipe, recipeText } from './recipe.js';

/** What `run`, `retrain`, `runMultimodal` and `loadModel` give. `kind` is `run`, `runs` for several
 * recipes or datasets, `fit` for the model of a transfer, or `multimodal`. */
export class Model {
  #text; #parsed;
  constructor(kind, { text, archive }) {
    this.kind = kind; this.#text = text; this.archive = archive; this.charts = [];
  }
  get #answer() { return this.#parsed ??= this.#text === undefined ? {} : answered(this.#text); }
  /** The name of the run, or the names of the runs. */
  get runId() { const one = (run) => run.results?.manifest.run_id; return this.kind === 'runs' ? this.#answer.runs.map(one) : one(this.#answer); }
  get config() { return this.#answer.config; }
  /** The training: folds, predictions, scores, choices and warnings. */
  get outcome() { return this.kind === 'multimodal' ? this.#answer.target_models.map(({ model }) => model.training_outcome) : this.#answer.training_outcome; }
  /** The warnings, the notices, the seeds and the searches of the run. */
  get run() { return this.#answer.results?.manifest.run; }
  /** The rows after the steps of a recipe without a model. */
  get blocks() { return this.#answer.blocks; }
  /** The recipes whose operator failed in cross-validation, with places from 0. */
  get failed() { return this.#answer.failed; }
  get text() { return this.#text; }
  toJSON() { return this.#answer; }
}

/** A recipe with its options and its last model. */
export class Session {
  model;
  constructor(pipeline, given) { this.pipeline = pipeline; this.options = given; }
  /** Train the recipe. An option given here goes before the one of the session. */
  async run(data, given) {
    if (this.pipeline === undefined) throw new TypeError('This session has no recipe: give one to session');
    return this.model = await run(this.pipeline, data, { ...this.options, ...given });
  }
}
export const session = (pipeline, given) => new Session(pipeline, given);

/** A `.n4a` file: its path or its bytes. */
export const isModelFile = (value) => isPath(value) || value instanceof Uint8Array;

/** Core's exact text of a model or of an answer. */
export function nativeJSON(value) {
  if (value instanceof Model && value.text !== undefined) return value.text;
  if (!isAnswer(value)) throw new TypeError('This object holds no JSON of Core');
  return textOf(value);
}

/** The model that a user gives: a result, a session, or the path or the bytes of a `.n4a` file. */
export async function asModel(value) {
  if (value instanceof Session) {
    if (!value.model) throw new TypeError('This session has no model yet: call session.run(dataset)');
    value = value.model;
  }
  if (isPath(value) || value instanceof Uint8Array) value = await loadModel(value);
  if (!(value instanceof Model)) throw new TypeError('The model is the result of run, a session, or a .n4a file');
  return value.kind === 'runs' ? model(value) : value;
}

/** The members of a request that name a model, and its file when it is a model of one fit. */
export async function source(value) {
  const from = await asModel(value);
  return { kind: from.kind, model: from.text, archive: from.archive };
}

const RUN = ['name', 'randomState', 'refit', 'selection', 'tuning', 'nJobs', 'checkpoint', 'saveArtifacts', 'workspacePath', 'saveCharts',
  'resultsPath', 'testData', 'sourceId', 'predictionNames', 'progress'];

/** Train a recipe on a dataset: cross-validation, choice, and the final model. Lists of recipes or of
 * datasets give every pair, ranked together. */
export async function run(pipeline, data, given) {
  const o = options(given, RUN), { nJobs, checkpoint, resultsPath, saveArtifacts = !onPage(), saveCharts = true } = o;
  for (const [name, value] of Object.entries({ nJobs, checkpoint, resultsPath, workspacePath: o.workspacePath, saveArtifacts: saveArtifacts || undefined, storage: o.tuning?.storage }))
    if (value !== undefined) needsNode(name);
  const { score_data, calibration_data, progressCallback, ...tuning } = o.tuning ?? {}, follow = { task: o.progress };
  if (progressCallback) follow.trials = (checkpoint) => progressCallback({ checkpoint });
  for (const [name, one] of Object.entries({ progress: o.progress, progressCallback })) if (one !== undefined && typeof one !== 'function') throw new TypeError(`${name} is a function`);
  if (tuning.storage !== undefined) tuning.storage = await fullPath(tuning.storage);
  const recipes = !o.tuning && Array.isArray(pipeline) && pipeline.length && pipeline.every(isRecipe) ? pipeline : [pipeline];
  const datasets = Array.isArray(data) && data.length && !isNumeric(data[0]) ? data : [data];
  const texts = await Promise.all(recipes.map(recipeText));
  const beside = { name: optional(o.name), random_state: optional(o.randomState), refit: o.refit === undefined ? undefined : exactJson(o.refit ?? false), selection: optional(o.selection),
    tuning: o.tuning && exactJson(tuning) };
  const workspace = saveArtifacts ? await fullPath(o.workspacePath ?? await getActiveWorkspace()) : undefined;
  const extra = {
    charts: String(Boolean(saveCharts && saveArtifacts)), score_data: score_data && await datasetText(score_data),
    calibration_data: calibration_data && await datasetText(calibration_data), test_data: o.testData && await datasetText(o.testData),
  };
  const items = await Promise.all(datasets.map(async (one) => ({ ...await members(one), ...extra })));
  const computing = { n_jobs: optional(nJobs), checkpoint: optional(await fullPath(checkpoint)), workspace: optional(workspace), results_path: optional(await fullPath(resultsPath)) };
  let request;
  if (texts.length === 1 && items.length === 1) request = { ...items[0], pipeline: texts[0], prediction_names: o.predictionNames && list(o.predictionNames), ...beside, ...computing };
  else request = { datasets: `[${items.map(object)}]`, pipelines: `[${texts}]`, ...beside, ...computing };
  const { text } = await ask('pipeline-run', request, { flags: { source_id: o.sourceId }, follow });
  const made = new Model('datasets' in request ? 'runs' : 'run', { text });
  if (saveCharts && saveArtifacts) made.charts = await draw(text, workspace);
  return made;
}
const isNumeric = (row) => Array.isArray(row) || ArrayBuffer.isView(row);

// The chart steps of a run, in charts/ of its workspace.
async function draw(text, workspace) {
  const answer = tokens(text), pictures = [];
  for (const { charts = [], results: { manifest } = {} } of answer.runs ?? [answer]) {
    if (!charts.length) continue;
    const { mkdir } = await import('node:fs/promises'), folder = await fullPath(`${workspace}/charts/${manifest.run_id.replaceAll(':', '-')}`);
    await mkdir(folder, { recursive: true });
    for (const [place, { keyword, description }] of charts.entries()) {
      const destination = `${folder}/${String(place + 1).padStart(2, '0')}_${keyword}.png`;
      try {
        pictures.push(await call('chart', exactJson(description), { flags: { destination } }));
      } catch (error) {
        console.warn(`The chart ${keyword} was not drawn: ${error.message}`);
      }
    }
  }
  return pictures;
}

/** Train several sources, each one after its own steps. A source policy says what a missing source does. */
export async function runMultimodal(data, pipeline, sourcePolicies) {
  needsNode('a multimodal model');
  return new Model('multimodal', await ask('native-multimodal-run', {
    dataset: await datasetText(data), pipeline: await recipeText(pipeline), source_policies: exactJson([sourcePolicies].flat(), true) }));
}

const rowsOf = async (data, given) => {
  const { sampleIds } = options(given, ['sampleIds']);
  return newRows(sampleIds ? { X: data, sampleIds } : data);
};
const shaped = (values, count) => {
  if (!Array.isArray(values) || !values.length || Array.isArray(values[0]) && values[0].length > 1) return values;
  return values.length === count ? values.flat() : values;
};

// The rows of an answer: one value for each, or one list for each when the model has several targets.
function prediction(answer) {
  const block = answer.outputs[0].predictions[0], count = block.sample_ids.length, scores = answer.classification_probabilities?.[0];
  return Object.assign(answer, {
    y_pred: shaped(answer.labels ?? block.values, count), sample_ids: block.sample_ids, target_names: block.target_names,
    y_proba: scores?.values, class_names: scores && answer.class_labels,
  });
}

/** Predict new rows: a matrix with `sampleIds`, `{ X, sampleIds, metadata }`, or a dataset. The answer has
 * `y_pred`, `sample_ids` and, for a classifier, `y_proba` and `class_names`. */
export async function predict(value, data, given) {
  const { kind, model: text, archive } = await source(value);
  if (kind === 'multimodal') {
    const { sampleIds } = options(given, ['sampleIds']);
    const answer = await call('native-multimodal-predict', { model: text, dataset: await datasetText(sampleIds ? { X: data, sampleIds } : data) });
    const parts = answer.target_results.map(({ replay }) => prediction({ ...replay }));
    return Object.assign(answer, { ...parts[0], outputs: undefined, target_names: answer.target_results.map(({ target_name: name }) => name),
      y_pred: parts.length === 1 ? parts[0].y_pred : parts[0].sample_ids.map((_, row) => parts.map(({ y_pred }) => y_pred[row])) });
  }
  const rows = await rowsOf(data, given);
  const answer = kind === 'fit' ? call('model-predict', rows, { archive }) : call('pipeline-predict', { model: text, ...rows });
  return prediction(warned(await answer));
}

/** The rows after the fitted steps of a model, as each model of the recipe reads them. `step` names one of
 * `results(run, 'steps')`, by its name or its node, for the rows after this step. */
export async function transform(value, data, step, given) {
  const { kind, model: text, archive } = await source(value);
  if (kind === 'multimodal') throw new TypeError('A model of runMultimodal does not give its steps');
  return warned(await call('pipeline-transform', { model: text, ...await rowsOf(data, given), step: optional(step) }, { archive })).tables;
}

/** Fit a model again on new rows. `mode: 'transfer'` keeps its fitted steps and fits its last model, or
 * `newModel`, a step of the recipe language. `randomState` is the seed of a full training. */
export async function retrain(value, data, given) {
  const { mode = 'full', newModel, randomState } = options(given, ['mode', 'newModel', 'randomState']), { kind, model: text, archive } = await source(value);
  const { record, beside: { operands } } = await asDataset(data);
  let made;
  if (kind === 'multimodal') {
    if (mode !== 'full') throw new TypeError('A multimodal model has no transfer');
    if (randomState !== undefined) throw new TypeError('A multimodal model takes no randomState');
    made = new Model(kind, await ask('native-multimodal-retrain', { model: text, dataset: record }));
  } else if (kind === 'run' && mode === 'full' && newModel === undefined) {
    made = new Model(kind, await ask('pipeline-retrain', { model: text, dataset: record, operands, random_state: optional(randomState) }));
  } else {
    const answer = await ask('model-retrain', { mode: optional(mode), model: text, dataset: record, new_model: newModel && await recipeText(newModel), random_state: optional(randomState) }, { archive, makes: true });
    warned(JSON.parse(answer.text));
    made = new Model('fit', { archive: answer.made });
  }
  if (value instanceof Session) value.model = made;
  return made;
}

const READS = ['top', 'best', 'query', 'report', 'models', 'classes', 'notes', 'validate', 'compare', 'summary', 'steps'];

/** Read the scored rows of a run, of an experiment or of a workspace: `top`, `best`, `query`, `report`,
 * `models`, `compare`, `summary`, `classes`, `steps`, `notes` or `validate`. The options are those of the
 * command results-read, as `n`, `metric`, `groupBy` and `filters`. */
export async function results(object_, what = 'top', given = {}) {
  if (!READS.includes(what)) throw new TypeError(`results reads ${READS.join(', ')}`);
  const request = { ...snake(given), name: what };
  for (const name of ['group_by', 'by', 'metrics']) if (typeof request[name] === 'string') request[name] = [request[name]];
  if (what === 'top' || what === 'query') request.arrays ??= true;
  const read = object_ instanceof Session ? object_.model : object_;
  let members_;
  if (read instanceof Model && read.text !== undefined) members_ = { model: read.text };
  else if (read?.kind === 'workspace') members_ = { results: await stored(read) };
  else if (read?.kind === 'experiment') members_ = { results: `[${textOf(read)}]` };
  else throw new TypeError('results reads the result of run, an experiment or a workspace');
  const { rows } = await call('results-read', { ...members_, request: exactJson(request, true) });
  if (what === 'best') return Object.fromEntries(Object.entries(rows[0]).map(([part, row]) => [part, scored(row)]));
  if (what === 'classes') return rows[0].classes;
  if (what === 'notes' || what === 'validate') return rows[0];
  if (what === 'models') return rows.map((row) => ({ ...row, cv_entry: scored(row.cv_entry), final_entry: scored(row.final_entry) }));
  return what === 'steps' ? rows : rows.map(scored);
}

async function stored(space) {
  const { workspace } = await import('./workspace.js');
  const { runs } = await workspace(space, 'list', { readOnly: true });
  const runId = runs.filter(({ profile }) => profile === 'nirs4all.experiment.v2').map(({ run_id: id }) => id);
  return runId.length ? textOf(await workspace(space, 'query', { runId, readOnly: true })) : '[]';
}

// Several targets or classes give one list for each row, and a target that nobody knows is null.
function scored(row) {
  if (!row || typeof row !== 'object') return row;
  const made = { ...row };
  if (made.best_params) made.best_params = numbers(made.best_params);
  if (made.y_true && made.y_true_mask) made.y_true = made.y_true.map((value, place) => (made.y_true_mask[place] ? value : null));
  for (const name of ['y_true', 'y_pred', 'y_proba']) {
    const [rows, width] = made[`${name}_shape`] ?? [];
    if (made[name] && width !== undefined && (width > 1 || name === 'y_proba'))
      made[name] = Array.from({ length: rows }, (_, one) => made[name].slice(one * width, (one + 1) * width));
  }
  return made;
}

function numbers(value) {
  if (Array.isArray(value)) return value.map(numbers);
  if (!value || typeof value !== 'object') return value;
  const entries = Object.entries(value);
  if (entries.length === 1 && ['nan', 'inf', '-inf'].includes(value.float))
    return { nan: NaN, inf: Infinity, '-inf': -Infinity }[value.float];
  return Object.fromEntries(entries.map(([name, item]) => [name, numbers(item)]));
}

/** The model of one row of the results: a row of `results`, or the name of a run. By default it is
 * the best model; a workspace needs a run. */
export async function model(from, row = {}) {
  const place = typeof row === 'string' ? { run_id: row } : row;
  if (from?.kind === 'workspace') {
    if (!place.run_id) throw new TypeError('Name the run of the workspace');
    const [{ workspace }, { mkdtemp, rm }, { tmpdir }, { join }] = await Promise.all([import('./workspace.js'), import('node:fs/promises'), import('node:os'), import('node:path')]);
    const folder = await mkdtemp(join(tmpdir(), 'nirs4all-'));
    try {
      await workspace(from, 'export_model', { runId: place.run_id, destination: join(folder, 'model.n4a'), readOnly: true });
      return await loadModel(join(folder, 'model.n4a'));
    } finally { await rm(folder, { recursive: true, force: true }); }
  }
  const read = from instanceof Session ? from.model : from;
  if (!(read instanceof Model) || read.text === undefined) throw new TypeError('model reads the result of run');
  const names = ['run_id', 'variant_id', 'model_id', 'model_name', 'fold_id'].filter((name) => place[name] !== undefined && place[name] !== null);
  return new Model('run', await ask('pipeline-model', { model: read.text, row: names.length ? exactJson(Object.fromEntries(names.map((name) => [name, place[name]]))) : undefined }));
}

/** The values that say how much each column counts in the predictions of a run: SHAP by default. */
export async function explain(value, data, given) {
  const { kind, model: text } = await source(value), { sampleIds, ...how } = given ?? {};
  if (kind !== 'run') throw new TypeError('Only the model of a run has an explanation');
  return warned(await call('pipeline-explain', { model: text, ...await rowsOf(data, sampleIds && { sampleIds }), options: exactJson(snake(how), true) }));
}

/** Write a model to a `.n4a` file, or the record of a run to a `.json` file, and give the path. Without
 * `path`, the bytes of the `.n4a` file. */
export async function exportModel(value, path) {
  const { kind, model: text, archive } = await source(value);
  if (path === undefined) {
    if (kind === 'multimodal') throw new TypeError('A multimodal model has no .n4a file: give the path of a .json file');
    return archive?.slice() ?? (await ask('pipeline-export', text, { makes: true })).made;
  }
  needsNode('a path');
  const destination = await fullPath(path);
  if (kind === 'fit') { await (await import('node:fs/promises')).writeFile(destination, archive); return destination; }
  return (await call(kind === 'multimodal' ? 'native-multimodal-export' : 'pipeline-export', text, { flags: { destination } })).path ?? destination;
}

/** Read a model from the path or the bytes of its `.n4a` file, or from its `.json` record. */
export async function loadModel(file) {
  if (typeof file === 'string') {
    let text = file;
    if (isPath(file)) {
      needsNode('a path');
      file = await fullPath(file);
      text = /\.json$/i.test(file) ? await (await import('node:fs/promises')).readFile(file, 'utf8') : undefined;
    }
    if (text !== undefined) {
      const kind = JSON.parse(text).target_models ? 'multimodal' : 'run';
      return new Model(kind, await ask(kind === 'run' ? 'pipeline-load' : 'native-multimodal-load', text));
    }
  }
  const { kind } = await call('model-file', undefined, { archive: file });
  if (kind === 'run') return new Model('run', await ask('pipeline-load', undefined, { archive: file }));
  return new Model('fit', { archive: typeof file === 'string' ? new Uint8Array(await (await import('node:fs/promises')).readFile(file)) : file.slice() });
}

/** A session with the model of a `.n4a` file. */
export async function loadSession(path) {
  const made = session();
  made.model = await loadModel(path);
  return made;
}

/** What a `.n4a` file holds: its format, its members and the parts of its model. No model is loaded. */
export const inspectN4a = async (file) => call('n4a-inspect', undefined, { archive: typeof file === 'string' ? await fullPath(file) : file });

/** Whether a model was trained on `data`: the same samples, names, values and partitions. */
export async function trainedOn(value, data) {
  return (await call('pipeline-trained-on', { model: (await source(value)).model, dataset: await datasetText(data) })).trained_on;
}

/** The classes of new measured `values`, for a score of a `prediction` whose model cuts its target: `values`,
 * with null for a value left out, `validity_mask` and `task_type`. null when no step cuts the target. False in
 * `validityMask` leaves a value out, as a missing one is. */
export async function scoringTargets(prediction, values, validityMask) {
  const { cut_points, outputs } = prediction;
  const rows = (table) => Array.from(table, (row) => typeof row === 'object' && row !== null ? Array.from(row) : row);
  return (await call('scoring-targets', {
    prediction: JSON.stringify({ cut_points, outputs }), values: JSON.stringify(rows(values)),
    ...(validityMask == null ? {} : { validity_mask: JSON.stringify(rows(validityMask)) }),
  })).scoring;
}

/** For each source, the columns of `data`, from 0, that hold the bands of a training, in its order. `trained`
 * is a model or the dataset of a training. A missing band is refused. */
export async function trainingColumns(trained, data) {
  const isModel = trained instanceof Model || trained instanceof Session || trained instanceof Uint8Array || isPath(trained) && /\.n4a$/i.test(trained);
  const from = isModel ? { model: (await source(trained)).model } : { trained: await datasetText(trained) };
  return warned(await call('training-columns', { given: await datasetText(data), ...from })).columns;
}

/** The folder where `run` keeps its results. */
export async function getActiveWorkspace() { return fullPath(process.env.NIRS4ALL_WORKSPACE || 'workspace'); }

/** Choose this folder. An empty one gives the default back. */
export async function setActiveWorkspace(path) {
  needsNode('a workspace');
  if (path) process.env.NIRS4ALL_WORKSPACE = await fullPath(path); else delete process.env.NIRS4ALL_WORKSPACE;
  return getActiveWorkspace();
}

/** Descriptive scores of arrays, or the pooled and mean scores of validation folds. */
export async function diagnostics(request) {
  return numbers(await call('diagnostics', exactJson(snake(request), true)));
}
