// The model of a run: train, predict, train again, read the results, save and load.
import { ask, call, fullPath, isPath, needsNode, onPage, warned } from './core.js';
import { asDataset, dataset, datasetText, members, newRows, check_options } from './dataset.js';
import { answered, exactJson, isAnswer, list, object, optional, textOf, tokens } from './json.js';
import { isRecipe, recipeText } from './recipe.js';

/** What `run`, `retrain`, `run_multimodal` and `load_model` give. `kind` is `run`, `runs` for several
 * recipes or datasets, `fit` for the model of a transfer, or `multimodal`. */
export class Model {
  #text; #parsed;
  constructor(kind, { text, archive }) {
    this.kind = kind; this.#text = text; this.archive = archive; this.charts = [];
  }
  get #answer() { return this.#parsed ??= this.#text === undefined ? {} : answered(this.#text); }
  /** The name of the run, or the names of the runs. */
  get run_id() { const one = (run) => run.results?.manifest.run_id; return this.kind === 'runs' ? this.#answer.runs.map(one) : one(this.#answer); }
  get config() { return this.#answer.config; }
  /** The training: folds, predictions, scores, choices and warnings. */
  get outcome() { return this.kind === 'multimodal' ? this.#answer.target_models.map(({ model }) => model.training_outcome) : this.#answer.training_outcome; }
  /** The warnings, the notices, the seeds and the searches of the run. */
  get run() { return this.#answer.results?.manifest.run; }
  /** The rows after the steps of a recipe without a model. */
  get blocks() { return this.kind === 'runs' ? this.#answer.runs.map((run) => run.blocks) : this.#answer.blocks; }
  /** The recipes whose operator failed in cross-validation, with places from 0. */
  get failed() { return this.#answer.failed; }
  get text() { return this.#text; }
  toJSON() { return this.#answer; }
}

/** A recipe with its options and its last model. */
export class Session {
  model;
  constructor(pipeline, options) { this.pipeline = pipeline; this.options = options; }
  /** Train the recipe. An option given here goes before the one of the session. */
  async run(dataset, options) {
    if (this.pipeline === undefined) throw new TypeError('This session has no recipe: give one to session');
    return this.model = await run(this.pipeline, dataset, { ...this.options, ...options });
  }
}
export const session = (pipeline, options) => new Session(pipeline, options);

/** A `.n4a` file: its path or its bytes. */
export const isModelFile = (value) => isPath(value) || value instanceof Uint8Array;

/** Core's exact text of a model or of an answer. */
export function native_json(object) {
  if (object instanceof Model && object.text !== undefined) return object.text;
  if (!isAnswer(object)) throw new TypeError('This object holds no JSON of Core');
  return textOf(object);
}

/** The model that a user gives: a result, a session, or the path or the bytes of a `.n4a` file. */
export async function asModel(value, select = true) {
  if (value instanceof Session) {
    if (!value.model) throw new TypeError('This session has no model yet: call session.run(dataset)');
    value = value.model;
  }
  if (isPath(value) || value instanceof Uint8Array) value = await load_model(value);
  if (!(value instanceof Model)) throw new TypeError('The model is the result of run, a session, or a .n4a file');
  return select && value.kind === 'runs' ? model(value) : value;
}

/** The members of a request that name a model, and its file when it is a model of one fit. */
export async function source(value) {
  const from = await asModel(value);
  return { kind: from.kind, model: from.text, archive: from.archive };
}

const RUN = ['name', 'random_state', 'refit', 'selection', 'tuning', 'n_jobs', 'checkpoint', 'save_artifacts', 'workspace_path', 'save_charts',
  'results_path', 'test_data', 'source_id', 'prediction_names', 'progress'];

/** Train a recipe on a dataset: cross-validation, choice, and the final model. Lists of recipes or of
 * datasets give every pair, ranked together. */
export async function run(pipeline, dataset, options) {
  const o = check_options(options, RUN), { n_jobs, checkpoint, results_path, save_artifacts = !onPage(), save_charts = true } = o;
  for (const [name, value] of Object.entries({ n_jobs, checkpoint, results_path, workspace_path: o.workspace_path, save_artifacts: save_artifacts || undefined, storage: o.tuning?.storage }))
    if (value !== undefined) needsNode(name);
  const { score_data, calibration_data, progress_callback, ...tuning } = o.tuning ?? {}, follow = { task: o.progress };
  if (progress_callback) follow.trials = (checkpoint) => progress_callback({ checkpoint });
  for (const [name, one] of Object.entries({ progress: o.progress, progress_callback })) if (one !== undefined && typeof one !== 'function') throw new TypeError(`${name} is a function`);
  if (tuning.storage !== undefined) tuning.storage = await fullPath(tuning.storage);
  const recipes = !o.tuning && Array.isArray(pipeline) && pipeline.length && pipeline.every(isRecipe) ? pipeline : [pipeline];
  const datasets = Array.isArray(dataset) && dataset.length && !isNumeric(dataset[0]) ? dataset : [dataset];
  const texts = await Promise.all(recipes.map(recipeText));
  const beside = { prediction_names: o.prediction_names && list(o.prediction_names), name: optional(o.name), random_state: optional(o.random_state), refit: o.refit === undefined ? undefined : exactJson(o.refit ?? false), selection: optional(o.selection),
    tuning: o.tuning && exactJson(tuning) };
  const workspace = save_artifacts ? await fullPath(o.workspace_path ?? await get_active_workspace()) : undefined;
  const extra = {
    charts: String(Boolean(save_charts && save_artifacts)), score_data: score_data && await datasetText(score_data),
    calibration_data: calibration_data && await datasetText(calibration_data), test_data: o.test_data && await datasetText(o.test_data),
  };
  const items = await Promise.all(datasets.map(async (one) => ({ ...await members(one), ...extra })));
  const computing = { n_jobs: optional(n_jobs), checkpoint: optional(await fullPath(checkpoint)), workspace: optional(workspace), results_path: optional(await fullPath(results_path)) };
  let request;
  if (texts.length === 1 && items.length === 1) request = { ...items[0], pipeline: texts[0], ...beside, ...computing };
  else request = { datasets: `[${items.map(object)}]`, pipelines: `[${texts}]`, ...beside, ...computing };
  const { text } = await ask('run', request, { flags: { source_id: o.source_id }, follow });
  const made = new Model('datasets' in request ? 'runs' : 'run', { text });
  if (save_charts && save_artifacts) made.charts = await draw(text, workspace);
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
export async function run_multimodal(data, pipeline, source_policies) {
  needsNode('a multimodal model');
  return new Model('multimodal', await ask('run_multimodal', {
    dataset: await datasetText(data), pipeline: await recipeText(pipeline), source_policies: exactJson([source_policies].flat(), true) }));
}

const rowsOf = async (data, options) => {
  const { sample_ids } = check_options(options, ['sample_ids']);
  return newRows(sample_ids ? { X: data, sample_ids } : data);
};

/** Predict new rows. `raw_values` holds the numbers and `y_pred` gives the class labels when available. */
export async function predict(model, data, options) {
  const { text, archive } = await asModel(model, false);
  return warned(await call('predict', { model: text, ...await rowsOf(data, options) }, { archive }));
}

/** The rows after the fitted steps of a model, as each model of the recipe reads them. `step` names one of
 * `results(run, 'steps')`, by its name or its node, for the rows after this step. */
export async function transform(model, data, step, options) {
  const { kind, model: text, archive } = await source(model);
  if (kind === 'multimodal') throw new TypeError('A model of run_multimodal does not give its steps');
  return warned(await call('transform', { model: text, ...await rowsOf(data, options), step: optional(step) }, { archive })).tables;
}

/** Fit a model again on new rows. `mode: 'transfer'` keeps its fitted steps and fits its last model, or
 * `new_model`, a step of the recipe language. `random_state` is the seed of a full training. */
export async function retrain(source, data, options) {
  const { mode = 'full', new_model, random_state } = check_options(options, ['mode', 'new_model', 'random_state']), { kind, text, archive } = await asModel(source);
  const { record, beside: { operands, folds } } = await asDataset(data);
  const request = { mode: optional(mode), model: text, dataset: record, operands, folds, new_model: new_model === undefined ? undefined : await recipeText(new_model), random_state: optional(random_state) };
  let made;
  if (kind === 'multimodal') {
    made = new Model(kind, await ask('native-multimodal-retrain', request));
  } else if (kind === 'run' && mode === 'full') {
    made = new Model(kind, await ask('retrain', request));
  } else {
    const answer = await ask('retrain', request, { archive, makes: true });
    warned(JSON.parse(answer.text));
    made = new Model('fit', { archive: answer.made });
  }
  if (source instanceof Session) source.model = made;
  return made;
}

const READS = ['top', 'best', 'query', 'report', 'models', 'classes', 'notes', 'validate', 'compare', 'summary', 'steps'];

/** Read the scored rows of a run, of an experiment or of a workspace: `top`, `best`, `query`, `report`,
 * `models`, `compare`, `summary`, `classes`, `steps`, `notes` or `validate`. The options are those of the
 * command results, as `n`, `metric`, `group_by` and `filters`. */
export async function results(object, what = 'top', options = {}) {
  if (!READS.includes(what)) throw new TypeError(`results reads ${READS.join(', ')}`);
  const request = { ...options, name: what };
  for (const name of ['group_by', 'by', 'metrics']) if (typeof request[name] === 'string') request[name] = [request[name]];
  if (what === 'top' || what === 'query') request.arrays ??= true;
  const read = object instanceof Session ? object.model : object;
  let members_;
  if (read instanceof Model && read.text !== undefined) members_ = { model: read.text };
  else if (read?.kind === 'workspace') members_ = { results: await stored(read) };
  else if (read?.kind === 'experiment') members_ = { results: `[${textOf(read)}]` };
  else throw new TypeError('results reads the result of run, an experiment or a workspace');
  const { rows } = await call('results', { ...members_, request: exactJson(request, true) });
  if (what === 'best') return Object.fromEntries(Object.entries(rows[0]).map(([part, row]) => [part, scored(row)]));
  if (what === 'classes') return rows[0].classes;
  if (what === 'notes' || what === 'validate') return rows[0];
  if (what === 'models') return rows.map((row) => ({ ...row, cv_entry: scored(row.cv_entry), final_entry: scored(row.final_entry) }));
  return what === 'steps' ? rows : rows.map(scored);
}

async function stored(space) {
  return (await ask('workspace-results', undefined, { flags: { workspace: space.path } })).text;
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
export async function model(object, row = {}) {
  const place = typeof row === 'string' ? { run_id: row } : row;
  if (object?.kind === 'workspace') {
    if (!place.run_id) throw new TypeError('Name the run of the workspace');
    const [{ workspace }, { mkdtemp, rm }, { tmpdir }, { join }] = await Promise.all([import('./workspace.js'), import('node:fs/promises'), import('node:os'), import('node:path')]);
    const folder = await mkdtemp(join(tmpdir(), 'nirs4all-'));
    try {
      await workspace(object, 'export_model', { run_id: place.run_id, destination: join(folder, 'model.n4a'), read_only: true });
      return await load_model(join(folder, 'model.n4a'));
    } finally { await rm(folder, { recursive: true, force: true }); }
  }
  const read = object instanceof Session ? object.model : object;
  if (!(read instanceof Model) || read.text === undefined) throw new TypeError('model reads the result of run');
  const names = ['run_id', 'variant_id', 'model_id', 'model_name', 'fold_id'].filter((name) => place[name] !== undefined && place[name] !== null);
  return new Model('run', await ask('model', { model: read.text, row: names.length ? exactJson(Object.fromEntries(names.map((name) => [name, place[name]]))) : undefined }));
}

/** The values that say how much each column counts in the predictions of a run: SHAP by default. */
export async function explain(model, data, options) {
  const { kind, model: text } = await source(model), { sample_ids, ...how } = options ?? {};
  if (kind !== 'run') throw new TypeError('Only the model of a run has an explanation');
  return warned(await call('explain', { model: text, ...await rowsOf(data, sample_ids && { sample_ids }), options: exactJson(how, true) }));
}

/** Write a model to a `.n4a` file, or the record of a run to a `.json` file, and give the path. Without
 * `path`, the bytes of the `.n4a` file. */
export async function export_model(object, path) {
  const { kind, model: text, archive } = await source(object);
  if (path === undefined) {
    if (kind === 'multimodal') throw new TypeError('A multimodal model has no .n4a file: give the path of a .json file');
    return archive?.slice() ?? (await ask('export', text, { makes: true })).made;
  }
  needsNode('a path');
  const destination = await fullPath(path);
  if (kind === 'fit') { await (await import('node:fs/promises')).writeFile(destination, archive); return destination; }
  return (await call(kind === 'multimodal' ? 'native-multimodal-export' : 'export', text, { flags: { destination } })).path ?? destination;
}

/** Read a model from the path or the bytes of its `.n4a` file, or from its `.json` record. */
export async function load_model(path) {
  if (typeof path === 'string') {
    let text = path;
    if (isPath(path)) {
      needsNode('a path');
      path = await fullPath(path);
      text = /\.json$/i.test(path) ? await (await import('node:fs/promises')).readFile(path, 'utf8') : undefined;
    }
    if (text !== undefined) {
      const kind = JSON.parse(text).target_models ? 'multimodal' : 'run';
      return new Model(kind, await ask(kind === 'run' ? 'load_model' : 'native-multimodal-load', text));
    }
  }
  const { kind } = await call('model-file', undefined, { archive: path });
  if (kind === 'run') return new Model('run', await ask('load_model', undefined, { archive: path }));
  return new Model('fit', { archive: typeof path === 'string' ? new Uint8Array(await (await import('node:fs/promises')).readFile(path)) : path.slice() });
}

/** A session with the model of a `.n4a` file. */
export async function load_session(path) {
  const made = session();
  made.model = await load_model(path);
  return made;
}

/** What a `.n4a` file holds: its format, its members and the parts of its model. No model is loaded. */
export const inspect_n4a = async (path) => call('inspect_n4a', undefined, { archive: typeof path === 'string' ? await fullPath(path) : path });

/** Whether a model was trained on `data`: the same samples, names, values and partitions. */
export async function trained_on(object, data) {
  return (await call('trained_on', { model: (await source(object)).model, dataset: await datasetText(data) })).trained_on;
}

/** The classes of new measured `values`, for a score of a `prediction` whose model cuts its target: `values`,
 * with null for a value left out, `validity_mask` and `task_type`. null when no step cuts the target. False in
 * `validity_mask` leaves a value out, as a missing one is. */
export async function scoring_targets(prediction, values, validity_mask) {
  const { cut_points, outputs } = prediction;
  const rows = (table) => Array.from(table, (row) => typeof row === 'object' && row !== null ? Array.from(row) : row);
  return (await call('scoring_targets', {
    prediction: JSON.stringify({ cut_points, outputs }), values: JSON.stringify(rows(values)),
    ...(validity_mask == null ? {} : { validity_mask: JSON.stringify(rows(validity_mask)) }),
  })).scoring;
}

/** For each source, the columns of `data`, from 0, that hold the bands of a training, in its order. `trained`
 * is a model or the dataset of a training. A missing band is refused. */
export async function training_columns(object, data) {
  const isModel = object instanceof Model || object instanceof Session || object instanceof Uint8Array || isPath(object) && /\.n4a$/i.test(object);
  const from = isModel ? { model: (await source(object)).model } : { trained: await datasetText(object) };
  return warned(await call('training_columns', { given: await datasetText(data), ...from })).columns;
}

/** The folder where `run` keeps its results. */
export async function get_active_workspace() { return fullPath(process.env.NIRS4ALL_WORKSPACE || 'workspace'); }

/** Choose this folder. An empty one gives the default back. */
export async function set_active_workspace(path) {
  needsNode('a workspace');
  if (path) process.env.NIRS4ALL_WORKSPACE = await fullPath(path); else delete process.env.NIRS4ALL_WORKSPACE;
  return get_active_workspace();
}

/** Descriptive scores of arrays, or the pooled and mean scores of validation folds. */
export async function diagnostics(request) {
  return numbers(await call('diagnostics', exactJson(request, true)));
}
