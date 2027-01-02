// The fitted models: train, predict, train again, explain, save and load.
import { call, fullPath, isPath, needsNode, onPage, Request, store, warned } from './core.js';
import { addDataset, asDataset, check_options, newRows } from './dataset.js';
import { answered, exactJson, isAnswer, list, object, optional, textOf } from './json.js';
import { predict_onnx_neural } from './onnx-neural.js';
import { of, predictions } from './predictions.js';
import { recipeText, settings } from './recipe.js';
import { describedModel, Model, opened, Results } from './results.js';

/** A recipe with its options and its last model, the `Results` of `run` or a `Model`. */
export class Session {
  model;
  constructor(pipeline, options) { this.pipeline = pipeline; this.options = options; }
  /** Train the recipe. An option given here goes before the one of the session. */
  async run(dataset, options) {
    if (this.pipeline === undefined) throw new TypeError('This session has no recipe: give one to session');
    return run(this.pipeline, dataset, { session: this, ...options });
  }
}
export const session = (pipeline, options) => new Session(pipeline, options);

/** A `.n4a` file: its path or its bytes. */
export const isModelFile = (value) => isPath(value) || value instanceof Uint8Array;
export const isModel = (value) => [Results, Model, Session].some((kind) => value instanceof kind);

/** Core's exact text of an answer, as a calibration or an explanation. */
export function native_json(object) {
  if (!isAnswer(object)) throw new TypeError('This object holds no JSON of Core');
  return textOf(object);
}

/** The fitted state of what a user gives as a model: results, one model, a session, or the path or the
 * bytes of a file. */
export async function fittedOf(value) {
  if (value instanceof Session) {
    if (!value.model) throw new TypeError('This session has no model yet: call session.run(dataset)');
    value = value.model;
  }
  if (isModelFile(value)) return (await store()).file_model(value);
  if (!isModel(value)) throw new TypeError('The model is the result of run, one of its models, a session, or a .n4a file');
  return value.fitted();
}

const RUN = ['name', 'session', 'random_state', 'refit', 'selection', 'tuning', 'n_jobs', 'checkpoint', 'save_artifacts', 'workspace_path', 'save_charts',
  'results_path', 'test_data', 'source_id', 'prediction_names', 'progress', 'keep_predictions', 'keep_models'];

/** Train a recipe on a dataset: cross-validation, choice, and the final model. Lists of recipes or of
 * datasets give every pair, ranked together. */
export async function run(pipeline, dataset, options) {
  const o = check_options({ ...options?.session?.options, ...options }, RUN), { n_jobs, checkpoint, results_path, save_artifacts = !onPage(), save_charts = true } = o;
  for (const [name, value] of Object.entries({ n_jobs, checkpoint, results_path, workspace_path: o.workspace_path, save_artifacts: save_artifacts || undefined, storage: o.tuning?.storage }))
    if (value !== undefined) needsNode(name);
  const { score_data, calibration_data, progress_callback, ...tuning } = o.tuning ?? {}, follow = { task: o.progress };
  if (progress_callback) follow.trials = (checkpoint) => progress_callback({ checkpoint });
  for (const [name, one] of Object.entries({ progress: o.progress, progress_callback })) if (one !== undefined && typeof one !== 'function') throw new TypeError(`${name} is a function`);
  if (tuning.storage !== undefined) tuning.storage = await fullPath(tuning.storage);
  const datasets = Array.isArray(dataset) && dataset.length && !isNumeric(dataset[0]) ? dataset : [dataset];
  const workspace = save_artifacts ? await fullPath(o.workspace_path ?? await get_active_workspace()) : undefined;
  const request = new Request(), named = async (data) => (data ? request.named((await asDataset(data)).kept) : undefined), items = [];
  for (const one of datasets) {
    const { kept, operands } = await asDataset(one);
    items.push(object({ dataset: request.named(kept), operands }));
  }
  request.fields = {
    datasets: `[${items}]`, pipeline: await recipeText(pipeline), prediction_names: o.prediction_names && list(o.prediction_names),
    name: optional(o.name), random_state: optional(o.random_state), refit: o.refit === null ? 'false' : settings(o.refit),
    selection: settings(o.selection), tuning: o.tuning && settings(tuning), score_data: await named(score_data),
    calibration_data: await named(calibration_data), test_data: await named(o.test_data),
    save_charts: optional(save_charts), workspace: optional(workspace), n_jobs: optional(n_jobs), keep_predictions: optional(o.keep_predictions),
    keep_models: optional(o.keep_models),
    checkpoint: optional(await fullPath(checkpoint)), results_path: optional(await fullPath(results_path)),
  };
  const made = await opened(await (await store()).run_results(request, { source_id: o.source_id, follow, workspace }));
  if (o.session) o.session.model = made;
  return made;
}
const isNumeric = (row) => Array.isArray(row) || ArrayBuffer.isView(row);

// Adapt nested rows only. Core checks both axes and the complete float32 batch.
async function predictNeuralRows(model, data, options) {
  const { profile: _, X, sample_ids, feature_names, input_representation } =
    check_options(data, ['profile', 'X', 'sample_ids', 'feature_names', 'input_representation']);
  const { ort } = check_options(options, ['ort']);
  if (!Array.isArray(X) || !Array.isArray(X[0]) || !X[0].length) {
    throw new TypeError('X must be a nonempty matrix of numbers');
  }
  const columns = X[0].length;
  const values = new Float64Array(X.length * columns);
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    if (!Array.isArray(row) || row.length !== columns) throw new TypeError('X rows must have the same length');
    for (let j = 0; j < columns; j++) {
      const value = row[j];
      if (typeof value !== 'number') throw new TypeError('X must contain only numbers');
      values[i * columns + j] = value;
    }
  }
  const result = await predict_onnx_neural(model, {
    values, shape: [X.length, columns], sample_ids, feature_names, input_representation,
  }, { ort });
  const [rows, width] = result.shape;
  const predicted = Array.from({ length: rows }, (_, i) => result.values.subarray(i * width, (i + 1) * width));
  return predictions(predicted, { sample_ids, targets: result.target_names });
}

/** Predict new rows: see `Predictions`. A dataset with measured values gives the scores too. `predictor` is `refit`,
 * `average`, `weighted_average` or a fold: the models of the folds are there after `run` with `keep_models: 'all'`. */
export async function predict(model, data, options) {
  if (data?.profile === 'onnx-neural-regression@1') return predictNeuralRows(model, data, options);
  if (options?.ort !== undefined || (typeof data?.profile === 'string' && data.profile.startsWith('onnx-neural-regression@'))) {
    throw new TypeError('ONNX neural prediction requires profile onnx-neural-regression@1');
  }
  const { sample_ids, predictor } = check_options(options, ['sample_ids', 'predictor']), request = new Request({ predictor: optional(predictor) });
  await newRows(request, data, sample_ids);
  const made = of(await (await fittedOf(model)).predictions(request));
  warned({ warnings: await made.warnings });
  return made;
}

/** The rows after the fitted steps of a model, as each model of the recipe reads them. `step` is the name
 * or the node of one of these steps, for the rows after it. */
export async function transform(model, data, step, options) {
  const { sample_ids } = check_options(options, ['sample_ids']), request = new Request({ step: optional(step) });
  await newRows(request, data, sample_ids);
  return warned(answered(await (await fittedOf(model)).call('transform', request))).tables;
}

/** Fit a model again on new rows, which gives `Results`. `mode: 'full'`, the default, runs the whole recipe, and `'model'`
 * the steps and the parameters of this model alone, without variants or search. `mode: 'transfer'` keeps its fitted steps
 * and fits its last model, or `new_model`, a step of the recipe language: it gives a `Model`. `random_state` is the seed of
 * a training. */
export async function retrain(source, data, options) {
  const { mode = 'full', new_model, random_state } = check_options(options, ['mode', 'new_model', 'random_state']);
  const request = new Request({ mode: optional(mode), new_model: new_model === undefined ? undefined : await recipeText(new_model), random_state: optional(random_state) });
  await addDataset(request, data);
  const { results, model } = await (await fittedOf(source)).retrain(request);
  const made = results ? await opened(results) : await describedModel(model);
  if (source instanceof Session) source.model = made;
  return made;
}

/** The values that say how much each column counts in the predictions of a run: SHAP by default. */
export async function explain(model, data, options) {
  const { sample_ids, ...how } = options ?? {}, request = new Request({ options: exactJson(how, true) });
  await newRows(request, data, sample_ids);
  return warned(answered(await (await fittedOf(model)).call('explain', request)));
}

/** Write a model with its recipe in a `.n4a` file, and give the path. Without `path`, the bytes of the
 * file. `contents` is `model`, `results` or `all`, a list of parts, or a record of parts with their options. Without it,
 * the file holds no data of the laboratory. */
export async function export_archive(model, path, options) {
  return (await fittedOf(model)).export(path, check_options(options, ['contents']).contents);
}

/** Write the fitted model alone, or the one of a `fold`. Without `path`, its bytes, as the host of its operator stored
 * them. */
export const export_fitted = async (model, path, { fold } = {}) => (await fittedOf(model)).export_model(path, fold);

/** Read a model from its `.n4a` or `.onnx` file: a path or its bytes. */
export const load_model = async (path) => describedModel(await (await store()).file_model(path));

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
  const request = new Request();
  request.fields.dataset = request.named((await asDataset(data)).kept);
  return answered(await (await fittedOf(object)).call('trained_on', request)).trained_on;
}

/** For each source, the columns of `data`, from 0, that hold the bands of a training, in its order. `trained`
 * is a model, its `.n4a` file or the dataset of a training. A missing band is refused. */
export async function training_columns(object, data) {
  const request = new Request(), named = async (one) => request.named((await asDataset(one)).kept);
  request.fields.given = await named(data);
  if (isModel(object) || object instanceof Uint8Array || isPath(object) && /\.n4a$/i.test(object)) return warned(answered(await (await fittedOf(object)).call('training_columns', request))).columns;
  request.fields.trained = isPath(object) ? optional(await fullPath(object)) : await named(object);
  return warned(await call('training_columns', request)).columns;
}

/** The folder where `run` keeps its results. */
export async function get_active_workspace() { return fullPath(process.env.NIRS4ALL_WORKSPACE || 'workspace'); }

/** Choose this folder. An empty one gives the default back. */
export async function set_active_workspace(path) {
  needsNode('a workspace');
  if (path) process.env.NIRS4ALL_WORKSPACE = await fullPath(path); else delete process.env.NIRS4ALL_WORKSPACE;
  return get_active_workspace();
}
