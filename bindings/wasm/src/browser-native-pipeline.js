// IO materializes training data in shared Rust. Preserve the signed package
// text verbatim across browser storage and CPU/WASM replay.
import { N4mRolePipeline } from './n4m-roles.js';
import { loadMethodsWasm } from './index.js';
import { loadArchiveV2Native } from './archive-v2.js';
import { trainingResultView } from './result-view.js';
import { workflowHashes } from './workflow.js';
import { knownOptions } from './host-options.js';
import { exactJson, parseExact } from './methods/browser-operations.mjs';

const models = new WeakMap();
const ioPeer = (options) => options.io ?? import('@nirs4all/io-wasm/public-dataset');

export async function executeBrowserMethods(operation, request, options) {
  const [methods, native, adapter] = await Promise.all([
    options.methods ?? loadMethodsWasm(),
    loadArchiveV2Native(),
    options.estimatorAdapter ?? import('./methods/n4m_estimator_controller.mjs'),
  ]);
  if (options.methods) await methods.loadModule();
  const host = adapter.N4mWasmEstimatorControllers.bindMethods(methods, native, options);
  return native.browser_methods_json(
    operation,
    request,
    options.sourceId ?? 'spectra',
    options.runId ?? 'run:browser-native:' + crypto.randomUUID(),
    host,
  );
}

const RUN_OPTIONS = ['pipeline', 'stack', 'operands', 'predictionNames', 'sourceId', 'seed', 'folds', 'runId',
  'onTrainingAugmentation', 'dagMl', 'methods', 'methodsWasmSha256', 'estimatorAdapter', 'io'];

export async function runBrowserPipeline(value, options = {}) {
  knownOptions('runBrowserPipeline', options, RUN_OPTIONS);
  const { pipeline, stack, operands, predictionNames, sourceId = 'spectra', seed = 91, folds = 2 } = options;
  if (!Number.isSafeInteger(seed) || seed < 0 || !Number.isSafeInteger(folds) || folds < 2)
    throw new TypeError('Safe nonnegative seed and at least two folds required');
  if (Boolean(pipeline) === Boolean(stack)) throw new TypeError('Expected one pipeline or stack');
  if (options.onTrainingAugmentation !== undefined && typeof options.onTrainingAugmentation !== 'function')
    throw new TypeError('Training augmentation observer must be a function');
  const io = await ioPeer(options);
  const dataset = value.toJSON?.() ?? value;
  const declared = new Set(dataset.fold_ids?.filter((id) => id != null));
  if (declared.size > 0 && options.folds !== undefined && options.folds !== declared.size)
    throw new TypeError(`The dataset declares ${declared.size} folds; folds is ${options.folds}`);
  const schema = io.publicSourceSchema(dataset, sourceId);
  if (
    dataset.dataset.task_type === 'classification' &&
    dataset.dataset.y?.values.flat().some((y) => !Number.isSafeInteger(y) || Math.fround(y) !== y)
  )
    throw new TypeError('Classification IDs must be exactly representable integers before storage conversion');
  // The IO measurements are binary64. Recipe integer tokens and keyed
  // metadata use BigInt when the value cannot round-trip through Number.
  const config = exactJson({ pipeline, stack, operands, prediction_names: predictionNames }, true);
  const request = config.slice(0, -1) + ',"dataset":' + exactJson(dataset) + '}';
  const text = await executeBrowserMethods('train', request, { ...options, schema });
  if (JSON.parse(text).schema === 'nirs4all.native-operation.v1') return parseExact(text);
  return loadBrowserPipeline(text);
}

export class BrowserNativePipeline {
  constructor(token, text, fragments, view) {
    if (token !== models) throw new TypeError('Use runBrowserPipeline/loadBrowserPipeline');
    models.set(this, { text, fragments, view });
  }
  get config() {
    return parseExact(models.get(this).fragments.config_json);
  }
  get outcome() {
    return parseExact(models.get(this).fragments.training_outcome_json);
  }
  export() {
    return models.get(this).text;
  }
  predict(value, options = {}) {
    return predictBrowserPipeline(this, value, options);
  }
  retrain(value, options = {}) {
    const { source_id, pipeline, stack } = this.config;
    const { campaign, fold_set } = this.outcome.effective_plan;
    // Only the automatic KFold count transfers. IO assigns the new rows.
    const defaults = { seed: campaign.root_seed ?? undefined };
    const declaresFolds = (value.toJSON?.() ?? value).fold_ids?.some((id) => id != null);
    if (fold_set?.id === 'native:folds' && !declaresFolds) defaults.folds = fold_set.folds.length;
    return runBrowserPipeline(value, { ...defaults, ...options, sourceId: source_id, pipeline, stack });
  }
  compare(query = {}) {
    return models.get(this).view.compare(query);
  }
  predictions(query = {}) {
    return models.get(this).view.predictions(query);
  }
}

export async function loadBrowserPipeline(text) {
  if (typeof text !== 'string')
    throw new TypeError('Native pipeline loading requires exact JSON text to preserve uint64 values');
  const native = await loadArchiveV2Native();
  const fragments = JSON.parse(native.native_pipeline_fragments_json(text));
  return new BrowserNativePipeline(models, text, fragments, trainingResultView(fragments.training_outcome_json, native));
}

export async function predictBrowserPipeline(model, value, options = {}) {
  if (!models.has(model)) throw new TypeError('Expected a BrowserNativePipeline');
  const [io, native] = await Promise.all([ioPeer(options), loadArchiveV2Native()]);
  const { text, fragments } = models.get(model);
  const { source_id } = model.config,
    ds = io.dataset(value),
    dense = ds.toMatrixRegression(source_id);
  if (dense.y !== null || !dense.partitions.every((p) => p === 'predict'))
    throw new TypeError('Prediction requires target-free predict rows');
  const schema = JSON.parse(fragments.package_json).template.campaign.metadata.raw_source_schema;
  const hash = workflowHashes(native.sha256_bytes);
  if (schema && hash(schema) !== hash(io.publicSourceSchema(ds, source_id)))
    throw new TypeError('Prediction source schema differs from training');
  const request =
    '{"model":' + text + ',"sample_ids":' + exactJson(dense.sample_ids) + ',"x":' + exactJson(dense.X) + '}';
  return JSON.parse(await executeBrowserMethods('predict', request, options));
}

export async function runBrowserNumericalProcedure(request, options = {}) {
  const text = exactJson(request, true);
  const op = request.operation;
  const envelope = op?.model?.fitted ?? op?.fitted;
  const fitted = envelope == null ? null : await N4mRolePipeline.fromJSON(envelope, options);
  try {
    return parseExact(
      await executeBrowserMethods('numerical', text, { ...options, explainedModel: fitted?.pipeline }),
    );
  } finally {
    fitted?.dispose();
  }
}
