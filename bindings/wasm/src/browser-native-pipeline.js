// IO materializes training data in shared Rust. Preserve the signed package
// text verbatim across browser storage and CPU/WASM replay.
import { N4mRolePipeline } from './n4m-roles.js';
import { loadMethodsWasm } from './index.js';
import { loadArchiveV2Native } from './archive-v2.js';
import { nativeResultView } from './result-view.js';
import { workflowHashes } from './workflow.js';
import { exactJson, parseExact } from './methods/browser-operations.mjs';

const models = new WeakMap();
const formerOutcome = Symbol('retrain_of');
const ioPeer = (options) => options.io ?? import('@nirs4all/io-wasm/public-dataset');

async function methodsHost(native, options) {
  const [methods, adapter] = await Promise.all([
    options.methods ?? loadMethodsWasm(),
    options.estimatorAdapter ?? import('./methods/n4m_estimator_controller.mjs'),
  ]);
  if (options.methods) await methods.loadModule();
  return adapter.N4mWasmEstimatorControllers.bindMethods(methods, native, options);
}

/** A command of the Core program, with the bytes of a `.n4a` file in place of its path. */
export async function browserCommand(command, request, options, { library, archive, flags } = {}) {
  const native = await loadArchiveV2Native();
  if (command === 'recipe-expand') return { text: native.expand_recipe_json(request) };
  if (command === 'recipe-keywords') return { text: native.recipe_keywords_json() };
  for (const name of ['nJobs', 'checkpoint', 'workspace', 'resultsPath'])
    if (options[name] !== undefined) throw new TypeError(`A page has no processes and no files for ${name}`);
  const host = library ? await methodsHost(native, options) : undefined;
  const [text, made] = native.browser_command(command, request, flags?.source_id ?? '',
    options.runId ?? `run:${command}:${crypto.randomUUID()}`, archive, host);
  return { text, archive: made };
}

export async function executeBrowserMethods(operation, request, options) {
  const native = await loadArchiveV2Native();
  const host = await methodsHost(native, options);
  return native.browser_methods_json(
    operation,
    request,
    options.sourceId ?? 'spectra',
    options.runId ?? 'run:browser-native:' + crypto.randomUUID(),
    host,
  );
}

export async function runBrowserPipeline(value, options = {}) {
  const { pipeline, stack, operands, aggregate, testData, predictionNames, seed = 91, folds = 2, [formerOutcome]: former = '' } = options;
  const list = Array.isArray(folds) ? folds : undefined;
  if (!Number.isSafeInteger(seed) || seed < 0 || (!list && (!Number.isSafeInteger(folds) || folds < 2)))
    throw new TypeError('Safe nonnegative seed and at least two folds required');
  if (Boolean(pipeline) === Boolean(stack)) throw new TypeError('Expected one pipeline or stack');
  if (options.onTrainingAugmentation !== undefined && typeof options.onTrainingAugmentation !== 'function')
    throw new TypeError('Training augmentation observer must be a function');
  const io = await ioPeer(options);
  const dataset = value.toJSON?.() ?? value;
  // A recipe in the DAG-ML DSL reads every source of the dataset, without a name.
  const [first, ...others] = dataset.dataset.sources;
  const sourceId = options.sourceId ?? (others.length ? '' : first.name);
  const schema = sourceId ? io.publicSourceSchema(dataset, sourceId) : undefined;
  if (
    dataset.dataset.task_type === 'classification' &&
    dataset.dataset.y?.values.flat().some((y) => typeof y === 'number' && (!Number.isSafeInteger(y) || Math.fround(y) !== y))
  )
    throw new TypeError('Classification IDs must be exactly representable integers before storage conversion');
  // The IO measurements are binary64. Recipe integer tokens and keyed
  // metadata use BigInt when the value cannot round-trip through Number.
  const config = exactJson({ pipeline, stack, operands, folds: list, aggregate, test_data: testData?.toJSON?.() ?? testData, prediction_names: predictionNames }, true);
  const request = config.slice(0, -1) + former + ',"dataset":' + exactJson(dataset) + '}';
  const text = await executeBrowserMethods('train', request, { ...options, sourceId, schema });
  if (JSON.parse(text).schema === 'nirs4all.native-operation.v1') return parseExact(text);
  // `refit: false` gives scores and no model, which Core does not load as a model.
  const model = pipeline?.refit === false ? scoresOnly(text, await loadArchiveV2Native()) : await loadBrowserPipeline(text);
  for (const warning of model.outcome.warnings) console.warn(warning);
  return model;
}

export class BrowserNativePipeline {
  constructor(token, text, fragments, view, refuse) {
    if (token !== models) throw new TypeError('Use runBrowserPipeline/loadBrowserPipeline');
    models.set(this, { text, fragments, view, refuse });
  }
  get config() {
    return parseExact(models.get(this).fragments.config_json);
  }
  /** The warnings, the notices, the seeds and the searches of the run. */
  get run() {
    return JSON.parse(models.get(this).text).results?.manifest.run;
  }
  get outcome() {
    return parseExact(models.get(this).fragments.training_outcome_json);
  }
  /** The record of the run, with its scores. `export` gives the same text for a model that can predict. */
  toNativeJSON() {
    return models.get(this).text;
  }
  export() {
    const { text, refuse } = models.get(this);
    refuse?.();
    return text;
  }
  /** The bytes of the `.n4a` file, which every language reads, for a recipe in the DAG-ML DSL. */
  async toBytes() {
    return (await browserCommand('pipeline-export', this.export(), {})).archive;
  }
  predict(value, options = {}) {
    return predictBrowserPipeline(this, value, options);
  }
  retrain(value, options = {}) {
    const { source_id, pipeline, stack } = this.config;
    const { campaign, fold_set } = this.outcome.effective_plan;
    // Only the automatic KFold count transfers. IO assigns the new rows.
    const defaults = { seed: campaign.root_seed ?? undefined };
    if (fold_set?.id === 'native:folds') defaults.folds = fold_set.folds.length;
    // Release 1.10 wrote this schema, and its recipes can leave out a former default.
    const former = pipeline && !pipeline.schema ? ',"retrain_of":' + models.get(this).text : '';
    return runBrowserPipeline(value, { ...defaults, ...options, sourceId: source_id, pipeline, stack, [formerOutcome]: former });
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
  return new BrowserNativePipeline(models, text, fragments, nativeResultView(fragments.training_outcome_json, native));
}

/** A run without a final model. Core says why it cannot predict or be saved. */
function scoresOnly(text, native) {
  const record = parseExact(text);
  const [config_json, training_outcome_json] = [record.config, record.training_outcome].map((part) => exactJson(part, true));
  const refuse = () => native.native_pipeline_fragments_json(text);
  return new BrowserNativePipeline(models, text, { config_json, training_outcome_json }, nativeResultView(training_outcome_json, native), refuse);
}

export async function predictBrowserPipeline(model, value, options = {}) {
  if (!models.has(model)) throw new TypeError('Expected a BrowserNativePipeline');
  models.get(model).refuse?.();
  const [io, native] = await Promise.all([ioPeer(options), loadArchiveV2Native()]);
  const { text, fragments } = models.get(model);
  const { source_id, sources } = model.config,
    ds = io.dataset(value);
  if (sources) {
    const request = '{"model":' + text + ',"dataset":' + exactJson(ds.toJSON()) + '}';
    return JSON.parse(await executeBrowserMethods('predict', request, options));
  }
  const dense = ds.toMatrixRegression(source_id);
  if (dense.y !== null || !dense.partitions.every((p) => p === 'predict'))
    throw new TypeError('Prediction requires target-free predict rows');
  const schema = JSON.parse(fragments.package_json).template.campaign.metadata.raw_source_schema;
  const hash = workflowHashes(native.sha256_bytes);
  if (schema && hash(schema) !== hash(io.publicSourceSchema(ds, source_id)))
    throw new TypeError('Prediction source schema differs from training');
  const metadata = dense.metadata ? ',"metadata":' + JSON.stringify(dense.metadata) : '';
  const request =
    '{"model":' + text + ',"sample_ids":' + exactJson(dense.sample_ids) + ',"x":' + exactJson(dense.X) + metadata + '}';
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
