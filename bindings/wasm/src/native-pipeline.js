import { invoke, library } from './native-cli.js';
import { exactJson } from './methods/browser-operations.mjs';

export class NativePipeline {
  #nativeJson; #options;
  constructor(nativeJson, options = {}) { this.#nativeJson = nativeJson; this.#options = { cli: options.cli, methodsLibrary: options.methodsLibrary }; }
  get config() { return JSON.parse(this.#nativeJson).config; }
  /** The warnings, the notices, the seeds and the searches of the run. */
  get run() { return JSON.parse(this.#nativeJson).results?.manifest.run; }
  /** Where Core and Methods are, for the functions on this model. */
  get options() { return { ...this.#options }; }
  get outcome() { return JSON.parse(this.#nativeJson).training_outcome; }
  // Preserve exact uint64 fingerprints/seed declarations by transporting native
  // JSON bytes. Parsed presentation views are never reserialized as a package.
  toNativeJSON() { return this.#nativeJson; }
  /** `X` holds the rows of one source. A dataset record holds the rows with their sources,
   * names and metadata; a model that reads several sources needs it. */
  predict(X, options = {}) { return this.#ask('predict', X, options); }
  /** SHAP values of the predictions of the rows, given as for `predict`, in a
   * `nirs4all.explanation.v1` record. `options.explain` holds `method`, `baseline`,
   * `group_width` and the other options of the explanation. */
  explain(X, options = {}) { return this.#ask('explain', X, options, `,"options":${JSON.stringify(options.explain ?? {})}`); }
  async #ask(what, X, options, more = '') {
    const merged = { ...this.#options, ...options };
    const call = async (rows) => JSON.parse(await invoke(`pipeline-${what}`, `{"model":${this.#nativeJson},${rows}${more}}`, merged,
      { methods_library: library(merged), run_id: `run:${what}:${crypto.randomUUID()}` }));
    if (!Array.isArray(X)) {
      if (options.sampleIds !== undefined || options.metadata !== undefined)
        throw new TypeError('A dataset holds the sample names and the metadata');
      const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
      const rows = io.dataset(typeof X?.toJSON === 'function' ? X.toJSON() : X).toJSON();
      return call(`"dataset":${exactJson(rows)}`);
    }
    const ids = options.sampleIds ?? X.map((_, i) => `predict:${i}`);
    const metadata = options.metadata === undefined ? '' : `,"metadata":${JSON.stringify(options.metadata)}`;
    return call(`"x":${exactJson(X)},"sample_ids":${JSON.stringify(ids)}${metadata}`);
  }
  /** Write a `.n4a` file, or the JSON record in a `.json` file. Gives the written path: a name without a suffix gets `.n4a`. */
  async export(path) { return JSON.parse(await invoke('pipeline-export', this.#nativeJson, this.#options, { destination: path })).path; }
  async retrain(value, options = {}) {
    const merged = { ...this.#options, ...options };
    const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
    const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
    const operands = options.operands === undefined ? '' : `,"operands":${exactJson(options.operands, true)}`;
    const payload = `{"model":${this.#nativeJson},"dataset":${JSON.stringify(record)}${operands}}`;
    const native = await invoke('pipeline-retrain', payload, merged, {
      methods_library: library(merged), run_id: options.runId ?? `run:retrain:${crypto.randomUUID()}`,
    });
    return new NativePipeline(native, merged);
  }
  static async load(nativeJson, options = {}) {
    if (typeof nativeJson !== 'string') throw new TypeError('Native pipeline load requires exact native JSON text');
    return new NativePipeline(await invoke('pipeline-load', nativeJson, options), options);
  }
}
/** Without `sourceId`, a recipe in the DAG-ML DSL reads every source of the dataset. The other
 * recipes read one source, and need its name when the dataset has several. */
export async function runPipeline(value, recipe, options = {}) {
  const isStack = recipe != null && Object.hasOwn(recipe, 'stack');
  if (isStack && (recipe.stack == null || Object.keys(recipe).length !== 1)) {
    throw new TypeError('Provide exactly one pipeline or stack recipe');
  }
  const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
  const recordOf = (given) => io.dataset(typeof given?.toJSON === 'function' ? given.toJSON() : given).toJSON();
  const request = isStack ? { stack: recipe.stack } : { pipeline: recipe ?? null };
  if (options.operands !== undefined) request.operands = options.operands;
  if (options.folds !== undefined) request.folds = options.folds;
  if (options.searchCheckpoint !== undefined) request.search_checkpoint = options.searchCheckpoint;
  if (options.aggregate !== undefined) request.aggregate = options.aggregate;
  if (options.nJobs !== undefined) request.n_jobs = options.nJobs;
  if (options.checkpoint !== undefined) request.checkpoint = options.checkpoint;
  if (options.workspace !== undefined) request.workspace = options.workspace;
  // A rounded integer would train another recipe; dataset cells are real numbers.
  const payload = exactJson(request, true).slice(0, -1) + Object.entries({ dataset: value, score_data: options.scoreData, calibration_data: options.calibrationData, test_data: options.testData })
    .filter(([, given]) => given !== undefined).map(([name, given]) => `,"${name}":${exactJson(recordOf(given))}`).join('') + '}';
  const native = await invoke('pipeline-run', payload, options, {
    source_id: options.sourceId ?? '', methods_library: library(options), run_id: options.runId ?? `run:pipeline:${crypto.randomUUID()}`,
    progress: options.progress && 'stderr',
  }, options.progress);
  return new NativePipeline(native, options);
}
