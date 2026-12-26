import { invoke, library } from './native-cli.js';
import { exactJson } from './methods/browser-operations.mjs';

export class NativePipeline {
  #nativeJson; #options;
  constructor(nativeJson, options = {}) { this.#nativeJson = nativeJson; this.#options = { cli: options.cli, methodsLibrary: options.methodsLibrary }; }
  get config() { return JSON.parse(this.#nativeJson).config; }
  get outcome() { return JSON.parse(this.#nativeJson).training_outcome; }
  // Preserve exact uint64 fingerprints/seed declarations by transporting native
  // JSON bytes. Parsed presentation views are never reserialized as a package.
  toNativeJSON() { return this.#nativeJson; }
  async predict(X, options = {}) {
    const merged = { ...this.#options, ...options };
    const ids = options.sampleIds ?? X.map((_, i) => `predict:${i}`);
    const metadata = options.metadata === undefined ? '' : `,"metadata":${JSON.stringify(options.metadata)}`;
    const record = `{"model":${this.#nativeJson},"x":${exactJson(X)},"sample_ids":${JSON.stringify(ids)}${metadata}}`;
    return JSON.parse(await invoke('pipeline-predict', record, merged, { methods_library: library(merged), run_id: `run:predict:${crypto.randomUUID()}` }));
  }
  async export(path) { await invoke('pipeline-export', this.#nativeJson, this.#options, { destination: path }); return path; }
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
export async function runPipeline(value, recipe, options = {}) {
  const isStack = recipe != null && Object.hasOwn(recipe, 'stack');
  if (isStack && (recipe.stack == null || Object.keys(recipe).length !== 1)) {
    throw new TypeError('Provide exactly one pipeline or stack recipe');
  }
  const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
  const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
  const request = isStack ? { stack: recipe.stack } : { pipeline: recipe ?? null };
  if (options.operands !== undefined) request.operands = options.operands;
  if (options.folds !== undefined) request.folds = options.folds;
  if (options.searchCheckpoint !== undefined) request.search_checkpoint = options.searchCheckpoint;
  // A rounded integer would train another recipe; dataset cells are real numbers.
  const payload = exactJson(request, true).slice(0, -1) + ',"dataset":' + exactJson(record) + '}';
  const native = await invoke('pipeline-run', payload, options, {
    source_id: options.sourceId ?? 'spectra', methods_library: library(options), run_id: options.runId ?? `run:pipeline:${crypto.randomUUID()}`,
  });
  return new NativePipeline(native, options);
}
