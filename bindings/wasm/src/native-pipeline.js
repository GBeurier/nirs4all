import { invoke, library } from './native-cli.js';
import { knownOptions } from './host-options.js';
import { exactJson, parseExact } from './methods/browser-operations.mjs';

export class NativePipeline {
  #nativeJson; #options;
  constructor(nativeJson, options = {}) { this.#nativeJson = nativeJson; this.#options = { cli: options.cli, methodsLibrary: options.methodsLibrary }; }
  get config() { return parseExact(this.#nativeJson).config; }
  get outcome() { return parseExact(this.#nativeJson).training_outcome; }
  // Preserve exact uint64 fingerprints/seed declarations by transporting native
  // JSON bytes. Parsed presentation views are never reserialized as a package.
  toNativeJSON() { return this.#nativeJson; }
  async predict(X, options = {}) {
    const merged = { ...this.#options, ...options };
    const ids = options.sampleIds ?? X.map((_, i) => `predict:${i}`);
    const record = `{"model":${this.#nativeJson},"x":${exactJson(X)},"sample_ids":${JSON.stringify(ids)}}`;
    return JSON.parse(await invoke('pipeline-predict', record, merged, { methods_library: library(merged), run_id: `run:predict:${crypto.randomUUID()}` }));
  }
  async export(path) { await invoke('pipeline-export', this.#nativeJson, this.#options, { destination: path }); return path; }
  async retrain(value, options = {}) {
    const merged = { ...this.#options, ...options };
    const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
    const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
    const operands = options.operands === undefined ? '' : `,"operands":${exactJson(options.operands)}`;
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
  // The native route takes its folds from the dataset and its seeds from the recipe.
  knownOptions('runPipeline', options, ['sourceId', 'operands', 'runId', 'methodsLibrary', 'cli', 'io']);
  const isStack = recipe != null && Object.hasOwn(recipe, 'stack');
  if (isStack && (recipe.stack == null || Object.keys(recipe).length !== 1)) {
    throw new TypeError('Provide exactly one pipeline or stack recipe');
  }
  const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
  const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
  const request = isStack ? { dataset: record, stack: recipe.stack } : { dataset: record, pipeline: recipe };
  if (options.operands !== undefined) request.operands = options.operands;
  const native = await invoke('pipeline-run', request, options, {
    source_id: options.sourceId ?? 'spectra', methods_library: library(options), run_id: options.runId ?? `run:pipeline:${crypto.randomUUID()}`,
  });
  return new NativePipeline(native, options);
}
