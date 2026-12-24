import { invoke, library } from './native-cli.js';
import { exactJson } from './methods/browser-operations.mjs';

export class NativeMultimodal {
  #nativeJson; #options;
  constructor(nativeJson, options = {}) { this.#nativeJson = nativeJson; this.#options = { cli: options.cli, methodsLibrary: options.methodsLibrary }; }
  get config() { return JSON.parse(this.#nativeJson).config; }
  get outcomes() { return JSON.parse(this.#nativeJson).target_models.map(entry => entry.model.training_outcome); }
  toNativeJSON() { return this.#nativeJson; }
  async predict(value, options = {}) {
    const merged = { ...this.#options, ...options };
    const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
    const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
    const payload = `{"model":${this.#nativeJson},"dataset":${JSON.stringify(record)}}`;
    return JSON.parse(await invoke('native-multimodal-predict', payload, merged, {
      methods_library: library(merged), run_id: options.runId ?? `run:multimodal:predict:${crypto.randomUUID()}`,
    }));
  }
  async export(path) { await invoke('native-multimodal-export', this.#nativeJson, this.#options, { destination: path }); return path; }
  async retrain(value, options = {}) {
    const merged = { ...this.#options, ...options };
    const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
    const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
    const payload = `{"model":${this.#nativeJson},"dataset":${JSON.stringify(record)}}`;
    const native = await invoke('native-multimodal-retrain', payload, merged, {
      methods_library: library(merged), run_id: options.runId ?? `run:retrain:${crypto.randomUUID()}`,
    });
    return new NativeMultimodal(native, merged);
  }
  static async load(nativeJson, options = {}) {
    if (typeof nativeJson !== 'string') throw new TypeError('Native multimodal load requires exact native JSON text');
    return new NativeMultimodal(await invoke('native-multimodal-load', nativeJson, options), options);
  }
}
export async function runMultimodal(value, pipeline, sourcePolicies, options = {}) {
  const io = options.io ?? await import('@nirs4all/io-wasm/public-dataset');
  const record = io.dataset(typeof value?.toJSON === 'function' ? value.toJSON() : value).toJSON();
  // A workspace recipe can distinguish a floating parameter (1.0) from an
  // integer (1). Validate one JSON object and pass its original tokens to Core.
  let payload;
  if (typeof pipeline === 'string') {
    const value = JSON.parse(pipeline);
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      throw new TypeError('Expected a native multimodal pipeline JSON object');
    }
    payload = `{"dataset":${JSON.stringify(record)},"pipeline":${pipeline},"source_policies":${JSON.stringify(sourcePolicies)}}`;
  } else {
    // A rounded integer would train another recipe.
    payload = exactJson({ pipeline: pipeline ?? null, source_policies: sourcePolicies }, true).slice(0, -1)
      + `,"dataset":${JSON.stringify(record)}}`;
  }
  const native = await invoke('native-multimodal-run', payload, options, {
    methods_library: library(options), run_id: options.runId ?? `run:multimodal:${crypto.randomUUID()}`,
  });
  return new NativeMultimodal(native, options);
}
