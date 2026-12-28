// Display and inspect the same portable document as the native bindings.
import { load_archive_v2_native } from './archive-v2.js';
import { exactJson, parseExact } from './json.js';
import { methods_wasm } from './upstreams.js';

export async function load_pipeline_definition(source, options = {}) {
  const native = await load_archive_v2_native();
  const text = typeof source === 'string' ? source : exactJson(source, true);
  const resolve = (id) => {
    if (!(options.methods ?? methods_wasm()).methodClass(id)) throw new Error(`Unknown method ${id}`);
  };
  const { name, description, pipeline, random_state } = parseExact(native.pipeline_document(text, resolve));
  return { name: String(name || 'pipeline'), description: String(description || ''), pipeline, ...(random_state === undefined ? {} : { random_state }) };
}

export async function portable_class_names(definition) {
  return (await load_archive_v2_native()).portable_class_names(exactJson(definition, true));
}
