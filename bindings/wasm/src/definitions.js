// Display and inspect the same portable document as the native bindings.
import { loadArchiveV2Native } from './archive-v2.js';
import { exactJson, parseExact } from './json.js';
import { methodsWasm } from './upstreams.js';

export async function loadPipelineDefinition(source, options = {}) {
  const native = await loadArchiveV2Native();
  const text = typeof source === 'string' ? source : exactJson(source, true);
  const resolve = (id) => {
    if (!(options.methods ?? methodsWasm()).methodClass(id)) throw new Error(`Unknown method ${id}`);
  };
  const { name, description, pipeline, random_state } = parseExact(native.pipeline_document(text, resolve));
  return { name: String(name || 'pipeline'), description: String(description || ''), pipeline, ...(random_state === undefined ? {} : { random_state }) };
}

export async function portableClassNames(definition) {
  return (await loadArchiveV2Native()).portable_class_names(exactJson(definition, true));
}
