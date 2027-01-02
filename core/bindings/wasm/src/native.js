let core = null, loaded;

/** Core compiled to WebAssembly, loaded once. */
export function load_core_native() {
  return core ??= (async () => {
    const module = await import('../native/nirs4all_core_wasm_native.js');
    if (typeof process !== 'undefined' && process?.versions?.node) {
      const { readFile } = await import('node:fs/promises');
      await module.default({ module_or_path: await readFile(new URL('../native/nirs4all_core_wasm_native_bg.wasm', import.meta.url)) });
    } else {
      await module.default();
    }
    return loaded = module;
  })();
}

/** The same after the first load. */
export const loaded_core_native = () => loaded;
