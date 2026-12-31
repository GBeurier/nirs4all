// The packages of the owners, for a page that also uses them by themselves.

/** The npm package of each owner. */
export const upstreams = Object.freeze([
  {
    key: 'dag_ml',
    candidates: ['dag-ml-wasm'],
    role: 'Leakage-safe DAG/ML execution coordinator',
  },
  {
    key: 'dag_ml_data',
    candidates: ['dag-ml-data-wasm'],
    role: 'Sample-aligned data contracts for DAG/ML runtimes',
  },
  {
    key: 'formats',
    candidates: ['@nirs4all/formats-wasm'],
    role: 'Spectroscopy/NIRS vendor file readers',
  },
  {
    key: 'io',
    candidates: ['@nirs4all/io-wasm'],
    role: 'Dataset assembly bridge',
  },
  {
    key: 'datasets',
    candidates: ['@nirs4all/datasets-wasm'],
    role: 'DOI-pinned NIRS dataset catalog',
  },
  {
    key: 'methods',
    candidates: ['@nirs4all/methods'],
    role: 'Portable C ABI PLS/NIRS numerical engine',
  },
]);


async function load(name) {
  switch (name) {
    // A bundler needs the names.
    case 'dag-ml-wasm': return import('dag-ml-wasm');
    case 'dag-ml-data-wasm': return import('dag-ml-data-wasm');
    case '@nirs4all/formats-wasm': return import('@nirs4all/formats-wasm');
    case '@nirs4all/io-wasm': return import('@nirs4all/io-wasm');
    case '@nirs4all/datasets-wasm': return import('@nirs4all/datasets-wasm');
    default: return import('@nirs4all/methods');
  }
}

let methodsPromise = null;
let methodsModule = null;

/** The loaded library of Methods. */
export function load_methods_wasm() {
  return methodsPromise ??= load('@nirs4all/methods').then(async (module) => {
    await module.loadModule?.();
    return methodsModule = module;
  });
}

export function methods_wasm() {
  if (!methodsModule) {
    throw new Error('nirs4all methods WASM is not loaded; call load_methods_wasm() first.');
  }
  return methodsModule;
}

function initializedWasmLoader(name, init) {
  let promise = null;
  return async () => {
    if (!promise) {
      promise = (async () => {
        const mod = await load(name);
        if (typeof init === 'function') {
          await init(mod);
        } else if (typeof mod.default === 'function') {
          await mod.default();
        }
        return mod;
      })();
    }
    return promise;
  };
}

export const load_dag_ml_wasm = initializedWasmLoader('dag-ml-wasm', async (mod) => {
  if (typeof mod.default !== 'function') return;
  if (typeof process !== 'undefined' && process?.versions?.node) {
    const { readFile } = await import('node:fs/promises');
    const bytes = await readFile(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm')));
    await mod.default({ module_or_path: bytes });
  } else {
    await mod.default();
  }
});
export const load_dag_ml_data_wasm = initializedWasmLoader('dag-ml-data-wasm');
export const load_datasets_wasm = initializedWasmLoader('@nirs4all/datasets-wasm');

export async function load_data_io_wasm() {
  const [formatsMod, ioMod] = await Promise.all([
    initializedFormatsWasm(),
    initializedIoWasm(),
  ]);
  return { formats: formatsMod, io: ioMod };
}

const initializedFormatsWasm = initializedWasmLoader('@nirs4all/formats-wasm');
const initializedIoWasm = initializedWasmLoader('@nirs4all/io-wasm');

