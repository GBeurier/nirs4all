import { executeBrowserMethods, runBrowserPipeline } from './browser-native-pipeline.js';
export { runBrowserPipeline };
export { runBrowserNumericalProcedure, loadBrowserPipeline, predictBrowserPipeline, BrowserNativePipeline } from './browser-native-pipeline.js';
import { parseDocument, visit } from 'yaml';
import { exactJson, parseExact } from './methods/browser-operations.mjs';
import { NATIVE_X_AUGMENTATION_CLASS, parseTrainAugmentation } from './native-augmentation.js';
import { n4mRoleMethodId, resolvesN4mRole } from './n4m-roles.js';
import { executionProfilesData } from './capability-profiles.js';

export { openExperiment } from './result-view.js';
export { Workflow, run, predict, retrain, exportWorkflow, load } from './workflow.js';
export { dataset, MultimodalPredictor } from './multimodal.js';
export { generate, tune, NativeTuningResult, loadTuning } from './tuning.js';
export { tuneBrowser, loadBrowserTuning, BrowserTuningResult } from './browser-tuning.js';
export { CalibratedWorkflow, calibrate, predictCalibrated, conformalMetrics, exportCalibrated, loadCalibrated } from './conformal.js';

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

export const runtimeSurfaces = Object.freeze([
  'python',
  'javascript_wasm',
  'rust',
  'matlab_octave',
]);

/** Versioned execution profiles plus the external R federation record (generated from compat/capabilities.toml). */
export function executionProfiles() {
  return clone(executionProfilesData);
}

export function capabilityManifest() {
  return clone({
    schema: 'nirs4all-core.capabilities.v1',
    aggregate: 'nirs4all-core',
    runtimeSurfaces,
    executionProfiles: executionProfilesData,
  });
}

const upstreamByKey = new Map(upstreams.map((item) => [item.key, item]));

export function upstream(name) {
  return upstreamByKey.get(name) ?? null;
}

export async function importUpstream(name) {
  const item = upstream(name);
  if (!item) {
    throw new Error(`Unknown nirs4all upstream: ${name}`);
  }

  for (const candidate of item.candidates) {
    try {
      return await importUpstreamCandidate(candidate);
    } catch (error) {
      if (isMissingModuleError(error)) {
        continue;
      }
      throw error;
    }
  }

  throw new Error(
    `nirs4all upstream '${name}' is not installed. Tried ${item.candidates.join(', ')}.`,
  );
}

export const formats = Object.freeze({ key: 'formats', import: () => importUpstream('formats') });
export const io = Object.freeze({ key: 'io', import: () => importUpstream('io') });
export const datasets = Object.freeze({ key: 'datasets', import: () => importUpstream('datasets') });
export const methods = Object.freeze({ key: 'methods', import: () => importUpstream('methods') });
export const dagMl = Object.freeze({ key: 'dag_ml', import: () => importUpstream('dag_ml') });
export const dagMlData = Object.freeze({
  key: 'dag_ml_data',
  import: () => importUpstream('dag_ml_data'),
});

export const loadFormats = () => importUpstream('formats');
export const loadIo = () => importUpstream('io');
/** Load the IO-owned native assembled-record decoder without initializing WASM. */
export const loadIoAssembledWire = () => import('@nirs4all/io-wasm/assembled-wire');
export const loadDatasets = () => importUpstream('datasets');
export const loadMethods = () => importUpstream('methods');
export const loadDagMl = () => importUpstream('dag_ml');
export const loadDagMlData = () => importUpstream('dag_ml_data');

export async function localImplementationRegistry(dagMlModule = null) {
  const module = dagMlModule ?? await loadDagMl();
  const Registry = module?.LocalImplementationRegistry;
  if (typeof Registry !== 'function') {
    throw new TypeError(
      'The loaded dag-ml-wasm binding does not expose LocalImplementationRegistry; upgrade dag-ml-wasm.',
    );
  }
  const registry = new Registry();
  const missing = ['register_loss', 'register_metric', 'bind_training_loss'].filter(
    (name) => typeof registry?.[name] !== 'function',
  );
  if (missing.length > 0) {
    throw new TypeError(
      `The loaded dag-ml-wasm LocalImplementationRegistry does not expose ${missing.join(', ')}; upgrade dag-ml-wasm.`,
    );
  }
  return registry;
}

let methodsPromise = null;
let methodsModule = null;

export async function loadMethodsWasm() {
  if (!methodsPromise) {
    methodsPromise = (async () => {
      const mod = await loadMethods();
      if (typeof mod.loadModule === 'function') {
        await mod.loadModule();
      }
      methodsModule = mod;
      return mod;
    })();
  }
  return methodsPromise;
}

export function methodsWasm() {
  if (!methodsModule) {
    throw new Error('nirs4all methods WASM is not loaded; call loadMethodsWasm() first.');
  }
  return methodsModule;
}

function initializedWasmLoader(load, init) {
  let promise = null;
  return async () => {
    if (!promise) {
      promise = (async () => {
        const mod = await load();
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

export const loadDagMlWasm = initializedWasmLoader(loadDagMl, async (mod) => {
  if (typeof mod.default !== 'function') return;
  if (typeof process !== 'undefined' && process?.versions?.node) {
    const { readFile } = await import('node:fs/promises');
    const bytes = await readFile(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm')));
    await mod.default({ module_or_path: bytes });
  } else {
    await mod.default();
  }
});
export const loadDagMlDataWasm = initializedWasmLoader(loadDagMlData);
export const loadDatasetsWasm = initializedWasmLoader(loadDatasets);

export async function loadDataIoWasm() {
  const [formatsMod, ioMod] = await Promise.all([
    initializedFormatsWasm(),
    initializedIoWasm(),
  ]);
  return { formats: formatsMod, io: ioMod };
}

const initializedFormatsWasm = initializedWasmLoader(loadFormats);
const initializedIoWasm = initializedWasmLoader(loadIo);

export async function loadPortableStack(keys = upstreams.map((item) => item.key)) {
  const loaded = {};
  for (const key of keys) {
    loaded[key] = await importUpstream(key);
  }
  return loaded;
}

/** Evaluate a dense portable definition on the shared Core owner path, which
 * derives the profile (regression or classification, linear or branched). */
export async function runBrowserPortablePipeline(source, dataset, options = {}) {
  const unknown = Object.keys(options).find(key => !['sourceId', 'methods'].includes(key));
  if (unknown !== undefined) throw new TypeError(`Unsupported portable option: ${unknown}`);
  const definition = typeof source === 'string' ? parsePipelineText(source) : source;
  const config = exactJson({
    schema_version: 1,
    source_id: options.sourceId ?? 'spectra',
    definition,
  }, true);
  const request = config.slice(0, -1) + ',"dataset":' + exactJson(dataset) + '}';
  return parseExact(await executeBrowserMethods('portable', request, options));
}

export function loadPipelineDefinition(source, options = {}) {
  const data = typeof source === 'string' ? parsePipelineText(source) : clone(source);
  const normalized = normalizePipelineRoot(data);
  const pipeline = normalized.pipeline;
  if (!Array.isArray(pipeline)) {
    throw new Error("Pipeline definition key 'pipeline' or 'steps' must contain an array of steps.");
  }

  const definition = {
    name: String(normalized.name || 'pipeline'),
    description: String(normalized.description || ''),
    pipeline: stripComments(pipeline),
  };
  if (Number.isInteger(normalized.random_state)) {
    definition.random_state = normalized.random_state;
  }

  const augmentationSteps = definition.pipeline.filter((step) => step && typeof step === 'object'
    && !Array.isArray(step) && Object.prototype.hasOwnProperty.call(step, 'train_augmentation'));
  for (const step of augmentationSteps) parseTrainAugmentation(step);

  // "n4m:<method id>" tokens resolve through the loaded Methods manifest.
  // Legacy runner class aliases are refused; no recipe conversion is performed.
  const methods = options.methods ?? methodsModule;
  const classes = portableClassNames(definition);
  const augmentationClassCount = classes.filter((name) => name === NATIVE_X_AUGMENTATION_CLASS).length;
  const unsupported = classes.filter((name) => !resolvesN4mRole(name, methods)
    && !(name === NATIVE_X_AUGMENTATION_CLASS && augmentationSteps.length === 1
      && augmentationClassCount === 1));
  if (unsupported.length > 0) {
    const hint = !methods && unsupported.some((name) => n4mRoleMethodId(name) !== null)
      ? ' (n4m:<method id> steps resolve through the Methods manifest: await loadMethodsWasm() or pass {methods})'
      : '';
    throw new Error(
      `Pipeline uses operators outside the current nirs4all-core portable subset: ${[...new Set(unsupported)].join(', ')}${hint}`,
    );
  }

  return definition;
}

/** Class names occurring in the supplied definition, not a supported-operator list. */
export function portableClassNames(definition) {
  const root = definition && Array.isArray(definition.pipeline) ? definition.pipeline : definition;
  const classes = [];
  collectClasses(root, classes);
  return classes;
}

function isMissingModuleError(error) {
  return error && (error.code === 'ERR_MODULE_NOT_FOUND' || error.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED');
}

function importUpstreamCandidate(candidate) {
  switch (candidate) {
    case 'dag-ml-wasm':
      return import('dag-ml-wasm');
    case 'dag-ml-data-wasm':
      return import('dag-ml-data-wasm');
    case '@nirs4all/formats-wasm':
      return import('@nirs4all/formats-wasm');
    case '@nirs4all/io-wasm':
      return import('@nirs4all/io-wasm');
    case '@nirs4all/datasets-wasm':
      return import('@nirs4all/datasets-wasm');
    case '@nirs4all/methods':
      return import('@nirs4all/methods');
    default:
      return import(candidate);
  }
}

// Plain scalars that YAML 1.1 and YAML 1.2 readers decode differently.
const AMBIGUOUS_SCALAR = /^([-+]?(0[0-9_]+|[0-9]+_[0-9_]*(\.[0-9_]*)?|[0-9]+\.[0-9]*_[0-9_]*|[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?)|yes|Yes|YES|no|No|NO|on|On|ON|off|Off|OFF)$/;

function parsePipelineText(text) {
  // The YAML 1.2 reader also checks decoded JSON keys before object creation.
  const document = parseDocument(text, { uniqueKeys: true });
  if (document.errors.length) throw document.errors[0];
  visit(document, {
    Scalar(_, node) {
      if (node.type === 'PLAIN' && !node.tag && AMBIGUOUS_SCALAR.test(node.source))
        throw new Error(`ambiguous YAML value '${node.source}': write a number in plain decimal digits, `
          + 'a Boolean as true or false, and a text in quotes');
    },
  });
  return document.toJS();
}

function clone(value) {
  return value == null ? value : JSON.parse(JSON.stringify(value));
}

function normalizePipelineRoot(data) {
  if (Array.isArray(data)) {
    return { pipeline: data };
  }
  if (!data || typeof data !== 'object') {
    throw new TypeError("Pipeline definition must be an array or an object with a 'pipeline'/'steps' key.");
  }
  if (data.pipeline !== undefined) {
    return data;
  }
  if (data.steps !== undefined) {
    return { ...data, pipeline: data.steps };
  }
  throw new Error("Invalid pipeline definition format. Expected an array or an object with a 'pipeline' or 'steps' key.");
}

function stripComments(value) {
  if (Array.isArray(value)) {
    return value.filter((item) => !isCommentStep(item)).map(stripComments);
  }
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value)
        .filter(([key]) => key !== '_comment')
        .map(([key, item]) => [key, stripComments(item)]),
    );
  }
  return value;
}

function isCommentStep(value) {
  return value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 1 && value._comment !== undefined;
}

function collectClasses(value, output) {
  if (Array.isArray(value)) {
    for (const item of value) {
      if (n4mRoleMethodId(item) !== null) {
        output.push(item);
      }
      collectClasses(item, output);
    }
    return;
  }
  if (value && typeof value === 'object') {
    if (typeof value.class === 'string') {
      output.push(value.class);
    }
    for (const item of Object.values(value)) {
      collectClasses(item, output);
    }
  }
}

export {
  N4M_ROLE_PREFIX,
  N4M_TRAINED_PIPELINE_SCHEMA,
  N4mRolePipeline,
  n4mRoleCapabilities,
} from './n4m-roles.js';
export { createAsyncJsEstimatorController, createDagMlModelManifest, createDagMlNodeResult, createJsEstimatorController, createN4mModelController, createRandomForestController } from './js-estimator-controller.js';
export {
  inspectMethodsArchiveV2Predictors,
  loadArchiveV2Native,
  readPortableArchiveV2,
  calibrateNativePackage,
  writeNativePredictorPackage,
  writeNativeRefitPackage,
  replayMethodsArchiveV2,
} from './archive-v2.js';

export { robustness } from './robustness.js';

export { N4aContainer, inspectN4aBytes, openN4aContainer, predictN4aNative, produceN4aNative, retrainN4aNative, writeN4aContainer, writeN4aStream } from './n4a.js';
export { inspectN4aContainer, N4aInspectionSession } from './n4a-inspection.js';
export { writeOnnxLinear, inspectOnnxLinear, predictOnnxLinear } from './onnx-linear.js';

export { predictMultimodalArchive } from './multimodal-archive.js';

export { openWorkspace } from './workspace.js';
export { nativeWorkspace, nativeWorkspaceCapabilities, openWorkspaceExperiment } from './native-workspace.js';
export {
  openProcedureChartResults, replayProcedureCharts, reproduceProcedureChartResults,
  runProcedureCharts, sealProcedureChartResults, validateProcedureChartRecord,
} from './procedure-charts.js';
export { NativePipeline, runPipeline } from "./native-pipeline.js";

import { loadArchiveV2Native } from './archive-v2.js';

// Methods campaigns and stacks use Core's invocation-local callback. The JSON
// overload still accepts a host controller for generic DAG ranking tasks.
export async function runStagedSelectionPipeline(recipe, invoke, options = {}) {
  if (recipe?.dataset && invoke && typeof invoke === 'object') {
    return runBrowserPipeline(recipe, invoke);
  }
  if (typeof recipe !== 'string' || typeof invoke !== 'function') {
    throw new TypeError('Expected JSON recipe text and a staged selection controller.');
  }
  const dag = options.dagMl ?? await loadDagMlWasm();
  if (typeof dag.execute_staged_selection_json !== 'function') {
    throw new TypeError('The loaded DAG-ML runtime lacks staged selection.');
  }
  const native = await loadArchiveV2Native();
  return dag.execute_staged_selection_json(native.lower_staged_selection_recipe_json(recipe), invoke);
}

export { NativeMultimodal, runMultimodal } from "./native-multimodal.js";
